"""Evaluate SIFRA after pruning or clean-data fine-tuning an extracted model."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Subset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_inputs(model_dir: Path, budget: int):
    from sifra import datasets
    from sifra.utils.utils import samples_to_transferset

    samples = torch.load(
        model_dir / "transferset.pickle", map_location="cpu", weights_only=False
    )
    if len(samples) < budget:
        raise RuntimeError(f"expected {budget} transfer samples, found {len(samples)}")
    transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
    return samples_to_transferset(samples, budget=budget, transform=transform)


def infer(model: nn.Module, dataset, device: torch.device) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)
    parts = []
    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
    return torch.cat(parts)


def test_accuracy(model: nn.Module, device: torch.device) -> float:
    from sifra import datasets

    transform = datasets.modelfamily_to_transforms["cifar"]["test"]
    testset = datasets.CIFAR10(train=False, transform=transform)
    loader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=4)
    correct = total = 0
    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            predictions = model(inputs.to(device)).argmax(1).cpu()
            correct += int((predictions == targets).sum().item())
            total += len(targets)
    return correct / total


def verify(
    responses: torch.Tensor,
    baseline: torch.Tensor,
    metadata: dict,
    secret: str,
    expected_user: str,
    candidate_count: int,
) -> dict:
    from sifra.victim.sifra_fingerprint_v2 import (
        FingerprintCodebook,
        FingerprintVerifier,
    )

    verifier = FingerprintVerifier(
        FingerprintCodebook(secret, int(metadata["payload_bits"])),
        alpha=1e-3,
        minimum_trials=30,
        minimum_score_gap=0.03,
    )
    candidates = [f"user-{index:04d}" for index in range(candidate_count)]
    result = verifier.attribute(
        responses,
        metadata["slots"][: len(responses)],
        candidates,
        carrier_pair_indices=metadata["carrier_pairs"][: len(responses)],
    )
    ranked = sorted(
        result.evidence,
        key=lambda user_id: result.evidence[user_id].score,
        reverse=True,
    )
    return {
        "accepted": result.accepted,
        "attributed_user": result.user_id,
        "expected_user_rank": ranked.index(expected_user) + 1,
        "score_gap": result.score_gap,
        "expected_user_evidence": asdict(result.evidence[expected_user]),
        "top1_preservation": float(
            (responses.argmax(1) == baseline.argmax(1)).float().mean().item()
        ),
        "mean_l1": float((responses - baseline).abs().sum(1).mean().item()),
    }


def pruning_parameters(model: nn.Module):
    return [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear)) and module.weight.numel() > 0
    ]


def apply_pruning(model: nn.Module, amount: float) -> float:
    parameters = pruning_parameters(model)
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=amount)
    zero = total = 0
    for module, name in parameters:
        tensor = getattr(module, name)
        zero += int((tensor == 0).sum().item())
        total += tensor.numel()
    return zero / total


def make_clean_loader(seed: int, sample_count: int, batch_size: int):
    from sifra import datasets

    transform = datasets.modelfamily_to_transforms["cifar"]["train"]
    trainset = datasets.CIFAR10(train=True, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(trainset), generator=generator)[:sample_count].tolist()
    return DataLoader(
        Subset(trainset, indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        generator=generator,
    )


def load_model(model_dir: Path, device: torch.device) -> nn.Module:
    from sifra.models import zoo

    return zoo.get_net("vgg16_bn", "cifar", str(model_dir), num_classes=10).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attack", choices=("pruning", "finetune"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--expected-user", default="user-0017")
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--clean-samples", type=int, default=5000)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    transfer_set = load_inputs(args.model_dir, args.budget)
    metadata = torch.load(
        args.model_dir / "sifra_v2_metadata.pt",
        map_location="cpu",
        weights_only=True,
    )
    baseline_model = load_model(args.model_dir, device)
    baseline = infer(baseline_model, transfer_set, device)
    baseline_accuracy = test_accuracy(baseline_model, device)
    del baseline_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = []
    if args.attack == "pruning":
        for amount in (0.1, 0.3, 0.5, 0.7, 0.9):
            model = load_model(args.model_dir, device)
            actual = apply_pruning(model, amount)
            responses = infer(model, transfer_set, device)
            rows.append(
                {
                    "level": amount,
                    "actual_sparsity": actual,
                    "test_accuracy": test_accuracy(model, device),
                    **verify(
                        responses,
                        baseline,
                        metadata,
                        args.secret,
                        args.expected_user,
                        args.candidate_count,
                    ),
                }
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        model = load_model(args.model_dir, device)
        loader = make_clean_loader(args.seed, args.clean_samples, 64)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
        )
        milestones = {0, 1, 5, 10}
        for epoch in range(0, 11):
            if epoch in milestones:
                responses = infer(model, transfer_set, device)
                rows.append(
                    {
                        "level": epoch,
                        "test_accuracy": test_accuracy(model, device),
                        **verify(
                            responses,
                            baseline,
                            metadata,
                            args.secret,
                            args.expected_user,
                            args.candidate_count,
                        ),
                    }
                )
            if epoch == 10:
                break
            model.train()
            for inputs, targets in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(inputs.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()

    report = {
        "version": "SIFRA-v2-model-removal",
        "attack": args.attack,
        "seed": args.seed,
        "model_dir": str(args.model_dir),
        "expected_user": args.expected_user,
        "baseline_test_accuracy": baseline_accuracy,
        "clean_samples": args.clean_samples if args.attack == "finetune" else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
