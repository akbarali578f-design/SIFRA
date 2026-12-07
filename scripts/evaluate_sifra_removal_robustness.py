"""Evaluate SIFRA attribution after output-level fingerprint removal attacks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


ATTACK_LEVELS = {
    "rounding": (4.0, 3.0, 2.0, 1.0, 0.0),
    "topk": (5.0, 3.0, 2.0, 1.0),
    "temperature": (0.5, 0.75, 1.5, 2.0, 5.0),
    "noise": (1e-4, 5e-4, 1e-3, 5e-3, 1e-2),
}


def normalize_probabilities(
    probabilities: torch.Tensor,
    fallback_top1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    probabilities = probabilities.clamp_min(0.0)
    totals = probabilities.sum(dim=1, keepdim=True)
    if fallback_top1 is None:
        fallback_top1 = probabilities.argmax(dim=1)
    fallback = F.one_hot(
        fallback_top1, probabilities.shape[1]
    ).to(probabilities.dtype)
    return torch.where(totals > 0.0, probabilities / totals.clamp_min(1e-12), fallback)


def transform_probabilities(
    probabilities: torch.Tensor,
    attack: str,
    level: float,
    *,
    seed: int = 0,
) -> torch.Tensor:
    if attack == "rounding":
        scale = float(10 ** int(level))
        transformed = torch.round(probabilities * scale) / scale
    elif attack == "topk":
        k = int(level)
        if not 1 <= k <= probabilities.shape[1]:
            raise ValueError(f"top-k must be in [1, {probabilities.shape[1]}]")
        indices = probabilities.topk(k, dim=1).indices
        mask = torch.zeros_like(probabilities).scatter_(1, indices, 1.0)
        transformed = probabilities * mask
    elif attack == "temperature":
        if level <= 0.0:
            raise ValueError("temperature must be positive")
        transformed = F.softmax(probabilities.clamp_min(1e-12).log() / level, dim=1)
    elif attack == "noise":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            probabilities.shape,
            generator=generator,
            dtype=probabilities.dtype,
            device="cpu",
        ).to(probabilities.device)
        transformed = probabilities + level * noise
    else:
        raise ValueError(f"unsupported attack: {attack}")
    return normalize_probabilities(transformed, probabilities.argmax(dim=1))


def load_responses(
    model_dir: Path,
    source: str,
    budget: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    from sifra import datasets
    from sifra.models import zoo
    from sifra.utils.utils import samples_to_transferset

    samples = torch.load(
        model_dir / "transferset.pickle",
        map_location="cpu",
        weights_only=False,
    )
    if len(samples) < budget:
        raise RuntimeError(f"expected {budget} transfer samples, found {len(samples)}")
    metadata = torch.load(
        model_dir / "sifra_v2_metadata.pt",
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(metadata, dict) or metadata.get("version") != 3:
        raise RuntimeError("missing or obsolete SIFRA v2 metadata")

    if source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[:budget]]).float()
    else:
        transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
        transfer_set = samples_to_transferset(samples, budget=budget, transform=transform)
        loader = DataLoader(transfer_set, batch_size=128, shuffle=False, num_workers=4)
        model = zoo.get_net(
            "vgg16_bn", "cifar", str(model_dir), num_classes=10
        ).to(device)
        model.eval()
        parts = []
        with torch.no_grad():
            for inputs, _ in loader:
                parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
        responses = torch.cat(parts)
    return responses.cpu(), metadata


def attribution_record(
    responses: torch.Tensor,
    baseline: torch.Tensor,
    metadata: dict,
    candidates: Iterable[str],
    expected_user: str,
    secret: str,
    candidate_count: int,
) -> dict:
    from sifra.victim.sifra_fingerprint_v2 import (
        FingerprintCodebook,
        FingerprintVerifier,
    )

    slots = metadata["slots"][: len(responses)]
    pairs = metadata["carrier_pairs"][: len(responses)]
    verifier = FingerprintVerifier(
        FingerprintCodebook(secret, int(metadata["payload_bits"])),
        alpha=1e-3,
        minimum_trials=30,
        minimum_score_gap=0.03,
    )
    result = verifier.attribute(
        responses,
        slots,
        candidates,
        carrier_pair_indices=pairs,
    )
    ranked = sorted(
        result.evidence,
        key=lambda user_id: result.evidence[user_id].score,
        reverse=True,
    )
    expected = result.evidence[expected_user]
    return {
        "accepted": result.accepted,
        "attributed_user": result.user_id,
        "expected_user_rank": ranked.index(expected_user) + 1,
        "score_gap": result.score_gap,
        "expected_user_evidence": asdict(expected),
        "top1_preservation": float(
            (responses.argmax(1) == baseline.argmax(1)).float().mean().item()
        ),
        "mean_l1": float((responses - baseline).abs().sum(1).mean().item()),
        "mean_l2": float(torch.linalg.vector_norm(responses - baseline, dim=1).mean().item()),
        "simplex_max_error": float((responses.sum(1) - 1.0).abs().max().item()),
        "candidate_count": candidate_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attack", choices=tuple(ATTACK_LEVELS), required=True)
    parser.add_argument("--source", choices=("transfer", "substitute"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--expected-user", default="user-0017")
    parser.add_argument("--secret", required=True)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    baseline, metadata = load_responses(args.model_dir, args.source, args.budget, device)
    candidates = [f"user-{index:04d}" for index in range(args.candidate_count)]
    rows = []
    for index, level in enumerate(ATTACK_LEVELS[args.attack]):
        transformed = transform_probabilities(
            baseline, args.attack, level, seed=args.seed * 100 + index
        )
        rows.append(
            {
                "level": level,
                **attribution_record(
                    transformed,
                    baseline,
                    metadata,
                    candidates,
                    args.expected_user,
                    args.secret,
                    args.candidate_count,
                ),
            }
        )

    report = {
        "version": "SIFRA-v2-output-removal",
        "attack": args.attack,
        "source": args.source,
        "seed": args.seed,
        "model_dir": str(args.model_dir),
        "expected_user": args.expected_user,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
