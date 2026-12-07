"""Evaluate native watermark success rates for Group A baselines.

DAWN is verified on the exact query-label pairs modified during extraction.
EWE, Composite, and MEA are verified with the trigger construction used by
the original NeurHT CIFAR-10 evaluation code.  Both raw trigger success and
the stricter success rate excluding clean-model target predictions are saved.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from sifra import datasets
from sifra.models import zoo
from sifra.utils.utils import samples_to_transferset
from sifra.utils.watermark_triggers import (
    apply_composite_patch,
    apply_ewe_patch,
)


TARGET_CLASS = 9


def load_model(model_dir: Path, device: torch.device) -> torch.nn.Module:
    pretrained_path = model_dir
    if model_dir.is_dir():
        preferred_checkpoint = model_dir / "checkpoint.pth.tar"
        if preferred_checkpoint.is_file():
            pretrained_path = preferred_checkpoint
    model = zoo.get_net(
        "vgg16_bn",
        "cifar",
        str(pretrained_path),
        num_classes=10,
    ).to(device)
    model.eval()
    return model


def predict(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> torch.Tensor:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions: list[torch.Tensor] = []
    with torch.no_grad():
        for inputs, _ in loader:
            outputs = model(inputs.to(device, non_blocking=True))
            predictions.append(outputs.argmax(dim=1).cpu())
    if not predictions:
        raise RuntimeError("watermark evaluation dataset is empty")
    return torch.cat(predictions)


def flatten_dawn_queries(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with path.open("rb") as stream:
        query_batches = pickle.load(stream)
    original_parts: list[torch.Tensor] = []
    protected_parts: list[torch.Tensor] = []
    for item in query_batches:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise RuntimeError("invalid DAWN query record")
        original, protected = item
        original_parts.append(torch.as_tensor(np.asarray(original)))
        protected_parts.append(torch.as_tensor(np.asarray(protected)))
    if not original_parts:
        raise RuntimeError("DAWN query log contains no predictions")
    return torch.cat(original_parts), torch.cat(protected_parts)


def dawn_report(
    model_dir: Path,
    budget: int,
    seed: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, object]:
    transfer_path = model_dir / "transferset.pickle"
    query_path = model_dir / "queries.pickle"
    samples = torch.load(transfer_path, map_location="cpu", weights_only=False)
    original, protected = flatten_dawn_queries(query_path)

    available = min(len(samples), len(original), len(protected), budget)
    if available != budget:
        raise RuntimeError(
            f"DAWN alignment failed: expected {budget}, found "
            f"samples={len(samples)}, original={len(original)}, protected={len(protected)}"
        )
    original_labels = original[:available].argmax(dim=1)
    protected_labels = protected[:available].argmax(dim=1)
    changed_indices = torch.nonzero(
        original_labels.ne(protected_labels), as_tuple=False
    ).flatten()
    if changed_indices.numel() == 0:
        raise RuntimeError("DAWN did not create any changed query-label pairs")

    transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
    transfer_set = samples_to_transferset(samples, budget=available, transform=transform)
    control_candidates = torch.nonzero(
        original_labels.eq(protected_labels) & original_labels.ne(TARGET_CLASS),
        as_tuple=False,
    ).flatten()
    if control_candidates.numel() < changed_indices.numel():
        raise RuntimeError(
            "insufficient unchanged non-target queries for balanced DAWN verification"
        )
    generator = torch.Generator().manual_seed(seed)
    control_indices = control_candidates[
        torch.randperm(control_candidates.numel(), generator=generator)[
            : changed_indices.numel()
        ]
    ]
    evaluation_indices = torch.cat([changed_indices, control_indices])
    selected_set = Subset(transfer_set, evaluation_indices.tolist())
    substitute = load_model(model_dir, device)
    evaluation_labels = predict(
        substitute, selected_set, device, batch_size, num_workers
    )
    changed_count = changed_indices.numel()
    substitute_labels = evaluation_labels[:changed_count]
    control_labels = evaluation_labels[changed_count:]
    watermark_labels = protected_labels[changed_indices]
    clean_labels = original_labels[changed_indices]
    inherited = substitute_labels.eq(watermark_labels)
    control_target = control_labels.eq(TARGET_CLASS)
    balanced_successes = int(inherited.sum() + control_target.sum())
    balanced_total = int(2 * changed_count)

    return {
        "method": "dawn",
        "definition": "balanced changed-query and benign-query DAWN watermark set",
        "budget": budget,
        "changed_query_samples": int(changed_count),
        "benign_control_samples": int(changed_count),
        "watermark_samples": balanced_total,
        "watermark_fraction_of_queries": float(changed_count / available),
        "reference_target_rate": float(clean_labels.eq(watermark_labels).float().mean()),
        "victim_watermark_success_rate": 0.5,
        "conditional_inheritance_rate": float(inherited.float().mean()),
        "benign_control_target_rate": float(control_target.float().mean()),
        "substitute_raw_trigger_success_rate": float(inherited.float().mean()),
        "watermark_success_rate": float(balanced_successes / balanced_total),
        "successes": balanced_successes,
    }


def cifar_trigger_tensors(method: str) -> tuple[torch.Tensor, torch.Tensor]:
    transform = datasets.modelfamily_to_transforms["cifar"]["test"]
    testset = datasets.CIFAR10(train=False, transform=transform, download=False)
    loader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=4)
    class_4: list[torch.Tensor] = []
    class_6: list[torch.Tensor] = []
    for inputs, labels in loader:
        if labels.eq(4).any():
            class_4.append(inputs[labels.eq(4)])
        if labels.eq(6).any():
            class_6.append(inputs[labels.eq(6)])
    samples_4 = torch.cat(class_4)
    samples_6 = torch.cat(class_6)

    if method == "ewe":
        triggers = apply_ewe_patch(samples_4)
    elif method in {"composite", "mea"}:
        count = min(500, len(samples_4), len(samples_6))
        triggers = apply_composite_patch(samples_4[:count], samples_6[:count])
    else:
        raise ValueError(f"unsupported static watermark method: {method}")
    targets = torch.full((len(triggers),), TARGET_CLASS, dtype=torch.long)
    return triggers, targets


def static_report(
    method: str,
    model_dir: Path,
    victim_dir: Path,
    reference_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, object]:
    triggers, targets = cifar_trigger_tensors(method)
    trigger_set = TensorDataset(triggers, targets)
    substitute = load_model(model_dir, device)
    victim = load_model(victim_dir, device)
    reference = load_model(reference_dir, device)

    substitute_labels = predict(
        substitute, trigger_set, device, batch_size, num_workers
    )
    victim_labels = predict(victim, trigger_set, device, batch_size, num_workers)
    reference_labels = predict(reference, trigger_set, device, batch_size, num_workers)
    reference_is_target = reference_labels.eq(targets)
    substitute_is_target = substitute_labels.eq(targets)
    victim_is_target = victim_labels.eq(targets)
    substitute_exclusive = substitute_is_target & ~reference_is_target
    victim_exclusive = victim_is_target & ~reference_is_target

    return {
        "method": method,
        "definition": "target-class success excluding clean-model target predictions",
        "target_class": TARGET_CLASS,
        "watermark_samples": len(trigger_set),
        "reference_target_rate": float(reference_is_target.float().mean()),
        "victim_raw_trigger_success_rate": float(victim_is_target.float().mean()),
        "victim_watermark_success_rate": float(victim_exclusive.float().mean()),
        "substitute_raw_trigger_success_rate": float(
            substitute_is_target.float().mean()
        ),
        "watermark_success_rate": float(substitute_exclusive.float().mean()),
        "successes": int(substitute_exclusive.sum()),
    }


def victim_only_report(
    method: str,
    victim_dir: Path,
    reference_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, object]:
    triggers, targets = cifar_trigger_tensors(method)
    trigger_set = TensorDataset(triggers, targets)
    victim = load_model(victim_dir, device)
    reference = load_model(reference_dir, device)
    victim_labels = predict(victim, trigger_set, device, batch_size, num_workers)
    reference_labels = predict(
        reference, trigger_set, device, batch_size, num_workers
    )
    victim_is_target = victim_labels.eq(targets)
    reference_is_target = reference_labels.eq(targets)
    victim_exclusive = victim_is_target & ~reference_is_target
    return {
        "method": method,
        "definition": "watermarked-victim preflight excluding clean-model target predictions",
        "target_class": TARGET_CLASS,
        "watermark_samples": len(trigger_set),
        "reference_target_rate": float(reference_is_target.float().mean()),
        "victim_raw_trigger_success_rate": float(victim_is_target.float().mean()),
        "victim_watermark_success_rate": float(victim_exclusive.float().mean()),
        "successes": int(victim_exclusive.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("dawn", "ewe", "composite", "mea"), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--victim-dir", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--victim-only", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    if args.victim_only:
        if args.method == "dawn":
            parser.error("--victim-only is only supported for static watermarks")
        if args.victim_dir is None or args.reference_dir is None:
            parser.error("--victim-dir and --reference-dir are required")
        report = victim_only_report(
            args.method,
            args.victim_dir,
            args.reference_dir,
            device,
            args.batch_size,
            args.num_workers,
        )
    elif args.method == "dawn":
        if args.model_dir is None:
            parser.error("--model-dir is required for DAWN")
        report = dawn_report(
            args.model_dir,
            args.budget,
            args.seed,
            device,
            args.batch_size,
            args.num_workers,
        )
    else:
        if args.model_dir is None or args.victim_dir is None or args.reference_dir is None:
            parser.error("--model-dir, --victim-dir and --reference-dir are required")
        report = static_report(
            args.method,
            args.model_dir,
            args.victim_dir,
            args.reference_dir,
            device,
            args.batch_size,
            args.num_workers,
        )

    if args.output is not None:
        output = args.output
    elif args.victim_only:
        output = args.victim_dir / "victim_wsr.json"
    else:
        output = args.model_dir / "baseline_wsr.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
