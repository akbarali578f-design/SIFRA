"""Short SIFRA innovation pilots run before model-extraction training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from sifra.datasets import CIFAR10, modelfamily_to_transforms
from sifra.victim.honeytunnel_cifar10 import HoneyTunnel
from sifra.victim.sifra_fingerprint import (
    FingerprintVerifier,
    PosteriorFingerprintEncoder,
    carrier_pairs,
    semantic_slots,
)
from sifra.victim.sifra_wrapper import SIFRA


PROJECT_DIR = Path(__file__).resolve().parents[1]
VICTIM_DIR = PROJECT_DIR / "models/victim/CIFAR10-vgg16_bn-native-formal-201879"
TEST_SECRET = "sifra-pilot-test-only-not-for-production"
PAYLOAD_BITS = 32


def load_honeytunnel_outputs(samples: int, device: torch.device):
    sifra = SIFRA.from_modeldir(
        str(VICTIM_DIR),
        device=device,
        out_path=None,
        fingerprint_secret=TEST_SECRET,
        payload_bits=PAYLOAD_BITS,
        mix_strength=0.15,
        base_rate=0.10,
        risk_gain=0.90,
        min_risk=0.0,
    )
    dataset = CIFAR10(
        train=False,
        transform=modelfamily_to_transforms["cifar"]["test"],
        download=False,
    )
    inputs = torch.stack([dataset[index][0] for index in range(samples)])

    protected_parts = []
    original_parts = []
    for start in range(0, samples, 32):
        batch = inputs[start : start + 32].to(device)
        with torch.no_grad():
            protected, original = HoneyTunnel.__call__(
                sifra,
                batch,
                stat=False,
                return_origin=True,
            )
        protected_parts.append(protected.cpu())
        original_parts.append(original.cpu())

    protected = torch.cat(protected_parts)
    original = torch.cat(original_parts)
    risk = sifra._fingerprint_gate(original, protected)
    return sifra.codebook, protected, original, risk


def posterior_metrics(reference: torch.Tensor, output: torch.Tensor):
    return {
        "mean_l1": float((output - reference).abs().sum(dim=1).mean().item()),
        "mean_l2": float((output - reference).norm(p=2, dim=1).mean().item()),
        "top1_preservation": float(
            (output.argmax(dim=1) == reference.argmax(dim=1)).float().mean().item()
        ),
        "simplex_max_error": float((output.sum(dim=1) - 1.0).abs().max().item()),
    }


def compact_attribution(result):
    best = result.evidence[result.user_id] if result.user_id is not None else None
    return {
        "accepted": result.accepted,
        "user_id": result.user_id,
        "score_gap": result.score_gap,
        "best_evidence": asdict(best) if best is not None else None,
    }


def run_strength(out_dir: Path, device: torch.device):
    codebook, protected, _, risk = load_honeytunnel_outputs(1024, device)
    slots = semantic_slots(protected, PAYLOAD_BITS, TEST_SECRET)
    pair_indices = carrier_pairs(protected)
    actual_user = "user-0017"
    candidates = [f"user-{index:04d}" for index in range(256)]
    verifier = FingerprintVerifier(codebook, alpha=1e-6, minimum_trials=20)

    report = {}
    for strength in (0.02, 0.05, 0.10, 0.15, 0.25):
        encoder = PosteriorFingerprintEncoder(mix_strength=strength)
        output = encoder.encode(
            protected,
            codebook.codeword(actual_user),
            slots,
            risk=risk,
            carrier_pair_indices=pair_indices,
        )
        result = verifier.attribute(
            output,
            slots,
            candidates,
            carrier_pair_indices=pair_indices,
        )
        report[strength] = {
            **posterior_metrics(protected, output),
            "attribution": compact_attribution(result),
        }
    return report


def run_scale(out_dir: Path, device: torch.device):
    del out_dir
    codebook, protected, _, risk = load_honeytunnel_outputs(512, device)
    slots = semantic_slots(protected, PAYLOAD_BITS, TEST_SECRET)
    pair_indices = carrier_pairs(protected)
    encoder = PosteriorFingerprintEncoder(mix_strength=0.15)
    verifier = FingerprintVerifier(codebook, alpha=1e-6, minimum_trials=20)
    actual_users = [f"user-{index:04d}" for index in range(20)]

    report = {}
    for candidate_count in (10, 100, 1000):
        candidates = [f"user-{index:04d}" for index in range(candidate_count)]
        tested_users = [user_id for user_id in actual_users if user_id in candidates]
        correct = 0
        accepted = 0
        for user_id in tested_users:
            output = encoder.encode(
                protected,
                codebook.codeword(user_id),
                slots,
                risk=risk,
                carrier_pair_indices=pair_indices,
            )
            result = verifier.attribute(
                output,
                slots,
                candidates,
                carrier_pair_indices=pair_indices,
            )
            accepted += int(result.accepted)
            correct += int(result.user_id == user_id)

        null_result = verifier.attribute(
            protected,
            slots,
            candidates,
            carrier_pair_indices=pair_indices,
        )
        report[candidate_count] = {
            "tested_users": len(tested_users),
            "accepted": accepted,
            "correct": correct,
            "attribution_accuracy": correct / len(tested_users),
            "unencoded_false_accept": null_result.accepted,
            "unencoded_attributed_user": null_result.user_id,
        }
    return report


def normalize(probabilities: torch.Tensor):
    probabilities = probabilities.clamp_min(0.0)
    return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)


def run_robustness(out_dir: Path, device: torch.device):
    del out_dir
    codebook, protected, _, risk = load_honeytunnel_outputs(1024, device)
    slots = semantic_slots(protected, PAYLOAD_BITS, TEST_SECRET)
    pair_indices = carrier_pairs(protected)
    actual_user = "user-0017"
    candidates = [f"user-{index:04d}" for index in range(256)]
    encoder = PosteriorFingerprintEncoder(mix_strength=0.15)
    encoded = encoder.encode(
        protected,
        codebook.codeword(actual_user),
        slots,
        risk=risk,
        carrier_pair_indices=pair_indices,
    )

    generator = torch.Generator().manual_seed(42)
    noisy = normalize(encoded + 1e-3 * torch.randn(encoded.shape, generator=generator))
    variants = {
        "clean": encoded,
        "round_3": normalize(torch.round(encoded * 1000.0) / 1000.0),
        "round_2": normalize(torch.round(encoded * 100.0) / 100.0),
        "noise_1e-3": noisy,
    }
    for topk in (5, 3):
        values, indices = encoded.topk(topk, dim=1)
        truncated = torch.zeros_like(encoded).scatter(1, indices, values)
        variants[f"top_{topk}"] = normalize(truncated)

    verifier = FingerprintVerifier(codebook, alpha=1e-6, minimum_trials=20)
    report = {}
    for name, output in variants.items():
        result = verifier.attribute(
            output,
            slots,
            candidates,
            carrier_pair_indices=pair_indices,
        )
        report[name] = {
            **posterior_metrics(protected, output),
            "attribution": compact_attribution(result),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("strength", "scale", "robustness"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(42)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runners = {
        "strength": run_strength,
        "scale": run_scale,
        "robustness": run_robustness,
    }
    report = runners[args.experiment](args.out_dir, device)
    result_path = args.out_dir / "result.json"
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {result_path}")
    print(f"SIFRA {args.experiment} pilot: OK")


if __name__ == "__main__":
    main()
