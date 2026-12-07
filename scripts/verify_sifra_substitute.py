"""Verify whether a SIFRA fingerprint survived substitute-model training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sifra import datasets
from sifra.models import zoo
from sifra.utils.utils import samples_to_transferset
from sifra.victim.sifra_fingerprint import (
    FingerprintCodebook,
    FingerprintVerifier,
    carrier_pairs,
    semantic_slots,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--payload-bits", type=int, default=32)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--source", choices=("transfer", "substitute"), default="substitute")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    transfer_path = args.model_dir / "transferset.pickle"
    samples = torch.load(transfer_path, map_location="cpu", weights_only=False)
    if len(samples) < args.budget:
        raise RuntimeError(f"expected {args.budget} transfer samples, found {len(samples)}")

    if args.source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[: args.budget]]).cpu()
        slots = semantic_slots(responses, args.payload_bits, args.secret).cpu()
        pair_indices = carrier_pairs(responses).cpu()
        slot_path = args.model_dir / "fingerprint_slots.pt"
        torch.save(
            {
                "version": 2,
                "payload_bits": args.payload_bits,
                "slots": slots,
                "carrier_pairs": pair_indices,
            },
            slot_path,
        )
        print(f"saved fingerprint metadata: {slot_path}")
    else:
        transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
        transfer_set = samples_to_transferset(samples, budget=args.budget, transform=transform)
        loader = DataLoader(transfer_set, batch_size=64, shuffle=False, num_workers=4)

        model = zoo.get_net(
            "vgg16_bn",
            "cifar",
            str(args.model_dir),
            num_classes=10,
        ).to(device)
        model.eval()

        response_parts = []
        with torch.no_grad():
            for inputs, _ in loader:
                response_parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
        responses = torch.cat(response_parts)
        slot_path = args.model_dir / "fingerprint_slots.pt"
        if not slot_path.is_file():
            raise FileNotFoundError(
                f"missing semantic-slot sidecar: {slot_path}; "
                "run transfer-label verification first"
            )
        metadata = torch.load(slot_path, map_location="cpu", weights_only=True)
        if not isinstance(metadata, dict) or metadata.get("version") != 2:
            raise RuntimeError(
                f"legacy fingerprint sidecar: {slot_path}; "
                "rerun transfer-label verification to generate fixed carrier pairs"
            )
        if metadata.get("payload_bits") != args.payload_bits:
            raise RuntimeError(
                f"payload mismatch: sidecar={metadata.get('payload_bits')}, "
                f"requested={args.payload_bits}"
            )
        slots = metadata["slots"]
        pair_indices = metadata["carrier_pairs"]
        if slots.numel() < len(responses):
            raise RuntimeError(
                f"slot sidecar has {slots.numel()} entries for {len(responses)} responses"
            )
        slots = slots[: len(responses)]
        if pair_indices.shape[0] < len(responses):
            raise RuntimeError(
                f"carrier sidecar has {pair_indices.shape[0]} entries for "
                f"{len(responses)} responses"
            )
        pair_indices = pair_indices[: len(responses)]

    codebook = FingerprintCodebook(args.secret, payload_bits=args.payload_bits)
    occupied_slots = int(slots.unique().numel())
    minimum_trials = min(args.payload_bits, 32)
    if occupied_slots < minimum_trials:
        raise RuntimeError(
            f"insufficient semantic-slot coverage: {occupied_slots}/{args.payload_bits}; "
            f"at least {minimum_trials} occupied slots are required"
        )
    candidates = [f"user-{index:04d}" for index in range(args.candidate_count)]
    verifier = FingerprintVerifier(
        codebook,
        alpha=1e-6,
        minimum_trials=minimum_trials,
        minimum_score_gap=0.05,
    )
    result = verifier.attribute(
        responses,
        slots,
        candidates,
        carrier_pair_indices=pair_indices,
    )
    ranked = sorted(
        result.evidence,
        key=lambda user_id: result.evidence[user_id].score,
        reverse=True,
    )
    top_candidates = [
        {"user_id": user_id, **asdict(result.evidence[user_id])}
        for user_id in ranked[:10]
    ]
    report = {
        "budget": args.budget,
        "source": args.source,
        "payload_bits": args.payload_bits,
        "occupied_slots": occupied_slots,
        "carrier_pair_count": int(pair_indices.shape[0]),
        "candidate_count": args.candidate_count,
        "expected_user": args.expected_user,
        "accepted": result.accepted,
        "attributed_user": result.user_id,
        "score_gap": result.score_gap,
        "top_candidates": top_candidates,
    }
    if args.expected_user is not None:
        report["expected_user_evidence"] = asdict(result.evidence[args.expected_user])

    result_path = args.model_dir / f"fingerprint_{args.source}_verification.json"
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {result_path}")

    if args.expected_user is None:
        if result.accepted:
            raise RuntimeError(f"control model produced false attribution: {result.user_id}")
        print(f"HoneyTunnel control correctly rejected {args.source} attribution")
    else:
        if not result.accepted or result.user_id != args.expected_user:
            raise RuntimeError(
                f"fingerprint did not survive: expected={args.expected_user}, "
                f"attributed={result.user_id}"
            )
        print(f"SIFRA {args.source} fingerprint verification: OK")


if __name__ == "__main__":
    main()
