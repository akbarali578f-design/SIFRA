"""Verify SIFRA v2 fingerprints in transfer labels or a trained substitute."""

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
from sifra.victim.sifra_fingerprint_v2 import (
    FingerprintCodebook,
    FingerprintVerifier,
    class_conditional_layout,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--payload-bits", type=int, default=40)
    parser.add_argument("--bits-per-class", type=int, default=4)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--source", choices=("transfer", "substitute"), default="substitute")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Record attribution outcomes without treating a negative result as a runtime error.",
    )
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    transfer_path = args.model_dir / "transferset.pickle"
    samples = torch.load(transfer_path, map_location="cpu", weights_only=False)
    if len(samples) < args.budget:
        raise RuntimeError(f"expected {args.budget} samples, found {len(samples)}")

    metadata_path = args.model_dir / "sifra_v2_metadata.pt"
    if args.source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[: args.budget]]).cpu()
        slots, pairs = class_conditional_layout(
            responses,
            args.payload_bits,
            args.secret,
            bits_per_class=args.bits_per_class,
        )
        top1 = responses.argmax(dim=1)
        torch.save(
            {
                "version": 3,
                "payload_bits": args.payload_bits,
                "bits_per_class": args.bits_per_class,
                "slots": slots.cpu(),
                "carrier_pairs": pairs.cpu(),
                "top1": top1.cpu(),
            },
            metadata_path,
        )
        print(f"saved SIFRA v2 metadata: {metadata_path}")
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
        parts = []
        with torch.no_grad():
            for inputs, _ in loader:
                parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
        responses = torch.cat(parts)
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"missing {metadata_path}; run transfer verification first"
            )
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        if not isinstance(metadata, dict) or metadata.get("version") != 3:
            raise RuntimeError("invalid or obsolete SIFRA v2 metadata")
        if metadata.get("payload_bits") != args.payload_bits:
            raise RuntimeError("payload length does not match saved metadata")
        if metadata.get("bits_per_class") != args.bits_per_class:
            raise RuntimeError("bits-per-class does not match saved metadata")
        slots = metadata["slots"][: len(responses)]
        pairs = metadata["carrier_pairs"][: len(responses)]
        top1 = metadata["top1"][: len(responses)]

    occupied_slots = int(slots.unique().numel())
    class_counts = torch.bincount(top1, minlength=responses.shape[1]).tolist()
    minimum_trials = args.minimum_trials
    if minimum_trials <= 0:
        raise ValueError("minimum-trials must be positive")
    if occupied_slots < minimum_trials:
        raise RuntimeError(
            f"insufficient code coverage: {occupied_slots}/{args.payload_bits}"
        )

    codebook = FingerprintCodebook(args.secret, args.payload_bits)
    verifier = FingerprintVerifier(
        codebook,
        alpha=1e-3,
        minimum_trials=minimum_trials,
        minimum_score_gap=0.03,
    )
    candidates = [f"user-{index:04d}" for index in range(args.candidate_count)]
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
    expected_rank = None
    if args.expected_user is not None:
        expected_rank = ranked.index(args.expected_user) + 1
    report = {
        "version": "SIFRA-v2",
        "budget": args.budget,
        "source": args.source,
        "payload_bits": args.payload_bits,
        "bits_per_class": args.bits_per_class,
        "occupied_slots": occupied_slots,
        "class_counts": class_counts,
        "candidate_count": args.candidate_count,
        "expected_user": args.expected_user,
        "expected_user_rank": expected_rank,
        "accepted": result.accepted,
        "attributed_user": result.user_id,
        "score_gap": result.score_gap,
        "top_candidates": [
            {"user_id": user_id, **asdict(result.evidence[user_id])}
            for user_id in ranked[:10]
        ],
    }
    if args.expected_user is not None:
        report["expected_user_evidence"] = asdict(result.evidence[args.expected_user])

    result_path = args.model_dir / f"sifra_v2_{args.source}_verification.json"
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {result_path}")

    if args.report_only:
        print("SIFRA v2 attribution outcome recorded (report-only mode)")
        return

    if args.expected_user is None:
        if result.accepted:
            raise RuntimeError(f"control produced false attribution: {result.user_id}")
        print(f"SIFRA v2 control correctly rejected {args.source} attribution")
    elif not result.accepted or result.user_id != args.expected_user:
        raise RuntimeError(
            f"SIFRA v2 fingerprint did not survive: expected={args.expected_user}, "
            f"rank={expected_rank}, attributed={result.user_id}"
        )
    else:
        print(f"SIFRA v2 {args.source} verification: OK")


if __name__ == "__main__":
    main()
