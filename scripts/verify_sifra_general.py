"""Verify SIFRA for arbitrary class counts and substitute architectures."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--source", choices=("transfer", "substitute"), default="substitute")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--model-arch", default="vgg16_bn")
    parser.add_argument("--test-dataset", default="CIFAR10")
    parser.add_argument("--queryset", default="TinyImageNet200")
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--payload-bits", type=int, required=True)
    parser.add_argument("--bits-per-class", type=int, default=4)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--minimum-score-gap", type=float, default=0.03)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Directory for SIFRA metadata and reports; defaults to model_dir.",
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    artifact_dir = args.artifact_dir or args.model_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda:{}".format(args.device_id) if torch.cuda.is_available() else "cpu"
    )
    samples = torch.load(
        args.model_dir / "transferset.pickle",
        map_location="cpu",
        weights_only=False,
    )
    if len(samples) < args.budget:
        raise RuntimeError(
            "expected {} samples, found {}".format(args.budget, len(samples))
        )
    num_classes = int(samples[0][1].numel())
    expected_payload = num_classes * args.bits_per_class
    if args.payload_bits != expected_payload:
        raise ValueError(
            "payload_bits must equal classes * bits_per_class ({} != {})".format(
                args.payload_bits, expected_payload
            )
        )

    metadata_path = artifact_dir / "sifra_general_metadata.pt"
    if args.source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[: args.budget]]).float()
        slots, pairs = class_conditional_layout(
            responses,
            args.payload_bits,
            args.secret,
            bits_per_class=args.bits_per_class,
        )
        metadata = {
            "version": 1,
            "payload_bits": args.payload_bits,
            "bits_per_class": args.bits_per_class,
            "num_classes": num_classes,
            "slots": slots.cpu(),
            "carrier_pairs": pairs.cpu(),
            "top1": responses.argmax(1).cpu(),
        }
        torch.save(metadata, metadata_path)
        print("saved SIFRA general metadata: {}".format(metadata_path))
    else:
        if not metadata_path.is_file():
            raise FileNotFoundError(
                "missing {}; run transfer verification first".format(metadata_path)
            )
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        if metadata.get("version") != 1 or metadata.get("num_classes") != num_classes:
            raise RuntimeError("invalid SIFRA general metadata")
        query_family = datasets.dataset_to_modelfamily[args.queryset]
        transform = datasets.modelfamily_to_transforms[query_family]["test"]
        transfer_set = samples_to_transferset(
            samples, budget=args.budget, transform=transform
        )
        loader = DataLoader(
            transfer_set, batch_size=128, shuffle=False, num_workers=4
        )
        model_family = datasets.dataset_to_modelfamily[args.test_dataset]
        model = zoo.get_net(
            args.model_arch,
            model_family,
            str(args.model_dir),
            num_classes=num_classes,
        ).to(device)
        model.eval()
        parts = []
        with torch.no_grad():
            for inputs, _ in loader:
                parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
        responses = torch.cat(parts)
        slots = metadata["slots"][: len(responses)]
        pairs = metadata["carrier_pairs"][: len(responses)]

    verifier = FingerprintVerifier(
        FingerprintCodebook(args.secret, args.payload_bits),
        alpha=1e-3,
        minimum_trials=args.minimum_trials,
        minimum_score_gap=args.minimum_score_gap,
    )
    candidates = ["user-{:04d}".format(index) for index in range(args.candidate_count)]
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
        "version": "SIFRA-general-v1",
        "source": args.source,
        "evaluated_model_dir": str(args.model_dir),
        "model_arch": args.model_arch,
        "test_dataset": args.test_dataset,
        "queryset": args.queryset,
        "budget": args.budget,
        "num_classes": num_classes,
        "payload_bits": args.payload_bits,
        "occupied_slots": int(slots.unique().numel()),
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
    output = artifact_dir / "sifra_general_{}_verification.json".format(args.source)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved: {}".format(output))

    if args.report_only:
        return
    if args.expected_user is None and result.accepted:
        raise RuntimeError("control produced false attribution")
    if args.expected_user is not None and (
        not result.accepted or result.user_id != args.expected_user
    ):
        raise RuntimeError("expected user was not correctly attributed")


if __name__ == "__main__":
    main()
