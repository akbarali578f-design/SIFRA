"""Verify the 3-logical-bit/4-physical-carrier SIFRA-AR configuration."""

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
from sifra.victim.sifra_fingerprint_v2 import FingerprintCodebook, FingerprintVerifier
from sifra.victim.sifra_redundant import redundant_class_conditional_layout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--source", choices=("transfer", "substitute"), default="substitute")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--model-arch", default="resnet18")
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--minimum-score-gap", type=float, default=0.03)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:{}".format(args.device_id) if torch.cuda.is_available() else "cpu")
    samples = torch.load(args.model_dir / "transferset.pickle", map_location="cpu", weights_only=False)
    if len(samples) < args.budget:
        raise RuntimeError("expected {} samples, found {}".format(args.budget, len(samples)))
    payload_bits = int(samples[0][1].numel()) * 3
    metadata_path = args.model_dir / "sifra_ar_metadata.pt"
    if args.source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[: args.budget]]).float()
        slots, pairs = redundant_class_conditional_layout(responses, payload_bits, args.secret)
        torch.save({"version": 1, "payload_bits": payload_bits, "slots": slots.cpu(), "carrier_pairs": pairs.cpu()}, metadata_path)
    else:
        if not metadata_path.is_file():
            raise FileNotFoundError("missing {}; run transfer verification first".format(metadata_path))
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        if metadata.get("version") != 1 or metadata.get("payload_bits") != payload_bits:
            raise RuntimeError("invalid SIFRA-AR metadata")
        transform = datasets.modelfamily_to_transforms[datasets.dataset_to_modelfamily["TinyImageNet200"]]["test"]
        loader = DataLoader(samples_to_transferset(samples, budget=args.budget, transform=transform), batch_size=128, shuffle=False, num_workers=4)
        model = zoo.get_net(args.model_arch, "cifar", str(args.model_dir), num_classes=int(samples[0][1].numel())).to(device)
        model.eval()
        with torch.no_grad():
            responses = torch.cat([F.softmax(model(inputs.to(device)), dim=1).cpu() for inputs, _ in loader])
        slots, pairs = metadata["slots"][: len(responses)], metadata["carrier_pairs"][: len(responses)]

    verifier = FingerprintVerifier(FingerprintCodebook(args.secret, payload_bits), alpha=1e-3, minimum_trials=args.minimum_trials, minimum_score_gap=args.minimum_score_gap)
    candidates = ["user-{:04d}".format(index) for index in range(args.candidate_count)]
    result = verifier.attribute(responses, slots, candidates, carrier_pair_indices=pairs)
    ranked = sorted(result.evidence, key=lambda user_id: result.evidence[user_id].score, reverse=True)
    expected_rank = ranked.index(args.expected_user) + 1 if args.expected_user is not None else None
    report = {
        "version": "SIFRA-AR-v2", "source": args.source, "model_arch": args.model_arch,
        "budget": args.budget, "logical_payload_bits": payload_bits,
        "physical_bits_per_class": 4, "logical_bits_per_class": 3,
        "occupied_logical_slots": int(slots.unique().numel()), "candidate_count": args.candidate_count,
        "expected_user": args.expected_user, "expected_user_rank": expected_rank,
        "accepted": result.accepted, "attributed_user": result.user_id, "score_gap": result.score_gap,
        "top_candidates": [{"user_id": user_id, **asdict(result.evidence[user_id])} for user_id in ranked[:10]],
    }
    if args.expected_user is not None:
        report["expected_user_evidence"] = asdict(result.evidence[args.expected_user])
    output = args.model_dir / "sifra_ar_{}_verification.json".format(args.source)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved:", output)
    if args.report_only:
        return
    if args.expected_user is None and result.accepted:
        raise RuntimeError("control produced false attribution")
    if args.expected_user is not None and (not result.accepted or result.user_id != args.expected_user):
        raise RuntimeError("expected user was not correctly attributed")


if __name__ == "__main__":
    main()
