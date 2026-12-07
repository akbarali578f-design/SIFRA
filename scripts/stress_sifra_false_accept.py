"""Stress-test false attribution on unencoded transfer and substitute outputs."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from sifra.victim.sifra_fingerprint_v2 import class_conditional_layout
from evaluate_sifra_attribution_scale import (
    aggregate_slots,
    attribute_fast,
    load_responses,
)


def wilson_upper(successes: int, trials: int, z: float = 1.96) -> float:
    if trials <= 0:
        return 1.0
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = rate + z * z / (2.0 * trials)
    margin = z * math.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials))
    return min(1.0, (center + margin) / denominator)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    report = {
        "version": "SIFRA-v2-null-stress",
        "model_dir": str(args.model_dir),
        "seed": args.seed,
        "trials_per_source": args.trials,
        "candidate_count": args.candidate_count,
        "budget": args.budget,
        "sources": {},
    }

    transfer_responses = load_responses(
        args.model_dir, args.budget, "transfer", device
    )
    for source in ("transfer", "substitute"):
        started = time.perf_counter()
        responses = (
            transfer_responses
            if source == "transfer"
            else load_responses(args.model_dir, args.budget, source, device)
        )
        outcomes = []
        for trial in range(args.trials):
            secret = f"sifra-null-stress-S{args.seed}-T{trial:04d}"
            # The API query labels define the layout used to verify the same
            # query images in a substitute model.
            slots, pairs = class_conditional_layout(
                transfer_responses, 40, secret, bits_per_class=4
            )
            slot_observed, occupied = aggregate_slots(
                responses, slots, pairs, 40
            )
            result = attribute_fast(
                slot_observed,
                occupied,
                secret,
                40,
                args.candidate_count,
                None,
            )
            outcomes.append(
                {
                    "trial": trial,
                    "accepted": result["accepted"],
                    "attributed_user": result["attributed_user"],
                    "best_scoring_user": result["best_scoring_user"],
                    "score_gap": result["score_gap"],
                    "best_evidence": result["best_evidence"],
                }
            )
        false_accepts = sum(item["accepted"] for item in outcomes)
        report["sources"][source] = {
            "trials": args.trials,
            "false_accepts": false_accepts,
            "false_accept_rate": false_accepts / args.trials,
            "wilson_95_upper": wilson_upper(false_accepts, args.trials),
            "seconds": time.perf_counter() - started,
            "outcomes": outcomes,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "sources": {
        key: {name: value for name, value in source.items() if name != "outcomes"}
        for key, source in report["sources"].items()
    }}, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
