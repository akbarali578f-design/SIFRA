"""Efficiently evaluate SIFRA attribution at large candidate-pool sizes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sifra import datasets
from sifra.models import zoo
from sifra.utils.utils import samples_to_transferset
from sifra.victim.sifra_fingerprint_v2 import (
    FingerprintCodebook,
    class_conditional_layout,
)


def binomial_tail(successes: int, trials: int) -> float:
    if successes <= 0:
        return 1.0
    if successes > trials:
        return 0.0
    probability = math.exp(
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        - trials * math.log(2.0)
    )
    tail = probability
    for value in range(successes, trials):
        probability *= (trials - value) / (value + 1)
        tail += probability
    return min(1.0, tail)


def load_responses(
    model_dir: Path,
    budget: int,
    source: str,
    device: torch.device,
) -> torch.Tensor:
    samples = torch.load(
        model_dir / "transferset.pickle", map_location="cpu", weights_only=False
    )
    if len(samples) < budget:
        raise RuntimeError(f"expected {budget} transfer samples, found {len(samples)}")
    if source == "transfer":
        return torch.stack([sample[1] for sample in samples[:budget]]).float().cpu()

    transfer_set = samples_to_transferset(
        samples, budget=budget,
        transform=datasets.modelfamily_to_transforms["tinyimagenet"]["test"],
    )
    loader = DataLoader(
        transfer_set, batch_size=64, shuffle=False, num_workers=4
    )
    model = zoo.get_net(
        "vgg16_bn", "cifar", str(model_dir), num_classes=10
    ).to(device)
    model.eval()
    responses = []
    with torch.no_grad():
        for inputs, _ in loader:
            responses.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
    return torch.cat(responses)


def aggregate_slots(
    probabilities: torch.Tensor,
    slots: torch.Tensor,
    pairs: torch.Tensor,
    payload_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(probabilities.shape[0])[:, None]
    first = probabilities[rows, pairs[..., 0]]
    second = probabilities[rows, pairs[..., 1]]
    observed = (first - second) / (first + second + 1e-12)
    slot_sums = torch.zeros(payload_bits, dtype=torch.float32)
    slot_counts = torch.zeros(payload_bits, dtype=torch.float32)
    flat_slots = slots.reshape(-1).cpu()
    flat_observed = observed.reshape(-1).float().cpu()
    slot_sums.scatter_add_(0, flat_slots, flat_observed)
    slot_counts.scatter_add_(0, flat_slots, torch.ones_like(flat_observed))
    occupied = slot_counts > 0
    return slot_sums[occupied] / slot_counts[occupied], occupied


def attribute_fast(
    slot_observed: torch.Tensor,
    occupied: torch.Tensor,
    secret: str,
    payload_bits: int,
    candidate_count: int,
    expected_user: str | None,
    *,
    alpha: float = 1e-3,
    minimum_score_gap: float = 0.03,
) -> dict[str, Any]:
    codebook = FingerprintCodebook(secret, payload_bits)
    candidates = [f"user-{index:04d}" for index in range(candidate_count)]
    if expected_user is not None and expected_user not in candidates:
        raise ValueError(
            f"expected user {expected_user} is outside candidate pool of {candidate_count}"
        )
    codewords = torch.stack([codebook.codeword(user) for user in candidates])
    signed = codewords[:, occupied] * slot_observed.unsqueeze(0)
    scores = signed.mean(dim=1)
    agreements = (signed > 0).sum(dim=1)
    trials = int(slot_observed.numel())
    ranking = sorted(
        range(candidate_count), key=lambda index: float(scores[index]), reverse=True
    )
    best_index = ranking[0]
    runner_up = float(scores[ranking[1]]) if candidate_count > 1 else -1.0
    score_gap = float(scores[best_index]) - runner_up
    best_successes = int(agreements[best_index])
    best_p_value = binomial_tail(best_successes, trials)
    accepted = (
        trials >= 30
        and float(scores[best_index]) > 0.0
        and best_p_value <= alpha / candidate_count
        and score_gap >= minimum_score_gap
    )
    expected_rank = None
    expected_evidence = None
    if expected_user is not None:
        expected_index = int(expected_user.split("-")[-1])
        expected_rank = ranking.index(expected_index) + 1
        successes = int(agreements[expected_index])
        expected_evidence = {
            "score": float(scores[expected_index]),
            "agreement": successes / trials,
            "p_value": binomial_tail(successes, trials),
            "trials": trials,
        }
    return {
        "candidate_count": candidate_count,
        "expected_user": expected_user,
        "expected_user_rank": expected_rank,
        "accepted": accepted,
        "attributed_user": candidates[best_index] if accepted else None,
        "best_scoring_user": candidates[best_index],
        "score_gap": score_gap,
        "bonferroni_alpha": alpha / candidate_count,
        "best_evidence": {
            "score": float(scores[best_index]),
            "agreement": best_successes / trials,
            "p_value": best_p_value,
            "trials": trials,
        },
        "expected_user_evidence": expected_evidence,
        "top_candidates": [
            {
                "user_id": candidates[index],
                "score": float(scores[index]),
                "agreement": int(agreements[index]) / trials,
                "p_value": binomial_tail(int(agreements[index]), trials),
                "trials": trials,
            }
            for index in ranking[:10]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("transfer", "substitute"), required=True)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--candidate-count", type=int, required=True)
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--payload-bits", type=int, default=40)
    parser.add_argument("--bits-per-class", type=int, default=4)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    started = time.perf_counter()
    responses = load_responses(args.model_dir, args.budget, args.source, device)
    loaded = time.perf_counter()
    if args.source == "transfer":
        slots, pairs = class_conditional_layout(
            responses,
            args.payload_bits,
            args.secret,
            bits_per_class=args.bits_per_class,
        )
    else:
        metadata = torch.load(
            args.model_dir / "sifra_v2_metadata.pt",
            map_location="cpu",
            weights_only=True,
        )
        if metadata.get("version") != 3:
            raise RuntimeError("invalid or obsolete SIFRA v2 metadata")
        if metadata.get("payload_bits") != args.payload_bits:
            raise RuntimeError("payload length does not match saved metadata")
        if metadata.get("bits_per_class") != args.bits_per_class:
            raise RuntimeError("bits-per-class does not match saved metadata")
        slots = metadata["slots"][: len(responses)]
        pairs = metadata["carrier_pairs"][: len(responses)]
    slot_observed, occupied = aggregate_slots(
        responses, slots, pairs, args.payload_bits
    )
    aggregated = time.perf_counter()
    result = attribute_fast(
        slot_observed,
        occupied,
        args.secret,
        args.payload_bits,
        args.candidate_count,
        args.expected_user,
    )
    finished = time.perf_counter()
    result.update(
        {
            "version": "SIFRA-v2-scale",
            "model_dir": str(args.model_dir),
            "source": args.source,
            "budget": args.budget,
            "payload_bits": args.payload_bits,
            "bits_per_class": args.bits_per_class,
            "occupied_slots": int(occupied.sum()),
            "response_seconds": loaded - started,
            "aggregation_seconds": aggregated - loaded,
            "attribution_seconds": finished - aggregated,
            "total_seconds": finished - started,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
