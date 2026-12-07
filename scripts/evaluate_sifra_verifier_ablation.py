"""Evaluate SIFRA verification sample-count and score-gap ablations."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

DEFAULT_SAMPLE_COUNTS = (32, 64, 128, 256, 512, 1024)
DEFAULT_GAP_THRESHOLDS = (0.0, 0.01, 0.03, 0.05, 0.10)


def decision_from_evidence(
    *,
    trials: int,
    score: float,
    p_value: float,
    score_gap: float,
    candidate_count: int,
    alpha: float,
    minimum_trials: int,
    minimum_score_gap: float,
) -> bool:
    return (
        trials >= minimum_trials
        and score > 0.0
        and p_value <= alpha / candidate_count
        and score_gap >= minimum_score_gap
    )


def load_responses(
    model_dir: Path,
    source: str,
    budget: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from sifra import datasets
    from sifra.models import zoo
    from sifra.utils.utils import samples_to_transferset

    samples = torch.load(
        model_dir / "transferset.pickle",
        map_location="cpu",
        weights_only=False,
    )
    if len(samples) < budget:
        raise RuntimeError(f"expected {budget} samples, found {len(samples)}")
    metadata = torch.load(
        model_dir / "sifra_v2_metadata.pt",
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(metadata, dict) or metadata.get("version") != 3:
        raise RuntimeError("missing or obsolete SIFRA v2 metadata")

    if source == "transfer":
        responses = torch.stack([sample[1] for sample in samples[:budget]]).cpu()
    else:
        transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
        transfer_set = samples_to_transferset(samples, budget=budget, transform=transform)
        loader = DataLoader(
            transfer_set,
            batch_size=64,
            shuffle=False,
            num_workers=4,
        )
        model = zoo.get_net(
            "vgg16_bn",
            "cifar",
            str(model_dir),
            num_classes=10,
        ).to(device)
        model.eval()
        parts = []
        with torch.no_grad():
            for inputs, _ in loader:
                parts.append(F.softmax(model(inputs.to(device)), dim=1).cpu())
        responses = torch.cat(parts)
    return responses, metadata


def main() -> None:
    import torch

    from sifra.victim.sifra_fingerprint_v2 import (
        FingerprintCodebook,
        FingerprintVerifier,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("transfer", "substitute"), required=True)
    parser.add_argument("--mode", choices=("nodefense", "sifra"), required=True)
    parser.add_argument("--expected-user", default=None)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "sifra" and args.expected_user is None:
        raise ValueError("SIFRA mode requires --expected-user")
    if args.mode == "nodefense" and args.expected_user is not None:
        raise ValueError("No Defense mode must not set --expected-user")

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
    )
    responses, metadata = load_responses(
        args.model_dir,
        args.source,
        args.budget,
        device,
    )
    slots = metadata["slots"]
    pairs = metadata["carrier_pairs"]
    payload_bits = int(metadata["payload_bits"])
    candidates = [f"user-{index:04d}" for index in range(args.candidate_count)]
    codebook = FingerprintCodebook(args.secret, payload_bits)

    rows = []
    for requested_count in DEFAULT_SAMPLE_COUNTS:
        sample_count = min(requested_count, len(responses))
        verifier = FingerprintVerifier(
            codebook,
            alpha=args.alpha,
            minimum_trials=args.minimum_trials,
            minimum_score_gap=0.0,
        )
        result = verifier.attribute(
            responses[:sample_count],
            slots[:sample_count],
            candidates,
            carrier_pair_indices=pairs[:sample_count],
        )
        ranked = sorted(
            result.evidence,
            key=lambda user_id: result.evidence[user_id].score,
            reverse=True,
        )
        best_user = ranked[0]
        best = result.evidence[best_user]
        expected_rank = None
        expected_evidence = None
        if args.expected_user is not None:
            expected_rank = ranked.index(args.expected_user) + 1
            expected_evidence = asdict(result.evidence[args.expected_user])
        decisions = {
            str(threshold): decision_from_evidence(
                trials=best.trials,
                score=best.score,
                p_value=best.p_value,
                score_gap=result.score_gap,
                candidate_count=args.candidate_count,
                alpha=args.alpha,
                minimum_trials=args.minimum_trials,
                minimum_score_gap=threshold,
            )
            for threshold in DEFAULT_GAP_THRESHOLDS
        }
        rows.append(
            {
                "sample_count": sample_count,
                "occupied_slots": best.trials,
                "best_user": best_user,
                "best_evidence": asdict(best),
                "score_gap": result.score_gap,
                "expected_user_rank": expected_rank,
                "expected_user_evidence": expected_evidence,
                "accepted_by_gap_threshold": decisions,
            }
        )

    report = {
        "version": "SIFRA-v2-verifier-ablation",
        "model_dir": str(args.model_dir),
        "mode": args.mode,
        "source": args.source,
        "expected_user": args.expected_user,
        "candidate_count": args.candidate_count,
        "alpha": args.alpha,
        "minimum_trials": args.minimum_trials,
        "payload_bits": payload_bits,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
