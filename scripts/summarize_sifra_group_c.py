"""Aggregate SIFRA attack-robustness experiments and the Group A naive runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from summarize_sifra_group_a import (
    as_float,
    load_json,
    read_last_tsv,
    select_completed_runs,
    split_metric,
    summarize,
)


C_PATTERN = re.compile(
    r"(C[1-5])-(top1|smoothing|s4l|pbayes|ddae)-"
    r"(nodefense|sifra)-B(\d+)-E(\d+)-S(\d+)-(\d+)(?:_\d+)?$"
)
ATTACKS = ("naive", "top1", "smoothing", "s4l", "pbayes", "ddae")
METHODS = ("nodefense", "sifra")
SEEDS = (7, 42, 123)


def missing_artifacts(run_dir: Path) -> list[str]:
    missing = []
    if not list(run_dir.glob("bboxeval.*.log.tsv")):
        missing.append("bboxeval.*.log.tsv")
    if not list(run_dir.glob("train.*.log.tsv")):
        missing.append("train.*.log.tsv")
    for name in (
        "sifra_v2_transfer_verification.json",
        "sifra_v2_substitute_verification.json",
        "utility_overhead.json",
    ):
        if not (run_dir / name).is_file():
            missing.append(name)
    return missing


def select_group_c_runs(root: Path) -> list[tuple[Path, str, str, int]]:
    selected: dict[tuple[str, str, int], tuple[Path, int]] = {}
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        match = C_PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        attack = match.group(2)
        method = match.group(3)
        seed = int(match.group(6))
        job_id = int(match.group(7))
        missing = missing_artifacts(run_dir)
        if missing:
            print(
                "skip incomplete: {} (missing: {})".format(
                    run_dir.name, ", ".join(missing)
                )
            )
            continue
        key = attack, method, seed
        previous = selected.get(key)
        if previous is None or job_id > previous[1]:
            if previous is not None:
                print(f"replace older complete run: {previous[0].name} -> {run_dir.name}")
            selected[key] = run_dir, job_id
        else:
            print(f"skip older complete run: {run_dir.name}")
    return [
        (selected[key][0], key[0], key[1], key[2])
        for key in sorted(selected)
    ]


def metrics(
    run_dir: Path, attack: str, method: str, seed: int
) -> dict[str, Any]:
    eval_row = read_last_tsv(next(iter(run_dir.glob("bboxeval.*.log.tsv"))))
    train_row = read_last_tsv(next(iter(run_dir.glob("train.*.log.tsv"))))
    metric_key = next(
        (key for key in train_row if "accuracy/fidelity" in key and "best" not in key),
        None,
    )
    best_key = next((key for key in train_row if "best_accuracy/fidelity" in key), None)
    final_acc, final_fidelity = split_metric(train_row.get(metric_key) if metric_key else None)
    best_acc, best_fidelity = split_metric(train_row.get(best_key) if best_key else None)

    transfer = load_json(run_dir / "sifra_v2_transfer_verification.json")
    substitute = load_json(run_dir / "sifra_v2_substitute_verification.json")
    evidence = substitute.get("expected_user_evidence") or {}
    overhead = load_json(run_dir / "utility_overhead.json")
    return {
        "attack": attack,
        "method": method,
        "seed": seed,
        "run_dir": str(run_dir),
        "protected_accuracy": as_float(eval_row.get("accuracy")),
        "final_extracted_accuracy": final_acc,
        "final_fidelity": final_fidelity,
        "best_extracted_accuracy": best_acc,
        "best_fidelity": best_fidelity,
        "transfer_accepted": transfer.get("accepted"),
        "transfer_expected_user_rank": transfer.get("expected_user_rank"),
        "substitute_accepted": substitute.get("accepted"),
        "attributed_user": substitute.get("attributed_user"),
        "expected_user_rank": substitute.get("expected_user_rank"),
        "score_gap": as_float(substitute.get("score_gap")),
        "agreement": as_float(evidence.get("agreement")),
        "p_value": as_float(evidence.get("p_value")),
        "protected_eval_seconds": as_float(overhead.get("protected_eval_seconds")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-a-root", type=Path, required=True)
    parser.add_argument("--group-c-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.group_a_root.is_dir() or not args.group_c_root.is_dir():
        raise RuntimeError("Group A and Group C result directories must exist")

    records = [
        metrics(run_dir, attack, method, seed)
        for run_dir, attack, method, seed in select_group_c_runs(args.group_c_root)
    ]

    # A1/A3 are the matched naive controls and do not need to be rerun.
    for run_dir in select_completed_runs(args.group_a_root):
        seed_match = re.search(r"-S(\d+)-", run_dir.name)
        if seed_match is None:
            continue
        if run_dir.name.startswith("A1-nodefense-"):
            method = "nodefense"
        elif run_dir.name.startswith("A3-sifra-"):
            method = "sifra"
        else:
            continue
        records.append(metrics(run_dir, "naive", method, int(seed_match.group(1))))

    records.sort(key=lambda row: (ATTACKS.index(row["attack"]), row["method"], row["seed"]))
    expected = {
        (attack, method, seed)
        for attack in ATTACKS
        for method in METHODS
        for seed in SEEDS
    }
    actual = {(row["attack"], row["method"], row["seed"]) for row in records}
    if actual != expected or len(records) != len(expected):
        raise RuntimeError(
            "Group C matrix is incomplete; missing={}, extra={}, records={}".format(
                sorted(expected - actual), sorted(actual - expected), len(records)
            )
        )

    numeric_fields = (
        "protected_accuracy",
        "final_extracted_accuracy",
        "final_fidelity",
        "best_extracted_accuracy",
        "best_fidelity",
        "score_gap",
        "agreement",
        "protected_eval_seconds",
    )
    summary: dict[str, Any] = {}
    for attack in ATTACKS:
        summary[attack] = {}
        for method in METHODS:
            chosen = [
                row for row in records
                if row["attack"] == attack and row["method"] == method
            ]
            summary[attack][method] = {
                "runs": len(chosen),
                "transfer_accepted_count": sum(
                    row["transfer_accepted"] is True for row in chosen
                ),
                "substitute_accepted_count": sum(
                    row["substitute_accepted"] is True for row in chosen
                ),
                "correct_rank1_count": sum(
                    row["expected_user_rank"] == 1 for row in chosen
                ),
                **{
                    field: summarize(
                        [row[field] for row in chosen if row[field] is not None]
                    )
                    for field in numeric_fields
                },
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "group_C_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_path = args.out_dir / "group_C_summary.json"
    json_path.write_text(
        json.dumps({"runs": records, "attacks": summary}, indent=2),
        encoding="utf-8",
    )

    print(f"runs: {len(records)}")
    for row in records:
        print(
            "selected: {}/{}/S{} -> {}".format(
                row["attack"], row["method"], row["seed"], Path(row["run_dir"]).name
            )
        )
    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")


if __name__ == "__main__":
    main()
