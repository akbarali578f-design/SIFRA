"""Aggregate the SIFRA query-budget study, reusing Group A at B=50000."""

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


B_PATTERN = re.compile(
    r"(B[1-4])-(nodefense|sifra)-B(\d+)-E(\d+)-S(\d+)-(\d+)(?:_\d+)?$"
)


def missing_artifacts(run_dir: Path) -> list[str]:
    missing = []
    if not list(run_dir.glob("bboxeval.*.log.tsv")):
        missing.append("bboxeval.*.log.tsv")
    if not list(run_dir.glob("train.*.log.tsv")):
        missing.append("train.*.log.tsv")
    for name in (
        "sifra_v2_substitute_verification.json",
        "utility_overhead.json",
    ):
        if not (run_dir / name).is_file():
            missing.append(name)
    return missing


def select_group_b_runs(root: Path) -> list[tuple[Path, str, int, int]]:
    selected: dict[tuple[str, int, int], tuple[Path, int]] = {}
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        match = B_PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        method = match.group(2)
        budget = int(match.group(3))
        seed = int(match.group(5))
        job_id = int(match.group(6))
        missing = missing_artifacts(run_dir)
        if missing:
            print(
                "skip incomplete: {} (missing: {})".format(
                    run_dir.name, ", ".join(missing)
                )
            )
            continue
        key = method, budget, seed
        previous = selected.get(key)
        if previous is None or job_id > previous[1]:
            if previous is not None:
                print(f"replace older complete run: {previous[0].name} -> {run_dir.name}")
            selected[key] = run_dir, job_id
        else:
            print(f"skip older complete run: {run_dir.name}")
    return [
        (selected[key][0], key[0], key[1], key[2])
        for key in sorted(selected, key=lambda item: (item[1], item[0], item[2]))
    ]


def metrics(run_dir: Path, method: str, budget: int, seed: int) -> dict[str, Any]:
    eval_files = list(run_dir.glob("bboxeval.*.log.tsv"))
    train_files = list(run_dir.glob("train.*.log.tsv"))
    eval_row = read_last_tsv(eval_files[0])
    train_row = read_last_tsv(train_files[0])
    metric_key = next(
        (key for key in train_row if "accuracy/fidelity" in key and "best" not in key),
        None,
    )
    best_key = next((key for key in train_row if "best_accuracy/fidelity" in key), None)
    final_acc, final_fidelity = split_metric(train_row.get(metric_key) if metric_key else None)
    best_acc, best_fidelity = split_metric(train_row.get(best_key) if best_key else None)
    attribution = load_json(run_dir / "sifra_v2_substitute_verification.json")
    evidence = attribution.get("expected_user_evidence") or {}
    overhead = load_json(run_dir / "utility_overhead.json")
    return {
        "method": method,
        "budget": budget,
        "seed": seed,
        "run_dir": str(run_dir),
        "protected_accuracy": as_float(eval_row.get("accuracy")),
        "final_extracted_accuracy": final_acc,
        "final_fidelity": final_fidelity,
        "best_extracted_accuracy": best_acc,
        "best_fidelity": best_fidelity,
        "accepted": attribution.get("accepted"),
        "attributed_user": attribution.get("attributed_user"),
        "expected_user_rank": attribution.get("expected_user_rank"),
        "score_gap": as_float(attribution.get("score_gap")),
        "agreement": as_float(evidence.get("agreement")),
        "p_value": as_float(evidence.get("p_value")),
        "protected_eval_seconds": as_float(overhead.get("protected_eval_seconds")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-a-root", type=Path, required=True)
    parser.add_argument("--group-b-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.group_a_root.is_dir() or not args.group_b_root.is_dir():
        raise RuntimeError("Group A and Group B result directories must exist")

    records = [
        metrics(run_dir, method, budget, seed)
        for run_dir, method, budget, seed in select_group_b_runs(args.group_b_root)
    ]

    for run_dir in select_completed_runs(args.group_a_root):
        name = run_dir.name
        seed_match = re.search(r"-S(\d+)-", name)
        if seed_match is None:
            continue
        if name.startswith("A1-nodefense-"):
            method = "nodefense"
        elif name.startswith("A3-sifra-"):
            method = "sifra"
        else:
            continue
        records.append(metrics(run_dir, method, 50000, int(seed_match.group(1))))

    records.sort(key=lambda record: (record["budget"], record["method"], record["seed"]))
    expected_keys = {
        (method, budget, seed)
        for method in ("nodefense", "sifra")
        for budget in (1000, 5000, 10000, 20000, 50000)
        for seed in (7, 42, 123)
    }
    actual_keys = {
        (record["method"], record["budget"], record["seed"])
        for record in records
    }
    if actual_keys != expected_keys or len(records) != len(expected_keys):
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise RuntimeError(
            f"Group B matrix is incomplete; missing={missing}, extra={extra}, "
            f"records={len(records)}"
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
    for budget in (1000, 5000, 10000, 20000, 50000):
        summary[str(budget)] = {}
        for method in ("nodefense", "sifra"):
            selected = [
                record
                for record in records
                if record["budget"] == budget and record["method"] == method
            ]
            summary[str(budget)][method] = {
                "runs": len(selected),
                "accepted_count": sum(record["accepted"] is True for record in selected),
                "correct_rank1_count": sum(
                    record["expected_user_rank"] == 1 for record in selected
                ),
                **{
                    field: summarize(
                        [record[field] for record in selected if record[field] is not None]
                    )
                    for field in numeric_fields
                },
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "group_B_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_path = args.out_dir / "group_B_summary.json"
    json_path.write_text(
        json.dumps({"runs": records, "budgets": summary}, indent=2),
        encoding="utf-8",
    )

    print(f"runs: {len(records)}")
    for record in records:
        print(
            "selected: B{}/{}/S{} -> {}".format(
                record["budget"],
                record["method"],
                record["seed"],
                Path(record["run_dir"]).name,
            )
        )
    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")


if __name__ == "__main__":
    main()
