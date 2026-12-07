"""Strictly validate and aggregate SIFRA removal-robustness experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


SEEDS = (7, 42, 123)
OUTPUT_ATTACKS = (
    ("F1", "rounding", 5),
    ("F2", "topk", 4),
    ("F3", "temperature", 5),
    ("F4", "noise", 5),
)
MODEL_ATTACKS = (("F5", "pruning", 5), ("F6", "finetune", 4))
SOURCES = ("transfer", "substitute")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"missing F-group result: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return value


def validate_report(
    report: dict[str, Any],
    path: Path,
    attack: str,
    seed: int,
    expected_rows: int,
) -> None:
    if report.get("attack") != attack or report.get("seed") != seed:
        raise RuntimeError(f"metadata mismatch in {path}")
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise RuntimeError(
            f"expected {expected_rows} rows in {path}, found "
            f"{len(rows) if isinstance(rows, list) else 'invalid'}"
        )
    levels = [row.get("level") for row in rows]
    if len(set(levels)) != len(levels):
        raise RuntimeError(f"duplicate attack levels in {path}")
    required = {
        "accepted",
        "attributed_user",
        "expected_user_rank",
        "score_gap",
        "top1_preservation",
        "mean_l1",
    }
    for row in rows:
        missing = required - set(row)
        if missing:
            raise RuntimeError(f"missing fields {sorted(missing)} in {path}")


def flatten_report(
    report: dict[str, Any],
    path: Path,
    group: str,
    source: str,
) -> list[dict[str, Any]]:
    return [
        {
            "group": group,
            "attack": report["attack"],
            "seed": report["seed"],
            "source": source,
            "level": row["level"],
            "accepted": row["accepted"],
            "attributed_user": row["attributed_user"],
            "expected_user_rank": row["expected_user_rank"],
            "correct_attribution": bool(
                row["accepted"]
                and row["attributed_user"] == report.get("expected_user")
            ),
            "score_gap": row["score_gap"],
            "agreement": (row.get("expected_user_evidence") or {}).get("agreement"),
            "p_value": (row.get("expected_user_evidence") or {}).get("p_value"),
            "top1_preservation": row["top1_preservation"],
            "mean_l1": row["mean_l1"],
            "test_accuracy": row.get("test_accuracy"),
            "actual_sparsity": row.get("actual_sparsity"),
            "path": str(path),
        }
        for row in report["rows"]
    ]


def metric(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": mean(clean),
        "std": pstdev(clean),
        "min": min(clean),
        "max": max(clean),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for attack in sorted({row["attack"] for row in records}):
        output[attack] = {}
        attack_rows = [row for row in records if row["attack"] == attack]
        for source in sorted({row["source"] for row in attack_rows}):
            output[attack][source] = {}
            source_rows = [row for row in attack_rows if row["source"] == source]
            for level in sorted({float(row["level"]) for row in source_rows}):
                chosen = [row for row in source_rows if float(row["level"]) == level]
                output[attack][source][str(level)] = {
                    "runs": len(chosen),
                    "correct_attribution_rate": sum(
                        row["correct_attribution"] for row in chosen
                    ) / len(chosen),
                    "rank1_rate": sum(
                        row["expected_user_rank"] == 1 for row in chosen
                    ) / len(chosen),
                    "score_gap": metric([row["score_gap"] for row in chosen]),
                    "top1_preservation": metric(
                        [row["top1_preservation"] for row in chosen]
                    ),
                    "mean_l1": metric([row["mean_l1"] for row in chosen]),
                    "test_accuracy": metric(
                        [row["test_accuracy"] for row in chosen]
                    ),
                }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    records = []
    result_files = 0
    for group, attack, expected_rows in OUTPUT_ATTACKS:
        for seed in SEEDS:
            for source in SOURCES:
                path = args.result_root / f"{group}-{attack}-S{seed}-{source}.json"
                report = load_json(path)
                validate_report(report, path, attack, seed, expected_rows)
                if report.get("source") != source:
                    raise RuntimeError(f"source mismatch in {path}")
                records.extend(flatten_report(report, path, group, source))
                result_files += 1

    for group, attack, expected_rows in MODEL_ATTACKS:
        for seed in SEEDS:
            source = "substitute"
            path = args.result_root / f"{group}-{attack}-S{seed}-{source}.json"
            report = load_json(path)
            validate_report(report, path, attack, seed, expected_rows)
            records.extend(flatten_report(report, path, group, source))
            result_files += 1

    if result_files != 30:
        raise RuntimeError(f"expected 30 result files, found {result_files}")
    if len(records) != 141:
        raise RuntimeError(f"expected 141 result rows, found {len(records)}")

    args.result_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.result_root / "group_F_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "result_files": result_files,
        "records": len(records),
        "attacks": aggregate(records),
    }
    output = args.result_root / "group_F_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"result files: {result_files}")
    print(f"robustness records: {len(records)}")
    print(f"saved: {csv_path}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
