"""Aggregate formal SIFRA Group A runs into machine-readable tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


GROUP_PATTERN = re.compile(r"(A[1-7])-")
SEED_PATTERN = re.compile(r"-S(\d+)-")
RUN_ID_PATTERN = re.compile(r"-(\d+)(?:_\d+)?$")
BASELINE_GROUPS = {"A4", "A5", "A6", "A7"}


def read_last_tsv(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return rows[-1] if rows else {}


def as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def split_metric(value: str | None) -> tuple[float | None, float | None]:
    if not value:
        return None, None
    parts = value.split("/")
    first = as_float(parts[0])
    second = as_float(parts[1]) if len(parts) > 1 else None
    return first, second


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "count": len(values),
    }


def identify_run(run_dir: Path) -> tuple[str, int] | None:
    group_match = GROUP_PATTERN.match(run_dir.name)
    seed_match = SEED_PATTERN.search(run_dir.name)
    if group_match is None or seed_match is None:
        return None
    return group_match.group(1), int(seed_match.group(1))


def missing_artifacts(run_dir: Path, group: str) -> list[str]:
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
    if group in BASELINE_GROUPS and not (run_dir / "baseline_wsr.json").is_file():
        missing.append("baseline_wsr.json")
    return missing


def run_order(run_dir: Path) -> tuple[int, int]:
    """Prefer the highest Slurm job id, with mtime as a deterministic fallback."""
    match = RUN_ID_PATTERN.search(run_dir.name)
    job_id = int(match.group(1)) if match else -1
    return job_id, run_dir.stat().st_mtime_ns


def select_completed_runs(root: Path) -> list[Path]:
    selected: dict[tuple[str, int], Path] = {}
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        key = identify_run(run_dir)
        if key is None:
            continue
        missing = missing_artifacts(run_dir, key[0])
        if missing:
            print(
                "skip incomplete: {} (missing: {})".format(
                    run_dir.name, ", ".join(missing)
                )
            )
            continue
        previous = selected.get(key)
        if previous is None or run_order(run_dir) > run_order(previous):
            if previous is not None:
                print(
                    f"replace older complete run: {previous.name} -> {run_dir.name}"
                )
            selected[key] = run_dir
        else:
            print(f"skip older complete run: {run_dir.name}")
    return [selected[key] for key in sorted(selected)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int, default=21)
    args = parser.parse_args()

    if not args.root.is_dir():
        raise RuntimeError(f"Group A root does not exist: {args.root}")

    records: list[dict[str, Any]] = []
    selected_runs = select_completed_runs(args.root)
    for run_dir in selected_runs:
        name = run_dir.name
        identity = identify_run(run_dir)
        if identity is None:
            raise RuntimeError(f"internal error identifying selected run: {run_dir}")
        group, seed = identity

        eval_files = list(run_dir.glob("bboxeval.*.log.tsv"))
        train_files = list(run_dir.glob("train.*.log.tsv"))
        eval_row = read_last_tsv(eval_files[0]) if eval_files else {}
        train_row = read_last_tsv(train_files[0]) if train_files else {}
        metric_key = next(
            (key for key in train_row if "accuracy/fidelity" in key and "best" not in key),
            None,
        )
        best_key = next((key for key in train_row if "best_accuracy/fidelity" in key), None)
        final_acc, final_fidelity = split_metric(train_row.get(metric_key) if metric_key else None)
        best_acc, best_fidelity = split_metric(train_row.get(best_key) if best_key else None)

        attribution = load_json(run_dir / "sifra_v2_substitute_verification.json")
        baseline_wsr = load_json(run_dir / "baseline_wsr.json")
        overhead = load_json(run_dir / "utility_overhead.json")
        evidence = attribution.get("expected_user_evidence") or {}
        records.append(
            {
                "group": group,
                "method": name.split("-B", 1)[0].split("-", 1)[1],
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
                "baseline_watermark_samples": baseline_wsr.get("watermark_samples"),
                "baseline_reference_target_rate": as_float(
                    baseline_wsr.get("reference_target_rate")
                ),
                "baseline_victim_wsr": as_float(
                    baseline_wsr.get("victim_watermark_success_rate")
                ),
                "baseline_substitute_raw_trigger_success": as_float(
                    baseline_wsr.get("substitute_raw_trigger_success_rate")
                ),
                "baseline_conditional_inheritance_rate": as_float(
                    baseline_wsr.get("conditional_inheritance_rate")
                ),
                "baseline_substitute_wsr": as_float(
                    baseline_wsr.get("watermark_success_rate")
                ),
                "protected_eval_seconds": as_float(overhead.get("protected_eval_seconds")),
            }
        )

    if len(records) != args.expected_runs:
        selected_keys = ", ".join(
            f"{record['group']}/S{record['seed']}" for record in records
        )
        raise RuntimeError(
            f"expected {args.expected_runs} completed Group A runs, found "
            f"{len(records)}; selected: {selected_keys}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "group_A_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    numeric_fields = (
        "protected_accuracy",
        "final_extracted_accuracy",
        "final_fidelity",
        "best_extracted_accuracy",
        "best_fidelity",
        "score_gap",
        "agreement",
        "baseline_reference_target_rate",
        "baseline_victim_wsr",
        "baseline_substitute_raw_trigger_success",
        "baseline_conditional_inheritance_rate",
        "baseline_substitute_wsr",
        "protected_eval_seconds",
    )
    methods = sorted({record["method"] for record in records})
    method_summary: dict[str, Any] = {}
    for method in methods:
        selected = [record for record in records if record["method"] == method]
        method_summary[method] = {
            "runs": len(selected),
            "accepted_count": sum(record["accepted"] is True for record in selected),
            "correct_rank1_count": sum(record["expected_user_rank"] == 1 for record in selected),
            **{
                field: summarize(
                    [record[field] for record in selected if record[field] is not None]
                )
                for field in numeric_fields
            },
        }

    json_path = args.out_dir / "group_A_summary.json"
    json_path.write_text(
        json.dumps({"runs": records, "methods": method_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"runs: {len(records)}")
    for record in records:
        print(
            "selected: {}/S{} -> {}".format(
                record["group"], record["seed"], Path(record["run_dir"]).name
            )
        )
    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")


if __name__ == "__main__":
    main()
