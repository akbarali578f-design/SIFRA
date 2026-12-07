"""Validate and aggregate SIFRA mechanism ablations."""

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
    split_metric,
    summarize,
)


SEEDS = (7, 42, 123)
NEW_VARIANTS = {
    "strength": ("0.05", "0.10", "0.40"),
    "capacity": ("10", "20", "30"),
    "gate": ("constant", "riskonly"),
}
RUN_PATTERN = re.compile(
    r"(E[123])-(?:strength-s([0-9.]+)|capacity-p(\d+)|gate-([a-z]+))"
    r"-B50000-E30-S(\d+)-(\d+)(?:_\d+)?$"
)
A3_PATTERN = re.compile(r"A3-sifra-s0\.20-B50000-E30-S(\d+)-(\d+)(?:_\d+)?$")


def required_artifacts(run_dir: Path) -> bool:
    return all(
        (
            (run_dir / "sifra_v2_transfer_verification.json").is_file(),
            (run_dir / "sifra_v2_substitute_verification.json").is_file(),
            (run_dir / "utility_overhead.json").is_file(),
            bool(list(run_dir.glob("bboxeval.*.log.tsv"))),
            bool(list(run_dir.glob("train.*.log.tsv"))),
        )
    )


def select_new_runs(root: Path) -> dict[tuple[str, str, int], Path]:
    selected: dict[tuple[str, str, int], tuple[int, Path]] = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        match = RUN_PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        group = match.group(1)
        study = {"E1": "strength", "E2": "capacity", "E3": "gate"}[group]
        variant = next(value for value in match.groups()[1:4] if value is not None)
        seed = int(match.group(5))
        job_id = int(match.group(6))
        if not required_artifacts(run_dir):
            print(f"skip incomplete: {run_dir.name}")
            continue
        key = study, variant, seed
        previous = selected.get(key)
        if previous is None or job_id > previous[0]:
            selected[key] = job_id, run_dir
    return {key: value[1] for key, value in selected.items()}


def select_a3_runs(root: Path) -> dict[int, Path]:
    selected: dict[int, tuple[int, Path]] = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        match = A3_PATTERN.fullmatch(run_dir.name)
        if match is None or not required_artifacts(run_dir):
            continue
        seed = int(match.group(1))
        job_id = int(match.group(2))
        previous = selected.get(seed)
        if previous is None or job_id > previous[0]:
            selected[seed] = job_id, run_dir
    return {seed: value[1] for seed, value in selected.items()}


def make_record(
    study: str,
    variant: str,
    seed: int,
    run_dir: Path,
    reused_a3: bool,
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
    return {
        "study": study,
        "variant": variant,
        "seed": seed,
        "reused_a3": reused_a3,
        "run_dir": str(run_dir),
        "protected_accuracy": as_float(eval_row.get("accuracy")),
        "final_extracted_accuracy": final_acc,
        "final_fidelity": final_fidelity,
        "best_extracted_accuracy": best_acc,
        "best_fidelity": best_fidelity,
        "transfer_accepted": transfer.get("accepted"),
        "transfer_rank": transfer.get("expected_user_rank"),
        "transfer_score_gap": as_float(transfer.get("score_gap")),
        "substitute_accepted": substitute.get("accepted"),
        "substitute_rank": substitute.get("expected_user_rank"),
        "substitute_score_gap": as_float(substitute.get("score_gap")),
        "substitute_agreement": as_float(evidence.get("agreement")),
        "substitute_p_value": as_float(evidence.get("p_value")),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for study in ("strength", "capacity", "gate"):
        output[study] = {}
        variants = sorted({row["variant"] for row in records if row["study"] == study})
        for variant in variants:
            chosen = [
                row for row in records
                if row["study"] == study and row["variant"] == variant
            ]
            output[study][variant] = {
                "runs": len(chosen),
                "transfer_accept_rate": sum(bool(row["transfer_accepted"]) for row in chosen) / len(chosen),
                "substitute_accept_rate": sum(bool(row["substitute_accepted"]) for row in chosen) / len(chosen),
                "rank1_rate": sum(row["substitute_rank"] == 1 for row in chosen) / len(chosen),
                "protected_accuracy": summarize([row["protected_accuracy"] for row in chosen if row["protected_accuracy"] is not None]),
                "best_extracted_accuracy": summarize([row["best_extracted_accuracy"] for row in chosen if row["best_extracted_accuracy"] is not None]),
                "best_fidelity": summarize([row["best_fidelity"] for row in chosen if row["best_fidelity"] is not None]),
                "substitute_score_gap": summarize([row["substitute_score_gap"] for row in chosen if row["substitute_score_gap"] is not None]),
            }
    return output


def load_e4(result_root: Path) -> list[dict[str, Any]]:
    records = []
    for mode in ("nodefense", "sifra"):
        for seed in SEEDS:
            for source in ("transfer", "substitute"):
                path = result_root / f"E4-{mode}-S{seed}-{source}.json"
                if not path.is_file():
                    raise RuntimeError(f"missing E4 result: {path}")
                report = load_json(path)
                for row in report.get("rows", []):
                    records.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "source": source,
                            "sample_count": row.get("sample_count"),
                            "occupied_slots": row.get("occupied_slots"),
                            "best_user": row.get("best_user"),
                            "expected_user_rank": row.get("expected_user_rank"),
                            "score_gap": row.get("score_gap"),
                            **{
                                f"accepted_gap_{gap}": accepted
                                for gap, accepted in row.get("accepted_by_gap_threshold", {}).items()
                            },
                        }
                    )
    if len(records) != 72:
        raise RuntimeError(f"expected 72 E4 records, found {len(records)}")
    return records


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty table: {path}")
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-a-root", type=Path, required=True)
    parser.add_argument("--group-e-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    selected = select_new_runs(args.group_e_root)
    expected = {
        (study, variant, seed)
        for study, variants in NEW_VARIANTS.items()
        for variant in variants
        for seed in SEEDS
    }
    if set(selected) != expected:
        raise RuntimeError(
            f"E1-E3 matrix incomplete; missing={sorted(expected-set(selected))}, "
            f"extra={sorted(set(selected)-expected)}"
        )
    new_records = [
        make_record(study, variant, seed, selected[(study, variant, seed)], False)
        for study, variant, seed in sorted(selected)
    ]

    a3 = select_a3_runs(args.group_a_root)
    if set(a3) != set(SEEDS):
        raise RuntimeError(f"A3 reference matrix incomplete: {sorted(a3)}")
    reference_records = []
    for seed in SEEDS:
        reference_records.extend(
            (
                make_record("strength", "0.20", seed, a3[seed], True),
                make_record("capacity", "40", seed, a3[seed], True),
                make_record("gate", "full", seed, a3[seed], True),
            )
        )
    records = new_records + reference_records
    e4_records = load_e4(args.result_root)

    args.result_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.result_root / "group_E_extraction_runs.csv", records)
    write_csv(args.result_root / "group_E_verifier_runs.csv", e4_records)
    summary = {
        "new_extraction_runs": len(new_records),
        "reused_a3_records": len(reference_records),
        "verifier_records": len(e4_records),
        "extraction": aggregate(records),
    }
    output = args.result_root / "group_E_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"new extraction runs: {len(new_records)}")
    print(f"reused A3 records: {len(reference_records)}")
    print(f"verifier records: {len(e4_records)}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
