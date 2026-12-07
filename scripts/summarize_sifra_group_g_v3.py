"""Aggregate the final CIFAR-100 Group G matrix with SIFRA v3 results.

The final protocol keeps the original No Defense and Top-1 runs, while replacing
the SIFRA Naive/Smoothing cells with the selected six-bit-per-class runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


SEEDS = (7, 42, 123)
BUDGET = 50000
LEGACY_PATTERN = re.compile(
    r"(G[1-4])-(?:(top1|smoothing)-)?(nodefense|sifra)-"
    r"CIFAR100-B50000-E30-S(7|42|123)-(\d+)(?:_\d+)?$"
)
V3_PATTERN = re.compile(
    r"(G[24])-(?:(smoothing)-)?sifra-v3-bpc6-"
    r"CIFAR100-B50000-E30-S(7|42|123)-(\d+)(?:_\d+)?$"
)


def load_json(path: Path):
    if not path.is_file():
        raise RuntimeError("missing result: {}".format(path))
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def pair(value):
    if not value:
        return None, None
    pieces = value.split("/")
    return number(pieces[0]), number(pieces[1]) if len(pieces) > 1 else None


def last_tsv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return rows[-1] if rows else {}


def complete(run_dir: Path):
    return all((
        (run_dir / "sifra_general_transfer_verification.json").is_file(),
        (run_dir / "sifra_general_substitute_verification.json").is_file(),
        bool(list(run_dir.glob("train.*.log.tsv"))),
        bool(list(run_dir.glob("bboxeval.*.log.tsv"))),
    ))


def parse_run(name: str, version: str):
    match = (LEGACY_PATTERN if version == "v2" else V3_PATTERN).fullmatch(name)
    if match is None:
        return None
    groups = match.groups()
    if version == "v2":
        group, attack, mode, seed, job = groups
        return group, attack or "naive", mode, int(seed), int(job)
    group, smoothing, seed, job = groups
    return group, "smoothing" if smoothing else "naive", "sifra", int(seed), int(job)


def select(root: Path, version: str, required):
    selected = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir() or not complete(run_dir):
            continue
        parsed = parse_run(run_dir.name, version)
        if parsed is None:
            continue
        group, attack, mode, seed, job = parsed
        key = group, attack, mode, seed
        if key in required and (key not in selected or job > selected[key][0]):
            selected[key] = (job, run_dir)
    missing = set(required) - set(selected)
    if missing:
        raise RuntimeError("{} matrix incomplete: {}".format(version, sorted(missing)))
    return {key: item[1] for key, item in selected.items()}


def record(run_dir: Path, group, attack, mode, seed, version):
    train = last_tsv(next(iter(run_dir.glob("train.*.log.tsv"))))
    evaluation = last_tsv(next(iter(run_dir.glob("bboxeval.*.log.tsv"))))
    final_key = next((key for key in train if "accuracy/fidelity" in key and "best" not in key), None)
    best_key = next((key for key in train if "best_accuracy/fidelity" in key), None)
    final_acc, final_fidelity = pair(train.get(final_key) if final_key else None)
    best_acc, best_fidelity = pair(train.get(best_key) if best_key else None)
    transfer = load_json(run_dir / "sifra_general_transfer_verification.json")
    substitute = load_json(run_dir / "sifra_general_substitute_verification.json")
    evidence = substitute.get("expected_user_evidence") or {}
    return {
        "group": group,
        "version": version,
        "attack": attack,
        "mode": mode,
        "seed": seed,
        "run_dir": str(run_dir),
        "protected_accuracy": number(evaluation.get("accuracy")),
        "final_extracted_accuracy": final_acc,
        "final_fidelity": final_fidelity,
        "best_extracted_accuracy": best_acc,
        "best_fidelity": best_fidelity,
        "transfer_accepted": transfer.get("accepted"),
        "transfer_rank": transfer.get("expected_user_rank"),
        "substitute_accepted": substitute.get("accepted"),
        "substitute_attributed_user": substitute.get("attributed_user"),
        "substitute_rank": substitute.get("expected_user_rank"),
        "substitute_score_gap": number(substitute.get("score_gap")),
        "substitute_agreement": number(evidence.get("agreement")),
        "substitute_p_value": number(evidence.get("p_value")),
    }


def summarize(records):
    output = {}
    for attack in ("naive", "top1", "smoothing"):
        output[attack] = {}
        for mode in ("nodefense", "sifra"):
            rows = [row for row in records if row["attack"] == attack and row["mode"] == mode]
            if not rows:
                continue
            output[attack][mode] = {
                "runs": len(rows),
                "strict_accepted": sum(row["substitute_accepted"] is True for row in rows),
                "correct_rank1": sum(row["substitute_rank"] == 1 for row in rows),
                "best_accuracy_mean": statistics.fmean(row["best_extracted_accuracy"] for row in rows if row["best_extracted_accuracy"] is not None),
                "best_fidelity_mean": statistics.fmean(row["best_fidelity"] for row in rows if row["best_fidelity"] is not None),
                "score_gap_mean": statistics.fmean(row["substitute_score_gap"] for row in rows if row["substitute_score_gap"] is not None),
            }
    return output


def control_summary(root: Path):
    reports = []
    for seed in SEEDS:
        for prefix in ("G1-nodefense", "G4-smoothing-nodefense"):
            run_dir = root / "{}-v3-bpc6-CIFAR100-S{}".format(prefix, seed)
            for source in ("transfer", "substitute"):
                report = load_json(run_dir / "sifra_general_{}_verification.json".format(source))
                reports.append({
                    "seed": seed,
                    "protocol": prefix,
                    "source": source,
                    "accepted": report.get("accepted"),
                    "attributed_user": report.get("attributed_user"),
                })
    false_accepts = sum(row["accepted"] is True for row in reports)
    return {
        "bits_per_class": 6,
        "payload_bits": 600,
        "candidate_count": 1000,
        "reports": reports,
        "total_reports": len(reports),
        "false_accepts": false_accepts,
        "all_rejected": false_accepts == 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--v3-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    legacy_keys = [
        ("G1", "naive", "nodefense", seed) for seed in SEEDS
    ] + [
        ("G3", "top1", mode, seed)
        for mode in ("nodefense", "sifra") for seed in SEEDS
    ] + [
        ("G4", "smoothing", "nodefense", seed) for seed in SEEDS
    ]
    v3_keys = [
        ("G2", "naive", "sifra", seed) for seed in SEEDS
    ] + [
        ("G4", "smoothing", "sifra", seed) for seed in SEEDS
    ]
    legacy = select(args.legacy_root, "v2", legacy_keys)
    selected_v3 = select(args.v3_root, "v3", v3_keys)
    records = [record(legacy[key], *key, "v2") for key in legacy_keys]
    records += [record(selected_v3[key], *key, "v3-bpc6") for key in v3_keys]
    if len(records) != 18:
        raise RuntimeError("expected 18 final Group G records, found {}".format(len(records)))

    controls = control_summary(args.control_root)
    if not controls["all_rejected"]:
        raise RuntimeError("v3 No Defense control produced false attribution")
    args.result_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.result_root / "group_G_final_v3_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary_path = args.result_root / "group_G_final_v3_summary.json"
    summary_path.write_text(json.dumps({"runs": records, "summary": summarize(records), "control_validation": controls}, indent=2), encoding="utf-8")
    print("final records:", len(records))
    print("control reports:", controls["total_reports"])
    print("saved:", csv_path)
    print("saved:", summary_path)


if __name__ == "__main__":
    main()
