"""Summarize the fixed 100-epoch modern ResNet-50 Group I-v2 matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


SEEDS = (7, 42, 123)
PATTERN = re.compile(
    r"(I[12])-(nodefense|sifra)-resnet50_torchvision-CIFAR100-"
    r"B50000-E100-S(7|42|123)-(\d+)(?:_\d+)?$"
)


def load_json(path: Path):
    if not path.is_file():
        raise RuntimeError("missing file: {}".format(path))
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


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
        (run_dir / "utility_overhead.json").is_file(),
        bool(list(run_dir.glob("train.*.log.tsv"))),
        bool(list(run_dir.glob("bboxeval.*.log.tsv"))),
    ))


def describe(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def record(group, mode, seed, run_dir):
    train = last_tsv(next(iter(run_dir.glob("train.*.log.tsv"))))
    evaluation = last_tsv(next(iter(run_dir.glob("bboxeval.*.log.tsv"))))
    final_key = next(
        (key for key in train if "accuracy/fidelity" in key and "best" not in key),
        None,
    )
    best_key = next(
        (key for key in train if "best_accuracy/fidelity" in key), None
    )
    final_accuracy, final_fidelity = pair(train.get(final_key) if final_key else None)
    best_accuracy, best_fidelity = pair(train.get(best_key) if best_key else None)
    transfer = load_json(run_dir / "sifra_general_transfer_verification.json")
    substitute = load_json(run_dir / "sifra_general_substitute_verification.json")
    evidence = substitute.get("expected_user_evidence") or {}
    return {
        "group": group,
        "mode": mode,
        "seed": seed,
        "run_dir": str(run_dir),
        "protected_accuracy": number(evaluation.get("accuracy")),
        "final_extracted_accuracy": final_accuracy,
        "final_fidelity": final_fidelity,
        "best_extracted_accuracy": best_accuracy,
        "best_fidelity": best_fidelity,
        "transfer_accepted": transfer.get("accepted"),
        "transfer_rank": transfer.get("expected_user_rank"),
        "substitute_accepted": substitute.get("accepted"),
        "substitute_attributed_user": substitute.get("attributed_user"),
        "substitute_rank": substitute.get("expected_user_rank"),
        "substitute_score_gap": number(substitute.get("score_gap")),
        "substitute_p_value": number(evidence.get("p_value")),
    }


def summarize(records):
    nodefense = [row for row in records if row["mode"] == "nodefense"]
    sifra = [row for row in records if row["mode"] == "sifra"]
    return {
        "protocol": {
            "dataset": "CIFAR100",
            "victim_and_substitute": "ImageNet-initialized torchvision ResNet-50",
            "query_budget": 50000,
            "substitute_epochs": 100,
            "payload_bits": 600,
            "bits_per_class": 6,
            "candidate_count": 1000,
            "seeds": list(SEEDS),
        },
        "nodefense_control": {
            "runs": len(nodefense),
            "transfer_false_accepts": sum(row["transfer_accepted"] is True for row in nodefense),
            "substitute_false_accepts": sum(row["substitute_accepted"] is True for row in nodefense),
            "best_extracted_accuracy": describe(nodefense, "best_extracted_accuracy"),
            "best_fidelity": describe(nodefense, "best_fidelity"),
        },
        "sifra": {
            "runs": len(sifra),
            "transfer_strict_accepted": sum(row["transfer_accepted"] is True for row in sifra),
            "substitute_strict_accepted": sum(row["substitute_accepted"] is True for row in sifra),
            "substitute_correct_rank1": sum(row["substitute_rank"] == 1 for row in sifra),
            "best_extracted_accuracy": describe(sifra, "best_extracted_accuracy"),
            "best_fidelity": describe(sifra, "best_fidelity"),
            "substitute_score_gap": describe(sifra, "substitute_score_gap"),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    selected = {}
    for run_dir in args.run_root.iterdir():
        if not run_dir.is_dir() or not complete(run_dir):
            continue
        match = PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        group, mode, seed, job = match.groups()
        key = group, mode, int(seed)
        if key not in selected or int(job) > selected[key][0]:
            selected[key] = (int(job), run_dir)

    required = [
        (group, mode, seed)
        for group, mode in (("I1", "nodefense"), ("I2", "sifra"))
        for seed in SEEDS
    ]
    missing = [key for key in required if key not in selected]
    if missing:
        raise RuntimeError("incomplete Group I-v2 matrix: {}".format(missing))

    records = [
        record(group, mode, seed, selected[(group, mode, seed)][1])
        for group, mode, seed in required
    ]
    summary = summarize(records)
    control = summary["nodefense_control"]
    if control["transfer_false_accepts"] or control["substitute_false_accepts"]:
        raise RuntimeError("NoDefense control produced a false attribution")

    args.result_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.result_root / "group_I_v2_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_path = args.result_root / "group_I_v2_summary.json"
    json_path.write_text(
        json.dumps({"runs": records, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("records:", len(records))
    print("SIFRA strict substitute accepts: {}/{}".format(
        summary["sifra"]["substitute_strict_accepted"], summary["sifra"]["runs"]
    ))
    print("saved:", csv_path)
    print("saved:", json_path)


if __name__ == "__main__":
    main()
