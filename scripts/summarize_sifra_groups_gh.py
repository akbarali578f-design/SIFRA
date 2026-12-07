"""Strictly validate and aggregate SIFRA dataset/architecture generalization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


SEEDS = (7, 42, 123)
G_PATTERN = re.compile(
    r"(G[1-4])-(?:(top1|smoothing)-)?(nodefense|sifra)-"
    r"CIFAR100-B50000-E30-S(7|42|123)-(\d+)(?:_\d+)?$"
)
H_PATTERN = re.compile(r"(H[12])-(resnet18|alexnet)-(nodefense|sifra)-B50000-E30-S(7|42|123)-(\d+)(?:_\d+)?$")


def load_json(path):
    if not path.is_file():
        raise RuntimeError("missing result: {}".format(path))
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def last_tsv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return rows[-1] if rows else {}


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def pair(value):
    if not value:
        return None, None
    values = value.split("/")
    return number(values[0]), number(values[1]) if len(values) > 1 else None


def complete(run_dir):
    return all((
        (run_dir / "sifra_general_transfer_verification.json").is_file(),
        (run_dir / "sifra_general_substitute_verification.json").is_file(),
        bool(list(run_dir.glob("train.*.log.tsv"))),
        bool(list(run_dir.glob("bboxeval.*.log.tsv"))),
    ))


def select(root, pattern, expected_keys):
    selected = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        match = pattern.fullmatch(run_dir.name)
        if match is None or not complete(run_dir):
            continue
        groups = match.groups()
        if pattern is G_PATTERN:
            attack = groups[1] or "naive"
            key = groups[0], attack, groups[2], int(groups[3])
            job = int(groups[4])
        else:
            key = groups[1], groups[2], int(groups[3])
            job = int(groups[4])
        if key not in selected or job > selected[key][0]:
            selected[key] = job, run_dir
    if set(selected) != set(expected_keys):
        raise RuntimeError(
            "matrix incomplete: missing={}, extra={}".format(
                sorted(set(expected_keys) - set(selected)),
                sorted(set(selected) - set(expected_keys)),
            )
        )
    return {key: value[1] for key, value in selected.items()}


def record(run_dir, group, dataset, architecture, attack, mode, seed):
    train = last_tsv(next(iter(run_dir.glob("train.*.log.tsv"))))
    eval_row = last_tsv(next(iter(run_dir.glob("bboxeval.*.log.tsv"))))
    final_key = next((key for key in train if "accuracy/fidelity" in key and "best" not in key), None)
    best_key = next((key for key in train if "best_accuracy/fidelity" in key), None)
    final_acc, final_fid = pair(train.get(final_key) if final_key else None)
    best_acc, best_fid = pair(train.get(best_key) if best_key else None)
    transfer = load_json(run_dir / "sifra_general_transfer_verification.json")
    substitute = load_json(run_dir / "sifra_general_substitute_verification.json")
    evidence = substitute.get("expected_user_evidence") or {}
    return {
        "group": group,
        "dataset": dataset,
        "architecture": architecture,
        "attack": attack,
        "mode": mode,
        "seed": seed,
        "run_dir": str(run_dir),
        "protected_accuracy": number(eval_row.get("accuracy")),
        "final_extracted_accuracy": final_acc,
        "final_fidelity": final_fid,
        "best_extracted_accuracy": best_acc,
        "best_fidelity": best_fid,
        "transfer_accepted": transfer.get("accepted"),
        "transfer_rank": transfer.get("expected_user_rank"),
        "substitute_accepted": substitute.get("accepted"),
        "substitute_attributed_user": substitute.get("attributed_user"),
        "substitute_rank": substitute.get("expected_user_rank"),
        "substitute_score_gap": number(substitute.get("score_gap")),
        "substitute_agreement": number(evidence.get("agreement")),
        "substitute_p_value": number(evidence.get("p_value")),
    }


def summary(records):
    output = {}
    for architecture in sorted({row["architecture"] for row in records}):
        output[architecture] = {}
        for attack in sorted({row["attack"] for row in records if row["architecture"] == architecture}):
            output[architecture][attack] = {}
            for mode in ("nodefense", "sifra"):
                chosen = [
                    row for row in records
                    if row["architecture"] == architecture
                    and row["attack"] == attack
                    and row["mode"] == mode
                ]
                if not chosen:
                    continue
                output[architecture][attack][mode] = {
                    "runs": len(chosen),
                    "accepted": sum(row["substitute_accepted"] is True for row in chosen),
                    "correct_rank1": sum(row["substitute_rank"] == 1 for row in chosen),
                    "best_accuracy_mean": statistics.fmean(row["best_extracted_accuracy"] for row in chosen if row["best_extracted_accuracy"] is not None),
                    "best_fidelity_mean": statistics.fmean(row["best_fidelity"] for row in chosen if row["best_fidelity"] is not None),
                    "score_gap_mean": statistics.fmean(row["substitute_score_gap"] for row in chosen if row["substitute_score_gap"] is not None),
                }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("G", "H"), required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    if args.group == "G":
        keys = [
            ("G1", "naive", "nodefense", seed) for seed in SEEDS
        ] + [
            ("G2", "naive", "sifra", seed) for seed in SEEDS
        ] + [
            (group, attack, mode, seed)
            for group, attack in (("G3", "top1"), ("G4", "smoothing"))
            for mode in ("nodefense", "sifra")
            for seed in SEEDS
        ]
        selected = select(args.model_root, G_PATTERN, keys)
        records = [
            record(selected[key], key[0], "CIFAR100", "vgg16_bn", key[1], key[2], key[3])
            for key in keys
        ]
    else:
        keys = [(arch, mode, seed) for arch in ("resnet18", "alexnet") for mode in ("nodefense", "sifra") for seed in SEEDS]
        selected = select(args.model_root, H_PATTERN, keys)
        records = [record(selected[(arch, mode, seed)], "H1" if arch == "resnet18" else "H2", "CIFAR10", arch, "naive", mode, seed) for arch, mode, seed in keys]
    expected = 18 if args.group == "G" else 12
    if len(records) != expected:
        raise RuntimeError("expected {} records, found {}".format(expected, len(records)))
    args.result_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.result_root / "group_{}_runs.csv".format(args.group)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    output = args.result_root / "group_{}_summary.json".format(args.group)
    output.write_text(json.dumps({"runs": records, "summary": summary(records)}, indent=2), encoding="utf-8")
    print("records:", len(records))
    print("saved:", csv_path)
    print("saved:", output)


if __name__ == "__main__":
    main()
