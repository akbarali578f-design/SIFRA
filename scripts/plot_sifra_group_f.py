"""Create Group F fingerprint-removal robustness figures from frozen records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_ATTACKS = {
    "rounding": (4.0, 3.0, 2.0, 1.0, 0.0),
    "topk": (5.0, 3.0, 2.0, 1.0),
    "temperature": (0.5, 0.75, 1.5, 2.0, 5.0),
    "noise": (1e-4, 5e-4, 1e-3, 5e-3, 1e-2),
}
OUTPUT_TITLES = {
    "rounding": "Rounding",
    "topk": "Top-k truncation",
    "temperature": "Temperature scaling",
    "noise": "Additive noise",
}
MODEL_ATTACKS = {
    "pruning": (0.1, 0.3, 0.5, 0.7, 0.9),
    "finetune": (0.0, 1.0, 5.0, 10.0),
}
SOURCES = ("transfer", "substitute")
SOURCE_LABELS = {"transfer": "API responses", "substitute": "Extracted substitute"}
SOURCE_COLORS = {"transfer": "#009e73", "substitute": "#0072b2"}


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def boolean(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def mean_std(values):
    if len(values) != 3:
        raise RuntimeError("expected three seed values, found {}".format(len(values)))
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values), "values": values}


def read_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            row = dict(row)
            row["seed"] = int(row["seed"])
            row["level"] = float(row["level"])
            row["correct_attribution"] = boolean(row["correct_attribution"])
            row["accepted"] = boolean(row["accepted"])
            row["expected_user_rank"] = int(row["expected_user_rank"])
            for field in ("top1_preservation", "mean_l1", "test_accuracy", "actual_sparsity"):
                row[field] = number(row.get(field))
            rows.append(row)
    return rows


def close(a, b):
    return abs(a - b) <= 1e-10 * max(1.0, abs(a), abs(b))


def chosen(rows, attack, source, level):
    values = [
        row for row in rows
        if row["attack"] == attack
        and row["source"] == source
        and close(row["level"], level)
    ]
    if len(values) != 3:
        raise RuntimeError(
            "expected three records for attack={}, source={}, level={}; found {}".format(
                attack, source, level, len(values)
            )
        )
    return values


def strict_correct(rows):
    return 100.0 * float(rows["correct_attribution"])


def rank1(rows):
    return 100.0 * float(rows["expected_user_rank"] == 1)


def output_data(rows):
    data = {}
    for attack, levels in OUTPUT_ATTACKS.items():
        data[attack] = {}
        for source in SOURCES:
            data[attack][source] = {}
            for level in levels:
                records = chosen(rows, attack, source, level)
                data[attack][source][str(level)] = mean_std(
                    [strict_correct(record) for record in records]
                )
    return data


def model_data(rows):
    data = {}
    for attack, levels in MODEL_ATTACKS.items():
        data[attack] = {}
        for level in levels:
            records = chosen(rows, attack, "substitute", level)
            metrics = {
                "strict_correct": [strict_correct(record) for record in records],
                "rank1": [rank1(record) for record in records],
                "top1_preservation": [
                    100.0 * record["top1_preservation"] for record in records
                ],
            }
            if any(any(value is None for value in values) for values in metrics.values()):
                raise RuntimeError("missing model-removal metric for {} {}".format(attack, level))
            data[attack][str(level)] = {key: mean_std(values) for key, values in metrics.items()}
    return data


def level_labels(attack, levels):
    if attack == "rounding":
        return ["{} dp".format(int(level)) for level in levels]
    if attack == "topk":
        return ["top-{}".format(int(level)) for level in levels]
    if attack == "temperature":
        return ["T={:g}".format(level) for level in levels]
    if attack == "noise":
        return ["{:.0e}".format(level) for level in levels]
    if attack == "pruning":
        return ["{}%".format(int(100 * level)) for level in levels]
    return ["{}".format(int(level)) for level in levels]


def plot_output(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.25), sharey=True)
    for axis, (attack, levels) in zip(axes, OUTPUT_ATTACKS.items()):
        positions = np.arange(len(levels))
        for source in SOURCES:
            values = [data[attack][source][str(level)] for level in levels]
            axis.errorbar(
                positions,
                [item["mean"] for item in values],
                yerr=[item["std"] for item in values],
                color=SOURCE_COLORS[source],
                marker="o" if source == "transfer" else "s",
                linewidth=2.0,
                markersize=5,
                capsize=3,
                label=SOURCE_LABELS[source],
            )
        axis.set_ylim(-3, 105)
        axis.set_xticks(positions, level_labels(attack, levels), rotation=25)
        axis.set_xlabel("Removal setting")
        axis.set_title(OUTPUT_TITLES[attack])
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Strict correct attribution (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
    fig.tight_layout()
    stem = output / "figure_F1_output_removal_robustness"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def plot_model(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    styles = {
        "strict_correct": ("#0072b2", "o", "Strict correct attribution"),
        "rank1": ("#56b4e9", "s", "Rank-1 attribution"),
        "top1_preservation": ("#d55e00", "^", "Top-1 output preservation"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.45), sharey=True)
    for axis, (attack, levels) in zip(axes, MODEL_ATTACKS.items()):
        positions = np.arange(len(levels))
        for metric, (color, marker, label) in styles.items():
            values = [data[attack][str(level)][metric] for level in levels]
            axis.errorbar(
                positions,
                [item["mean"] for item in values],
                yerr=[item["std"] for item in values],
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=5,
                capsize=3,
                label=label,
            )
        axis.set_ylim(-3, 105)
        axis.set_xticks(positions, level_labels(attack, levels))
        axis.set_xlabel("{} level".format("Pruning" if attack == "pruning" else "Fine-tuning epochs"))
        axis.set_title("Weight pruning" if attack == "pruning" else "Clean-data fine-tuning")
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False)
    fig.tight_layout()
    stem = output / "figure_F2_model_removal_robustness"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.is_file():
        raise RuntimeError("missing Group F CSV: {}".format(args.csv))
    rows = read_rows(args.csv)
    if len(rows) != 141:
        raise RuntimeError("expected 141 Group F records, found {}".format(len(rows)))
    output_values = output_data(rows)
    model_values = model_data(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_stem = plot_output(output_values, args.out_dir)
    model_stem = plot_model(model_values, args.out_dir)
    data_path = args.out_dir / "figure_F_data.json"
    data_path.write_text(
        json.dumps({"output_removal": output_values, "model_removal": model_values}, indent=2),
        encoding="utf-8",
    )
    print("records:", len(rows))
    print("saved:", output_stem.with_suffix(".pdf"))
    print("saved:", model_stem.with_suffix(".pdf"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
