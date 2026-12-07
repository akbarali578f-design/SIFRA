"""Create Group C attack-robustness figures from frozen aggregate records."""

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


ATTACKS = ("naive", "top1", "smoothing", "s4l", "pbayes", "ddae")
ATTACK_LABELS = {
    "naive": "Naive",
    "top1": "Top-1",
    "smoothing": "Smoothing",
    "s4l": "S4L",
    "pbayes": "p-Bayes",
    "ddae": "D-DAE",
}
METHODS = ("nodefense", "sifra")
LABELS = {"nodefense": "NoDefense", "sifra": "SIFRA"}
COLORS = {"nodefense": "#6c757d", "sifra": "#0072b2"}


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def percent(value):
    if value is None:
        return None
    return 100.0 * value if abs(value) <= 1.0 + 1e-9 else value


def read_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            row = dict(row)
            row["seed"] = int(row["seed"])
            for field in (
                "best_extracted_accuracy",
                "best_fidelity",
                "final_extracted_accuracy",
                "final_fidelity",
                "protected_accuracy",
            ):
                row[field] = number(row.get(field))
            rows.append(row)
    return rows


def aggregate(rows, attack, method, field):
    values = [
        percent(row[field])
        for row in rows
        if row["attack"] == attack and row["method"] == method and row[field] is not None
    ]
    if len(values) != 3:
        raise RuntimeError(
            "expected three values for attack={}, method={}, field={}; found {}".format(
                attack, method, field, len(values)
            )
        )
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values),
        "values": values,
    }


def plot_metric(axis, values, field_title, ylabel):
    positions = np.arange(len(ATTACKS))
    width = 0.36
    for index, method in enumerate(METHODS):
        offset = (index - 0.5) * width
        means = [values[attack][method]["mean"] for attack in ATTACKS]
        errors = [values[attack][method]["std"] for attack in ATTACKS]
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=errors,
            capsize=3,
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.7,
            label=LABELS[method],
        )
    axis.set_ylim(0, 100)
    axis.set_xticks(positions, [ATTACK_LABELS[attack] for attack in ATTACKS])
    axis.set_ylabel(ylabel)
    axis.set_title(field_title)
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.is_file():
        raise RuntimeError("missing Group C CSV: {}".format(args.csv))

    rows = read_rows(args.csv)
    expected = {
        (attack, method, seed)
        for attack in ATTACKS
        for method in METHODS
        for seed in (7, 42, 123)
    }
    actual = {(row["attack"], row["method"], row["seed"]) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise RuntimeError("Group C CSV does not contain the frozen 6 x 2 x 3 matrix")

    figure_data = {
        field: {
            attack: {
                method: aggregate(rows, attack, method, field)
                for method in METHODS
            }
            for attack in ATTACKS
        }
        for field in ("best_extracted_accuracy", "best_fidelity")
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), sharey=True)
    plot_metric(
        axes[0],
        figure_data["best_extracted_accuracy"],
        "Extracted substitute accuracy",
        "Best accuracy (%)",
    )
    plot_metric(
        axes[1],
        figure_data["best_fidelity"],
        "Extracted substitute fidelity",
        "Best fidelity (%)",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "figure_C1_attack_utility_tradeoff"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data_path = args.out_dir / "figure_C_data.json"
    data_path.write_text(json.dumps(figure_data, indent=2), encoding="utf-8")
    print("records:", len(rows))
    print("saved:", stem.with_suffix(".pdf"))
    print("saved:", stem.with_suffix(".png"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
