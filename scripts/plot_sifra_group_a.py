"""Create publication figures from the frozen SIFRA Group A CSV table."""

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


GROUPS = {
    "A1": "NoDefense",
    "A2": "HoneyTunnel",
    "A3": "SIFRA",
    "A4": "DAWN",
    "A5": "EWE",
    "A6": "Composite",
    "A7": "MEA",
}
COLORS = {
    "NoDefense": "#8c8c8c",
    "HoneyTunnel": "#d55e00",
    "SIFRA": "#0072b2",
    "DAWN": "#cc79a7",
    "EWE": "#009e73",
    "Composite": "#e69f00",
    "MEA": "#56b4e9",
}


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            converted = dict(row)
            converted["seed"] = int(row["seed"])
            converted["accepted"] = row["accepted"].strip().lower() == "true"
            converted["expected_user_rank"] = number(row["expected_user_rank"])
            for key, value in row.items():
                if key not in {"group", "method", "seed", "run_dir", "accepted", "attributed_user"}:
                    converted[key] = number(value)
            rows.append(converted)
    return rows


def percent(value):
    if value is None:
        return None
    return 100.0 * value if abs(value) <= 1.0 + 1e-9 else value


def stats(rows, field):
    values = [percent(row[field]) for row in rows if row.get(field) is not None]
    if not values:
        return None, None, 0
    return (
        statistics.fmean(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
        len(values),
    )


def group_rows(rows, group):
    selected = [row for row in rows if row["group"] == group]
    if len(selected) != 3:
        raise RuntimeError("expected three seeds for {}, found {}".format(group, len(selected)))
    return selected


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, output_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(output_dir / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(output_dir / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def bar_with_error(axis, labels, means, errors, colors, title, ylabel, ylim=None):
    indices = np.arange(len(labels))
    axis.bar(
        indices,
        means,
        yerr=errors,
        capsize=4,
        width=0.68,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
    )
    axis.set_xticks(indices, labels, rotation=18, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    if ylim is not None:
        axis.set_ylim(*ylim)


def figure_defense_tradeoff(rows, output_dir):
    groups = ("A1", "A2", "A3")
    labels = [GROUPS[group] for group in groups]
    selected = [group_rows(rows, group) for group in groups]
    colors = [COLORS[label] for label in labels]
    metrics = (
        ("protected_accuracy", "Protected victim utility", "Accuracy (%)"),
        ("best_extracted_accuracy", "Best substitute accuracy", "Accuracy (%)"),
        ("best_fidelity", "Best substitute fidelity", "Fidelity (%)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35))
    figure_data = {}
    for axis, (field, title, ylabel) in zip(axes, metrics):
        values = [stats(group, field) for group in selected]
        means = [value[0] for value in values]
        errors = [value[1] for value in values]
        bar_with_error(axis, labels, means, errors, colors, title, ylabel, (0, 100))
        figure_data[field] = {
            label: {"mean": mean, "std": error, "n": count}
            for label, (mean, error, count) in zip(labels, values)
        }
    save(fig, output_dir, "figure_A1_defense_utility_extraction")
    return figure_data


def figure_baseline_verification(rows, output_dir):
    groups = ("A4", "A5", "A6", "A7")
    labels = [GROUPS[group] for group in groups]
    selected = [group_rows(rows, group) for group in groups]
    victim = [stats(group, "baseline_victim_wsr") for group in selected]
    substitute = [stats(group, "baseline_substitute_wsr") for group in selected]
    if any(mean is None for mean, _, _ in victim + substitute):
        raise RuntimeError("missing baseline verification fields in Group A CSV")

    positions = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.bar(
        positions - width / 2,
        [value[0] for value in victim],
        width,
        yerr=[value[1] for value in victim],
        capsize=4,
        label="Protected victim",
        color="#4daf4a",
        edgecolor="black",
        linewidth=0.6,
    )
    axis.bar(
        positions + width / 2,
        [value[0] for value in substitute],
        width,
        yerr=[value[1] for value in substitute],
        capsize=4,
        label="Extracted substitute",
        color="#984ea3",
        edgecolor="black",
        linewidth=0.6,
    )
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Baseline verification success rate (%)")
    axis.set_title("Baseline verification retention after extraction")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False, loc="best")
    save(fig, output_dir, "figure_A2_baseline_verification_retention")
    return {
        label: {
            "victim_wsr": {"mean": item[0], "std": item[1], "n": item[2]},
            "substitute_wsr": {"mean": other[0], "std": other[1], "n": other[2]},
        }
        for label, item, other in zip(labels, victim, substitute)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.is_file():
        raise RuntimeError("missing Group A CSV: {}".format(args.csv))

    style()
    rows = read_rows(args.csv)
    if len(rows) != 21:
        raise RuntimeError("expected 21 Group A records, found {}".format(len(rows)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "defense_tradeoff": figure_defense_tradeoff(rows, args.out_dir),
        "baseline_verification": figure_baseline_verification(rows, args.out_dir),
    }
    data_path = args.out_dir / "figure_A_data.json"
    data_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("records:", len(rows))
    print("saved:", data_path)
    for path in sorted(args.out_dir.glob("figure_A*")):
        print("saved:", path)


if __name__ == "__main__":
    main()
