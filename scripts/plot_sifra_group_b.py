"""Create the Group B query-budget figure from frozen aggregate records."""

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


BUDGETS = (1000, 5000, 10000, 20000, 50000)
METHODS = ("nodefense", "sifra")
LABELS = {"nodefense": "NoDefense", "sifra": "SIFRA"}
COLORS = {"nodefense": "#6c757d", "sifra": "#0072b2"}
MARKERS = {"nodefense": "o", "sifra": "s"}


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
            row["budget"] = int(row["budget"])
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


def aggregate(rows, method, budget, field):
    values = [
        percent(row[field])
        for row in rows
        if row["method"] == method and row["budget"] == budget and row[field] is not None
    ]
    if len(values) != 3:
        raise RuntimeError(
            "expected three values for method={}, budget={}, field={}; found {}".format(
                method, budget, field, len(values)
            )
        )
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values),
        "values": values,
    }


def plot_metric(axis, budgets, values, field_title, ylabel):
    for method in METHODS:
        means = [values[method][budget]["mean"] for budget in budgets]
        errors = [values[method][budget]["std"] for budget in budgets]
        axis.errorbar(
            budgets,
            means,
            yerr=errors,
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=6,
            linewidth=2.0,
            capsize=4,
            label=LABELS[method],
        )
    axis.set_xscale("log")
    axis.set_xticks(budgets, ["1k", "5k", "10k", "20k", "50k"])
    axis.set_ylim(0, 100)
    axis.set_xlabel("Query budget")
    axis.set_ylabel(ylabel)
    axis.set_title(field_title)
    axis.grid(which="major", alpha=0.25, linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.is_file():
        raise RuntimeError("missing Group B CSV: {}".format(args.csv))

    rows = read_rows(args.csv)
    if len(rows) != 30:
        raise RuntimeError("expected 30 Group B records, found {}".format(len(rows)))
    expected = {(method, budget, seed) for method in METHODS for budget in BUDGETS for seed in (7, 42, 123)}
    actual = {(row["method"], row["budget"], row["seed"]) for row in rows}
    if actual != expected:
        raise RuntimeError("Group B CSV does not contain the frozen 2 x 5 x 3 matrix")

    figure_data = {
        field: {
            method: {
                str(budget): aggregate(rows, method, budget, field)
                for budget in BUDGETS
            }
            for method in METHODS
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
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45), sharex=True)
    plot_metric(
        axes[0],
        BUDGETS,
        {
            method: {budget: figure_data["best_extracted_accuracy"][method][str(budget)] for budget in BUDGETS}
            for method in METHODS
        },
        "Extracted substitute accuracy",
        "Best accuracy (%)",
    )
    plot_metric(
        axes[1],
        BUDGETS,
        {
            method: {budget: figure_data["best_fidelity"][method][str(budget)] for budget in BUDGETS}
            for method in METHODS
        },
        "Extracted substitute fidelity",
        "Best fidelity (%)",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "figure_B1_query_budget_tradeoff"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data_path = args.out_dir / "figure_B_data.json"
    data_path.write_text(json.dumps(figure_data, indent=2), encoding="utf-8")
    print("records:", len(rows))
    print("saved:", stem.with_suffix(".pdf"))
    print("saved:", stem.with_suffix(".png"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
