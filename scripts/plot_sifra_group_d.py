"""Create Group D user-level attribution figures from frozen summary records."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCALES = (100, 1000, 10000)
SOURCES = ("transfer", "substitute")
SOURCE_LABELS = {"transfer": "API responses", "substitute": "Extracted substitute"}
METHODS = ("nodefense", "sifra")
LABELS = {"nodefense": "NoDefense", "sifra": "SIFRA"}
COLORS = {"nodefense": "#6c757d", "sifra": "#0072b2"}


def wilson_interval(successes, trials, z=1.96):
    """Return a two-sided Wilson 95% interval for a binomial rate."""
    if trials <= 0:
        return 0.0, 1.0
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(
        rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def mean_std(values):
    if len(values) != 3:
        raise RuntimeError("expected three seed values, found {}".format(len(values)))
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values), "values": values}


def strict_correct_rate(record):
    return float(
        record.get("accepted") is True and record.get("expected_user_rank") == 1
    )


def make_scale_data(summary):
    records = summary.get("scale_runs")
    if not isinstance(records, list) or len(records) != 36:
        raise RuntimeError("expected 36 Group D candidate-scale records")
    output = {}
    for source in SOURCES:
        output[source] = {}
        for method in METHODS:
            output[source][method] = {}
            for scale in SCALES:
                values = [
                    100.0 * strict_correct_rate(record)
                    for record in records
                    if record.get("source") == source
                    and record.get("mode") == method
                    and record.get("candidate_count") == scale
                ]
                output[source][method][str(scale)] = mean_std(values)
    return output


def make_null_data(summary):
    records = summary.get("null_runs")
    if not isinstance(records, list) or len(records) != 6:
        raise RuntimeError("expected six Group D null-stress records")
    output = {}
    for source in SOURCES:
        chosen = [record for record in records if record.get("source") == source]
        trials = sum(int(record["trials"]) for record in chosen)
        false_accepts = sum(int(record["false_accepts"]) for record in chosen)
        lower, upper = wilson_interval(false_accepts, trials)
        output[source] = {
            "trials": trials,
            "false_accepts": false_accepts,
            "rate_percent": 100.0 * false_accepts / trials,
            "wilson_95_percent": [100.0 * lower, 100.0 * upper],
        }
    return output


def plot_scale(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.45), sharey=True)
    positions = np.arange(len(SCALES))
    width = 0.36
    for axis, source in zip(axes, SOURCES):
        for index, method in enumerate(METHODS):
            offset = (index - 0.5) * width
            values = [data[source][method][str(scale)] for scale in SCALES]
            axis.bar(
                positions + offset,
                [item["mean"] for item in values],
                width,
                yerr=[item["std"] for item in values],
                capsize=3,
                color=COLORS[method],
                edgecolor="black",
                linewidth=0.7,
                label=LABELS[method],
            )
        axis.set_xticks(positions, ["100", "1k", "10k"])
        axis.set_xlabel("Candidate users")
        axis.set_title(SOURCE_LABELS[source])
        axis.set_ylim(0, 105)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Strict correct attribution (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
    fig.tight_layout()
    stem = output / "figure_D1_candidate_scale_attribution"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def plot_null_stress(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axis = plt.subplots(figsize=(5.1, 3.45))
    positions = np.arange(len(SOURCES))
    values = [data[source]["rate_percent"] for source in SOURCES]
    lower = [
        value - data[source]["wilson_95_percent"][0]
        for source, value in zip(SOURCES, values)
    ]
    upper = [
        data[source]["wilson_95_percent"][1] - value
        for source, value in zip(SOURCES, values)
    ]
    bars = axis.bar(
        positions,
        values,
        yerr=[lower, upper],
        capsize=4,
        color=["#56b4e9", "#0072b2"],
        edgecolor="black",
        linewidth=0.7,
        width=0.55,
    )
    ymax = max(0.15, max(value + error for value, error in zip(values, upper)) * 1.35)
    axis.set_ylim(0, ymax)
    axis.set_xticks(positions, [SOURCE_LABELS[source] for source in SOURCES])
    axis.set_ylabel("False-accept rate (%)")
    axis.set_title("Unencoded-output false-accept stress test")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for bar, source, value, error in zip(bars, SOURCES, values, upper):
        label = "{}/{}".format(data[source]["false_accepts"], data[source]["trials"])
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + error + ymax * 0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    stem = output / "figure_D2_unencoded_false_accept"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.summary.is_file():
        raise RuntimeError("missing Group D summary: {}".format(args.summary))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    scale_data = make_scale_data(summary)
    null_data = make_null_data(summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scale_stem = plot_scale(scale_data, args.out_dir)
    null_stem = plot_null_stress(null_data, args.out_dir)
    data_path = args.out_dir / "figure_D_data.json"
    data_path.write_text(
        json.dumps({"candidate_scale": scale_data, "null_stress": null_data}, indent=2),
        encoding="utf-8",
    )
    print("saved:", scale_stem.with_suffix(".pdf"))
    print("saved:", null_stem.with_suffix(".pdf"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
