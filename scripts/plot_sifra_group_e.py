"""Create Group E encoder and verifier ablation figures from frozen records."""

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


STUDIES = (
    ("strength", ("0.05", "0.10", "0.20", "0.40"), "Mix strength"),
    ("capacity", ("10", "20", "30", "40"), "Fingerprint payload (bits)"),
    ("gate", ("riskonly", "constant", "full"), "Embedding gate"),
)
COLORS = {
    "protected_accuracy": "#009e73",
    "best_fidelity": "#6c757d",
    "strict_correct": "#0072b2",
    "rank1": "#56b4e9",
}
LABELS = {
    "protected_accuracy": "Protected accuracy",
    "best_fidelity": "Best substitute fidelity",
    "strict_correct": "Strict correct attribution",
    "rank1": "Rank-1 attribution",
}
GAPS = ("0.0", "0.01", "0.03", "0.05", "0.10")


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


def percent(value):
    if value is None:
        return None
    return 100.0 * value if abs(value) <= 1.0 + 1e-9 else value


def mean_std(values):
    if len(values) != 3:
        raise RuntimeError("expected three seed values, found {}".format(len(values)))
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values), "values": values}


def read_extraction_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            row = dict(row)
            row["seed"] = int(row["seed"])
            row["transfer_accepted"] = boolean(row["transfer_accepted"])
            row["substitute_accepted"] = boolean(row["substitute_accepted"])
            row["substitute_rank"] = int(row["substitute_rank"])
            for field in ("protected_accuracy", "best_fidelity"):
                row[field] = number(row.get(field))
            rows.append(row)
    return rows


def read_verifier_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            row = dict(row)
            row["seed"] = int(row["seed"])
            row["sample_count"] = int(row["sample_count"])
            row["expected_user_rank"] = (
                int(row["expected_user_rank"])
                if row.get("expected_user_rank") not in (None, "", "None")
                else None
            )
            for gap in GAPS:
                row["accepted_gap_" + gap] = boolean(row.get("accepted_gap_" + gap))
            rows.append(row)
    return rows


def make_encoder_data(rows):
    # E1--E3 contribute 24 new records and the three A3 reference settings
    # contribute nine reused records: (4 + 4 + 3) configurations x 3 seeds.
    if len(rows) != 33:
        raise RuntimeError("expected 33 Group E extraction records")
    data = {}
    for study, variants, _ in STUDIES:
        data[study] = {}
        for variant in variants:
            chosen = [
                row for row in rows
                if row["study"] == study and row["variant"] == variant
            ]
            metrics = {
                "protected_accuracy": [percent(row["protected_accuracy"]) for row in chosen],
                "best_fidelity": [percent(row["best_fidelity"]) for row in chosen],
                "strict_correct": [
                    100.0 * float(row["substitute_accepted"] and row["substitute_rank"] == 1)
                    for row in chosen
                ],
                "rank1": [100.0 * float(row["substitute_rank"] == 1) for row in chosen],
            }
            if any(any(value is None for value in values) for values in metrics.values()):
                raise RuntimeError("missing numeric E-study metric for {} {}".format(study, variant))
            data[study][variant] = {key: mean_std(values) for key, values in metrics.items()}
    return data


def plot_encoder(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.7), sharey="row")
    top_metrics = ("protected_accuracy", "best_fidelity")
    bottom_metrics = ("strict_correct", "rank1")
    for column, (study, variants, title) in enumerate(STUDIES):
        positions = np.arange(len(variants))
        for axis, metrics, ylabel in (
            (axes[0, column], top_metrics, "Performance (%)"),
            (axes[1, column], bottom_metrics, "Attribution (%)"),
        ):
            width = 0.36
            for index, metric in enumerate(metrics):
                offset = (index - 0.5) * width
                values = [data[study][variant][metric] for variant in variants]
                axis.bar(
                    positions + offset,
                    [item["mean"] for item in values],
                    width,
                    yerr=[item["std"] for item in values],
                    capsize=3,
                    color=COLORS[metric],
                    edgecolor="black",
                    linewidth=0.65,
                    label=LABELS[metric],
                )
            axis.set_ylim(0, 105)
            axis.set_xticks(positions, variants)
            axis.grid(axis="y", alpha=0.25, linewidth=0.6)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            if column == 0:
                axis.set_ylabel(ylabel)
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel("Configuration")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles2, labels2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles + handles2,
        labels + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout()
    stem = output / "figure_E1_encoder_ablation"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def make_verifier_data(rows):
    if len(rows) != 72:
        raise RuntimeError("expected 72 Group E verifier records")
    sample_counts = tuple(sorted({row["sample_count"] for row in rows}))
    expected = {
        (mode, seed, source, count)
        for mode in ("nodefense", "sifra")
        for seed in (7, 42, 123)
        for source in ("transfer", "substitute")
        for count in sample_counts
    }
    actual = {(row["mode"], row["seed"], row["source"], row["sample_count"]) for row in rows}
    if actual != expected:
        raise RuntimeError("Group E verifier matrix is incomplete")
    data = {"sample_counts": sample_counts, "sifra": {}, "nodefense": {}}
    for source in ("transfer", "substitute"):
        data["sifra"][source] = {}
        data["nodefense"][source] = {}
        for gap in GAPS:
            data["sifra"][source][gap] = {}
            data["nodefense"][source][gap] = {}
            for count in sample_counts:
                sifra_values = [
                    100.0 * float(
                        row["accepted_gap_" + gap] and row["expected_user_rank"] == 1
                    )
                    for row in rows
                    if row["mode"] == "sifra" and row["source"] == source and row["sample_count"] == count
                ]
                null_values = [
                    100.0 * float(row["accepted_gap_" + gap])
                    for row in rows
                    if row["mode"] == "nodefense" and row["source"] == source and row["sample_count"] == count
                ]
                data["sifra"][source][gap][str(count)] = mean_std(sifra_values)
                data["nodefense"][source][gap][str(count)] = mean_std(null_values)
    return data


def plot_verifier(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    palette = {"0.0": "#56b4e9", "0.01": "#009e73", "0.03": "#0072b2", "0.05": "#cc79a7", "0.10": "#d55e00"}
    counts = data["sample_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55), sharey=True)
    for axis, source in zip(axes, ("transfer", "substitute")):
        for gap in GAPS:
            values = [data["sifra"][source][gap][str(count)] for count in counts]
            axis.errorbar(
                counts,
                [item["mean"] for item in values],
                yerr=[item["std"] for item in values],
                color=palette[gap],
                marker="o",
                linewidth=1.8,
                markersize=4,
                capsize=3,
                label="SIFRA, gap >= {}".format(gap),
            )
        baseline = [data["nodefense"][source]["0.03"][str(count)] for count in counts]
        axis.errorbar(
            counts,
            [item["mean"] for item in baseline],
            yerr=[item["std"] for item in baseline],
            color="#222222",
            linestyle="--",
            marker="x",
            linewidth=1.2,
            markersize=5,
            capsize=3,
            label="NoDefense false accept, gap >= 0.03",
        )
        axis.set_xscale("log", base=2)
        axis.set_xticks(counts, [str(count) for count in counts])
        axis.set_ylim(-3, 105)
        axis.set_xlabel("Verification samples")
        axis.set_title(SOURCE_TITLE[source])
        axis.grid(which="major", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Decision rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)
    fig.tight_layout()
    stem = output / "figure_E2_verifier_calibration"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


SOURCE_TITLE = {"transfer": "API responses", "substitute": "Extracted substitute"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extraction-csv", type=Path, required=True)
    parser.add_argument("--verifier-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.extraction_csv, args.verifier_csv):
        if not path.is_file():
            raise RuntimeError("missing Group E CSV: {}".format(path))
    encoder_data = make_encoder_data(read_extraction_rows(args.extraction_csv))
    verifier_data = make_verifier_data(read_verifier_rows(args.verifier_csv))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    encoder_stem = plot_encoder(encoder_data, args.out_dir)
    verifier_stem = plot_verifier(verifier_data, args.out_dir)
    data_path = args.out_dir / "figure_E_data.json"
    data_path.write_text(
        json.dumps({"encoder": encoder_data, "verifier": verifier_data}, indent=2),
        encoding="utf-8",
    )
    print("saved:", encoder_stem.with_suffix(".pdf"))
    print("saved:", verifier_stem.with_suffix(".pdf"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
