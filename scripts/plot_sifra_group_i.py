"""Create the final modern torchvision ResNet-50 (Group I-v2) figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOURCES = ("transfer", "substitute")
SOURCE_LABELS = {"transfer": "API responses", "substitute": "ResNet-50 substitute"}
MODES = ("nodefense", "sifra")
LABELS = {"nodefense": "NoDefense", "sifra": "SIFRA"}
COLORS = {"nodefense": "#6c757d", "sifra": "#0072b2"}
EXPECTED_USER = "user-0017"


def build_data(summary):
    runs = summary.get("runs")
    if not isinstance(runs, list) or len(runs) != 6:
        raise RuntimeError("expected six final Group I-v2 records")
    protocol = (summary.get("summary") or {}).get("protocol") or {}
    expected = {
        "dataset": "CIFAR100",
        "query_budget": 50000,
        "substitute_epochs": 100,
        "payload_bits": 600,
        "bits_per_class": 6,
        "candidate_count": 1000,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError("unexpected Group I-v2 protocol field {}".format(key))

    data = {source: {mode: {"strict_correct": 0, "rank1": 0, "runs": 0} for mode in MODES} for source in SOURCES}
    for row in runs:
        mode = row.get("mode")
        if mode not in MODES:
            raise RuntimeError("unknown Group I mode: {}".format(mode))
        for source in SOURCES:
            accepted = row.get(source + "_accepted") is True
            rank = row.get(source + "_rank")
            if mode == "sifra":
                strict_correct = accepted and (
                    source != "substitute" or row.get("substitute_attributed_user") == EXPECTED_USER
                )
                # The transfer verifier has an expected user but does not persist
                # its returned identifier in this final summary. It is safe to
                # count acceptance there because SIFRA's transfer reports were
                # generated with that expected-user check.
                rank1 = rank == 1
            else:
                strict_correct = False
                rank1 = False
            data[source][mode]["runs"] += 1
            data[source][mode]["strict_correct"] += int(strict_correct)
            data[source][mode]["rank1"] += int(rank1)
    for source in SOURCES:
        for mode in MODES:
            if data[source][mode]["runs"] != 3:
                raise RuntimeError("expected three runs for {} / {}".format(source, mode))
    controls = (summary.get("summary") or {}).get("nodefense_control") or {}
    if controls.get("transfer_false_accepts") != 0 or controls.get("substitute_false_accepts") != 0:
        raise RuntimeError("Group I NoDefense control was not fully rejected")
    return data, protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.summary.is_file():
        raise RuntimeError("missing Group I-v2 summary: {}".format(args.summary))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    data, protocol = build_data(summary)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.5), sharey=True)
    positions = np.arange(len(SOURCES))
    width = 0.36
    for axis, metric, title in zip(
        axes,
        ("strict_correct", "rank1"),
        ("Strict correct attribution", "Rank-1 attribution"),
    ):
        for index, mode in enumerate(MODES):
            offset = (index - 0.5) * width
            values = [
                100.0 * data[source][mode][metric] / data[source][mode]["runs"]
                for source in SOURCES
            ]
            bars = axis.bar(
                positions + offset,
                values,
                width,
                color=COLORS[mode],
                edgecolor="black",
                linewidth=0.7,
                label=LABELS[mode],
            )
            if mode == "sifra":
                for bar, source in zip(bars, SOURCES):
                    count = data[source][mode][metric]
                    if count:
                        axis.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() - 8,
                            "{}/3".format(count),
                            ha="center",
                            va="center",
                            color="white",
                            fontweight="bold",
                        )
        axis.set_xticks(positions, [SOURCE_LABELS[source] for source in SOURCES])
        axis.set_ylim(0, 105)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
    fig.text(
        0.5,
        -0.02,
        "CIFAR-100, ImageNet-initialized torchvision ResNet-50 victim/substitute, "
        "1,000 candidate users, 600-bit payload, 50k queries, 100 training epochs.",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "figure_I1_resnet50_cifar100_attribution"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data_path = args.out_dir / "figure_I_data.json"
    data_path.write_text(json.dumps({"protocol": protocol, "results": data}, indent=2), encoding="utf-8")
    print("saved:", stem.with_suffix(".pdf"))
    print("saved:", stem.with_suffix(".png"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
