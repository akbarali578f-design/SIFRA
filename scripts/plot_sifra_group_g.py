"""Create the final CIFAR-100 (Group G v3) attribution figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ATTACKS = ("naive", "smoothing")
ATTACK_LABELS = {"naive": "Naive", "smoothing": "Smoothing"}
EXPECTED_USER = "user-0017"


def rates(summary):
    runs = summary.get("runs")
    if not isinstance(runs, list) or len(runs) != 18:
        raise RuntimeError("expected 18 final Group G records")
    output = {}
    for attack in ATTACKS:
        chosen = [
            row for row in runs
            if row.get("version") == "v3-bpc6"
            and row.get("attack") == attack
            and row.get("mode") == "sifra"
        ]
        if len(chosen) != 3:
            raise RuntimeError("expected three selected bpc6 SIFRA runs for {}".format(attack))
        output[attack] = {
            "runs": len(chosen),
            "strict_correct": sum(
                row.get("substitute_accepted") is True
                and row.get("substitute_attributed_user") == EXPECTED_USER
                for row in chosen
            ),
            "rank1": sum(row.get("substitute_rank") == 1 for row in chosen),
        }
    controls = summary.get("control_validation") or {}
    if controls.get("bits_per_class") != 6 or controls.get("payload_bits") != 600:
        raise RuntimeError("Group G control report is not the selected bpc6 configuration")
    if controls.get("candidate_count") != 1000 or controls.get("total_reports") != 12:
        raise RuntimeError("unexpected Group G control matrix")
    if controls.get("false_accepts") != 0 or controls.get("all_rejected") is not True:
        raise RuntimeError("unencoded Group G control was not consistently rejected")
    return output, controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.summary.is_file():
        raise RuntimeError("missing final Group G v3 summary: {}".format(args.summary))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    data, controls = rates(summary)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    positions = np.arange(len(ATTACKS))
    values = {
        "strict_correct": [100.0 * data[attack]["strict_correct"] / data[attack]["runs"] for attack in ATTACKS],
        "rank1": [100.0 * data[attack]["rank1"] / data[attack]["runs"] for attack in ATTACKS],
    }
    titles = {
        "strict_correct": "Strict correct attribution",
        "rank1": "Rank-1 attribution",
    }
    colors = {"strict_correct": "#0072b2", "rank1": "#56b4e9"}
    for axis, metric in zip(axes, ("strict_correct", "rank1")):
        bars = axis.bar(
            positions,
            values[metric],
            width=0.58,
            color=colors[metric],
            edgecolor="black",
            linewidth=0.7,
        )
        for bar, attack in zip(bars, ATTACKS):
            count = data[attack][metric]
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                max(2.0, bar.get_height() - 8.0),
                "{}/{}".format(count, data[attack]["runs"]),
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold",
            )
        axis.set_xticks(positions, [ATTACK_LABELS[attack] for attack in ATTACKS])
        axis.set_ylim(0, 105)
        axis.set_title(titles[metric])
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Rate (%)")
    fig.text(
        0.5,
        -0.02,
        "CIFAR-100, 1,000 candidate users, 600-bit payload (6 bits/class), 50k queries. "
        "Unencoded bpc6 controls: 0/12 false accepts.",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "figure_G1_cifar100_bpc6_attribution"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data_path = args.out_dir / "figure_G_data.json"
    data_path.write_text(
        json.dumps({"selected_bpc6": data, "control_validation": controls}, indent=2),
        encoding="utf-8",
    )
    print("saved:", stem.with_suffix(".pdf"))
    print("saved:", stem.with_suffix(".png"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
