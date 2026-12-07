"""Create an honest cross-architecture boundary figure for Group H1."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEEDS = (7, 42, 123)
SOURCES = ("transfer", "substitute")
SOURCE_LABELS = {"transfer": "API responses", "substitute": "ResNet-18 substitute"}
MODES = ("nodefense", "sifra")
LABELS = {"nodefense": "NoDefense", "sifra": "SIFRA"}
COLORS = {"nodefense": "#6c757d", "sifra": "#0072b2"}
EXPECTED_USER = "user-0017"
PATTERN = re.compile(
    r"H1-resnet18-(nodefense|sifra)-B50000-E30-S(7|42|123)-(\d+)(?:_\d+)?$"
)


def load_json(path):
    if not path.is_file():
        raise RuntimeError("missing verification report: {}".format(path))
    return json.loads(path.read_text(encoding="utf-8"))


def select_runs(root):
    selected = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        match = PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        mode, seed, job = match.groups()
        key = mode, int(seed)
        transfer = run_dir / "sifra_general_transfer_verification.json"
        substitute = run_dir / "sifra_general_substitute_verification.json"
        if not transfer.is_file() or not substitute.is_file():
            continue
        previous = selected.get(key)
        if previous is None or int(job) > previous[0]:
            selected[key] = (int(job), run_dir)
    expected = {(mode, seed) for mode in MODES for seed in SEEDS}
    if set(selected) != expected:
        raise RuntimeError(
            "Group H1 matrix incomplete; missing={}, extra={}".format(
                sorted(expected - set(selected)), sorted(set(selected) - expected)
            )
        )
    return {key: value[1] for key, value in selected.items()}


def summarize(root):
    runs = select_runs(root)
    output = {source: {mode: [] for mode in MODES} for source in SOURCES}
    for (mode, seed), run_dir in runs.items():
        for source in SOURCES:
            report = load_json(run_dir / "sifra_general_{}_verification.json".format(source))
            if mode == "sifra":
                strict_correct = (
                    report.get("accepted") is True
                    and report.get("attributed_user") == EXPECTED_USER
                )
                rank1 = report.get("expected_user_rank") == 1
            else:
                # NoDefense has no assigned user. Any acceptance is a false accept,
                # and cannot count as a correct attribution or Rank-1 result.
                strict_correct = False
                rank1 = False
            output[source][mode].append(
                {
                    "seed": seed,
                    "strict_correct": strict_correct,
                    "rank1": rank1,
                    "accepted": report.get("accepted") is True,
                    "run_dir": str(run_dir),
                }
            )
    for source in SOURCES:
        for mode in MODES:
            if len(output[source][mode]) != 3:
                raise RuntimeError("expected three H1 runs for {} / {}".format(source, mode))
    return output


def rate(records, field):
    return 100.0 * sum(row[field] for row in records) / len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.group_root.is_dir():
        raise RuntimeError("missing Group H root: {}".format(args.group_root))
    data = summarize(args.group_root)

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
            values = [rate(data[source][mode], metric) for source in SOURCES]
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
                    count = sum(item[metric] for item in data[source][mode])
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
        "CIFAR-10, VGG16-BN victim to ImageNet-initialized ResNet-18 substitute, "
        "1,000 candidate users, 50k queries. This experiment defines a cross-architecture limitation.",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "figure_H1_cross_architecture_boundary"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data_path = args.out_dir / "figure_H_data.json"
    data_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("saved:", stem.with_suffix(".pdf"))
    print("saved:", stem.with_suffix(".png"))
    print("saved:", data_path)


if __name__ == "__main__":
    main()
