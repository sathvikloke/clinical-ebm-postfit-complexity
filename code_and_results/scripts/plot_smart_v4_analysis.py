#!/usr/bin/env python3






from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
COMPARISONS = (
    ("NAT_F_ADAPT", "HGB4_F"),
    ("NAT_F_ADAPT", "HGB24_F"),
    ("NAT_F_ADAPT", "ADD_F"),
    ("NAT_F_K10_B16", "HGB4_F"),
    ("NAT_F_K10_B16", "ADD_F"),
    ("NAT_F_ADAPT", "NAT_F_K10_B16"),
    ("NAT_F_ADAPT", "NAT_C_ADAPT"),
    ("NAT_C_ADAPT", "HGB4_C"),
    ("NAT_C_ADAPT", "HGB24_C"),
    ("HGB24_F", "HGB4_F"),
    ("HGB24_C", "HGB4_C"),
)


def read_contrasts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        selected = [
            row for row in csv.DictReader(handle)
            if (row["population"], row["repeat"], row["view"], row["metric"])
            == ("all", "mean_of_three_differences", "calibrated", "pauc")
        ]
    lookup = {(row["candidate"], row["comparator"]): row for row in selected}
    if len(selected) != len(COMPARISONS) or set(lookup) != set(COMPARISONS):
        raise ValueError("Expected exactly the 11 prespecified calibrated mean-repeat pAUC contrasts")
    ordered = [lookup[key] for key in COMPARISONS]
    for index, row in enumerate(ordered):
        values = [float(row[key]) for key in ("estimate", "ci_low", "ci_high")]
        if not all(math.isfinite(value) for value in values) or values[1] > values[2]:
            raise ValueError(f"Undefined or reversed interval for {COMPARISONS[index]}")
        if row["interval_valid"].lower() != "true":
            raise ValueError(f"Stored interval is invalid for {COMPARISONS[index]}")
        if (row["primary"].lower() == "true") != (index == 0):
            raise ValueError("Stored primary indicator disagrees with the frozen comparison order")
        if int(row["valid_draws"]) != 10_000 or int(row["invalid_draws"]) != 0:
            raise ValueError("Update the figure caption before displaying other valid-draw counts")
    return ordered


def render(rows: list[dict[str, str]], output_dir: Path) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })
    fig = plt.figure(figsize=(15, 8.4), facecolor="white")
    grid = fig.add_gridspec(
        1, 3, width_ratios=(3.8, 3.4, 3.5),
        left=0.035, right=0.985, top=0.815, bottom=0.245, wspace=0.045,
    )
    label_ax, plot_ax, value_ax = [fig.add_subplot(grid[0, index]) for index in range(3)]
    positions = [11.3] + [9.6 - index for index in range(10)]
    primary_color = "#295571"
    secondary_color = "#5b6870"
    text_color = "#26343d"

    for axis in (label_ax, plot_ax, value_ax):
        axis.set_ylim(-0.25, 12.15)
        axis.axhspan(10.87, 11.73, color="#edf3f7", zorder=0)
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in (label_ax, value_ax):
        axis.set_xlim(0, 1)
        axis.set_xticks([])

    fig.text(0.035, 0.945, "External pAUC comparisons", fontsize=22, weight="semibold", color=text_color)
    fig.text(
        0.035, 0.903,
        "Calibrated probabilities · all external rows · mean of three matched-repeat differences",
        fontsize=11, color="#56636c",
    )
    label_ax.text(0.015, 12.0, "Comparison (candidate − comparator)", fontsize=10, weight="semibold", color=text_color)
    value_ax.text(0.02, 12.0, "Difference [95% interval]", fontsize=10, weight="semibold", color=text_color)
    label_ax.text(0.015, 10.37, "SECONDARY · DESCRIPTIVE, UNADJUSTED", fontsize=8.6, weight="semibold", color=secondary_color)

    plot_ax.set_xlim(-0.025, 0.036)
    plot_ax.set_xticks([-0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    plot_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:+.2f}"))
    plot_ax.tick_params(axis="x", colors="#52606a", labelsize=9, length=0, pad=8)
    plot_ax.grid(axis="x", color="#e5e9ed", linewidth=0.8)
    plot_ax.axvline(0, color="#6b7780", linewidth=1.1, zorder=2)
    plot_ax.set_xlabel("Standardized pAUC difference\n(maximum FPR = 0.10)", fontsize=10, color=text_color, labelpad=13)

    for index, (row, position) in enumerate(zip(rows, positions)):
        estimate, low, high = (float(row[key]) for key in ("estimate", "ci_low", "ci_high"))
        if low < plot_ax.get_xlim()[0] or high > plot_ax.get_xlim()[1]:
            raise ValueError("Stored interval exceeds the displayed axis; expand the plot limits")
        color = primary_color if index == 0 else secondary_color
        weight = "semibold" if index == 0 else "normal"
        label = f"{row['candidate']} − {row['comparator']}"
        if index == 0:
            label += "  [primary]"
        label_ax.text(0.015, position, label, va="center", fontsize=10, color=color, weight=weight)

        plot_ax.hlines(position, low, high, color=color, linewidth=1.8, zorder=3)
        plot_ax.vlines([low, high], position - 0.10, position + 0.10, color=color, linewidth=1.2, zorder=3)
        plot_ax.plot(estimate, position, marker="D" if index == 0 else "o", markersize=5.8 if index == 0 else 5.1, color=color, zorder=4)
        value_ax.text(
            0.02, position, f"{estimate:+.6f}  [{low:+.6f}, {high:+.6f}]",
            va="center", fontsize=9.5, fontfamily="DejaVu Sans Mono", color=color, weight=weight,
        )

    footer = (
        "Intervals: 10,000 paired cluster bootstrap draws; all 10,000 defined for each comparison. Secondary intervals are descriptive and unadjusted.",
        "Points are original-sample estimates. Repeat metrics are contrasted before averaging; predictions are not ensembled.",
        "Intervals condition on this released cohort and the three fitted procedures; model-selection and training-process uncertainty are excluded.",
        "Plotted coordinates retain the stored precision; labels are rounded to six decimals. Exact source rows accompany the figure.",
    )
    for line, text in enumerate(footer):
        fig.text(0.035, 0.135 - line * 0.025, text, fontsize=9, color="#5e6b75")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "external_pauc_comparisons"
    png, pdf, csv_path = [stem.with_suffix(suffix) for suffix in (".png", ".pdf", ".csv")]
    fig.savefig(png, dpi=240, facecolor="white")
    fig.savefig(pdf, facecolor="white", metadata={"Title": "External pAUC comparisons", "Subject": "Frozen aggregate SMART-v4 mean-repeat contrasts"})
    plt.close(fig)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return [png, pdf, csv_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/smart_validation_analysis/v4/tables/contrasts.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/results/smart_validation_analysis_v4/figures")
    args = parser.parse_args()
    for path in render(read_contrasts(args.input), args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
