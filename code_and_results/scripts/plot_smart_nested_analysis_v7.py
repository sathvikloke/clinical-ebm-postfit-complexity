
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "docs/results/smart_nested_analysis_v7"
    data = pd.read_csv(out / "relative_bce_bands.csv")
    data = data[data["view"].eq("calibrated") & data["comparator"].eq("GLOBAL")]
    order = ["LEGACY_CAL_ABS1SE", "LEGACY_CAL_MIN", "LEGACY_CAL_PAIRED",
             "RAW_BCE_MIN", "NEST_CAL_MIN", "NEST_CAL_PAIRED"]
    labels = ["Legacy absolute one-SE", "Legacy minimum", "Legacy paired allowance",
              "Raw-loss minimum", "Nested minimum", "Nested paired allowance"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharex=True, sharey=True)
    for ax, family, title, color in zip(
        axes, ["full", "half"],
        ["Full training — unchanged v7", "Half training — disclosed A2 recovery"],
        ["#23649a", "#bc582d"],
    ):
        rows = data[data.family.eq(family)].set_index("candidate").loc[order]
        for y, (_, row) in enumerate(rows.iterrows()):
            ax.plot([100 * row.band_lower, 100 * row.band_upper], [y, y], color=color, lw=2)
            ax.scatter([100 * row.point], [y], color=color, s=36, zorder=3)
        ax.axvline(0, color="#555555", linestyle="--", lw=1)
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_yticks(range(6), labels, fontsize=10)
        ax.grid(axis="x", alpha=.18)
        ax.set_xlim(-2.1, 2.05)
        ax.set_ylim(5.5, -.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Calibrated BCE change vs GLOBAL (%)\nLower favors the selector", fontsize=10)
    fig.suptitle("Selection gains depend on the amount of training data",
                 fontsize=14, fontweight="bold", y=.97)
    fig.text(.02, .025,
             "Points: fold/repeat means. Bars: 2.5th–97.5th percentiles of 10,000 shared fixed-prediction group reweightings.\n"
             "Exploratory development evidence; bars are not population confidence intervals. Primary comparison is nested vs legacy minimum.",
             fontsize=9, color="#444444")
    fig.subplots_adjust(left=.21, right=.98, top=.84, bottom=.22, wspace=.12)
    fig.savefig(out / "selection_tradeoff.png", dpi=180)
    fig.savefig(out / "selection_tradeoff.svg")
    svg = out / "selection_tradeoff.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
