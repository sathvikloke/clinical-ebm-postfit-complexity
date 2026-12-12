#!/usr/bin/env python





from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LANES = ("smart_transport", "ctg", "arrhythmia", "diabetes")
TITLES = {"smart_transport": "SMART · geographic OMI cohort",
          "ctg": "CTG · fetal-monitoring classification",
          "arrhythmia": "Arrhythmia · ECG classification",
          "diabetes": "Diabetes · readmission classification"}
CANDIDATES = {lane: "NEST_CAL_MIN" if lane == "smart_transport" else "NEST_CAL_PAIRED" for lane in LANES}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(base):
    frames = []
    inputs = []
    for lane in LANES:
        source = base / lane / "tables/relative_bce.csv"
        if not source.exists():
            raise FileNotFoundError(f"Required completed aggregate table missing: {source}")
        source_frame = pd.read_csv(source, float_precision="round_trip")
        candidate = CANDIDATES[lane]
        controls = [("GLOBAL", "GLOBAL (unedited EBM)"),
                    ("LEGACY_CAL_MIN" if lane == "smart_transport" else "LEGACY_CAL_PAIRED", "Matched legacy rule"),
                    ("ADD_F" if lane == "smart_transport" else "ADD_FIXED", "Additive EBM"),
                    ("HGB4_F" if lane == "smart_transport" else "HGB4", "HGB: pAUC-selected")]
        if lane != "smart_transport":
            controls.append(("HGB4_BCE", "HGB: BCE-selected"))
        for index, (control, label) in enumerate(controls):
            rows = source_frame[(source_frame["dataset"] == lane)
                                & (source_frame["family"] == "full")
                                & (source_frame["view"] == "calibrated")
                                & (source_frame["candidate"] == candidate)
                                & (source_frame["comparator"] == control)]
            if len(rows) != 1:
                raise ValueError(f"Expected one predefined contrast, got {len(rows)}: {lane}, {candidate}, {control}")
            row = rows.iloc[0].to_dict()
            if row["unit"] != "percent_candidate_minus_comparator":
                raise ValueError("Unexpected relative BCE convention")
            expected_status = "as_executed_numerical_gate_failed" if lane == "diabetes" else "verified"
            if row["evidence_status"] != expected_status:
                raise ValueError(f"Evidence status changed for {lane}")
            if not np.isfinite(float(row["point"])):
                raise ValueError(f"Undefined original estimate: {lane}, {control}")
            if row["band_status"] == "available":
                lower, upper = float(row["band_lower"]), float(row["band_upper"])
                if not np.isfinite([lower, upper]).all() or lower > upper:
                    raise ValueError(f"Invalid saved range: {lane}, {control}")
            frames.append({**row, "display_order": index, "comparator_label": label})
        inputs.append({"path": str(source.resolve()), "sha256": sha(source), "rows": len(source_frame)})
    return pd.DataFrame(frames), inputs


def render(base, output):
    table, inputs = load_rows(base)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8))
    fig.patch.set_facecolor("white")
    for panel, (ax, lane) in enumerate(zip(axes.flat, LANES)):
        selected = table[table.dataset == lane].sort_values("display_order")
        failed = lane == "diabetes"
        color = "#9a5f19" if failed else "#2457a7"
        ax.set_facecolor("#fff9ee" if failed else "#ffffff")


        low = min(0., selected.point.min(), selected.band_lower.min())
        high = max(0., selected.point.max(), selected.band_upper.max())
        span = max(float(high - low), .5)
        ax.set_xlim(low - .10 * span, high + .10 * span)
        ax.axvline(0, color="#777777", linewidth=1, linestyle=(0, (3, 3)), zorder=1)
        for order, row in enumerate(selected.itertuples(index=False)):
            y = len(selected) - 1 - order
            if row.band_status == "available":
                ax.plot([row.band_lower, row.band_upper], [y, y], color=color, linewidth=2, zorder=2)
                ax.plot([row.band_lower, row.band_upper], [y, y], linestyle="none", marker="|",
                        color=color, markersize=8, markeredgewidth=1.4, zorder=2)
            marker = "D" if row.comparator == "GLOBAL" else "o"
            ax.scatter([row.point], [y], color=color, marker=marker, s=45 if marker == "D" else 32, zorder=3)
            label = f"{row.point:+.2f}%"
            if abs(row.point) < .0000001:
                label = "0.00%"
            ax.annotate(label, (row.point, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color="#262626")
        ax.set_yticks(np.arange(len(selected) - 1, -1, -1))
        ax.set_yticklabels(selected.comparator_label, fontsize=9.5)
        ax.set_ylim(-.6, len(selected) - .25)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", colors="#444444")
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.grid(axis="x", color="#eeeeee", linewidth=.7, zorder=0)
        ax.set_xlabel("Relative BCE difference (%)\nNegative favors candidate", fontsize=10, labelpad=8)
        candidate = "Nested calibrated minimum" if lane == "smart_transport" else "Nested calibrated paired rule"
        ax.set_title(f"{chr(65 + panel)}  {TITLES[lane]}\nCandidate: {candidate}", loc="left", fontsize=11.5,
                     fontweight="semibold", pad=17)
        if failed:
            ax.text(0, 1.02, "AS EXECUTED · NUMERICAL GATE FAILED", transform=ax.transAxes,
                    color="#94570d", fontsize=9, fontweight="bold", va="bottom")
    fig.suptitle("Calibration-selection comparisons across clinical datasets", x=.05, y=.98,
                 ha="left", fontsize=18, fontweight="semibold", color="#1b2430")
    fig.text(.05, .942, "Predefined candidates • full training • calibrated binary cross-entropy • three fitted repeats",
             fontsize=11, color="#4d5661")
    fig.text(.05, .043,
             "Lines: 95% descriptive fixed-prediction group reweighting ranges (10,000 draws), not population confidence intervals.\n"
             "Diamonds mark the predefined primary comparison against GLOBAL. Panel scales differ.\n"
             "Diabetes retains all original outputs despite failed calibration checks; these data do not establish clinical benefit.",
             ha="left", va="bottom", fontsize=9.5, color="#4d5661", linespacing=1.45)
    fig.subplots_adjust(left=.20, right=.97, top=.85, bottom=.16, hspace=.60, wspace=.70)
    outputs = []
    for extension in ("png", "pdf"):
        p = output / f"full_calibrated_relative_bce.{extension}"
        fig.savefig(p, dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight")
        outputs.append({"path": str(p.resolve()), "sha256": sha(p)})
    plt.close(fig)
    data_path = output / "full_calibrated_relative_bce_inputs.csv"
    table.to_csv(data_path, index=False)
    manifest = {"kind": "aggregate_only_figure_receipt", "script": str(Path(__file__).resolve()),
                "script_sha256": sha(__file__), "inputs": inputs, "outputs": outputs,
                "selected_rows": len(table), "selection": "predefined candidate by dataset, calibrated/full; GLOBAL, matched legacy, additive and HGB controls",
                "new_fits": 0, "new_inference": 0, "new_resampling": 0,
                "numerical_data": str(data_path.resolve()), "numerical_data_sha256": sha(data_path)}
    (output / "figure_receipt.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(table), "outputs": outputs}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=REPO / "artifacts/public_selection_analysis/v8")
    p.add_argument("--output", type=Path, default=REPO / "docs/results/public_selection_analysis_v8/figures")
    args = p.parse_args()
    render(args.base, args.output)
