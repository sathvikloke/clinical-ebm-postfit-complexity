#!/usr/bin/env python
from __future__ import annotations
DESCRIPTION = 'Render the fixed v9 figure set from completed aggregate tables only.\n\nNo models, inference, outcome joins, fits, or statistical draws are performed.\nAll selected contrasts are fixed by the analysis configuration. The plotting\nreceipts retain source row numbers, source hashes, and exact plotted values.'

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
BLOCKS = ("smart_transport", "ctg", "arrhythmia", "diabetes", "smart_development")
HALF_BLOCKS = ("ctg", "arrhythmia", "diabetes", "smart_development")
TITLES = {
    "smart_transport": ("SMART geographic", "Retrospective OMI cohort"),
    "ctg": ("CTG", "Fetal-monitoring task replication"),
    "arrhythmia": ("Arrhythmia", "ECG classification task replication"),
    "diabetes": ("Diabetes", "Readmission task replication"),
    "smart_development": ("SMART development", "Exploratory development sensitivity"),
}
INK = "#202020"
MUTED = "#595959"
ACCENT = "#496778"
RULE = "#A6A6A6"
BLUE = ACCENT
TEAL = INK
ORANGE = ACCENT
PURPLE = INK
PRIMARY_LABEL = "Exact inherited primary"
ALPHA_ONE_LABEL = "Exact scalar, α = 1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relpath(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g")
    return {"path": relpath(path), "sha256": sha(path), "rows": len(frame)}


def source_record(path):
    return {"path": relpath(path), "sha256": sha(path)}


def load_sources(base, config):
    completion = base / "FIRST_PASS_COMPLETE.json"
    done = json.loads(completion.read_text())
    if set(done["blocks"]) != set(BLOCKS):
        raise ValueError("All five completed blocks are required before rendering")
    if done["logical_cells"] != config["expected_logical_cells"]:
        raise ValueError("Completed matrix does not match the fixed configuration")
    for block in BLOCKS:
        if not (base / block / "execution_receipt.json").is_file():
            raise FileNotFoundError(f"Missing execution receipt: {block}")
    frames, sources = {}, [source_record(completion), source_record(base / "ANALYSIS_FREEZE.json")]
    for name in ("relative_bce", "half_minus_full"):
        path = base / "tables" / f"{name}.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        frame["source_csv_row"] = np.arange(len(frame)) + 2
        frame["source_table"] = relpath(path)
        if set(frame.dataset) != (set(BLOCKS) if name == "relative_bce" else set(HALF_BLOCKS)):
            raise ValueError(f"Unexpected block coverage in {name}")
        frames[name] = frame
        sources.append({**source_record(path), "rows": len(frame)})
    return frames, sources


def select_one(frame, **selection):
    mask = np.ones(len(frame), dtype=bool)
    for key, value in selection.items():
        mask &= frame[key].eq(value).to_numpy()
    rows = frame[mask]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one fixed contrast; found {len(rows)}: {selection}")
    row = rows.iloc[0].to_dict()
    if not np.isfinite(row["point"]):
        raise ValueError(f"Undefined selected point: {selection}")
    if row["status"] == "available":
        if not np.isfinite([row["ci_lower"], row["ci_upper"]]).all() or row["ci_lower"] > row["ci_upper"]:
            raise ValueError(f"Invalid saved range: {selection}")
        if int(row["n_valid"]) < int(row["minimum_valid_draws"]):
            raise ValueError("Available range fails its configured finite-draw threshold")
    return row


def select_plot_rows(frames, config):
    principal, training = [], []
    relative = frames["relative_bce"]
    paired = frames["half_minus_full"]
    for block in BLOCKS:
        bc = config["blocks"][block]
        comparisons = [
            ("EXACT_" + bc["primary_arm"], PRIMARY_LABEL, "primary"),
            ("EXACT_A100", ALPHA_ONE_LABEL, "primary"),
            ("HIST_" + bc["additive_arm"], "Historical additive EBM", "control"),
            ("HIST_" + bc["hgb_arm"], "Historical HGB4", "control"),
        ]
        if "HIST_HGB4_BCE" in bc["arms"]:
            comparisons.append(("HIST_HGB4_BCE", "Historical HGB4_BCE", "control"))
        registered = {(c["candidate"], c["comparator"]) for c in bc["contrasts"]}
        for order, (comparator, label, role) in enumerate(comparisons):
            if ("FREE_MI", comparator) not in registered:
                raise ValueError("Figure selection is absent from the fixed contrast registry")
            row = select_one(relative, dataset=block, family="full", view="calibrated",
                             candidate="FREE_MI", comparator=comparator, metric="bce", scale="relative_percent")
            if row["unit"] != "percent_candidate_minus_reference":
                raise ValueError("Unexpected relative-BCE sign or unit convention")
            expected = 100 * (row["candidate_mean"] - row["reference_mean"]) / row["reference_mean"]
            if not np.isclose(row["point"], expected, rtol=0, atol=1e-10):
                raise ValueError("Saved relative point disagrees with the saved component means")
            principal.append({**row, "display_order": order, "comparator_label": label,
                              "figure_role": role, "panel": TITLES[block][0]})
        if block not in HALF_BLOCKS:
            continue
        for order, (comparator, label, _) in enumerate(comparisons[:2]):
            matched = {}
            for family in ("full", "half"):
                row = select_one(relative, dataset=block, family=family, view="calibrated",
                                 candidate="FREE_MI", comparator=comparator, metric="bce", scale="relative_percent")
                matched[family] = row
                training.append({**row, "display_order": order, "comparator_label": label,
                                 "plot_role": family, "panel": TITLES[block][0]})
            row = select_one(paired, dataset=block, view="calibrated", candidate="FREE_MI",
                             comparator=comparator, metric="bce", scale="relative_percent")
            for family in ("full", "half"):
                if not np.isclose(row[family + "_effect"], matched[family]["point"], rtol=0, atol=1e-12):
                    raise ValueError(f"Paired table {family} effect disagrees with the relative table")
            if not np.isclose(row["point"], matched["half"]["point"] - matched["full"]["point"], rtol=0, atol=1e-12):
                raise ValueError("Paired half-minus-full point disagrees with the saved effects")
            training.append({**row, "display_order": order, "comparator_label": label,
                             "plot_role": "half_minus_full", "panel": TITLES[block][0],
                             "display_unit": "percentage_points"})
    p, t = pd.DataFrame(principal), pd.DataFrame(training)
    if len(p) != 23 or len(t) != 24:
        raise ValueError(f"Unexpected selected-row counts: {len(p)}, {len(t)}")
    return p, t


def format_effect(value):
    return "0.00" if abs(value) < .005 else f"{value:+.2f}"


def style_axis(ax, rows, *, development=False):
    ax.set_facecolor("white")
    available = rows[rows.status.eq("available")]
    values = np.r_[0., rows.point.to_numpy(), available.ci_lower.to_numpy(), available.ci_upper.to_numpy()]
    lo, hi = float(np.min(values)), float(np.max(values))
    span = max(hi - lo, .4)
    ax.set_xlim(lo - .11 * span, hi + .13 * span)
    ax.axvline(0, color=RULE, lw=.75, linestyle=(0, (3, 3)), zorder=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(.6)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)


def mark_range(ax, row, y, color, marker, *, annotate=True, size=30, filled=True):
    if row.status == "available":
        ax.plot([row.ci_lower, row.ci_upper], [y, y], color=color, lw=1.15, zorder=2)
        ax.plot([row.ci_lower, row.ci_upper], [y, y], color=color, marker="|", ls="none",
                markersize=5, markeredgewidth=.9, zorder=2)
    ax.scatter([row.point], [y], s=size, facecolor=color if filled else "white",
               edgecolor=color, linewidth=.9, marker=marker, zorder=3)
    if annotate:
        ax.annotate(format_effect(row.point), (row.point, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.4, color=INK)


def save_figure(fig, output, stem):
    fig.canvas.draw()


    unrendered = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    unrendered.update((tick.label1, tick.label2))
    texts = [item for item in fig.findobj(Text) if item.get_visible() and item.get_text().strip() and item not in unrendered]
    minimum_text_size = min(item.get_fontsize() for item in texts)
    if minimum_text_size < 8:
        raise ValueError("Figure contains nominal text smaller than 8 pt")
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for item in texts:
        extent = item.get_window_extent(renderer)
        if extent.x0 < bounds.x0 - 1 or extent.x1 > bounds.x1 + 1 or extent.y0 < bounds.y0 - 1 or extent.y1 > bounds.y1 + 1:
            raise ValueError(f"Figure text is clipped by the canvas: {item.get_text()}")
    outputs = []
    for extension in ("png", "pdf", "svg"):
        path = output / f"{stem}.{extension}"

        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {"Date": None} if extension == "svg" else {}
        fig.savefig(path, dpi=240, facecolor="white", metadata=metadata)
        outputs.append({**source_record(path), "dimensions_inches": fig.get_size_inches().tolist(),
                        "minimum_nominal_text_size_pt": minimum_text_size})
    plt.close(fig)
    return outputs


def operation_figure(output, source_config):
    fig = plt.figure(figsize=(13.6, 7.1))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, 1), ylim=(0, 1))
    canvas.axis("off")
    text_rows = []

    def text(x, y, value, **kwargs):
        canvas.text(x, y, value, color=kwargs.pop("color", INK), **kwargs)
        text_rows.append({"element": "text", "x": x, "y": y, "text": value,
                          "source": relpath(source_config), "data_type": "method_definition"})

    text(.045, .94, "Calibration of fixed EBM components", fontsize=16, weight="semibold")
    text(.045, .893, "The comparison changes the calibration head; parent-model terms and inherited α choices stay fixed.",
         fontsize=11.2, color=MUTED)
    text(.045, .80, "A   Decompose the native logit", fontsize=12, weight="semibold")
    text(.045, .71, r"$z(x)=M(x)+I(x)$", fontsize=25)
    text(.045, .625, r"$I(x)=\sum_{j<k} f_{jk}(x_j,x_k)$", fontsize=17, color=PURPLE)
    text(.045, .55, r"$M(x)=z(x)-I(x)$", fontsize=17, color=BLUE)
    text(.045, .465, "M retains the intercept and main terms.\nI sums the stored pairwise terms.\nNo parent EBM is refitted.",
         fontsize=11, linespacing=1.7, va="top")
    canvas.plot([.33, .33], [.42, .81], color=RULE, lw=.6)
    text(.36, .80, "B   Fit on the same training OOF components", fontsize=12, weight="semibold")
    text(.36, .728, "Exact scalar head", fontsize=11, weight="semibold")
    text(.36, .672, r"$\hat p_{\alpha}(x)=\sigma\!\left(c+t[M(x)+\alpha I(x)]\right)$", fontsize=18.5)
    text(.36, .609, r"$(\beta_M,\beta_I)=(t,\alpha t)$", fontsize=15, color=BLUE)
    text(.36, .561, "Fixed inherited α; fit intercept c and signed slope t.", fontsize=10.5)
    text(.36, .493, "Free component head", fontsize=11, weight="semibold")
    text(.36, .437, r"$\hat p_{\rm FREE}(x)=\sigma\!\left(b+\beta_M M(x)+\beta_I I(x)\right)$", fontsize=18.5)
    text(.36, .379, "Fit b, βM and βI; all coefficients may be signed.", fontsize=10.5)
    geom = fig.add_axes([.76, .425, .195, .335])
    geom.set_facecolor("white")
    geom.axhline(0, color=RULE, lw=.6)
    geom.axvline(0, color=RULE, lw=.6)
    line_rows = []
    for alpha in (.0, .25, .5, .75, 1.):
        color = ACCENT if alpha == 1 else "#858585"
        geom.plot([-1, 1], [-alpha, alpha], color=color, lw=1.1)
        for t in (-1., 1.):
            line_rows.append({"element": "coefficient_constraint_endpoint", "alpha": alpha,
                              "t": t, "beta_M": t, "beta_I": alpha * t,
                              "data_type": "algebraic_schematic_not_fitted_coefficients"})
    geom.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal")
    geom.set_xticks([])
    geom.set_yticks([])
    geom.spines[:].set_visible(False)
    geom.set_xlabel(r"$\beta_M$  (signed)", fontsize=11, labelpad=4)
    geom.set_ylabel(r"$\beta_I$  (signed)", fontsize=11, labelpad=4)
    geom.text(.04, .94, "FREE: whole plane", color=TEAL, transform=geom.transAxes, fontsize=9.4, va="top")
    geom.text(.98, .04, "Scalar: fixed-α line", color=BLUE, transform=geom.transAxes, fontsize=9.2, ha="right")
    text(.758, .80, "C   Coefficient freedom", fontsize=12, weight="semibold")
    text(.755, .35, "Lines: α ∈ {0, ¼, ½, ¾, 1}.\nGeometry only; no fitted values shown.", fontsize=9.2, color=MUTED, linespacing=1.4, va="top")
    canvas.plot([.045, .955], [.29, .29], color=RULE, lw=.6)
    for x, heading, body in (
        (.05, "Training components", "Frozen training OOF M and I.\nSame smoothed targets for both heads.\nOOF to parents; in sample to heads."),
        (.375, "Selection and freezing", "Inherit the historical selected α.\nFreeze heads and training-based cutoffs.\nNo evaluation-driven reselection."),
        (.70, "Evaluation", "Score saved evaluation memberships.\nCompare paired probability BCE.\nOutcomes were previously exposed."),
    ):
        text(x, .25, heading, fontsize=11, weight="semibold")
        text(x, .218, body, fontsize=10.2, va="top", linespacing=1.55)
    for start, end in ((.337, .363), (.662, .688)):
        canvas.add_patch(FancyArrowPatch((start, .182), (end, .182), arrowstyle="->", mutation_scale=12,
                                        color=MUTED, linewidth=.8))
    text(.045, .045, "σ is the logistic function. Calibration is unpenalized; the inherited scalar α is not estimated by the free head.",
         fontsize=10, color=MUTED)
    rows = pd.DataFrame(text_rows + line_rows)
    data = write_csv(rows, output / "01_calibration_operation_plotted_rows.csv")
    return save_figure(fig, output, "01_calibration_operation"), data


def principal_figure(table, output):
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 12.4))
    fig.suptitle("Free two-component calibration against fixed alternatives", x=.04, y=.973,
                 ha="left", fontsize=16, weight="semibold", color=INK)
    fig.text(.04, .938, "Full training · relative binary cross-entropy (BCE) · all five analysis blocks", fontsize=11.5, color=MUTED)
    for panel, (ax, block) in enumerate(zip(axes.flat, BLOCKS)):
        rows = table[table.dataset.eq(block)].sort_values("display_order")
        development = block == "smart_development"
        style_axis(ax, rows, development=development)
        for row in rows.itertuples(index=False):
            primary = row.figure_role == "primary"
            mark_range(ax, row, 4 - row.display_order, INK if primary else ACCENT,
                       "D" if primary else "o", filled=primary)
        ax.set_yticks(4 - rows.display_order.to_numpy(), rows.comparator_label, fontsize=9.4)
        ax.set_ylim(-.5, 4.65)
        ax.set_title(f"{chr(65 + panel)}   {TITLES[block][0]}\n{TITLES[block][1]}", loc="left",
                     fontsize=11.5, weight="semibold", color=INK, pad=12)
        ax.set_xlabel("Relative BCE difference (%)\nNegative favors FREE_MI", fontsize=9.5, labelpad=7)
    key = axes.flat[-1]
    key.axis("off")
    key.text(0, .94, "Reading the comparisons", transform=key.transAxes, fontsize=12, weight="semibold", color=INK)
    key.text(0, .80, "◆  Two primary contrasts\n     Exact inherited α and exact α = 1\n\n●  Separately fitted controls\n     Additive EBM and historical HGBs",
             transform=key.transAxes, fontsize=10, color=MUTED, va="top", linespacing=1.5)
    key.text(0, .18, "SMART development stays separate.\nOther endpoints are task replications.\nPanel scales differ; no pooled effect.",
             transform=key.transAxes, fontsize=10, color=PURPLE, va="top", linespacing=1.5)
    fig.text(.04, .035,
             "Points are ratios of aggregate mean BCE: 100 × (FREE_MI − reference) / reference. Bars are pointwise 95% group-reweighting ranges.\n"
             "Ranges condition on saved models, splits and choices; they are not clinical confidence intervals. All outcomes were previously exposed.",
             fontsize=9.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(left=.22, right=.975, top=.865, bottom=.115, hspace=.67, wspace=.95)
    return save_figure(fig, output, "02_full_training_comparisons")


def training_figure(table, output):
    fig, axes = plt.subplots(4, 2, figsize=(13.6, 11.8), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.suptitle("How the calibration comparison changes with training amount", x=.04, y=.975,
                 ha="left", fontsize=16, weight="semibold", color=INK)
    fig.text(.04, .938, "Same two primary comparisons · four blocks with complementary half-training models", fontsize=11.2, color=MUTED)
    fig.legend(handles=[Line2D([0], [0], marker="o", color=INK, lw=1.15, label="Full training"),
                        Line2D([0], [0], marker="s", color=ACCENT, markerfacecolor="white", lw=1.15, label="Half training"),
                        Line2D([0], [0], marker="D", color=INK, lw=1.15, label="Paired half minus full")],
               loc="upper left", bbox_to_anchor=(.035, .917), ncol=3, frameon=False, fontsize=10)
    for i, block in enumerate(HALF_BLOCKS):
        rows = table[table.dataset.eq(block)]
        left, right = axes[i]
        development = block == "smart_development"
        amounts = rows[rows.plot_role.isin(["full", "half"])]
        deltas = rows[rows.plot_role.eq("half_minus_full")]
        style_axis(left, amounts, development=development)
        style_axis(right, deltas, development=development)
        for row in amounts.itertuples(index=False):
            full = row.plot_role == "full"
            y = (1 - row.display_order) + (.14 if full else -.14)
            mark_range(left, row, y, INK if full else ACCENT, "o" if full else "s",
                       annotate=False, size=30, filled=full)
        for row in deltas.itertuples(index=False):
            mark_range(right, row, 1 - row.display_order, PURPLE, "D", annotate=True)
        left.set_yticks([1, 0], [PRIMARY_LABEL, ALPHA_ONE_LABEL], fontsize=9.5)
        right.set_yticks([1, 0], [PRIMARY_LABEL, ALPHA_ONE_LABEL], fontsize=9.5)
        for ax in (left, right):
            ax.set_ylim(-.5, 1.55)
        left.set_title(f"{chr(65 + i)}   {TITLES[block][0]}  |  {TITLES[block][1]}", loc="left", fontsize=10.5,
                       weight="semibold", color=INK, pad=9)
        right.set_title("Paired change in the relative effect", loc="left", fontsize=10.5, color=INK, pad=9)
        left.set_xlabel("Relative BCE difference (%)\nNegative favors FREE_MI", fontsize=9.2, labelpad=4)
        right.set_xlabel("Half − full relative effect (percentage points)\nPositive: less favorable at half training",
                         fontsize=9.2, labelpad=4)
    fig.text(.04, .028,
             "Bars: pointwise 95% group-reweighting ranges, conditional on saved models, splits and choices. Paired ranges use the shared draws.\n"
             "Panel scales differ. Geographic SMART has no half-training condition. All outcomes were previously exposed; no clinical inference is implied.",
             fontsize=9.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(left=.215, right=.97, top=.845, bottom=.12, hspace=1.02, wspace=.74)
    return save_figure(fig, output, "03_full_half_comparisons")


def compact_operation_figure(output, source_config):
    fig = plt.figure(figsize=(7.15, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    rows = []

    def text(x, y, value, **kwargs):
        fontsize = kwargs.pop("fontsize", 8.5)
        ax.text(x, y, value, fontsize=fontsize, color=kwargs.pop("color", INK), **kwargs)
        rows.append({"element": "text", "x": x, "y": y, "text": value, "font_size_pt": fontsize,
                     "source": relpath(source_config), "data_type": "method_definition"})

    text(.02, .925, "(a) Frozen parent", weight="semibold", fontsize=9)
    text(.315, .925, "(b) Calibration heads", weight="semibold", fontsize=9)
    text(.81, .925, "(c) Evaluation", weight="semibold", fontsize=9)
    for left, right in ((.02, .24), (.315, .755), (.81, .98)):
        ax.plot([left, right], [.87, .87], color=RULE, lw=.6)

    text(.02, .68, r"$z=M+I$", fontsize=13)
    text(.02, .54, "M: intercept + main terms\nI: stored pairwise terms", fontsize=8,
         va="top", linespacing=1.65)
    text(.02, .32, "Parent terms fixed", fontsize=8, color=MUTED)

    text(.315, .78, "Exact scalar", weight="semibold", fontsize=8.5)
    text(.315, .66, r"$p_{\alpha}=\sigma(c+t[M+\alpha I])$", fontsize=11)
    text(.315, .565, "Fixed inherited α; fit c and signed t.", fontsize=8)
    text(.315, .475, r"$(\beta_M,\beta_I)=(t,\alpha t)$", fontsize=9)

    text(.315, .355, "Free components", weight="semibold", fontsize=8.5)
    text(.315, .235, r"$p_{\rm free}=\sigma(b+\beta_M M+\beta_I I)$", fontsize=11)
    text(.315, .14, "Fit b and signed, unconstrained βM, βI.", fontsize=8)


    ax.plot([.245, .27, .27], [.62, .62, .705], color=MUTED, lw=.7)
    ax.plot([.27, .27], [.62, .28], color=MUTED, lw=.7)
    ax.plot([.755, .78, .78], [.705, .705, .28], color=MUTED, lw=.7)
    ax.plot([.755, .78], [.28, .28], color=MUTED, lw=.7)
    for start, end in (((.27, .705), (.30, .705)), ((.27, .28), (.30, .28)),
                       ((.78, .49), (.805, .49))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=8,
                                    linewidth=.7, color=MUTED))
    text(.81, .73, "Freeze heads,\nα and cutoffs.", fontsize=8.3, va="top", linespacing=1.5)
    text(.81, .40, "Score fixed\nevaluation\nmemberships.", fontsize=8.3, va="top", linespacing=1.5)



    text(.02, .045, "Same training OOF components and smoothed targets; unpenalized fitting.", fontsize=8, color=MUTED)

    text(.02, -.018, "OOF to parents, in sample to heads. Evaluation outcomes were previously exposed.", fontsize=8, color=MUTED)
    ax.set_position([0, .065, 1, .935])
    data = write_csv(pd.DataFrame(rows), output / "04_print_operation_plotted_rows.csv")
    return save_figure(fig, output, "04_print_operation"), data


def select_compact_rows(frame, config):
    selected = []
    for panel, role in (("historical", "Selected scalar vs parent"), ("free", "Free head vs selected scalar")):
        for block_index, block in enumerate(BLOCKS):
            bc = config["blocks"][block]
            candidate = "HIST_" + bc["primary_arm"] if panel == "historical" else "FREE_MI"
            comparator = "HIST_GLOBAL" if panel == "historical" else "EXACT_" + bc["primary_arm"]
            if (candidate, comparator) not in {(c["candidate"], c["comparator"]) for c in bc["contrasts"]}:
                raise ValueError("Compact-figure comparison is not in the fixed registry")
            for family in bc["families"]:
                row = select_one(frame, dataset=block, family=family, view="calibrated", candidate=candidate,
                                 comparator=comparator, metric="bce", scale="relative_percent")
                if row["unit"] != "percent_candidate_minus_reference":
                    raise ValueError("Unexpected compact-figure relative-BCE convention")
                selected.append({**row, "figure_panel": panel, "panel_label": role, "display_order": block_index})
    selected = pd.DataFrame(selected)
    if len(selected) != 18:
        raise ValueError("The compact comparison requires all 18 fixed rows")
    return selected


def compact_comparison_figure(table, output):
    fig = plt.figure(figsize=(7.15, 3))
    axes = [fig.add_axes([.20, .305, .285, .56]),
            fig.add_axes([.62, .305, .285, .56])]
    available = table[table.status.eq("available")]

    lo = min(0., table.point.min(), available.ci_lower.min())
    hi = max(0., table.point.max(), available.ci_upper.max())
    span = max(hi - lo, .4)
    common_limits = (lo - .07 * span, hi + .07 * span)
    for ax, panel, title in zip(axes, ("historical", "free"),
                               ("(a) Selected scalar vs parent", "(b) Free head vs selected scalar")):
        rows = table[table.figure_panel.eq(panel)]
        style_axis(ax, rows)
        ax.set_xlim(common_limits)
        ax.axhline(.5, color=RULE, linewidth=.6, zorder=0)
        for row in rows.itertuples(index=False):
            full = row.family == "full"
            y = 4 - row.display_order + (.18 if full else -.18)
            if row.dataset == "smart_transport":
                y = 4
            color, marker = (INK, "o") if full else (ACCENT, "s")
            if row.status == "available":
                ax.plot([row.ci_lower, row.ci_upper], [y, y], color=color, linewidth=.8, zorder=2)
                ax.plot([row.ci_lower, row.ci_upper], [y, y], marker="|", linestyle="none", color=color,
                        markersize=4, markeredgewidth=.8, zorder=2)
            ax.plot(row.point, y, marker=marker, linestyle="none", color=color,
                    markerfacecolor=color if full else "white", markeredgewidth=.8,
                    markersize=3.6, zorder=3)
            estimate = "0.000" if row.point == 0 else f"{row.point:+.3f}".replace("-", "−")
            ax.text(1.31, y, estimate, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8, color=color)
        ax.set_yticks(range(4, -1, -1), ["SMART geographic", "CTG", "Arrhythmia", "Diabetes", "SMART development"], fontsize=8)
        if panel == "free":
            ax.tick_params(labelleft=False)
        ax.tick_params(axis="y", pad=5)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_ylim(-.62, 4.58)
        ax.set_title(title, loc="left", fontsize=8.5, weight="semibold", pad=15)
        ax.text(1.31, 1.005, "Δ (%)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.set_xlabel("Relative BCE difference (%)", fontsize=8.2, labelpad=4)
    fig.legend(handles=[Line2D([0], [0], marker="o", color=INK, linewidth=.8, markersize=3.6, label="Full training (upper)"),
                        Line2D([0], [0], marker="s", color=ACCENT, markerfacecolor="white", linewidth=.8,
                               markersize=3.6, label="Half training (lower)")],
               loc="lower left", bbox_to_anchor=(.19, .09), ncol=2, frameon=False, fontsize=8,
               handlelength=1.8, columnspacing=1.5)
    fig.text(.02, .08, "Bars: pointwise 95% group-reweighting ranges, conditional on saved models, splits and choices.", fontsize=8, color=MUTED)
    fig.text(.02, .025, "SMART development is exploratory. Outcomes previously exposed. Negative favors the candidate.", fontsize=8, color=MUTED)

    for ax, panel in zip(axes, ("historical", "free")):
        rows = table[table.figure_panel.eq(panel)]
        available = rows[rows.status.eq("available")]
        low, high = ax.get_xlim()
        if not ((available.ci_lower > low).all() and (available.ci_upper < high).all()):
            raise ValueError("A compact-figure uncertainty range would be truncated")
    return save_figure(fig, output, "05_print_comparison")


CAPTIONS = """# Figure captions and plotting provenance

## Figure 1. The operation being compared

The frozen EBM logit is decomposed into the sum of stored pairwise terms, I, and the remaining logit, M, which includes the intercept and main terms. The restricted scalar head fits a signed slope t and intercept c at a fixed inherited α. It constrains the two component coefficients to (t, αt). The free head fits an intercept and two unconstrained signed slopes on the same training out-of-fold (OOF) components. The coefficient-plane lines are algebraic illustrations at the prescribed α grid, not fitted coefficients or outcome data. The head uses smoothed class-count targets and is unpenalized. Training OOF components are out of fold for the parent-model procedure but in sample to head fitting and cutoff design. Historical α selections, head coefficients and cutoffs are frozen before evaluation scoring. All evaluation outcomes were previously exposed, so this is an exploratory saved-model comparison.

## Figure 2. Full-training comparisons

FREE_MI is compared with the exact scalar head at the inherited primary α, EXACT_A100, and the separately fitted historical additive EBM and boosted-tree controls. HGB4_BCE is shown wherever it is in the fixed registry. The inherited primary is NEST_CAL_MIN in both SMART blocks and NEST_CAL_PAIRED in CTG, Arrhythmia and Diabetes. Historical control names identify the original historical exports, including original Diabetes results; Diabetes A2 companions remain separately reported in the complete tables. HGB4_BCE selected its raw BCE objective and is not a search over calibrated BCE. The source configuration fixes every displayed comparison; no method or dataset was selected by result direction.

The x coordinate is 100 × (mean BCE of FREE_MI − mean BCE of the reference) / mean BCE of the reference, so negative values favor FREE_MI. BCE clips probabilities to [10⁻¹⁵, 1−10⁻¹⁵]. For each non-geographic block, full training averages five fold metrics within each of three repeats, then averages the repeats equally. Geographic SMART averages whole-cohort metrics across the three repeats. This is a ratio of aggregate means, not an average of fold ratios. Diamonds identify the two primary comparisons and circles identify controls. The separate panel scales keep small comparisons legible. SMART development is an exploratory development sensitivity; the other public tasks are different endpoint replications, not independent OMI validations. No block pooling is used.

## Figure 3. Full and half training with paired effect changes

Both primary comparisons are displayed at full and half training for every block that has both conditions. Half training averages the two complementary half-model metrics within each fold, followed by equal means over five folds and three repeats. It does not average the two models' probabilities into an ensemble. The right panels show the saved paired half-minus-full difference in relative BCE effects, measured in percentage points. Positive values indicate a less favorable relative effect for FREE_MI under half training; negative values indicate a more favorable relative effect. These paired contrasts directly compare the two training conditions and are not inferred by comparing whether separate ranges cross zero. Geographic SMART has no half-training condition. No training-size law is inferred from two amounts.

## Range interpretation for Figures 2 and 3

Bars copy the 2.5th and 97.5th percentiles of 10,000 paired unstratified group-reweighting draws from the completed analysis tables. The seed is 20261205 within each block. A shared multiplicity vector is used across all methods, folds, halves and repeats within a block. A range requires at least 9,900 finite draws; missing ranges are retained as points without bars. Ranges are pointwise and conditional on the saved models, splits, selectors and development history. They do not represent full training uncertainty, multiplicity-controlled discoveries, clinical confidence intervals or fresh validation. All evaluation outcomes were previously exposed.

## Reproduction

Run `python scripts/plot_two_component_analysis_v9.py` after all five block receipts and `FIRST_PASS_COMPLETE.json` exist. The script reads only the fixed configuration, completion metadata and combined aggregate CSVs. It performs no model fitting, inference, outcome joins or resampling. Each figure is exported as PNG, PDF and SVG. The matching `*_plotted_rows.csv` preserves all source columns plus source row numbers and display metadata. Figure 1's CSV records displayed definitions and exact endpoints of the algebraic coefficient lines. `figure_receipt.json` binds sources, selection, script and output hashes. `plot_audit.json` records source-row round trips, arithmetic consistency and coverage. Numerical checks are separate from visual inspection.

## Compact paper figures

`04_print_operation` is a 7.15 × 2.5 inch version of Figure 1, with a minimum text size of 8 pt at native print size. It retains the component definitions, restricted and free parameterizations, signed coefficients, fixed parent model, training OOF fitting, inherited α, fixed evaluation memberships and prior outcome exposure. The Figure 1 caption applies.

`05_print_comparison` is a 7.15 × 3.0 inch two-panel comparison, with a minimum text size of 8 pt at native print size. Panel A compares the historical inherited primary with historical GLOBAL; panel B compares FREE_MI with the exact scalar head at that same inherited α. The primary is NEST_CAL_MIN in both SMART blocks and NEST_CAL_PAIRED in the other three blocks. Filled circles indicate full training (upper) and open squares indicate half training (lower). The adjacent Δ (%) columns give every saved point estimate to three decimal places; rounding affects labels only. All five blocks appear; geographic SMART has no half-training condition. A plain rule separates the exploratory SMART development row from geographic evaluation and task replications. Negative values favor each panel's candidate. Both panels use the same linear x scale, containing every displayed pointwise range without clipping. Bars have the same conditional interpretation and aggregation as Figures 2 and 3. All outcomes were previously exposed. Historical Diabetes outputs retain their original numerical-gate failure; A2 companions are separate in the complete tables. These are exact selections of registered saved contrasts, with no additional statistical draws or effect calculations.
"""


def audit_export(frame, path, sources):
    readback = pd.read_csv(path, float_precision="round_trip")
    if len(readback) != len(frame):
        raise ValueError("Plotted-row export changed its row count")
    checked = 0
    for row in readback.to_dict("records"):
        source = next(value for value in sources.values() if value.source_table.iloc[0] == row["source_table"])
        original = source[source.source_csv_row.eq(row["source_csv_row"])].iloc[0]
        for column in original.index:
            actual, expected = row[column], original[column]
            if pd.isna(actual) and pd.isna(expected):
                continue
            if actual != expected:
                raise ValueError(f"Plotted CSV failed exact source comparison: {column}, row {row['source_csv_row']}")
            checked += 1
    return {"rows": len(readback), "exact_source_fields_checked": checked, "status": "pass"}


def render(base, output):
    config_path = REPO / "configs/two_component_analysis_v9.json"
    producer_path = REPO / "configs/two_component_calibration_v9.json"
    plan_path = REPO / "docs/superpowers/plans/2026-12-05-codex-two-component-analysis-v9.md"
    config = json.loads(config_path.read_text())
    producer = json.loads(producer_path.read_text())
    if (producer["components"]["main_sum"] != "z_base - I_raw"
            or producer["components"]["scalar"] != "z_base + (alpha - 1) * I_raw"
            or producer["solver"]["coefficient_constraints"] != "none"
            or [p["alpha"] for p in producer["profiles"] if p["family"] == "exact"] != [0, .25, .5, .75, 1]):
        raise ValueError("Operation diagram definitions no longer match the fixed producer configuration")
    frames, inputs = load_sources(base, config)
    principal, training = select_plot_rows(frames, config)
    compact = select_compact_rows(frames["relative_bce"], config)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "two_component_analysis_v9"})
    p_path = output / "02_full_training_comparisons_plotted_rows.csv"
    t_path = output / "03_full_half_comparisons_plotted_rows.csv"
    c_path = output / "05_print_comparison_plotted_rows.csv"
    data_outputs = [write_csv(principal, p_path), write_csv(training, t_path), write_csv(compact, c_path)]
    audit = {"status": "pass", "full_training": audit_export(principal, p_path, frames),
             "full_half": audit_export(training, t_path, frames),
             "compact_comparison": audit_export(compact, c_path, frames),
             "all_five_full_blocks_present": True, "all_four_half_blocks_present": True,
             "relative_mean_ratio_atol": 1e-10, "paired_half_minus_full_atol": 1e-12,
             "source_ranges_copied_without_recomputation": True,
             "negative_relative_effect_favors_FREE_MI": True,
             "positive_paired_effect_less_favorable_in_half": True,
             "compact_native_dimensions_inches": {"operation": [7.15, 2.5], "comparison": [7.15, 3.0]},
             "compact_minimum_text_size_pt": 8,
             "compact_uncertainty_ranges_not_clipped": True,
             "compact_shared_linear_x_scale": True,
             "compact_estimate_column_all_rows": True,
             "compact_estimate_label_decimal_places": 3,
             "visual_inspection": "Not assessed by this numerical audit; prior review is VISUAL_INSPECTION.md and the style amendment is FIGURE_STYLE_AMENDMENT_2026-12-06.md"}
    (output / "plot_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    operation_outputs, operation_data = operation_figure(output, producer_path)
    outputs = operation_outputs + principal_figure(principal, output) + training_figure(training, output)
    compact_outputs, compact_data = compact_operation_figure(output, producer_path)
    outputs += compact_outputs + compact_comparison_figure(compact, output)
    data_outputs += [operation_data, compact_data]
    (output / "CAPTIONS.md").write_text(CAPTIONS)
    receipt = {
        "kind": "aggregate_only_v9_figure_receipt", "utc": datetime.now(timezone.utc).isoformat(),
        "script": source_record(__file__),
        "inputs": inputs + [source_record(config_path), source_record(producer_path), source_record(plan_path)],
        "outputs": outputs + data_outputs + [source_record(output / "CAPTIONS.md"), source_record(output / "plot_audit.json")],
        "selection": {"full_training": "FREE_MI vs exact inherited primary, EXACT_A100, historical additive EBM, HGB4 and HGB4_BCE wherever registered; all five blocks",
                      "full_half": "FREE_MI vs exact inherited primary and EXACT_A100; full, half and saved paired half-minus-full; all four eligible blocks",
                      "compact_comparison": "Historical primary vs HIST_GLOBAL and FREE_MI vs exact primary; full/half where available; all five blocks",
                      "operation": "Fixed method definitions and algebraic coefficient geometry; no fitted coefficients or invented outcomes"},
        "selected_statistical_rows": {"full_training": len(principal), "full_half": len(training), "compact_comparison": len(compact)},
        "new_model_fits": 0, "new_model_inference": 0, "new_outcome_joins": 0, "new_statistical_draws": 0,
        "conditional_ranges": config["interval_label"], "exposure": config["exposure"],
        "cross_block_pooling": False,
    }
    (output / "figure_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"figures": 5, "image_outputs": len(outputs), "selected_statistical_rows": receipt["selected_statistical_rows"],
                      "output": str(output), "audit": audit["status"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--base", type=Path, default=REPO / "artifacts/two_component_analysis/v9")
    parser.add_argument("--output", type=Path, default=REPO / "docs/results/two_component_analysis_v9/figures")
    args = parser.parse_args()
    render(args.base, args.output)
