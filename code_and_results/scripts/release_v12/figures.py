import csv
import hashlib
import io
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V9_REL = "results/evidence/two_component_analysis_v9/tables/relative_bce.csv"
V10_REL = "results/evidence/regularized_head_analysis_v10/tables/relative_bce.csv"
V11_REL = "results/evidence/termwise_analysis_v11/tables/relative_bce.csv"
V11_ARM = "results/evidence/termwise_analysis_v11/tables/arm_summary.csv"
LOSS_CONTEXT = "results/evidence/manuscript_strengthening_v10/diagnostics/loss_context.csv"
ALIAS_REFS = "results/evidence/two_component_calibration_v9/alias_references.csv"
FIT_SUMMARY = "results/evidence/termwise_comparison_v11/fit_summary.csv"
METHOD_DETAILS = "results/evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md"
RIDGE_METHOD = "results/evidence/regularized_head_v10/METHOD_AND_REPRODUCTION.md"
TERMWISE_COMPARE = "results/evidence/manuscript_strengthening_v10/termwise/SOURCE_COMPARISON.md"
TERMWISE_ANALYSIS = "results/evidence/termwise_analysis_v11/CODEX_ANALYSIS.md"
CONFIG_RIDGE = "configs/regularized_head_v10.json"
CONFIG_TERMWISE = "configs/termwise_v11.json"
V3_FIGURE_MAP = "results/paper/manuscript_v3_snapshot/FIGURE_SOURCE_MAP.json"

INPUTS = (
    V9_REL,
    V10_REL,
    V11_REL,
    V11_ARM,
    LOSS_CONTEXT,
    ALIAS_REFS,
    FIT_SUMMARY,
    METHOD_DETAILS,
    RIDGE_METHOD,
    TERMWISE_COMPARE,
    TERMWISE_ANALYSIS,
    CONFIG_RIDGE,
    CONFIG_TERMWISE,
    V3_FIGURE_MAP,
)

V3_PATHS = {
    "docs/results/two_component_analysis_v9/tables/relative_bce.csv": V9_REL,
    "docs/results/regularized_head_analysis_v10/tables/relative_bce.csv": V10_REL,
    "docs/results/termwise_analysis_v11/tables/relative_bce.csv": V11_REL,
    "docs/results/termwise_analysis_v11/tables/arm_summary.csv": V11_ARM,
    "configs/regularized_head_v10.json": CONFIG_RIDGE,
    "configs/termwise_v11.json": CONFIG_TERMWISE,
}

NAVY = "#163e63"
TEAL = "#147d83"
ORANGE = "#c0571b"
GRID = "#dddddd"
ZERO = "#555555"
MINUS = "−"

SETTINGS = [
    ("smart_transport", "full", "SMART geog. F"),
    ("smart_development", "full", "SMART dev. F"),
    ("smart_development", "half", "SMART dev. H"),
    ("ctg", "full", "CTG F"),
    ("ctg", "half", "CTG H"),
    ("arrhythmia", "full", "Arrhythmia F"),
    ("arrhythmia", "half", "Arrhythmia H"),
    ("diabetes", "full", "Diabetes F"),
    ("diabetes", "half", "Diabetes H"),
]

SPARSITY_EXPECTED = {
    ("smart_transport", "full"): (47, 124),
    ("smart_development", "full"): (40, 124),
    ("ctg", "full"): (20, 71),
    ("arrhythmia", "full"): (10, 329),
    ("diabetes", "full"): (5, 97),
}

HIGHLIGHT = "arrhythmia/half/r2028/f3/h1"
HIGHLIGHT_CONTRIBUTION = "0.06360423189693312"
HIGHLIGHT_NET = "0.08148426269631484"
HIGHLIGHT_SHARE = "78.05707481698752"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "v12",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

POINT_FIELDS = [
    "output",
    "item",
    "comparison",
    "source_path",
    "source_key",
    "source_column",
    "source_value",
    "displayed_value",
    "transformation",
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_table(inputs, rel):
    with open(inputs[rel], newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select(rows, rel, **criteria):
    found = [row for row in rows if all(row[key] == value for key, value in criteria.items())]
    if len(found) != 1:
        raise ValueError((rel, criteria, len(found)))
    return found[0]


def checked_interval(row, rel, criteria):
    values = {}
    for field in ("point", "ci_lower", "ci_upper"):
        value = float(row[field])
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError((rel, criteria, field))
        values[field] = value
    if values["ci_lower"] > values["ci_upper"] or row["n_draws"] != "10000":
        raise ValueError((rel, criteria, "range"))
    return values


def key_json(criteria):
    return json.dumps(criteria, sort_keys=True)


class Recorder:
    def __init__(self):
        self.points = {}
        self.records = []

    def add(self, output, item, comparison, source_path, criteria, column, source_value, displayed, transformation):
        entry = {
            "output": output,
            "item": item,
            "comparison": comparison,
            "source_path": source_path,
            "source_key": key_json(criteria),
            "source_column": column,
            "source_value": source_value,
            "displayed_value": displayed,
            "transformation": transformation,
        }
        self.points.setdefault(output, []).append(entry)


def fmt_signed(value, digits):
    text = f"{value:+.{digits}f}"
    return text.replace("-", MINUS)


def save(fig, out, stem, written):
    pdf = out / f"{stem}.pdf"
    svg = out / f"{stem}.svg"
    png = out / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None})
    fig.savefig(svg, metadata={"Date": None})
    fig.savefig(png, dpi=300, metadata={"Software": None})
    plt.close(fig)
    written.extend([pdf.name, svg.name, png.name])


def write_points(out, stem, entries, written):
    path = out / f"{stem}_points.csv"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=POINT_FIELDS, lineterminator="\n")
    writer.writeheader()
    for entry in entries:
        writer.writerow(entry)
    path.write_bytes(buffer.getvalue().encode("utf-8"))
    written.append(path.name)


def interval_glyph(ax, lo, hi, y, color, cap):
    ax.plot([lo, hi], [y, y], color=color, lw=0.85, solid_capstyle="butt")
    if cap:
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color=color, lw=0.75)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], color=color, lw=0.75)


def marker_glyph(ax, x, y, family, color, size=3.8, label=None):
    ax.plot(
        x,
        y,
        marker="o" if family == "full" else "^",
        markersize=size,
        markerfacecolor=color if family == "full" else "white",
        markeredgecolor=color,
        markeredgewidth=0.85,
        linestyle="none",
        label=label,
    )


def operation_figure(out, rec, written):
    stem = "operation"
    fig = plt.figure(figsize=(7.2, 3.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    title = "Post-fit procedures applied to fixed EBM term functions"
    ax.text(0.5, 0.955, title, ha="center", va="center", fontsize=8.5, fontweight="bold")
    centers = [0.315, 0.595, 0.86]
    heads = ["Scalar attenuation", "Free and ridge heads", "Termwise nonnegative L1"]
    formulas = [
        r"$q=\sigma\{c+t\,(M+\alpha I)\}$",
        r"$q=\sigma(b+\beta_M M+\beta_I I)$",
        r"$q=\sigma\{b+\sum_j w_j f_j\},\ w_j\geq 0$",
    ]
    labels = ["Fitting data", "Target", "Fitted weights", "Selection"]
    cells = [
        [
            "Parent out-of-fold (OOF)\ncomponents M and I",
            "Class-count-smoothed labels",
            "c and t fitted; α fixed at\n0, .25, .5, .75 or 1",
            "α chosen from training\nfolds only",
        ],
        [
            "Parent OOF components M and I;\nridge λ chosen on nested OOF panels",
            "Class-count-smoothed labels",
            "Two unrestricted slopes; ridge adds\n(λ/2)·(standardized slopes)²,\nintercept unpenalized",
            "Free: none; ridge: λ from nested\npanels, final head on OOF M, I",
        ],
        [
            "Each parent's own in-sample\nnative term contributions fⱼ",
            "Hard 0/1 labels, no smoothing",
            "Nonnegative, unstandardized\nterm weights; fresh intercept",
            "Penalty-ratio index chosen\nacross clones, refit locally",
        ],
    ]
    sources = [
        (METHOD_DETAILS, "Components and heads (v9); Historical selectors (v7/v8)"),
        (RIDGE_METHOD, "Standardization; Targets; Objective; lambda selection"),
        (TERMWISE_COMPARE, "Differences from v9 and ridge heads"),
    ]
    row_y = [0.555, 0.445, 0.335, 0.215]
    ax.text(0.015, 0.83, "Procedure", ha="left", va="center", fontsize=7.3, color="#444444")
    ax.text(0.015, 0.70, "Head", ha="left", va="center", fontsize=7.3, color="#444444")
    for y, label in zip(row_y, labels):
        ax.text(0.015, y, label, ha="left", va="center", fontsize=7.3, color="#444444")
    for boundary in (0.165, 0.455, 0.73):
        ax.plot([boundary, boundary], [0.155, 0.885], color="#c8c8c8", lw=0.6)
    for y in (0.765, 0.63, 0.5, 0.39, 0.28):
        ax.plot([0.015, 0.985], [y, y], color="#e4e4e4", lw=0.5)
    for column, (x, head, formula, cell, source) in enumerate(zip(centers, heads, formulas, cells, sources)):
        ax.text(x, 0.83, head, ha="center", va="center", fontsize=7.8, fontweight="bold")
        ax.text(x, 0.70, formula, ha="center", va="center", fontsize=8.2)
        rec.add(stem, f"column{column + 1}_head", head, source[0], {"section": source[1]}, "text", "TEXT_DEFINITION", head, "definition label")
        rec.add(stem, f"column{column + 1}_formula", head, source[0], {"section": source[1]}, "text", "TEXT_DEFINITION", formula, "head equation")
        for y, label, text in zip(row_y, labels, cell):
            ax.text(x, y, text, ha="center", va="center", fontsize=6.9, linespacing=1.15)
            rec.add(stem, f"column{column + 1}_{label.lower().replace(' ', '_')}", head, source[0], {"section": source[1]}, "text", "TEXT_DEFINITION", text.replace("\n", " "), "paraphrased executed definition, no numeric value")
    ax.plot([0.015, 0.985], [0.155, 0.155], color="#b0b0b0", lw=0.6)
    note1 = (
        "α = 0 removes the fitted parent's pair component I. That differs from the additive EBM control, "
        "which is a separately trained model."
    )
    note2 = (
        "M: main component including the parent intercept. I: pair-interaction component. "
        "fⱼ: native term contribution. σ: logistic link."
    )
    ax.text(0.5, 0.098, note1, ha="center", va="center", fontsize=6.9)
    ax.text(0.5, 0.042, note2, ha="center", va="center", fontsize=6.6, color="#333333")
    rec.add(stem, "note_additive", "scalar alpha=0 vs separately trained additive EBM", METHOD_DETAILS, {"section": "Components and heads (v9)"}, "text", "TEXT_DEFINITION", note1, "definition note")
    rec.add(stem, "note_symbols", "symbol legend", METHOD_DETAILS, {"section": "Components and heads (v9)"}, "text", "TEXT_DEFINITION", note2, "definition note")
    rec.add(stem, "termwise_ancestry", "termwise vs aggregate heads", TERMWISE_ANALYSIS, {"section": "termwise fitting ancestry paragraph"}, "text", "TEXT_DEFINITION", "In-sample contributions and hard labels for termwise; OOF components and smoothed targets for aggregate heads", "definition cross-check")
    save(fig, out, stem, written)
    write_points(out, stem, rec.points[stem], written)


def comparison_figure(inputs, out, rec, written, v3_records):
    stem = "comparison"
    tables = {"v9": (V9_REL, read_table(inputs, V9_REL)), "v10": (V10_REL, read_table(inputs, V10_REL)), "v11": (V11_REL, read_table(inputs, V11_REL))}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.2), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.235, top=0.81, wspace=0.22)
    ys = [8.0 - i for i in range(9)]
    specs = [
        ("a  Scalar", "vs calibrated parent", "v9", None, (-9, 2), [-8, -4, 0]),
        ("b  Free head", "vs selected exact scalar", "v9", "FREE_MI", (-5, 25), [0, 10, 20]),
        ("c  Ridge head", "vs selected exact scalar", "v10", "RIDGE_MI_NESTED", (-5, 20), [0, 10, 20]),
        ("d  Termwise", "vs selected exact scalar", "v11", "TERMWISE_NNL1_LOCAL", (-5, 40), [0, 20, 40]),
    ]
    for ax, (title, subtitle, version, candidate, limits, ticks) in zip(axes, specs):
        rel, rows = tables[version]
        ax.text(0, 1.2, title, transform=ax.transAxes, fontweight="bold", fontsize=8)
        ax.text(0, 1.08, subtitle, transform=ax.transAxes, fontsize=6.9)
        for i, (dataset, family, label) in enumerate(SETTINGS):
            suffix = "NEST_CAL_MIN" if dataset.startswith("smart") else "NEST_CAL_PAIRED"
            a = "HIST_" + suffix if candidate is None else candidate
            b = "HIST_GLOBAL" if candidate is None else "EXACT_" + suffix
            criteria = {"dataset": dataset, "family": family, "candidate": a, "reference": b}
            row = select(rows, rel, **criteria)
            values = checked_interval(row, rel, criteria)
            if values["ci_lower"] < limits[0] or values["ci_upper"] > limits[1]:
                raise ValueError((title, dataset, family, "interval would be clipped"))
            interval_glyph(ax, values["ci_lower"], values["ci_upper"], ys[i], NAVY, True)
            marker_glyph(ax, values["point"], ys[i], family, NAVY)
            comparison = f"{a} minus {b}, relative BCE percent"
            item_base = f"{title.split()[0]}_{dataset}_{family}"
            for field in ("point", "ci_lower", "ci_upper"):
                rec.add(stem, f"{item_base}_{field}", comparison, rel, criteria, field, row[field], repr(values[field]), "float(source) plotted on linear x axis")
            v3_records.append(("comparison_print", rel, criteria, row))
            if dataset == "smart_transport" and candidate in ("FREE_MI", "RIDGE_MI_NESTED"):
                line1 = fmt_signed(values["point"], 3) + "%"
                line2 = "[" + fmt_signed(values["ci_lower"], 3) + ", " + fmt_signed(values["ci_upper"], 3) + "]"
                ax.text(limits[0] + 0.30 * (limits[1] - limits[0]), ys[i], line1 + "\n" + line2, ha="left", va="center", fontsize=6.2, color=NAVY, linespacing=1.05)
                for field, text in (("point", line1), ("ci_lower", line2), ("ci_upper", line2)):
                    rec.add(stem, f"{item_base}_{field}_annotation", comparison, rel, criteria, field, row[field], text, "printed value rounded to 3 decimals, percent")
        ax.axvline(0, color=ZERO, lw=0.7, linestyle=(0, (3, 2)), zorder=0)
        for position in (7.5, 5.5, 3.5, 1.5):
            ax.axhline(position, color=GRID, lw=0.5, zorder=0)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t).replace("-", MINUS) for t in ticks])
        ax.set_ylim(-0.5, 8.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", pad=4)
    axes[0].set_yticks(ys, [item[2] for item in SETTINGS])
    fig.text(0.5725, 0.125, "Relative BCE change, first method minus reference (%). Negative favors the first method.", ha="center", fontsize=7.3)
    fig.text(0.5725, 0.055, "x-axis scales differ between panels. Printed values in b and c: SMART geog. F point estimate and range (%).", ha="center", fontsize=6.6, color="#333333")
    handles = [
        plt.Line2D([], [], marker="o", color=NAVY, markerfacecolor=NAVY, markersize=3.8, linestyle="none"),
        plt.Line2D([], [], marker="^", color=NAVY, markerfacecolor="white", markersize=3.8, linestyle="none"),
    ]
    fig.legend(handles, ["Full training (F)", "Half training (H)"], loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=0.4)
    save(fig, out, stem, written)
    write_points(out, stem, rec.points[stem], written)


def arrhythmia_figure(inputs, out, rec, written, v3_records):
    stem = "arrhythmia"
    rows = read_table(inputs, V11_ARM)
    arms = [
        ("HIST_GLOBAL", "Parent"),
        ("EXACT_NEST_CAL_PAIRED", "Scalar"),
        ("FREE_MI", "Free"),
        ("RIDGE_MI_NESTED", "Ridge"),
        ("TERMWISE_NNL1_LOCAL", "Termwise"),
        ("HIST_ADD_FIXED", "Additive"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.27, top=0.86)
    for family, offset, color, label in [("full", 0.14, NAVY, "Full training"), ("half", -0.14, TEAL, "Half training")]:
        for i, (arm, display) in enumerate(arms):
            criteria = {"dataset": "arrhythmia", "family": family, "arm": arm, "metric": "bce"}
            row = select(rows, V11_ARM, **criteria)
            values = checked_interval(row, V11_ARM, criteria)
            pos = 5 - i + offset
            if values["ci_lower"] < 0.33 or values["ci_upper"] > 0.70:
                raise ValueError((arm, family, "interval would be clipped"))
            interval_glyph(ax, values["ci_lower"], values["ci_upper"], pos, color, False)
            marker_glyph(ax, values["point"], pos, family, color, size=3.6, label=label if i == 0 else None)
            for field in ("point", "ci_lower", "ci_upper"):
                rec.add(stem, f"{arm}_{family}_{field}", f"{arm} absolute calibrated BCE, marginal", V11_ARM, criteria, field, row[field], repr(values[field]), "float(source) plotted on linear x axis")
            v3_records.append(("arrhythmia_print", V11_ARM, criteria, row))
    ax.set_yticks(range(5, -1, -1), [a[1] for a in arms])
    ax.set_ylim(-0.5, 5.5)
    ax.set_xlim(0.33, 0.70)
    ax.set_xticks([0.35, 0.45, 0.55, 0.65])
    ax.set_xlabel("Arrhythmia BCE (lower is better)", labelpad=3)
    ax.tick_params(axis="y", pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.legend(loc="upper center", bbox_to_anchor=(0.58, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.1, columnspacing=0.9, handletextpad=0.4)
    callout = "Context-level free-head contributions (half): Supplementary Fig. S1"
    fig.text(0.02, 0.035, callout, ha="left", fontsize=6.2, color="#333333")
    rec.add(stem, "callout_s1", "pointer to supporting diagnostic plot", LOSS_CONTEXT, {"comparison": "FREE_MI_minus_EXACT_NEST_CAL_PAIRED", "block": "arrhythmia", "family": "half"}, "text", "TEXT_POINTER", callout, "cross-reference only, no value")
    save(fig, out, stem, written)
    write_points(out, stem, rec.points[stem], written)


def context_figure(inputs, out, rec, written, notes):
    stem = "s1_context_contributions"
    comparison = "FREE_MI_minus_EXACT_NEST_CAL_PAIRED"
    rows = [r for r in read_table(inputs, LOSS_CONTEXT) if r["comparison"] == comparison and r["block"] == "arrhythmia" and r["family"] == "half"]
    if len(rows) != 30 or len({r["context"] for r in rows}) != 30:
        raise ValueError(("loss_context", len(rows)))
    alias_rows = read_table(inputs, ALIAS_REFS)
    alphas = {}
    for row in rows:
        found = [
            a
            for a in alias_rows
            if a["context_id"] == row["context"] and a["arm"] == "NEST_CAL_PAIRED" and a["alias_kind"] == "INHERITED_SELECTOR_CHOICE" and a["v9_profile"].startswith("EXACT_")
        ]
        if len(found) != 1:
            raise ValueError(("alias", row["context"], len(found)))
        alphas[row["context"]] = found[0]
    rows.sort(key=lambda r: (int(r["repeat"]), int(r["fold"]), int(r["half"])))
    contributions = [float(r["pooled_context_weight"]) * float(r["d_mean"]) for r in rows]
    net = sum(contributions)
    index = [r["context"] for r in rows].index(HIGHLIGHT)
    share = 100 * contributions[index] / net
    adverse = sum(1 for r in rows if float(r["d_mean"]) > 0)
    favorable = sum(1 for r in rows if float(r["d_mean"]) < 0)
    ties = sum(1 for r in rows if float(r["d_mean"]) == 0)
    checks = [
        ("highlight contribution", contributions[index], float(HIGHLIGHT_CONTRIBUTION)),
        ("net weighted difference", net, float(HIGHLIGHT_NET)),
        ("highlight share percent", share, float(HIGHLIGHT_SHARE)),
    ]
    for name, observed, expected in checks:
        discrepancy = abs(observed - expected)
        status = "PASS" if discrepancy <= 1e-12 * max(1.0, abs(expected)) else "SOURCE_INCONSISTENCY"
        notes.append(f"S1 {name}: observed {observed!r}, expected {expected!r}, abs discrepancy {discrepancy!r}, tolerance 1e-12 relative, {status}")
    notes.append(f"S1 context signs: {favorable} favor FREE_MI (d_mean<0), {adverse} favor selected scalar (d_mean>0), {ties} ties")
    alpha_text = alphas[HIGHLIGHT]["historical_alpha"] + " (" + alphas[HIGHLIGHT]["v9_profile"] + ")"
    notes.append(f"S1 highlighted context inherited scalar alpha: {alpha_text}")
    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_axes([0.13, 0.2, 0.43, 0.68])
    n = len(rows)
    ys = list(range(n - 1, -1, -1))
    for y, row, value in zip(ys, rows, contributions):
        color = ORANGE if row["context"] == HIGHLIGHT else NAVY
        ax.barh(y, value, height=0.62, color=color, edgecolor="none")
    ax.axvline(0, color=ZERO, lw=0.7, zorder=3)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-0.008, 0.07)
    ticks = [0.0, 0.02, 0.04, 0.06]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "0.02", "0.04", "0.06"])
    labels = []
    for row in rows:
        labels.append(f"r{row['repeat']} f{row['fold']} h{row['half']}")
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", labelsize=6.6, pad=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"Signed contribution $w\times\bar{d}$ to net weighted BCE difference", labelpad=3)
    columns = [(0.615, r"$\bar{d}$ (BCE)"), (0.715, "Weight $w$"), (0.82, r"$w\times\bar{d}$"), (0.925, "Inherited α")]
    top = 0.88
    height = 0.68
    for x, header in columns:
        fig.text(x, top + 0.012, header, ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    item_comparison = "FREE_MI minus EXACT_NEST_CAL_PAIRED (selected exact scalar), Arrhythmia half"
    for y, row, value in zip(ys, rows, contributions):
        frac = (y + 0.7) / (n - 0.3 + 0.7)
        fy = 0.2 + frac * height
        bold = row["context"] == HIGHLIGHT
        color = ORANGE if bold else "#222222"
        alias = alphas[row["context"]]
        weight_text = row["pooled_context_weight"][:6]
        texts = [
            fmt_signed(float(row["d_mean"]), 4),
            weight_text,
            fmt_signed(value, 5),
            alias["historical_alpha"],
        ]
        for (x, _), text in zip(columns, texts):
            fig.text(x, fy, text, ha="center", va="center", fontsize=6.4, color=color, fontweight="bold" if bold else "normal")
        key = {"comparison": comparison, "context": row["context"]}
        rec.add(stem, f"{row['context']}_contribution_bar", item_comparison, LOSS_CONTEXT, key, "pooled_context_weight*d_mean", row["pooled_context_weight"] + "*" + row["d_mean"], repr(value), "product of two source floats, plotted as bar")
        rec.add(stem, f"{row['context']}_d_mean", item_comparison, LOSS_CONTEXT, key, "d_mean", row["d_mean"], texts[0], "rounded to 4 decimals")
        rec.add(stem, f"{row['context']}_weight", item_comparison, LOSS_CONTEXT, key, "pooled_context_weight", row["pooled_context_weight"], weight_text, "truncated display of source string")
        rec.add(stem, f"{row['context']}_contribution_text", item_comparison, LOSS_CONTEXT, key, "pooled_context_weight*d_mean", row["pooled_context_weight"] + "*" + row["d_mean"], texts[2], "product rounded to 5 decimals")
        akey = {"context_id": row["context"], "arm": "NEST_CAL_PAIRED", "alias_kind": "INHERITED_SELECTOR_CHOICE", "v9_profile": alias["v9_profile"]}
        rec.add(stem, f"{row['context']}_inherited_alpha", "inherited selected exact scalar alpha", ALIAS_REFS, akey, "historical_alpha", alias["historical_alpha"], texts[3], "copied")
    hy = ys[index]
    label = (
        "arrhythmia/half/r2028/f3/h1: +0.06360\n"
        "= 78.057% of the signed net difference\n"
        "inherited α = 1 (EXACT_A100)\n"
        "selected post hoc for description"
    )
    ax.annotate(label, xy=(contributions[index], hy), xytext=(0.0245, hy - 9.0), fontsize=6.5, color=ORANGE, ha="left", va="center", linespacing=1.2, arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.6})
    rec.add(stem, "highlight_label_contribution", item_comparison, LOSS_CONTEXT, {"comparison": comparison, "context": HIGHLIGHT}, "pooled_context_weight*d_mean", HIGHLIGHT_CONTRIBUTION, "+0.06360", "approved fact, verified against source arithmetic, rounded to 5 decimals")
    rec.add(stem, "highlight_label_share", item_comparison, LOSS_CONTEXT, {"comparison": comparison, "block": "arrhythmia", "family": "half"}, "100*contribution/sum(pooled_context_weight*d_mean)", HIGHLIGHT_SHARE, "78.057%", "approved fact, verified against source arithmetic, rounded to 3 decimals")
    footer1 = (
        f"Net weighted difference D = sum of 30 contributions = {net:.6f} BCE. "
        f"{favorable} contexts favor FREE_MI (negative), {adverse} favor selected scalar (positive), {ties} ties."
    )
    footer2 = (
        "Contexts are computational fit identities (repeat r, fold f, half h), not patients. Each context keeps its original weight w = 1/30.\n"
        "The highlighted context was identified after examining its loss. This is signed net accounting, not an exclusion analysis."
    )
    fig.text(0.02, 0.083, footer1, ha="left", fontsize=6.7)
    fig.text(0.02, 0.022, footer2, ha="left", fontsize=6.4, color="#333333", linespacing=1.3)
    fig.text(0.02, 0.975, "Arrhythmia, half training: FREE_MI minus selected exact scalar (EXACT_NEST_CAL_PAIRED)", ha="left", va="top", fontsize=7.8, fontweight="bold")
    fig.text(0.02, 0.948, "Per-context signed contributions to the net weighted BCE difference, all 30 contexts", ha="left", va="top", fontsize=7.2)
    rec.add(stem, "footer_net", item_comparison, LOSS_CONTEXT, {"comparison": comparison, "block": "arrhythmia", "family": "half"}, "sum(pooled_context_weight*d_mean)", HIGHLIGHT_NET, f"{net:.6f}", "sum over 30 contexts in context-id order, rounded to 6 decimals")
    rec.add(stem, "footer_counts", item_comparison, LOSS_CONTEXT, {"comparison": comparison, "block": "arrhythmia", "family": "half"}, "sign(d_mean)", f"negative={favorable};positive={adverse};zero={ties}", f"{favorable}/{adverse}/{ties}", "count of source signs")
    save(fig, out, stem, written)
    write_points(out, stem, rec.points[stem], written)


def sparsity_figure(inputs, out, rec, written, notes):
    stem = "s2_sparsity_loss"
    fits = [r for r in read_table(inputs, FIT_SUMMARY) if r["role"] == "final"]
    if len(fits) != 183 or any(r["kind"] != "NEW_FIT" or r["status"] != "ACCEPTED" for r in fits):
        raise ValueError(("fit_summary final rows", len(fits)))
    contrasts = read_table(inputs, V11_REL)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.135, right=0.895, bottom=0.235, top=0.8, wspace=0.3)
    ys = [8.0 - i for i in range(9)]
    for i, (dataset, family, label) in enumerate(SETTINGS):
        group = sorted((r for r in fits if r["block"] == dataset and r["family"] == family), key=lambda r: r["context_id"])
        active = [int(r["n_active"]) for r in group]
        terms = sorted({r["terms"] for r in group})
        if len(terms) != 1:
            notes.append(f"S2 {dataset}/{family}: UNAVAILABLE single denominator, observed {terms}")
            raise ValueError(("terms", dataset, family, terms))
        median = statistics.median(active)
        median_text = str(int(median)) if float(median).is_integer() else f"{median:.1f}"
        expected = SPARSITY_EXPECTED.get((dataset, family))
        if expected is not None:
            status = "PASS" if (median, int(terms[0])) == expected else "SOURCE_INCONSISTENCY"
            notes.append(f"S2 {dataset}/{family}: median {median_text}/{terms[0]} over {len(group)} final heads, expected {expected[0]}/{expected[1]}, {status}")
        else:
            notes.append(f"S2 {dataset}/{family}: median {median_text}/{terms[0]} over {len(group)} final heads (range {min(active)}-{max(active)}, not plotted)")
        marker_glyph(left, median, ys[i], family, NAVY)
        left.text(median + 2.0, ys[i], f"{median_text}/{terms[0]}", ha="left", va="center", fontsize=6.6, color="#222222")
        key = {"block": dataset, "family": family, "role": "final", "kind": "NEW_FIT", "status": "ACCEPTED"}
        source_value = ";".join(f"{r['context_id']}={r['n_active']}" for r in group)
        rec.add(stem, f"{dataset}_{family}_median_active", "median retained termwise weights (strictly positive, excluding intercept)", FIT_SUMMARY, key, "n_active", source_value, repr(float(median)), f"median over {len(group)} final heads")
        rec.add(stem, f"{dataset}_{family}_available_terms", "available native terms (denominator)", FIT_SUMMARY, key, "terms", terms[0], f"{median_text}/{terms[0]}", "constant across contexts in setting, copied")
        reference = "EXACT_NEST_CAL_MIN" if dataset.startswith("smart") else "EXACT_NEST_CAL_PAIRED"
        criteria = {"dataset": dataset, "family": family, "candidate": "TERMWISE_NNL1_LOCAL", "reference": reference}
        row = select(contrasts, V11_REL, **criteria)
        values = checked_interval(row, V11_REL, criteria)
        interval_glyph(right, values["ci_lower"], values["ci_upper"], ys[i], NAVY, True)
        marker_glyph(right, values["point"], ys[i], family, NAVY)
        value_text = fmt_signed(values["point"], 3) + "%"
        right.text(1.035, ys[i], value_text, transform=right.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
        comparison = f"TERMWISE_NNL1_LOCAL minus {reference}, relative BCE percent"
        for field in ("point", "ci_lower", "ci_upper"):
            rec.add(stem, f"{dataset}_{family}_{field}", comparison, V11_REL, criteria, field, row[field], repr(values[field]), "float(source) plotted on linear x axis")
        rec.add(stem, f"{dataset}_{family}_point_text", comparison, V11_REL, criteria, "point", row["point"], value_text, "printed value rounded to 3 decimals, percent")
    for ax in (left, right):
        for position in (7.5, 5.5, 3.5, 1.5):
            ax.axhline(position, color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(-0.5, 8.5)
    left.set_xlim(0, 65)
    left.set_xticks([0, 20, 40, 60])
    left.set_xlabel("Median retained term weights per head", labelpad=3)
    right.axvline(0, color=ZERO, lw=0.7, linestyle=(0, (3, 2)), zorder=0)
    right.set_xlim(-5, 40)
    right.set_xticks([0, 10, 20, 30, 40])
    right.set_xlabel("Relative BCE change, termwise minus scalar (%)", labelpad=3)
    left.set_yticks(ys, [item[2] for item in SETTINGS])
    left.text(0, 1.17, "a  Retained term weights", transform=left.transAxes, fontsize=8, fontweight="bold")
    left.text(0, 1.06, "median count / available native terms", transform=left.transAxes, fontsize=6.9)
    right.text(0, 1.17, "b  Termwise vs selected exact scalar", transform=right.transAxes, fontsize=8, fontweight="bold")
    right.text(0, 1.06, "existing relative BCE contrast and range", transform=right.transAxes, fontsize=6.9)
    handles = [
        plt.Line2D([], [], marker="o", color=NAVY, markerfacecolor=NAVY, markersize=3.8, linestyle="none"),
        plt.Line2D([], [], marker="^", color=NAVY, markerfacecolor="white", markersize=3.8, linestyle="none"),
    ]
    fig.legend(handles, ["Full training (F)", "Half training (H)"], loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=0.4)
    right.text(1.035, 8.75, "Point", transform=right.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.6, fontweight="bold")
    fig.text(0.56, 0.035, "Positive relative BCE favors selected scalar. Counts are medians over final heads; no uncertainty is shown for counts.", ha="center", fontsize=6.6, color="#333333")
    save(fig, out, stem, written)
    write_points(out, stem, rec.points[stem], written)


def compare_v3(inputs, v3_records, notes):
    v3 = json.loads(Path(inputs[V3_FIGURE_MAP]).read_text(encoding="utf-8"))
    hash_checks = []
    for v3_path, expected in sorted(v3["source_files_sha256"].items()):
        rel = V3_PATHS.get(v3_path)
        if rel is None:
            hash_checks.append({"v3_path": v3_path, "release_path": None, "expected_sha256": expected, "observed_sha256": None, "status": "UNAVAILABLE_IN_RELEASE"})
            continue
        observed = sha256_bytes(Path(inputs[rel]).read_bytes())
        hash_checks.append({"v3_path": v3_path, "release_path": rel, "expected_sha256": expected, "observed_sha256": observed, "status": "MATCH" if observed == expected else "MISMATCH"})
    mine = {}
    for figure, rel, criteria, row in v3_records:
        mine[(figure, key_json(criteria))] = (rel, row)
    results = []
    field_log = []
    max_plotted = 0.0
    max_numeric = 0.0
    mismatches = []
    for record in v3["figure_records"]:
        identity = (record["figure"], key_json(record["selection"]))
        if identity not in mine:
            mismatches.append({"identity": list(identity), "problem": "record not rendered"})
            continue
        rel, row = mine[identity]
        source_ok = V3_PATHS.get(record["source"]) == rel
        if not source_ok:
            mismatches.append({"identity": list(identity), "problem": "source path mapping differs"})
        field_results = {}
        for field, stored in record["row"].items():
            text = row.get(field)
            if isinstance(stored, bool):
                ok = text == ("True" if stored else "False")
                field_results[field] = {"rule": "bool", "match": ok}
            elif isinstance(stored, (int, float)):
                observed = float(text)
                difference = abs(observed - float(stored))
                strict = round(observed, 15) == float(stored)
                field_results[field] = {"rule": "abs difference at most 1e-15, one unit of the stored 15th decimal", "abs_discrepancy": difference, "python_round15_equal": strict, "match": difference <= 1e-15}
                max_numeric = max(max_numeric, difference)
                field_log.append((strict, {"identity": list(identity), "field": field, "v3": stored, "release": text, "abs_discrepancy": difference}))
                if field in ("point", "ci_lower", "ci_upper"):
                    max_plotted = max(max_plotted, difference)
            elif stored is None:
                ok = text in ("", None)
                field_results[field] = {"rule": "null vs empty", "match": ok}
            else:
                ok = text == stored
                field_results[field] = {"rule": "string", "match": ok}
            if not field_results[field]["match"]:
                mismatches.append({"identity": list(identity), "field": field, "v3": stored, "release": text})
        results.append({"figure": record["figure"], "selection": record["selection"], "fields_compared": len(field_results), "all_match": all(v["match"] for v in field_results.values())})
    counts = {}
    for figure, _, _, _ in v3_records:
        counts[figure] = counts.get(figure, 0) + 1
    summary = {
        "v3_records": len(v3["figure_records"]),
        "rendered_records": len(v3_records),
        "rendered_record_counts": dict(sorted(counts.items())),
        "v3_record_counts": v3["quantitative_record_counts"],
        "records_all_fields_match": sum(1 for r in results if r["all_match"]),
        "numeric_fields_python_round15_equal": sum(1 for r in field_log if r[0]),
        "numeric_fields_compared": len(field_log),
        "numeric_fields_python_round15_unequal_but_within_one_unit": [r[1] for r in field_log if not r[0]],
        "plotted_values_compared": 3 * len(results),
        "max_abs_discrepancy_plotted": max_plotted,
        "max_abs_discrepancy_all_numeric_fields": max_numeric,
        "mismatches": mismatches,
        "source_hash_checks": hash_checks,
        "rule": "release CSV value parsed with float(); v3 map stores pandas to_json(double_precision=15) values; a numeric field matches when the absolute difference is at most 1e-15 (one unit in the stored 15th decimal); strings and identifiers must be identical",
    }
    notes.append(
        "v3 FIGURE_SOURCE_MAP comparison: "
        f"{summary['records_all_fields_match']}/{summary['v3_records']} records fully match, "
        f"{summary['plotted_values_compared']} plotted values, max plotted discrepancy {max_plotted!r}, "
        f"max numeric-field discrepancy {max_numeric!r}, mismatches {len(mismatches)}"
    )
    return {"summary": summary, "records": results}


CAPTIONS = """# V12 figure captions

These captions describe what each figure displays and how it was built from existing aggregate records. They are not manuscript prose; Codex selects final wording.

## operation (method diagram; full width, 7.2 x 3.05 in)

Post-fit procedures applied to fixed EBM term functions. Scalar attenuation and the free/ridge two-component heads are fitted on the parent's out-of-fold (OOF) main and pair components with class-count-smoothed targets. Ridge chooses its penalty on nested OOF panels, penalizes both standardized slopes and leaves the intercept unpenalized. Termwise reweighting is fitted on each parent's own in-sample native term contributions with hard labels, nonnegative unstandardized weights and a fresh intercept, and transfers only the selected penalty-ratio index across clones. Fitting ancestry and targets therefore differ across procedures, and the comparison is between complete procedures. Setting alpha to zero removes the fitted parent's pair component; this is different from the separately trained additive EBM control.

## comparison (main comparison; full width, 7.2 x 3.2 in)

Distinct model-choice comparisons under full (F, filled circles) and complementary-half (H, open triangles) training. Panel a: historical selected scalar versus calibrated parent (GLOBAL). Panels b-d: free, ridge and termwise heads versus selected exact scalar (EXACT_NEST_CAL_MIN for SMART, EXACT_NEST_CAL_PAIRED otherwise). Values are relative BCE changes, first method minus reference, in percent; negative favors the first method. Bars are the existing descriptive pointwise 95% group-reweighting ranges conditional on saved models, splits and choices, not full-training or confirmatory population uncertainty. Panel x-axis scales differ. Because the SMART geographic free and ridge effects are small at the panel scale, their point estimates and ranges are printed beside the markers (free -0.112% [-0.207, -0.023]; ridge -0.223% [-0.330, -0.115]). SMART geographic has full training only. Diabetes retains its original numerical-gate qualification, with sensitivity controls reported separately.

## arrhythmia (absolute Arrhythmia BCE; single column, 3.5 x 2.45 in)

Absolute calibrated Arrhythmia BCE for each procedure under full and half training. Bars are marginal descriptive pointwise 95% group-reweighting ranges for each arm. Overlap or separation of marginal ranges is not a paired comparison; paired comparisons are in the comparison figure and the supporting tables. The pointer to Supplementary Fig. S1 locates the context-level free-head accounting; this mean figure does not isolate a mechanism for the half-training free-head result.

## s1_context_contributions (supporting; full width, 7.2 x 5.6 in)

All thirty Arrhythmia half-training contexts for FREE_MI minus selected exact scalar (EXACT_NEST_CAL_PAIRED). Each bar is the signed contribution w x d-bar, where d-bar is the context's existing mean paired BCE difference and w = 1/30 is its original pooled context weight; the contributions sum to the net weighted difference 0.081484. Positive values are excess free-head loss; negative values favor FREE_MI. Fifteen contexts favor each method, with no ties. Every favorable and adverse context is retained. The highlighted context arrhythmia/half/r2028/f3/h1 (contribution 0.063604, 78.057% of the signed net difference) was selected post hoc for description after its loss was examined; its inherited scalar alpha is 1 (EXACT_A100). This is signed accounting of the net difference, not a share of positive excess-loss mass, patients or clinical harm, and not an exclusion analysis. Contexts are computational fit identities, not patient identifiers. The inherited alpha column is copied from the v9 alias references.

## s2_sparsity_loss (supporting; full width, 7.2 x 3.2 in)

Panel a: per-setting median number of retained termwise weights (strictly positive term weights, excluding the fresh intercept) over the final accepted heads (3 SMART geographic, 15 per other full setting, 30 per half setting), shown as median/available native terms. The denominator counts native main and pair columns, including exactly constant columns fixed at zero; it is not the number of distinct original features. Panel b: the existing termwise-versus-selected-exact-scalar relative BCE contrast and its existing descriptive pointwise range; positive values favor selected scalar. Full-training medians are 47/124 (SMART geographic), 40/124 (SMART development), 20/71 (CTG), 10/329 (Arrhythmia) and 5/97 (Diabetes), paired with BCE contrasts including +24.163% (Arrhythmia) and +0.967% (Diabetes). No trend line, correlation or uncertainty for counts is shown. These counts describe retained-term sparsity alongside predictive loss; they do not establish runtime, memory or file-size reduction, clinician usability or biologically meaningful feature selection.
"""


def build(root, inputs, out):
    for rel in INPUTS:
        if rel not in inputs:
            raise KeyError(rel)
    target = Path(out) / "figures"
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    rec = Recorder()
    written = []
    notes = []
    v3_records = []
    operation_figure(target, rec, written)
    comparison_figure(inputs, target, rec, written, v3_records)
    arrhythmia_figure(inputs, target, rec, written, v3_records)
    context_figure(inputs, target, rec, written, notes)
    sparsity_figure(inputs, target, rec, written, notes)
    comparison = compare_v3(inputs, v3_records, notes)
    (target / "v3_figure_map_comparison.json").write_bytes((json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    written.append("v3_figure_map_comparison.json")
    (target / "captions.md").write_bytes(CAPTIONS.encode("utf-8"))
    written.append("captions.md")
    input_hashes = {rel: sha256_bytes(Path(inputs[rel]).read_bytes()) for rel in INPUTS}
    receipt = {
        "module": "scripts/release_v12/figures.py",
        "inputs_sha256": input_hashes,
        "figures": ["operation", "comparison", "arrhythmia", "s1_context_contributions", "s2_sparsity_loss"],
        "formats": ["pdf", "svg", "png@300dpi"],
        "points_rows": {stem: len(entries) for stem, entries in sorted(rec.points.items())},
        "matplotlib": matplotlib.__version__,
        "operations": {"fits": 0, "optimizer_calls": 0, "inference": 0, "model_loads": 0, "evaluation_row_reads": 0, "resampling": 0},
        "notes": notes,
    }
    (target / "figures_receipt.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    written.append("figures_receipt.json")
    source_map = []
    for stem in sorted(rec.points):
        for entry in rec.points[stem]:
            item = {k: entry[k] for k in ("item", "source_path", "source_key", "source_column", "source_value", "displayed_value", "transformation")}
            item["output"] = "figures/" + stem + "_points.csv"
            source_map.append(item)
    return {"outputs": sorted("figures/" + name for name in written), "source_map": source_map, "notes": notes}
