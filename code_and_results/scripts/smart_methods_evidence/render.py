#!/usr/bin/env python










from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SRC = REPO / "docs/results/smart_recipe_analysis_v6"
DEFAULT_OUT = REPO / "docs/results/smart_methods_evidence_2026-12-01"
ALLOW = ("tables/arm_bands.csv", "tables/contrast_bands.csv", "tables/relative_bce_bands.csv",
         "tables/training_amount_interaction_bands.csv")
METRICS = ("bce", "brier", "ap", "auroc", "pauc")
METRIC_LABEL = {"bce": "BCE", "brier": "Brier", "ap": "AP", "auroc": "AUROC", "pauc": "pAUC*"}
PAUC_NOTE = "*pAUC = McClish-standardized partial AUROC over FPR ≤ 0.10."
LOWER_BETTER = {"bce", "brier"}
ARM_ORDER = ("GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE", "ADD_F", "HGB4_F")
FAMILIES = ("full", "half")
CANDIDATES = ("RAW_ADAPT", "RAW_1SE_BASELINE")
BAND_NOTE = ("Pointwise 2.5th–97.5th percentile fixed-prediction group-reweighting bands; "
             "not population confidence intervals.")
STORED_LABEL = ("Pointwise 2.5th–97.5th percentile group-reweighting band; not a population confidence interval")
COLOR = {"full": "#2a78d6", "half": "#eb6834"}
MARK = {"RAW_ADAPT": "o", "RAW_1SE_BASELINE": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


class SourceError(RuntimeError):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def authenticate(src: Path) -> dict:
    rec = json.loads((src / "package_receipt.json").read_text())
    by = {f["path"]: f for f in rec["files"]}
    out = {}
    for rel in ALLOW:
        p = src / rel
        if rel not in by:
            raise SourceError(f"{rel}: not listed in package_receipt.json")
        h, b = sha(p), p.stat().st_size
        if h != by[rel]["sha256"] or b != by[rel]["bytes"]:
            raise SourceError(f"{rel}: sha256/bytes {h}/{b} differ from receipt {by[rel]['sha256']}/{by[rel]['bytes']}")
        out[rel] = {"sha256": h, "bytes": b}
    return out


def one(df, rel, key: dict):
    q = df
    for k, v in key.items():
        if k not in df.columns:
            raise SourceError(f"{rel}: missing column {k}")
        q = q[q[k] == v]
    if len(q) == 0:
        raise SourceError(f"{rel}: no row for {key}")
    if len(q) > 1:
        raise SourceError(f"{rel}: {len(q)} duplicate rows for {key}")
    r = q.iloc[0]
    if r["band_status"] != "available":
        raise SourceError(f"{rel}: band_status={r['band_status']} for {key}")
    if r["interval_label"] != STORED_LABEL:
        raise SourceError(f"{rel}: unexpected interval label for {key}")
    vals = [float(r["point"]), float(r["band_lower"]), float(r["band_upper"])]
    if not all(math.isfinite(v) for v in vals):
        raise SourceError(f"{rel}: nonfinite value for {key}")
    if not vals[1] <= vals[0] <= vals[2]:
        raise SourceError(f"{rel}: band endpoints not ordered around point for {key}")
    return r


def record(rel, srcs, key, r, transform="none", factor=1.0):
    orig = {k: float(r[k]) for k in ("point", "band_lower", "band_upper")}
    return {"source_path": f"docs/results/smart_recipe_analysis_v6/{rel}", "source_sha256": srcs[rel]["sha256"],
            "selection_key": key, "source_fields": ["point", "band_lower", "band_upper"], "original_values": orig,
            "display_values": {k: v * factor for k, v in orig.items()}, "display_transformation": transform,
            "interval_label": r["interval_label"]}


def check_tables(src):
    dfs = {rel: pd.read_csv(src / rel) for rel in ALLOW}
    req = {"tables/arm_bands.csv": {"family", "arm", "view", "metric", "point", "band_lower", "band_upper",
                                    "band_status", "interval_label"},
           "tables/contrast_bands.csv": {"family", "candidate", "comparator", "view", "metric", "point", "band_lower",
                                         "band_upper", "band_status", "interval_label"},
           "tables/relative_bce_bands.csv": {"family", "candidate", "comparator", "view", "metric", "definition",
                                             "unit", "point", "band_lower", "band_upper", "band_status"},
           "tables/training_amount_interaction_bands.csv": {"candidate", "comparator", "view", "metric", "definition",
                                                            "point", "band_lower", "band_upper", "band_status"}}
    for rel, cols in req.items():
        miss = cols - set(dfs[rel].columns)
        if miss:
            raise SourceError(f"{rel}: missing columns {sorted(miss)}")
    return dfs


def setup_mpl():
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / "artifacts/smart_methods_evidence/2026-12-01/mplcache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "smart-methods-evidence", "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})
    return plt


def forest(ax, rows, xlabel, favorable):

    n = len(rows)
    for i, (lab, p, lo, hi, col, mk) in enumerate(rows):
        y = n - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([p], [y], marker=mk, ms=8, color=col, mec="#fcfcfb", mew=1.5, zorder=3, ls="none")
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylim(-0.7, n - 0.3)
    lo = min(r[2] for r in rows)
    hi = max(r[3] for r in rows)
    span = max(hi - lo, 1e-6)
    ax.set_xlim(min(lo, 0) - 0.08 * span, max(hi, 0) + 0.08 * span)
    ax.text(0.98 if favorable == "right" else 0.02, 0.985, ("favorable →" if favorable == "right" else "← favorable"),
            transform=ax.transAxes, ha="right" if favorable == "right" else "left", va="top", color=INK2,
            fontsize=8, bbox={"facecolor": "#fcfcfb", "edgecolor": "none", "pad": 1.0})
    ax.set_ylim(-0.7, n + 0.2)


def legend(fig, extra_note):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR["full"], lw=2, marker="o", label="full training"),
         Line2D([], [], color=COLOR["half"], lw=2, marker="o", label="half training (h0/h1 metric mean)"),
         Line2D([], [], color=INK2, lw=0, marker="o", label="RAW_ADAPT (circle)"),
         Line2D([], [], color=INK2, lw=0, marker="s", label="RAW_1SE_BASELINE (square)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045), fontsize=8)
    fig.text(0.5, 0.008, extra_note + " " + BAND_NOTE, ha="center", va="bottom", fontsize=7.5, color=INK2, wrap=True)


def fig1(plt, dfs, srcs, out):
    rel_c, rel_r = "tables/contrast_bands.csv", "tables/relative_bce_bands.csv"
    rows_a, rows_b, maps = [], [], []
    for cand in CANDIDATES:
        for fam in FAMILIES:
            k = {"family": fam, "candidate": cand, "comparator": "GLOBAL", "view": "calibrated", "metric": "bce"}
            r = one(dfs[rel_c], rel_c, k)
            rows_a.append((f"{cand} · {fam}", r.point, r.band_lower, r.band_upper, COLOR[fam], MARK[cand]))
            maps.append({"figure": "fig1", "panel": "A", **record(rel_c, srcs, k, r)})
            k2 = {"family": fam, "candidate": cand, "comparator": "GLOBAL", "view": "calibrated",
                  "metric": "relative_bce_reduction", "definition": "(GLOBAL-candidate)/GLOBAL"}
            r2 = one(dfs[rel_r], rel_r, k2)
            if r2["unit"] != "fraction":
                raise SourceError(f"{rel_r}: unit {r2['unit']} != fraction for {k2}")
            rows_b.append((f"{cand} · {fam}", 100 * r2.point, 100 * r2.band_lower, 100 * r2.band_upper, COLOR[fam],
                           MARK[cand]))
            maps.append({"figure": "fig1", "panel": "B", **record(rel_r, srcs, k2, r2, "fraction × 100 (percent)",
                                                                  100.0)})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    forest(ax[0], rows_a, "Calibrated BCE difference (candidate − GLOBAL)\nlower is favorable", "left")
    ax[0].set_title("A. BCE difference vs GLOBAL", loc="left", fontsize=10, color=INK, pad=8)
    forest(ax[1], rows_b, "Relative BCE reduction (%)\n100·(GLOBAL − cand.)/GLOBAL; positive favorable",
           "right")
    ax[1].set_title("B. Relative BCE reduction vs GLOBAL", loc="left", fontsize=10, color=INK, pad=8)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.88, bottom=0.36, wspace=0.6)
    legend(fig, "Exact zero for RAW_1SE_BASELINE·full is an alias of GLOBAL (plotted, not jittered).")
    return save(fig, out, "fig1_bce_vs_global"), maps


def fig2(plt, dfs, srcs, out):
    rel = "tables/contrast_bands.csv"
    fig, axes = plt.subplots(1, 5, figsize=(14, 4.4))
    maps = []
    for ax, m in zip(axes, METRICS):
        rows = []
        for cand in CANDIDATES:
            for fam in FAMILIES:
                k = {"family": fam, "candidate": cand, "comparator": "HGB4_F", "view": "calibrated", "metric": m}
                r = one(dfs[rel], rel, k)
                rows.append((f"{cand} · {fam}", r.point, r.band_lower, r.band_upper, COLOR[fam], MARK[cand]))
                maps.append({"figure": "fig2", "facet": m, **record(rel, srcs, k, r)})
        forest(ax, rows, "candidate − HGB4_F", "left" if m in LOWER_BETTER else "right")
        ax.set_title(METRIC_LABEL[m], loc="left", fontsize=10, color=INK, pad=8)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    if len(maps) != 20:
        raise SourceError(f"fig2 expected 20 rows, got {len(maps)}")
    fig.suptitle("Calibrated contrasts vs HGB4_F (separate facets; scales not comparable across metrics). " + PAUC_NOTE, x=0.01,
                 ha="left", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.34, wspace=0.35)
    legend(fig, "HGB4_F is a historical tuned control, not a matched-recipe comparator.")
    return save(fig, out, "fig2_contrasts_vs_hgb4"), maps


def fig3(plt, dfs, srcs, out):
    rel = "tables/training_amount_interaction_bands.csv"
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
    maps = []
    from matplotlib.lines import Line2D
    for ax, m in zip(axes, METRICS):
        rows = []
        for cand in CANDIDATES:
            k = {"candidate": cand, "comparator": "GLOBAL", "view": "calibrated", "metric": m,
                 "definition": "(half candidate-half GLOBAL)-(full candidate-full GLOBAL)"}
            r = one(dfs[rel], rel, k)
            rows.append((cand, r.point, r.band_lower, r.band_upper, INK2, MARK[cand]))
            maps.append({"figure": "fig3", "facet": m, **record(rel, srcs, k, r)})
        loss = m in LOWER_BETTER
        forest(ax, rows, "(half − full) of\n(candidate − GLOBAL)", "left" if loss else "right")
        ax.texts[-1].set_text("half relatively favorable →" if not loss else "← half relatively favorable")
        ax.set_title(METRIC_LABEL[m], loc="left", fontsize=10, color=INK, pad=8)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    if len(maps) != 10:
        raise SourceError(f"fig3 expected 10 rows, got {len(maps)}")
    fig.suptitle("Paired contrast between tested training settings: half-training minus full-training effect vs GLOBAL. " + PAUC_NOTE,
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.80, bottom=0.36, wspace=0.35)
    fig.text(0.5, 0.008, "Not a causal effect of training-set size; subsets, effective seeds and bags also differ. "
             + BAND_NOTE, ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.legend(handles=[Line2D([], [], color=INK2, lw=0, marker="o", label="RAW_ADAPT"),
                        Line2D([], [], color=INK2, lw=0, marker="s", label="RAW_1SE_BASELINE")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.05), fontsize=8)
    return save(fig, out, "fig3_training_setting_contrast"), maps


def save(fig, out, name):
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.svg", metadata={"Date": None})
    fig.savefig(d / f"{name}.png", dpi=160, metadata={"Software": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [f"figures/{name}.svg", f"figures/{name}.png"]


def table(dfs, srcs, out):
    rel = "tables/arm_bands.csv"
    rows, md, maps = [], [], []
    for fam in FAMILIES:
        for arm in ARM_ORDER:
            row = {"family": fam, "arm": arm, "view": "calibrated"}
            cells = []
            for m in METRICS:
                k = {"family": fam, "arm": arm, "view": "calibrated", "metric": m}
                r = one(dfs[rel], rel, k)
                row.update({f"{m}_point": float(r.point), f"{m}_band_lower": float(r.band_lower),
                            f"{m}_band_upper": float(r.band_upper)})
                cells.append(f"{r.point:.4f} [{r.band_lower:.4f}, {r.band_upper:.4f}]")
                maps.append({"table": "calibrated_results", "row": f"{fam}/{arm}", "column": m,
                             **record(rel, srcs, k, r, "none (Markdown rounds to 4 decimals; CSV full precision)")})
            row["interval_label"] = BAND_NOTE
            rows.append(row)
            md.append(f"| {fam} | {arm} | " + " | ".join(cells) + " |")
    if len(maps) != 60 or len(rows) != 12:
        raise SourceError(f"table expected 60 inputs / 12 rows, got {len(maps)} / {len(rows)}")
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "calibrated_results.csv", index=False, float_format="%.17g")
    head = ("# Calibrated results (complete declared scope: 2 families × 6 arms × 5 metrics)\n\n"
            "Each cell: approved point [descriptive band lower, upper], copied from "
            "`docs/results/smart_recipe_analysis_v6/tables/arm_bands.csv` (view=calibrated); rounded to 4 decimals "
            "for display only — full precision in `calibrated_results.csv`. Lower BCE/Brier and higher AP/AUROC/pAUC "
            "are favorable. Row order is declared in the renderer, not sorted by performance. Half rows are the mean "
            "of the two half-model metric values per fold, then equal fold and repeat means.\n\n"
            f"Bands: {BAND_NOTE}\n\nScope: this display subset does not replace the approved package; raw-view "
            "results, contrasts, policies, selector details and stability tables remain in "
            "`docs/results/smart_recipe_analysis_v6/tables/`.\n\n"
            "| family | arm | BCE | Brier | AP | AUROC | pAUC |\n|---|---|---|---|---|---|---|\n")
    (d / "calibrated_results.md").write_text(head + "\n".join(md) + "\n")
    return ["tables/calibrated_results.csv", "tables/calibrated_results.md"], maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    pre = authenticate(src)
    dfs = check_tables(src)
    plt = setup_mpl()
    fmap, outputs = [], []
    for fn in (fig1, fig2, fig3):
        files, maps = fn(plt, dfs, pre, out)
        outputs += files
        fmap += maps
    tfiles, tmap = table(dfs, pre, out)
    outputs += tfiles
    post = authenticate(src)
    if pre != post:
        raise SourceError("protected input changed during rendering")
    script_sha = sha(Path(__file__))
    for name, maps, files in (("figures/source_map.json", fmap, [o for o in outputs if o.startswith("figures/")]),
                              ("tables/source_map.json", tmap, tfiles)):
        (out / name).write_text(json.dumps({"renderer": "scripts/smart_methods_evidence/render.py",
                                            "renderer_sha256": script_sha, "outputs": files,
                                            "inputs": {f"docs/results/smart_recipe_analysis_v6/{k}": v
                                                       for k, v in pre.items()},
                                            "band_note": BAND_NOTE, "mappings": maps}, indent=1) + "\n")
    print(json.dumps({"figures": 3, "figure_points": len(fmap), "table_rows": 12, "table_cells": len(tmap),
                      "outputs": outputs, "inputs_unchanged": True}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SourceError as e:
        print(f"SOURCE ERROR: {e}", file=sys.stderr)
        sys.exit(2)
