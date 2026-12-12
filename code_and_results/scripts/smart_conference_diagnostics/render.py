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
DEFAULT_SRC = REPO / "docs/results/smart_conference_failure_diagnosis_2026-12-01"
DEFAULT_OUT = REPO / "docs/results/smart_prototype_repair_2026-12-01/figures"
ALLOW = ("fixed_alpha_summary.csv", "conservative_contexts.csv", "conservative_summary.csv")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LANES = ("full", "half")
VIEWS = ("raw", "calibrated")
LANE_LABEL = {"full": "Full training", "half": "Half training"}
VIEW_TITLE = {"raw": "Raw (uncalibrated) profiles", "calibrated": "Profile-specific calibrated profiles"}
COLOR = {"full": "#2a78d6", "half": "#eb6834"}
MARK = {"full": "o", "half": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SCALE = 1e3
TOL = 1e-12


class SourceError(RuntimeError):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def authenticate(src: Path) -> dict:
    rec = json.loads((src / "package_receipt.json").read_text())
    by = {f["path"]: f for f in rec["files"]}
    out = {"package_receipt.json": {"sha256": sha(src / "package_receipt.json"),
                                    "bytes": (src / "package_receipt.json").stat().st_size,
                                    "status": rec.get("status")}}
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
    if len(q) != 1:
        raise SourceError(f"{rel}: {len(q)} rows for {key}")
    return q.iloc[0]


def fig_a_inputs(src):
    rel = "fixed_alpha_summary.csv"
    df = pd.read_csv(src / rel)
    exp = {(la, a, v, m) for la in LANES for a in ALPHAS for v in VIEWS for m in ("ap", "auroc", "bce", "brier", "pauc")}
    got = set(zip(df.lane, df.alpha, df.view, df.metric))
    if got != exp or len(df) != len(exp):
        raise SourceError(f"{rel}: unexpected key set ({len(df)} rows; missing {sorted(exp - got)[:3]}, "
                          f"extra {sorted(got - exp)[:3]})")
    rows = []
    for la in LANES:
        for v in VIEWS:
            base = one(df, rel, {"lane": la, "alpha": 1.0, "view": v, "metric": "bce"})
            if base["delta"] != 0.0 or base["value"] != base["baseline_value"]:
                raise SourceError(f"{rel}: alpha 1 row is not the reference for {la}/{v}")
            for a in ALPHAS:
                r = one(df, rel, {"lane": la, "alpha": a, "view": v, "metric": "bce"})
                if r["baseline_value"] != base["value"]:
                    raise SourceError(f"{rel}: baseline_value differs from the alpha 1 value for {la}/{v}/{a}")
                rows.append({"figure": "A", "source": rel, "key": f"lane={la},alpha={a},view={v},metric=bce",
                             "lane": la, "view": v, "alpha": a, "value": float(r["value"]),
                             "baseline_value_alpha1": float(r["baseline_value"]), "delta": float(r["delta"]),
                             "display_y": float(r["delta"]) * SCALE, "display_unit": "delta BCE x 1e-3"})
    return rows


def fig_b_inputs(src):
    rel, rels = "conservative_contexts.csv", "conservative_summary.csv"
    df = pd.read_csv(src / rel)
    sm = pd.read_csv(src / rels)
    if len(df) != 45 or df.context.duplicated().any() or sorted(df.lane.unique()) != list(LANES):
        raise SourceError(f"{rel}: expected 45 unique full/half contexts")
    if (df.lane == "full").sum() != 15 or (df.lane == "half").sum() != 30:
        raise SourceError(f"{rel}: expected 15 full and 30 half contexts")
    rows = []
    for _, r in df.iterrows():
        gap, allow = float(r.global_training_gap), float(r.s_best)
        ratio = r.allowance_to_positive_gap
        pos = gap > TOL
        if pos != (not pd.isna(ratio)):
            raise SourceError(f"{rel}: ratio availability disagrees with gap sign for {r.context}")
        if pos and not math.isclose(float(ratio), allow / gap, rel_tol=1e-12):
            raise SourceError(f"{rel}: stored ratio != s_best/gap for {r.context}")
        rows.append({"figure": "B", "source": rel, "key": f"context={r.context}", "lane": r.lane,
                     "context": r.context, "global_training_gap": gap, "s_best_allowance": allow,
                     "allowance_minus_gap": float(r.allowance_minus_gap),
                     "baseline_eligible": bool(r.baseline_eligible_reconstructed),
                     "RAW_ADAPT_alpha": float(r.RAW_ADAPT_alpha),
                     "RAW_1SE_BASELINE_alpha": float(r.RAW_1SE_BASELINE_alpha),
                     "allowance_to_positive_gap": None if pd.isna(ratio) else float(ratio),
                     "zero_gap": not pos,
                     "display_x_panel_a": gap * SCALE, "display_y_panel_a": allow * SCALE})
    med = {}
    for la in LANES:
        s = one(sm, rels, {"lane": la})
        sub = [x for x in rows if x["lane"] == la]
        pos = [x["allowance_to_positive_gap"] for x in sub if x["allowance_to_positive_gap"] is not None]
        checks = {"contexts": len(sub), "baseline_eligible": sum(x["baseline_eligible"] for x in sub),
                  "positive_gap_contexts": len(pos)}
        for k, v in checks.items():
            if int(s[k]) != v:
                raise SourceError(f"{rels}: {k} for {la} is {s[k]}, contexts table gives {v}")

        if not math.isclose(float(pd.Series(pos).median()), float(s.median_allowance_to_positive_gap), rel_tol=1e-12):
            raise SourceError(f"{rels}: stored median ratio for {la} disagrees with the contexts table")
        med[la] = {"source": rels, "key": f"lane={la}", "contexts": int(s.contexts),
                   "baseline_eligible": int(s.baseline_eligible), "positive_gap_contexts": int(s.positive_gap_contexts),
                   "zero_gap_contexts": int(s.contexts) - int(s.positive_gap_contexts),
                   "median_allowance_to_positive_gap": float(s.median_allowance_to_positive_gap),
                   "median_training_gap": float(s.median_training_gap), "median_allowance": float(s.median_allowance)}

    for la in LANES:
        pos = sorted([x for x in rows if x["lane"] == la and not x["zero_gap"]],
                     key=lambda x: x["allowance_to_positive_gap"])
        for i, x in enumerate(pos):
            x["display_strip_offset_panel_b"] = (-0.13, 0.0, 0.13)[i % 3]
    return rows, med


def style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
                         "svg.hashsalt": "smart-conference-diagnostics", "svg.fonttype": "none"})


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.svg", metadata={"Date": None, "Creator": None})
    fig.savefig(out / f"{stem}.png", dpi=220, metadata={"Software": None})


def render_a(rows, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, v in zip(axes, VIEWS):
        ax.axhline(0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for la in LANES:
            pts = sorted([r for r in rows if r["lane"] == la and r["view"] == v], key=lambda r: r["alpha"])
            ax.plot([r["alpha"] for r in pts], [r["display_y"] for r in pts], color=COLOR[la], lw=2,
                    marker=MARK[la], ms=6.5, mec="white", mew=1.0, label=LANE_LABEL[la], zorder=3)
        ax.set_title(VIEW_TITLE[v], fontsize=9.5, color=INK, loc="left")
        ax.set_xticks(ALPHAS)
        ax.set_xticklabels(["0\n(no pairs)", "0.25", "0.5", "0.75", "1\n(reference)"])
        ax.set_xlim(-0.06, 1.06)
        ax.set_xlabel("Fixed interaction-attenuation factor α", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Evaluation BCE minus α = 1 BCE (×10⁻³)\nbelow 0 = lower loss than α = 1", color=INK)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.text(0.01, 0.005, "Post-result descriptive lane means of saved v6 fixed-α profiles (half contexts → fold → "
             "repeat → lane). Not estimates of a newly selected\nmethod. All five α values shown; the source table "
             "contains no uncertainty bands, so none are drawn. Contexts are dependent.",
             fontsize=7, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, out, "figA_fixed_alpha_bce")
    plt.close(fig)


def render_b(rows, med, out, plt):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.05, 1]})
    xlim = max(r["display_x_panel_a"] for r in rows) * 1.12
    ylim = max(r["display_y_panel_a"] for r in rows) * 1.06
    a1.plot([0, xlim], [0, xlim], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    a1.text(xlim * 0.98, xlim * 0.60, "allowance = gap", ha="right", va="top", fontsize=7.5,
            color=INK2)
    a1.text(xlim * 0.40, ylim * 0.985, "above the line: α = 1 within\nallowance, so the conservative\nrule keeps α = 1",
            fontsize=7.5, color=INK2, va="top")
    for la in LANES:
        for zero in (False, True):
            pts = [r for r in rows if r["lane"] == la and r["zero_gap"] == zero]
            a1.scatter([r["display_x_panel_a"] for r in pts], [r["display_y_panel_a"] for r in pts], s=30,
                       marker=MARK[la], facecolors="white" if zero else COLOR[la], edgecolors=COLOR[la], lw=1.3,
                       zorder=3, label=f"{LANE_LABEL[la]} ({'zero gap' if zero else 'positive gap'})")
    inel = [r for r in rows if not r["baseline_eligible"]]
    for r in inel:
        a1.annotate("not eligible:\n" + r["context"], (r["display_x_panel_a"], r["display_y_panel_a"]),
                    xytext=(14, 12), textcoords="offset points", fontsize=7, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    a1.set_xlim(-xlim * 0.04, xlim)
    a1.set_ylim(0, ylim)
    a1.set_xlabel("Training gap: mean BCE(α = 1) − best mean BCE (×10⁻³)", color=INK)
    a1.set_ylabel("One-SE allowance s_best (×10⁻³)", color=INK)
    a1.set_title("a  Gap versus allowance, all 45 contexts", fontsize=9.5, loc="left", color=INK)
    handles, labels = a1.get_legend_handles_labels()
    yl = {"full": 1.0, "half": 0.0}
    a2.axvline(1.0, color=INK2, lw=0.9, ls=(0, (4, 3)))
    a2.text(1.05, -0.5, "ratio = 1", fontsize=7.5, color=INK2)
    for la in LANES:
        pts = [r for r in rows if r["lane"] == la and not r["zero_gap"]]
        a2.scatter([r["allowance_to_positive_gap"] for r in pts],
                   [yl[la] + r["display_strip_offset_panel_b"] for r in pts], s=30, marker=MARK[la],
                   color=COLOR[la], edgecolors="white", lw=0.8, zorder=3)
        m = med[la]["median_allowance_to_positive_gap"]
        a2.plot([m, m], [yl[la] - 0.25, yl[la] + 0.25], color=INK, lw=2, zorder=4)
        a2.text(m, yl[la] + 0.3, f"median {m:.2f}", ha="center", fontsize=7.5, color=INK)
    a2.legend(handles, labels, frameon=False, fontsize=6.6, loc="upper right")
    a2.set_xscale("log")
    a2.set_yticks([1.0, 0.0])
    a2.set_yticklabels([f"Full\n{med['full']['positive_gap_contexts']} of {med['full']['contexts']}",
                        f"Half\n{med['half']['positive_gap_contexts']} of {med['half']['contexts']}"])
    a2.set_ylim(-0.6, 2.35)
    a2.set_xlabel("Allowance / positive training gap (log scale)", color=INK)
    a2.set_title("b  Ratio where the gap is strictly positive", fontsize=9.5, loc="left", color=INK)
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    zf, zh = med["full"]["zero_gap_contexts"], med["half"]["zero_gap_contexts"]
    fig.text(0.01, 0.005, "s_best = SD (ddof 1)/√3 of the training-best profile's three absolute meta-fold BCE "
             "values, not of paired\ncandidate-minus-(α = 1) differences. Zero-gap contexts (full "
             f"{zf}, half {zh}; training-best is α = 1) are hollow in a and\nhave no finite ratio, so they are "
             "omitted from b. Vertical strip offsets in b are display only.",
             fontsize=7, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, out, "figB_conservative_allowance")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / "artifacts/smart_prototype_repair/2026-12-01/mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    args.out.mkdir(parents=True, exist_ok=True)
    auth = authenticate(args.src)
    a_rows = fig_a_inputs(args.src)
    b_rows, med = fig_b_inputs(args.src)
    render_a(a_rows, args.out, plt)
    render_b(b_rows, med, args.out, plt)
    pd.DataFrame(a_rows + b_rows).to_csv(args.out / "plot_inputs.csv", index=False)
    smap = {"label": "Presentation only: stored values copied from approved aggregate tables; display scaling x1e3",
            "source_root": str(args.src.relative_to(REPO)) if args.src.is_relative_to(REPO) else str(args.src),
            "authenticated_sources": auth, "renderer": "scripts/smart_conference_diagnostics/render.py",
            "renderer_sha256": sha(Path(__file__)),
            "figures": {
                "figA_fixed_alpha_bce": {"source": "fixed_alpha_summary.csv", "metric": "bce", "views": list(VIEWS),
                                          "lanes": list(LANES), "alphas": list(ALPHAS), "y": "delta (value - alpha1 value)",
                                          "rows": [{k: r[k] for k in ("key", "value", "baseline_value_alpha1", "delta",
                                                                      "display_y")} for r in a_rows]},
                "figB_conservative_allowance": {"sources": ["conservative_contexts.csv", "conservative_summary.csv"],
                                                "panel_a": "x global_training_gap, y s_best (both x1e3)",
                                                "panel_b": "allowance_to_positive_gap (stored), positive gaps only",
                                                "lane_summary": med,
                                                "rows": [{k: r.get(k) for k in ("key", "global_training_gap",
                                                                                 "s_best_allowance", "baseline_eligible",
                                                                                 "allowance_to_positive_gap", "zero_gap",
                                                                                 "display_x_panel_a", "display_y_panel_a",
                                                                                 "display_strip_offset_panel_b")}
                                                         for r in b_rows]}},
            "outputs": {p.name: sha(p) for p in sorted(args.out.glob("fig*.*"))}}
    (args.out / "source_map.json").write_text(json.dumps(smap, indent=1) + "\n")
    print(json.dumps({"figA_points": len(a_rows), "figB_contexts": len(b_rows), "outputs": smap["outputs"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
