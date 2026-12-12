#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
T = REPO / "artifacts/smart_capacity_alignment/v3/tables"


def md(df, floatfmt=".5f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main(section="all"):
    o = pd.read_csv(T / "overall_metrics.csv")
    cal = o[o.view == "calibrated"].pivot(index="arm", columns="metric", values="value")[["pauc", "ap", "auroc", "bce", "brier"]]
    rng = o[(o.view == "calibrated") & (o.metric == "pauc")].set_index("arm")[["repeat_min", "repeat_max"]]
    cal = cal.join(rng).sort_values("pauc", ascending=False).reset_index()
    print("## Calibrated overall metrics\n")
    print(md(cal))
    raw = o[(o.view == "raw")].pivot(index="arm", columns="metric", values="value")[["pauc", "ap", "bce", "brier"]]
    print("\n## Raw overall metrics\n")
    print(md(raw.sort_values("pauc", ascending=False).reset_index()))
    c = pd.read_csv(T / "overall_contrasts.csv")
    for metric in ("pauc", "ap", "bce"):
        sub = c[(c.view == "calibrated") & (c.metric == metric)][["a", "b", "difference", "repeat_min", "repeat_max",
                                                                  "repeats_favoring_a", "comparison"]]
        print(f"\n## Contrasts, calibrated {metric} (a - b; {'lower' if metric == 'bce' else 'higher'} is better)\n")
        print(md(sub.reset_index(drop=True)))
    for name in ("adaptive_capacity_counts.csv", "candidate_selection_counts.csv", "calibration_summary.csv",
                 "complexity_summary.csv", "stopping_summary.csv"):
        if (T / name).exists():
            print(f"\n## {name}\n")
            print(md(pd.read_csv(T / name)))
    for name in ("rank_probes.csv",):
        p = T / "diagnostics" / name
        if p.exists():
            print(f"\n## {name}\n")
            print(md(pd.read_csv(p)))


if __name__ == "__main__":
    main(*sys.argv[1:])
