








from __future__ import annotations

import math

import numpy as np

from .common import ALPHAS, TIE

ALLOWED_FIELDS = {"grid", "alpha", "held_fold", "loss", "source_digest"}
RULE_TEXT = {"minimum": "smallest alpha with mean of three held-fold losses <= minimum mean + 1e-12",
             "paired_allowance": "a_best = minimum rule; d_j(a)=L(a,j)-L(a_best,j); eligible iff mean(d) <= "
                                 "std(d,ddof=1)/sqrt(3) + 1e-12; largest eligible alpha",
             "absolute_1se": "historical RAW_1SE_BASELINE: mean(a) <= mean(a_best) + std(L(a_best),ddof=1)/sqrt(3)"
                             " + 1e-12; largest eligible alpha (reproduction check only)"}


class SelectorError(ValueError):
    pass


def grid_table(records, grid: str, source_digest: str) -> dict:


    if not records:
        raise SelectorError("empty grid")
    t = {}
    for r in records:
        extra = set(r) - ALLOWED_FIELDS
        if extra:
            raise SelectorError(f"forbidden selector input fields {sorted(extra)}")
        if r.get("grid") != grid:
            raise SelectorError(f"foreign grid record {r.get('grid')!r} != {grid!r}")
        if r.get("source_digest") != source_digest:
            raise SelectorError("grid record source digest mismatch")
        a = r.get("alpha")
        j = r.get("held_fold")
        v = r.get("loss")
        if isinstance(a, bool) or not isinstance(a, (int, float)) or float(a) not in ALPHAS:
            raise SelectorError(f"off-grid alpha {a!r}")
        if isinstance(j, bool) or not isinstance(j, (int, np.integer)) or int(j) not in (0, 1, 2):
            raise SelectorError(f"unexpected held fold {j!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating)) or not math.isfinite(float(v)):
            raise SelectorError("nonfinite or non-numeric loss")
        key = (float(a), int(j))
        if key in t:
            raise SelectorError(f"duplicate alpha/fold cell {key}")
        t[key] = float(v)
    need = {(a, j) for a in ALPHAS for j in range(3)}
    if set(t) != need:
        raise SelectorError(f"missing alpha/fold cells {sorted(need - set(t))}")
    return {a: [t[(a, j)] for j in range(3)] for a in ALPHAS}


def means_of(losses: dict) -> dict:
    return {a: float(np.mean(losses[a])) for a in ALPHAS}


def minimum(losses: dict) -> dict:
    m = means_of(losses)
    mn = min(m.values())
    tied = sorted(a for a in ALPHAS if m[a] <= mn + TIE)
    return {"rule": "minimum", "means": m, "minimum_mean": mn, "tie_set": tied, "selected_alpha": tied[0]}


def paired(losses: dict) -> dict:
    base = minimum(losses)
    ab = base["selected_alpha"]
    cand = {}
    for a in ALPHAS:
        d = [losses[a][j] - losses[ab][j] for j in range(3)]
        md = float(np.mean(d))
        allow = float(np.std(d, ddof=1) / math.sqrt(3))
        cand[a] = {"differences": d, "mean_difference": md, "allowance": allow,
                   "eligible": bool(md <= allow + TIE)}
    elig = sorted(a for a in ALPHAS if cand[a]["eligible"])
    if ab not in elig:
        raise SelectorError("invariant violated: minimum-rule alpha not eligible under paired rule")
    sel = max(elig)
    return {"rule": "paired_allowance", "means": base["means"], "minimum_mean": base["minimum_mean"],
            "tie_set": base["tie_set"], "a_best": ab, "candidates": cand, "eligible": elig, "selected_alpha": sel}


def absolute_1se(losses: dict) -> dict:
    base = minimum(losses)
    ab = base["selected_alpha"]
    m = base["means"]
    s = float(np.std(losses[ab], ddof=1) / math.sqrt(3))
    thr = m[ab] + s + TIE
    elig = sorted(a for a in ALPHAS if m[a] <= thr)
    return {"rule": "absolute_1se", "means": m, "a_best": ab, "s_best": s, "threshold": thr, "eligible": elig,
            "selected_alpha": max(elig)}


RULES = {"minimum": minimum, "paired_allowance": paired, "absolute_1se": absolute_1se}
