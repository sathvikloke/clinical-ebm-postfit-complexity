






from __future__ import annotations

import math

import numpy as np

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TIE = 1e-12
ALLOWED_FIELDS = {"alpha", "meta_fold", "held_bce", "source_hash"}
RULE = ("RAW_ADAPT: min mean of 3 meta-fold BCE, smallest alpha within 1e-12. RAW_1SE_BASELINE: "
        "largest alpha with mean <= mean(a_best) + std(ddof=1, 3 losses of a_best)/sqrt(3) + 1e-12.")


class SelectorError(ValueError):
    pass


def _validate(records, source_hash, stored_means=None):
    if not records:
        raise SelectorError("empty training-control input")
    for r in records:
        extra = set(r) - ALLOWED_FIELDS
        if extra:
            raise SelectorError(f"forbidden fields passed to selector: {sorted(extra)}")
        if r.get("source_hash") != source_hash:
            raise SelectorError("training-control record source hash does not match")
    table = {}
    for r in records:
        a, j, v = float(r["alpha"]), int(r["meta_fold"]), r["held_bce"]
        if a not in ALPHAS:
            raise SelectorError(f"unexpected alpha {a!r}")
        if j not in (0, 1, 2):
            raise SelectorError(f"unexpected meta fold {j}")
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise SelectorError("nonfinite held-meta-fold BCE")
        if (a, j) in table:
            raise SelectorError(f"duplicate fold {(a, j)}")
        table[(a, j)] = float(v)
    if set(table) != {(a, j) for a in ALPHAS for j in range(3)}:
        raise SelectorError("missing alpha/meta-fold entries")
    losses = {a: [table[(a, j)] for j in range(3)] for a in ALPHAS}
    means = {a: float(np.mean(losses[a])) for a in ALPHAS}
    if stored_means is not None:
        for a in ALPHAS:
            if float(stored_means[a]) != means[a]:
                raise SelectorError(f"stored mean for alpha {a} inconsistent with fold losses")
    return losses, means


def select(records, source_hash, stored_means=None) -> dict:
    losses, means = _validate(records, source_hash, stored_means)
    mn = min(means.values())
    tied = sorted(a for a in ALPHAS if means[a] <= mn + TIE)
    a_best = tied[0]
    m_best = means[a_best]
    s_best = float(np.std(losses[a_best], ddof=1) / math.sqrt(3))
    thr = m_best + s_best + TIE
    eligible = sorted(a for a in ALPHAS if means[a] <= thr)
    a_cons = max(eligible)
    if a_cons < a_best or a_best not in eligible:
        raise SelectorError("invariant violated: conservative alpha below adaptive alpha")
    return {"alphas": list(ALPHAS), "fold_losses": {repr(a): losses[a] for a in ALPHAS},
            "means": {repr(a): means[a] for a in ALPHAS}, "minimum_mean": mn, "adapt_tie_set": tied,
            "RAW_ADAPT_alpha": a_best, "m_best": m_best, "s_best": s_best, "threshold": thr,
            "eligible": eligible, "RAW_1SE_BASELINE_alpha": a_cons, "rule": RULE,
            "changed_vs_adapt": bool(a_cons != a_best)}


def records_from_profiles(profiles: dict, key_of_alpha: dict, source_hash: str) -> tuple[list, dict]:

    recs, stored = [], {}
    for a in ALPHAS:
        p = profiles[key_of_alpha[a]]
        for j, v in enumerate(p["meta_fold_bce"]):
            recs.append({"alpha": a, "meta_fold": j, "held_bce": float(v), "source_hash": source_hash})
        stored[a] = float(p["mean_meta_bce"])
    return recs, stored
