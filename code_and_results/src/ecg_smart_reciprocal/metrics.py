
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ("pauc", "ap", "auroc", "bce", "brier")
POLICY_METRICS = ("sensitivity", "observed_specificity", "flagged_fraction")
POLICY_COUNTS = ("TP", "FP", "TN", "FN")
BCE_EPS = 1e-15
PAUC_MAX_FPR = 0.1


def _check(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("label/probability shape mismatch")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0/1")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be finite and within [0, 1]")
    if y.min() == y.max():
        raise ValueError("both classes required for ranking metrics")
    return y.astype(np.int64), p


def bce(y, p, eps: float = BCE_EPS) -> tuple[float, int]:


    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    clipped = int(((p < eps) | (p > 1 - eps)).sum())
    pc = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(y * np.log(pc) + (1 - y) * np.log1p(-pc)))), clipped


def metric_values(y, p, max_fpr: float = PAUC_MAX_FPR) -> dict:
    y, p = _check(y, p)
    loss, clipped = bce(y, p)
    return {"pauc": float(roc_auc_score(y, p, max_fpr=max_fpr)), "ap": float(average_precision_score(y, p)),
            "auroc": float(roc_auc_score(y, p)), "bce": loss, "brier": float(np.mean((p - y) ** 2)),
            "bce_clipped": clipped, "n": int(y.size), "events": int(y.sum())}


def threshold_candidates(y_train, p_train) -> pd.DataFrame:

    y = np.asarray(y_train).astype(np.int64)
    p = np.asarray(p_train, dtype=np.float64)
    cuts = np.unique(p)
    cuts = np.append(cuts, np.nextafter(cuts[-1], np.inf))
    neg = np.sort(p[y == 0])
    pos = np.sort(p[y == 1])
    tn = np.searchsorted(neg, cuts, side="left")
    fn = np.searchsorted(pos, cuts, side="left")
    return pd.DataFrame({"cutoff": cuts, "train_specificity": tn / neg.size,
                         "train_sensitivity": (pos.size - fn) / pos.size,
                         "train_flagged": (neg.size - tn) + (pos.size - fn)})


def design_threshold(y_train, p_train, target: float = 0.9) -> tuple[float, pd.DataFrame, dict]:

    table = threshold_candidates(y_train, p_train)
    ok = table["train_specificity"].to_numpy() >= target
    if not ok.any():
        raise ValueError("no cutoff meets target specificity")
    i = int(np.flatnonzero(ok)[0])
    row = table.iloc[i]
    info = {"cutoff": float(row.cutoff), "candidate_position": i, "n_candidates": int(len(table)),
            "train_specificity": float(row.train_specificity), "train_sensitivity": float(row.train_sensitivity),
            "is_no_positive_sentinel": bool(i == len(table) - 1), "target_training_specificity": target,
            "rule": "lowest observed cutoff with training specificity >= target; positive iff p >= cutoff"}
    return float(row.cutoff), table, info


def apply_policy(y, p, cutoff: float) -> dict:
    y = np.asarray(y).astype(np.int64)
    flag = np.asarray(p, dtype=np.float64) >= cutoff
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    tn = int((~flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    return {"sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "observed_specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "flagged_fraction": float(flag.mean()), "TP": tp, "FP": fp, "TN": tn, "FN": fn}
