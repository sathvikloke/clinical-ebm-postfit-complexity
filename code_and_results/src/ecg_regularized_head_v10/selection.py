from __future__ import annotations

import numpy as np
from scipy.special import expit

from ecg_smart_reciprocal.metrics import bce, design_threshold

from . import common as C


def held_loss(y, logits):
    p = expit(np.asarray(logits, dtype=np.float64))
    loss, clipped = bce(np.asarray(y).astype(np.int64), p, C.BCE_EPS)
    return float(loss), int(clipped), p


def select(fold_losses, lambdas=C.LAMBDAS, atol=C.TIE_ATOL):
    missing = [lam for lam in lambdas if fold_losses.get(lam) is None or any(v is None for v in fold_losses[lam])]
    if missing:
        return {"status": "BLOCKED_INCOMPLETE_GRID", "missing_lambdas": missing, "selected_lambda": None}
    means = {lam: float(np.mean(np.asarray(fold_losses[lam], dtype=np.float64))) for lam in lambdas}
    m = min(means.values())
    ties = [lam for lam in lambdas if means[lam] <= m + atol]
    chosen = max(ties)
    return {"status": "SELECTED", "selected_lambda": chosen, "mean_losses": {repr(k): v for k, v in means.items()},
            "fold_losses": {repr(k): list(fold_losses[k]) for k in lambdas}, "minimum": m, "tie_set": ties,
            "tie_atol": atol, "aggregation": "equal arithmetic mean of three fold mean BCEs",
            "reason": "unique minimum" if len(ties) == 1 else "largest lambda within tie tolerance of minimum"}


def cutoff_record(y, p):
    cut, _, info = design_threshold(np.asarray(y).astype(np.int64), p, 0.9)
    r = repr(float(cut))
    if float(r) != cut:
        raise C.IntegrityError("cutoff representation does not round-trip")
    dec = p >= float(r)
    return {**info, "cutoff_repr": r, "train_positive": int(dec.sum()),
            "train_decisions_digest": C.digest(dec.astype(int).tolist()), "train_probability_digest": C.float_digest(p)}
