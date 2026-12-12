from __future__ import annotations

import numpy as np

TIE_ABS = 1e-12


def select_ratio(held_sums, held_counts) -> dict:
    S = np.asarray(held_sums, dtype=np.float64)
    N = np.asarray(held_counts, dtype=np.float64)
    if S.shape != (3, 33) or N.shape != (3,) or not np.isfinite(S).all():
        raise ValueError("selection requires a finite complete 3x33 held-loss grid")
    pooled = S.sum(axis=0) / N.sum()
    best = float(pooled.min())
    ties = [int(k) for k in range(33) if pooled[k] <= best + TIE_ABS]
    return {"pooled": pooled.tolist(), "minimum": best, "tie_set": ties, "selected_k": min(ties),
            "fold_counts": N.astype(int).tolist(), "fold_sums": S.tolist(),
            "rule": "pooled record-weighted held loss; smallest k within 1e-12 of minimum (largest tau)"}
