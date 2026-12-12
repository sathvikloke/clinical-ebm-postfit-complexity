from __future__ import annotations

import numpy as np
from scipy.special import expit

K = tuple(range(33))
TAU = np.array([10.0 ** (-k / 8.0) for k in K], dtype=np.float64)


class StructuralFailure(RuntimeError):
    pass


def check_labels(y) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise StructuralFailure("labels must be hard binary 0/1")
    y = y.astype(np.float64)
    if y.min() == y.max():
        raise StructuralFailure("SINGLE_CLASS fitting rows")
    return y


def constant_mask(Z) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] == 0:
        return np.ones(Z.shape[1], bool)
    return np.all(Z == Z[0:1, :], axis=0)


def row_losses(eta, y) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    return np.where(y == 1.0, np.logaddexp(0.0, -eta), np.logaddexp(0.0, eta))


def b0_of(y) -> float:
    p = float(np.mean(y))
    return float(np.log(p) - np.log1p(-p))


def lambda_max(Z, y, const) -> float:
    free = ~const
    if not free.any():
        return 0.0
    r = y - float(np.mean(y))
    c = Z[:, free].T @ r / len(y)
    return float(max(0.0, float(np.max(c))))


def objective(b, beta, Z, y, lam) -> float:
    eta = b + Z @ beta
    return float(np.mean(row_losses(eta, y)) + lam * float(np.sum(beta)))


def gradient(b, beta, Z, y, lam):
    r = expit(b + Z @ beta) - y
    return float(np.mean(r)), Z.T @ r / len(y) + lam


def kkt(b, beta, Z, y, lam, const) -> dict:
    gb, g = gradient(b, beta, Z, y, lam)
    free = ~const
    bf, gf = beta[free], g[free]
    act = bf > 0
    stat = float(np.max(np.abs(gf[act]))) if act.any() else 0.0
    dual = float(np.max(np.maximum(0.0, -gf[~act]))) if (~act).any() else 0.0
    feasible = bool((bf >= 0).all()) and bool((beta[const] == 0).all())
    return {"g_b_abs": abs(gb), "active_stationarity": stat, "inactive_dual_violation": dual,
            "max_violation": max(abs(gb), stat, dual), "feasible": feasible, "n_active": int(act.sum()),
            "n_free": int(free.sum()), "n_constant": int(const.sum())}


def fg_factory(Zf, y, lam):
    n = len(y)

    def fg(x):
        eta = x[0] + Zf @ x[1:]
        f = float(np.mean(row_losses(eta, y))) + lam * float(np.sum(x[1:]))
        r = expit(eta) - y
        g = np.empty_like(x)
        g[0] = np.mean(r)
        g[1:] = Zf.T @ r / n + lam
        return f, g
    return fg


def analytic_head(Z, y, lam, const) -> dict:
    q = Z.shape[1]
    return {"b": b0_of(y), "beta": np.zeros(q), "lam": float(lam)}


def held_sum(b, beta, Z, y) -> float:
    return float(np.sum(row_losses(b + Z @ beta, y)))
