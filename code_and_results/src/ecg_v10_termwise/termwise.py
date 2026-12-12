from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import common as C

RATIO_K = tuple(range(33))
TIE_ABS = 1e-12
KKT_TOL_SYNTHETIC = 1e-6
OPTIONS = {"ftol": 1e-15, "gtol": 1e-11, "maxiter": 20000, "maxcor": 20, "maxls": 50}
LEDGER = C.PRIVATE / "synthetic_start_ledger.jsonl"


class StructuralBlock(RuntimeError):
    pass


class SchemaMismatch(RuntimeError):
    pass


class StartBudgetExceeded(RuntimeError):
    pass


def ratios() -> np.ndarray:
    return np.array([10.0 ** (-k / 8.0) for k in RATIO_K])


def starts_used() -> int:
    if not LEDGER.exists():
        return 0
    return sum(1 for x in LEDGER.read_text().splitlines() if x.strip())


def take_start(purpose: str):
    if starts_used() >= C.MAX_SYNTHETIC_STARTS:
        raise StartBudgetExceeded("synthetic optimizer start ceiling reached")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", newline="\n") as f:
        f.write(json.dumps({"utc": C.utc(), "pid": os.getpid(), "purpose": purpose}) + "\n")


def mean_nll(eta, y) -> float:
    return float(np.mean(np.logaddexp(0.0, eta) - y * eta))


def objective(b, beta, Z, y, lam) -> float:
    return mean_nll(b + Z @ beta, y) + lam * float(np.sum(beta))


def require_two_classes(y):
    y = np.asarray(y)
    if not set(np.unique(y).tolist()) <= {0, 1}:
        raise StructuralBlock("labels must be binary 0/1")
    if y.min() == y.max():
        raise StructuralBlock("single-class fitting rows")


def constant_columns(Z) -> np.ndarray:
    return np.flatnonzero(np.ptp(Z, axis=0) == 0.0) if Z.shape[0] else np.arange(Z.shape[1])


def lambda_max(Z, y) -> float:
    y = np.asarray(y, dtype=np.float64)
    if Z.shape[1] == 0:
        return 0.0
    Zc = np.ascontiguousarray(Z, dtype=np.float64)
    g = np.mean(Zc * (y - y.mean())[:, None], axis=0)
    return float(max(0.0, g.max()))


def lambda_max_sum_normalized(Z, y) -> float:
    return lambda_max(Z, y) * Z.shape[0]


def kkt(b, beta, Z, y, lam) -> dict:
    r = expit(b + Z @ beta) - y
    gb = float(np.mean(r))
    g = Z.T @ r / len(y) + lam
    act = beta > 0
    stat = float(np.max(np.abs(g[act]))) if act.any() else 0.0
    dual = float(np.max(np.maximum(0.0, -g[~act]))) if (~act).any() else 0.0
    return {"intercept_stationarity": abs(gb), "active_stationarity": stat, "inactive_dual_violation": dual,
            "min_beta": float(beta.min()) if beta.size else 0.0,
            "max_violation": max(abs(gb), stat, dual, max(0.0, -float(beta.min()) if beta.size else 0.0))}


@dataclass
class Head:
    b: float
    beta: np.ndarray
    lam: float
    schema_digest: str
    dropped_constant: list = field(default_factory=list)
    alias: str | None = None
    optimizer: dict = field(default_factory=dict)

    def logit(self, Z, schema_digest: str) -> np.ndarray:
        if schema_digest != self.schema_digest:
            raise SchemaMismatch("term dictionary differs from the head's own parent/clone schema")
        if Z.shape[1] != self.beta.size:
            raise SchemaMismatch("column count differs")
        return self.b + Z @ self.beta


def fit(Z, y, lam, schema_digest: str, purpose: str, force_optimizer: bool = False) -> Head:
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    require_two_classes(y)
    n, p = Z.shape
    const = constant_columns(Z)
    elig = np.setdiff1d(np.arange(p), const)
    pbar = float(y.mean())
    b0 = float(np.log(pbar) - np.log1p(-pbar))
    lmax = lambda_max(Z[:, elig], y)
    beta = np.zeros(p)
    if (lam >= lmax and not force_optimizer) or elig.size == 0:
        return Head(b0, beta, lam, schema_digest, const.tolist(), alias="kkt_intercept_only",
                    optimizer={"starts": 0, "lambda_max": lmax})
    take_start(purpose)
    Ze = np.ascontiguousarray(Z[:, elig])

    def fg(x):
        eta = x[0] + Ze @ x[1:]
        f = float(np.mean(np.logaddexp(0.0, eta) - y * eta)) + lam * float(np.sum(x[1:]))
        r = expit(eta) - y
        return f, np.concatenate([[np.mean(r)], Ze.T @ r / n + lam])

    x0 = np.concatenate([[b0], np.zeros(elig.size)])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0.0, None)] * elig.size,
                   options=OPTIONS)
    beta[elig] = res.x[1:]
    return Head(float(res.x[0]), beta, lam, schema_digest, const.tolist(), alias=None,
                optimizer={"starts": 1, "method": "scipy L-BFGS-B", "options": OPTIONS, "nit": int(res.nit),
                           "success_flag": bool(res.success), "message": str(res.message), "lambda_max": lmax})


def path_lambdas(Z, y, ks) -> np.ndarray:
    const = constant_columns(Z)
    elig = np.setdiff1d(np.arange(Z.shape[1]), const)
    return lambda_max(Z[:, elig], y) * ratios()[list(ks)]


def select_clone_local(folds: list, ks, purpose: str) -> dict:
    ks = sorted(ks)
    table, fitted = [], []
    for f in folds:
        lams = path_lambdas(f["Z_fit"], f["y_fit"], ks)
        heads = [fit(f["Z_fit"], f["y_fit"], lam, f["schema"], purpose) for lam in lams]
        held = [mean_nll(h.logit(f["Z_held"], f["schema"]), f["y_held"]) for h in heads]
        table.append(held)
        fitted.append({"lambdas": lams, "heads": heads})
    nj = np.array([len(f["y_held"]) for f in folds], dtype=np.float64)
    pooled = (nj[:, None] * np.array(table)).sum(axis=0) / nj.sum()
    best = pooled.min()
    sel = min(i for i, v in enumerate(pooled) if v <= best + TIE_ABS)
    return {"pooled": pooled, "selected_position": sel, "selected_k": list(ks)[sel], "fold_fits": fitted}
