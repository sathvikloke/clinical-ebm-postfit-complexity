from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

KKT_MAX = 1e-7
OBJ_START_MAX = 1e-10
OBJ_AGREE = 1e-8
PROB_DEP = 1e-4


class Deadline(Exception):
    pass


def const_columns(Z):
    Z = np.asarray(Z, np.float64)
    if Z.shape[0] == 0:
        return np.ones(Z.shape[1], bool)
    return (Z.max(axis=0) == Z.min(axis=0))


def intercept_start(y):
    m = float(np.sum(y)) / float(len(y))
    return float(np.log(m / (1.0 - m)))


def nll_terms(eta, y):
    out = np.empty_like(eta)
    one = y == 1.0
    out[one] = np.logaddexp(0.0, -eta[one])
    out[~one] = np.logaddexp(0.0, eta[~one])
    return out


def value(b, beta, Z, y, lam):
    return float(np.sum(nll_terms(b + Z @ beta, y)) / len(y) + lam * np.sum(beta))


def grad(b, beta, Z, y, lam):
    r = expit(b + Z @ beta) - y
    n = float(len(y))
    return float(np.sum(r) / n), (Z.T @ r) / n + lam


def certificate(b, beta, Z, y, lam, const):
    finite = bool(np.isfinite(b) and np.all(np.isfinite(beta)))
    if not finite:
        return {"finite": False, "feasible": False, "constants_zero": False, "max_violation": float("inf")}
    gb, g = grad(b, beta, Z, y, lam)
    free = ~const
    bf, gf = beta[free], g[free]
    pos = bf > 0.0
    zer = bf == 0.0
    stat = float(np.max(np.abs(gf[pos]))) if pos.any() else 0.0
    dual = float(np.max(np.maximum(0.0, -gf[zer]))) if zer.any() else 0.0
    feas = bool(np.all(bf >= 0.0))
    cz = bool(np.all(beta[const] == 0.0))
    return {"finite": True, "feasible": feas, "constants_zero": cz, "g_b_abs": abs(gb), "active_stationarity": stat,
            "inactive_dual_violation": dual, "max_violation": max(abs(gb), stat, dual), "n_positive": int(pos.sum()),
            "n_free": int(free.sum()), "n_constant": int(const.sum()),
            "n_positive_le_1e-12": int(((bf > 0) & (bf <= 1e-12)).sum())}


def gates(b, beta, Z, y, lam, const, j_start, j_primary):
    cert = certificate(b, beta, Z, y, lam, const)
    J = value(b, beta, Z, y, lam) if cert["finite"] else float("nan")
    cat = None
    if not cert["finite"] or not np.isfinite(J):
        cat = "NONFINITE"
    elif not cert["feasible"] or not cert["constants_zero"]:
        cat = "INFEASIBLE_COEFFICIENT"
    elif cert["max_violation"] > KKT_MAX:
        cat = "KKT_FAILED"
    elif J > j_start + OBJ_START_MAX:
        cat = "OBJECTIVE_INCREASE"
    elif abs(J - j_primary) > OBJ_AGREE:
        cat = "OBJECTIVE_DISAGREEMENT"
    return {"passes": cat is None, "failure_category": cat, "objective": J, "objective_start": j_start,
            "objective_primary": j_primary, "objective_abs_diff": abs(J - j_primary) if np.isfinite(J) else None,
            "objective_agree": bool(np.isfinite(J) and abs(J - j_primary) <= OBJ_AGREE),
            "primary_optimality_flag": bool(np.isfinite(J) and cert.get("max_violation", 1) <= KKT_MAX
                                            and J < j_primary - OBJ_AGREE),
            "certificate": cert}


def options(cfg, attempt, nfree):
    o = dict(cfg["options"])
    o["maxfun"] = int(cfg["maxfun_by_attempt"][str(attempt)])
    o["scale"] = np.ones(nfree + 1)
    o["offset"] = np.zeros(nfree + 1)
    return o


def solve(Z, y, lam, const, x_start, cfg, attempt, stop_at, on_eval=None):
    free = ~const
    Zf = np.ascontiguousarray(Z[:, free])
    n = float(len(y))
    one = y == 1.0
    state = {"nfev": 0, "last": None, "ncb": 0}

    def fg(x):
        if time.time() >= stop_at:
            raise Deadline()
        state["nfev"] += 1
        eta = x[0] + Zf @ x[1:]
        lo = np.empty_like(eta)
        lo[one] = np.logaddexp(0.0, -eta[one])
        lo[~one] = np.logaddexp(0.0, eta[~one])
        f = float(np.sum(lo) / n + lam * np.sum(x[1:]))
        r = expit(eta) - y
        g = np.empty_like(x)
        g[0] = np.sum(r) / n
        g[1:] = (Zf.T @ r) / n + lam
        return f, g

    def cb(xk):
        state["ncb"] += 1
        if np.all(np.isfinite(xk)) and np.all(xk[1:] >= 0.0):
            state["last"] = np.array(xk, np.float64, copy=True)
        if time.time() >= stop_at:
            raise Deadline()

    x0 = np.asarray(x_start, np.float64)
    bounds = [(None, None)] + [(0.0, None)] * int(free.sum())
    opts = options(cfg, attempt, int(free.sum()))
    t0 = time.perf_counter()
    interrupted = False
    try:
        res = minimize(fg, x0, jac=True, method="TNC", bounds=bounds, callback=cb, options=opts)
        x = np.asarray(res.x, np.float64)
        info = {"status": int(res.status), "message": str(res.message), "success_flag": bool(res.success),
                "nit": int(res.nit), "nfev": int(res.nfev)}
    except Deadline:
        interrupted = True
        x = state["last"] if state["last"] is not None else x0.copy()
        info = {"status": 99, "message": "interrupted at amendment scientific deadline", "success_flag": False,
                "nit": state["ncb"], "nfev": state["nfev"]}
    secs = time.perf_counter() - t0
    q = Z.shape[1]
    beta = np.zeros(q)
    beta[free] = x[1:]
    if np.all(np.isfinite(x)) and np.all(x[1:] >= 0.0):
        cp = x.copy()
    elif state["last"] is not None:
        cp = state["last"]
    else:
        cp = None
    cpb = None
    if cp is not None:
        cpb = np.zeros(q)
        cpb[free] = cp[1:]
        cpb = np.concatenate([[cp[0]], cpb])
    info.update({"callbacks": state["ncb"], "objective_calls": state["nfev"],
                 "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in opts.items()}})
    return float(x[0]), beta, cpb, info, secs, interrupted


def pack(b, beta, const):
    return np.concatenate([[float(b)], np.asarray(beta, np.float64)[~const]])
