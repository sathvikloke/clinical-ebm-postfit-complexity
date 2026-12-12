from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from . import objective as O

LBFGSB = {"ftol": 1e-15, "gtol": 1e-11, "maxcor": 20, "maxls": 50}
SLSQP = {"ftol": 1e-12}
KKT_MAX = 1e-7
OBJ_INCREASE_MAX = 1e-10


def _pack(b, beta, free):
    return np.concatenate([[float(b)], np.asarray(beta, np.float64)[free]])


def _unpack(x, free, q):
    beta = np.zeros(q)
    beta[free] = x[1:]
    return float(x[0]), beta


def accept(b, beta, Z, y, lam, const, j_start) -> dict:
    finite = bool(np.isfinite(b) and np.isfinite(beta).all())
    eta = b + Z @ beta if finite else np.array([np.nan])
    finite = finite and bool(np.isfinite(eta).all())
    J = O.objective(b, beta, Z, y, lam) if finite else float("nan")
    finite = finite and bool(np.isfinite(J))
    k = O.kkt(b, beta, Z, y, lam, const) if finite else None
    cat = None
    if not finite:
        cat = "NONFINITE_OPTIMIZER"
    elif not k["feasible"]:
        cat = "INFEASIBLE_COEFFICIENT"
    elif k["max_violation"] > KKT_MAX:
        cat = "KKT_FAILED"
    elif J > j_start + OBJ_INCREASE_MAX:
        cat = "OBJECTIVE_INCREASE"
    return {"accepted": cat is None, "failure_category": cat, "objective": J, "objective_start": j_start,
            "kkt": k, "finite": finite, "max_abs_eta": float(np.max(np.abs(eta))) if finite else None}


def solve(method, Z, y, lam, const, b_start, beta_start, maxiter, stop_at):
    q = Z.shape[1]
    free = ~const
    Zf = np.ascontiguousarray(Z[:, free])
    fg = O.fg_factory(Zf, y, lam)
    x0 = _pack(b_start, beta_start, free)
    j_start = O.objective(b_start, beta_start, Z, y, lam)
    last = {"x": x0.copy(), "n": 0}
    bounds = [(None, None)] + [(0.0, None)] * int(free.sum())

    def keep(x):
        last["n"] += 1
        if np.isfinite(x).all() and (x[1:] >= 0).all():
            last["x"] = np.array(x, dtype=np.float64, copy=True)
        if time.time() >= stop_at:
            raise StopIteration

    t0 = time.perf_counter()
    interrupted = False
    if method == "L-BFGS-B":
        def cb(intermediate_result):
            keep(intermediate_result.x)
        res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb,
                       options={**LBFGSB, "maxiter": int(maxiter)})
        interrupted = res.status == 99 or "StopIteration" in str(res.message)
        x, info = res.x, {"status": int(res.status), "message": str(res.message), "success_flag": bool(res.success),
                          "nit": int(res.nit), "nfev": int(res.nfev), "njev": int(getattr(res, "njev", res.nfev))}
    else:
        try:
            res = minimize(fg, x0, jac=True, method="SLSQP", bounds=bounds, callback=keep,
                           options={**SLSQP, "maxiter": int(maxiter)})
            x, info = res.x, {"status": int(res.status), "message": str(res.message),
                              "success_flag": bool(res.success), "nit": int(res.nit), "nfev": int(res.nfev),
                              "njev": int(getattr(res, "njev", 0))}
        except StopIteration:
            interrupted = True
            x, info = last["x"], {"status": 99, "message": "interrupted at scientific cutoff", "success_flag": False,
                                  "nit": last["n"], "nfev": None, "njev": None}
    secs = time.perf_counter() - t0
    b, beta = _unpack(np.asarray(x, np.float64), free, q)
    acc = accept(b, beta, Z, y, lam, const, j_start)
    if interrupted:
        acc["accepted"] = False
        acc["failure_category"] = "TIME_BOUND"
    elif not acc["accepted"] and (info["nit"] >= maxiter or (method == "L-BFGS-B" and info["status"] == 1)):
        acc["failure_category"] = "ITERATION_LIMIT" if acc["failure_category"] == "KKT_FAILED" else acc["failure_category"]
    lb, lbeta = _unpack(last["x"], free, q)
    return {"b": b, "beta": beta, "solver": {"method": method, "maxiter": int(maxiter),
                                             "options": LBFGSB if method == "L-BFGS-B" else SLSQP, **info},
            "seconds": secs, "interrupted": interrupted, "checkpoint": {"b": lb, "beta": lbeta},
            **acc}
