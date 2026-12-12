from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import expit, logit

from ecg_smart_interactions.estimators import clipped_logit
from ecg_smart_recipe_v6.pipeline import profile_raw

EPS = float(np.finfo(np.float64).eps)
GTOL = 1e-8
DTOL = 1e-12
MAX_ITER = 100
MAX_TRIALS = 32
C1 = 1e-4
FACTOR = 0.5
ROUNDOFF_MULT = 16
RANK_REL = 1e-12
NEST_SLACK = 1e-10
RAW_ATOL = 1e-10
RAW_RTOL = 1e-12
CLIP_LO = 1e-15


class Unsupported(Exception):
    def __init__(self, category, detail, state=None):
        super().__init__(f"{category}: {detail}")
        self.category, self.detail, self.state = category, detail, state or {}


def smoothed_targets(y):
    y = np.asarray(y)
    if not np.isin(y, (0, 1)).all():
        raise Unsupported("NONFINITE_SOURCE", "labels are not binary 0/1")
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        raise Unsupported("SINGLE_CLASS_SUPPORT", f"n1={n1} n0={n0}")
    t1, t0 = (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0)
    return np.where(y == 1, t1, t0).astype(np.float64), {"n1": n1, "n0": n0, "t_pos": t1, "t_neg": t0}


def scalar_exact(z, I, alpha):
    a = float(alpha)
    return np.array(z, dtype=np.float64, copy=True) if a == 1.0 else z + (a - 1.0) * I


def scalar_clipped(z, I, alpha):
    p = profile_raw(z, I, alpha)
    u, n_clip = clipped_logit(p)
    return u, {"n_clipped": n_clip, "n_clipped_low": int((p < CLIP_LO).sum()),
               "n_clipped_high": int((p > 1 - CLIP_LO).sum()),
               "max_abs_exact_minus_roundtrip": float(np.max(np.abs(scalar_exact(z, I, alpha) - u))) if len(u)
               else 0.0}


def features(family, alpha, z, I):
    z = np.asarray(z, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    if not (np.isfinite(z).all() and np.isfinite(I).all()):
        raise Unsupported("NONFINITE_SOURCE", "nonfinite z_base or I_raw component")
    if family == "free":
        return np.column_stack([z - I, I]), {}
    if family == "exact":
        return scalar_exact(z, I, alpha)[:, None], {}
    if family == "clipped":
        u, diag = scalar_clipped(z, I, alpha)
        return u[:, None], diag
    raise ValueError(family)


def standardize(F):
    F = np.asarray(F, dtype=np.float64)
    if not np.isfinite(F).all():
        raise Unsupported("NONFINITE_SOURCE", "nonfinite feature value")
    mu = F.mean(axis=0)
    sc = np.sqrt(np.mean((F - mu) ** 2, axis=0))
    if not (np.isfinite(mu).all() and np.isfinite(sc).all()):
        raise Unsupported("NONFINITE_SOURCE", "nonfinite feature mean or scale")
    if (sc == 0).any():
        raise Unsupported("RANK_UNIDENTIFIED", "zero feature scale", {"mean": mu.tolist(), "scale": sc.tolist()})
    return mu, sc


def design(F, mu, sc):
    F = np.asarray(F, dtype=np.float64)
    return np.column_stack([np.ones(len(F)), (F - mu) / sc])


def singular_values(X):
    return np.linalg.svd(X, compute_uv=False)


def objective(X, T, th):
    eta = X @ th
    return float(np.sum(T * np.logaddexp(0.0, -eta) + (1.0 - T) * np.logaddexp(0.0, eta)))


def gradient(X, T, th):
    return X.T @ (expit(X @ th) - T)


def hessian(X, th):
    eta = X @ th
    w = expit(eta) * expit(-eta)
    return X.T @ (w[:, None] * X)


def intercept_reference(T):
    b0 = float(logit(np.mean(T)))
    L = float(np.sum(T * np.logaddexp(0.0, -b0) + (1.0 - T) * np.logaddexp(0.0, b0)))
    return {"b0": b0, "objective": L, "mean_objective": L / len(T)}


def newton(X, T, max_iter=MAX_ITER, max_trials=MAX_TRIALS):
    n = len(T)
    th = np.zeros(X.shape[1])
    th[0] = float(logit(np.mean(T)))
    trace, roundoff, max_inc, trials_total = [], 0, 0.0, 0
    it = 0
    while True:
        L = objective(X, T, th)
        g = gradient(X, T, th)
        H = hessian(X, th)
        gi = float(np.max(np.abs(g)))
        if not (np.isfinite(L) and np.isfinite(g).all() and np.isfinite(H).all()):
            return _out("NONFINITE_STATE", th, L, gi, None, it, trials_total, roundoff, max_inc, trace)
        try:
            cf = cho_factor(H, lower=True)
        except LinAlgError:
            return _out("NONPOSITIVE_HESSIAN", th, L, gi, None, it, trials_total, roundoff, max_inc, trace)
        sg = cho_solve(cf, g)
        dec2 = float(g @ sg) / n
        if not np.isfinite(dec2) or dec2 < 0:
            return _out("NONPOSITIVE_HESSIAN", th, L, gi, dec2, it, trials_total, roundoff, max_inc, trace)
        if gi <= GTOL and dec2 <= DTOL:
            return _out("CONVERGED", th, L, gi, dec2, it, trials_total, roundoff, max_inc, trace)
        if it >= max_iter:
            return _out("ITERATION_CAP", th, L, gi, dec2, it, trials_total, roundoff, max_inc, trace)
        d = -sg
        gd = float(g @ d)
        if not gd < 0:
            return _out("FAILED_DESCENT", th, L, gi, dec2, it, trials_total, roundoff, max_inc, trace)
        step, accepted, rule = 1.0, None, None
        for k in range(max_trials):
            trials_total += 1
            cand = th + step * d
            Ln = objective(X, T, cand)
            rule = accept_step(L, Ln, gd, step, gi, lambda: gradient(X, T, cand))
            if rule is not None:
                accepted = cand
                break
            step *= FACTOR
        if accepted is None:
            return _out("LINE_SEARCH_EXHAUSTED", th, L, gi, dec2, it, trials_total, roundoff, max_inc, trace)
        if rule == "roundoff_resolution":
            roundoff += 1
            max_inc = max(max_inc, Ln - L)
        trace.append([it, L, gi, dec2, step, k + 1, rule])
        th = accepted
        it += 1


def accept_step(L, Ln, gd, step, gi, grad_new):
    if not np.isfinite(Ln):
        return None
    if Ln <= L + C1 * step * gd:
        return "armijo"
    slack = ROUNDOFF_MULT * EPS * max(1.0, abs(L))
    if Ln <= L + slack and abs(C1 * step * gd) <= slack:
        gn = grad_new()
        if np.isfinite(gn).all() and float(np.max(np.abs(gn))) < gi:
            return "roundoff_resolution"
    return None


def _out(term, th, L, gi, dec2, it, trials, roundoff, max_inc, trace):
    return {"termination": term, "converged": term == "CONVERGED", "theta": [float(v) for v in th],
            "objective": float(L), "ginf_sum": float(gi), "decrement_sq_mean": None if dec2 is None else float(dec2),
            "iterations": int(it), "line_search_trials": int(trials), "roundoff_steps": int(roundoff),
            "max_objective_increase": float(max_inc), "trace": trace}


def raw_coefficients(th, mu, sc):
    th = np.asarray(th, dtype=np.float64)
    beta = th[1:] / sc
    return np.concatenate([[th[0] - float(np.sum(th[1:] * mu / sc))], beta])


def fit_head(F, y, max_iter=MAX_ITER, max_trials=MAX_TRIALS):
    T, counts = smoothed_targets(y)
    n = len(T)
    mu, sc = standardize(F)
    X = design(F, mu, sc)
    sv = singular_values(X)
    base = {"n": n, "class_counts": counts, "mean": mu.tolist(), "scale": sc.tolist(),
            "singular_values": sv.tolist(), "condition": float(sv.max() / sv.min()) if sv.min() > 0 else None,
            "rank_relative_threshold": RANK_REL}
    if not sv.min() > RANK_REL * sv.max():
        raise Unsupported("RANK_UNIDENTIFIED", f"sigma_min {sv.min()!r} <= {RANK_REL} * sigma_max {sv.max()!r}", base)
    res = newton(X, T, max_iter, max_trials)
    rec = {**base, **res, "mean_objective": res["objective"] / n, "mean_ginf": res["ginf_sum"] / n}
    if not res["converged"]:
        raise Unsupported(res["termination"], "solver did not satisfy both convergence requirements", rec)
    th = np.asarray(res["theta"])
    raw = raw_coefficients(th, mu, sc)
    eta_s = X @ th
    eta_r = raw[0] + np.asarray(F, dtype=np.float64) @ raw[1:]
    gap = np.abs(eta_s - eta_r)
    ok = bool(np.all(gap <= RAW_ATOL + RAW_RTOL * np.abs(eta_s)))
    rec.update({"theta_raw": raw.tolist(), "raw_vs_standardized_max_abs": float(gap.max()), "raw_check_pass": ok})
    if not ok:
        raise Unsupported("RAW_COEFFICIENT_MISMATCH", "raw and standardized logits disagree", rec)
    return rec, X @ th
