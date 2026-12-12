from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import expit, logit

from ecg_two_component_v9.solver import Unsupported, accept_step, intercept_reference, smoothed_targets

GTOL = 1e-8
DTOL = 1e-12
MAX_ITER = 100
MAX_TRIALS = 32
FACTOR = 0.5
RANK_REL = 1e-12
INTERCEPT_MEAN_SLACK = 1e-10
RAW_ATOL = 1e-10
RAW_RTOL = 1e-12
FAILURES = ("RANK_UNIDENTIFIED", "SINGLE_CLASS_SUPPORT", "NONFINITE_SOURCE", "NONFINITE_STATE",
            "NONPOSITIVE_HESSIAN", "FAILED_DESCENT", "LINE_SEARCH_EXHAUSTED", "ITERATION_CAP",
            "RAW_COEFFICIENT_MISMATCH", "INTERCEPT_OBJECTIVE_EXCEEDED")


def components(z, I):
    z = np.asarray(z, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    if z.shape != I.shape or z.ndim != 1:
        raise Unsupported("NONFINITE_SOURCE", "component arrays have mismatched shape")
    if not (np.isfinite(z).all() and np.isfinite(I).all()):
        raise Unsupported("NONFINITE_SOURCE", "nonfinite z_base or I_raw component")
    return np.column_stack([z - I, I])


def transform(F, lam):
    F = np.asarray(F, dtype=np.float64)
    if not np.isfinite(F).all():
        raise Unsupported("NONFINITE_SOURCE", "nonfinite feature value")
    mu = F.mean(axis=0)
    rms = np.sqrt(np.mean((F - mu) ** 2, axis=0))
    if not (np.isfinite(mu).all() and np.isfinite(rms).all()):
        raise Unsupported("NONFINITE_SOURCE", "nonfinite feature mean or scale")
    zero = rms == 0
    rec = {"mean": mu.tolist(), "raw_rms": rms.tolist(), "zero_scale": zero.tolist()}
    if zero.any():
        if lam == 0:
            raise Unsupported("RANK_UNIDENTIFIED", "zero feature scale at lambda zero", rec)
        sc = np.where(zero, 1.0, rms)
        rec["zero_scale_convention"] = "scale=1 and centered values exactly zero; slope retained and penalized"
    else:
        sc = rms
    rec["scale"] = sc.tolist()
    return mu, sc, rec


def design(F, mu, sc):
    F = np.asarray(F, dtype=np.float64)
    return np.column_stack([np.ones(len(F)), (F - mu) / sc])


def penalty_matrix(p):
    P = np.eye(p)
    P[0, 0] = 0.0
    return P


def objective(X, T, th, lam):
    n = len(T)
    eta = X @ th
    data = float(np.sum(T * np.logaddexp(0.0, -eta) + (1.0 - T) * np.logaddexp(0.0, eta)))
    pen = float(n * lam / 2.0 * np.sum(th[1:] ** 2))
    return data + pen, data, pen


def gradient(X, T, th, lam):
    n = len(T)
    return X.T @ (expit(X @ th) - T) + n * lam * (penalty_matrix(len(th)) @ th)


def hessian(X, th, lam, n):
    eta = X @ th
    w = expit(eta) * expit(-eta)
    return X.T @ (w[:, None] * X) + n * lam * penalty_matrix(len(th))


def newton(X, T, lam, max_iter=MAX_ITER, max_trials=MAX_TRIALS):
    n = len(T)
    th = np.zeros(X.shape[1])
    th[0] = float(logit(np.mean(T)))
    trace, roundoff, max_inc, trials_total, it = [], 0, 0.0, 0, 0
    while True:
        L, _, _ = objective(X, T, th, lam)
        g = gradient(X, T, th, lam)
        H = hessian(X, th, lam, n)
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
        step, accepted, rule, k, Ln = 1.0, None, None, 0, L
        for k in range(max_trials):
            trials_total += 1
            cand = th + step * d
            Ln, _, _ = objective(X, T, cand, lam)
            rule = accept_step(L, Ln, gd, step, gi, lambda: gradient(X, T, cand, lam))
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


def _out(term, th, L, gi, dec2, it, trials, roundoff, max_inc, trace):
    return {"termination": term, "converged": term == "CONVERGED", "theta": [float(v) for v in th],
            "objective": float(L), "ginf_sum": float(gi), "decrement_sq_mean": None if dec2 is None else float(dec2),
            "iterations": int(it), "line_search_trials": int(trials), "roundoff_steps": int(roundoff),
            "max_objective_increase": float(max_inc), "trace": trace}


def raw_coefficients(th, mu, sc):
    th = np.asarray(th, dtype=np.float64)
    return np.concatenate([[th[0] - float(np.sum(th[1:] * mu / sc))], th[1:] / sc])


def predict_logit(F, mean, scale, theta):
    return design(F, np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)) @ \
        np.asarray(theta, dtype=np.float64)


def fit_ridge_head(F, y, penalty, max_iter=MAX_ITER, max_trials=MAX_TRIALS):
    lam = float(penalty)
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError("penalty must be finite and nonnegative")
    T, counts = smoothed_targets(y)
    n = len(T)
    mu, sc, trec = transform(F, lam)
    X = design(F, mu, sc)
    sv = np.linalg.svd(X, compute_uv=False)
    base = {"n": n, "penalty": lam, "class_counts": counts, **trec, "singular_values": sv.tolist(),
            "design_condition": float(sv.max() / sv.min()) if sv.min() > 0 else None,
            "rank_relative_threshold_lambda_zero": RANK_REL,
            "rank_supported_unpenalized": bool(sv.min() > RANK_REL * sv.max())}
    if lam == 0 and not base["rank_supported_unpenalized"]:
        raise Unsupported("RANK_UNIDENTIFIED", f"sigma_min {sv.min()!r} <= {RANK_REL} * sigma_max {sv.max()!r}", base)
    res = newton(X, T, lam, max_iter, max_trials)
    th = np.asarray(res["theta"])
    J, data, pen = objective(X, T, th, lam)
    ref = intercept_reference(T)
    rec = {**base, **res, "objective": J, "data_loss": data, "penalty_contribution": pen,
           "mean_objective": J / n, "mean_data_loss": data / n, "mean_ginf": res["ginf_sum"] / n,
           "intercept_reference": ref}
    if not res["converged"]:
        raise Unsupported(res["termination"], "solver did not satisfy both convergence requirements", rec)
    H = hessian(X, th, lam, n)
    ev = np.linalg.eigvalsh(H)
    rec["hessian_min_eigenvalue"] = float(ev.min())
    rec["hessian_condition"] = float(ev.max() / ev.min()) if ev.min() > 0 else None
    if J / n > ref["mean_objective"] + INTERCEPT_MEAN_SLACK:
        raise Unsupported("INTERCEPT_OBJECTIVE_EXCEEDED", "penalized optimum exceeds intercept-only objective", rec)
    raw = raw_coefficients(th, mu, sc)
    eta_s = X @ th
    eta_r = raw[0] + np.asarray(F, dtype=np.float64) @ raw[1:]
    gap = np.abs(eta_s - eta_r)
    ok = bool(np.all(gap <= RAW_ATOL + RAW_RTOL * np.abs(eta_s)))
    rec.update({"theta_raw": raw.tolist(), "raw_vs_standardized_max_abs": float(gap.max()), "raw_check_pass": ok})
    if not ok:
        raise Unsupported("RAW_COEFFICIENT_MISMATCH", "raw and standardized logits disagree", rec)
    return rec, eta_s
