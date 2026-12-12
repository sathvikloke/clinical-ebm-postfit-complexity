











from __future__ import annotations

import time

import numpy as np
from scipy.special import expit, logit

CLIP = 1e-15
SCALE_THRESHOLD = 30.0
TARGET = 1e-8
ORIGINAL_GATE = 1e-5
MAX_ITER = 100
MAX_TRIALS = 32
C1 = 1e-4
FACTOR = 0.5
SLACK_EPS_MULT = 16
EPS = float(np.finfo(np.float64).eps)

TERMINATIONS = ("TARGET_REACHED", "ITERATION_LIMIT", "LINE_SEARCH_FAILED", "HESSIAN_NOT_POSITIVE_DEFINITE",
                "HESSIAN_NONFINITE", "SOLVE_FAILED", "NO_DESCENT_DIRECTION", "NONFINITE_INITIAL_STATE")


class InputError(ValueError):
    pass


def design(raw) -> dict:
    p = np.asarray(raw, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise InputError("raw probabilities must be a non-empty vector")
    if not np.isfinite(p).all():
        raise InputError("nonfinite raw probability")
    if (p < 0).any() or (p > 1).any():
        raise InputError("raw probability outside [0, 1]")
    n_clip = int(((p < CLIP) | (p > 1 - CLIP)).sum())
    F = logit(np.clip(p, CLIP, 1 - CLIP))
    m = float(np.max(np.abs(F)))
    s = m if m >= SCALE_THRESHOLD else 1.0
    X = np.column_stack([F / s, np.ones(F.size)])
    return {"F": F, "X": X, "scale": s, "max_abs_logit": m, "n_clipped": n_clip}


def targets(y) -> tuple[np.ndarray, int, int]:
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise InputError("labels must be a 0/1 vector")
    n1 = int((y == 1).sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        raise InputError("single-class calibration target")
    return np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0)), n1, n0


def objective(theta, X, T) -> float:
    r = -(X @ theta)
    return float(np.sum(T * np.logaddexp(0.0, -r) + (1.0 - T) * np.logaddexp(0.0, r)))


def gradient(theta, X, T) -> np.ndarray:
    q = expit(-(X @ theta))
    return -(X.T @ (q - T))


def hessian(theta, X) -> np.ndarray:
    r = -(X @ theta)
    w = expit(r) * expit(-r)
    return X.T @ (w[:, None] * X)


def _ginf(g) -> float:
    return float(np.max(np.abs(g)))


def solve(raw, y, a0: float, b0: float, *, max_iter: int = MAX_ITER, max_trials: int = MAX_TRIALS,
          target: float = TARGET) -> dict:




    t0 = time.perf_counter()
    d = design(raw)
    X, s = d["X"], d["scale"]
    T, n1, n0 = targets(y)
    if X.shape[0] != T.size:
        raise InputError("raw and label lengths differ")
    theta = np.array([float(a0) * s, float(b0)], dtype=np.float64)
    L = objective(theta, X, T)
    g = gradient(theta, X, T)
    init = {"objective": L, "gradient": g.tolist(), "gradient_inf": _ginf(g), "theta": theta.tolist()}
    hist, warn = [], []
    trials_total = 0
    it = 0
    term = None
    diag = None
    if not (np.isfinite(L) and np.isfinite(g).all()):
        term, diag = "NONFINITE_INITIAL_STATE", "initial objective or gradient is nonfinite"
    while term is None:
        gi = _ginf(g)
        if gi <= target:
            term = "TARGET_REACHED"
            break
        if it >= max_iter:
            term = "ITERATION_LIMIT"
            break
        H = hessian(theta, X)
        if not np.isfinite(H).all():
            term, diag = "HESSIAN_NONFINITE", f"nonfinite Hessian entries at iteration {it}"
            break
        eig = np.linalg.eigvalsh(H)
        if not eig[0] > 0:
            term, diag = "HESSIAN_NOT_POSITIVE_DEFINITE", f"min eigenvalue {eig[0]!r} at iteration {it}"
            break
        try:
            dvec = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError as exc:
            term, diag = "SOLVE_FAILED", f"{type(exc).__name__}: {exc}"
            break
        gd = float(g @ dvec)
        if not (np.isfinite(dvec).all() and np.isfinite(gd) and gd < 0):
            term, diag = "NO_DESCENT_DIRECTION", f"g@d={gd!r} at iteration {it}"
            break
        slack = SLACK_EPS_MULT * EPS * max(1.0, abs(L))
        step = 1.0
        tried = []
        accepted = None
        for k in range(max_trials):
            th_new = theta + step * dvec
            L_new = objective(th_new, X, T)
            g_new = gradient(th_new, X, T)
            trials_total += 1
            fin = bool(np.isfinite(L_new) and np.isfinite(g_new).all() and np.isfinite(th_new).all())
            rule = None
            if fin:
                if L_new <= L + C1 * step * gd:
                    rule = "armijo"
                elif (L_new <= L + slack and abs(C1 * step * gd) <= slack and _ginf(g_new) < gi):
                    rule = "roundoff_resolution"
            tried.append({"step": step, "objective": L_new if fin else None,
                          "gradient_inf": _ginf(g_new) if fin else None, "finite": fin, "accepted_rule": rule})
            if rule is not None:
                accepted = (th_new, L_new, g_new, step, rule)
                break
            step *= FACTOR
        it += 1
        if accepted is None:
            hist.append({"iteration": it, "accepted": False, "objective_before": L, "gradient_inf_before": gi,
                         "g_dot_d": gd, "hessian_min_eig": float(eig[0]), "hessian_condition": float(eig[-1] / eig[0]),
                         "direction": dvec.tolist(), "slack": slack, "trials": tried})
            term, diag = "LINE_SEARCH_FAILED", f"no qualifying step in {len(tried)} trials at iteration {it}"
            break
        th_new, L_new, g_new, step, rule = accepted
        hist.append({"iteration": it, "accepted": True, "rule": rule, "step": step, "n_trials": len(tried),
                     "objective_before": L, "objective_after": L_new, "gradient_inf_before": gi,
                     "gradient_inf_after": _ginf(g_new), "g_dot_d": gd, "slack": slack,
                     "hessian_min_eig": float(eig[0]), "hessian_condition": float(eig[-1] / eig[0]),
                     "theta_after": th_new.tolist(), "rejected_trials": tried[:-1]})
        theta, L, g = th_new, L_new, g_new
    a, b = float(theta[0] / s), float(theta[1])
    back = np.array([a * s, b])
    gi = _ginf(g)
    return {"termination": term, "diagnostic": diag, "target_reached": term == "TARGET_REACHED",
            "target_gradient_inf": target, "original_gate": ORIGINAL_GATE,
            "final": {"a_": a, "b_": b, "theta": theta.tolist(), "objective": L, "gradient": g.tolist(),
                      "gradient_inf": gi, "passes_target": bool(gi <= target), "passes_original_gate": bool(gi <= ORIGINAL_GATE)},
            "initial": {**init, "a_": float(a0), "b_": float(b0), "passes_target": bool(init["gradient_inf"] <= target),
                        "passes_original_gate": bool(init["gradient_inf"] <= ORIGINAL_GATE)},
            "scale": s, "max_abs_logit": d["max_abs_logit"], "n_clipped": d["n_clipped"],
            "scaling_round_trip_exact": bool(np.array_equal(back, theta)),
            "scaling_round_trip_max_abs": float(np.max(np.abs(back - theta))),
            "n": int(T.size), "n1": n1, "n0": n0, "iterations": it,
            "accepted_iterations": int(sum(h["accepted"] for h in hist)), "line_search_trials": trials_total,
            "history": hist, "warnings": warn, "seconds": time.perf_counter() - t0,
            "limits": {"max_iter": max_iter, "max_trials": max_trials, "target": target, "c1": C1, "factor": FACTOR,
                       "slack_eps_mult": SLACK_EPS_MULT}}
