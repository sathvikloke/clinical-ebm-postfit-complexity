
















from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit


class InvalidProblem(ValueError):
    pass


class UnsupportedProblem(ValueError):
    pass


class SeparabilityCheckFailed(RuntimeError):
    pass


@dataclass
class Fit:
    b: float
    w: np.ndarray
    objective: float
    kkt_residual: float
    iterations: int
    converged: bool
    termination: str
    step_sizes: list = field(default_factory=list)
    objective_trace: list = field(default_factory=list)
    warm_start_projected: bool = False
    precheck: str | None = None


def validate(X, y, o, lam):
    X = np.asarray(X)
    y = np.asarray(y)
    o = np.zeros(len(y)) if o is None else np.asarray(o)

    if X.dtype.kind not in "biuf":
        raise InvalidProblem(f"X must be real numeric (dtype {X.dtype} rejected)")
    if o.dtype.kind not in "iuf":
        raise InvalidProblem(f"o must be real numeric (dtype {o.dtype} rejected)")
    X = X.astype(np.float64)
    o = o.astype(np.float64)
    if X.ndim != 2:
        raise InvalidProblem("X must be 2-D")
    if y.ndim != 1 or o.ndim != 1 or len(y) != X.shape[0] or len(o) != X.shape[0]:
        raise InvalidProblem("row alignment: X, y and o must have the same number of rows")
    if X.shape[0] == 0:
        raise InvalidProblem("no rows")
    if not (np.isfinite(X).all() and np.isfinite(o).all()):
        raise InvalidProblem("X and o must be finite")
    if not np.isin(y, (0, 1)).all():
        raise InvalidProblem("labels must be binary 0/1")
    if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, float, np.integer, np.floating)) or \
            not np.isfinite(lam) or lam < 0:
        raise InvalidProblem("lambda must be a finite nonnegative real number")
    if y.min() == y.max():
        raise UnsupportedProblem("one-class labels: free logistic intercept has no finite optimum")
    return X, y.astype(np.float64), o, float(lam)


def smooth(b, w, X, y, o):

    eta = b + o + X @ w
    loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
    r = (expit(eta) - y) / len(y)
    return loss, float(r.sum()), X.T @ r


def objective(b, w, X, y, o, lam):
    return smooth(b, w, X, y, o)[0] + lam * float(np.sum(w))


def kkt(b, w, X, y, o, lam, zero_tol=0.0):
    _, gb, gw = smooth(b, w, X, y, o)
    t = gw + lam
    pos = w > zero_tol
    parts = [abs(gb)]
    if pos.any():
        parts.append(float(np.max(np.abs(t[pos]))))
    if (~pos).any():
        parts.append(float(np.max(np.maximum(0.0, -t[~pos]))))
    return float(max(parts))


def _real_scalar(name, v):

    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise InvalidProblem(f"{name} must be a real scalar (got {type(v).__name__})")
    try:
        return float(v)
    except OverflowError:
        raise InvalidProblem(f"{name} is too large to represent as a float") from None


def _positive_int(name, v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 1:
        raise InvalidProblem(f"{name} must be a positive integer (got {v!r})")
    return int(v)


def validate_controls(p, tol, max_iter, w0, b0, step0, max_backtracks):







    tol = _real_scalar("tol", tol)
    if not (np.isfinite(tol) and tol > 0):
        raise InvalidProblem("tol must be finite and > 0")
    step0 = _real_scalar("step0", step0)
    if not (np.isfinite(step0) and step0 > 0):
        raise InvalidProblem("step0 must be finite and > 0")
    b0 = _real_scalar("b0", b0)
    if not np.isfinite(b0):
        raise InvalidProblem("b0 must be finite")
    max_iter = _positive_int("max_iter", max_iter)
    max_backtracks = _positive_int("max_backtracks", max_backtracks)
    projected = False
    if w0 is None:
        w = np.zeros(p)
    else:
        arr = np.asarray(w0)
        if arr.dtype.kind not in "iuf":
            raise InvalidProblem(f"w0 must be a real numeric vector (dtype {arr.dtype} rejected)")
        if arr.ndim != 1 or arr.shape[0] != p:
            raise InvalidProblem(f"w0 must have shape ({p},), got {arr.shape}")
        arr = arr.astype(np.float64)
        if not np.isfinite(arr).all():
            raise InvalidProblem("w0 must be finite")
        projected = bool((arr < 0).any())
        w = np.maximum(0.0, arr)
    return tol, max_iter, w, b0, step0, max_backtracks, projected


@dataclass
class SeparabilityResult:
    verdict: str
    solver_status: int | None
    solver_message: str
    optimum: float | None


def separability_check(X, y, tol=1e-9, feas_tol=1e-7) -> SeparabilityResult:






















    from scipy.optimize import linprog
    n, p = X.shape
    sgn = 2.0 * y - 1.0
    colmax = np.max(np.abs(X), axis=0) if n else np.ones(p)
    Xn = X / np.where(colmax > 0, colmax, 1.0)

    c = np.r_[0.0, np.zeros(p), -np.ones(n)]
    A = np.c_[-sgn, -(sgn[:, None] * Xn), np.eye(n)]
    res = linprog(c, A_ub=A, b_ub=np.zeros(n), bounds=[(-1, 1)] + [(0, 1)] * p + [(0, 1)] * n, method="highs")
    status = getattr(res, "status", None)
    msg = str(getattr(res, "message", ""))
    fun = getattr(res, "fun", None)
    if status != 0:
        return SeparabilityResult("indeterminate", status, msg, None)
    if fun is None or not np.isfinite(fun):
        return SeparabilityResult("indeterminate", status, msg + " [nonfinite optimum]", None)
    opt = float(-fun)
    if opt <= tol:
        return SeparabilityResult("not_separable", status, msg, opt)
    x = getattr(res, "x", None)
    if x is None or np.size(x) != 1 + p + n or not np.isfinite(x).all():
        return SeparabilityResult("indeterminate", status, msg + " [no usable direction]", opt)
    db, dw = float(x[0]), np.asarray(x[1:1 + p], dtype=np.float64)
    s = sgn * (db + Xn @ dw)
    row_tol = feas_tol * (1.0 + abs(db) + np.abs(Xn) @ np.abs(dw))
    if not (np.all(dw >= -feas_tol) and np.all(s >= -row_tol) and float(np.max(s)) > tol):
        return SeparabilityResult("indeterminate", status, msg + " [direction failed re-verification]", opt)
    return SeparabilityResult("separable", status, msg, opt)


def separable(X, y, tol=1e-9) -> bool:

    r = separability_check(X, y, tol)
    if r.verdict == "indeterminate":
        raise SeparabilityCheckFailed(f"separability LP indeterminate (status {r.solver_status}): {r.solver_message}")
    return r.verdict == "separable"


def fit(X, y, o=None, lam=0.0, tol=1e-7, max_iter=5000, w0=None, b0=0.0, step0=1.0,
        max_backtracks=2000) -> Fit:








    X, y, o, lam = validate(X, y, o, lam)
    tol, max_iter, w, b0, step0, max_backtracks, projected = validate_controls(
        X.shape[1], tol, max_iter, w0, b0, step0, max_backtracks)
    precheck = None
    if lam == 0.0:
        chk = separability_check(X, y)
        precheck = chk.verdict
        if chk.verdict != "not_separable":
            term = "separable_no_finite_optimum" if chk.verdict == "separable" else "separability_precheck_indeterminate"
            return Fit(b0, np.zeros(X.shape[1]), float("nan"), float("nan"), 0, False, term,
                       warm_start_projected=projected, precheck=precheck)

    def stop(b, w, it, term, steps, trace):
        return Fit(b, w, objective(b, w, X, y, o, lam), kkt(b, w, X, y, o, lam), it, False, term, steps, trace,
                   projected, precheck)

    b = b0
    zb, zw = b, w.copy()
    t_acc = 1.0
    step = step0
    steps, trace = [], []
    for it in range(1, max_iter + 1):
        f_z, gb, gw = smooth(zb, zw, X, y, o)
        if not (np.isfinite(f_z) and np.isfinite(gb) and np.isfinite(gw).all()):
            return stop(b, w, it, "nonfinite_numerical_state", steps, trace)
        n_bt = 0
        while True:
            nb = zb - step * gb
            nw = np.maximum(0.0, zw - step * (gw + lam))
            db, dw = nb - zb, nw - zw
            f_n = smooth(nb, nw, X, y, o)[0]
            with np.errstate(over="ignore", invalid="ignore"):
                bound = f_z + gb * db + gw @ dw + (db * db + dw @ dw) / (2 * step) + 1e-15


            if np.isfinite(f_n) and np.isfinite(bound) and f_n <= bound:
                break
            step *= 0.5
            n_bt += 1
            if step < 1e-20:
                return stop(b, w, it, "step_underflow", steps, trace)
            if n_bt >= max_backtracks:
                return stop(b, w, it, "backtracking_limit_nonconverged", steps, trace)
        steps.append(step)

        restart = ((-db) * (nb - b) + (-dw) @ (nw - w)) > 0
        t_new = 1.0 if restart else (1 + np.sqrt(1 + 4 * t_acc * t_acc)) / 2
        mom = 0.0 if restart else (t_acc - 1) / t_new
        zb = nb + mom * (nb - b)
        zw = np.maximum(0.0, nw + mom * (nw - w))
        b, w, t_acc = nb, nw, t_new
        obj = f_n + lam * float(np.sum(w))
        trace.append(obj)
        r = kkt(b, w, X, y, o, lam)
        if r <= tol:
            return Fit(b, w, obj, r, it, True, "kkt_tolerance", steps, trace, projected, precheck)
        step = min(step * 1.5, 1e6)
    return stop(b, w, max_iter, "max_iter_nonconverged", steps, trace)


def reference_fit(X, y, o=None, lam=0.0):


    from scipy.optimize import minimize
    X, y, o, lam = validate(X, y, o, lam)
    p = X.shape[1]

    def fg(z):
        b, w = z[0], z[1:]
        eta = b + o + X @ w
        r = (expit(eta) - y) / len(y)
        f = float(np.mean(np.logaddexp(0.0, eta) - y * eta)) + lam * float(np.sum(w))
        return f, np.concatenate([[r.sum()], X.T @ r + lam])
    res = minimize(fg, np.zeros(p + 1), jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * p,
                   options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12})
    return {"b": float(res.x[0]), "w": res.x[1:], "objective": float(res.fun), "success": bool(res.success),
            "message": str(res.message)}



@dataclass
class Transform:
    mean: np.ndarray
    scale: np.ndarray
    zero_scale: np.ndarray

    def apply(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(self.mean):
            raise InvalidProblem("column count differs from the fitted transform")
        out = (X - self.mean) / self.scale
        out[:, self.zero_scale] = 0.0
        return out


def fit_transform(X_train, zero_tol=1e-12) -> Transform:
    pass
    """Training-only: column mean and RMS of centered values; zero-scale columns flagged, scale set to 1 (the
    centered column is then identically 0 on training rows). Never recomputed on evaluation rows."""
    X = np.asarray(X_train, dtype=np.float64)
    mean = X.mean(axis=0)
    rms = np.sqrt(np.mean((X - mean) ** 2, axis=0))
    zero = rms <= zero_tol * np.maximum(1.0, np.abs(mean))
    return Transform(mean, np.where(zero, 1.0, rms), zero)
