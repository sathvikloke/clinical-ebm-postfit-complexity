




from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn._loss.loss import HalfBinomialLoss

from ecg_public_selection_v8_diabetes_a2 import solver as S


def _data(n=4000, seed=0, slope=1.3, shift=-0.4, prev=None):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    p_true = expit(slope * z + shift)
    y = (rng.random(n) < p_true).astype(np.int64)
    if prev is not None:
        pos = np.flatnonzero(y == 1)
        y[:] = 0
        y[pos[: prev]] = 1
    return expit(z), y


def _reference(raw, y):

    F = logit(np.clip(raw, 1e-15, 1 - 1e-15))
    n1 = int(y.sum()); n0 = y.size - n1
    t = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))

    def f(w):
        z = -(w[0] * F + w[1])
        return np.sum(np.logaddexp(0, z) - t * z)

    def g(w):
        pr = expit(-(w[0] * F + w[1]))
        return np.array([-np.sum((pr - t) * F), -np.sum(pr - t)])

    def h(w):
        pr = expit(-(w[0] * F + w[1]))
        v = pr * (1 - pr)
        return np.array([[np.sum(v * F * F), np.sum(v * F)], [np.sum(v * F), np.sum(v)]])

    r = minimize(f, np.zeros(2), jac=g, hess=h, method="trust-exact", options={"gtol": 1e-11, "maxiter": 500})
    return r.x, f(r.x)


def test_interior_solution_matches_independent_reference_and_sklearn_loss():
    raw, y = _data()
    out = S.solve(raw, y, 0.0, 0.0)
    assert out["termination"] == "TARGET_REACHED" and out["final"]["gradient_inf"] <= 1e-8
    w, fref = _reference(raw, y)
    assert abs(out["final"]["a_"] - w[0]) < 1e-7 and abs(out["final"]["b_"] - w[1]) < 1e-7
    assert abs(out["final"]["objective"] - fref) <= 1e-9 * abs(fref)

    d = S.design(raw)
    T, _, _ = S.targets(y)
    th = np.array(out["final"]["theta"])
    z = -(d["X"] @ th)
    l2, g2 = HalfBinomialLoss().loss_gradient(y_true=T, raw_prediction=z, sample_weight=None)
    assert abs(l2.sum() - S.objective(th, d["X"], T)) < 1e-8
    assert np.max(np.abs(-d["X"].T @ g2 - S.gradient(th, d["X"], T))) < 1e-9


def test_analytic_derivatives_match_finite_differences():
    raw, y = _data(n=500, seed=3)
    d = S.design(raw); T, _, _ = S.targets(y)
    th = np.array([-0.7, 0.3]); h = 1e-6
    g = S.gradient(th, d["X"], T); H = S.hessian(th, d["X"])
    for i in range(2):
        e = np.zeros(2); e[i] = h
        fd = (S.objective(th + e, d["X"], T) - S.objective(th - e, d["X"], T)) / (2 * h)
        assert abs(fd - g[i]) < 1e-5 * max(1, abs(g[i]))
        fdg = (S.gradient(th + e, d["X"], T) - S.gradient(th - e, d["X"], T)) / (2 * h)
        assert np.allclose(fdg, H[:, i], rtol=1e-6, atol=1e-6)


def test_severe_imbalance_and_repeated_logits():
    raw, y = _data(n=6000, seed=5, prev=4)
    out = S.solve(raw, y, 0.0, 0.0)
    w, _ = _reference(raw, y)
    assert out["termination"] == "TARGET_REACHED" and np.allclose([out["final"]["a_"], out["final"]["b_"]], w, atol=1e-6)
    raw2 = np.repeat(np.array([0.1, 0.2, 0.2, 0.6, 0.9]), 400)
    y2 = (np.arange(raw2.size) % 3 == 0).astype(np.int64)
    out2 = S.solve(raw2, y2, 0.0, 0.0)
    w2, _ = _reference(raw2, y2)
    assert out2["termination"] == "TARGET_REACHED" and np.allclose([out2["final"]["a_"], out2["final"]["b_"]], w2, atol=1e-6)


def test_rank_deficient_constant_logits_fail_explicitly_without_jitter():
    raw = np.full(300, 0.3)
    y = (np.arange(300) % 4 == 0).astype(np.int64)
    out = S.solve(raw, y, 1.0, 0.5)
    assert out["termination"] in ("HESSIAN_NOT_POSITIVE_DEFINITE", "SOLVE_FAILED", "NO_DESCENT_DIRECTION",
                                  "LINE_SEARCH_FAILED")
    assert not out["target_reached"] and out["diagnostic"]


def test_extreme_logits_boundary_clips_and_scaling_above_30():
    raw, y = _data(n=2000, seed=7)
    raw[:5] = 0.0; raw[5:10] = 1.0; raw[10:15] = 1e-300
    d = S.design(raw)
    assert d["n_clipped"] == 15 and np.isfinite(d["F"]).all() and d["scale"] >= 30
    out = S.solve(raw, y, -1.0, 0.0)
    assert out["termination"] == "TARGET_REACHED" and out["scale"] == d["scale"]
    th = np.array(out["final"]["theta"])
    assert out["final"]["a_"] == th[0] / out["scale"] and out["scaling_round_trip_max_abs"] <= 1e-15 * abs(th[0]) + 1e-300
    w, _ = _reference(raw, y)
    assert np.allclose([out["final"]["a_"], out["final"]["b_"]], w, atol=1e-6)
    assert out["initial"]["theta"][0] == -1.0 * out["scale"]


def test_nan_inf_and_out_of_range_inputs_rejected():
    raw, y = _data(n=50)
    for bad in (np.nan, np.inf, -0.1, 1.5):
        r = raw.copy(); r[3] = bad
        with pytest.raises(S.InputError):
            S.solve(r, y, 0.0, 0.0)
    with pytest.raises(S.InputError):
        S.solve(raw, np.zeros_like(y), 0.0, 0.0)


def test_exact_warm_start_takes_zero_iterations():
    raw, y = _data(seed=11)
    a = S.solve(raw, y, 0.0, 0.0)
    b = S.solve(raw, y, a["final"]["a_"], a["final"]["b_"])
    assert b["termination"] == "TARGET_REACHED" and b["iterations"] == 0
    assert (b["final"]["a_"], b["final"]["b_"]) == (a["final"]["a_"], a["final"]["b_"])


def test_iteration_exhaustion_and_failed_line_search(monkeypatch):
    raw, y = _data(seed=13)
    out = S.solve(raw, y, 5.0, -3.0, max_iter=1)
    assert out["termination"] == "ITERATION_LIMIT" and out["iterations"] == 1 and not out["target_reached"]
    real = S.objective
    calls = {"n": 0}

    def worse(theta, X, T):
        calls["n"] += 1
        v = real(theta, X, T)
        return v if calls["n"] == 1 else v + 1e12
    monkeypatch.setattr(S, "objective", worse)
    out2 = S.solve(raw, y, 5.0, -3.0)
    assert out2["termination"] == "LINE_SEARCH_FAILED" and out2["line_search_trials"] == S.MAX_TRIALS
    assert len(out2["history"][-1]["trials"]) == S.MAX_TRIALS and not out2["history"][-1]["accepted"]


def test_solver_is_deterministic():
    raw, y = _data(seed=17)
    a = S.solve(raw, y, 0.2, 0.1); b = S.solve(raw, y, 0.2, 0.1)
    a.pop("seconds"); b.pop("seconds")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_runner_resumes_interrupted_identity_deterministically(tmp_path, monkeypatch):
    from ecg_public_selection_v8_diabetes_a2 import runner as RN
    raw, y = _data(seed=19)
    ident = {"key": "syn/ctx/sig/final/alpha_1p0", "ctx": "syn/ctx", "kind": "final", "raw": raw, "y": y,
             "raw_digest": "r", "y_digest": "y", "rows_digest": "x", "a0": 0.3, "b0": -0.2,
             "sigmoid_path": "s", "sigmoid_sha256": "h"}
    clean = RN.solve_identity(tmp_path / "clean", ident, {"freeze": "f"})
    boom = {"on": True}
    real = S.solve

    def crash(*a, **k):
        if boom["on"]:
            raise KeyboardInterrupt("simulated interruption")
        return real(*a, **k)
    monkeypatch.setattr(RN.S, "solve", crash)
    with pytest.raises(KeyboardInterrupt):
        RN.solve_identity(tmp_path / "resume", ident, {"freeze": "f"})
    boom["on"] = False
    again = RN.solve_identity(tmp_path / "resume", ident, {"freeze": "f"})
    strip = lambda r: {k: v for k, v in r.items() if k not in ("seconds", "utc", "attempts")} | \
        {"solve": {k: v for k, v in r["solve"].items() if k != "seconds"}}
    assert strip(again) == strip(clean)
    assert again["attempts"]["starts"] == 2 and again["attempts"]["interrupted"] == 1
    done = RN.solve_identity(tmp_path / "resume", ident, {"freeze": "f"})
    assert done["attempts"]["starts"] == 2
