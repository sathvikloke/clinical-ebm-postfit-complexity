import math

import numpy as np
import pytest
from scipy.special import expit

from ecg_two_component_v9 import solver as V9
from ecg_two_component_v9.solver import Unsupported
from ecg_regularized_head_v10 import solver as S

FIX_F = np.array([[-2, 1], [-1, -1], [0, 2], [1, 0], [2, -2], [3, 1]], dtype=float)
FIX_Y = np.array([0, 0, 1, 0, 1, 1])


def ref_objective(F, y, th, lam):
    n1, n0 = y.sum(), (1 - y).sum()
    T = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    mu = F.mean(0)
    sc = np.sqrt(((F - mu) ** 2).mean(0))
    X = np.column_stack([np.ones(len(F)), (F - mu) / sc])
    total = 0.0
    for i in range(len(F)):
        e = float(X[i] @ th)
        total += math.log1p(math.exp(e)) - T[i] * e
    return total + len(F) * lam / 2 * (th[1] ** 2 + th[2] ** 2), X, T


@pytest.mark.parametrize("lam", [0.0, 1e-3, 0.1, 10.0])
def test_derivatives_match_reference(lam):
    th = np.array([0.2, -0.3, 0.4])
    J, X, T = ref_objective(FIX_F, FIX_Y, th, lam)
    Jp, _, _ = S.objective(X, T, th, lam)
    assert abs(J - Jp) < 1e-12
    g = S.gradient(X, T, th, lam)
    H = S.hessian(X, th, lam, len(T))
    h = 1e-5
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        fd = (ref_objective(FIX_F, FIX_Y, th + e, lam)[0] - ref_objective(FIX_F, FIX_Y, th - e, lam)[0]) / (2 * h)
        assert abs(fd - g[k]) < 1e-6
        hv = (S.gradient(X, T, th + e, lam) - S.gradient(X, T, th - e, lam)) / (2 * h)
        assert np.max(np.abs(hv - H[:, k])) < 1e-6


def test_missing_n_or_penalized_intercept_would_fail():
    th = np.array([0.2, -0.3, 0.4])
    J, X, T = ref_objective(FIX_F, FIX_Y, th, 0.1)
    data = J - len(T) * 0.1 / 2 * (0.3 ** 2 + 0.4 ** 2)
    wrong_n = data + 0.1 / 2 * (0.3 ** 2 + 0.4 ** 2)
    wrong_b = J + len(T) * 0.1 / 2 * 0.2 ** 2
    Jp = S.objective(X, T, th, 0.1)[0]
    assert abs(Jp - J) < 1e-12 and abs(Jp - wrong_n) > 1e-3 and abs(Jp - wrong_b) > 1e-3
    g = S.gradient(X, T, th, 0.1)
    g0 = S.gradient(X, T, th, 0.0)
    assert g[0] == g0[0]
    assert np.allclose(g[1:] - g0[1:], len(T) * 0.1 * th[1:])


def test_standardization_raw_conversion_and_native_features():
    rng = np.random.default_rng(0)
    z = rng.normal(500, 30, 400)
    I = rng.normal(-0.01, 0.002, 400)
    y = (rng.random(400) < expit((z - 500) / 30 + (I + 0.01) / 0.002)).astype(int)
    F = S.components(z, I)
    assert np.array_equal(F[:, 0], z - I) and np.array_equal(F[:, 1], I)
    rec, eta = S.fit_ridge_head(F, y, 0.01)
    shifted = F + np.array([3.0, 0.5])
    a = S.predict_logit(shifted, rec["mean"], rec["scale"], rec["theta"])
    b = rec["theta_raw"][0] + shifted @ np.asarray(rec["theta_raw"][1:])
    assert np.max(np.abs(a - b)) < 1e-8
    mu, sc, _ = S.transform(F, 0.01)
    assert rec["mean"] == mu.tolist() and rec["scale"] == sc.tolist()


def test_lambda_zero_reproduces_v9_solver():
    rng = np.random.default_rng(3)
    z = rng.normal(-1, 2, 300)
    I = 0.3 * z + rng.normal(0, 1, 300)
    y = (rng.random(300) < expit(0.7 * z + 0.4 * I)).astype(int)
    F = S.components(z, I)
    r10, e10 = S.fit_ridge_head(F, y, 0.0)
    r9, e9 = V9.fit_head(V9.features("free", None, z, I)[0], y)
    assert r10["theta"] == r9["theta"] and r10["objective"] == r9["objective"]
    assert np.array_equal(e10, e9)
    assert r10["class_counts"] == r9["class_counts"]


def test_collinear_and_constant_columns():
    rng = np.random.default_rng(5)
    z = rng.normal(0, 1, 200)
    y = (rng.random(200) < expit(z)).astype(int)
    I = np.zeros(200)
    F = S.components(z, I)
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F, y, 0.0)
    assert e.value.category == "RANK_UNIDENTIFIED"
    rec, _ = S.fit_ridge_head(F, y, 0.1)
    assert rec["zero_scale"] == [False, True] and rec["scale"][1] == 1.0
    assert abs(rec["theta"][2]) < 1e-12
    I2 = 2.0 * z
    F2 = np.column_stack([z - I2, I2])
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F2, y, 0.0)
    assert e.value.category == "RANK_UNIDENTIFIED"
    rec2, _ = S.fit_ridge_head(F2, y, 1e-3)
    assert rec2["rank_supported_unpenalized"] is False and rec2["hessian_min_eigenvalue"] > 0


def test_failure_paths(monkeypatch):
    F = FIX_F.copy()
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F, np.ones(6, int), 0.1)
    assert e.value.category == "SINGLE_CLASS_SUPPORT"
    Fn = F.copy()
    Fn[0, 0] = np.nan
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(Fn, FIX_Y, 0.1)
    assert e.value.category == "NONFINITE_SOURCE"
    with pytest.raises(Unsupported) as e:
        S.components(np.array([1.0, np.inf]), np.array([0.0, 0.0]))
    assert e.value.category == "NONFINITE_SOURCE"
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F, FIX_Y, 0.1, max_iter=1)
    assert e.value.category == "ITERATION_CAP"
    orig = S.objective
    monkeypatch.setattr(S, "objective", lambda X, T, th, lam: (orig(X, T, th, lam)[0] + float(np.sum(th ** 2)) * 1e6
                                                               if th[1] != 0 else orig(X, T, th, lam)[0], 0.0, 0.0))
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F, FIX_Y, 0.1)
    assert e.value.category == "LINE_SEARCH_EXHAUSTED"
    monkeypatch.setattr(S, "objective", orig)
    from scipy.linalg import LinAlgError

    def boom(*a, **k):
        raise LinAlgError("not pd")
    monkeypatch.setattr(S, "cho_factor", boom)
    with pytest.raises(Unsupported) as e:
        S.fit_ridge_head(F, FIX_Y, 0.1)
    assert e.value.category == "NONPOSITIVE_HESSIAN"


def test_intercept_bound_and_convergence_reported():
    rec, _ = S.fit_ridge_head(FIX_F, FIX_Y, 10.0)
    assert rec["converged"] and rec["ginf_sum"] <= 1e-8 and rec["decrement_sq_mean"] <= 1e-12
    assert rec["mean_objective"] <= rec["intercept_reference"]["mean_objective"] + 1e-10
    assert abs(rec["objective"] - rec["data_loss"] - rec["penalty_contribution"]) < 1e-12
