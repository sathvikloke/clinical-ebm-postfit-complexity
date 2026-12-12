

from __future__ import annotations

import numpy as np
import pytest

from ecg_smart_term_reweighting_prototype import adapter as A
from ecg_smart_term_reweighting_prototype import metadata as M
from ecg_smart_term_reweighting_prototype import optimizer as O

TOL = 1e-7


def toy(seed=0, n=400, p=6, rho=0.0, offset_scale=0.5):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    if rho:
        Z[:, 1] = rho * Z[:, 0] + np.sqrt(1 - rho ** 2) * Z[:, 1]
    o = offset_scale * rng.normal(size=n)
    w_true = np.r_[0.8, 0.0, 0.5, np.zeros(p - 3)]
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.0 + o + Z @ w_true)))).astype(int)
    return Z, y, o


def kkt_ok(f, X, y, o, lam):
    return f.converged and f.kkt_residual <= TOL and O.kkt(f.b, f.w, X, y, o, lam) <= TOL


@pytest.mark.parametrize("lam", [0.0, 0.002, 0.01, 0.05])
def test_converges_and_matches_reference(lam):
    X, y, o = toy(1)
    f = O.fit(X, y, o, lam)
    r = O.reference_fit(X, y, o, lam)
    assert kkt_ok(f, X, y, o, lam), (f.termination, f.kkt_residual)
    assert (f.w >= 0).all()
    assert abs(f.objective - r["objective"]) <= 1e-9
    assert np.max(np.abs((f.b + o + X @ f.w) - (r["b"] + o + X @ r["w"]))) <= 1e-4


def test_large_lambda_all_zero_weights_and_kkt_boundary():
    X, y, o = toy(2)
    f = O.fit(X, y, o, lam=10.0)
    assert kkt_ok(f, X, y, o, 10.0)
    assert np.all(f.w == 0.0)
    _, gb, gw = O.smooth(f.b, f.w, X, y, o)
    assert np.all(gw + 10.0 >= -TOL) and abs(gb) <= TOL


def test_finite_difference_gradient():
    X, y, o = toy(3)
    rng = np.random.default_rng(3)
    b, w = 0.3, np.abs(rng.normal(size=X.shape[1]))
    _, gb, gw = O.smooth(b, w, X, y, o)
    h = 1e-6
    fd_b = (O.smooth(b + h, w, X, y, o)[0] - O.smooth(b - h, w, X, y, o)[0]) / (2 * h)
    assert abs(fd_b - gb) <= 1e-8
    for j in range(X.shape[1]):
        e = np.zeros_like(w); e[j] = h
        fd = (O.smooth(b, w + e, X, y, o)[0] - O.smooth(b, w - e, X, y, o)[0]) / (2 * h)
        assert abs(fd - gw[j]) <= 1e-8


def test_constant_column_gets_zero_or_harmless_weight():
    X, y, o = toy(4)
    X = np.c_[X, np.full(len(y), 3.0)]
    tr = O.fit_transform(X)
    assert tr.zero_scale[-1] and not tr.zero_scale[:-1].any()
    Xs = tr.apply(X)
    assert np.all(Xs[:, -1] == 0.0)
    f = O.fit(Xs, y, o, 0.01)
    assert kkt_ok(f, Xs, y, o, 0.01) and f.w[-1] == 0.0


def test_strongly_correlated_columns_compare_objective_and_logits_not_coefficients():
    X, y, o = toy(5, rho=0.999)
    f = O.fit(X, y, o, 0.001)
    r = O.reference_fit(X, y, o, 0.001)
    assert kkt_ok(f, X, y, o, 0.001)
    assert abs(f.objective - r["objective"]) <= 1e-8
    assert np.max(np.abs((f.b + X @ f.w) - (r["b"] + X @ r["w"]))) <= 5e-3


def test_extreme_offsets_stable():
    X, y, o = toy(6, offset_scale=25.0)
    f = O.fit(X, y, o, 0.01)
    assert np.isfinite(f.objective) and np.isfinite(f.w).all()
    assert f.converged and f.kkt_residual <= TOL


def test_all_zero_initialization_and_warm_start_agree():
    X, y, o = toy(7)
    a = O.fit(X, y, o, 0.005)
    b = O.fit(X, y, o, 0.005, w0=np.full(X.shape[1], 2.0), b0=-3.0)
    assert kkt_ok(a, X, y, o, 0.005) and kkt_ok(b, X, y, o, 0.005)
    assert abs(a.objective - b.objective) <= 1e-10


def test_row_permutation_invariance():
    X, y, o = toy(8)
    perm = np.random.default_rng(8).permutation(len(y))
    a = O.fit(X, y, o, 0.005)
    b = O.fit(X[perm], y[perm], o[perm], 0.005)
    assert abs(a.objective - b.objective) <= 1e-10
    assert np.max(np.abs(a.w - b.w)) <= 1e-5


def test_term_column_permutation_equivalence():
    X, y, o = toy(9)
    perm = np.random.default_rng(9).permutation(X.shape[1])
    a = O.fit(X, y, o, 0.005)
    b = O.fit(X[:, perm], y, o, 0.005)
    assert np.max(np.abs(a.w[perm] - b.w)) <= 1e-5
    assert np.max(np.abs((X @ a.w) - (X[:, perm] @ b.w))) <= 1e-5


@pytest.mark.parametrize("bad", ["nan_X", "nonbinary", "neg_lambda", "nan_lambda", "misaligned", "nan_offset",
                                 "one_dim_X"])
def test_invalid_inputs_rejected(bad):
    X, y, o = toy(10)
    kw = dict(X=X, y=y, o=o, lam=0.01)
    if bad == "nan_X":
        X = X.copy(); X[0, 0] = np.nan; kw["X"] = X
    elif bad == "nonbinary":
        kw["y"] = y + 1
    elif bad == "neg_lambda":
        kw["lam"] = -0.1
    elif bad == "nan_lambda":
        kw["lam"] = float("nan")
    elif bad == "misaligned":
        kw["o"] = o[:-1]
    elif bad == "nan_offset":
        o = o.copy(); o[3] = np.inf; kw["o"] = o
    elif bad == "one_dim_X":
        kw["X"] = X[:, 0]
    with pytest.raises(O.InvalidProblem):
        O.fit(**kw)


def test_one_class_labels_unsupported():
    X, y, o = toy(11)
    with pytest.raises(O.UnsupportedProblem):
        O.fit(X, np.zeros_like(y), o, 0.01)


def test_iteration_cap_is_nonconverged():
    X, y, o = toy(12, rho=0.999)
    f = O.fit(X, y, o, 0.0, max_iter=3)
    assert not f.converged and f.termination == "max_iter_nonconverged"


def test_transform_fitted_on_training_only():
    rng = np.random.default_rng(13)
    Xtr, Xev = rng.normal(2, 3, size=(200, 3)), rng.normal(-5, 10, size=(50, 3))
    tr = O.fit_transform(Xtr)
    out = tr.apply(Xev)
    assert np.allclose(out, (Xev - Xtr.mean(0)) / np.sqrt(((Xtr - Xtr.mean(0)) ** 2).mean(0)))
    assert not np.allclose(out.mean(0), 0.0)


def test_canonical_adapter_structural_absence_vs_extraction_failure():
    dictionary = [(0, 1), (0, 2), (1, 3), (2, 3)]
    n = 5
    cols = {(2, 0): np.arange(n, dtype=float), (3, 1): np.ones(n)}
    X, mask = A.to_canonical([(2, 0), (3, 1)], cols, dictionary, n, 4)
    assert mask.tolist() == [False, True, True, False]
    assert np.all(X[:, 0] == 0) and np.all(X[:, 1] == np.arange(n)) and np.all(X[:, 2] == 1)
    with pytest.raises(A.ExtractionFailure):
        A.to_canonical([(2, 0), (3, 1)], {(2, 0): np.arange(n, dtype=float)}, dictionary, n, 4)
    with pytest.raises(A.ExtractionFailure):
        A.to_canonical([(2, 0)], {(2, 0): np.r_[np.arange(n - 1, dtype=float), np.nan]}, dictionary, n, 4)
    with pytest.raises(M.TermIdentityError):
        A.to_canonical([(0, 3)], {(0, 3): np.ones(n)}, dictionary, n, 4)


@pytest.mark.parametrize("pairs", [[(1, 1)], [(0, 1), (1, 0)], [(0, 9)], [(0, 1, 2)]])
def test_canonical_pairs_rejections(pairs):
    with pytest.raises(M.TermIdentityError):
        M.canonical_pairs(pairs, 4)


def test_position_alignment_differs_from_canonical_alignment():


    rng = np.random.default_rng(14)
    n = 600
    a_pairs, b_pairs = [(0, 1), (2, 3)], [(2, 3), (4, 5)]
    t = {p: rng.normal(size=n) for p in [(0, 1), (2, 3), (4, 5)]}
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * t[(2, 3)] - 0.5)))).astype(int)
    dictionary = A.full_universe(6)
    half = n // 2
    Xa, _ = A.to_canonical(a_pairs, {p: t[p][:half] for p in a_pairs}, dictionary, half, 6)
    Xb, _ = A.to_canonical(b_pairs, {p: t[p][half:] for p in b_pairs}, dictionary, n - half, 6)
    Xc = np.vstack([Xa, Xb])
    pos = np.vstack([np.c_[t[(0, 1)][:half], t[(2, 3)][:half]], np.c_[t[(2, 3)][half:], t[(4, 5)][half:]]])
    fc = O.fit(Xc, y, None, 0.002)
    fp = O.fit(pos, y, None, 0.002)
    k = dictionary.index((2, 3))
    assert fc.converged and fp.converged
    assert fc.w[k] > 0.5
    assert np.max(fp.w) < fc.w[k]



@pytest.mark.parametrize("bad_dict", [[(0, 1), (1, 0)], [(0, 1), (2, 2)], [(0, 1), (0, 99)], [(0, 1), (1, 0, 2)],
                                      [(1, 0)]])
def test_adapter_rejects_invalid_dictionary(bad_dict):
    with pytest.raises(M.TermIdentityError):
        A.to_canonical([(0, 1)], {(0, 1): np.ones(4)}, bad_dict, 4, 3)


@pytest.mark.parametrize("pairs", [[(1.7, 2.2)], [("1", "3")], [(True, 2)]])
def test_non_integral_positions_rejected(pairs):
    with pytest.raises(M.TermIdentityError):
        M.canonical_pairs(pairs, 4)


def test_separable_lambda_zero_flagged_nonconverged():
    rng = np.random.default_rng(21)
    x = rng.normal(size=200)
    y = (x > 0).astype(int)
    f = O.fit(x[:, None], y, None, 0.0)
    assert not f.converged and f.termination == "separable_no_finite_optimum"
    assert not O.separable(*toy(24)[:2])
    g = O.fit(x[:, None], y, None, 0.01)
    assert g.converged and g.kkt_residual <= TOL


def test_zero_scale_enforced_on_evaluation_rows():
    Xtr = np.c_[np.random.default_rng(22).normal(size=50), np.full(50, 1e6)]
    tr = O.fit_transform(Xtr)
    assert tr.zero_scale.tolist() == [False, True]
    Xev = np.c_[np.zeros(5), np.full(5, 1e6 + 35.0)]
    assert np.all(tr.apply(Xev)[:, 1] == 0.0)


def test_lambda_numeric_types():
    X, y, o = toy(23)
    assert O.fit(X, y, o, np.float32(0.01)).converged
    assert O.fit(X, y, o, np.int64(1)).converged
    with pytest.raises(O.InvalidProblem):
        O.fit(X, y, o, True)
