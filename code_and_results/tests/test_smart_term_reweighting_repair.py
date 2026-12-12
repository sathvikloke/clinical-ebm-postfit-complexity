




from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from ecg_smart_term_reweighting_prototype import optimizer as O

SRC = str(Path(__file__).resolve().parents[1] / "src")


def toy(seed=3, n=80, p=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ np.r_[1.0, 0.0, 0.5][:p] - 0.3)))).astype(int)
    o = 0.1 * rng.normal(size=n)
    return X, y, o



@pytest.mark.parametrize("bad", ["float('nan')", "float('inf')"])
def test_nonfinite_step0_terminates_with_argument_error(bad):
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {SRC!r})
        import numpy as np
        from ecg_smart_term_reweighting_prototype import optimizer as O
        rng = np.random.default_rng(3)
        X = rng.normal(size=(80, 3)); y = (rng.random(80) < 0.4).astype(int)
        try:
            O.fit(X, y, None, 0.01, step0={bad})
        except O.InvalidProblem as e:
            print("INVALID", e); sys.exit(0)
        print("RETURNED"); sys.exit(3)
    """)
    cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0 and cp.stdout.startswith("INVALID"), (cp.returncode, cp.stdout, cp.stderr[-400:])



@pytest.mark.parametrize("kw", [
    dict(step0=0.0), dict(step0=-1.0), dict(step0=True), dict(step0="1"), dict(step0=None), dict(step0=[1.0]),
    dict(b0=float("nan")), dict(b0=float("inf")), dict(b0=True), dict(b0="0"), dict(b0=None),
    dict(tol=float("nan")), dict(tol=0.0), dict(tol=-1e-7), dict(tol=float("inf")), dict(tol=False),
    dict(max_iter=True), dict(max_iter=2.5), dict(max_iter=0), dict(max_iter=-3), dict(max_iter="10"),
    dict(max_iter=np.float64(10)),
    dict(max_backtracks=0), dict(max_backtracks=True), dict(max_backtracks=1.0),
])
def test_invalid_scalar_controls_rejected_before_iteration(kw):
    X, y, o = toy()
    with pytest.raises(O.InvalidProblem):
        O.fit(X, y, o, 0.01, **kw)


@pytest.mark.parametrize("w0", [
    [0.5], [0.5, 0.5, 0.5, 0.5], [[0.5, 0.5, 0.5]], [0.5, float("nan"), 0.5], [0.5, float("inf"), 0.5],
    [True, False, True], ["1", "0", "1"], [0.5, None, 0.5], np.array([1 + 0j, 0, 0]), 0.5, [],
])
def test_invalid_w0_rejected(w0):
    X, y, o = toy()
    with pytest.raises(O.InvalidProblem):
        O.fit(X, y, o, 0.01, w0=w0)


def test_validation_precedes_lambda_zero_precheck():

    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {SRC!r})
        import numpy as np
        from ecg_smart_term_reweighting_prototype import optimizer as O
        rng = np.random.default_rng(3)
        X = rng.normal(size=(80, 3)); y = (rng.random(80) < 0.4).astype(int)
        try:
            O.fit(X, y, None, 0.0, step0=float('nan'))
        except O.InvalidProblem as e:
            print("INVALID", e); sys.exit(0)
        print("RETURNED"); sys.exit(3)
    """)
    cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0 and cp.stdout.startswith("INVALID"), (cp.returncode, cp.stdout, cp.stderr[-400:])


def test_valid_numeric_controls_accepted():
    X, y, o = toy()
    ref = O.fit(X, y, o, 0.01)
    assert ref.converged and not ref.warm_start_projected
    for kw in (dict(step0=np.float32(1.0)), dict(step0=2), dict(b0=np.int64(0)), dict(tol=np.float64(1e-7)),
               dict(max_iter=np.int64(5000)), dict(w0=np.zeros(3, dtype=np.int32)), dict(w0=(0.0, 0.0, 0.0))):
        f = O.fit(X, y, o, 0.01, **kw)
        assert f.converged and f.kkt_residual <= 1e-7, kw
        assert abs(f.objective - ref.objective) <= 1e-10, kw


def test_negative_finite_warm_start_projected_and_recorded():
    X, y, o = toy()
    f = O.fit(X, y, o, 0.01, w0=[-1.0, 0.5, 0.5])
    assert f.warm_start_projected and f.converged and (f.w >= 0).all()
    g = O.fit(X, y, o, 0.01, w0=[0.0, 0.5, 0.5])
    assert not g.warm_start_projected and abs(f.objective - g.objective) <= 1e-10


def test_valid_inputs_unchanged_versus_reference():
    X, y, o = toy()
    f = O.fit(X, y, o, 0.01)
    r = O.reference_fit(X, y, o, 0.01)
    assert f.converged and abs(f.objective - r["objective"]) <= 1e-9



def test_backtracking_cap_returns_nonconverged_status():
    X, y, o = toy()
    f = O.fit(X, y, o, 0.01, step0=1e6, max_backtracks=1)
    assert not f.converged and f.termination == "backtracking_limit_nonconverged"
    assert np.isfinite(f.b) and np.isfinite(f.w).all()


def test_default_backtracking_cap_never_preempts_underflow_for_huge_finite_step0():
    X, y, o = toy()
    f = O.fit(X, y, o, 0.01, step0=1e300)
    assert f.converged, f.termination


def test_nonfinite_smooth_state_reported(monkeypatch):
    X, y, o = toy()
    real = O.smooth
    calls = {"n": 0}

    def poisoned(b, w, X_, y_, o_):
        calls["n"] += 1
        loss, gb, gw = real(b, w, X_, y_, o_)
        return (loss, float("nan"), gw) if calls["n"] >= 5 else (loss, gb, gw)
    monkeypatch.setattr(O, "smooth", poisoned)
    f = O.fit(X, y, o, 0.01)
    assert not f.converged and f.termination == "nonfinite_numerical_state"



class _Res:
    def __init__(self, status, fun, x=None):
        self.status, self.fun, self.x, self.message = status, fun, x, f"stub {status}"
        self.success = status == 0


def _stub(monkeypatch, res):
    import scipy.optimize
    monkeypatch.setattr(scipy.optimize, "linprog", lambda *a, **k: res)


@pytest.mark.parametrize("status", [1, 2, 3, 4])
def test_unsuccessful_lp_is_indeterminate_not_nonseparable(monkeypatch, status):
    X, y, o = toy()
    _stub(monkeypatch, _Res(status, float("nan")))
    chk = O.separability_check(X, y)
    assert chk.verdict == "indeterminate" and chk.solver_status == status
    with pytest.raises(O.SeparabilityCheckFailed):
        O.separable(X, y)
    f = O.fit(X, y, o, 0.0)
    assert not f.converged and f.termination == "separability_precheck_indeterminate"
    assert f.precheck == "indeterminate"


def test_lp_success_zero_optimum_is_certified_nonseparable(monkeypatch):
    X, y, o = toy()
    _stub(monkeypatch, _Res(0, -0.0))
    chk = O.separability_check(X, y)
    assert chk.verdict == "not_separable"
    assert O.separable(X, y) is False


def test_lp_success_nonfinite_optimum_is_indeterminate(monkeypatch):
    X, y, o = toy()
    _stub(monkeypatch, _Res(0, float("nan")))
    assert O.separability_check(X, y).verdict == "indeterminate"


def test_lp_success_positive_optimum_requires_verified_direction(monkeypatch):
    X, y, o = toy()
    n, p = X.shape
    _stub(monkeypatch, _Res(0, -5.0, x=None))
    assert O.separability_check(X, y).verdict == "indeterminate"
    bogus = np.r_[1.0, np.zeros(p), np.ones(n)]
    _stub(monkeypatch, _Res(0, -float(n), x=bogus))
    assert O.separability_check(X, y).verdict == "indeterminate"


def test_real_lp_fixtures_unchanged():
    rng = np.random.default_rng(21)
    x = rng.normal(size=200)
    ysep = (x > 0).astype(int)
    chk = O.separability_check(x[:, None], ysep)
    assert chk.verdict == "separable" and chk.solver_status == 0
    f = O.fit(x[:, None], ysep, None, 0.0)
    assert not f.converged and f.termination == "separable_no_finite_optimum" and f.precheck == "separable"
    X, y, o = toy()
    assert O.separability_check(X, y).verdict == "not_separable"
    g = O.fit(X, y, o, 0.0)
    assert g.converged and g.precheck == "not_separable"
    assert O.fit(X, y, o, 0.01).precheck is None



@pytest.mark.parametrize("scale", [1e-12, 1e-10, 1e-8, 1e-6, 1.0, 1e6])
def test_separability_verdict_is_scale_invariant(scale):
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    y = (x > 0).astype(int)
    X = (x * scale)[:, None]
    assert O.separability_check(X, y).verdict == "separable"
    f = O.fit(X, y, None, 0.0)
    assert not f.converged and f.termination == "separable_no_finite_optimum"


@pytest.mark.parametrize("scale", [1e-10, 1e-6, 1e6])
@pytest.mark.parametrize("seed", range(6))
def test_overlapping_data_not_separable_at_extreme_scales(scale, seed):
    rng = np.random.default_rng(100 + seed)
    X = rng.normal(size=(300, 2)) * scale
    y = (rng.random(300) < 0.4).astype(int)
    assert O.separability_check(X, y).verdict == "not_separable"


def test_bogus_intercept_direction_rejected_for_large_X(monkeypatch):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(50, 2)) * 1e6
    y = (rng.random(50) < 0.5).astype(int)
    assert O.separability_check(X, y).verdict == "not_separable"
    _stub(monkeypatch, _Res(0, -1.0, x=np.r_[0.05, np.zeros(2), np.zeros(50)]))
    assert O.separability_check(X, y).verdict == "indeterminate"


@pytest.mark.parametrize("kw", [dict(step0=10 ** 400), dict(b0=10 ** 400), dict(tol=10 ** 400)])
def test_huge_python_ints_rejected(kw):
    X, y, o = toy()
    with pytest.raises(O.InvalidProblem):
        O.fit(X, y, o, 0.01, **kw)


def test_complex_or_string_X_and_o_rejected():
    X, y, o = toy()
    with pytest.raises(O.InvalidProblem):
        O.fit(X + 1e3j, y, o, 0.01)
    with pytest.raises(O.InvalidProblem):
        O.fit(X.astype(str), y, o, 0.01)
    with pytest.raises(O.InvalidProblem):
        O.fit(X, y, o.astype(complex), 0.01)
    with pytest.raises(O.InvalidProblem):
        O.fit(X.astype(object), y, o, 0.01)
    assert O.fit(X > 0, y, o, 0.01).converged


def test_step_underflow_status_reachable():
    X, y, o = toy()
    f = O.fit(X * 1e200, y, None, 0.01)
    assert not f.converged and f.termination == "step_underflow"
