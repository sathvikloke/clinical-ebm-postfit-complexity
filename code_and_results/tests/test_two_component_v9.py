import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from ecg_two_component_v9 import common as C
from ecg_two_component_v9 import pipeline as P
from ecg_two_component_v9 import solver as S
from ecg_two_component_v9.synthetic import corruption_suite, synthetic_env


def _data(n=600, seed=0, sep=1.0):
    rng = np.random.default_rng(seed)
    M = rng.normal(0.3, 1.4, n)
    I = 0.5 * M + rng.normal(-0.2, 0.7, n)
    y = (rng.random(n) < expit(sep * (0.8 * M + 0.4 * I - 0.5))).astype(np.int64)
    return M + I, I, y


def test_gradient_and_hessian_match_finite_differences_and_sign_reversal_fails():
    z, I, y = _data()
    F = np.column_stack([z - I, I])
    T, _ = S.smoothed_targets(y)
    mu, sc = S.standardize(F)
    X = S.design(F, mu, sc)
    rng = np.random.default_rng(3)
    for _ in range(4):
        th = rng.normal(0, 0.7, 3)
        h = 1e-6
        fd = np.array([(S.objective(X, T, th + h * e) - S.objective(X, T, th - h * e)) / (2 * h) for e in np.eye(3)])
        g = S.gradient(X, T, th)
        assert np.allclose(fd, g, rtol=1e-6, atol=1e-5)
        assert not np.allclose(fd, -g, rtol=1e-6, atol=1e-5)
        v = rng.normal(size=3)
        hv = (S.gradient(X, T, th + h * v) - S.gradient(X, T, th - h * v)) / (2 * h)
        assert np.allclose(S.hessian(X, th) @ v, hv, rtol=1e-6, atol=1e-5)


def test_positive_logit_convention():
    z, I, y = _data(sep=2.0)
    rec, eta = S.fit_head(z[:, None], y)
    assert rec["theta"][1] > 0 and rec["theta_raw"][1] > 0
    assert np.corrcoef(eta, z)[0, 1] > 0.999


def test_standardization_round_trip_and_shifted_evaluation_uses_training_transform():
    z, I, y = _data()
    F = np.column_stack([(z - I) * 50 + 200, I * 0.01 - 3])
    rec, eta = S.fit_head(F, y)
    assert rec["raw_check_pass"]
    Fe = F[:50] + np.array([10.0, 0.5])
    Xe = S.design(Fe, np.asarray(rec["mean"]), np.asarray(rec["scale"]))
    raw = np.asarray(rec["theta_raw"])
    assert np.allclose(Xe @ np.asarray(rec["theta"]), raw[0] + Fe @ raw[1:], rtol=1e-12, atol=1e-10)
    mu2, _ = S.standardize(Fe)
    assert not np.allclose(mu2, rec["mean"])


def test_main_component_is_total_minus_pair_not_total():
    z = np.array([1.0, 2.0, -0.5])
    I = np.array([0.4, -1.0, 0.25])
    F, _ = S.features("free", None, z, I)
    assert np.array_equal(F[:, 0], z - I) and not np.array_equal(F[:, 0], z)
    assert np.array_equal(F[:, 1], I)


def test_exact_versus_clipped_scores_and_alpha_one_copy():
    z = np.array([-2.0, 0.3, 4.0, 40.0, -41.0])
    I = np.array([0.5, -0.2, 1.0, 3.0, -2.0])
    for a in C.ALPHAS:
        s = S.scalar_exact(z, I, a)
        u, diag = S.scalar_clipped(z, I, a)
        assert np.allclose(s[:3], u[:3], atol=1e-10)
        assert abs(u[3]) < 35 and abs(s[3]) > 36 and abs(u[4]) < 35
        assert diag["n_clipped_high"] >= 1 and diag["n_clipped_low"] >= 1
    s1 = S.scalar_exact(z, I, 1.0)
    assert np.array_equal(s1, z) and s1 is not z
    assert np.isclose(S.scalar_clipped(np.array([40.0]), np.array([0.0]), 1.0)[0][0], np.log((1 - 1e-15) / 1e-15),
                      rtol=1e-3)


def test_rank_gate_constant_feature_and_exact_dependence():
    z, I, y = _data()
    M = z - I
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(np.column_stack([M, np.full_like(M, 2.0)]), y)
    assert e.value.category == "RANK_UNIDENTIFIED"
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(np.column_stack([M, 2 * M + 1]), y)
    assert e.value.category == "RANK_UNIDENTIFIED"
    rng = np.random.default_rng(5)
    noise = rng.normal(size=len(M))
    noise -= noise.mean()
    for eps, unsupported in ((1e-14, True), (1e-6, False)):
        F = np.column_stack([M, M + eps * noise])
        try:
            S.fit_head(F, y)
            got = False
        except S.Unsupported as u:
            got = u.category == "RANK_UNIDENTIFIED"
        if unsupported:
            assert got
        else:
            mu, sc = S.standardize(F)
            sv = S.singular_values(S.design(F, mu, sc))
            assert sv.min() > 1e-12 * sv.max()
    rec, _ = S.fit_head(np.column_stack([M, 0.9 * M + 0.3 * rng.normal(size=len(M))]), y)
    assert rec["converged"]


def test_separable_data_converges_with_smoothed_targets():
    x = np.linspace(-3, 3, 200)
    y = (x > 0).astype(np.int64)
    rec, eta = S.fit_head(x[:, None], y)
    assert rec["converged"] and np.isfinite(rec["theta"]).all()
    T, _ = S.smoothed_targets(y)
    assert np.all(T > 0) and np.all(T < 1)


def test_imbalance_targets_and_single_class_failure():
    y = np.array([1] * 3 + [0] * 97)
    T, c = S.smoothed_targets(y)
    assert c == {"n1": 3, "n0": 97, "t_pos": 4 / 5, "t_neg": 1 / 99}
    assert np.all(T[:3] == 4 / 5) and np.all(T[3:] == 1 / 99)
    with pytest.raises(S.Unsupported) as e:
        S.smoothed_targets(np.zeros(10, int))
    assert e.value.category == "SINGLE_CLASS_SUPPORT"


def test_matches_independent_reference_optimizer():
    z, I, y = _data(n=800, seed=11)
    F = np.column_stack([z - I, I])
    rec, eta = S.fit_head(F, y)
    T, _ = S.smoothed_targets(y)
    A = np.column_stack([np.ones(len(z)), F])

    def f(b):
        e = A @ b
        return np.sum(T * np.logaddexp(0, -e) + (1 - T) * np.logaddexp(0, e)), A.T @ (expit(e) - T)
    r = minimize(f, np.zeros(3), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 10000})
    assert np.abs(f(r.x)[1]).max() < 1e-5
    assert abs(r.fun - rec["objective"]) <= 1e-8 * abs(r.fun)
    assert np.allclose(expit(A @ r.x), expit(eta), atol=1e-6)
    assert rec["ginf_sum"] <= 1e-8 and rec["decrement_sq_mean"] <= 1e-12


def test_intercept_initialization_is_stationary_in_intercept():
    z, I, y = _data()
    T, _ = S.smoothed_targets(y)
    ref = S.intercept_reference(T)
    X = np.column_stack([np.ones(len(T)), (z - z.mean()) / z.std()])
    g = S.gradient(X, T, np.array([ref["b0"], 0.0]))
    assert abs(g[0]) < 1e-9


def test_forced_failures(monkeypatch):
    z, I, y = _data()
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(z[:, None], y, max_iter=0)
    assert e.value.category == "ITERATION_CAP" and e.value.state["termination"] == "ITERATION_CAP"
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(np.where(np.arange(len(z)) == 0, np.nan, z)[:, None], y)
    assert e.value.category == "NONFINITE_SOURCE"
    zn = np.where(np.arange(len(z)) == 0, np.nan, z)
    for fam, a in (("free", None), ("exact", 0.5), ("clipped", 0.5), ("clipped", 1.0)):
        with pytest.raises(S.Unsupported) as e:
            S.features(fam, a, zn, I)
        assert e.value.category == "NONFINITE_SOURCE"
    orig = S.objective
    calls = {"n": 0}

    def bad(X, T, th):
        calls["n"] += 1
        return orig(X, T, th) if calls["n"] == 1 else float("inf")
    monkeypatch.setattr(S, "objective", bad)
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(z[:, None], y)
    assert e.value.category == "LINE_SEARCH_EXHAUSTED" and e.value.state["line_search_trials"] == 32
    monkeypatch.setattr(S, "objective", orig)
    monkeypatch.setattr(S, "hessian", lambda X, th: -np.eye(X.shape[1]))
    with pytest.raises(S.Unsupported) as e:
        S.fit_head(z[:, None], y)
    assert e.value.category == "NONPOSITIVE_HESSIAN"


def test_roundoff_acceptance_requires_gradient_improvement():
    L = 1000.0
    slack = 16 * S.EPS * L
    tiny_up = L + slack / 2
    gd = -slack
    assert S.accept_step(L, L - 1.0, -1.0, 1.0, 1.0, lambda: np.ones(2)) == "armijo"
    assert S.accept_step(L, tiny_up, gd, 1.0, 1e-6, lambda: np.full(2, 1e-7)) == "roundoff_resolution"
    assert S.accept_step(L, tiny_up, gd, 1.0, 1e-6, lambda: np.full(2, 2e-6)) is None
    assert S.accept_step(L, L + 2 * slack, gd, 1.0, 1e-6, lambda: np.full(2, 1e-7)) is None
    assert S.accept_step(L, tiny_up, -1.0, 1.0, 1e-6, lambda: np.full(2, 1e-7)) is None


def test_cutoff_ties_constant_probability_and_sentinel():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 0, 0, 0])
    p = np.array([0.1, 0.2, 0.2, 0.2, 0.3, 0.8, 0.8, 0.05, 0.15, 0.25])
    r = P.cutoff_record(y, p)
    cut = float(r["cutoff_repr"])
    assert repr(cut) == r["cutoff_repr"] and r["train_specificity"] >= 0.9
    neg = p[y == 0]
    assert np.mean(neg < cut) >= 0.9 and all(np.mean(neg < c) < 0.9 for c in np.unique(p) if c < cut)
    rc = P.cutoff_record(y, np.full(10, 0.3))
    assert rc["is_no_positive_sentinel"] and float(rc["cutoff_repr"]) == np.nextafter(0.3, np.inf)
    assert rc["train_positive"] == 0
    r1 = P.cutoff_record(np.array([0, 1, 0]), np.array([0.2, 1.0, 1.0]))
    assert float(r1["cutoff_repr"]) > 1.0 and r1["is_no_positive_sentinel"]


def test_freeze_gates(tmp_path):
    env = synthetic_env(tmp_path / "g", n_full=1, n_half=1)
    P.intake(env)
    with pytest.raises(C.IntegrityError):
        P.fit(env)
    P.freeze(env, None)
    with pytest.raises(C.IntegrityError):
        P.export(env)
    P.fit(env)
    P.freeze_heads(env)
    with pytest.raises(C.IntegrityError):
        P.fit(env)


def test_synthetic_package_nesting_and_corruption_suite(tmp_path):
    out = corruption_suite(tmp_path)
    assert out["clean_verify_pass"] and out["clean_seal_pass"], out
    bad = [c for c in out["cases"] if not c["detected_as_intended"]]
    assert not bad, bad
    env = synthetic_env(tmp_path / "base")
    for info in P.read_registry(env):
        tr = C.read(P.ctx_dir(env, info["context_id"]) / "training.json")
        assert tr["nesting_pass"] and tr["context_status"] == "COMPLETE"
        assert all(v["pass"] for v in tr["checks"]["embedded_exact_on_free"].values())


class FakeEBM:
    term_features_ = [(0,), (1,), (0, 1)]
    intercept_ = np.array([-0.4])

    def eval_terms(self, X):
        return np.column_stack([0.7 * X[:, 0], -0.3 * X[:, 1], 0.2 * X[:, 0] * X[:, 1]])

    def decision_function(self, X):
        return self.intercept_[0] + self.eval_terms(X).sum(axis=1)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


def test_parent_scoring_path_records_events_and_reload_check(tmp_path, monkeypatch):
    import joblib
    from ecg_two_component_v9 import sources as SRC
    mp = tmp_path / "model.joblib"
    joblib.dump(FakeEBM(), mp)
    X = np.random.default_rng(0).normal(size=(20, 2))
    keys = np.array([f"k:{i}" for i in range(20)])
    monkeypatch.setattr(SRC, "_public_matrix", lambda self, info: (keys, X))

    class Fake:
        def contexts(self):
            return ["lane/full/r1/f0", "lane/full/r1/f1"]
    env = synthetic_env(tmp_path / "e", n_full=1, n_half=0)
    info = {"context_id": "lane/full/r1/f0", "parent_model_path": str(mp), "parent_model_sha256": C.filehash(mp),
            "eval_kind": "v8_transport_parent", "n_eval": 20}
    out = SRC._public_evaluation(Fake(), env, info)
    assert np.allclose(out["z_base"], FakeEBM().decision_function(X)) and out["receipt"]["n_pairs"] == 1
    assert np.allclose(out["I_raw"], 0.2 * X[:, 0] * X[:, 1])
    rc = C.read(env.p("private/contexts", C.slug("lane/full/r1/f0"), "scoring/reload_check.json"))
    assert rc["identical"]
    ev = [__import__("json").loads(x)["event"] for x in env.p("events.jsonl").read_text().splitlines()]
    assert {"parent_scoring_start", "parent_scoring_finish", "reload_check_start", "reload_check_finish"} <= set(ev)
