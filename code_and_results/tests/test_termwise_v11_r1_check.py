import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ecg_termwise_v11_r1 import check as C


def _data(seed=0, n=60, q=4):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, q))
    Z[:, -1] = 0.5
    y = (rng.random(n) < expit(0.3 + Z[:, 0])).astype(np.float64)
    return Z, y


def test_objective_and_gradient_match_finite_differences():
    Z, y = _data()
    const = C.constant_mask(Z)
    assert const.tolist() == [False, False, False, True]
    b, beta, lam = 0.1, np.array([0.3, 0.0, 0.2, 0.0]), 0.01
    gb, g = C.gradient(b, beta, Z, y, lam)
    h = 1e-6
    fb = (C.objective(b + h, beta, Z, y, lam) - C.objective(b - h, beta, Z, y, lam)) / (2 * h)
    assert abs(fb - gb) < 1e-8
    for j in range(3):
        e = np.zeros(4)
        e[j] = h
        fd = (C.objective(b, beta + e, Z, y, lam) - C.objective(b, beta - e, Z, y, lam)) / (2 * h)
        assert abs(fd - g[j]) < 1e-8


def test_exact_zero_with_positive_gradient_passes_literal_kkt():
    Z, y = _data()
    const = C.constant_mask(Z)
    b0 = C.analytic_b0(y)
    lam = C.lambda_max(Z, y, const) * 1.5
    cert = C.certificate(b0, np.zeros(4), Z, y, lam, const)
    assert cert["g_b_abs"] < 1e-12
    assert cert["inactive_dual_violation"] == 0.0
    assert cert["n_active"] == 0
    assert cert["passes"]


def test_tiny_positive_coefficient_with_nonzero_gradient_fails_literal_kkt():
    Z, y = _data()
    const = C.constant_mask(Z)
    b0 = C.analytic_b0(y)
    lam = C.lambda_max(Z, y, const) * 1.5
    beta = np.zeros(4)
    beta[1] = 1e-14
    cert = C.certificate(b0, beta, Z, y, lam, const)
    assert cert["n_active"] == 1
    assert cert["n_tiny_positive_diagnostic"] == 1
    assert cert["active_stationarity"] > 1e-7
    assert not cert["kkt_pass"] and not cert["passes"]


def test_infeasible_constant_and_nonfinite_fail():
    Z, y = _data()
    const = C.constant_mask(Z)
    b0 = C.analytic_b0(y)
    lam = C.lambda_max(Z, y, const) * 1.5
    nz = np.zeros(4)
    nz[3] = 1e-300
    assert not C.certificate(b0, nz, Z, y, lam, const)["constants_zero"]
    neg = np.zeros(4)
    neg[0] = -1e-300
    assert not C.certificate(b0, neg, Z, y, lam, const)["feasible"]
    bad = np.zeros(4)
    bad[0] = np.nan
    assert not C.certificate(b0, bad, Z, y, lam, const)["passes"]


def test_objective_agreement_threshold_and_admission():
    Z, y = _data()
    const = C.constant_mask(Z)
    b0 = C.analytic_b0(y)
    lam = C.lambda_max(Z, y, const) * 2.0
    prim = (b0, np.zeros(4))
    same = C.evaluate_reference(Z, y, lam, const, prim, (b0, np.zeros(4)), Zv=Z[:10])
    assert same["passes"] and same["objective_agree"] and same["objective_abs_diff"] == 0.0
    assert same["v0_prob_max_abs_diff"] == 0.0 and not same["implementation_dependence"]
    shifted = C.evaluate_reference(Z, y, lam, const, prim, (b0 + 1e-3, np.zeros(4)))
    assert shifted["objective_abs_diff"] > 1e-8
    assert not shifted["objective_agree"] and not shifted["passes"]
    worse_primary = C.evaluate_reference(Z, y, lam, const, (b0 + 1e-3, np.zeros(4)), (b0, np.zeros(4)))
    assert worse_primary["primary_optimality_flag"] and not worse_primary["passes"]
    missing = C.evaluate_reference(Z, y, lam, const, prim, None)
    assert not missing["passes"]
    assert C.admission({"c0_k16": same, "c0_k32": same, "final": same})
    assert not C.admission({"c0_k16": same, "c0_k32": shifted, "final": same})
    assert not C.admission({"c0_k16": same, "final": same})


def test_selection_tie_rule_picks_smallest_k():
    S = np.array([[3.0, 2.0, 2.0 + 1e-13, 2.5], [3.0, 2.0, 2.0, 2.5]])
    r = C.select_k(S, [10, 10])
    assert r["tie_set"] == [1, 2] and r["selected_k"] == 1


def test_export_coefficient_application_and_probability_check(tmp_path):
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(7, 3))
    head = np.array([0.2, 0.5, 0.0, 1.25])
    logit = C.apply_head(head[0], head[1:], Z)
    assert np.max(np.abs(logit - (0.2 + Z @ head[1:]))) == 0.0
    prob = expit(logit)
    d = tmp_path / "private" / "contexts" / "a__b" / "export"
    d.mkdir(parents=True)
    p = d / "a__b__TERMWISE_NNL1_LOCAL.parquet"
    pd.DataFrame({"context_id": ["a/b"] * 7, "row_key": [str(i) for i in range(7)], "logit": logit,
                  "probability": prob}).to_parquet(p)
    C.install_guards([tmp_path])
    try:
        df = pd.read_parquet(p, columns=C.EXPORT_COLS)
        assert float(np.max(np.abs(df["logit"].to_numpy() - logit))) <= C.LOGIT_TOL
        assert float(np.max(np.abs(expit(df["logit"].to_numpy()) - df["probability"].to_numpy()))) <= C.PROB_TOL
        with pytest.raises(C.ForbiddenCall):
            pd.read_parquet(tmp_path / "eval_labels.parquet", columns=["row_key", "label"])
        assert C.COUNTERS["forbidden_reads"] >= 1
    finally:
        C.restore_guards()


def test_guards_raise_on_optimizer_and_model_load():
    before = dict(C.COUNTERS)
    C.install_guards()
    try:
        import scipy.optimize as so
        with pytest.raises(C.ForbiddenCall):
            so.minimize(lambda x: float(x[0] ** 2), np.array([1.0]), method="TNC")
        from scipy.optimize import minimize
        with pytest.raises(C.ForbiddenCall):
            minimize(lambda x: float(x[0] ** 2), np.array([1.0]))
        import joblib
        with pytest.raises(C.ForbiddenCall):
            joblib.load("model.joblib")
        import pickle
        with pytest.raises(C.ForbiddenCall):
            pickle.loads(b"")
        with pytest.raises(C.ForbiddenCall):
            pd.read_csv("x.csv")
    finally:
        C.restore_guards()
    assert C.COUNTERS["optimizer_calls"] - before["optimizer_calls"] == 2
    assert C.COUNTERS["model_loads"] - before["model_loads"] == 2
    import scipy.optimize as so
    assert so.minimize.__name__ == "minimize"


def test_train_inputs_read_allowed_with_training_columns(tmp_path):
    p = tmp_path / "train_inputs.parquet"
    pd.DataFrame({"row_key": ["a", "b"], "row": [1, 0], "cal_fold": [0, 1], "label": [1, 0],
                  "z_base": [0.1, 0.2]}).to_parquet(p)
    C.install_guards([tmp_path])
    try:
        df = pd.read_parquet(p, columns=list(C.TRAIN_COLS))
        assert list(df.columns) == list(C.TRAIN_COLS)
        with pytest.raises(C.ForbiddenCall):
            pd.read_parquet(p)
    finally:
        C.restore_guards()


def test_write_exclusive_refuses_overwrite(tmp_path):
    out = tmp_path / "r.json"
    h = C.write_exclusive(out, {"a": np.float64(1.0), "b": np.bool_(True)})
    assert len(h) == 64 and json.loads(out.read_text()) == {"a": 1.0, "b": True}
    with pytest.raises(FileExistsError):
        C.write_exclusive(out, {"a": 2})
    assert C.main(["--phase", "references", "--out", str(out)]) == 3
