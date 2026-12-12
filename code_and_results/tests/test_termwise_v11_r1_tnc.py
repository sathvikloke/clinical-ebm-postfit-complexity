import json
from pathlib import Path

import numpy as np
import pytest

from ecg_termwise_v11_r1 import base as B
from ecg_termwise_v11_r1 import refs as R
from ecg_termwise_v11_r1 import tnc as T


def _design(n=50, q=5, seed=0):
    r = np.random.default_rng(seed)
    Z = r.normal(size=(n, q))
    y = (r.random(n) < 1 / (1 + np.exp(-Z[:, 0]))).astype(float)
    return Z, y


def test_value_matches_naive_and_gradient_finite_difference():
    Z, y = _design()
    b, beta, lam = 0.3, np.abs(np.random.default_rng(1).normal(size=5)) * 0.2, 0.01
    p = 1 / (1 + np.exp(-(b + Z @ beta)))
    naive = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + lam * beta.sum()
    assert abs(T.value(b, beta, Z, y, lam) - naive) < 1e-12
    gb, g = T.grad(b, beta, Z, y, lam)
    h = 1e-6
    assert abs(gb - (T.value(b + h, beta, Z, y, lam) - T.value(b - h, beta, Z, y, lam)) / (2 * h)) < 1e-7
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        fd = (T.value(b, beta + e, Z, y, lam) - T.value(b, beta - e, Z, y, lam)) / (2 * h)
        assert abs(g[j] - fd) < 1e-7


def test_stable_loss_at_extremes():
    eta = np.array([800.0, -800.0, 800.0, -800.0])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    out = T.nll_terms(eta, y)
    assert np.all(np.isfinite(out)) and out[0] == 0.0 and out[1] == 0.0 and out[2] == 800.0 and out[3] == 800.0


def test_independent_of_producer_objective():
    src = Path(T.__file__).read_text()
    assert "ecg_termwise_v11 import objective" not in src and "from ecg_termwise_v11" not in src


def test_tiny_positive_coefficient_fails_literal_kkt():
    Z, y = _design()
    const = T.const_columns(Z)
    lam = 10.0
    b = T.intercept_start(y)
    beta = np.zeros(5)
    ok = T.certificate(b, beta, Z, y, lam, const)
    assert ok["max_violation"] <= 1e-7
    beta[2] = 1e-14
    bad = T.certificate(b, beta, Z, y, lam, const)
    assert bad["active_stationarity"] > 1.0 and bad["max_violation"] > 1e-7
    assert bad["n_positive_le_1e-12"] == 1


def test_negative_and_constant_infeasible():
    Z, y = _design()
    Z[:, 3] = 2.0
    const = T.const_columns(Z)
    beta = np.zeros(5)
    beta[0] = -1e-300
    assert not T.certificate(0.0, beta, Z, y, 0.1, const)["feasible"]
    beta = np.zeros(5)
    beta[3] = 1e-3
    assert not T.certificate(0.0, beta, Z, y, 0.1, const)["constants_zero"]


def test_gates_objective_agreement_and_flag():
    Z, y = _design()
    const = T.const_columns(Z)
    lam = 10.0
    b = T.intercept_start(y)
    beta = np.zeros(5)
    J = T.value(b, beta, Z, y, lam)
    assert T.gates(b, beta, Z, y, lam, const, J, J)["passes"]
    g = T.gates(b, beta, Z, y, lam, const, J, J - 2e-8)
    assert not g["passes"] and g["failure_category"] == "OBJECTIVE_DISAGREEMENT"
    g = T.gates(b, beta, Z, y, lam, const, J, J + 2e-8)
    assert g["failure_category"] == "OBJECTIVE_DISAGREEMENT" and g["primary_optimality_flag"]
    g = T.gates(b, beta, Z, y, lam, const, J - 1e-9, J)
    assert g["failure_category"] == "OBJECTIVE_INCREASE"


def test_duplicate_columns_p_gt_n_certificate():
    Z, y = _design(8, 6, 3)
    Z = np.hstack([Z, Z])
    const = T.const_columns(Z)
    c = T.certificate(T.intercept_start(y), np.zeros(12), Z, y, 100.0, const)
    assert c["max_violation"] <= 1e-7 and c["n_free"] == 12


def test_success_flag_vs_failed_certificate_regression():
    p = B.RECEIPTS / "diagnosis_replay.json"
    if not p.exists():
        pytest.skip("diagnosis replay absent")
    d = json.loads(p.read_text())
    flags = [a["solver_success_flag"] for s in d["slots"] for a in s["attempts"]]
    accepted = [a["mathematical_acceptance"] for s in d["slots"] for a in s["attempts"]]
    assert all(flags) and not any(accepted) and len(flags) == 54
    assert d["summary"]["n_objective_gap_gt_1e-8_attempt2"] == 11
    assert d["summary"]["still_above_1e-7_excluding_tiny_attempt2"] == 25


def _patch_paths(monkeypatch, tmp):
    for k, v in {"ROOT": tmp, "PRIVATE": tmp / "private", "RECEIPTS": tmp / "receipts", "FREEZE": tmp / "freeze",
                 "LOCK": tmp / "receipts/lock", "LEDGER": tmp / "receipts/ledger.jsonl",
                 "EVENTS": tmp / "receipts/events.jsonl", "COUNTERS": tmp / "receipts/counters.json"}.items():
        monkeypatch.setattr(B, k, v)
    (tmp / "freeze").mkdir(parents=True)
    (tmp / "freeze/F0_R1.json").write_text("{}")


def _fake_inputs(Z, y, lam):
    def f(ctx, slot, panel=None):
        const = T.const_columns(Z)
        return {"context_id": ctx, "slot": slot, "k": 16, "lambda": lam, "Z": Z, "y": y, "Zv": Z[:5],
                "primary": (T.intercept_start(y), np.zeros(Z.shape[1])),
                "primary_binding": {"path": "x", "sha256": "h", "objective_recorded": 0.0},
                "matrix": {"path": "m", "sha256": "s", "receipt_sha256": "r"}, "fit_rows": "cal!=0",
                "constant_indices_recorded": np.flatnonzero(const).tolist(), "train_inputs_sha256": "t",
                "n_fit": len(y), "fit_rows_digest": "d"}
    return f


def test_budget_persistence_retry_and_two_attempt_cap(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    Z, y = _design()
    monkeypatch.setattr(R.I, "slot_inputs", _fake_inputs(Z, y, 10.0))
    monkeypatch.setattr(B, "scientific_deadline", lambda: 4e9)
    calls = []

    def fake_solve(Z_, y_, lam, const, x0, cfg, attempt, stop_at):
        calls.append((attempt, x0.copy()))
        beta = np.zeros(Z_.shape[1])
        beta[0] = 1e-14
        cp = np.concatenate([[x0[0] + 0.5], beta])
        return x0[0], beta, cp, {"status": 1, "message": "m", "success_flag": True, "nit": 1, "nfev": 1,
                                 "options": {}}, 0.01, False

    monkeypatch.setattr(R.T, "solve", fake_solve)
    r = R.run_slot("syn/ctx", "c0_k16", None, 4e9)
    assert not r["passes"] and r["failure_category"] == "KKT_FAILED" and len(r["attempts"]) == 2
    assert calls[1][1][0] == calls[0][1][0] + 0.5
    assert json.loads((tmp_path / "receipts/counters.json").read_text())["optimizer_start"] == 2
    assert R.run_slot("syn/ctx", "c0_k16", None, 4e9)["passes"] is False
    assert len(calls) == 2
    with pytest.raises(B.BudgetError):
        B.reserve("optimizer_start", "x", tmp_path / "private/refs/syn__ctx/c0_k16")


def test_global_ceiling(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(B, "scientific_deadline", lambda: 4e9)
    (tmp_path / "receipts").mkdir(exist_ok=True)
    (tmp_path / "receipts/counters.json").write_text(json.dumps({"optimizer_start": 54, "bundle_attempt": 0}))
    with pytest.raises(B.BudgetError):
        B.reserve("optimizer_start", "x", tmp_path / "a")


def test_deadline_blocks_reservation(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(B, "scientific_deadline", lambda: 0.0)
    with pytest.raises(B.TimeBound):
        B.reserve("optimizer_start", "x", tmp_path / "a")


def test_source_schema_swap_rejected(monkeypatch, tmp_path):
    from ecg_termwise_v11_r1 import export as E
    _patch_paths(monkeypatch, tmp_path)
    (tmp_path / "freeze/F1_R1.json").write_text(json.dumps({"admitted": {}}))
    with pytest.raises(B.IntegrityError):
        E.child("syn/ctx", "evaluation")


def test_forbidden_evaluation_label_reads_absent():
    import re
    for f in ("inputs.py", "refs.py", "tnc.py", "diagnose.py", "export.py", "freeze.py"):
        src = (Path(B.__file__).parent / f).read_text()
        assert "predict_proba" not in src and "load_public" not in src and "load_block" not in src
        assert ".labels" not in src and not re.search(r"read_csv", src)


def test_evaluation_schema_swap_and_key_mismatch_block(monkeypatch, tmp_path):
    from ecg_termwise_v11_r1 import export as E
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(B, "scientific_deadline", lambda: 4e9)
    keys = np.array(["a", "b", "c"])
    rec = {"models": {"parent": {"model_path": "m", "model_sha256": "s"}}, "eval_keys_digest": B.keys_digest(keys)}
    monkeypatch.setattr(E.I, "context_record", lambda c: rec)
    monkeypatch.setattr(E.SRC, "Predictors", lambda: None)
    monkeypatch.setattr(E.X, "eval_matrix", lambda e, p: (np.zeros((3, 2)), keys, None, {}))
    monkeypatch.setattr(E.X, "load_model", lambda p, s: object())
    monkeypatch.setattr(E.X, "extract_terms", lambda *a: ({"schema_digest": "SWAPPED"}, np.zeros((3, 2)), np.zeros(3)))
    with pytest.raises(B.IntegrityError, match="SCHEMA_MISMATCH"):
        E.extraction("syn/ctx", {"parent_schema_digest": "PARENT"}, "evaluation", 4e9)
    assert (tmp_path / "private/contexts/syn__ctx/evaluation/parent/attempt_1/failure.json").exists()
    rec["eval_keys_digest"] = "other"
    monkeypatch.setattr(E.X, "extract_terms", lambda *a: ({"schema_digest": "PARENT"}, np.zeros((3, 2)), np.zeros(3)))
    with pytest.raises(B.IntegrityError, match="MEMBERSHIP_MISMATCH"):
        E.extraction("syn/ctx", {"parent_schema_digest": "PARENT"}, "evaluation", 4e9)
    with pytest.raises(B.BudgetError):
        E.extraction("syn/ctx", {"parent_schema_digest": "PARENT"}, "evaluation", 4e9)
