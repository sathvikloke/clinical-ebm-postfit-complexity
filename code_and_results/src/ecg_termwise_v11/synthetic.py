from __future__ import annotations

import json
import os
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import common as C
from . import driver as DR
from . import extract as X
from . import fit as F
from . import objective as O
from . import select as S

MAX_STARTS = 100


def syn_starts() -> int:
    if not C.SYN_LEDGER.exists():
        return 0
    return sum(1 for x in C.SYN_LEDGER.read_text().splitlines() if x.strip())


_real_solve = F.solve


def counted_solve(method, *a, **k):
    if syn_starts() >= MAX_STARTS:
        raise C.BudgetError("synthetic optimizer start ceiling reached")
    C.SYN_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(C.SYN_LEDGER, "a") as f:
        f.write(json.dumps({"utc": C.utc(), "pid": os.getpid(), "method": method, "case": _CASE[0]}) + "\n")
    return _real_solve(method, *a, **k)


_CASE = ["none"]


@contextmanager
def sandbox(case):
    _CASE[0] = case
    tmp = Path(tempfile.mkdtemp(prefix="tw11syn_"))
    saved = {k: getattr(C, k) for k in ("ROOT", "PRIVATE", "RECEIPTS", "LOCK", "LEDGER", "EVENTS", "COUNTERS")}
    C.ROOT, C.PRIVATE, C.RECEIPTS = tmp, tmp / "private", tmp / "receipts"
    C.LOCK, C.LEDGER = tmp / "receipts/lock", tmp / "receipts/ledger.jsonl"
    C.EVENTS, C.COUNTERS = tmp / "receipts/events.jsonl", tmp / "receipts/counters.json"
    saved_f0, saved_solve, saved_cut = DR.f0_sha, F.solve, DR.stop_at
    DR.f0_sha = lambda: "synthetic"
    F.solve = counted_solve
    DR.stop_at = lambda: time.time() + 3600
    try:
        yield tmp
    finally:
        for k, v in saved.items():
            setattr(C, k, v)
        DR.f0_sha, F.solve, DR.stop_at = saved_f0, saved_solve, saved_cut


def design(n=60, q=6, seed=0, sep=1.0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 0.5, (n, q))
    eta = -0.3 + sep * Z[:, :3].sum(axis=1)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(np.float64)
    y[0], y[1] = 0.0, 1.0
    return Z, y


def case_analytic_threshold():
    Z = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=float)
    y = np.array([0, 0, 1, 1], dtype=float)
    const = O.constant_mask(Z)
    assert const.tolist() == [True, False]
    assert O.b0_of(y) == 0.0
    lm = O.lambda_max(Z, y, const)
    assert abs(lm - 0.5) < 1e-15, lm
    k = O.kkt(0.0, np.zeros(2), Z, y, lm, const)
    assert k["max_violation"] <= 1e-15 and k["feasible"]
    assert O.lambda_max(Z, y, const) * 4 != lm
    eps = 1e-6
    b, beta, lam = 0.1, np.array([0.0, 0.3]), 0.05
    gb, g = O.gradient(b, beta, Z, y, lam)
    num = (O.objective(b, beta + np.array([0, eps]), Z, y, lam) - O.objective(b, beta - np.array([0, eps]), Z, y, lam)) / (2 * eps)
    numb = (O.objective(b + eps, beta, Z, y, lam) - O.objective(b - eps, beta, Z, y, lam)) / (2 * eps)
    assert abs(num - g[1]) < 1e-8 and abs(numb - gb) < 1e-8
    Zd, yd = design(40, 4, 3)
    cd = O.constant_mask(Zd)
    lmd = O.lambda_max(Zd, yd, cd)
    r = F.solve("L-BFGS-B", Zd, yd, lmd * 0.1, cd, O.b0_of(yd), np.zeros(4), 20000, time.time() + 600)
    assert r["accepted"] and (r["beta"] > 0).any(), r["failure_category"]
    return {"lambda_max": lm, "lower_lambda_active": int((r["beta"] > 0).sum())}


def case_all_constant_alias(tmp):
    Z = np.ones((10, 3)) * np.array([1.0, -2.0, 0.5])
    y = np.array([0, 1] * 5, dtype=float)
    Zn = -np.abs(np.random.default_rng(1).normal(size=(10, 2))) * y[:, None]
    for Zc in (Z, Zn):
        res, fail, info = DR.clone_path("syn/alias", 0, Zc, y, Zc, y, tmp / "alias" / str(Zc.shape[1]))
        assert fail is None and all(s == "ALIAS" for s in res["status"]), res["status"]
        assert res["lambda_max"] == 0.0
    assert O.lambda_max(np.array([[-1.0], [-2.0], [1.0], [2.0]]), np.array([0, 0, 1, 1.0]), np.zeros(1, bool)) > 0
    return {"alias_cells": 66, "optimizer_starts": 0}


def case_mean_normalization():
    Z, y = design(30, 4, 5)
    c = O.constant_mask(Z)
    Z2, y2 = np.vstack([Z, Z]), np.concatenate([y, y])
    assert abs(O.lambda_max(Z, y, c) - O.lambda_max(Z2, y2, c)) < 1e-15
    b, beta = 0.2, np.array([0.1, 0.0, 0.3, 0.0])
    assert abs(O.objective(b, beta, Z, y, 0.01) - O.objective(b, beta, Z2, y2, 0.01)) < 1e-14
    summed = float(np.sum(O.row_losses(b + Z @ beta, y)))
    assert abs(summed - O.objective(b, beta, Z, y, 0.0)) > 1e-6
    return {"duplication_invariant": True}


def case_hard_labels():
    for bad in (np.array([0, 0.5, 1.0]), np.array([1, 1, 1.0]), np.array([0, 0.0])):
        try:
            O.check_labels(bad)
            raise AssertionError("accepted invalid labels")
        except O.StructuralFailure:
            pass
    return {"rejected": 3}


def case_extreme_and_separation():
    eta = np.array([-800.0, 800.0, -800.0, 800.0])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    L = O.row_losses(eta, y)
    assert np.isfinite(L).all() and L[0] == 0.0 and L[1] == 0.0 and abs(L[2] - 800.0) < 1e-9 and abs(L[3] - 800.0) < 1e-9
    Z, y = design(40, 4, 7, sep=8.0)
    c = O.constant_mask(Z)
    lm = O.lambda_max(Z, y, c)
    r = F.solve("L-BFGS-B", Z, y, lm * O.TAU[32], c, O.b0_of(y), np.zeros(4), 20000, time.time() + 600)
    assert r["finite"], r
    return {"tau32_accepted": r["accepted"], "kkt": r["kkt"]["max_violation"], "category": r["failure_category"],
            "max_abs_eta": r["max_abs_eta"]}


def case_duplicate_pn():
    rng = np.random.default_rng(11)
    Z = rng.normal(0, 0.4, (12, 20))
    Z[:, 5] = Z[:, 4]
    y = (Z[:, 4] + Z[:, 1] + rng.normal(0, 0.5, 12) > 0).astype(float)
    y[0], y[1] = 0.0, 1.0
    c = O.constant_mask(Z)
    lm = O.lambda_max(Z, y, c)
    r = F.solve("L-BFGS-B", Z, y, lm * O.TAU[8], c, O.b0_of(y), np.zeros(20), 20000, time.time() + 600)
    assert r["accepted"], r["failure_category"]
    return {"p_gt_n": True, "kkt": r["kkt"]["max_violation"], "beta4": float(r["beta"][4]), "beta5": float(r["beta"][5])}


class MockModel:
    def __init__(self, q, icpt, sha="m"):
        rng = np.random.default_rng(q)
        self.W = rng.normal(size=(3, q))
        self.term_features_ = [(i % 3,) for i in range(q)]
        self.term_names_ = [f"t{i}" for i in range(q)]
        self.feature_names_in_ = ["a", "b", "c"]
        self.feature_types_in_ = ["continuous"] * 3
        self.n_features_in_ = 3
        self.classes_ = np.array([0, 1])
        self.intercept_ = np.array([icpt])
        self.bins_ = [[np.array([0.0, 1.0])]] * 3
        self.term_scores_ = [np.zeros(3)] * q

    def eval_terms(self, Xc):
        return Xc @ self.W

    def decision_function(self, Xc):
        return self.intercept_[0] + (Xc @ self.W).sum(axis=1)


def case_native_intercept_and_schema(tmp):
    m = MockModel(5, -1.7)
    Xm = np.random.default_rng(2).normal(size=(2100, 3))
    keys = np.array([f"k{i}" for i in range(2100)])
    out, Z, logit = X.extract_terms(m, "sha_m", Xm, keys, None, tmp / "ex1", time.time() + 600)
    assert out["chunks"] == 2 and out["reconstruction_max_abs"] <= 1e-9
    from . import export as EX
    head = {"b": 0.3, "beta": np.ones(5), "schema_digest": out["schema_digest"]}
    pred = EX.predict_head(head, Z, out["schema_digest"])
    assert np.allclose(pred, 0.3 + Z.sum(axis=1)) and not np.allclose(pred, logit + 0.3)
    m2 = MockModel(5, -1.7)
    m2.term_names_ = [f"u{i}" for i in range(5)]
    out2, Z2, _ = X.extract_terms(m2, "sha_other", Xm, keys, None, tmp / "ex2", time.time() + 600)
    try:
        EX.predict_head(head, Z2, out2["schema_digest"])
        raise AssertionError("foreign equal-width schema accepted")
    except EX.SchemaMismatch:
        pass
    bad = MockModel(5, -1.7)
    bad.decision_function = lambda Xc: bad.intercept_[0] + (Xc @ bad.W).sum(axis=1) + 1e-6
    try:
        X.extract_terms(bad, "sha_bad", Xm, keys, None, tmp / "ex3", time.time() + 600)
        raise AssertionError("reconstruction failure accepted")
    except C.IntegrityError:
        pass
    try:
        X.extract_terms(m, "sha_m", Xm, np.array(["dup"] * 2100), None, tmp / "ex4", time.time() + 600)
        raise AssertionError("duplicate keys accepted")
    except C.IntegrityError:
        pass
    try:
        X.extract_terms(m, "sha_m", Xm, keys, None, tmp / "ex1", time.time() + 600)
        raise AssertionError("overwrite accepted")
    except C.IntegrityError:
        pass
    return {"chunks": out["chunks"], "schema_swap_rejected": True}


def case_ancestry_mutation(tmp):
    Z, y = design(48, 5, 21)
    D = np.arange(48) % 3 != 0
    V = ~D
    yV2 = y[V].copy()
    yV2 = 1.0 - yV2
    r1, f1, i1 = DR.clone_path("syn/anc", 0, Z[D], y[D], Z[V], y[V], tmp / "anc_a")
    assert f1 is None, f1
    p1 = (tmp / "anc_a/path.json").read_bytes()
    r2, f2, _ = DR.clone_path("syn/anc", 0, Z[D], y[D], Z[V], yV2, tmp / "anc_a")
    assert f2 is None and (tmp / "anc_a/path.json").read_bytes() == p1
    assert all(np.array_equal(a[1], b[1]) and a[0] == b[0] for a, b in zip(r1["heads"], r2["heads"]))
    assert r1["sums"] != r2["sums"]
    fresh = DR.fit_identity("syn/anc2", "syn/anc2::c0::k01", tmp / "anc_b" / "k01", Z[D], y[D],
                            i1["lambdas"][1], O.constant_mask(Z[D]), (O.b0_of(y[D]), np.zeros(5)))
    assert fresh["accepted"] and fresh["b"] == r1["heads"][1][0] and np.array_equal(fresh["beta"], r1["heads"][1][1])
    l1 = [float(np.sum(h[1])) for h in r1["heads"]]
    assert all(l1[i + 1] >= l1[i] - 1e-9 for i in range(32)), l1
    return {"path_fits": sum(s == "FIT" for s in r1["status"]), "held_changed": True, "l1_monotone": True}


def case_selection():
    N = np.array([10, 30, 60])
    S_ = np.tile(N.astype(float)[:, None], (1, 33))
    S_[:, 4] = [1.0, 30.0, 60.0]
    S_[:, 5] = [10.0, 24.0, 54.0]
    pooled = S_.sum(0) / N.sum()
    mom = (S_ / N[:, None]).mean(0)
    sel = S.select_ratio(S_, N)
    assert sel["selected_k"] == int(np.argmin(pooled)) == 5 and int(np.argmin(mom)) == 4
    S2 = np.full((3, 33), 50.0)
    S2[:, 3] = [10.0, 10.0, 10.0]
    S2[:, 7] = [10.0, 10.0, 10.0 + 5e-13]
    S2[:, 9] = [10.0, 10.0, 10.0 + 3e-12 * 100]
    S2[:, 11] = [10.0, 10.0, 10.0 + 1.6e-12 * 3]
    S2[:, 12] = [10.0, 10.0, 10.0 + 2.4e-12 * 3]
    sel2 = S.select_ratio(S2, np.array([1, 1, 1]))
    assert sel2["selected_k"] == 3 and sel2["tie_set"] == [3, 7], sel2["tie_set"]
    perm = np.random.default_rng(0).permutation(3)
    assert S.select_ratio(S2[perm], np.array([1, 1, 1]))["selected_k"] == 3
    try:
        bad = S2.copy()
        bad[1, 4] = np.nan
        S.select_ratio(bad, np.array([1, 1, 1]))
        raise AssertionError("incomplete grid accepted")
    except ValueError:
        pass
    return {"pooled_vs_mean_of_means_differ": True, "tie_set": sel2["tie_set"]}


def case_missing_ratio(tmp):
    Z, y = design(30, 4, 2)
    orig = F.solve

    def failing(method, Zf, yf, lam, const, b, beta, maxiter, stop):
        res = {"b": b, "beta": beta, "solver": {"method": method, "maxiter": maxiter, "options": {}, "status": 2,
                                                "message": "mock failure", "success_flag": False, "nit": 1,
                                                "nfev": 1, "njev": 1},
               "seconds": 0.0, "interrupted": False, "checkpoint": {"b": b, "beta": beta}, "accepted": False,
               "failure_category": "KKT_FAILED", "objective": 0.0, "objective_start": 0.0, "kkt": None,
               "finite": True, "max_abs_eta": 0.0}
        return res
    F.solve = failing
    try:
        res, fail, _ = DR.clone_path("syn/miss", 1, Z, y, Z, y, tmp / "miss")
    finally:
        F.solve = orig
    assert res is None and fail["category"] == "KKT_FAILED" and fail["attempts"] == 2
    att = sorted(p.name for p in (tmp / "miss" / "k01").glob("attempt_*"))
    assert att == ["attempt_1", "attempt_2"] and not (tmp / "miss" / "k02").exists()
    return {"blocked_after_attempts": 2, "dependent_cells_cancelled": 31}


def case_final_locality(tmp):
    Zc, yc = design(40, 5, 31)
    Zp, yp = design(60, 7, 32)
    fin, b, beta, lam, const, fail = DR.final_head("syn/final", Zp, yp, 10, tmp / "final")
    assert fail is None and fin["lambda"] == O.TAU[10] * O.lambda_max(Zp, yp, O.constant_mask(Zp))
    assert fin["lambda"] != O.TAU[10] * O.lambda_max(Zc, yc, O.constant_mask(Zc)) and len(beta) == 7
    fin0, b0, beta0, *_ = DR.final_head("syn/final0", Zp, yp, 0, tmp / "final0")
    assert fin0["kind"] == "ANALYTIC_ALIAS" and not beta0.any()
    return {"final_kind": fin["kind"], "alias_k0": True}


def case_reference(tmp):
    Z, y = design(50, 5, 41)
    c = O.constant_mask(Z)
    lm = O.lambda_max(Z, y, c)
    lam = lm * O.TAU[16]
    r = F.solve("L-BFGS-B", Z, y, lam, c, O.b0_of(y), np.zeros(5), 20000, time.time() + 600)
    assert r["accepted"]
    ref = DR.reference_slot("syn/ref", "c0_k16", Z, y, lam, c, (r["b"], r["beta"]), Z[:10], tmp)
    assert ref["kind"] == "SLSQP"
    if ref["accepted"]:
        assert ref["objective_agree"] and not ref["disagreement"]
    else:
        assert ref["disagreement"] and "nongating_diagnostic" in ref
    again = DR.reference_slot("syn/ref", "c0_k16", Z, y, lam, c, (r["b"], r["beta"]), Z[:10], tmp)
    assert again == ref
    return {"reference_accepted": ref["accepted"], "disagreement": ref["disagreement"],
            "detail": {k: v for k, v in ref.items() if k not in ("slot",)}}


def case_budget_restart(tmp):
    cfg = C.config()
    d = tmp / "budget" / "ident"
    n1 = C.reserve("optimizer_start", "x", d)
    n2 = C.reserve("optimizer_start", "x", d)
    assert (n1, n2) == (1, 2)
    try:
        C.reserve("optimizer_start", "x", d)
        raise AssertionError("third attempt reserved")
    except C.BudgetError:
        pass
    d2 = tmp / "budget" / "killed"
    C.reserve("optimizer_start", "y", d2)
    assert C.reserve("optimizer_start", "y", d2) == 2
    saved = C.config
    C.config = lambda: {**cfg, "counts": {**cfg["counts"], "max_real_and_reference_optimizer_starts": C.counters()["optimizer_start"]}}
    try:
        C.reserve("optimizer_start", "z", tmp / "budget" / "z")
        raise AssertionError("global ceiling exceeded")
    except C.BudgetError:
        pass
    finally:
        C.config = saved
    return {"identity_ceiling": 2, "killed_attempt_survives": True, "global_ceiling_enforced": True}


def case_forbidden_access(tmp):
    import pandas as pd
    from . import sources as SRC
    seen = []
    real = pd.read_parquet

    def guard(path, columns=None, **k):
        if columns is None or any(c in ("y", "group", "patient", "label_eval") for c in columns):
            raise PermissionError(f"forbidden projection {columns}")
        seen.append(list(columns))
        return real(path, columns=columns, **k)
    cp = tmp / "cohort.parquet"
    real_df = pd.DataFrame({"row_key": [f"r{i}" for i in range(6)], "y": [9] * 6, "group": [1] * 6,
                            "x0": np.arange(6.0), "x1": ["a", "b", "a", "b", "a", None]})
    real_df.to_parquet(cp)
    SRC.V8, saved = tmp, SRC.V8
    (tmp / "intake/syn/private").mkdir(parents=True)
    os.replace(cp, tmp / "intake/syn/private/cohort.parquet")
    C.write_json(tmp / "intake/syn/intake_receipt.json", {"cohort_parquet_sha256": C.filehash(tmp / "intake/syn/private/cohort.parquet"),
                                                         "features": ["f0", "f1"], "types": ["continuous", "nominal"]})
    pd.read_parquet = guard
    try:
        P = SRC.Predictors()
        enc = {"features": ["f0", "f1"], "types": ["continuous", "nominal"],
               "nominal": {"1": {"retained": ["a", "b"], "other_code": 2, "rare": []}}}
        Xm, feats, nom, keys, cols = P.public_matrix("syn", enc, np.array([0, 2, 5]))
        assert "y" not in cols["columns_read"] and list(keys) == ["r0", "r2", "r5"]
        assert Xm.shape == (3, 2)
        try:
            pd.read_parquet(tmp / "intake/syn/private/cohort.parquet")
            raise AssertionError("unprojected read allowed")
        except PermissionError:
            pass
    finally:
        pd.read_parquet = real
        SRC.V8 = saved
    import ecg_termwise_v11
    srcs = "".join((C.REPO / p).read_text() for p in C.OWN_CODE if not p.endswith("synthetic.py"))
    for forbidden in ("load_public", "predict_proba", "evaluation_labels.parquet", "eval_labels.parquet", "load_block", "Cohort.labels"):
        assert forbidden not in srcs, forbidden
    return {"projections": seen, "forbidden_symbols_absent": True}


CASES = [("analytic_threshold_fd_gradient", lambda t: case_analytic_threshold()),
         ("all_constant_and_nonpositive_entry_alias", case_all_constant_alias),
         ("mean_normalization", lambda t: case_mean_normalization()),
         ("hard_labels_single_class", lambda t: case_hard_labels()),
         ("extreme_logits_separation", lambda t: case_extreme_and_separation()),
         ("duplicate_columns_p_gt_n", lambda t: case_duplicate_pn()),
         ("native_intercept_schema_swap_corruption", case_native_intercept_and_schema),
         ("ancestry_mutation_decreasing_path", case_ancestry_mutation),
         ("selection_pooling_ties", lambda t: case_selection()),
         ("missing_ratio_blocks_context", case_missing_ratio),
         ("final_parent_locality", case_final_locality),
         ("reference_slsqp", case_reference),
         ("budget_restart", case_budget_restart),
         ("forbidden_access", case_forbidden_access)]


def run_all(only=None) -> dict:
    before = syn_starts()
    prev_path = C.RECEIPTS / "synthetic_results.json"
    history = C.read(prev_path).get("history", []) + [C.read(prev_path)] if prev_path.exists() else []
    for h in history:
        h.pop("history", None)
    latest = {c["case"]: c for h in history for c in h["cases"]}
    out = []
    for name, fn in CASES:
        if only is not None and name not in only:
            out.append({**latest[name], "carried_from_previous_run": True})
            continue
        t0 = time.perf_counter()
        with sandbox(name) as tmp:
            try:
                res = fn(tmp)
                out.append({"case": name, "status": "PASS", "detail": res, "seconds": time.perf_counter() - t0})
            except Exception as exc:
                out.append({"case": name, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"[:1500],
                            "traceback": traceback.format_exc()[-2500:]})
    res = {"utc": C.utc(), "cases": out, "passed": sum(r["status"] == "PASS" for r in out),
           "failed": sum(r["status"] == "FAIL" for r in out), "synthetic_starts_this_run": syn_starts() - before,
           "synthetic_starts": syn_starts(), "synthetic_start_ceiling": MAX_STARTS, "clinical_arrays_used": False,
           "code_sha256": C.code_hashes(), "history": history,
           "note": "cases not rerun are carried from the previous run; all runs share the 100-start ledger"}
    C.write_json(C.RECEIPTS / "synthetic_results.json", res)
    return res
