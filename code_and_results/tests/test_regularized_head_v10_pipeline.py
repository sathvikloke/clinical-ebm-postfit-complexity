import json
import shutil

import numpy as np
import pandas as pd
import pytest

from ecg_regularized_head_v10 import common as C
from ecg_regularized_head_v10 import pipeline as P
from ecg_regularized_head_v10 import selection as SEL
from ecg_regularized_head_v10 import sources as SRC
from ecg_regularized_head_v10 import synthetic as SY
from ecg_regularized_head_v10 import verify as V


def test_equal_fold_mean_not_pooled():
    sizes = np.array([10, 10, 100])
    A = [0.1, 0.1, 0.7]
    B = [0.35, 0.35, 0.35]
    assert np.mean(A) < np.mean(B)
    assert np.sum(np.array(A) * sizes) / sizes.sum() > np.sum(np.array(B) * sizes) / sizes.sum()
    losses = {lam: [1.0, 1.0, 1.0] for lam in C.LAMBDAS}
    losses[0.1] = A
    losses[1.0] = B
    assert SEL.select(losses)["selected_lambda"] == 0.1


def test_tie_rule_largest_lambda_and_boundary():
    base = {lam: [0.5, 0.5, 0.5] for lam in C.LAMBDAS}
    base[0.001] = [0.4, 0.4, 0.4]
    base[0.01] = [0.4 + 0.9e-12, 0.4, 0.4 + 0.9e-12]
    r = SEL.select(base)
    assert r["selected_lambda"] == 0.01 and 0.001 in r["tie_set"]
    base[0.01] = [0.4 + 3e-12, 0.4 + 3e-12, 0.4 + 3e-12]
    r = SEL.select(base)
    assert r["selected_lambda"] == 0.001 and r["tie_set"] == [0.001]
    m = 0.4
    base[0.01] = [m + 1e-12, m + 1e-12, m + 1e-12]
    r = SEL.select(base)
    assert r["selected_lambda"] == 0.01 or np.mean(base[0.01]) > np.mean(base[0.001]) + 1e-12


def test_failed_candidate_blocks_selection():
    losses = {lam: [0.3, 0.3, 0.3] for lam in C.LAMBDAS}
    losses[1e-4] = [0.3, None, 0.3]
    r = SEL.select(losses)
    assert r["status"] == "BLOCKED_INCOMPLETE_GRID" and r["selected_lambda"] is None and 1e-4 in r["missing_lambdas"]


def test_threshold_ties_sentinel_and_roundtrip():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0.1, 0.2, 0.2, 0.3, 0.9, 0.9, 0.4, 0.8, 0.5, 0.6])
    r = SEL.cutoff_record(y, p)
    assert float(r["cutoff_repr"]) == float(repr(float(r["cutoff_repr"])))
    dec = p >= float(r["cutoff_repr"])
    assert r["train_positive"] == int(dec.sum())
    r0 = SEL.cutoff_record(np.zeros(5, int), np.full(5, 0.7))
    assert r0["is_no_positive_sentinel"] and float(r0["cutoff_repr"]) > 0.7


def _folds(rows, rng):
    cal = rng.permutation(np.arange(len(rows)) % 3)
    out = []
    for j in range(3):
        V = np.sort(rows[cal == j])
        D = np.sort(rows[cal != j])
        wk = rng.permutation(np.arange(len(D)) % 3)
        out.append({"j": j, "V": V, "D": D, "inner": [{"k": k, "W": np.sort(D[wk == k]), "A": np.sort(D[wk != k])}
                                                      for k in range(3)]})
    return out, cal


def test_ancestry_fixture_detects_vj_in_producer():
    rng = np.random.default_rng(1)
    rows = np.arange(60)
    folds, _ = _folds(rows, rng)
    for j in range(3):
        assert SRC.ancestry(rows, folds[j]["V"], folds[j]["D"], folds[j]["inner"], "c", j)
    bad = [dict(i) for i in folds[1]["inner"]]
    bad[2]["A"] = np.sort(np.concatenate([bad[2]["A"], folds[1]["V"][:1]]))
    with pytest.raises(C.IntegrityError, match="include V_j"):
        SRC.ancestry(rows, folds[1]["V"], folds[1]["D"], bad, "c", 1)


def _assembly_inputs(rng):
    rows = np.arange(100, 190)
    folds, cal = _folds(rows, rng)
    train = pd.DataFrame({"row_key": [f"k{r}" for r in rows], "row": rows, "cal_fold": cal,
                          "z_base": rng.normal(size=90), "I_raw": rng.normal(size=90),
                          "label": (rng.random(90) < 0.4).astype(np.int8)})
    nested = [[pd.DataFrame({"row": f["inner"][k]["W"], "z_base": rng.normal(size=len(f["inner"][k]["W"])),
                             "I_raw": rng.normal(size=len(f["inner"][k]["W"]))}) for k in range(3)] for f in folds]
    tune = [train[train.cal_fold == j][["row", "z_base", "I_raw"]] for j in range(3)]
    return train, folds, nested, tune


def test_source_assembly_rejects_row_defects():
    rng = np.random.default_rng(2)
    train, folds, nested, tune = _assembly_inputs(rng)
    out = SRC.assemble("c", train, folds, nested, tune)
    assert [f["n_D"] + f["n_V"] for f in out] == [90, 90, 90]
    perm = [[n.sample(frac=1.0, random_state=0) for n in row] for row in nested]
    out2 = SRC.assemble("c", train, folds, perm, tune)
    for a, b in zip(out, out2):
        pd.testing.assert_frame_equal(a["nested"], b["nested"])
    miss = [list(r) for r in nested]
    miss[0][0] = miss[0][0].iloc[1:]
    with pytest.raises(C.IntegrityError):
        SRC.assemble("c", train, folds, miss, tune)
    dup = [list(r) for r in nested]
    dup[0][0] = pd.concat([dup[0][0], dup[0][0].iloc[:1]])
    with pytest.raises(C.IntegrityError):
        SRC.assemble("c", train, folds, dup, tune)
    foreign = [list(r) for r in nested]
    f = foreign[1][1].copy()
    f.loc[f.index[0], "row"] = 99999
    foreign[1][1] = f
    with pytest.raises(C.IntegrityError):
        SRC.assemble("c", train, folds, foreign, tune)
    shuffled = [t.copy() for t in tune]
    shuffled[2]["z_base"] = shuffled[2]["z_base"].to_numpy()[::-1]
    with pytest.raises(C.IntegrityError, match="clone held components"):
        SRC.assemble("c", train, folds, nested, shuffled)


def _completion_dir(tmp, attempt, ok=True):
    d = tmp / "inner/p/c2/w1"
    (d / f"attempt_{attempt:03d}").mkdir(parents=True)
    return d


def test_wrong_attempt_and_a2_override_rejected(tmp_path, monkeypatch):
    idx = SRC.Index.__new__(SRC.Index)
    idx.path = "x/ARTIFACT_INDEX.json"
    idx.base = None
    good = tmp_path / "a/attempt_2/held.parquet"
    good.parent.mkdir(parents=True)
    pd.DataFrame({"row": [1]}).to_parquet(good)
    stale = tmp_path / "a/attempt_1/held.parquet"
    stale.parent.mkdir(parents=True)
    pd.DataFrame({"row": [2]}).to_parquet(stale)
    idx.map = {C.rel(good): C.filehash(good)}
    rec = SRC.Recorder()
    assert idx.check(good, rec, "c", "held")
    with pytest.raises(C.IntegrityError, match="not bound"):
        idx.check(stale, rec, "c", "held")
    assert SRC.A2_OVERRIDE == ("half/r2029/f0/h0", 2, 1)


def test_interrupted_fit_adopted_without_refit(tmp_path):
    env = SY.synthetic_env(tmp_path / "s")
    P.intake(env)
    P.freeze(env, {"synthetic": True})
    row = P.registry(env)[0]
    ctx = row["context_id"]
    nd = P.load_panel(env, row["panels"]["nested_c0"], ctx)
    F, y = P.features_of(nd), nd.label.to_numpy()
    tag = P.inner_tag(0, 0.1)
    P.run_identity(env, ctx, tag, F, y, 0.1)
    d = P.fit_dir(env, ctx, tag)
    (d / "completion.json").unlink()
    before = [e for e in C.read_jsonl(env.p("events.jsonl")) if e["event"] == "attempt_start"]
    comp = P.run_identity(env, ctx, tag, F, y, 0.1)
    after = [e for e in C.read_jsonl(env.p("events.jsonl")) if e["event"] == "attempt_start"]
    assert comp["adopted_after_interruption"] and len(before) == len(after) and P.attempts_of(d) == [1]
    tag2 = P.inner_tag(0, 1.0)
    d2 = P.fit_dir(env, ctx, tag2)
    (d2 / "attempt_1").mkdir(parents=True)
    (d2 / "attempt_1" / ".record.json.123.tmp").write_text("{}")
    comp2 = P.run_identity(env, ctx, tag2, F, y, 1.0)
    assert comp2["disposition"] == "ACCEPTED" and comp2["attempt"] == 2 and P.attempts_of(d2) == [1, 2]
    assert C.read(d2 / "attempt_1" / "interrupted.json")["cause"] == "INTERRUPTED_NO_TERMINAL_RECORD"
    starts = [e for e in C.read_jsonl(env.p("events.jsonl")) if e["event"] == "attempt_start" and e["identity"].endswith(tag2)]
    assert starts[-1]["attempt"] == 2 and starts[-1]["retry_cause"] == "INTERRUPTED_NO_TERMINAL_RECORD"
    tag3 = P.inner_tag(0, 10.0)
    d3 = P.fit_dir(env, ctx, tag3)
    (d3 / "attempt_1").mkdir(parents=True)
    (d3 / "attempt_2").mkdir(parents=True)
    comp3 = P.run_identity(env, ctx, tag3, F, y, 10.0)
    assert comp3["disposition"] == "FAILED" and comp3["category"] == "ATTEMPT_CEILING_INTERRUPTED"
    assert P.attempts_of(d3) == [1, 2]
    tag4 = P.inner_tag(1, 0.01)
    P.run_identity(env, ctx, tag4, F, y, 0.01)
    d4 = P.fit_dir(env, ctx, tag4)
    (d4 / "completion.json").unlink()
    with pytest.raises(C.IntegrityError, match="identity/inputs differ"):
        P.run_identity(env, ctx, tag4, F[::-1].copy(), y[::-1].copy(), 0.01)


def test_infrastructure_exception_is_recorded_and_pass_continues(tmp_path, monkeypatch):
    env = SY.synthetic_env(tmp_path / "s")
    P.intake(env)
    P.freeze(env, {"synthetic": True})
    real = P.S.fit_ridge_head

    def flaky(F, y, lam, *a):
        if lam == 1e-3:
            raise np.linalg.LinAlgError("synthetic")
        return real(F, y, lam, *a)
    monkeypatch.setattr(P.S, "fit_ridge_head", flaky)
    out = P.fit(env)
    assert out["selected"] + out["blocked"] == len(P.registry(env))
    fails = [C.read(c) for c in env.p("private/fits").rglob("completion.json") if C.read(c)["disposition"] == "FAILED"]
    assert fails and all(f["category"] == "INFRASTRUCTURE_EXCEPTION" for f in fails)
    assert all(C.read(P.ctx_dir(env, r["context_id"]) / "selection.json")["status"] == "BLOCKED_INCOMPLETE_GRID"
               for r in P.registry(env))
    assert out["blocked"] == len(P.registry(env))


def test_no_fit_before_f0_and_no_export_before_f1(tmp_path):
    env = SY.synthetic_env(tmp_path / "s")
    P.intake(env)
    with pytest.raises(C.IntegrityError, match="F0"):
        P.fit(env)
    P.freeze(env, {"synthetic": True})
    with pytest.raises(C.IntegrityError, match="F1"):
        P.export(env)


def test_synthetic_end_to_end_and_corruption(tmp_path):
    env = SY.build_package(tmp_path / "b")
    r = V.verify(env)
    assert r["pass"], r["findings"]
    f1 = C.read(env.p("freezes/F1.json"))
    assert f1["inner_identities"] == 3 * 24 and f1["accepted_contexts"] == 3
    cs = SY.corruption_suite(tmp_path / "cs")
    assert cs["clean_pass"] and cs["all_detected_as_intended"], json.dumps(cs["cases"])


def test_checker_runs_with_access_paths_patched_to_raise(tmp_path, monkeypatch):
    env = SY.build_package(tmp_path / "b")
    import joblib

    def forbid(*a, **k):
        raise AssertionError("forbidden access")
    monkeypatch.setattr(joblib, "load", forbid)
    import ecg_two_component_v9.sources as v9s
    monkeypatch.setattr(v9s, "real_sources", forbid)
    monkeypatch.setattr(P, "run_identity", forbid)
    monkeypatch.setattr(P, "fit", forbid)
    import ecg_regularized_head_v10.solver as S
    monkeypatch.setattr(S, "fit_ridge_head", forbid)
    assert V.verify(env)["pass"]


def test_lambda_zero_selected_reuses_v9_free(tmp_path, monkeypatch):
    real = SEL.select

    def force_zero(losses, *a, **k):
        r = real(losses, *a, **k)
        r["selected_lambda"] = 0.0
        return r
    monkeypatch.setattr(SEL, "select", force_zero)
    monkeypatch.setattr(P.SEL, "select", force_zero)
    env = SY.synthetic_env(tmp_path / "z")
    P.intake(env)
    P.freeze(env, {"synthetic": True})
    P.fit(env)
    P.freeze_heads(env)
    out = P.export(env)
    f1 = C.read(env.p("freezes/F1.json"))
    assert all(e["final_kind"] == "REUSE_V9_FREE_MI" for e in f1["contexts"].values())
    refs = pd.read_csv(env.p("exports/prediction_references.csv"))
    assert (refs.file_kind == "ALIAS").all() and out["failed"] == 0
    fin = C.read(P.ctx_dir(env, refs.context_id[0]) / "final.json")
    assert fin["checks"]["objective_equal"] and fin["checks"]["cutoff_equal"] and fin["checks"]["mean_equal"]


def test_checker_flags_orphan_attempt_and_missing_f1_identity(tmp_path):
    env = SY.build_package(tmp_path / "b")
    ctx = P.registry(env)[0]["context_id"]
    (P.fit_dir(env, ctx, "inner_c0_L3") / "attempt_2").mkdir()
    f1 = C.read(env.p("freezes/F1.json"))
    del f1["contexts"][ctx]["inner"]["inner_c1_L2"]
    env.p("freezes/F1.json").write_text(json.dumps(f1))
    r = V.verify(env, exports=False)
    msgs = {f["finding"] for f in r["findings"]}
    assert "attempt without terminal record" in msgs and "inner identity missing from F1" in msgs
