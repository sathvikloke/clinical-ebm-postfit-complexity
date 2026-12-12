




from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from ecg_smart_capacity_v3 import science as S  # noqa: E402
from ecg_smart_capacity_v3 import verify as V  # noqa: E402
from ecg_smart_interactions.data import Dataset, OuterPartition  # noqa: E402
from ecg_smart_interactions import selectors as v1sel  # noqa: E402
from ecg_smart_interactions.estimators import apply_sigmoid, fit_sigmoid  # noqa: E402
from ecg_smart_reciprocal.metrics import design_threshold, apply_policy  # noqa: E402

TINY = {"max_rounds": 30, "early_stopping_rounds": 5, "smoothing_rounds": 2, "interaction_smoothing_rounds": 2,
        "max_bins": 16, "min_samples_leaf": 3}



def synthetic_dataset(n=240, n_full=30, seed=0, interaction=(3, 27)):


    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_full))
    X[rng.random((n, n_full)) < 0.03] = np.nan
    a, b = interaction
    logit = 1.8 * np.nan_to_num(X[:, a]) * np.nan_to_num(X[:, b]) + 0.5 * np.nan_to_num(X[:, 0]) - 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)

    X[1, :10] = X[0, :10]
    X[1, 20] = X[0, 20] + 5.0

    X[3] = X[2]
    y[3] = y[2]
    full = tuple(f"f{i:02d}" for i in range(n_full))
    compact = tuple(full[i] for i in (9, 0, 1, 2, 3, 4, 5, 6, 7, 8))
    group = np.arange(n)
    group[3] = group[2]
    return Dataset(X=X, y=y, row_index=np.arange(n, dtype=np.int64), group=group.astype(np.int64), full=full,
                   compact=compact, source_sha256="synthetic", feature_manifest_sha256="synthetic")


def synthetic_partition(ds, seed=1, repeat=2027, fold=0):
    from sklearn.model_selection import StratifiedGroupKFold
    rows = ds.row_index
    y, g = ds.y, ds.group
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr, ev = next(cv.split(np.zeros(len(rows)), y, g))
    train, evr = np.sort(rows[tr]), np.sort(rows[ev])
    op = OuterPartition(repeat, fold, train, evr)
    for k, dest in ((seed + 1, op.inner), (seed + 2, op.cal)):
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=k)
        for a, b in cv.split(np.zeros(len(train)), ds.labels(train), ds.groups_of(train)):
            dest.append((np.sort(train[a]), np.sort(train[b])))
    return op


class SynthSettings(S.Settings):


    def __init__(self, **kw):
        super().__init__(overrides=TINY, hgb_overrides={"max_iter": 10}, **kw)
        self.reg_grid = [{"max_bins": 16, "reg_lambda": 0.0}, {"max_bins": 16, "reg_lambda": 1.0}]
        self.hgb_grid = self.hgb_grid[:2]
        self.subsamples = 3

    def reg_params(self, n, cand, inter, bins, s):
        p = super().reg_params(n, {"max_bins": 64, "reg_lambda": cand["reg_lambda"]}, inter, bins, s)
        p["max_bins"] = int(cand["max_bins"])
        return p


@pytest.fixture()
def synth(monkeypatch, tmp_path):
    monkeypatch.setitem(S.INPUT_SPECS, "C", {"dataset_name": "compact", "manifest_key": "compact_predictors",
                                             "config_label": "synthetic10", "n": 10, "pairs": 45})
    monkeypatch.setitem(S.INPUT_SPECS, "F", {"dataset_name": "full", "manifest_key": "full_predictors",
                                             "config_label": "synthetic30", "n": 30, "pairs": 435})
    ds = synthetic_dataset()
    op = synthetic_partition(ds)
    settings = SynthSettings()
    rt = S.Runtime(tmp_path / "run", "synthetic-freeze", 1e18, settings)
    return ds, op, settings, rt



def test_real_pair_universe_sizes_and_canonical_order():
    for n, m in ((25, 300), (74, 2701)):
        u = S.pair_universe(n)
        assert len(u) == m and len(set(u)) == m
        assert all(0 <= i < j < n for i, j in u)
        assert list(u) == sorted(u)
    assert S.pair_universe(25) == tuple(v1sel.PAIRS)


def test_full_input_binding_and_compact_rejection(synth):
    ds, op, settings, rt = synth
    F, C = S.feature_set(ds, "F"), S.feature_set(ds, "C")
    X = S.matrix(ds, F, op.train)
    assert X.shape[1] == 30 and F.names == ds.full
    Xc = S.matrix(ds, C, op.train)
    assert Xc.shape[1] == 10 and C.names == ds.compact
    np.testing.assert_array_equal(Xc[:, 0], ds.X[op.train][:, 9], err_msg="compact order follows manifest order")
    assert (3, 27) in F.pairs
    S.validate_pairs([(3, 27)], F)
    with pytest.raises(ValueError):
        S.validate_pairs([(3, 27)], C)
    with pytest.raises(ValueError):
        S.feature_set(ds, "X")


def test_manifest_shuffle_changes_identity(synth):
    ds, op, settings, rt = synth
    F = S.feature_set(ds, "F")
    shuffled = Dataset(ds.X, ds.y, ds.row_index, ds.group, tuple(reversed(ds.full)), ds.compact, "s", "s")
    F2 = S.feature_set(shuffled, "F")
    assert F.n == F2.n and F.digest != F2.digest
    cand = settings.reg_grid[0]
    k1 = S.digest(S.context_identity(ds, F, op.train, 2027, cand, settings, "z"))
    k2 = S.digest(S.context_identity(shuffled, F2, op.train, 2027, cand, settings, "z"))
    assert k1 != k2


def test_groups_follow_full_vectors_and_bags_respect_them(synth):
    ds, op, settings, rt = synth
    assert ds.group[0] != ds.group[1], "compact-identical rows keep distinct full-vector groups"
    assert ds.group[2] == ds.group[3]
    rows = op.train
    bags = S.grouped_bags(ds.labels(rows), ds.groups_of(rows), 2027, rows)
    assert bags.shape == (len(rows), 4) and set(np.unique(bags)) <= {-1, 1}
    g = ds.groups_of(rows)
    for b in range(4):
        assert not set(g[bags[:, b] == 1]) & set(g[bags[:, b] == -1])
        frac = (bags[:, b] == -1).mean()
        assert 0.08 < frac < 0.28

    again = S.grouped_bags(ds.labels(rows), ds.groups_of(rows), 2027, rows)
    np.testing.assert_array_equal(bags, again)


def test_generalized_selectors_match_v1_on_compact():
    rng = np.random.default_rng(3)
    fs = S.FeatureSet("C", "compact", tuple(f"x{i}" for i in range(25)), S.pair_universe(25))
    orders = [rng.permutation(300) for _ in range(12)]
    a, _ = S.frequency_select(orders, 10, fs)
    b, _ = v1sel.frequency_select(orders, 10)
    assert a == b
    assert S.fast_select(orders[0], 10, fs) == v1sel.fast_select(orders[0], 10)
    assert S.mean_rank_select(orders, 10, fs)[0] == v1sel.mean_rank_select(orders, 10)[0]


def test_frequency_tie_break_hand_example():
    fs = S.FeatureSet("C", "compact", ("a", "b", "c", "d"), S.pair_universe(4))

    orders = [np.array([5, 1, 3, 0, 2, 4]), np.array([5, 3, 0, 1, 2, 4])]
    pairs, info = S.frequency_select(orders, 2, fs)

    assert pairs == [fs.pairs[5], fs.pairs[3]]
    assert info["boundary_count"] == 1 and info["pairs_at_boundary_count"] == 2



def test_v3_compact_additive_recipe_equals_v2_reg_none():
    settings = S.Settings()
    v2 = S.v2_helpers()
    for cand in settings.reg_grid:
        old = v2.build_model(settings.v1, settings.v2, "REG", cand, [], 77).get_params()
        new = S.build_ebm(settings.reg_params(25, cand, 0, 16, 77)).get_params()
        assert old == new


def test_native_and_aligned_paths_pass_different_interaction_specs(synth, monkeypatch):
    ds, op, settings, rt = synth
    captured = []
    real = S.build_ebm

    def spy(params):
        captured.append(params["interactions"])
        return real(params)
    monkeypatch.setattr(S, "build_ebm", spy)
    calls = []
    real_measure = S.fast_strength

    def mspy(model, X, y, fs, scoring):
        calls.append(dict(scoring))
        return real_measure(model, X, y, fs, scoring)
    monkeypatch.setattr(S, "fast_strength", mspy)
    spec_n = {"family": "native", "input": "F", "k": 3, "interaction_bins": 8, "grid": "reg", "selector": "native"}
    r = S.run_cell(rt, ds, op, "NAT_TEST", spec_n, verbose=False)
    assert all(c == 3 and isinstance(c, int) for c in captured)
    assert r["n_pairs"] == 3 and r["n_features"] == 30
    n_native = len(captured)
    spec_a = {"family": "aligned", "input": "C", "k": 2, "interaction_bins": 16, "grid": "reg", "selector": "fast"}
    S.run_cell(rt, ds, op, "ALN_TEST", spec_a, verbose=False)
    aligned_learners = [c for c in captured[n_native:] if c != 0]
    assert aligned_learners and all(isinstance(c, list) and len(c) == 2 for c in aligned_learners)
    assert {c["reg_lambda"] for c in calls} == {0.0, 1.0}
    for c in calls:
        assert c["min_samples_leaf"] == 20 and c["min_hessian"] == 1e-4 and c["max_interaction_bins"] == 16


def test_native_full_input_retains_column_beyond_compact_range(synth):
    ds, op, settings, rt = synth
    fs = S.feature_set(ds, "F")
    rows = op.train
    X, y = S.matrix(ds, fs, rows), ds.labels(rows)
    params = settings.reg_params(fs.n, settings.reg_grid[0], 5, 16, 1)
    params.update(max_rounds=200, early_stopping_rounds=0)
    model = S.build_ebm(params)
    model.fit(X, y, bags=S.grouped_bags(y, ds.groups_of(rows), 2027, rows))
    struct = S.check_structure(model, fs, "native", 5)
    assert any(max(p) > 9 for p in struct["pairs"])
    assert [3, 27] in struct["pairs"], "the planted interaction (column 27) should be ranked by native FAST"


def test_probe_reuses_identical_reference_for_both_lambdas(synth, monkeypatch):
    ds, op, settings, rt = synth
    seen = []
    real = S.fast_strength

    def spy(model, X, y, fs, scoring):
        seen.append((id(model), S.digest(X.tolist() if False else X.shape), scoring["reg_lambda"]))
        return real(model, X, y, fs, scoring)
    monkeypatch.setattr(S, "fast_strength", spy)
    r = S.run_probe(rt, ds, op, "outer_train", "C", {"max_bins": 16, "reg_lambda": 1.0})
    assert len(seen) == 2 and seen[0][0] == seen[1][0] and {seen[0][2], seen[1][2]} == {0.0, 1.0}
    assert r["outer_scoring"] is False
    assert len(list((rt.root / "fit_events.jsonl").read_text().splitlines())) == 2



def test_heldout_rows_never_enter_any_fit(synth, monkeypatch):
    ds, op, settings, rt = synth
    forbidden_outer = set(op.eval.tolist())
    observed = []
    real_fit = S.Runtime.fit

    def guard(self, model, X, y, bags, fit_id, kind, meta):
        observed.append((fit_id, X.shape[0]))
        return real_fit(self, model, X, y, bags, fit_id, kind, meta)
    monkeypatch.setattr(S.Runtime, "fit", guard)
    real_matrix = S.matrix

    def mguard(ds_, fs, rows):
        return real_matrix(ds_, fs, rows)
    spec = {"family": "aligned", "input": "C", "k": 2, "interaction_bins": 16, "grid": "reg", "selector": "freq"}
    r = S.run_cell(rt, ds, op, "ALN_SENT", spec, verbose=False)
    d = rt.root / "cells" / "r2027" / "f0" / "ALN_SENT" / "attempt_001"
    fits = S.read(d / "fits.json")
    from ecg_smart_interactions.core import array_digest
    allowed = {array_digest(tr) for tr, _ in op.inner} | {array_digest(tr) for tr, _ in op.cal} | {array_digest(op.train)}
    assert {f["rows_digest"] for f in fits} <= allowed
    for mp in (rt.root / "screening").glob("*/manifest.json"):
        mem = np.load(mp.parent / "members.npz")
        for k in mem.files:
            assert not set(mem[k].tolist()) & forbidden_outer
        parent = set(mem["rows_-1"].tolist())
        for k in mem.files:
            assert set(mem[k].tolist()) <= parent

    for f in fits:
        if f["kind"].startswith("inner_"):
            j = int(f["kind"].split("_")[2])
            assert f["rows_digest"] == array_digest(op.inner[j][0])


def test_verifier_rejects_same_length_row_swap(synth):
    ds, op, settings, rt = synth
    fs = S.feature_set(ds, "C")
    rows = op.train
    X, y = S.matrix(ds, fs, rows), ds.labels(rows)
    trace = S.subset_trace(ds, fs, rows, X, y)
    trace.update(fit_id="t", n_features_fitted=fs.n,
                 bags_digest=V.array_digest(S.grouped_bags(y, ds.groups_of(rows), 2027, rows)))
    V.check_trace(ds, fs, trace, rows, 2027, "native")
    swapped = rows.copy()
    swapped[0] = op.eval[0]
    with pytest.raises(S.IntegrityError):
        V.check_trace(ds, fs, trace, np.sort(swapped), 2027, "native")



def test_sigmoid_formula_clipping_and_orientation_flag():
    p = np.array([0.0, 1e-20, 0.2, 0.5, 0.8, 1.0, 1 - 1e-20, 0.3])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    c = fit_sigmoid(p, y)
    z = np.log(np.clip(p, 1e-15, 1 - 1e-15) / (1 - np.clip(p, 1e-15, 1 - 1e-15)))
    manual = 1 / (1 + np.exp(c["a_"] * z + c["b_"]))
    np.testing.assert_allclose(apply_sigmoid(c, p)[0], manual, rtol=0, atol=1e-12)
    assert c["oof_clipped"] == 4 and c["effective_slope"] > 0 and not c["orientation_flag"]
    flipped = fit_sigmoid(p, 1 - y)
    assert flipped["orientation_flag"]


def test_threshold_tie_classified_positive():
    y = np.array([0] * 10 + [1])
    p = np.array([.1, .1, .2, .2, .3, .3, .4, .4, .45, .5, .5])
    cut, table, info = design_threshold(y, p, 0.9)
    assert info["train_specificity"] == 0.9 and not info["is_no_positive_sentinel"]
    flags = apply_policy(y, p, cut)
    assert cut == 0.5 and flags["TP"] == 1 and flags["FP"] == 1

    cut9, _, info9 = design_threshold(y[1:], p[1:], 0.9)
    assert info9["is_no_positive_sentinel"] and cut9 > 0.5


def test_outer_label_mutation_cannot_change_selection_calibration_or_threshold(synth, tmp_path):
    ds, op, settings, rt = synth
    spec = {"family": "additive", "input": "C", "k": 0, "interaction_bins": 16, "grid": "reg", "selector": "none"}
    a = S.run_cell(rt, ds, op, "ADD_T", spec, verbose=False)
    y2 = ds.y.copy()
    pos = np.searchsorted(ds.row_index, op.eval)
    y2[pos] = 1 - y2[pos]
    ds2 = Dataset(ds.X, y2, ds.row_index, ds.group, ds.full, ds.compact, "s", "s")
    rt2 = S.Runtime(tmp_path / "run2", "synthetic-freeze", 1e18, settings)
    b = S.run_cell(rt2, ds2, op, "ADD_T", spec, verbose=False)
    assert a["selected_position"] == b["selected_position"] and a["cutoff"] == b["cutoff"]
    assert a["calibrator"]["a_"] == b["calibrator"]["a_"] and a["calibrator"]["b_"] == b["calibrator"]["b_"]
    assert a["raw"]["pauc"] != b["raw"]["pauc"]



def test_adaptive_two_stage_differs_from_naive_joint_and_ignores_outer():
    t = 1e-12


    caps = [{"arm": "K10_B16", "inner_means": [
                {"candidate_position": 0, "mean_pauc": 1.0, "mean_ap": 0.10, "mean_bce": 0.2, "n_folds": 3},
                {"candidate_position": 1, "mean_pauc": 1.0 - 0.9 * t, "mean_ap": 0.95, "mean_bce": 0.2, "n_folds": 3}]},
            {"arm": "K10_B32", "inner_means": [
                {"candidate_position": 0, "mean_pauc": 1.0 - 1.5 * t, "mean_ap": 0.99, "mean_bce": 0.2, "n_folds": 3},
                {"candidate_position": 1, "mean_pauc": 0.5, "mean_ap": 0.99, "mean_bce": 0.1, "n_folds": 3}]}]
    choice = S.adaptive_choice(caps, t)
    assert [w["winner_candidate"] for w in choice["stage2_table"]] == [1, 0]
    assert choice["arm"] == "K10_B32"

    flat = [(ci, c) for ci, cap in enumerate(caps) for c in cap["inner_means"]]
    top = max(c["mean_pauc"] for _, c in flat)
    keep = [x for x in flat if x[1]["mean_pauc"] >= top - t]
    best_ap = max(x[1]["mean_ap"] for x in keep)
    keep = [x for x in keep if x[1]["mean_ap"] >= best_ap - t]
    assert keep[0][0] == 0, "naive joint selection picks the first capacity; two-stage picks the second"

    noisy = [{**c, "outer_pauc": 0.01 * i} for i, c in enumerate(caps)]
    assert S.adaptive_choice(noisy, t)["arm"] == choice["arm"]


def test_adaptive_capacity_order_tiebreak():
    m = [{"candidate_position": 0, "mean_pauc": 0.8, "mean_ap": 0.5, "mean_bce": 0.1, "n_folds": 3}]
    caps = [{"arm": f"cap{i}", "inner_means": m} for i in range(6)]
    assert S.adaptive_choice(caps)["capacity_position"] == 0


def test_capacity_order_and_hgb_grid():
    s = S.Settings()
    assert s.capacities == [(10, 16), (10, 32), (25, 16), (25, 32), (50, 16), (50, 32)]
    assert len(s.hgb_grid) == 24
    assert s.hgb_grid[0] == {"max_leaf_nodes": 7, "l2_regularization": 0.0, "min_samples_leaf": 10}
    assert s.hgb_grid[1] == {"max_leaf_nodes": 7, "l2_regularization": 0.0, "min_samples_leaf": 20}
    assert s.hgb_grid[-1] == {"max_leaf_nodes": 31, "l2_regularization": 100.0, "min_samples_leaf": 20}
    p = s.hgb_params(s.hgb_grid[5], 9)
    assert p["max_iter"] == 200 and p["learning_rate"] == 0.05 and p["early_stopping"] is False
    assert p["class_weight"] is None
    old4 = [{"max_leaf_nodes": a, "l2_regularization": b, "min_samples_leaf": 20} for a in (7, 15) for b in (1.0, 10.0)]
    assert all(c in s.hgb_grid for c in old4)
    arms = S.arm_registry(s)
    assert sum(a["family"] == "native" for a in arms.values()) == 12 and len(arms) == 12 + 1 + 2 + 2



def test_screen_cache_hits_only_for_identical_dependencies(synth):
    ds, op, settings, rt = synth
    fs = S.feature_set(ds, "C")
    rows = op.inner[0][0]
    c0, c1 = settings.reg_grid
    k = lambda r, c, s=settings: S.digest(S.context_identity(ds, fs, r, 2027, c, s, "z"))
    assert k(rows, c0) == k(rows, c0)
    assert k(rows, c0) != k(rows, c1), "lambda changes identity"
    assert k(rows, c0) != k(rows, {"max_bins": 32, "reg_lambda": 0.0}), "main bins change identity"
    assert k(rows, c0) != k(op.train, c0), "parent and nested subsets are distinct"
    assert k(rows, c0) != k(op.cal[0][0], c0)
    assert S.digest(S.context_identity(ds, fs, rows, 2028, c0, settings, "z")) != k(rows, c0)
    first = S.screen(rt, ds, fs, rows, 2027, c0)
    second = S.screen(rt, ds, fs, rows, 2027, c0)
    assert not first["cache_hit"] and second["cache_hit"]
    np.testing.assert_array_equal(first["full_order"], second["full_order"])



def test_interrupted_attempt_preserved_and_second_attempt_completes(synth, monkeypatch):
    ds, op, settings, rt = synth
    spec = {"family": "hgb", "input": "F", "k": 0, "interaction_bins": None, "grid": "hgb", "selector": "none"}
    real = S.Runtime.fit
    state = {"n": 0}

    def flaky(self, *a, **k):
        state["n"] += 1
        if state["n"] == 4:
            raise KeyboardInterrupt("simulated stop")
        return real(self, *a, **k)
    monkeypatch.setattr(S.Runtime, "fit", flaky)
    with pytest.raises(KeyboardInterrupt):
        S.run_cell(rt, ds, op, "HGB_T", spec, verbose=False)
    monkeypatch.setattr(S.Runtime, "fit", real)
    r = S.run_cell(rt, ds, op, "HGB_T", spec, verbose=False)
    path = rt.root / "cells" / "r2027" / "f0" / "HGB_T"
    assert (path / "attempt_001" / "failure.json").exists()
    assert len(S.read(path / "attempt_001" / "fits.json")) == 3
    assert S.read(path / "completion.json")["attempt"] == "attempt_002"

    n_events = len((rt.root / "fit_events.jsonl").read_text().splitlines())
    assert S.run_cell(rt, ds, op, "HGB_T", spec, verbose=False) == r
    assert len((rt.root / "fit_events.jsonl").read_text().splitlines()) == n_events

    comp = S.read(path / "completion.json")
    pq = path / "attempt_002" / "predictions.parquet"
    pq.rename(pq.with_suffix(".bak"))
    with pytest.raises(S.IntegrityError, match="missing"):
        S.completed_record(path, comp["identity"])
    pq.with_suffix(".bak").rename(pq)
    with (path / "attempt_002" / "result.json").open("a") as f:
        f.write(" ")
    with pytest.raises(S.IntegrityError, match="hash"):
        S.completed_record(path, comp["identity"])


def test_attempt_limit_and_absolute_ceiling(synth, tmp_path):
    ds, op, settings, rt = synth
    path = rt.root / "cells" / "r2027" / "f0" / "X"
    (path / "attempt_001").mkdir(parents=True)
    (path / "attempt_002").mkdir()
    spec = {"family": "hgb", "input": "C", "k": 0, "interaction_bins": None, "grid": "hgb", "selector": "none"}
    with pytest.raises(S.IntegrityError, match="attempt limit"):
        S.run_cell(rt, ds, op, "X", spec, verbose=False)
    rt2 = S.Runtime(tmp_path / "cap", "z", 1e18, settings, attempt_cap=2)
    rt2.event({"event": "start", "fit_id": "a", "kind": "base"})
    rt2.event({"event": "start", "fit_id": "b", "kind": "base"})
    with pytest.raises(S.BudgetExceeded):
        rt2.event({"event": "start", "fit_id": "c", "kind": "base"})
    rt3 = S.Runtime(tmp_path / "dl", "z", 0.0, settings)
    with pytest.raises(S.BudgetExceeded):
        S.run_cell(rt3, ds, op, "Y", spec, verbose=False)



def test_fold_first_aggregation_differs_from_pooled():
    from sklearn.metrics import roc_auc_score
    y1, p1 = np.array([0, 1, 0, 1]), np.array([.1, .9, .2, .8])
    y2 = np.array([0] * 20 + [1] * 4)
    p2 = np.r_[np.linspace(.5, .99, 20), np.linspace(.01, .4, 4)]
    fold_mean = np.mean([roc_auc_score(y1, p1), roc_auc_score(y2, p2)])
    pooled = roc_auc_score(np.r_[y1, y2], np.r_[p1, p2])
    assert abs(fold_mean - 0.5) < 1e-12 and abs(pooled - fold_mean) > 0.05
    frame = pd.DataFrame({"arm": "A", "view": "raw", "metric": "auroc", "repeat": [1, 1], "fold": [0, 1],
                          "value": [roc_auc_score(y1, p1), roc_auc_score(y2, p2)]})
    reps = frame.groupby(["arm", "view", "metric", "repeat"]).value.mean()
    assert abs(reps.iloc[0] - fold_mean) < 1e-15


def test_cli_help_and_argument_validation(capsys):
    import smart_capacity_alignment_v3 as R
    with pytest.raises(SystemExit) as e:
        R.main(["--help"])
    assert e.value.code == 0
    assert "status" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        R.main(["train"])
    with pytest.raises(SystemExit):
        R.main(["status", "--workers", "0"])


def _refresh_receipt(path):
    comp = S.read(path / "completion.json")
    d = path / comp["attempt"]
    comp["files"] = {f: S.filehash(d / f) for f in comp["files"]}
    S.write(path / "completion.json", comp)


def test_producer_verifier_accepts_clean_cell_and_rejects_corrupted_copies(synth, tmp_path):
    import shutil
    ds, op, settings, rt = synth
    spec = {"family": "native", "input": "F", "k": 2, "interaction_bins": 8, "grid": "reg", "selector": "native"}
    S.run_cell(rt, ds, op, "NAT_V", spec, verbose=False)
    out = V.verify_cell(ds, op, "NAT_V", spec, settings, rt.root, rt.frozen, {})
    assert out["prediction_error"] == 0.0 and out["fits"] == 2 * 3 + 3 + 1
    corruptions = {
        "prediction": lambda d: pd.read_parquet(d / "predictions.parquet").assign(
            raw=lambda x: x.raw.where(x.index != 0, x.raw + 1e-9)).to_parquet(d / "predictions.parquet", index=False),
        "calibrator": lambda d: S.write(d / "result.json", {**S.read(d / "result.json"), "calibrator": {
            **S.read(d / "result.json")["calibrator"], "a_": S.read(d / "result.json")["calibrator"]["a_"] + 1e-6}}),
        "fit_rows": lambda d: S.write(d / "fits.json", [{**f, "rows_digest": "0" * 64} if i == 0 else f
                                                        for i, f in enumerate(S.read(d / "fits.json"))]),
        "selection": lambda d: S.write(d / "result.json", {**S.read(d / "result.json"),
                                                           "selected_position": 1 - S.read(d / "result.json")["selected_position"]}),
    }
    for name, corrupt in corruptions.items():
        copy = tmp_path / f"copy_{name}"
        shutil.copytree(rt.root, copy)
        cell = copy / "cells" / "r2027" / "f0" / "NAT_V"
        corrupt(cell / S.read(cell / "completion.json")["attempt"])
        _refresh_receipt(cell)
        with pytest.raises(S.IntegrityError):
            V.verify_cell(ds, op, "NAT_V", spec, settings, copy, rt.frozen, {})
