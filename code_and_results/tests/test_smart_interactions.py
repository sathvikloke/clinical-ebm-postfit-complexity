
import json

import numpy as np
import pandas as pd
import pytest

from ecg_smart_interactions import core, screening
from ecg_smart_interactions.cells import CellError, Fitter, calibrate, select_candidate
from ecg_smart_interactions.data import Dataset, IntakeError, grouped_folds
from ecg_smart_interactions.estimators import (apply_sigmoid, build_ebm, build_hgb, clipped_logit,
                                               ebm_reconstruct_check, ebm_structure, fit_sigmoid, positive_proba)
from ecg_smart_interactions.selectors import (PAIRS, fast_select, frequency_select, group_subsample,
                                              mean_rank_select, normalize_fast, random_pairs, ranking_from_strength)

CFG = core.load_config()


def synth(n=600, seed=0, offset=1000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 74))
    X[rng.random((n, 74)) < 0.01] = np.nan
    X[:, 5] = np.nan if False else X[:, 5]
    logit = -2.2 + X[:, 0] + 0.8 * np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    rows = np.sort(rng.choice(np.arange(offset, offset + 10 * n), size=n, replace=False))
    group = np.arange(n)
    X[1] = X[0]; y[1] = y[0]; group[1] = group[0]
    full = tuple(f"f{i}" for i in range(74))
    return Dataset(X=X, y=y, row_index=rows, group=group, full=full, compact=full[:25], source_sha256="s" * 64,
                   feature_manifest_sha256="m" * 64)


def test_seed_canonical_and_order_free():
    a = core.derive_seed(2027, [5, 3, 9], "final_learner")
    b = core.derive_seed(2027, [9, 5, 3], "final_learner")
    assert a == b and 0 <= a < 2 ** 32
    assert a != core.derive_seed(2028, [5, 3, 9], "final_learner")
    assert a != core.derive_seed(2027, [5, 3, 9], "half_assignment")
    with pytest.raises(ValueError):
        core.derive_seed(2027, [1], "not_a_purpose")
    text = json.dumps({"campaign_id": "smart_interactions_v1", "purpose": "final_learner", "repeat": 2027,
                       "rows": [3, 5, 9], "subsample_index": 0}, sort_keys=True, separators=(",", ":"))
    import hashlib
    assert a == int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def test_pair_universe_and_ranking_ties():
    assert len(PAIRS) == 300 and PAIRS[0] == (0, 1) and PAIRS[-1] == (23, 24)
    s = np.zeros(300); s[[5, 7, 2]] = 1.0
    assert list(ranking_from_strength(s)[:3]) == [2, 5, 7]
    with pytest.raises(ValueError):
        normalize_fast([((0, 1), 0.1)])


def test_frequency_mean_rank_and_budget_rules():
    base = np.arange(300)

    orders = []
    for b in range(12):
        o = base.copy()
        if b < 7:
            o = np.r_[[0, 1, 2, 3, 50], np.delete(base, [0, 1, 2, 3, 50])]
        else:
            o = np.r_[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.delete(base, list(range(10)))][:300]
        orders.append(o)
    f10, _ = frequency_select(orders, 10)
    m10, _ = mean_rank_select(orders, 10)
    f5, _ = frequency_select(orders, 5)
    assert len(f10) == 10 and len(set(f10)) == 10

    orders2 = [np.r_[[0], [299], np.delete(base, [0, 299])] for _ in range(7)] + \
              [np.r_[[0], np.delete(base, [0, 299]), [299]] for _ in range(5)]
    fr, _ = frequency_select(orders2, 2)
    mr, _ = mean_rank_select(orders2, 2)
    assert PAIRS[299] in fr and PAIRS[299] not in mr

    P, Q = [100, 101, 102, 103, 104], [200, 201, 202, 203, 204]
    rest = [x for x in base if x not in P + Q]

    def order_with(front):
        o = list(front) + [x for x in rest if x not in front]
        return np.array(o[:300] if len(o) >= 300 else o + [x for x in base if x not in o])

    orders3 = [np.array(P + Q + rest) for _ in range(7)] + \
              [np.array(rest[:5] + Q + rest[5:15] + P + rest[15:]) for _ in range(5)]
    assert all(len(set(o)) == 300 for o in orders3)
    t5, _ = frequency_select(orders3, 5)
    t10, _ = frequency_select(orders3, 10)
    assert set(t5) != set(t10[:5])


def test_random_pairs_fixed():
    for s in (1101, 1102, 1103):
        a, b = random_pairs(s), random_pairs(s)
        assert a == b and len(set(a)) == 10
    assert random_pairs(1101) != random_pairs(1102)


def test_group_subsample_keeps_groups_and_strata():
    g = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 1])
    m = group_subsample(g, y, 7, 0.8)
    assert m[0] == m[1]
    pos_groups = {0, 5, 8}
    kept_pos = {int(x) for x in np.unique(g[m]) if x in pos_groups}
    assert len(kept_pos) == max(1, int(np.floor(0.8 * 3)))


def test_mapping_noncontiguous_and_shuffled():
    ds = synth()
    rows = ds.row_index[[10, 3, 7]]
    assert np.array_equal(ds.positions(rows), [10, 3, 7])
    with pytest.raises(IntakeError):
        ds.positions([ds.row_index.max() + 1])


def test_grouped_folds_partition_and_keep_duplicates():
    ds = synth()
    folds = grouped_folds(ds, ds.row_index, 3, 11)
    for tr, va in folds:
        assert not (set(tr) & set(va))
        dup = set(ds.row_index[[0, 1]])
        assert dup <= set(va) or not (dup & set(va))


def test_calibration_formula_clipping_and_orientation():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    p = np.clip(0.1 + 0.6 * y + 0.2 * rng.random(500), 0, 1)
    p[0], p[1] = 0.0, 1.0
    params = fit_sigmoid(p, y)
    assert params["oof_clipped"] == 2 and params["formula_vs_sklearn_max_abs"] < 1e-12
    assert params["effective_slope"] > 0 and not params["orientation_flag"]
    cal, n = apply_sigmoid(params, p)
    z, _ = clipped_logit(p)
    assert np.allclose(cal, 1 / (1 + np.exp(params["a_"] * z + params["b_"])))


def test_threshold_ties_and_sentinel():
    from ecg_smart_reciprocal.metrics import design_threshold
    y = np.array([0, 0, 0, 0, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    cut, _, info = design_threshold(y, p, 0.9)
    assert info["is_no_positive_sentinel"] and cut > 0.5


def test_select_candidate_rule():
    t = pd.DataFrame({"candidate_position": [0, 1, 2, 3], "mean_pauc": [0.7, 0.8, 0.8, 0.6],
                      "mean_ap": [0.3, 0.4, 0.4 + 5e-13, 0.9], "mean_bce": [0.2, 0.19, 0.18, 0.1]})
    assert select_candidate(t) == 2


def test_ebm_structure_reconstruction_serialization_and_missing(tmp_path):
    ds = synth()
    X, y = ds.matrix(ds.row_index, "compact"), ds.labels(ds.row_index)
    X[:, 4] = np.nan
    m = build_ebm(CFG, 25, [(0, 1), (1, 2)], 200, 3, 1)
    m.fit(X, y)
    st = ebm_structure(m, 25, [(0, 1), (1, 2)])
    assert st["ok"] and st["n_main"] == 25 and st["n_pairs"] == 2
    assert ebm_reconstruct_check(m, X) < 1e-9
    import joblib
    joblib.dump(m, tmp_path / "m.joblib")
    m2 = joblib.load(tmp_path / "m.joblib")
    Xt = X[:20].copy(); Xt[0, :] = np.nan; Xt[1, 0] = 1e6
    assert np.array_equal(positive_proba(m, Xt), positive_proba(m2, Xt))
    h = build_hgb(CFG, 7, 1.0, 0).fit(ds.matrix(ds.row_index, "full"), y)
    assert np.isfinite(positive_proba(h, ds.matrix(ds.row_index, "full"))).all()


def _fake_screening(monkeypatch, tmp_path):
    monkeypatch.setattr(screening, "SCREEN_DIR", tmp_path / "screening")
    (tmp_path / "screening").mkdir()


def test_screening_cache_identity_and_reuse(monkeypatch, tmp_path):
    _fake_screening(monkeypatch, tmp_path)
    cfg = json.loads(json.dumps(CFG))
    cfg["selector"]["subsamples"] = 3
    cfg["selector"]["reference_additive"]["max_rounds"] = 50
    ds = synth()
    rows = ds.row_index[:400]
    r1 = screening.build_context(ds, cfg, 2027, rows, "rt", "code", "cfg", "t1")
    r2 = screening.build_context(ds, cfg, 2027, rows, "rt", "code", "cfg", "t2")
    assert r1["built"] and not r2["built"] and r1["key"] == r2["key"]
    ctx = screening.load_context(ds, cfg, 2027, rows, "rt", "code", "cfg")
    assert len(ctx["sub_orders"]) == 3 and len(ctx["full_order"]) == 300

    y2 = ds.y.copy(); y2[ds.positions(rows[:1])] = 1 - y2[ds.positions(rows[:1])]
    ds2 = Dataset(**{**ds.__dict__, "y": y2})
    keys = {r1["key"]}
    for variant in [(ds2, cfg, rows, "rt"), (ds, cfg, rows[:300], "rt"),
                    (Dataset(**{**ds.__dict__, "source_sha256": "t" * 64}), cfg, rows, "rt"), (ds, cfg, rows, "rt2")]:
        p = screening.screening_payload(variant[0], variant[1], 2027, variant[2], variant[3], "code", "cfg")
        keys.add(screening.context_key(p))
    cfg2 = json.loads(json.dumps(cfg)); cfg2["selector"]["reference_additive"]["max_leaves"] = 2
    keys.add(screening.context_key(screening.screening_payload(ds, cfg2, 2027, rows, "rt", "code", "cfg")))
    perm = Dataset(**{**ds.__dict__, "compact": tuple(reversed(ds.compact))})
    keys.add(screening.context_key(screening.screening_payload(perm, cfg, 2027, rows, "rt", "code", "cfg")))
    assert len(keys) == 7
    with pytest.raises(screening.CacheError):
        screening.load_context(ds, cfg, 2027, rows[:300], "rt", "code", "cfg")


def test_nested_fit_uses_only_permitted_rows_and_oof_coverage(monkeypatch, tmp_path):
    _fake_screening(monkeypatch, tmp_path)
    cfg = json.loads(json.dumps(CFG))
    cfg["selector"]["subsamples"] = 2
    cfg["selector"]["reference_additive"]["max_rounds"] = 30
    ds = synth()
    parent = ds.row_index[:450]
    folds = grouped_folds(ds, parent, 3, 5)
    ident = {"runtime_key": "rt", "screening_code": "code", "config_sha256": "cfg"}
    for tr, _ in folds:
        screening.build_context(ds, cfg, 2027, tr, "rt", "code", "cfg", "t")
    seen = []
    orig = Dataset.matrix
    monkeypatch.setattr(Dataset, "matrix", lambda self, rows, s: (seen.append(set(np.asarray(rows).tolist())),
                                                                  orig(self, rows, s))[1])
    f = Fitter(ds, cfg, 2027, ident)
    params, oof = calibrate(f, "C_FREQ10", {"max_rounds": 30, "max_leaves": 2}, folds, parent)
    sentinel = set(ds.row_index[450:].tolist())
    assert all(not (s & sentinel) for s in seen)
    for (tr, va), rec in zip(folds, f.fits):
        assert rec["rows_digest"] == core.array_digest(np.sort(tr))
        assert rec["selection"]["screening_key"]
    assert np.array_equal(oof.row_index.to_numpy(), np.sort(parent))
    bad = [(tr, va[1:]) for tr, va in folds]
    with pytest.raises(CellError):
        calibrate(Fitter(ds, cfg, 2027, ident), "C_RAND10_A", {"max_rounds": 30, "max_leaves": 2}, bad, parent)


def test_external_reader_allowlist(tmp_path):
    from ecg_smart_interactions.export import ExportError, read_external_predictors
    p = tmp_path / "ext.csv"
    p.write_text("Outcome_Occlusion_MI,a,b\n1,0.5,\n0,1.5,2\n")
    f = read_external_predictors(p, ["a", "b"])
    assert list(f.columns) == ["a", "b"] and "Outcome_Occlusion_MI" not in f.columns
    with pytest.raises(ExportError):
        read_external_predictors(p, ["a", "Outcome_Occlusion_MI"])
    with pytest.raises(ExportError):
        read_external_predictors(p, ["a", "zzz"])
