





from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_capacity_v3 import science as S3  # noqa: E402
from ecg_smart_interactions.data import Dataset, OuterPartition, validate_folds  # noqa: E402
from ecg_smart_interactions.estimators import apply_sigmoid, fit_sigmoid  # noqa: E402
from ecg_smart_reciprocal.metrics import design_threshold, apply_policy  # noqa: E402
from ecg_smart_validation_v4 import core as C  # noqa: E402
from ecg_smart_validation_v4 import final as FN  # noqa: E402
from ecg_smart_validation_v4 import stability as ST  # noqa: E402
from ecg_smart_validation_v4 import external as EX  # noqa: E402
from ecg_smart_validation_v4 import verify as VF  # noqa: E402

spec = importlib.util.spec_from_file_location("chk_v4", REPO / "scripts/check_smart_validation_v4.py")
CHK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CHK)

TINY = {"max_rounds": 25, "early_stopping_rounds": 5, "smoothing_rounds": 2, "interaction_smoothing_rounds": 2,
        "min_samples_leaf": 3}


def synthetic_dataset(n=300, n_full=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_full))
    X[rng.random((n, n_full)) < 0.03] = np.nan
    lo = 1.5 * np.nan_to_num(X[:, 3]) * np.nan_to_num(X[:, 20]) + 0.6 * np.nan_to_num(X[:, 0]) - 1.2
    y = (rng.random(n) < 1 / (1 + np.exp(-lo))).astype(np.int8)
    X[5] = X[4]
    y[5] = y[4]
    full = tuple(f"f{i:02d}" for i in range(n_full))
    compact = tuple(full[i] for i in (9, 0, 1, 2, 3, 4, 5, 6, 7, 8))
    g = np.arange(n)
    g[5] = g[4]
    return Dataset(X=X, y=y, row_index=np.arange(n, dtype=np.int64), group=g.astype(np.int64), full=full,
                   compact=compact, source_sha256="synthetic", feature_manifest_sha256="synthetic")


def folds(ds, rows, k, seed):
    rows = np.sort(rows)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(np.sort(rows[a]), np.sort(rows[b])) for a, b in cv.split(np.zeros(len(rows)), ds.labels(rows),
                                                                    ds.groups_of(rows))]


class FakeIntake:
    def __init__(self, ds):
        self.ds = ds
        self._final = {"rows": ds.row_index.copy(), "inner": folds(ds, ds.row_index, 3, 1),
                       "cal": folds(ds, ds.row_index, 3, 2)}
        tr, ev = folds(ds, ds.row_index, 4, 3)[0]
        self.op = OuterPartition(2027, 0, tr, ev)
        h0, h1 = folds(ds, tr, 2, 4)[0]
        self._halves = {0: h1, 1: h0}

    def fs(self, i):
        return S3.feature_set(self.ds, i)

    def final_sets(self, r):
        C.check_final_sets(self.ds, self._final)
        return self._final

    def half(self, r, f, h):
        rows = self._halves[h]
        cal = folds(self.ds, rows, 3, 10 + h)
        C.check_half(self.ds, self.op, rows, self._halves[1 - h], cal)
        return rows, cal, self.op


class SynthSettings(S3.Settings):
    def __init__(self):
        super().__init__(overrides=TINY, hgb_overrides={"max_iter": 8})
        self.reg_grid = [{"max_bins": 16, "reg_lambda": 0.0}, {"max_bins": 16, "reg_lambda": 1.0}]
        self.hgb_grid = self.hgb_grid[:3]
        self.capacities = [(2, 8), (4, 8)]

    def reg_params(self, n, cand, inter, bins, s):
        p = super().reg_params(n, {"max_bins": 64, "reg_lambda": cand["reg_lambda"]}, inter, bins, s)
        p["max_bins"] = int(cand["max_bins"])
        return p


@pytest.fixture()
def synth(monkeypatch, tmp_path):
    monkeypatch.setitem(S3.INPUT_SPECS, "C", {"dataset_name": "compact", "manifest_key": "compact_predictors",
                                              "config_label": "s10", "n": 10, "pairs": 45})
    monkeypatch.setitem(S3.INPUT_SPECS, "F", {"dataset_name": "full", "manifest_key": "full_predictors",
                                              "config_label": "s30", "n": 30, "pairs": 435})
    ds = synthetic_dataset()
    intake = FakeIntake(ds)
    st = SynthSettings()
    rt = S3.Runtime(tmp_path / "v4", "synthetic-F0", 1e18, st, max_attempts=2, attempt_cap=3096)
    return intake, st, rt



def _inner(cands, scores):
    rows = []
    for c in cands:
        for j in range(3):
            p, a, b = scores[c["position"]]
            rows.append({"candidate_position": c["position"], "capacity_position": c["capacity_position"],
                         "reg_position": c["reg_position"], "inner_fold": j, "pauc": p, "ap": a, "bce": b})
    return pd.DataFrame(rows)


def test_hierarchical_differs_from_global_and_fixed_gets_own_winner():
    st = SynthSettings()
    cands = FN.candidates(st, "native_adaptive")
    t = 1e-12
    scores = {0: (1.0, .10, .2), 1: (1.0 - .9 * t, .95, .2),
              2: (1.0 - 1.5 * t, .99, .2), 3: (.5, .99, .1)}
    inner = _inner(cands, scores)
    pos, ev = FN.select("native_adaptive", inner, cands, st.capacities)
    assert pos == 2, "two-stage chooses capacity 1 (stage-2 tolerance relative to stage-1 winners)"
    flat = [(p, s) for p, s in scores.items()]
    top = max(s[0] for _, s in flat)
    keep = [x for x in flat if x[1][0] >= top - t]
    assert max(keep, key=lambda x: x[1][1])[0] == 1, "a naive global sort would choose position 1"
    fpos, fev = FN.select("native_fixed", inner, cands, st.capacities, capacity=(2, 8))
    assert fpos == 1 and fev["winner_reg_position"] == 1


@pytest.mark.parametrize("corrupt", ["missing", "duplicate", "nonfinite"])
def test_invalid_inner_tables_fail(corrupt):
    st = SynthSettings()
    cands = FN.candidates(st, "native_adaptive")
    inner = _inner(cands, {c["position"]: (0.7, 0.3, 0.2) for c in cands})
    if corrupt == "missing":
        inner = inner.iloc[1:]
    elif corrupt == "duplicate":
        inner = pd.concat([inner, inner.iloc[:1]])
    else:
        inner.loc[0, "pauc"] = np.nan
    with pytest.raises(C.IntegrityError):
        FN.select("native_adaptive", inner, cands, st.capacities)



def test_calibration_known_coefficients_clipping_and_full_precision_cutoff():
    rng = np.random.default_rng(1)
    z = rng.normal(size=4000)
    p = 1 / (1 + np.exp(-z))
    p[:3] = [0.0, 1e-30, 1.0]
    y = (rng.random(4000) < 1 / (1 + np.exp(-(1.7 * np.log(np.clip(p, 1e-15, 1 - 1e-15) /
                                                           (1 - np.clip(p, 1e-15, 1 - 1e-15))) - 0.4)))).astype(int)
    c = fit_sigmoid(p, y)
    assert abs(c["effective_slope"] - 1.7) < 0.2 and c["oof_clipped"] >= 3
    zz = np.log(np.clip(p, 1e-15, 1 - 1e-15) / (1 - np.clip(p, 1e-15, 1 - 1e-15)))
    np.testing.assert_allclose(apply_sigmoid(c, p)[0], 1 / (1 + np.exp(c["a_"] * zz + c["b_"])), atol=1e-13)
    cut, _, _ = design_threshold(y, apply_sigmoid(c, p)[0], 0.9)
    back = json.loads(json.dumps({"cutoff": cut}))["cutoff"]
    assert back == cut, "JSON round trip keeps full precision"
    near = np.array([cut, np.nextafter(cut, 0)])
    assert (near >= cut).tolist() == [True, False]


def test_threshold_ties_and_sentinel():
    y = np.array([0] * 10 + [1])
    p = np.array([.1, .1, .2, .2, .3, .3, .4, .4, .45, .5, .5])
    cut, _, info = design_threshold(y, p, 0.9)
    assert cut == .5 and apply_policy(y, p, cut)["FP"] == 1 and not info["is_no_positive_sentinel"]
    cut2, _, info2 = design_threshold(y[1:], p[1:], 0.9)
    assert info2["is_no_positive_sentinel"] and cut2 == np.nextafter(.5, np.inf)



def test_group_crossing_folds_rejected_and_parent_rows_in_clone_rejected(synth):
    intake, st, rt = synth
    ds = intake.ds
    bad = [(np.setdiff1d(ds.row_index, [4]), np.array([4])), (np.array([4]), np.setdiff1d(ds.row_index, [4]))]
    with pytest.raises(Exception):
        validate_folds(ds, ds.row_index, bad)
    sets = intake.final_sets(2027)
    fs = intake.fs("F")
    recipe = {"kind": "ebm", "k": 2, "bins": 8, "max_bins": 16, "reg_lambda": 0.0}
    _, rec = FN.fit_on_rows(rt, ds, fs, 2027, sets["cal"][0][0], recipe, "t:cal_0", "final", {"arm": "T"})
    rec["role"] = "cal_0"
    VF.check_fit_traces(ds, fs, [rec], {"cal_0": sets["cal"][0][0]}, 2027, "native")
    with pytest.raises(C.IntegrityError):
        VF.check_fit_traces(ds, fs, [rec], {"cal_0": sets["rows"]}, 2027, "native")
    rec2 = dict(rec, integer_interactions=[[3, 20], [0, 1]])
    with pytest.raises(C.IntegrityError):
        VF.check_fit_traces(ds, fs, [rec2], {"cal_0": sets["cal"][0][0]}, 2027, "native")


def test_explicit_pair_list_refused_by_builder(synth):
    intake, st, rt = synth
    with pytest.raises(C.IntegrityError):
        FN.build(type("S", (), {"reg_params": lambda self, *a: {"interactions": [(0, 1)]}})(), intake.fs("F"),
                 {"kind": "ebm", "k": 2, "bins": 8, "max_bins": 16, "reg_lambda": 0.0}, 1)



def test_final_adapter_has_no_eval_branch_and_alias_logic(synth, monkeypatch):
    intake, st, rt = synth
    monkeypatch.setitem(FN.FINAL_SPECS["NAT_F_K10_B16"], "capacity", (2, 8))
    comp = FN.run_final(rt, intake, "NAT_F_ADAPT", 2027, verbose=False)
    d = rt.root / "private/final/NAT_F_ADAPT/r2027" / comp["attempt"]
    res = C.read(d / "result.json")
    assert "eval" not in res and "raw" not in res and res["fits"] == 4 * 3 + 4
    assert res["controls"]["view_note"].startswith("training controls")
    fits = C.read(d / "fits.json")
    assert all(isinstance(f["integer_interactions"], int) for f in fits)
    cal_rows = {f["role"]: f["rows_digest"] for f in fits}
    assert cal_rows["final"] == C.array_digest(intake.final_sets(2027)["rows"])
    fixed = FN.run_fixed_from_adaptive(rt, intake, "NAT_F_K10_B16", 2027, verbose=False)
    if res["selected_recipe"]["k"] == 2 and fixed["state"] == "aliased_verified":
        assert fixed["new_fits"] == 0

    rt2 = S3.Runtime(rt.root.parent / "v4b", "synthetic-F0", 1e18, st, 2, 3096)
    FN.run_final(rt2, intake, "NAT_F_ADAPT", 2027, verbose=False)
    pres = C.read(sorted((rt2.root / "private/final/NAT_F_ADAPT/r2027").glob("attempt_*"))[0] / "result.json")
    real_select = FN.select

    def other(family, inner, cands, caps, capacity=None):
        pos, ev = real_select(family, inner, cands, caps, capacity)
        if capacity is not None:
            alt = [c["position"] for c in cands if c["capacity_position"] == 0 and c["position"] != pres["selected_position"]][0]
            return alt, ev
        return pos, ev
    monkeypatch.setattr(FN, "select", other)
    f2 = FN.run_fixed_from_adaptive(rt2, intake, "NAT_F_K10_B16", 2027, verbose=False)
    assert f2["state"] == "completed_verified"
    assert len(C.read(rt2.root / "private/final/NAT_F_K10_B16/r2027" / f2["attempt"] / "fits.json")) == 4


def test_hgb24_and_additive_finals(synth):
    intake, st, rt = synth
    for arm in ("ADD_F", "HGB24_C"):
        comp = FN.run_final(rt, intake, arm, 2027, verbose=False)
        res = C.read(rt.root / "private/final" / arm / "r2027" / comp["attempt"] / "result.json")
        if arm == "ADD_F":
            assert res["terms"]["n_pairs"] == 0
        else:
            assert res["terms"]["n_features"] == 10



def test_stability_cell_and_pair_conventions(synth, monkeypatch):
    intake, st, rt = synth
    cfg = C.load_config()
    monkeypatch.setattr(ST, "stability_recipes", lambda c: {
        "STAB_NATIVE10_F": {"kind": "ebm", "k": 3, "bins": 8, "max_bins": 16, "reg_lambda": 1.0},
        "STAB_HGB4_F": {"kind": "hgb", "max_leaf_nodes": 15, "l2_regularization": 1.0, "min_samples_leaf": 20}})
    monkeypatch.setattr(ST, "check_hgb_fixed", lambda s, c: None)
    out = {}
    for h in (0, 1):
        comp = ST.run_stability(rt, intake, cfg, "STAB_NATIVE10_F", 2027, 0, h, verbose=False)
        d = rt.root / "private/stability/STAB_NATIVE10_F/r2027/f0" / f"h{h}" / comp["attempt"]
        out[h] = (C.read(d / "result.json"), pd.read_parquet(d / "predictions.parquet"))
    assert np.array_equal(out[0][1].row_index, out[1][1].row_index)
    row = ST.paired_half_row("STAB_NATIVE10_F", 2027, 0, out[0][0], out[1][0], out[0][1], out[1][1], True)
    assert row["selected_n_a"] == 3 and 0 <= row["selected_jaccard"] <= 1
    assert ST.pair_agreement([], [])["jaccard"] is None and ST.pair_agreement([], [])["undefined_flag"] == "empty_both"
    assert ST.pair_agreement([(1, 2)], [])["overlap"] is None and ST.pair_agreement([(1, 2)], [])["undefined_flag"] == "empty_one"
    assert ST.pair_agreement([(2, 1)], [(1, 2)])["jaccard"] == 1.0
    r, why = ST.spearman_or_reason(np.ones(5), np.arange(5))
    assert r is None and why == "constant_prediction_vector"



def _csv(tmp_path, header, rows):
    p = tmp_path / "ext.csv"
    p.write_text(",".join(header) + "\n" + "\n".join(",".join(r) for r in rows) + "\n")
    return p


def test_external_reader_parse_time_allowlist(tmp_path, monkeypatch):
    allow = ["a", "b", "c"]
    p = _csv(tmp_path, ["c", C.OUTCOME, "a", "zz", "b"], [["3", "1", "1", "x", "2"], ["", "0", "4", "y", "5"]])
    seen = {}
    real = pd.read_csv

    def guarded(*a, **k):
        seen.update(k)
        assert C.OUTCOME not in k["usecols"], "outcome requested at parse time"
        df = real(*a, **k)
        assert C.OUTCOME not in df.columns
        return df
    monkeypatch.setattr(EX.pd, "read_csv", guarded)
    X, miss, header = EX.read_predictors(p, allow)
    assert seen["usecols"] == allow and seen["dtype"] is str
    np.testing.assert_array_equal(X[:, 0], [1, 4]) and np.testing.assert_array_equal(X[:, 1], [2, 5])
    assert np.isnan(X[1, 2]) and miss["c"] == 1
    with pytest.raises(EX.ExportError):
        EX.read_predictors(_csv(tmp_path, ["a", "a", "b", "c"], [["1", "1", "2", "3"]]), allow)
    with pytest.raises(EX.ExportError):
        EX.read_predictors(_csv(tmp_path, ["a", "b"], [["1", "2"]]), allow)
    with pytest.raises(EX.ExportError):
        EX.read_predictors(p, ["a", C.OUTCOME])
    with pytest.raises(Exception):
        EX.read_predictors(_csv(tmp_path, ["a", "b", "c"], [["1", "two", "3"]]), allow)


def test_label_blind_flags_and_masks():
    Xe = np.array([[1.0, 2.0], [1.0, 2.0], [np.nan, 3.0]])
    Xd = np.array([[1.0, 2.0], [5.0, 6.0]])
    f = EX.label_blind_flags(Xe, Xd)
    assert f.within_external_group_size.tolist() == [2, 2, 1] and f.cross_derivation_overlap.tolist() == [True, True, False]
    m = EX.support_masks(np.array([[70.0, 1.0], [np.nan, 1.0], [40.0, np.nan]]), ["Age", "x"], ["Age"])
    assert m.age_ge65.tolist() == [True, False, False] and m.age_missing.tolist() == [False, True, False]
    assert m.full74_complete.tolist() == [True, False, False] and m.compact25_complete.tolist() == [True, False, True]



def test_hgb4_bridge_classification_on_corrupted_copies(tmp_path, monkeypatch):
    intake = C.Intake()
    st, rec = FN.hgb4_bridge(intake, "HGB4_F", 2027)
    assert st == "historical_reuse_verified", rec.get("error")
    v1 = tmp_path / "v1"
    for sub in ("state", "external", "intake"):
        shutil.copytree(C.V1_ROOT / sub, v1 / sub, ignore=shutil.ignore_patterns("private", "predictions"))
    src = C.V1_ROOT / C.read(C.V1_ROOT / "state/state.json")["tasks"]["F|r2027|F_HGB_NATIVE"]["result"]["dir"]
    dst = v1 / src.relative_to(C.V1_ROOT)
    shutil.copytree(src, dst)
    monkeypatch.setattr(FN, "V1_ROOT", v1)
    (dst / "model.joblib").unlink()
    assert FN.hgb4_bridge(intake, "HGB4_F", 2027)[0] == "recovery_eligible"
    shutil.copy2(src / "model.joblib", dst / "model.joblib")
    cj = json.loads((dst / "calibrator.json").read_text())
    cj["a_"] = -cj["a_"]
    (dst / "calibrator.json").write_text(json.dumps(cj))
    assert FN.hgb4_bridge(intake, "HGB4_F", 2027)[0] == "integrity_block", "identity mismatch is not recovery"



def _entries():
    base = {"calibration": {"a_": -1.0, "b_": 0.0, "effective_slope": 1.0, "orientation_flag": False}, "cutoff": .1}
    out = []
    for r in CHK.REPEATS:
        for a in CHK.ARMS:
            out.append({**base, "arm": a, "repeat": r, "disposition": "completed_verified", "model_sha256": f"{a}{r}",
                        "physical_owner": f"v4:{a}:r{r}"})
    return out


def test_checker_rejects_adversarial_corruptions(tmp_path):
    e = _entries()
    assert CHK.check_inventory(e)
    with pytest.raises(CHK.CheckFail):
        CHK.check_inventory([x for x in e if x["repeat"] != 2029])
    with pytest.raises(CHK.CheckFail):
        CHK.check_inventory(e + [e[0]])
    bad = [dict(x) for x in e]
    k = next(i for i, x in enumerate(bad) if x["arm"] == "NAT_F_K10_B16")
    bad[k].update(disposition="aliased_verified", alias_of="NAT_F_ADAPT", model_sha256="other")
    with pytest.raises(CHK.CheckFail):
        CHK.check_inventory(bad)
    with pytest.raises(CHK.CheckFail):
        CHK.check_accepted_unique(["f1", "f1"])
    p = tmp_path / "m.bin"
    p.write_bytes(b"x")
    with pytest.raises(CHK.CheckFail):
        CHK.check_model_hash(p, "0" * 64)
    with pytest.raises(CHK.CheckFail):
        CHK.check_feature_order(["b", "a"], ["a", "b"])
    with pytest.raises(CHK.CheckFail):
        CHK.check_calibrator({"a_": 1.0, "b_": 0, "effective_slope": 1.0, "orientation_flag": False})
    df = pd.DataFrame({c: [0] * 3 for c in CHK.EXPORT_COLS}).assign(external_row=[0, 1, 2], arm="A", repeat=1,
                                                                    raw=.5, calibrated=.5)
    assert CHK.check_export_frame(df, 3, "A", 1)
    with pytest.raises(CHK.CheckFail):
        CHK.check_export_frame(df.assign(**{CHK.OUTCOME: 1}), 3, "A", 1)
    with pytest.raises(CHK.CheckFail):
        CHK.check_export_frame(df.assign(external_row=[0, 2, 1]), 3, "A", 1)
    with pytest.raises(CHK.CheckFail):
        CHK.check_f1_current([{"arm": "A", "repeat": 1, "model_sha256": "old"}], {("A", 1): "new"})
    cells = [(a, r, f, h) for a in CHK.STAB for r in CHK.REPEATS for f in range(5) for h in (0, 1)]
    assert CHK.check_stability_coverage(cells)
    with pytest.raises(CHK.CheckFail):
        CHK.check_stability_coverage(cells[:-1])
    ev = [{"event": "start", "fit_id": "a"}, {"event": "failed", "fit_id": "a"}, {"event": "start", "fit_id": "a2"},
          {"event": "complete", "fit_id": "a2"}]
    assert CHK.check_ledger(ev, {"start_events": 2, "completed": 1, "failed": 1, "interrupted": 0})
    with pytest.raises(CHK.CheckFail):
        CHK.check_ledger(ev, {"start_events": 1, "completed": 1, "failed": 0, "interrupted": 0})


def test_independent_two_stage_matches_producer_rule():
    st = SynthSettings()
    st.capacities = [(10, 16), (10, 32), (25, 16), (25, 32), (50, 16), (50, 32)]
    st.reg_grid = [{"max_bins": 64, "reg_lambda": 0.0}, {"max_bins": 64, "reg_lambda": 1.0},
                   {"max_bins": 128, "reg_lambda": 0.0}, {"max_bins": 128, "reg_lambda": 1.0}]
    cands = FN.candidates(st, "native_adaptive")
    rng = np.random.default_rng(7)
    for _ in range(30):
        scores = {c["position"]: (round(rng.uniform(.7, .8), 3), rng.uniform(.4, .6), rng.uniform(.1, .2)) for c in cands}
        inner = _inner(cands, scores)
        assert FN.select("native_adaptive", inner, cands, st.capacities)[0] == CHK.two_stage(inner)[0]


def test_cli_help():
    spec2 = importlib.util.spec_from_file_location("run_v4", REPO / "scripts/smart_validation_v4.py")
    R = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(R)
    with pytest.raises(SystemExit) as e:
        R.main(["--help"])
    assert e.value.code == 0
    with pytest.raises(SystemExit):
        R.main(["train"])
    assert CHK.main(["bogus"]) == 2


def test_producer_verifier_accepts_clean_and_rejects_corrupted(synth, monkeypatch):
    intake, st, rt = synth
    monkeypatch.setitem(FN.FINAL_SPECS["NAT_F_K10_B16"], "capacity", (2, 8))
    FN.run_final(rt, intake, "ADD_F", 2027, verbose=False)
    assert VF.verify_final(intake, rt.root, rt.frozen, st, "ADD_F", 2027)["rescore_max_diff"] == 0.0
    path = rt.root / "private/final/ADD_F/r2027"
    comp = C.read(path / "completion.json")
    d = path / comp["attempt"]
    sc = pd.read_parquet(d / "derivation_scores.parquet")
    sc.loc[0, "raw"] += 1e-9
    sc.to_parquet(d / "derivation_scores.parquet", index=False)
    comp["files"]["derivation_scores.parquet"] = C.filehash(d / "derivation_scores.parquet")
    C.write(path / "completion.json", comp)
    with pytest.raises(C.IntegrityError):
        VF.verify_final(intake, rt.root, rt.frozen, st, "ADD_F", 2027)
    res = C.read(d / "result.json")
    sc.loc[0, "raw"] -= 1e-9
    res["selected_position"] = (res["selected_position"] + 1) % 2
    C.write(d / "result.json", res)
    comp["files"]["result.json"] = C.filehash(d / "result.json")
    C.write(path / "completion.json", comp)
    with pytest.raises(C.IntegrityError):
        VF.verify_final(intake, rt.root, rt.frozen, st, "ADD_F", 2027)


def test_amendment_a1_sigmoid_optimum_check():
    rng = np.random.default_rng(5)
    p = 1 / (1 + np.exp(-rng.normal(size=3000)))
    p[:2] = [1e-30, 1 - 1e-17]
    y = (rng.random(3000) < p).astype(int)
    cal = fit_sigmoid(p, y)
    out = CHK.check_sigmoid_optimum(p, y, cal)
    assert out["grad_inf"] <= CHK.GRAD_TOL and out["loss_saved_minus_own"] <= 1e-9
    for eps in (1e-3, 1e-5):
        with pytest.raises(CHK.CheckFail):
            CHK.check_sigmoid_optimum(p, y, {**cal, "a_": cal["a_"] + eps})
    with pytest.raises(CHK.CheckFail):
        CHK.check_sigmoid_optimum(p, y, {**cal, "b_": cal["b_"] - 1e-4})
