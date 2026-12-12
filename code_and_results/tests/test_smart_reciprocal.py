
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression

from ecg_smart_reciprocal import aggregate as A
from ecg_smart_reciprocal import cell as C
from ecg_smart_reciprocal import cli
from ecg_smart_reciprocal import coordinator as CO
from ecg_smart_reciprocal import data as D
from ecg_smart_reciprocal import final as F
from ecg_smart_reciprocal import metrics as MT
from ecg_smart_reciprocal import models as M
from ecg_smart_reciprocal import splits as S
from ecg_smart_reciprocal import verify as V
from ecg_smart_reciprocal.common import SmartError, derive_seed, sha256_file
from ecg_smart_reciprocal.features import (PublishedPreprocessor, ResearchPreprocessor, reciprocal_terms,
                                           spline_knots, training_mode)

REPO = Path(__file__).resolve().parents[1]
ANAT = (("III", "aVF"), ("I", "aVL"))
LIMB = ["st80_I", "st80_III", "st80_aVL", "st80_aVF", "tamp_I", "tamp_III", "tamp_aVL", "tamp_aVF"]


def limb_row(st=(0, 0, 0, 0), t=(0, 0, 0, 0)):

    return np.array([[*st, *t]], dtype=float)




def test_reciprocal_hand_worked_opposing_signs():

    x = limb_row(st=(-40, 100, -20, 60))
    out = reciprocal_terms(x, LIMB, ANAT)
    assert out[0, 0] == 30.0
    assert out[0, 1] == 0.0
    assert out[0, 2:].tolist() == [0.0, 0.0]


def test_reciprocal_same_sign_zero_and_negative():
    assert reciprocal_terms(limb_row(st=(50, 100, 30, 60)), LIMB, ANAT)[0, :2].tolist() == [0.0, 0.0]
    assert reciprocal_terms(limb_row(st=(-50, -100, -30, -60)), LIMB, ANAT)[0, :2].tolist() == [0.0, 0.0]
    assert reciprocal_terms(limb_row(), LIMB, ANAT)[0].tolist() == [0.0] * 4

    out = reciprocal_terms(limb_row(t=(80, -30, 60, -20)), LIMB, ANAT)
    assert out[0].tolist() == [0.0, 0.0, 0.0, 25.0]


def test_reciprocal_swapped_roles_exchange_forward_reverse():
    x = limb_row(st=(-40, 100, -20, 60), t=(10, -70, 30, -50))
    swapped = (ANAT[1], ANAT[0])
    a = reciprocal_terms(x, LIMB, ANAT)
    b = reciprocal_terms(x, LIMB, swapped)
    assert np.array_equal(a[:, [1, 0, 3, 2]], b)


def test_reciprocal_unrelated_lead_cannot_change_term():
    cols = LIMB + ["st80_V2", "tamp_II"]
    x = np.hstack([limb_row(st=(-40, 100, -20, 60)), [[5.0, 7.0]]])
    y = x.copy()
    y[0, -2:] = [900.0, -900.0]
    assert np.array_equal(reciprocal_terms(x, cols, ANAT), reciprocal_terms(y, cols, ANAT))


def test_reciprocal_missing_input_gives_zero_not_single_lead_mean():
    x = limb_row(st=(-40, 100, np.nan, 60), t=(10, -70, 30, -50))
    out = reciprocal_terms(x, LIMB, ANAT)
    assert out[0, :2].tolist() == [0.0, 0.0]
    assert out[0, 3] == 20.0


def test_sham_geometries_use_identical_leads_and_dimension():
    cfg = D.load_config()
    g = cfg["features"]["geometries"]
    leads = {name: sorted(l for grp in geo for l in grp) for name, geo in g.items()}
    assert leads["anatomical"] == leads["sham_a"] == leads["sham_b"] == sorted(["I", "III", "aVL", "aVF"])
    pairs = {name: frozenset(frozenset(grp) for grp in geo) for name, geo in g.items()}
    assert len(set(pairs.values())) == 3


def test_linear_contrast_is_redundant_for_linear_model():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(200, 2))
    contrast = raw[:, 0] - raw[:, 1]
    fit = LinearRegression().fit(raw, contrast)
    assert np.allclose(fit.predict(raw), contrast)
    assert np.linalg.matrix_rank(np.column_stack([raw, contrast])) == 2




def compact_cols():
    return tuple(D.load_config()["features"]["compact"])


def test_missing_flags_always_present_fixed_width():
    cols = compact_cols()
    X = np.random.default_rng(1).normal(size=(50, len(cols)))
    pre = ResearchPreprocessor(columns=cols, mode="spline", geometry=ANAT).fit(X)
    assert pre.transform(X).shape[1] == 25 * 4 + 25 + 4
    assert pre.feature_names()[100:125] == [f"{c}__missing" for c in cols]
    lr = ResearchPreprocessor(columns=cols, mode="raw_scaled").fit(X)
    assert lr.transform(X).shape[1] == 50
    assert np.all(lr.transform(X)[:, 25:] == 0)


def test_train_only_imputation_scaling_and_knots():
    cols = compact_cols()
    rng = np.random.default_rng(2)
    train = rng.normal(size=(80, 25))
    train[0, 3] = np.nan
    test = rng.normal(loc=50, size=(30, 25))
    pre = ResearchPreprocessor(columns=cols, mode="spline").fit(train)
    med = np.nanmedian(train, axis=0)
    assert np.allclose(pre.medians_, med)
    k_before = [None if s is None else s.bsplines_[0].t.copy() for s in pre.splines_]
    pre.transform(test)
    assert all(np.array_equal(a, (None if s is None else s.bsplines_[0].t)) for a, s in zip(k_before, pre.splines_))
    pre2 = ResearchPreprocessor(columns=cols, mode="raw_scaled").fit(train)
    assert np.allclose(pre2.scaler_.mean_, np.where(np.isnan(train), med, train).mean(axis=0))


def test_all_missing_training_column_imputed_zero_and_logged():
    cols = compact_cols()
    X = np.random.default_rng(3).normal(size=(40, 25))
    X[:, 5] = np.nan
    pre = ResearchPreprocessor(columns=cols, mode="raw").fit(X)
    assert pre.medians_[5] == 0.0 and pre.all_missing_columns_ == [cols[5]]
    pub = PublishedPreprocessor(columns=cols).fit(X)
    assert pub.modes_[5] == 0.0 and pub.all_missing_columns_ == [cols[5]]


def test_spline_constant_binary_and_tied_quantiles():
    assert spline_knots(np.full(20, 3.0))[1] == "constant_zero_block"
    knots, rule = spline_knots(np.array([0.0] * 10 + [1.0] * 10))
    assert rule == "equally_spaced_fallback" and np.allclose(knots.ravel(), [0, 1 / 3, 2 / 3, 1])
    tied = np.array([0.0] * 15 + [1.0, 2.0, 3.0, 4.0, 5.0])
    knots, rule = spline_knots(tied)
    assert rule == "equally_spaced_fallback" and np.allclose(knots.ravel(), np.linspace(0, 5, 4))
    knots, rule = spline_knots(np.arange(20.0))
    assert rule == "quantile" and np.allclose(knots.ravel(), np.percentile(np.arange(20.0), [0, 100 / 3, 200 / 3, 100]))
    cols = compact_cols()
    X = np.random.default_rng(4).normal(size=(30, 25))
    X[:, 0] = 7.0
    pre = ResearchPreprocessor(columns=cols, mode="spline").fit(X)
    assert np.all(pre.transform(X)[:, :4] == 0) and pre.knot_rules_[0] == "constant_zero_block"


def test_published_mode_smallest_tie():
    assert training_mode(np.array([3.0, 1.0, 3.0, 1.0, 2.0, np.nan])) == 1.0




def synthetic_frame(n=420, seed=0, events=None):
    rng = np.random.default_rng(seed)
    X = np.round(rng.normal(0, 60, size=(n, len(D.FULL_PREDICTORS))))
    df = pd.DataFrame(X, columns=D.FULL_PREDICTORS)

    for prefix, (mu, sd, lo, hi) in {"st80": (20, 250, -400, 700), "tamp": (300, 330, -1000, 1000)}.items():
        lead_i = rng.normal(mu, sd, n)
        lead_ii = rng.normal(mu, sd, n)
        limb = {"I": lead_i, "II": lead_ii, "III": lead_ii - lead_i, "aVR": -(lead_i + lead_ii) / 2,
                "aVL": lead_i - lead_ii / 2, "aVF": lead_ii - lead_i / 2}
        for c in [c for c in D.FULL_PREDICTORS if c.startswith(prefix + "_")]:
            lead = c.split("_", 1)[1]
            v = limb[lead] if lead in limb else rng.normal(mu, sd, n)
            df[c] = np.clip(np.round(v + rng.normal(0, 3, n)), lo, hi)
    a = (df["st80_III"] + df["st80_aVF"]) / 2
    b = (df["st80_I"] + df["st80_aVL"]) / 2
    score = 0.03 * np.minimum(np.maximum(a, 0), np.maximum(-b, 0)) + 0.01 * df["tamp_V2"] + rng.normal(0, 1, n)
    k = events or int(0.15 * n)
    y = np.zeros(n, dtype=int)
    y[np.argsort(-score.to_numpy())[:k]] = 1
    df.insert(0, D.OUTCOME, y)
    df.loc[3, "PR"] = np.nan
    df.loc[5, "st80_aVL"] = np.nan
    df.iloc[10, 1:] = df.iloc[11, 1:].to_numpy()
    return df


def write_csv(df, path):
    out = df.copy()
    for c in out.columns:
        if c != D.OUTCOME:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else str(int(v)) if float(v).is_integer() else repr(float(v)))
    out.to_csv(path, index=False)


def make_env(tmp_path, n=420, outer_folds=3, rf_trees=5, hgb_iter=8, ext_rows=60):
    inp = tmp_path / "inputs"
    inp.mkdir()
    deriv = synthetic_frame(n)
    ext = synthetic_frame(ext_rows, seed=9)
    ext.iloc[0, 1:] = deriv.iloc[20, 1:].to_numpy()
    write_csv(deriv, inp / "SMART_Derivation_dataset.csv")
    write_csv(ext, inp / "SMART_External_validation_dataset.csv")
    cfg = json.loads(D.DEFAULT_CONFIG.read_text())
    cfg["inputs"]["derivation"].update({"sha256": sha256_file(inp / "SMART_Derivation_dataset.csv"),
                                        "rows": n, "events": int(deriv[D.OUTCOME].sum())})
    cfg["inputs"]["external"].update({"sha256": sha256_file(inp / "SMART_External_validation_dataset.csv"),
                                      "published_rows": ext_rows})
    cfg["evaluation"]["outer_folds"] = outer_folds
    cfg["evaluation"]["outer_completed_cells"] = 10 * outer_folds * 3
    cfg["grids"]["rf"]["n_estimators"] = rf_trees
    cfg["grids"]["hgb"]["max_iter"] = hgb_iter
    cpath = tmp_path / "config.json"
    cpath.write_text(json.dumps(cfg))
    acfg = tmp_path / "analysis.json"
    shutil.copy(D.DEFAULT_ANALYSIS_CONFIG, acfg)
    return {"config": cpath, "inputs": inp, "out": tmp_path / "out", "analysis": acfg, "deriv": deriv}


def ctx_for(env, workers=1):
    return CO.Ctx(env["config"], env["out"], env["inputs"], env["analysis"], workers, protected_roots=())


def test_binary_guard_before_conversion(tmp_path):
    env = make_env(tmp_path)
    df = pd.read_csv(env["inputs"] / "SMART_Derivation_dataset.csv", dtype=str, keep_default_na=False)
    for bad in ("2", "1.0", "yes"):
        d2 = df.copy()
        d2.loc[0, D.OUTCOME] = bad
        d2.to_csv(env["inputs"] / "SMART_Derivation_dataset.csv", index=False)
        cfg = D.load_config(env["config"])
        cfg["inputs"]["derivation"]["sha256"] = sha256_file(env["inputs"] / "SMART_Derivation_dataset.csv")
        with pytest.raises(SmartError, match="binary"):
            D.load_derivation(cfg, env["inputs"])


def test_nonnumeric_token_and_schema_guards(tmp_path):
    env = make_env(tmp_path)
    df = pd.read_csv(env["inputs"] / "SMART_Derivation_dataset.csv", dtype=str, keep_default_na=False)
    d2 = df.copy()
    d2.loc[1, "HR"] = "NaNx"
    d2.to_csv(env["inputs"] / "x.csv", index=False)
    cfg = D.load_config(env["config"])
    cfg["inputs"]["derivation"].update({"file": "x.csv", "sha256": sha256_file(env["inputs"] / "x.csv")})
    with pytest.raises(SmartError, match="non-numeric"):
        D.load_derivation(cfg, env["inputs"])
    d3 = df.copy()
    d3["site"] = "1"
    d3.to_csv(env["inputs"] / "x.csv", index=False)
    cfg["inputs"]["derivation"]["sha256"] = sha256_file(env["inputs"] / "x.csv")
    with pytest.raises(SmartError, match="schema"):
        D.load_derivation(cfg, env["inputs"])


def test_canonical_duplicate_grouping_and_conflicts():
    X = np.array([[1.0, np.nan, -0.0], [1.0, np.nan, 0.0], [1.0, 0.0, 0.0], [1.0, np.nan, 0.0]])
    assert D.canonical_value(-0.0) == D.canonical_value(0.0) == "0.0"
    assert D.canonical_value(float("nan")) == "NA" and D.canonical_value(1) == D.canonical_value(1.0)
    groups, table = D.duplicate_groups(X, y=np.array([0, 1, 0, 0]))
    assert groups.tolist() == [0, 0, 1, 0]
    multi = table.attrs["multi_groups"]
    assert multi[0]["rows"] == [0, 1, 3] and multi[0]["conflicting_labels"] is True


def test_external_loader_excludes_outcome(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    cfg = D.load_config(env["config"])
    seen = {}
    real = pd.read_csv

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(D.pd, "read_csv", spy)
    ext = D.load_external_predictors(cfg, D.FULL_PREDICTORS, env["inputs"])
    assert D.OUTCOME not in ext["loaded_columns"] and list(seen["usecols"]) == list(D.FULL_PREDICTORS)
    with pytest.raises(SmartError, match="allowlist"):
        D.load_external_predictors(cfg, [D.OUTCOME] + list(D.FULL_PREDICTORS[:-1]), env["inputs"])




def test_group_isolated_outer_inner_and_calibration_splits():
    rng = np.random.default_rng(5)
    y = (rng.random(300) < 0.2).astype(int)
    groups = np.arange(300) // 2
    idx = np.arange(300)
    outer = S.group_kfold(idx, y, groups, 5, 2027)
    for tr, te in outer:
        assert not np.intersect1d(groups[tr], groups[te]).size
        for itr, ite in S.group_kfold(tr, y, groups, 3, derive_seed("inner", 2027, 0)):
            assert not np.intersect1d(groups[itr], groups[ite]).size
            assert np.isin(np.union1d(itr, ite), tr).all() and not np.isin(ite, te).any()
        rel = S.to_relative(tr, S.group_kfold(tr, y, groups, 3, 7))
        assert sorted(np.concatenate([b for _, b in rel]).tolist()) == list(range(tr.size))


def test_deterministic_seed_function_across_processes():
    code = ("import sys; sys.path.insert(0,'src'); from ecg_smart_reciprocal.common import derive_seed;"
            "print(derive_seed('inner', 2027, 3))")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(s), "PATH": ""}).stdout.strip() for s in (1, 2)}
    assert outs == {str(derive_seed("inner", 2027, 3))}
    assert derive_seed("inner", 2027, 3) != derive_seed("inner", 2027, 4)


def test_class_probability_order_is_checked():
    class Fake:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.8), np.full(len(X), 0.2)])

    assert M.positive_column(Fake()) == 0
    assert np.allclose(M.predict_positive(Fake(), np.zeros((3, 1))), 0.8)
    Fake.classes_ = np.array([0, 2])
    with pytest.raises(SmartError):
        M.positive_column(Fake())


def test_stable_bce_clipping_and_metric_parity():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.0, 1.0, 0.5, 1.0])
    loss, clipped = MT.bce(y, p)
    assert np.isfinite(loss) and clipped == 3
    m = MT.metric_values(np.array([0, 0, 1, 1, 0, 1]), np.array([0.1, 0.2, 0.9, 0.8, 0.85, 0.3]))
    from sklearn.metrics import average_precision_score, roc_auc_score
    assert m["pauc"] == roc_auc_score([0, 0, 1, 1, 0, 1], [0.1, 0.2, 0.9, 0.8, 0.85, 0.3], max_fpr=0.1)
    assert m["ap"] == average_precision_score([0, 0, 1, 1, 0, 1], [0.1, 0.2, 0.9, 0.8, 0.85, 0.3])


def test_threshold_ties_and_sentinel():
    y = np.array([0] * 10 + [1] * 3)
    p = np.array([0.1] * 5 + [0.2] * 4 + [0.5] + [0.5, 0.6, 0.05])
    cut, table, info = MT.design_threshold(y, p, 0.9)

    assert cut == 0.5 and info["train_specificity"] == 0.9
    pol = MT.apply_policy(y, p, cut)
    assert (pol["FP"], pol["TP"]) == (1, 2)
    cut2, _, info2 = MT.design_threshold(np.array([0, 0, 1]), np.array([0.9, 0.9, 0.1]), 0.9)
    assert info2["is_no_positive_sentinel"] and cut2 == np.nextafter(0.9, np.inf)


def test_nested_selection_rule_and_tolerance():
    t = pd.DataFrame({"candidate_position": [0, 1, 2, 3], "mean_pauc": [0.7, 0.8, 0.8 + 5e-13, 0.79],
                      "mean_ap": [0.5, 0.3, 0.3, 0.9], "mean_bce": [0.2, 0.25, 0.2, 0.1]})
    assert C.select_candidate(t) == 2
    t.loc[2, "mean_bce"] = 0.25
    assert C.select_candidate(t) == 1


def test_convergence_warning_is_failure():
    log = C.WarningLog()

    def fit():
        warnings.warn("lbfgs failed", ConvergenceWarning)

    with pytest.raises(C.ConvergenceFailure):
        log.run("x", fit)


def test_candidate_grids_and_published_recipe():
    cfg = D.load_config()
    arms = {a["id"]: a for a in M.arms(cfg)}
    assert [c["C"] for c in M.candidates(cfg, arms["R_GAM"])] == [0.01, 0.1, 1.0, 10.0]
    assert M.candidates(cfg, arms["F_RF"]) == [{"max_features": "sqrt", "min_samples_leaf": 2},
                                               {"max_features": "sqrt", "min_samples_leaf": 10},
                                               {"max_features": 0.5, "min_samples_leaf": 2},
                                               {"max_features": 0.5, "min_samples_leaf": 10}]
    rf = M.build_pipeline(cfg, arms["F_PUBLISHED_RF"], {}, seed=123).named_steps["model"]
    assert (rf.criterion, rf.n_estimators, rf.random_state, rf.max_features, rf.max_samples, rf.oob_score) == \
        ("entropy", 20, 42, "log2", 0.75, True)
    hgb = M.build_pipeline(cfg, arms["C_HGB"], M.candidates(cfg, arms["C_HGB"])[0], seed=1).named_steps["model"]
    assert hgb.early_stopping is False




def fake_overall(r_pauc, r_ap=0.5):
    vals = {a: (0.70, 0.45, 0.2) for a in M.ARM_ORDER}
    vals["R_GAM"] = (r_pauc, r_ap, 0.2)
    vals["F_HGB"] = (0.72, 0.52, 0.19)
    o = pd.DataFrame([{"arm": a, "pauc": v[0], "ap": v[1], "bce": v[2]} for a, v in vals.items()])
    rep = pd.concat([o.assign(repeat=r) for r in (2027, 2028, 2029)])
    return o, rep


def test_gate_arithmetic_pass_fail_and_ties():
    o, rep = fake_overall(0.711, 0.50)
    g = A.evaluate_gate(o, rep, True, True)
    assert g["category"] == A.GATE_PASS and g["comparator_selection"]["selected"] == "F_HGB"
    o, rep = fake_overall(0.70, 0.50)
    assert A.evaluate_gate(o, rep, True, True)["category"] == A.GATE_FAIL
    o, rep = fake_overall(0.711, 0.49)
    g = A.evaluate_gate(o, rep, True, True)
    assert g["category"] == A.GATE_FAIL and [c["passed"] for c in g["conditions"]][5] is False
    assert A.evaluate_gate(o, rep, False, True)["category"] == A.GATE_INCOMPLETE


def run_cli(env, cmd):
    return cli.main(["--config", str(env["config"]), "--analysis-config", str(env["analysis"]),
                     "--output-root", str(env["out"]), "--input-root", str(env["inputs"]), "--workers", "1", cmd])


@pytest.fixture
def no_protect(monkeypatch):
    orig = CO.Ctx.__init__

    def init(self, *a, **k):
        k["protected_roots"] = ()
        orig(self, *a[:5], **k)

    monkeypatch.setattr(CO.Ctx, "__init__", init)


def test_integration_natural_branch_and_export_refusal(tmp_path, no_protect):
    env = make_env(tmp_path)
    assert run_cli(env, "run") == 0
    comp = json.loads((env["out"] / "completion.json").read_text())
    assert comp["status"] == cli.TEST_ONLY and comp["scientific_record"] is False
    assert comp["outer_cells_completed"] == 90
    gate = json.loads((env["out"] / "gate.json").read_text())
    ver = json.loads((env["out"] / "verification.json").read_text())
    assert ver["development_ok"], [c for c in ver["checks"] if not c["ok"]]
    oof = json.loads((env["out"] / "tables" / "oof_index.json").read_text())
    assert len(oof) == 30 and all(o["unique_rows"] == 420 for o in oof)
    if gate["category"] != A.GATE_PASS:
        assert not (env["out"] / "external").exists()
        assert run_cli(env, "export-external") == 2
    assert run_cli(env, "verify") == 0

    n_attempts = len(list((env["out"] / "cells").rglob("attempt_*")))
    assert run_cli(env, "run") == 0
    assert len(list((env["out"] / "cells").rglob("attempt_*"))) == n_attempts


def test_integration_forced_pass_branch_exports_without_outcome(tmp_path, no_protect, monkeypatch):
    env = make_env(tmp_path)
    real = A.evaluate_gate

    def forced(o, rep, complete, ok):
        g = real(o, rep, complete, ok)
        for c in g["conditions"]:
            c["passed"] = True
        g["category"] = A.GATE_PASS if ok else A.GATE_INCOMPLETE
        g["forced_for_engineering_test"] = True
        return g

    monkeypatch.setattr(cli, "evaluate_gate", forced)
    monkeypatch.setattr(V, "independent_gate", lambda fold: {"flags": [True] * 7, "best_full": json.loads(
        (env["out"] / "gate.json").read_text())["comparator_selection"]["selected"], "all_pass": True})
    assert run_cli(env, "run") == 0
    comp = json.loads((env["out"] / "completion.json").read_text())
    assert comp["status"] == cli.TEST_ONLY and comp["external"]["exports"] == 30
    idx = json.loads((env["out"] / "external" / "EXPORT_INDEX.json").read_text())
    assert idx["n_exports"] == 30 and idx["diagnostics"]["exact_vector_overlap_rows"] == 1
    for e in idx["exports"]:
        p = pd.read_parquet(e["path"])
        assert D.OUTCOME not in p.columns and len(p) == 60 and p.probability.between(0, 1).all()
    fr = json.loads((env["out"] / "freeze" / "freeze.json").read_text())
    assert len(fr["models"]) == 30 and fr["primary_method"] == "R_GAM"

    first = F.model_dir(fr["models"][0]["dir"]) / "model.joblib"
    first.write_bytes(first.read_bytes() + b"x")
    with pytest.raises(SmartError, match="frozen model changed"):
        F.check_export_preconditions(ctx_for(env))


def test_export_refuses_incomplete_package(tmp_path):
    env = make_env(tmp_path)
    ctx = ctx_for(env)
    with pytest.raises(SmartError, match="no gate record"):
        F.export_external(ctx)
    (env["out"]).mkdir(parents=True, exist_ok=True)
    (env["out"] / "gate.json").write_text(json.dumps({"category": A.GATE_FAIL}))
    with pytest.raises(SmartError, match="gate category"):
        F.export_external(ctx)
    (env["out"] / "gate.json").write_text(json.dumps({"category": A.GATE_PASS, "verification_ok": True}))
    (env["out"] / "verification.json").write_text(json.dumps({"development_ok": True}))
    with pytest.raises(SmartError, match="no freeze"):
        F.export_external(ctx)


def test_source_mismatch_resume_rejection(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    ctx = ctx_for(env)
    CO.intake(ctx)
    rec = CO.load_intake(ctx)
    sp = S.cell_splits(rec["splits"], 2027, 0)
    ident = CO.cell_identity(ctx, rec, "C_LR", 2027, 0, sp)
    res = CO.execute_cell({"ctx": ctx.to_dict(), "arm": "C_LR", "repeat": 2027, "fold": 0})
    assert res["status"] == "completed"
    assert CO.execute_cell({"ctx": ctx.to_dict(), "arm": "C_LR", "repeat": 2027, "fold": 0})["status"] == "reused"
    monkeypatch.setattr(CO, "scientific_source_digest", lambda: "different-source")
    ident2 = CO.cell_identity(ctx, rec, "C_LR", 2027, 0, sp)
    assert ident2["digest"] != ident["digest"]
    assert CO.inspect_cell(CO.cell_root(ctx, "C_LR", 2027, 0, ident2), ident2)["completed"] is None

    monkeypatch.setattr(CO, "scientific_source_digest", lambda: "different-source")
    CO._CACHE.clear()
    with pytest.raises(SmartError, match="refusing to overwrite"):
        CO.intake(ctx)


def test_convergence_retry_raises_max_iter_once(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    ctx = ctx_for(env)
    CO.intake(ctx)
    calls = []
    real = C.run_cell

    def flaky(*a, **k):
        calls.append(k.get("max_iter"))
        if len(calls) == 1:
            raise C.ConvergenceFailure("synthetic")
        return real(*a, **k)

    monkeypatch.setattr(C, "run_cell", flaky)
    res = CO.execute_cell({"ctx": ctx.to_dict(), "arm": "C_GAM", "repeat": 2027, "fold": 1})
    assert res["status"] == "completed" and res["attempt"] == 2 and calls == [None, M.RETRY_MAX_ITER]
    root = Path(res["dir"]).parent
    assert (root / "attempt_001" / "failure.json").exists()
    assert json.loads((root / "attempt_002" / "result.json").read_text())["effective_logistic_max_iter"] == 10000


def test_cli_help():
    out = subprocess.run([sys.executable, "scripts/smart_reciprocal.py", "--help"], cwd=REPO, capture_output=True,
                         text=True)
    assert out.returncode == 0 and "export-external" in out.stdout
