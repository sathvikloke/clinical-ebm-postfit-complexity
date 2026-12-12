
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")

from ecg_smart_recipe_v6 import selectors as SEL  # noqa: E402
from ecg_smart_recipe_v6 import sources as S6  # noqa: E402
from ecg_smart_recipe_v6.pipeline import KEY_OF_ALPHA, arms_from, profile_raw, raw_components  # noqa: E402

A = SEL.ALPHAS


def rec(tid, observed, expected, ok):
    if isinstance(observed, float) and not math.isfinite(observed):
        observed = repr(observed)
    p = os.environ.get("V6_TEST_RECORD")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps({"test_id": tid, "observed": observed, "expected": expected, "pass": bool(ok),
                                "synthetic": True}, default=str) + "\n")
    assert ok, f"{tid}: {observed} vs {expected}"


def recs(losses, h="H"):
    return [{"alpha": a, "meta_fold": j, "held_bce": float(losses[a][j]), "source_hash": h} for a in A for j in range(3)]


def L(means, spread=0.0):
    return {a: [m - spread, m, m + spread] for a, m in zip(A, means)}


def test_clear_winner_and_alpha1_ineligible():
    s = SEL.select(recs(L([0.20, 0.15, 0.10, 0.14, 0.19], 0.001)), "H")
    rec("V01_adapt", s["RAW_ADAPT_alpha"], 0.5, s["RAW_ADAPT_alpha"] == 0.5)
    rec("V01_1se", s["RAW_1SE_BASELINE_alpha"], 0.5, s["RAW_1SE_BASELINE_alpha"] == 0.5)
    rec("V01_alpha1_ineligible", 1.0 in s["eligible"], False, 1.0 not in s["eligible"])


def test_alpha1_eligible_selected():
    s = SEL.select(recs(L([0.20, 0.11, 0.100, 0.1005, 0.1009], 0.002)), "H")
    rec("V02_adapt", s["RAW_ADAPT_alpha"], 0.5, s["RAW_ADAPT_alpha"] == 0.5)
    rec("V02_1se_alpha1", s["RAW_1SE_BASELINE_alpha"], 1.0, s["RAW_1SE_BASELINE_alpha"] == 1.0)
    rec("V02_changed", s["changed_vs_adapt"], True, s["changed_vs_adapt"])
    exp = np.std([0.098, 0.1, 0.102], ddof=1) / math.sqrt(3)
    rec("V02_se_ddof1", s["s_best"], exp, abs(s["s_best"] - exp) < 1e-15)


def test_exact_ties_and_zero_variance():
    s = SEL.select(recs(L([0.1, 0.1, 0.1, 0.1, 0.1], 0.0)), "H")
    rec("V03_tie_adapt_smallest", s["RAW_ADAPT_alpha"], 0.0, s["RAW_ADAPT_alpha"] == 0.0)
    rec("V03_tie_1se_largest", s["RAW_1SE_BASELINE_alpha"], 1.0, s["RAW_1SE_BASELINE_alpha"] == 1.0)
    s = SEL.select(recs(L([0.2, 0.1, 0.1 + 5e-13, 0.1 + 2e-12, 0.3], 0.0)), "H")
    rec("V03_zero_var_tolerance_only", s["eligible"], [0.25, 0.5], s["eligible"] == [0.25, 0.5] and s["s_best"] <= 1e-16)


def test_nonmonotonic_and_boundary():
    s = SEL.select(recs(L([0.12, 0.10, 0.13, 0.105, 0.2], 0.01)), "H")
    rec("V04_nonmonotonic_largest_eligible", s["RAW_1SE_BASELINE_alpha"], 0.75, s["RAW_1SE_BASELINE_alpha"] == 0.75
        and 0.5 not in s["eligible"])
    se = np.std([0.097, 0.1, 0.103], ddof=1) / math.sqrt(3)
    edge = 0.1 + se
    s = SEL.select(recs({0.0: [0.3] * 3, 0.25: [0.097, 0.1, 0.103], 0.5: [edge] * 3, 0.75: [edge + 2e-12] * 3,
                         1.0: [0.4] * 3}), "H")
    rec("V04_boundary_inside", 0.5 in s["eligible"], True, 0.5 in s["eligible"])
    rec("V04_boundary_outside", 0.75 in s["eligible"], False, 0.75 not in s["eligible"])
    rec("V04_invariant_ge", s["RAW_1SE_BASELINE_alpha"] >= s["RAW_ADAPT_alpha"], True,
        s["RAW_1SE_BASELINE_alpha"] >= s["RAW_ADAPT_alpha"])


@pytest.mark.parametrize("mut,name", [
    (lambda r: r[:-1], "missing_fold"), (lambda r: r + [r[0]], "duplicate_fold"),
    (lambda r: [dict(x, held_bce=float("nan")) if i == 3 else x for i, x in enumerate(r)], "nonfinite"),
    (lambda r: [dict(x, alpha=0.3) if i == 0 else x for i, x in enumerate(r)], "foreign_alpha"),
    (lambda r: [dict(x, outer_bce=0.0) for x in r], "outer_field"),
    (lambda r: [dict(x, label=1) for x in r], "outcome_field"),
    (lambda r: [dict(x, source_hash="X") if i == 2 else x for i, x in enumerate(r)], "source_hash")])
def test_selector_rejects(mut, name):
    with pytest.raises(SEL.SelectorError):
        SEL.select(mut(recs(L([0.2, 0.15, 0.1, 0.14, 0.19], 0.001))), "H")
    rec(f"V05_reject_{name}", name, "SelectorError", True)


def test_mismatched_stored_means():
    r = recs(L([0.2, 0.15, 0.1, 0.14, 0.19], 0.001))
    with pytest.raises(SEL.SelectorError):
        SEL.select(r, "H", {a: 0.1 for a in A})
    rec("V06_mismatched_means", "stored", "SelectorError", True)


def test_alias_mapping():
    s = SEL.select(recs(L([0.1] * 5, 0.0)), "H")
    arms = arms_from(s)
    rec("V07_global_alpha1", arms["GLOBAL"], "COMMON/alpha_1p0", arms["GLOBAL"] == "COMMON/alpha_1p0")
    rec("V07_1se_alpha1_aliases_global", arms["RAW_1SE_BASELINE"], arms["GLOBAL"],
        arms["RAW_1SE_BASELINE"] == arms["GLOBAL"])
    rec("V07_keys", sorted(KEY_OF_ALPHA), list(A), sorted(KEY_OF_ALPHA) == list(A))


def test_recipe_name_ambiguity_refused():
    v5 = {json.loads(x)["parent_id"]: json.loads(x) for x in
          (S6.V5_ROOT / "intake/source_parent_inventory.jsonl").read_text().splitlines()}
    with pytest.raises(Exception):
        S6.require_fixed(v5["full/r2028/f4"]["recipe"], "k25 v5 parent")
    res = json.load(open(S6.V3_ROOT / "cells/r2027/f0/NAT_F_K50_B16/attempt_001/result.json"))
    r = {"kind": "ebm", "k": res["spec"]["k"], "bins": res["spec"]["interaction_bins"], **res["selected_params"]}
    with pytest.raises(Exception):
        S6.require_fixed(r, "NAT_F_K50_B16 lambda0")
    rec("V08_k25_and_lambda0_refused", "metadata", "refused", True)
    rec("V08_fixed_accepted", S6.require_fixed(dict(S6.FIXED_RECIPE), "x"), True, True)


def test_raw_components_and_profiles():
    from interpret.glassbox import ExplainableBoostingClassifier
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 5))
    y = (rng.random(500) < 1 / (1 + np.exp(-(X[:, 0] + X[:, 1] * X[:, 2] - 1.5)))).astype(int)
    m = ExplainableBoostingClassifier(interactions=2, max_rounds=200, outer_bags=2, random_state=1, n_jobs=1).fit(X, y)
    c = raw_components(m, X)
    rec("V09_recon", c["score_reconstruction_max_abs"], "<=1e-9", c["score_reconstruction_max_abs"] <= 1e-9)
    rec("V09_alpha1_exact", "alpha1", "expit(z)", np.array_equal(profile_raw(c["z_base"], c["I_raw"], 1.0),
                                                                    1 / (1 + np.exp(-c["z_base"]))) or
        np.max(np.abs(profile_raw(c["z_base"], c["I_raw"], 1.0) - c["p_native"])) <= 1e-12)
    pair_cols = [i for i, t in enumerate(m.term_features_) if len(t) == 2]
    mine = m.eval_terms(X)[:, pair_cols].sum(1)
    rec("V09_I_raw", float(np.max(np.abs(mine - c["I_raw"]))), 0.0, np.array_equal(mine, c["I_raw"]))
    z0 = c["z_base"] - c["I_raw"]
    rec("V09_alpha0", "alpha0", "z - I_raw", np.max(np.abs(profile_raw(c["z_base"], c["I_raw"], 0.0) -
                                                          1 / (1 + np.exp(-z0)))) <= 1e-15)


def test_checker_selector_and_metrics_agree():
    spec = importlib.util.spec_from_file_location("chk6", S6.REPO / "scripts/check_smart_recipe_shrinkage_v6.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    rng = np.random.default_rng(11)
    agree = 0
    for t in range(300):
        losses = {a: list(0.1 + rng.normal(0, 0.003, 3) + rng.normal(0, 0.002)) for a in A}
        s = SEL.select(recs(losses), "H")
        b, c, se = chk.own_select(losses)
        agree += (b, c) == (s["RAW_ADAPT_alpha"], s["RAW_1SE_BASELINE_alpha"])
    rec("V10_checker_selector", agree, 300, agree == 300)
    from sklearn.metrics import average_precision_score, roc_auc_score
    worst = 0.0
    for t in range(10):
        y = (rng.random(300) < 0.07).astype(int)
        p = np.round(rng.beta(1, 9, 300) + 0.2 * y * rng.random(300), 2)
        m = chk.own_metrics(y, p)
        worst = max(worst, abs(m["pauc"] - roc_auc_score(y, p, max_fpr=0.1)),
                    abs(m["ap"] - average_precision_score(y, p)), abs(m["auroc"] - roc_auc_score(y, p)))
    rec("V10_checker_metrics", worst, "<=1e-12", worst <= 1e-12)
