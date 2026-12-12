import copy

import numpy as np
import pytest

from ecg_v10_receipt_correction import check as K


def f1_entry():
    return {"disposition": "ACCEPTED",
            "inner": {t: {"disposition": "ACCEPTED", "record_sha256": "r", "held_loss_sha256": "h",
                          "completion_sha256": "c", "attempt": 1} for t in K.all_tags()}}


def held_losses(best=3):
    rng = np.random.default_rng(0)
    out = {}
    for j in range(3):
        for i in range(len(K.LAMBDAS)):
            out[K.tag(j, i)] = 0.5 + 0.01 * abs(i - best) + 1e-4 * rng.random()
    return out


def selection_for(held):
    fold, means = {}, {}
    for i, lam in enumerate(K.LAMBDAS):
        v = [held[K.tag(j, i)] for j in range(3)]
        fold[K.lam_key(lam)] = v
        means[K.lam_key(lam)] = (v[0] + v[1] + v[2]) / 3.0
    lo = min(means.values())
    ties = sorted(lam for lam in K.LAMBDAS if means[K.lam_key(lam)] <= lo + K.TIE_ATOL)
    return {"fold_losses": fold, "mean_losses": means, "selected_lambda": max(ties), "tie_set": ties}


def v9row():
    return {"prediction_path": "v9/p/FREE_MI.parquet", "prediction_sha256": "aa", "head_record_sha256": "rr",
            "cutoff_repr": "0.5"}


def prov():
    return [{"j": j, "k": k, "attempt": "attempt_1", "completion_identity_digest": f"id{j}{k}",
             "fit_rows_digest": f"fit{j}{k}", "held_rows_digest": f"held{j}{k}", "held_sha256": f"hs{j}{k}",
             "model_sha256": f"m{j}{k}", "n_fit": 10, "n_held": 5, "source": "v8_main_nested"}
            for j in range(3) for k in range(3)]


def test_clean_matrix_selection_classification_membership_pass():
    held = held_losses()
    sel = selection_for(held)
    assert K.matrix_findings(["a", "b"], {"a": f1_entry(), "b": f1_entry()}) == []
    assert K.selection_findings("a", sel, held, sel["selected_lambda"]) == []
    f1c = {"final_kind": "REUSE_V9_FREE_MI", "record_sha256": "rr", "cutoff_repr": "0.5"}
    ref = {"file_kind": "ALIAS", "prediction_path": "v9/p/FREE_MI.parquet", "prediction_sha256": "aa"}
    assert K.classification_findings("a", 0.0, f1c, ref, v9row(), False, "aa") == []
    f1n = {"final_kind": "NEW_FIT"}
    refn = {"file_kind": "NEW", "prediction_sha256": "bb"}
    assert K.classification_findings("a", 1e-3, f1n, refn, v9row(), True, "bb") == []
    assert K.membership_findings("a", prov(), prov()) == []


def test_missing_context_and_missing_inner_record_detected():
    e = f1_entry()
    del e["inner"]["inner_c2_L7"]
    out = K.matrix_findings(["a", "b"], {"a": e})
    kinds = {f[1] for f in out}
    assert "f1_context_missing" in kinds and "f1_inner_matrix" in kinds
    e2 = f1_entry()
    e2.pop("inner")
    assert K.matrix_findings(["a"], {"a": e2})[0][1] == "f1_inner_absent"


def test_changed_selection_losses_detected():
    held = held_losses()
    sel = selection_for(held)
    bad = copy.deepcopy(sel)
    bad["fold_losses"][K.lam_key(1e-3)][1] += 1e-9
    assert {f[1] for f in K.selection_findings("a", bad, held, sel["selected_lambda"])} == {"selection_fold_losses"}
    bad = copy.deepcopy(sel)
    bad["mean_losses"][K.lam_key(0.1)] -= 1e-10
    assert {f[1] for f in K.selection_findings("a", bad, held, sel["selected_lambda"])} == {"selection_mean_loss"}
    bad = copy.deepcopy(sel)
    bad["selected_lambda"] = 0.0
    bad["tie_set"] = [0.0]
    kinds = {f[1] for f in K.selection_findings("a", bad, held, 0.0)}
    assert kinds == {"selection_selected_lambda", "f1_selected_lambda", "selection_tie_set"}
    h2 = dict(held)
    h2[K.tag(0, 5)] = 0.0
    assert "selection_fold_losses" in {f[1] for f in K.selection_findings("a", sel, h2, sel["selected_lambda"])}


def test_tie_rule_prefers_largest_lambda():
    held = {K.tag(j, i): 0.5 for j in range(3) for i in range(len(K.LAMBDAS))}
    sel = selection_for(held)
    assert sel["selected_lambda"] == 10.0
    assert K.selection_findings("a", sel, held, 10.0) == []


def test_wrong_alias_hash_and_misclassification_detected():
    f1c = {"final_kind": "REUSE_V9_FREE_MI", "record_sha256": "rr", "cutoff_repr": "0.5"}
    ref = {"file_kind": "ALIAS", "prediction_path": "v9/p/FREE_MI.parquet", "prediction_sha256": "aa"}
    assert {f[1] for f in K.classification_findings("a", 0.0, f1c, ref, v9row(), False, "zz")} == {"alias_file_hash_vs_v9"}
    r2 = dict(ref, prediction_sha256="zz")
    assert "alias_reference_vs_v9" in {f[1] for f in K.classification_findings("a", 0.0, f1c, r2, v9row(), False, "aa")}
    f2 = dict(f1c, record_sha256="xx")
    assert {f[1] for f in K.classification_findings("a", 0.0, f2, ref, v9row(), False, "aa")} == {"reuse_record_vs_v9"}
    r3 = dict(ref, file_kind="NEW")
    assert "class_file_kind" in {f[1] for f in K.classification_findings("a", 0.0, f1c, r3, v9row(), True, "aa")}
    refn = {"file_kind": "ALIAS", "prediction_sha256": "bb"}
    kinds = {f[1] for f in K.classification_findings("a", 1e-3, {"final_kind": "REUSE_V9_FREE_MI"}, refn, v9row(),
                                                      False, "bb")}
    assert kinds == {"class_final_kind", "class_file_kind", "class_new_file_missing"}


def test_changed_fit_or_held_membership_digest_detected():
    for field in ("fit_rows_digest", "held_rows_digest"):
        regen = prov()
        regen[4][field] = "tampered"
        out = K.membership_findings("a", prov(), regen)
        assert len(out) == 1 and out[0][1] == "membership_digest" and field in out[0][2] and "c1w1" in out[0][2]
    short = prov()[:-1]
    assert K.membership_findings("a", short, prov())[0][1] == "membership_matrix"


def test_held_loss_and_panel_binding_detected():
    fi = {"held_loss_sha256": "h", "record_sha256": "r", "completion_sha256": "c"}
    hr = {"record_sha256": "r", "identity": "a::inner_c0_L3", "penalty": 1e-3}
    ok = K.binding_findings("a", "inner_c0_L3", fi, hr, "h", "r", "c", 1e-3, "n", "n", "t", "t")
    assert ok == []
    bad = K.binding_findings("a", "inner_c0_L3", fi, dict(hr, record_sha256="x"), "h2", "r", "c", 1e-3, "n", "n2",
                             "t", "t2")
    assert {f[1] for f in bad} == {"held_loss_hash_vs_f1", "record_hash_binding", "fit_panel_hash", "tune_panel_hash"}


def test_objective_recompute_uses_given_coefficients_without_optimizing():
    rng = np.random.default_rng(1)
    F = rng.normal(size=(50, 2))
    y = (rng.random(50) < 0.4).astype(int)
    J0, g0 = K.objective_and_ginf(F, y, 0.1, [0, 0], [1, 1], [0.0, 0.0, 0.0])
    J1, _ = K.objective_and_ginf(F, y, 0.1, [0, 0], [1, 1], [0.0, 0.0, 0.0])
    assert J0 == J1 and g0 > 0
    assert K.bce([1, 0], [1.0, 0.0]) == pytest.approx(-np.log(1 - 1e-15), rel=1e-6)
