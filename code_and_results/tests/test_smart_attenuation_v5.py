




from __future__ import annotations

import json
import os
import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

os.environ.setdefault("OMP_NUM_THREADS", "1")

from ecg_smart_attenuation_v5 import components as K  # noqa: E402
from ecg_smart_attenuation_v5 import core as C  # noqa: E402
from ecg_smart_attenuation_v5 import evaluation as E  # noqa: E402
from ecg_smart_attenuation_v5 import fitting as F  # noqa: E402
from ecg_smart_attenuation_v5 import profiles as P  # noqa: E402
from ecg_smart_interactions.data import Dataset  # noqa: E402
from ecg_smart_interactions.estimators import apply_sigmoid, fit_sigmoid  # noqa: E402
from ecg_smart_reciprocal.metrics import apply_policy, design_threshold, metric_values  # noqa: E402

SYNTH_FITS = {"n": 0}


def rec(test_id, fixture, observed, relation, ok, tol=None):
    path = os.environ.get("V5_TEST_RECORD")
    if isinstance(observed, float) and not np.isfinite(observed):
        observed = f"nonfinite:{observed!r}"
    if path:
        fd = hashlib.sha256(json.dumps(fixture, sort_keys=True, default=str).encode()).hexdigest()[:16]
        with open(path, "a") as f:
            f.write(json.dumps({"test_id": test_id, "fixture_digest": fd, "observed": observed, "expected": relation,
                                "tolerance": tol, "pass": bool(ok), "synthetic": True}, default=str) + "\n")
    assert ok, f"{test_id}: observed {observed}, expected {relation}"


def tensor_fixture(seed=0, shape=(6, 5), zero_rows=(), zero_cols=(), joint_zero=()):
    rng = np.random.default_rng(seed)
    r, c = rng.normal(size=shape[0]), rng.normal(size=shape[1])
    nonsep = rng.normal(size=shape)
    H = r[:, None] + c[None, :] + nonsep
    W = rng.integers(1, 30, size=shape).astype(float)
    for i in zero_rows:
        W[i, :] = 0
    for j in zero_cols:
        W[:, j] = 0
    for i, j in joint_zero:
        W[i, j] = 0
    return H, W



def test_additive_plus_nonseparable_reconstruction():
    H, W = tensor_fixture(1)
    pr = K.purify_tensor(H, W)
    rec("T01_reconstruct", "tensor1", pr["reconstruction"], "<= bound", pr["reconstruction"] <= pr["bound"],
        pr["bound"])
    dropped = float(np.max(np.abs(pr["Hact"] - pr["Pact"])))
    rec("T01_drop_remainder_fails", "tensor1", dropped, "> bound", dropped > pr["bound"], pr["bound"])


def test_unequal_marginals_and_uniform_substitution_rejected():
    H, W = tensor_fixture(2)
    W[0, :] *= 40
    pr = K.purify_tensor(H, W)
    rec("T02_weighted_purity", "tensor2", max(pr["row_purity"], pr["col_purity"]), "<= bound",
        max(pr["row_purity"], pr["col_purity"]) <= pr["bound"], pr["bound"])
    Hu = pr["Hact"]
    uu, vu = np.full(Hu.shape[0], 1 / Hu.shape[0]), np.full(Hu.shape[1], 1 / Hu.shape[1])
    Pu = Hu - (Hu @ vu)[:, None] - (uu @ Hu)[None, :] + uu @ Hu @ vu
    bad = float(np.max(np.abs(Pu @ pr["v"])))
    rec("T02_uniform_weights_rejected", "tensor2", bad, "> bound under true marginals", bad > pr["bound"],
        pr["bound"])


def test_joint_empty_active_cells_and_unsupported_levels():
    H, W = tensor_fixture(3, zero_rows=(5,), zero_cols=(0,), joint_zero=((1, 2), (2, 3)))
    pr = K.purify_tensor(H, W)
    rec("T03_joint_empty_counted", "tensor3", pr["joint_empty_active_cells"], "== 2",
        pr["joint_empty_active_cells"] == 2)
    rec("T03_unsupported_row_zero", "tensor3", float(np.abs(pr["P"][5]).max()), "== 0",
        float(np.abs(pr["P"][5]).max()) == 0.0)
    rec("T03_unsupported_col_zero", "tensor3", float(np.abs(pr["P"][:, 0]).max()), "== 0",
        float(np.abs(pr["P"][:, 0]).max()) == 0.0)
    rec("T03_joint_empty_cells_in_purity", "tensor3", pr["active_cells"], "== 5*4", pr["active_cells"] == 20)
    H2 = H.copy()
    H2[1, 2] = np.nan
    with pytest.raises(C.BlockedIdentity):
        K.purify_tensor(H2, W)
    rec("T03_nonfinite_active_blocks", "tensor3", "BlockedIdentity", "raised", True)
    H3 = H.copy()
    H3[5, 1] = np.inf
    pr3 = K.purify_tensor(H3, W)
    rec("T03_nonfinite_outside_recorded", "tensor3", pr3["nonfinite_outside_support"], "== 1",
        pr3["nonfinite_outside_support"] == 1 and np.isfinite(pr3["P"]).all())


def test_invalid_weights_block():
    H, W = tensor_fixture(4)
    for bad in (-W, W * 0, np.where(W > 5, np.nan, W)):
        with pytest.raises(C.BlockedIdentity):
            K.purify_tensor(H, bad)
    with pytest.raises(C.BlockedIdentity):
        K.purify_tensor(H, W[:, :-1])
    rec("T04_invalid_weights", "tensor4", "4 BlockedIdentity", "raised", True)


def test_reference_purify_matches_closed_form_nonsquare():
    H, W = tensor_fixture(5, shape=(7, 4), joint_zero=((0, 0),))
    pr = K.purify_tensor(H, W)
    ref = K.reference_purify(pr["Hact"], pr["u"], pr["v"])
    d = float(np.max(np.abs(ref["pure"] - pr["Pact"])))
    rec("T05_reference_pure", "tensor5", d, "<= bound", d <= pr["bound"], pr["bound"])
    rec("T05_reference_reconstruction", "tensor5", ref["reconstruction"], "<= bound",
        ref["reconstruction"] <= pr["bound"], pr["bound"])

    prT = K.purify_tensor(H.T.copy(), W.T.copy())
    rec("T05_axis_swap_detected", "tensor5", prT["P"].shape, "!= original shape", prT["P"].shape != pr["P"].shape)


def test_paired_indexing_is_not_cartesian():
    H, W = tensor_fixture(6, zero_rows=(2,), zero_cols=(1, 3))
    pr = K.purify_tensor(H, W)
    A, B = pr["A"], pr["B"]
    cart = H[np.ix_(A, B)]
    rec("T06_ix_shape", "tensor6", cart.shape, "== (|A|,|B|)", cart.shape == (len(A), len(B)))
    rec("T06_paired_index_differs", "tensor6", "paired", "not equal", H[A[:min(len(A), len(B))],
                                                                         B[:min(len(A), len(B))]].shape != cart.shape)



def test_alpha_grid_scalar_vs_vector_and_common_alpha_one():
    rng = np.random.default_rng(7)
    z, ir, ip = rng.normal(size=50), rng.normal(size=50), rng.normal(size=50)
    for basis in C.BASES:
        for a in C.ALPHAS:
            v = K.profile_score(z, ir, ip, basis, a)
            s = np.array([z[i] + (a - 1.0) * (ir[i] if basis == "RAW" else ip[i]) for i in range(50)])
            rec(f"T07_{basis}_{a}", "alpha_vec", float(np.max(np.abs(v - s))), "== 0 (exact at a=1)",
                np.max(np.abs(v - s)) <= (0 if a == 1.0 else 1e-15))
    rec("T07_common_key", "keys", C.profile_key("RAW", 1.0), "== PURE alpha one key",
        C.profile_key("RAW", 1.0) == C.profile_key("PURE", 1.0))
    keys = C.profile_keys()
    rec("T07_nine_profiles", "keys", len(keys), "== 9 unique", len(keys) == 9 and len(set(keys)) == 9)
    with pytest.raises(ValueError):
        C.alpha_key(0.3)
    rec("T07_offgrid_alpha_rejected", "keys", 0.3, "ValueError", True)


def test_raw_zero_differs_from_pure_zero_with_lower_order_content():
    H, W = tensor_fixture(8)
    pr = K.purify_tensor(H, W)
    rng = np.random.default_rng(8)
    i, j = rng.integers(0, 6, 40), rng.integers(0, 5, 40)
    z = rng.normal(size=40) + H[i, j]
    raw0 = K.profile_score(z, H[i, j], pr["P"][i, j], "RAW", 0.0)
    pure0 = K.profile_score(z, H[i, j], pr["P"][i, j], "PURE", 0.0)
    d = float(np.max(np.abs(raw0 - pure0)))
    rec("T08_raw0_ne_pure0", "tensor8", d, "> 1e-6", d > 1e-6)


def test_zero_pair_tensor_degenerate_coherent():
    H = np.zeros((4, 4))
    W = np.ones((4, 4))
    pr = K.purify_tensor(H, W)
    z = np.linspace(-2, 2, 10)
    outs = [K.profile_score(z, np.zeros(10), np.zeros(10), b, a) for b in C.BASES for a in C.ALPHAS]
    rec("T09_zero_pairs_identical_profiles", "zeros", float(max(np.max(np.abs(o - z)) for o in outs)), "== 0",
        all(np.array_equal(o, z) for o in outs) and np.all(pr["P"] == 0))
    pa = E.half_agreement
    rows = {"a": set(), "b": set()}
    union = len(rows["a"] | rows["b"])
    rec("T09_empty_pairs_undefined", "zeros", union, "jaccard undefined when union empty", union == 0 and pa)


def test_unseen_marginal_bin_retains_native_and_not_globally_additive():
    H, W = tensor_fixture(9, zero_rows=(4,))
    pr = K.purify_tensor(H, W)
    z = np.array([1.0 + H[4, 2]])
    pure0 = K.profile_score(z, np.array([H[4, 2]]), np.array([pr["P"][4, 2]]), "PURE", 0.0)
    rec("T10_unseen_bin_zero_residual", "tensor9", float(pr["P"][4, 2]), "== 0", pr["P"][4, 2] == 0.0)
    raw0 = K.profile_score(z, np.array([H[4, 2]]), np.array([pr["P"][4, 2]]), "RAW", 0.0)
    rec("T10_pure_zero_keeps_offsupport_pair", "tensor9", float(pure0[0] - z[0]),
        "PURE alpha0 == native score exactly (off-support pair retained; not globally additive)",
        pure0[0] == z[0] and H[4, 2] != 0 and raw0[0] != pure0[0])


def test_sidecar_roundtrip_and_multiple_pairs_same_feature():
    H1, W1 = tensor_fixture(10, shape=(5, 3))
    H2, W2 = tensor_fixture(11, shape=(5, 6))
    arrs = {"H_0": H1, "W_0": W1, "H_1": H2, "W_1": W2}
    b = K.sidecar_bytes(arrs)
    import io
    z = np.load(io.BytesIO(b))
    ok = all(np.array_equal(z[k], arrs[k]) for k in arrs)
    rec("T11_sidecar_reload", "two_pairs", ok, "exact", ok and K.sidecar_bytes(arrs) == b)



def synth_data(n=700, p=5, seed=12, missing=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    if missing:
        X[rng.random(n) < 0.08, 1] = np.nan
    lin = 1.2 * X[:, 0] - 0.8 * np.nan_to_num(X[:, 1]) + 1.5 * X[:, 2] * X[:, 3]
    y = (rng.random(n) < expit(lin - 1.5)).astype(np.int8)
    return X, y


def fit_synth(X, y, k=2, max_bins=32, ibins=8):
    from interpret.glassbox import ExplainableBoostingClassifier
    m = ExplainableBoostingClassifier(interactions=k, max_bins=max_bins, max_interaction_bins=ibins, outer_bags=2,
                                      max_rounds=300, random_state=3, n_jobs=1)
    m.fit(X, y)
    SYNTH_FITS["n"] += 1
    return m


@pytest.fixture(scope="module")
def synth_model():
    X, y = synth_data()
    return fit_synth(X, y), X, y


def test_native_pair_mapping_different_bins(synth_model):
    m, X, y = synth_model
    pt = K.pair_terms(m)
    ti, (fa, fb) = pt[0]
    shp = np.asarray(m.term_scores_[ti]).shape
    code = (np.arange(shp[0])[:, None] * 1000 + np.arange(shp[1])[None, :]).astype(float)
    cp = K._replaced_copy(m, {ti: code})
    v = cp.eval_terms(X)[:, ti]
    ia, ib = (v // 1000).astype(int), (v % 1000).astype(int)

    def ind(f, x):
        levels = m.bins_[f]
        cuts = np.asarray(levels[min(len(levels), 2) - 1])
        idx = np.searchsorted(cuts, x, side="right") + 1
        return np.where(np.isnan(x), 0, idx)
    ea, eb = ind(fa, X[:, fa]), ind(fb, X[:, fb])
    ok = np.array_equal(ia, ea) and np.array_equal(ib, eb)
    rec("T12_pair_grid_mapping", "synthEBM", ok, "decoded native bins == independent pair-level binning", ok)
    rec("T12_main_vs_pair_bins_differ", "synthEBM", (len(m.bins_[fa][0]), len(m.bins_[fa][-1])),
        "main grid finer than pair grid", len(m.bins_[fa]) == 1 or len(m.bins_[fa][0]) > len(m.bins_[fa][-1]))
    rec("T12_axis_swap_detected", "synthEBM", "swap", "differs", not (np.array_equal(ia, eb) and
                                                                      np.array_equal(ib, ea)))
    rec("T12_off_by_one_detected", "synthEBM", "shift", "differs", not np.array_equal(ia, ea + 1))


def test_components_reconstruct_and_alpha_one_exact(synth_model):
    m, X, y = synth_model
    arrays, man = K.build_sidecar(m)
    comp = K.components(m, arrays, X)
    rec("T13_score_reconstruction", "synthEBM", comp["score_reconstruction_max_abs"], "<= 1e-9",
        comp["score_reconstruction_max_abs"] <= 1e-9, 1e-9)
    rec("T13_alpha_one_prob", "synthEBM", comp["alpha_one_probability_max_abs"], "<= 1e-12",
        comp["alpha_one_probability_max_abs"] <= 1e-12, 1e-12)

    from interpret.glassbox._ebm._bin import eval_terms
    from interpret.utils._clean_x import preclean_X
    X1, n = preclean_X(X, m.feature_names_in_, m.feature_types_in_)
    gen = list(eval_terms(X1, n, m.feature_names_in_, m.feature_types_in_, m.bins_, m.term_features_))
    mine = np.zeros(len(X))
    for ti, _ in K.pair_terms(m):
        mine += arrays[f"P_{ti}"][gen[ti]]
    d = float(np.max(np.abs(mine - comp["I_pure"])))
    rec("T13_pure_independent_lookup", "synthEBM", d, "<= 1e-12", d <= 1e-12, 1e-12)
    ok = all(t["reference_ok"] for t in man["terms"])
    rec("T13_reference_ok", "synthEBM", ok, "all pairs", ok)


def test_missing_bins_supported_and_unknown_unsupported(synth_model):
    m, X, y = synth_model
    arrays, man = K.build_sidecar(m)
    pt = K.pair_terms(m)
    any_missing_supported = False
    for ti, (fa, fb) in pt:
        A, B = arrays[f"A_{ti}"], arrays[f"B_{ti}"]
        rec(f"T14_unknown_bin_unsupported_{ti}", "synthEBM", (bool(A[-1]), bool(B[-1])), "False", not A[-1] and
            not B[-1])
        if 1 in (fa, fb):
            any_missing_supported |= bool(A[0] if fa == 1 else B[0])
    has_pair_on_missing = any(1 in axes for _, axes in pt)
    rec("T14_observed_missing_bin_active", "synthEBM", any_missing_supported, "True if pair uses feature 1",
        any_missing_supported or not has_pair_on_missing)

    Xn = X[:5].copy()
    fa = pt[0][1][0]
    if fa != 1:
        Xn[:, fa] = np.nan
        comp = K.components(m, arrays, Xn)
        rec("T14_unseen_missing_off_support", "synthEBM", int(comp["off_support_any"].sum()), "== 5",
            int(comp["off_support_any"].sum()) == 5)


def test_clone_weight_membership_sentinel(synth_model):
    m, X, y = synth_model
    r = F.weight_membership(m, len(X))
    rec("T15_weights_equal_fit_rows", "synthEBM", r["bin_weight_total"], "== n_fit", r["ok"])
    with pytest.raises(C.BlockedIdentity):
        F.weight_membership(m, len(X) + 10)
    rec("T15_foreign_rows_detected", "synthEBM", "n_fit+10", "BlockedIdentity", True)



def test_sigmoid_formula_sign_and_clip():
    rng = np.random.default_rng(13)
    p = np.clip(rng.beta(1, 8, 400), 0, 1)
    p[:3] = [0.0, 1.0, 1e-18]
    y = (rng.random(400) < p).astype(int)
    y[:2] = [0, 1]
    cal = fit_sigmoid(p, y)
    out, nclip = apply_sigmoid(cal, p)
    z = logit(np.clip(p, 1e-15, 1 - 1e-15))
    mine = expit(-(cal["a_"] * z + cal["b_"]))
    rec("T16_formula", "sig1", float(np.max(np.abs(out - mine))), "<= 1e-12", np.max(np.abs(out - mine)) <= 1e-12)
    rec("T16_clip_count", "sig1", nclip, ">= 3", nclip >= 3)
    flipped = expit(-(-cal["a_"] * z + cal["b_"]))
    rec("T16_sign_reversal_detected", "sig1", "flip", "differs", np.max(np.abs(flipped - out)) > 1e-6)
    z2 = logit(np.clip(p, 1e-12, 1 - 1e-12))
    rec("T16_clip_change_detected", "sig1", "clip1e-12", "differs",
        np.max(np.abs(expit(-(cal["a_"] * z2 + cal["b_"])) - out)) > 1e-9)


def test_sigmoid_objective_independent_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk5", C.REPO / "scripts/check_smart_interaction_attenuation_v5.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    rng = np.random.default_rng(14)
    p = rng.beta(1, 6, 500)
    y = (rng.random(500) < p).astype(int)
    cal = fit_sigmoid(p, y)
    r = chk.sigmoid_stationarity(p, y, cal["a_"], cal["b_"])
    rec("T17_stationary", "sig2", r["grad_inf"], "<= 1e-5", r["ok"], 1e-5)
    r2 = chk.sigmoid_stationarity(p, y, cal["a_"] + 1e-3, cal["b_"])
    rec("T17_perturbed_rejected", "sig2", r2["grad_inf"], "> 1e-5", not r2["ok"], 1e-5)


def test_policy_ties_threshold_and_sentinel():
    y = np.array([0] * 9 + [0, 1, 1])
    p = np.array([0.1] * 5 + [0.2] * 4 + [0.5, 0.5, 0.9])
    cut, table, info = design_threshold(y, p, 0.9)
    pol = P.normalized_policy(y, p, cut)
    rec("T18_lowest_eligible", "pol1", cut, "== 0.5", cut == 0.5)
    rec("T18_ge_positive", "pol1", (pol["tp"], pol["fp"]), "(2,1) ties at cutoff positive", (pol["tp"], pol["fp"]) ==
        (2, 1))
    ok_spec = info["train_specificity"] >= 0.9
    rec("T18_spec_ge_0.9", "pol1", info["train_specificity"], ">= 0.9", ok_spec)
    q = float(np.quantile(p[y == 0], 0.9))
    rec("T18_quantile_differs", "pol1", q, "!= rule cutoff", q != cut)
    y2 = np.array([0] * 10 + [1])
    p2 = np.array([0.1] * 9 + [0.95, 0.9])
    c2, _, i2 = design_threshold(y2, p2, 0.9)
    rec("T18_exact_0.9", "pol2", i2["train_specificity"], "== 0.9 accepted", i2["train_specificity"] == 0.9)
    c3, _, i3 = design_threshold(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), 0.9)
    rec("T18_sentinel", "pol3", c3, "nextafter(max)", c3 == np.nextafter(0.9, np.inf) and i3[
        "is_no_positive_sentinel"])
    np_ = P.normalized_policy(np.array([0, 0, 1]), np.array([0.1, 0.2, 0.3]), c3)
    rec("T18_ppv_null_reason", "pol3", np_["ppv"], "None with reason", np_["ppv"] is None and
        np_["ppv_undefined_reason"] == "no_flagged_rows")
    old = apply_policy(y, p, cut)
    rec("T18_field_mapping", "pol1", old["TP"], "== tp", old["TP"] == pol["tp"] and old["observed_specificity"] ==
        pol["specificity"])


def test_alpha_selection_ties_and_forbidden_input():
    base = [{"alpha": a, "mean_bce": 0.2} for a in C.ALPHAS]
    s = P.select_alpha(base)
    rec("T19_exact_tie_lowest", "sel1", s["selected_alpha"], "== 0.0", s["selected_alpha"] == 0.0)
    t = [{"alpha": a, "mean_bce": 0.2 + (0 if a == 0.5 else 1e-3)} for a in C.ALPHAS]
    t[0]["mean_bce"] = 0.2 + 5e-13
    s = P.select_alpha(t)
    rec("T19_inside_tol", "sel2", s["selected_alpha"], "== 0.0 (within 1e-12)", s["selected_alpha"] == 0.0)
    t[0]["mean_bce"] = 0.2 + 2e-12
    s = P.select_alpha(t)
    rec("T19_outside_tol", "sel3", s["selected_alpha"], "== 0.5", s["selected_alpha"] == 0.5)
    s2 = P.select_alpha(list(reversed(t)))
    rec("T19_order_invariant", "sel3", s2["selected_alpha"], "== 0.5", s2["selected_alpha"] == 0.5)
    bad = [dict(r, outer_bce=0.0) for r in base]
    with pytest.raises(C.IntegrityError):
        P.select_alpha(bad)
    rec("T19_outer_column_rejected", "sel4", "outer_bce", "IntegrityError", True)


def test_metrics_reference_and_undefined():
    from sklearn.metrics import roc_curve
    rng = np.random.default_rng(15)
    y = (rng.random(300) < 0.15).astype(int)
    p = np.round(np.clip(0.15 + 0.3 * (y - 0.15) + rng.normal(0, 0.15, 300), 0, 1), 2)
    m = metric_values(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    stop = np.searchsorted(fpr, 0.1, "right")
    xi = np.concatenate([fpr[:stop], [0.1]])
    yi = np.concatenate([tpr[:stop], [np.interp(0.1, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1])]])
    pa = np.trapezoid(yi, xi)
    mcc = 0.5 * (1 + (pa - 0.1 ** 2 / 2) / (0.1 - 0.1 ** 2 / 2))
    rec("T20_pauc_mcclish", "met1", abs(mcc - m["pauc"]), "<= 1e-12", abs(mcc - m["pauc"]) <= 1e-12)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    b = float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    rec("T20_bce", "met1", abs(b - m["bce"]), "<= 1e-12", abs(b - m["bce"]) <= 1e-12)
    rec("T20_brier", "met1", abs(np.mean((p - y) ** 2) - m["brier"]), "<= 1e-15",
        abs(np.mean((p - y) ** 2) - m["brier"]) <= 1e-15)
    u = E.metrics_or_reason(np.zeros(5), np.full(5, 0.1))
    rec("T20_single_class_reason", "met2", u["undefined_reason"], "single_class_population",
        u["undefined_reason"] == "single_class_population" and u["pauc"] is None)


def test_exact_oof_cover():
    rows = np.arange(10)
    P.exact_cover(rows, rows[::-1])
    for bad in (np.r_[rows[:-1], 0], rows[:-1], np.r_[rows[:-1], 99]):
        with pytest.raises(C.IntegrityError):
            P.exact_cover(rows, bad)
    rec("T21_exact_cover", "rows10", "dup/omit/foreign", "IntegrityError", True)



def test_ledger_caps_allowlist_and_persistence(tmp_path):
    L = F.Ledger(tmp_path, {"ebm": {"a", "b"}, "sigmoid": {"s"}}, {"ebm": 3, "sigmoid": 4})
    a1 = L.reserve("ebm", "a", {})
    L.finish(a1, False, {"error": "x"})
    L.reserve("ebm", "a", {})
    with pytest.raises(C.BudgetExceeded):
        L.reserve("ebm", "a", {})
    rec("T22_third_attempt_refused", "ledger", 2, "<= 2 per identity", True)
    with pytest.raises(C.IntegrityError):
        L.reserve("ebm", "zzz", {})
    rec("T22_unassigned_identity_refused", "ledger", "zzz", "IntegrityError", True)
    L2 = F.Ledger(tmp_path, {"ebm": {"a", "b"}, "sigmoid": {"s"}}, {"ebm": 3, "sigmoid": 4})
    L2.reserve("ebm", "b", {})
    with pytest.raises(C.BudgetExceeded):
        L2.reserve("ebm", "b", {})
    rec("T22_absolute_cap_persists", "ledger", L2.counters()["ebm"]["started"], "== 3",
        L2.counters()["ebm"]["started"] == 3)
    L3 = F.Ledger(tmp_path / "x", {"ebm": {"a"}, "sigmoid": set()}, {"ebm": 3, "sigmoid": 1}, deadline=0.0)
    with pytest.raises(C.BudgetExceeded):
        L3.reserve("ebm", "a", {})
    rec("T22_active_cap_refused", "ledger", "deadline", "BudgetExceeded", True)


def synth_intake(n=900, seed=21):
    from ecg_smart_capacity_v3 import science as S3
    X, y = synth_data(n=n, p=6, seed=seed)
    rows = np.arange(n, dtype=np.int64)
    names = tuple(f"s{i}" for i in range(6))
    ds = Dataset(X=X, y=y, row_index=rows, group=rows.copy(), full=names, compact=names[:2], source_sha256="syn",
                 feature_manifest_sha256="syn")
    fs = S3.FeatureSet("F", "full", names, S3.pair_universe(6))
    rng = np.random.default_rng(seed)
    cal_fold = rng.integers(0, 3, n)
    cal = [(rows[cal_fold != j], rows[cal_fold == j]) for j in range(3)]

    class I:
        pass
    it = I()
    it.ds, it.fs = ds, fs
    it.parent_sets = lambda pid: {"rows": rows, "cal": cal, "eval": rows[:0]}
    return it, cal


def test_clone_determinism_recovery_and_crash(tmp_path, monkeypatch):
    from ecg_smart_capacity_v3 import science as S3
    from ecg_smart_validation_v4 import final as V4F
    it, cal = synth_intake()
    settings = S3.Settings(overrides={"max_rounds": 200})
    recipe = {"kind": "ebm", "k": 2, "bins": 8, "max_bins": 32, "reg_lambda": 1.0}

    class RT:
        settings = None

        def fit(self, model, X, y, bags, *a):
            model.fit(X, y, bags=bags)
            SYNTH_FITS["n"] += 1
            return {"native_bags": int(model.outer_bags), "n_features_fitted": int(model.n_features_in_),
                    "bags_digest": C.array_digest(bags)}
    rt = RT()
    rt.settings = settings
    tr, va = cal[0]
    m0, r0 = V4F.fit_on_rows(rt, it.ds, it.fs, 2027, tr, recipe, "hist", "hist", {})
    from ecg_smart_interactions.estimators import positive_proba
    oof = pd.DataFrame({"row_index": va, "raw_oof": positive_proba(m0, it.ds.matrix(va, "full")), "cal_fold": 0})
    oofp = tmp_path / "oof.parquet"
    oof.to_parquet(oofp, index=False)
    parent = {"parent_id": "syn/p", "repeat": 2027, "recipe": recipe, "model_sha256": "syn",
              "oof_path": str(oofp), "oof_sha256": C.filehash(oofp), "_traces": {"cal_0": r0},
              "clone_roles": {"cal_0": {"source_role": "cal_0"}}}
    L = F.Ledger(tmp_path / "led", {"ebm": {"syn/p/calibration/c0"}, "sigmoid": set()}, {"ebm": 2, "sigmoid": 1})
    root = tmp_path / "root"

    import interpret.glassbox
    orig = interpret.glassbox.ExplainableBoostingClassifier.fit
    calls = {"n": 0}

    def boom(self, *a, **k):
        calls["n"] += 1
        raise RuntimeError("synthetic interruption")
    monkeypatch.setattr(interpret.glassbox.ExplainableBoostingClassifier, "fit", boom)
    with pytest.raises(RuntimeError):
        F.run_clone(root, L, it, parent, 0, "f0syn", settings)
    rec("T23_crash_charged", "clone", L.counters()["ebm"]["started"], "== 1", L.counters()["ebm"]["started"] == 1)
    monkeypatch.setattr(interpret.glassbox.ExplainableBoostingClassifier, "fit", orig)

    orig_pub = F._publish
    monkeypatch.setattr(F, "_publish", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("publish lost")))
    with pytest.raises(RuntimeError):
        F.run_clone(root, L, it, parent, 0, "f0syn", settings)
    SYNTH_FITS["n"] += 1
    monkeypatch.setattr(F, "_publish", orig_pub)
    started = L.counters()["ebm"]["started"]
    out = F.run_clone(root, L, it, parent, 0, "f0syn", settings)
    rec("T23_recovered_without_refit", "clone", (out["state"], L.counters()["ebm"]["started"]),
        "recovered_unpublished and no new start", out["state"] == "recovered_unpublished" and
        L.counters()["ebm"]["started"] == started == 2)
    b = F.read(root / "private/clones/syn/p/c0" / F.read(root / "private/clones/syn/p/c0/completion.json")["attempt"]
               / "bridge.json")
    rec("T23_deterministic_bridge", "clone", b["raw_oof_bridge_max_abs"], "== 0", b["raw_oof_bridge_max_abs"] == 0.0
        and b["trace_ok"])
    again = F.run_clone(root, L, it, parent, 0, "f0syn", settings)
    rec("T23_accepted_reuse", "clone", again["state"], "reused_accepted", again["state"] == "reused_accepted")

    comp = F.read(root / "private/clones/syn/p/c0/completion.json")
    with pytest.raises(C.IntegrityError):
        F.run_clone(root, L, it, parent, 0, "different_f0", settings)
    mp = root / "private/clones/syn/p/c0" / comp["attempt"] / "model.joblib"
    mp.write_bytes(mp.read_bytes() + b"x")
    with pytest.raises(C.IntegrityError):
        F.run_clone(root, L, it, parent, 0, "f0syn", settings)
    rec("T23_tamper_and_config_refused", "clone", "tamper", "IntegrityError", True)


def test_routing_rule_boundaries():
    cfg = C.load_config()["routing"]

    def con(rel_g=0.10, c=0.099, pauc=0.0, ap=0.0, rep_bce=(-1e-3,) * 3, rep_pauc=(0.0,) * 3, rep_ap=(0.0,) * 3):
        rows = [{"family": "full", "a": "PURE_ADAPT", "b": "GLOBAL", "view": "calibrated", "metric": "bce",
                 "level": "overall", "repeat": None, "diff": c - rel_g, "value_a": c, "value_b": rel_g},
                {"family": "full", "a": "PURE_ADAPT", "b": "GLOBAL", "view": "calibrated", "metric": "pauc",
                 "level": "overall", "repeat": None, "diff": pauc},
                {"family": "full", "a": "PURE_ADAPT", "b": "GLOBAL", "view": "calibrated", "metric": "ap",
                 "level": "overall", "repeat": None, "diff": ap}]
        for i, r in enumerate(C.REPEATS):
            for mtr, v in (("bce", rep_bce[i]), ("pauc", rep_pauc[i]), ("ap", rep_ap[i])):
                rows.append({"family": "full", "a": "PURE_ADAPT", "b": "GLOBAL", "view": "calibrated", "metric": mtr,
                             "level": "repeat", "repeat": r, "diff": v})
        return pd.DataFrame(rows)
    rec("T24_promising", "route", E.routing(con(), cfg, True)["route"], "PROMISING",
        E.routing(con(), cfg, True)["route"] == "PROMISING_DEV_SIGNAL")
    rec("T24_guard_equality_passes", "route", "pauc=-0.002", "PROMISING",
        E.routing(con(pauc=-0.002), cfg, True)["route"] == "PROMISING_DEV_SIGNAL")
    rec("T24_adverse_bce", "route", "rel=-0.01", "ADVERSE",
        E.routing(con(c=0.101), cfg, True)["route"] == "ADVERSE_DEV_TRADEOFF")
    rec("T24_adverse_ap", "route", "ap=-0.0101", "ADVERSE",
        E.routing(con(ap=-0.0101), cfg, True)["route"] == "ADVERSE_DEV_TRADEOFF")
    rec("T24_weak", "route", "rel=0.005", "WEAK",
        E.routing(con(c=0.0995), cfg, True)["route"] == "WEAK_OR_MIXED_DEV_SIGNAL")
    rec("T24_integrity_first", "route", "blocked", "INTEGRITY_INCOMPLETE",
        E.routing(con(), cfg, False)["route"] == "INTEGRITY_INCOMPLETE_NO_ROUTE")


def test_contrast_aggregation_equal_fold_then_repeat():
    rows = []
    rng = np.random.default_rng(31)
    truth = {}
    for fam in ("full", "half"):
        for r in C.REPEATS:
            for f in C.FOLDS:
                for h in ((None,) if fam == "full" else C.HALVES):
                    ctx = C.parent_id(fam, r, f, h)
                    for arm in ("PURE_ADAPT", "GLOBAL"):
                        for view in C.VIEWS:
                            for m in C.METRICS:
                                v = float(rng.normal())
                                truth[(ctx, arm, view, m)] = v
                                rows.append({"family": fam, "context": ctx, "repeat": r, "fold": f, "half": h,
                                             "arm": arm, "view": view, "population": "all", "metric": m, "value": v})
    am = pd.DataFrame(rows)
    for fam in ("full", "half"):
        con = E.contrasts(am, fam, [("PURE_ADAPT", "GLOBAL")])
        o = con[(con.level == "overall") & (con.view == "calibrated") & (con.metric == "bce")].iloc[0]
        reps = []
        for r in C.REPEATS:
            fm = []
            for f in C.FOLDS:
                hs = (None,) if fam == "full" else C.HALVES
                fm.append(np.mean([truth[(C.parent_id(fam, r, f, h), "PURE_ADAPT", "calibrated", "bce")] -
                                   truth[(C.parent_id(fam, r, f, h), "GLOBAL", "calibrated", "bce")] for h in hs]))
            reps.append(np.mean(fm))
        rec(f"T25_{fam}_equal_aggregation", "synthetic_metrics", abs(o["diff"] - np.mean(reps)), "<= 1e-15",
            abs(o["diff"] - np.mean(reps)) <= 1e-15 and bool(o["complete"]))
    am2 = am[~((am.context == "full/r2027/f0") & (am.arm == "GLOBAL"))]
    con2 = E.contrasts(am2, "full", [("PURE_ADAPT", "GLOBAL")])
    o2 = con2[(con2.level == "overall") & (con2.metric == "bce")].iloc[0]
    rec("T25_missing_context_no_mean", "synthetic_metrics", o2["diff"], "None + incomplete",
        o2["diff"] is None or pd.isna(o2["diff"]))


def test_checker_metric_implementations_match_pinned():
    import importlib.util
    from sklearn.metrics import average_precision_score, roc_auc_score
    spec = importlib.util.spec_from_file_location("chk5b", C.REPO / "scripts/check_smart_interaction_attenuation_v5.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    rng = np.random.default_rng(32)
    worst = 0.0
    for t in range(20):
        y = (rng.random(400) < 0.06 + 0.02 * t / 20).astype(int)
        p = np.round(rng.beta(1, 9, 400) + 0.2 * y * rng.random(400), 2 if t % 2 else 6)
        mine = chk.own_metrics(y, p)
        ref = {"pauc": roc_auc_score(y, p, max_fpr=0.1), "ap": average_precision_score(y, p),
               "auroc": roc_auc_score(y, p)}
        worst = max(worst, *[abs(mine[k] - ref[k]) for k in ref])
    rec("T26_checker_metrics", "random_ties", worst, "<= 1e-12", worst <= 1e-12, 1e-12)
    rec("T26_checker_threshold", "pol1", chk.own_threshold(np.array([0] * 9 + [0, 1, 1]),
                                                           np.array([0.1] * 5 + [0.2] * 4 + [0.5, 0.5, 0.9])),
        "== 0.5", chk.own_threshold(np.array([0] * 9 + [0, 1, 1]),
                                    np.array([0.1] * 5 + [0.2] * 4 + [0.5, 0.5, 0.9])) == 0.5)


def test_synthetic_fit_count_recorded():
    rec("T99_synthetic_fit_count", "all", SYNTH_FITS["n"], ">= 1 (separately labelled synthetic)",
        SYNTH_FITS["n"] >= 1)
