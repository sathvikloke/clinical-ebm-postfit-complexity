

from __future__ import annotations

import json
import math
import random

import numpy as np
import pandas as pd
import pytest

from ecg_smart_nested_v7 import common as C
from ecg_smart_nested_v7 import nesting as N
from ecg_smart_nested_v7 import selectors as SEL



class FakeDS:


    def __init__(self, n=600, seed=0):
        r = np.random.default_rng(seed)
        self.y = (r.random(n) < 0.15).astype(np.int64)
        g = np.arange(n)
        g[1::7] = g[0::7][: len(g[1::7])]
        self.g = g

    def labels(self, rows):
        return self.y[np.asarray(rows, dtype=np.int64)]

    def groups_of(self, rows):
        return self.g[np.asarray(rows, dtype=np.int64)]


def make_context(ds, n_T=420, seed=1):

    from ecg_smart_interactions.data import grouped_folds
    rows = np.arange(len(ds.y))
    gT = set(ds.groups_of(rows[:n_T]).tolist())
    T = np.array([r for r in rows if ds.g[r] in gT])
    E = np.setdiff1d(rows, T)
    cal = grouped_folds(ds, T, 3, seed)
    return T, E, cal


@pytest.fixture
def ctx():
    ds = FakeDS()
    T, E, cal = make_context(ds)
    mem = N.context_memberships(ds, 2027, T, cal)
    return ds, T, E, cal, mem



def test_nested_memberships_pass_and_partition(ctx):
    ds, T, E, cal, mem = ctx
    rep = N.validate_context(mem, E, groups_of=ds.groups_of)
    assert rep["ok"]
    for f in mem["folds"]:
        Ws = np.concatenate([i["W"] for i in f["inner"]])
        assert sorted(Ws.tolist()) == sorted(f["D"].tolist())
        for i in f["inner"]:
            assert not set(i["A"].tolist()) & set(f["V"].tolist())
            assert not set(i["A"].tolist()) & set(i["W"].tolist())
            assert not set(ds.groups_of(i["A"]).tolist()) & set(ds.groups_of(i["W"]).tolist())
            assert not set(i["A"].tolist()) & set(E.tolist())


def test_inner_seed_is_deterministic_and_only_depends_on_D(ctx):
    ds, T, E, cal, mem = ctx
    D = cal[0][0]
    s1, f1 = N.inner_folds(ds, 2027, D)
    s2, f2 = N.inner_folds(ds, 2027, D[::-1])
    assert s1 == s2 and all(np.array_equal(a[1], b[1]) for a, b in zip(f1, f2))
    assert s1 == mem["folds"][0]["seed"]
    s3, _ = N.inner_folds(ds, 2028, D)
    assert s3 != s1


def test_adversarial_legacy_ancestry_is_rejected_even_though_sigmoid_rows_exclude_Vj(ctx):
    ds, T, E, cal, mem = ctx
    for j, (D, V) in enumerate(cal):
        producers = [p for k, p in enumerate(N.legacy_producers(cal)) if k != j]
        assert not set(D.tolist()) & set(V.tolist())
        viol = N.ancestry_violations(V, D, producers, forbidden=E, parent=T, groups_of=ds.groups_of)
        assert any("indirect label path" in v for v in viol)


@pytest.mark.parametrize("corrupt", ["W_in_A", "V_in_A", "E_in_A", "other_half_in_A", "dup_scored", "missing_cover",
                                     "group_cross"])
def test_ancestry_validator_catches_each_contamination(ctx, corrupt):
    ds, T, E, cal, mem = ctx
    f = mem["folds"][1]
    other = E[:30]
    prods = [{"fit_rows": i["A"].copy(), "scored_rows": i["W"].copy()} for i in f["inner"]]
    fit = f["D"]
    if corrupt == "W_in_A":
        prods[0]["fit_rows"] = np.union1d(prods[0]["fit_rows"], prods[0]["scored_rows"][:3])
    elif corrupt == "V_in_A":
        prods[2]["fit_rows"] = np.union1d(prods[2]["fit_rows"], f["V"][:1])
    elif corrupt == "E_in_A":
        prods[1]["fit_rows"] = np.union1d(prods[1]["fit_rows"], E[:1])
    elif corrupt == "other_half_in_A":
        prods[1]["fit_rows"] = np.union1d(prods[1]["fit_rows"], other[:1])
    elif corrupt == "dup_scored":
        prods[1]["scored_rows"] = np.concatenate([prods[1]["scored_rows"], prods[0]["scored_rows"][:1]])
    elif corrupt == "missing_cover":
        prods[2]["scored_rows"] = prods[2]["scored_rows"][1:]
    elif corrupt == "group_cross":

        W = prods[0]["scored_rows"]
        pair = next(r for r in W if (ds.g == ds.g[r]).sum() == 2 and
                    set(np.where(ds.g == ds.g[r])[0].tolist()) <= set(W.tolist()))
        prods[0]["scored_rows"] = np.setdiff1d(W, [pair])
        prods[0]["fit_rows"] = np.union1d(prods[0]["fit_rows"], [pair])
        prods[1]["scored_rows"] = np.union1d(prods[1]["scored_rows"], [pair])
        prods[1]["fit_rows"] = np.setdiff1d(prods[1]["fit_rows"], [pair])
    viol = N.ancestry_violations(f["V"], fit, prods, forbidden=np.concatenate([E, other]), parent=T,
                                 groups_of=ds.groups_of)
    assert viol, corrupt


def test_validate_context_rejects_inner_fold_missing_and_opposite_half_overlap(ctx):
    ds, T, E, cal, mem = ctx
    bad = json.loads(json.dumps({"x": 0}))  # noqa: F841
    m2 = {"T": mem["T"], "folds": [dict(f) for f in mem["folds"]]}
    m2["folds"][0] = {**m2["folds"][0], "inner": m2["folds"][0]["inner"][:2]}
    with pytest.raises(C.IntegrityError):
        N.validate_context(m2, E)
    with pytest.raises(C.IntegrityError):
        N.validate_context(mem, E, other=T[:2])


def test_membership_table_roundtrip(ctx):
    ds, T, E, cal, mem = ctx
    tab = N.membership_table(mem)
    back = N.memberships_from_table(tab.sample(frac=1, random_state=3), [f["seed"] for f in mem["folds"]])
    assert N.membership_digests(back) == N.membership_digests(mem)


def test_single_class_inner_fold_is_rejected():
    from ecg_smart_interactions.data import IntakeError
    ds = FakeDS(n=60, seed=2)
    ds.y[:] = 0
    ds.y[:2] = 1
    with pytest.raises((IntakeError, ValueError)):
        N.inner_folds(ds, 2027, np.arange(60))



def recs(L, grid="NEST_CAL", src="s"):
    return [{"grid": grid, "alpha": a, "held_fold": j, "loss": L[a][j], "source_digest": src}
            for a in C.ALPHAS for j in range(3)]


def grid(vals):
    return {a: list(v) for a, v in zip(C.ALPHAS, vals)}


def test_all_ties_minimum_smallest_paired_largest():
    L = grid([[0.2, 0.3, 0.4]] * 5)
    assert SEL.minimum(L)["selected_alpha"] == 0.0
    assert SEL.paired(L)["selected_alpha"] == 1.0


def test_zero_paired_variation_and_baseline_eligibility():
    base = [0.20, 0.25, 0.30]
    L = grid([[x + 0.010 for x in base], base, [x + 0.002 for x in base], [x + 0.005 for x in base],
              [x + 0.001 for x in base]])
    m = SEL.minimum(L)["selected_alpha"]
    p = SEL.paired(L)
    assert m == 0.25 and p["candidates"][0.25]["allowance"] == 0.0 and p["candidates"][0.25]["eligible"]

    assert p["eligible"] == [0.25] and p["selected_alpha"] == 0.25


def test_separated_minimum_and_largest_eligible():
    L = grid([[0.30, 0.31, 0.32], [0.20, 0.21, 0.22], [0.199, 0.212, 0.218], [0.25, 0.20, 0.23],
              [0.40, 0.41, 0.42]])
    p = SEL.paired(L)
    assert SEL.minimum(L)["selected_alpha"] == 0.5
    assert 1.0 not in p["eligible"] and p["selected_alpha"] == max(p["eligible"])
    assert p["selected_alpha"] == 0.75


def test_common_fold_offset_changes_absolute_allowance_but_not_paired_differences():
    L = grid([[0.30, 0.20, 0.25], [0.29, 0.19, 0.245], [0.28, 0.19, 0.24], [0.285, 0.195, 0.241],
              [0.30, 0.20, 0.26]])
    off = [0.0, 0.3, -0.1]
    L2 = {a: [L[a][j] + off[j] for j in range(3)] for a in C.ALPHAS}
    p1, p2 = SEL.paired(L), SEL.paired(L2)
    for a in C.ALPHAS:
        assert np.allclose(p1["candidates"][a]["differences"], p2["candidates"][a]["differences"], atol=1e-15)
    assert p1["selected_alpha"] == p2["selected_alpha"]
    assert SEL.absolute_1se(L)["s_best"] != pytest.approx(SEL.absolute_1se(L2)["s_best"])


def test_tolerance_boundary():
    L = grid([[0.2, 0.2, 0.2], [0.2 - 5e-13, 0.2, 0.2 + 5e-13], [0.3] * 3, [0.3] * 3, [0.3] * 3])
    assert SEL.minimum(L)["selected_alpha"] == 0.0
    L[0.0] = [0.2 + 3e-12] * 3
    L[0.25] = [0.2] * 3
    assert SEL.minimum(L)["selected_alpha"] == 0.25


def test_record_order_independent():
    r = np.random.default_rng(5)
    L = grid(r.random((5, 3)).tolist())
    a = recs(L)
    b = list(a)
    random.Random(9).shuffle(b)
    assert SEL.grid_table(a, "NEST_CAL", "s") == SEL.grid_table(b, "NEST_CAL", "s")
    assert SEL.paired(SEL.grid_table(b, "NEST_CAL", "s"))["selected_alpha"] == SEL.paired(L)["selected_alpha"]


def test_minimum_always_eligible_random():
    r = np.random.default_rng(11)
    for _ in range(300):
        L = grid((0.1 + 0.05 * r.random((5, 3))).tolist())
        p = SEL.paired(L)
        assert p["a_best"] in p["eligible"] and p["selected_alpha"] >= p["a_best"]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nan", "inf", "foreign_grid", "foreign_source",
                                 "off_grid_alpha", "bool_loss", "forbidden_field", "fold3"])
def test_grid_table_rejects(bad):
    L = grid([[0.2, 0.3, 0.4]] * 5)
    r = recs(L)
    if bad == "missing":
        r = r[1:]
    elif bad == "duplicate":
        r = r + [r[0]]
    elif bad == "nan":
        r[3]["loss"] = math.nan
    elif bad == "inf":
        r[3]["loss"] = math.inf
    elif bad == "foreign_grid":
        r[3]["grid"] = "LEGACY_CAL"
    elif bad == "foreign_source":
        r[3]["source_digest"] = "x"
    elif bad == "off_grid_alpha":
        r[3]["alpha"] = 0.6
    elif bad == "bool_loss":
        r[3]["loss"] = True
    elif bad == "forbidden_field":
        r[3]["outer_bce"] = 0.1
    elif bad == "fold3":
        r[3]["held_fold"] = 3
    with pytest.raises(SEL.SelectorError):
        SEL.grid_table(r, "NEST_CAL", "s")


def test_absolute_rule_reproduces_v6_rule_on_random_grids():
    from ecg_smart_recipe_v6 import selectors as V6
    r = np.random.default_rng(3)
    for _ in range(200):
        L = grid((0.1 + 0.05 * r.random((5, 3))).tolist())
        rr = [{"alpha": a, "meta_fold": j, "held_bce": L[a][j], "source_hash": "h"} for a in C.ALPHAS for j in range(3)]
        v = V6.select(rr, "h")
        assert v["RAW_ADAPT_alpha"] == SEL.minimum(L)["selected_alpha"]
        assert v["RAW_1SE_BASELINE_alpha"] == SEL.absolute_1se(L)["selected_alpha"]



def test_profile_alpha_one_identity_and_attenuation():
    from scipy.special import expit
    from ecg_smart_recipe_v6.pipeline import profile_raw
    r = np.random.default_rng(0)
    z, I = r.normal(size=50), r.normal(size=50)
    assert np.array_equal(profile_raw(z, I, 1.0), expit(z))
    assert np.allclose(profile_raw(z, I, 0.0), expit(z - I))
    assert np.allclose(profile_raw(z, I, 0.25), expit(z - 0.75 * I))


def test_sigmoid_sign_convention_and_application():
    from ecg_smart_interactions.estimators import apply_sigmoid, fit_sigmoid
    r = np.random.default_rng(1)
    s = r.normal(size=4000)
    y = (r.random(4000) < 1 / (1 + np.exp(-(2 * s - 2)))).astype(int)
    p = 1 / (1 + np.exp(-s))
    cal = fit_sigmoid(p, y)
    assert cal["effective_slope"] > 0 and not cal["orientation_flag"]
    out, _ = apply_sigmoid(cal, p)
    assert np.all((out > 0) & (out < 1))
    o = np.argsort(p, kind="mergesort")
    assert np.all(np.diff(out[o]) >= 0)
    z = np.log(p / (1 - p))
    assert np.allclose(out, 1 / (1 + np.exp(cal["a_"] * z + cal["b_"])))



def _payload(tmp_path, E):
    r = np.random.default_rng(2)
    frames, final = [], {}
    for pk in C.PROFILE_KEYS:
        raw = r.random(len(E))
        cal = r.random(len(E))
        cut = float(np.quantile(cal, 0.9))
        frames.append(pd.DataFrame({"profile_key": pk, "row_index": E, "raw": raw, "calibrated": cal,
                                    "policy_positive": cal >= cut}))
        final[pk] = {"final_sigmoid_key": f"x/{pk}/final", "final_sigmoid_attempt_id": "a",
                     "final_calibrator": {"a_": -1.0, "b_": 0.0}, "cutoff_repr": repr(cut)}
    p = tmp_path / "profile_predictions.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(p, index=False)
    ctl = tmp_path / "ctl.parquet"
    pd.DataFrame({"row_index": E, "raw": r.random(len(E))}).to_parquet(ctl, index=False)
    ctx = {"context": "full/r2027/f0", "profile_predictions_path": str(p),
           "profile_predictions_sha256": C.filehash(p), "eval_rows_digest": C.array_digest(E), "final": final}
    controls = {a: {"predictions_path": str(ctl), "predictions_sha256": C.filehash(ctl), "producer": "v3",
                    "producer_arm": a, "cutoff": 0.1, "eval_rows_digest": C.array_digest(E)} for a in C.CONTROL_ARMS}
    return ctx, controls, p


def test_alias_equality_global_equals_alpha_one_and_duplicates_share_source(tmp_path):
    from ecg_smart_nested_v7 import work as W
    E = np.arange(100, 180)
    ctx, controls, _ = _payload(tmp_path, E)
    arms = {"RAW_BCE_MIN": "RAW/alpha_0p5", "LEGACY_CAL_MIN": "RAW/alpha_0p5", "LEGACY_CAL_ABS1SE": "COMMON/alpha_1p0",
            "LEGACY_CAL_PAIRED": "COMMON/alpha_1p0", "NEST_CAL_MIN": "RAW/alpha_0p0",
            "NEST_CAL_PAIRED": "RAW/alpha_0p75", "GLOBAL": "COMMON/alpha_1p0", "ADD_F": "CONTROL/ADD_F",
            "HGB4_F": "CONTROL/HGB4_F"}
    out = W.export_references(ctx, {"arms": arms, "controls": controls}, "fz")
    a = out["arms"]
    assert a["GLOBAL"]["calibrated_digest"] == a["LEGACY_CAL_ABS1SE"]["calibrated_digest"] == \
        out["profiles"]["COMMON/alpha_1p0"]["calibrated_digest"]
    assert a["RAW_BCE_MIN"] == {**a["LEGACY_CAL_MIN"], "arm": "RAW_BCE_MIN"}
    assert a["NEST_CAL_MIN"]["cutoff_repr"] == out["profiles"]["RAW/alpha_0p0"]["cutoff_repr"]
    assert a["ADD_F"]["kind"] == "historical_control" and out["labels_joined"] is False
    assert len(out["profiles"]) == 5 and len(a) == 9


def test_alias_rejects_changed_source_hash_and_changed_threshold(tmp_path):
    from ecg_smart_nested_v7 import work as W
    E = np.arange(10, 90)
    ctx, controls, p = _payload(tmp_path, E)
    arms = {"GLOBAL": "COMMON/alpha_1p0"}
    bad = dict(ctx, profile_predictions_sha256="0" * 64)
    with pytest.raises(C.IntegrityError):
        W.export_references(bad, {"arms": arms, "controls": controls}, "fz")
    fin = {k: dict(v) for k, v in ctx["final"].items()}
    fin["RAW/alpha_0p25"]["cutoff_repr"] = repr(float(fin["RAW/alpha_0p25"]["cutoff_repr"]) * 0.5)
    with pytest.raises(C.IntegrityError):
        W.export_references(dict(ctx, final=fin), {"arms": arms, "controls": controls}, "fz")


def test_alias_rejects_reordered_rows(tmp_path):
    from ecg_smart_nested_v7 import work as W
    E = np.arange(10, 90)
    ctx, controls, _ = _payload(tmp_path, E)
    with pytest.raises(C.IntegrityError):
        W.export_references(dict(ctx, eval_rows_digest=C.array_digest(E[::-1])),
                            {"arms": {"GLOBAL": "COMMON/alpha_1p0"}, "controls": controls}, "fz")



def test_ledger_refuses_foreign_identity_and_third_attempt(tmp_path):
    from ecg_smart_attenuation_v5.fitting import Ledger
    led = Ledger(tmp_path, {"ebm": {"a"}, "sigmoid": set()}, {"ebm": 10, "sigmoid": 1}, 2, "s")
    with pytest.raises(C.IntegrityError):
        led.reserve("ebm", "b", {})
    led.reserve("ebm", "a", {})
    led.reserve("ebm", "a", {})
    with pytest.raises(C.S3.BudgetExceeded):
        led.reserve("ebm", "a", {})


def test_accepted_detects_interrupted_or_altered_payload(tmp_path):
    from ecg_smart_nested_v7 import work as W
    att = tmp_path / "attempt_001"
    att.mkdir()
    for f in W.INNER_FILES:
        (att / f).write_text(f)
    ident = {"x": 1}
    W._publish(tmp_path, att, ident, {})
    assert W.accepted(tmp_path, ident) is not None
    with pytest.raises(C.IntegrityError):
        W.accepted(tmp_path, {"x": 2})
    (att / "components.parquet").write_text("truncated")
    with pytest.raises(C.IntegrityError):
        W.accepted(tmp_path, ident)


def test_identity_universe_counts():
    u = C.identity_universe()
    assert u["counts"] == {"contexts": 45, "full": 15, "half": 30, "ebm": 405, "sigmoid": 675}
    assert C.ebm_key("full/r2027/f0", 2, 1) in u["ebm"]
    assert C.sigmoid_key("half/r2029/f4/h1", 0, "COMMON/alpha_1p0") in u["sigmoid"]
