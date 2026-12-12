
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_public_selection_v8 import common as C
from ecg_public_selection_v8 import data as D

REPO = Path(__file__).resolve().parents[1]



def test_seed_is_canonical_and_process_independent():
    a = C.public_seed("ctg", "abc", 2027, "outer", 0, ["ctg:10", "ctg:2", "ctg:1"])
    b = C.public_seed("ctg", "abc", 2027, "outer", 0, ["ctg:1", "ctg:10", "ctg:2"])
    assert a == b and 1 <= a[0] <= 2147483646
    assert C.public_seed("ctg", "abc", 2027, "half", 0, ["ctg:1"])[0] != C.public_seed("ctg", "abc", 2027, "outer", 0, ["ctg:1"])[0]
    with pytest.raises(ValueError):
        C.public_seed("ctg", "abc", 2027, "HGB4", 0, ["ctg:1"])
    code = ("import sys; sys.path.insert(0,'src'); from ecg_public_selection_v8 import common as C;"
            "print(C.public_seed('ctg','abc',2027,'outer',0,['ctg:10','ctg:2','ctg:1'])[0],"
            "C.row_digest([1.0,None,'None','',-0.0],['continuous','nominal','nominal','nominal','continuous'],'s'))")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout for h in (1, 2, 3)}
    assert len(outs) == 1 and str(a[0]) in outs.pop()


def test_typed_digest_distinguishes_tokens_and_rejects_object_bytes():
    k = ["nominal"]
    d = {v: C.row_digest([v], k, "s") for v in (None, "None", "", "No", "NO")}
    assert len(set(d.values())) == 5
    assert C.row_digest(["a,b"], k, "s") != C.row_digest(["a", "b"], ["nominal", "nominal"], "s")
    assert C.row_digest([0.0], ["continuous"], "s") == C.row_digest([-0.0], ["continuous"], "s")
    with pytest.raises(C.IntegrityError):
        C.row_digest([3], k, "s")

    a = np.array(["x" * 30, None], dtype=object)
    b = np.array(["".join(["x"] * 30), None], dtype=object)
    assert C.row_digest(list(a), ["nominal", "nominal"], "s") == C.row_digest(list(b), ["nominal", "nominal"], "s")



HDR = None


def _diab_cfg():
    return C.read(C.CONFIG)


def _diab_frame(rows):
    cfg = _diab_cfg()
    hdr = cfg["datasets"]["diabetes"]["source_header"]
    base = {h: "No" for h in hdr}
    base.update({"race": "Caucasian", "gender": "Female", "age": "[50-60)", "weight": "?", "admission_type_id": "1",
                 "discharge_disposition_id": "1", "admission_source_id": "7", "payer_code": "?",
                 "medical_specialty": "?", "diag_1": "250", "diag_2": "?", "diag_3": "", "max_glu_serum": "None",
                 "A1Cresult": "None", "change": "No", "diabetesMed": "Yes", "readmitted": "NO"})
    for h in ("time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
              "number_emergency", "number_inpatient", "number_diagnoses"):
        base[h] = "3"
    out = []
    for r in rows:
        x = dict(base)
        x.update(r)
        out.append(x)
    return pd.DataFrame(out)[hdr]


MAPPING = ("admission_type_id,description\n1,Emergency\n11,Not a discharge code\n,\n"
           "discharge_disposition_id,description\n1,Discharged to home\n11,Expired\n13,Hospice / home\n"
           "14,Hospice / medical facility\n19,\"Expired at home. Medicaid only, hospice.\"\n"
           "20,\"Expired in a medical facility. Medicaid only, hospice.\"\n21,\"Expired, place unknown. Medicaid only, hospice.\"\n"
           ",\nadmission_source_id,description\n1, Physician Referral\n7,Emergency Room\n")


def test_mapping_namespaces_not_flattened():
    m = D.parse_mapping(MAPPING)
    assert m["admission_type_id"][11] == "Not a discharge code" and m["discharge_disposition_id"][11] == "Expired"


def test_diabetes_tokens_eligibility_representative_and_cap(tmp_path):
    rows = [
        {"encounter_id": "30", "patient_nbr": "7", "A1Cresult": "None", "max_glu_serum": "?", "readmitted": "<30"},
        {"encounter_id": "10", "patient_nbr": "7", "discharge_disposition_id": "11"},
        {"encounter_id": "20", "patient_nbr": "7", "A1Cresult": "", "readmitted": ">30"},
        {"encounter_id": "40", "patient_nbr": "8", "race": "Unknown/Invalid", "gender": "Unknown/Invalid"},
        {"encounter_id": "40", "patient_nbr": "8", "race": "Unknown/Invalid", "gender": "Unknown/Invalid"},
    ]
    df = _diab_frame(rows)
    p, mp = tmp_path / "d.csv", tmp_path / "m.csv"
    df.to_csv(p, index=False)
    mp.write_text(MAPPING)
    cfg = _diab_cfg()
    cfg["datasets"]["diabetes"]["patient_cap"] = 20000
    co, rec = D.parse_diabetes(p, mp, cfg)
    assert rec["flow"]["exact_duplicates_collapsed"] == 1 and rec["flow"]["excluded_death_hospice"] == 1
    assert sorted(co.keys.tolist()) == ["diabetes:2", "diabetes:3"]
    j = co.features.index("A1Cresult"); g = co.features.index("max_glu_serum"); r = co.features.index("race")
    i7 = list(co.keys).index("diabetes:2")
    assert co.xcat[i7, j] is None
    assert co.xcat[i7, g] == "None"
    i8 = list(co.keys).index("diabetes:3")
    assert co.xcat[i8, r] == "Unknown/Invalid" and co.y[i7] == 0

    df2 = _diab_frame([{"encounter_id": "5", "patient_nbr": "1"}, {"encounter_id": "5", "patient_nbr": "1",
                                                                   "readmitted": "<30"}])
    df2.to_csv(p, index=False)
    with pytest.raises(D.SourceError):
        D.parse_diabetes(p, mp, cfg)

    _diab_frame([{"encounter_id": "5", "patient_nbr": "1", "readmitted": "maybe"}]).to_csv(p, index=False)
    with pytest.raises(D.SourceError):
        D.parse_diabetes(p, mp, cfg)


def test_cap_is_label_blind_and_order_independent(tmp_path):
    rows = [{"encounter_id": str(100 + i), "patient_nbr": str(1000 + i), "readmitted": "NO"} for i in range(30)]
    cfg = _diab_cfg()
    cfg["datasets"]["diabetes"]["patient_cap"] = 10
    mp = tmp_path / "m.csv"
    mp.write_text(MAPPING)
    p = tmp_path / "d.csv"
    _diab_frame(rows).to_csv(p, index=False)
    a, _ = D.parse_diabetes(p, mp, cfg)
    rows2 = [dict(r, readmitted="<30") for r in rows][::-1]
    _diab_frame(rows2).to_csv(p, index=False)
    b, _ = D.parse_diabetes(p, mp, cfg)
    assert sorted(a.patient.tolist()) == sorted(b.patient.tolist()) and len(a.patient) == 10
    expect = sorted(range(1000, 1030), key=lambda q: D.cap_rank_key(q, cfg["datasets"]["diabetes"]["cap_salt"]))[:10]
    assert sorted(a.patient.tolist()) == sorted(expect)



def test_ctg_target_exclusion_and_header_ambiguity(monkeypatch):
    cfg = _diab_cfg()
    feats = cfg["datasets"]["ctg"]["ordered_features"]
    num = [None, None] + list(range(1, 24))
    names = ["b", "AC"] + feats + ["CLASS", "NSP"]
    rows = [[1, 2] + [float(i) for i in range(21)] + [9, n] for n in (1, 2, 3, 1, 1)]
    frame = pd.DataFrame([num, names] + rows + [[None] * 25])
    monkeypatch.setattr(D.pd, "read_excel", lambda *a, **k: frame.copy())
    cfg["datasets"]["ctg"]["expected_source_rows"] = 5
    co, rec = D.parse_ctg("x.xls", cfg)
    assert co.features == feats and "NSP" not in co.features and "CLASS" not in co.features
    assert co.y.tolist() == [0, 1, 1, 0, 0] and "AC" in rec["duplicate_names_in_sheet"]
    bad = frame.copy()
    bad.iloc[0, 3] = 1
    monkeypatch.setattr(D.pd, "read_excel", lambda *a, **k: bad.copy())
    with pytest.raises(D.SourceError):
        D.parse_ctg("x.xls", cfg)


def test_arrhythmia_positional_schema_and_class16(tmp_path):
    cfg = _diab_cfg()
    cfg["datasets"]["arrhythmia"]["expected_source_rows"] = 4
    ln = lambda c, first="1": ",".join([first] + ["?"] + ["0"] * 277 + [str(c)])  # noqa: E731
    p = tmp_path / "a.data"
    p.write_text("\n".join([ln(1, "7"), ln(16), ln(5), ln(1)]) + "\n")
    co, rec = D.parse_arrhythmia(p, cfg)
    assert co.keys.tolist() == ["arrhythmia:0", "arrhythmia:2", "arrhythmia:3"] and co.y.tolist() == [0, 1, 0]
    assert co.xnum[0, 0] == 7.0 and np.isnan(co.xnum[0, 1]) and rec["excluded_class16"] == 1
    p.write_text(ln(1) + ",9\n")
    with pytest.raises(D.SourceError):
        D.parse_arrhythmia(p, cfg)



def _cohort(n=360, seed=0):
    r = np.random.default_rng(seed)
    xnum = np.full((n, 12), np.nan)
    xnum[:, 5:] = r.normal(size=(n, 7))
    xnum[:, 0] = r.normal(size=n)
    xnum[:, 1] = r.normal(size=n)
    xnum[r.random(n) < 0.1, 1] = np.nan
    xnum[:, 2] = r.integers(0, 4, n).astype(float)
    xcat = np.full((n, 12), None, dtype=object)
    toks = np.array(["A", "B", "C", "None", "rare1", "rare2"])
    pr = np.array([0.4, 0.3, 0.2, 0.08, 0.01, 0.01])
    xcat[:, 3] = toks[r.choice(6, n, p=pr)]
    xcat[r.random(n) < 0.05, 3] = None
    xcat[:, 4] = np.array(["u", "v"])[r.integers(0, 2, n)]
    logit = -1.2 + xnum[:, 0] + 0.8 * (xcat[:, 3] == "A") + 0.7 * xnum[:, 0] * (xcat[:, 4] == "u")
    y = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    xnum[-6:-3] = xnum[:3]
    xcat[-6:-3] = xcat[:3]
    co = D.Cohort("syn", "synsha", np.array([f"syn:{i}" for i in range(n)], dtype=object), y,
                  ["c0", "c1", "c2", "n3", "n4"] + [f"z{i}" for i in range(5, 12)],
                  ["continuous"] * 3 + ["nominal"] * 2 + ["continuous"] * 7, xnum, xcat)
    D.build_groups(co)
    return co


def test_encoder_fit_local_rare_unseen_and_ties():
    co = _cohort()
    fit = np.arange(200)
    held_only = 250
    co.xcat[held_only, 3] = "ONLY_HELD"
    enc = D.fit_encoder(co, fit)
    s = enc["nominal"]["3"]
    assert "ONLY_HELD" not in s["retained"] + s["rare"]
    X = D.transform(enc, co.xnum[[held_only]], co.xcat[[held_only]])
    assert np.isnan(X[0, 3])
    if s["rare"]:
        i = next(i for i in fit if co.xcat[i, 3] in s["rare"])
        assert D.transform(enc, co.xnum[[i]], co.xcat[[i]])[0, 3] == s["other_code"]
    tie = D.Cohort("t", "", np.array(["t:0"] * 10, dtype=object), np.zeros(10, np.int8), ["n"], ["nominal"],
                   np.full((10, 1), np.nan), np.array([["b"]] * 5 + [["a"]] * 5, dtype=object))
    assert D.fit_encoder(tie, np.arange(10))["nominal"]["0"]["retained"] == ["a", "b"]
    many = D.Cohort("m", "", np.array([f"m:{i}" for i in range(300 * 5)], dtype=object), np.zeros(1500, np.int8),
                    ["n"], ["nominal"], np.full((1500, 1), np.nan),
                    np.array([[f"t{i // 5:03d}"] for i in range(1500)], dtype=object))
    e2 = D.fit_encoder(many, np.arange(1500))["nominal"]["0"]
    assert len(e2["retained"]) == 252 and e2["other_code"] == 252 and len(e2["rare"]) == 48
    only = D.fit_encoder(tie, np.arange(10))["nominal"]["0"]
    assert only["other_code"] is None


def test_ebm_and_hgb_receive_matching_nominal_types():
    from ecg_public_selection_v8 import work as W
    co = _cohort()
    lane = W.PublicLane(co, {"ctx": "syn/full/r2027/f0", "P": np.arange(co.n), "E": np.array([], int),
                             "other": np.array([], int), "cal": [], "hgb": []}, "F0")
    rows = np.arange(co.n)
    m, params, _ = lane.build_ebm(0, rows)
    h, hp, _ = lane.build_hgb(0, rows)
    assert params["feature_types"] == ["continuous"] * 3 + ["nominal"] * 2 + ["continuous"] * 7
    assert hp["categorical_features"] == [False, False, False, True, True] + [False] * 7
    enc, X = lane.prep_fit(rows)
    h.fit(X, co.y)
    assert list(h.is_categorical_) == [False, False, False, True, True] + [False] * 7



def test_groups_union_patient_and_vector_with_conflicting_labels():
    co = _cohort(60)
    co.patient = np.arange(60)
    co.patient[10] = co.patient[57]
    co.y[0], co.y[54] = 0, 1
    D.build_groups(co)
    assert co.groups[0] == co.groups[54] and co.groups[10] == co.groups[57]


def test_partitions_cover_and_respect_groups():
    co = _cohort()
    tab, seeds, support = D.build_partitions(co)
    assert all(s["ok"] for s in support)
    for ctx in D.context_ids("syn")[:6]:
        m = D.memberships(tab, ctx)
        P, E, O = m["P"], m["E"], m["other"]
        assert not (set(P) & set(E)) and not (set(P) & set(O))
        assert not set(co.groups[P]) & set(co.groups[E])
        if "/half/" in ctx:
            assert sorted(np.concatenate([P, O]).tolist()) == sorted(np.setdiff1d(np.arange(co.n), E).tolist())
        for f in m["cal"]:
            assert sorted(np.concatenate([f["V"], f["D"]]).tolist()) == P.tolist()
            for i in f["inner"]:
                assert not set(co.groups[i["A"]]) & set(co.groups[i["W"]])
                assert not set(i["A"]) & set(f["V"]) and not set(i["A"]) & set(E) and not set(i["A"]) & set(O)


def test_ancestry_rejects_indirect_label_path():
    from ecg_smart_nested_v7 import nesting as N
    P = np.arange(90)
    V = [P[j::3] for j in range(3)]
    cal = [(np.setdiff1d(P, v), v) for v in V]
    legacy = N.legacy_producers(cal)
    j = 0
    producers = [p for k, p in enumerate(legacy) if k != j]
    assert N.ancestry_violations(V[j], np.setdiff1d(P, V[j]), producers)
    D0 = np.setdiff1d(P, V[0])
    W_ = [D0[k::3] for k in range(3)]
    nested = [{"fit_rows": np.setdiff1d(D0, w), "scored_rows": w} for w in W_]
    assert N.ancestry_violations(V[0], D0, nested, forbidden=np.arange(90, 100)) == []



def test_selectors_and_hgb_rules():
    from ecg_smart_nested_v7 import selectors as SEL
    from ecg_public_selection_v8 import work as W
    L = {a: [0.3 - 0.01 * a] * 3 for a in C.ALPHAS}
    L[0.5] = [0.29, 0.29, 0.29]
    recs = W.grid_records("NEST_CAL", L, "d")
    sel = W.select_all({"RAW_BCE": L, "LEGACY_CAL": L, "NEST_CAL": L}, {"RAW_BCE": "d", "LEGACY_CAL": "d", "NEST_CAL": "d"})
    assert sel["NEST_CAL_MIN"]["selected_alpha"] == 0.5 and sel["NEST_CAL_PAIRED"]["selected_alpha"] >= 0.5
    with pytest.raises(SEL.SelectorError):
        SEL.grid_table(recs[:-1], "NEST_CAL", "d")
    with pytest.raises(SEL.SelectorError):
        SEL.grid_table([dict(r, loss=float("nan")) if i == 0 else r for i, r in enumerate(recs)], "NEST_CAL", "d")
    m = [{"cand": 0, "pauc": 0.5, "ap": 0.3, "bce": 0.20}, {"cand": 1, "pauc": 0.5, "ap": 0.3, "bce": 0.19},
         {"cand": 2, "pauc": 0.4, "ap": 0.4, "bce": 0.18}, {"cand": 3, "pauc": 0.5 - 1e-13, "ap": 0.3, "bce": 0.19}]
    assert W.hgb_select(m, "HGB4")["selected_candidate"] == 1
    assert W.hgb_select(m, "HGB4_BCE")["selected_candidate"] == 2
    same = [{"cand": c, "pauc": 0.5, "ap": 0.3, "bce": 0.2} for c in range(4)]
    assert W.hgb_select(same, "HGB4")["selected_candidate"] == W.hgb_select(same, "HGB4_BCE")["selected_candidate"] == 0


def test_label_guard_on_scoring_boundary():
    co = _cohort()
    with pytest.raises(C.IntegrityError):
        D.require_view(co)
    v = co.predictor_view(np.arange(5))
    assert D.require_view(v) is v and not hasattr(v, "y") and not hasattr(v, "labels")



@pytest.fixture()
def syn_root(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    from ecg_public_selection_v8 import work as W
    W._CACHE.clear()
    co = _cohort()
    priv = tmp_path / "intake/syn/private"
    priv.mkdir(parents=True)
    C.atomic_parquet(D.cohort_frame(co), priv / "cohort.parquet")
    tab, seeds, support = D.build_partitions(co)
    C.atomic_parquet(tab, priv / "memberships.parquet")
    C.write(tmp_path / "intake/syn/intake_receipt.json",
            {"cohort_parquet_sha256": C.filehash(priv / "cohort.parquet"),
             "memberships_sha256": C.filehash(priv / "memberships.parquet"), "source_sha256": "synsha",
             "features": co.features, "types": co.types})
    sys.path.insert(0, str(REPO / "scripts"))
    import importlib
    cli = importlib.import_module("public_selection_v8")
    reg = cli.registry_for("syn", ["syn/full/r2027/f0"])
    return tmp_path, reg, co


def test_synthetic_context_end_to_end_alias_counts_and_resume(syn_root):
    from ecg_public_selection_v8 import work as W
    root, reg, co = syn_root
    ctx = "syn/full/r2027/f0"
    res = W.run_public_context("syn", ctx, "F0SYN", reg, "test")
    assert res["status"] == "complete", res
    st = W.ctx_dir("syn", ctx)
    refs = C.read(st / "arm_refs.json")
    assert [r["arm"] for r in refs] == list(C.PUBLIC_ARMS)
    by = {r["arm"]: r for r in refs}
    assert by["GLOBAL"]["profile_key"] == "alpha_1p0"
    fz = C.read(st / "context_freeze.json")
    for s in C.SELECTORS:
        pk = fz["selectors"][s]["selected_profile"]
        assert by[s]["profile_key"] == pk
        assert by[s]["prediction_sha256"] == C.read(st / "predictions" / f"{pk}.json")["sha256"]
    cnt = C.read(root / "ledger/ledger_counters.json")
    nd = len(fz["hgb"]["distinct"])
    assert cnt["ebm"]["started"] == 17 and cnt["hgb"]["started"] == 12 + 4 * nd and cnt["sigmoid"]["started"] == 36 + nd
    if fz["hgb"]["same"]:
        assert by["HGB4"]["prediction_sha256"] == by["HGB4_BCE"]["prediction_sha256"]
    pr = pd.read_parquet(st / "predictions/alpha_1p0.parquet")
    assert list(pr.columns) == ["row_key", "raw", "calibrated", "policy_positive"]
    assert np.array_equal(pr.policy_positive.to_numpy(), pr.calibrated.to_numpy() >= fz["thresholds"]["alpha_1p0"]["cutoff"])

    tr = C.read(next((st / "fits").glob("ebm__main__parent/attempt_1/trace.json")))
    assert tr["struct"]["n_pairs"] == 50

    before = C.filehash(st / "context_freeze.json")
    (st / "context_completion.json").unlink()
    res2 = W.run_public_context("syn", ctx, "F0SYN", reg, "test2")
    assert res2["status"] == "complete"
    cnt2 = C.read(root / "ledger/ledger_counters.json")
    assert cnt2 == cnt and C.filehash(st / "context_freeze.json") == before
