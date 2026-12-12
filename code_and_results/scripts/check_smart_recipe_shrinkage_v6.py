#!/usr/bin/env python







from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "artifacts/smart_recipe_shrinkage/v6"
V5 = REPO / "artifacts/smart_interaction_attenuation/v5"
CFG = REPO / "configs/smart_recipe_shrinkage_v6.json"
REPEATS, FOLDS, HALVES = (2027, 2028, 2029), (0, 1, 2, 3, 4), (0, 1)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
KEYS = {0.0: "RAW/alpha_0p0", 0.25: "RAW/alpha_0p25", 0.5: "RAW/alpha_0p5", 0.75: "RAW/alpha_0p75",
        1.0: "COMMON/alpha_1p0"}
ARMS = ("GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE", "ADD_F", "HGB4_F")
METRICS = ("bce", "brier", "ap", "auroc", "pauc")
EXACT = {"full/r2028/f0", "full/r2028/f3", "full/r2028/f4"}
V5PROF = {"full/r2028/f0", "full/r2028/f3"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def adig(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def pids():
    return ([f"full/r{r}/f{f}" for r in REPEATS for f in FOLDS] +
            [f"half/r{r}/f{f}/h{h}" for r in REPEATS for f in FOLDS for h in HALVES])


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def lclip(p):
    q = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return np.log(q / (1 - q))


def calib(p, c):
    return 1.0 / (1.0 + np.exp(c["a_"] * lclip(p) + c["b_"]))


def platt_grad(p, y, a, b):
    F = lclip(p)
    m = float(np.max(np.abs(F)))
    s = m if m >= 30 else 1.0
    Fs, A = F / s, a * s
    n1 = float(np.sum(y > 0))
    T = np.where(y > 0, (n1 + 1) / (n1 + 2), 1 / (len(y) - n1 + 2))
    r = -(A * Fs + b)
    loss = float(np.sum(np.logaddexp(0, r) - T * r))
    g = np.where(r >= 0, 1 / (1 + np.exp(-r)), np.exp(r) / (1 + np.exp(r))) - T
    gr = np.array([-g @ Fs, -g.sum()])
    return loss, float(np.max(np.abs(gr)))


def own_threshold(y, p):
    cuts = np.append(np.unique(p), np.nextafter(np.max(p), np.inf))
    neg = np.sort(p[y == 0])
    spec = np.searchsorted(neg, cuts, side="left") / neg.size
    return float(cuts[int(np.flatnonzero(spec >= 0.9)[0])])


def own_select(fold_losses: dict):
    means = {a: float(np.mean(fold_losses[a])) for a in ALPHAS}
    mn = min(means.values())
    best = min(a for a in ALPHAS if means[a] <= mn + 1e-12)
    se = float(np.std(fold_losses[best], ddof=1) / math.sqrt(3))
    thr = means[best] + se + 1e-12
    return best, max(a for a in ALPHAS if means[a] <= thr), se


def own_roc(y, p):
    o = np.argsort(-p, kind="mergesort")
    ps, ys = p[o], y[o]
    d = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tps = np.cumsum(ys)[d]
    fps = 1 + d - tps
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]], tps, fps


def own_metrics(y, p):
    from scipy.stats import rankdata
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    fpr, tpr, tps, fps = own_roc(y, p)
    stop = np.searchsorted(fpr, 0.1, "right")
    pa = np.trapezoid(np.r_[tpr[:stop], np.interp(0.1, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1])],
                      np.r_[fpr[:stop], 0.1])
    n1 = y.sum()
    r = rankdata(p)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": 0.5 * (1 + (pa - 0.005) / (0.1 - 0.005)),
            "ap": float(np.sum(np.diff(np.r_[0, tps / tps[-1]]) * tps / (tps + fps))),
            "auroc": (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)),
            "bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), "brier": float(np.mean((p - y) ** 2))}


class Rep:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, key="", observed=None):
        self.rows.append({"check": name, "pass": bool(ok), "key": str(key),
                          "observed": observed if isinstance(observed, (int, float, str, bool, type(None)))
                          else str(observed)[:200]})

    def failed(self):
        return [r for r in self.rows if not r["pass"]]


class Data:
    def __init__(self):
        cfg = rd(CFG)
        names = rd(REPO / cfg["data"]["feature_manifest"])["full_predictors"]
        f = pd.read_csv(REPO / cfg["data"]["derivation"], dtype=str, keep_default_na=False, na_filter=False)
        self.y = (f[cfg["data"]["label"]] == "1").to_numpy(np.int8)
        cols = []
        for c in names:
            miss = f[c] == ""
            v = pd.to_numeric(f[c].where(~miss), errors="coerce")
            if (v.isna() & ~miss).any():
                raise ValueError(c)
            cols.append(v.to_numpy(float))
        self.X = np.column_stack(cols)
        self.group = pd.read_parquet(REPO / "artifacts/smart_reciprocal/v1/intake/private/groups.parquet") \
            .sort_values("row_index").group.to_numpy()
        self.splits = pd.read_parquet(REPO / "artifacts/smart_reciprocal/v1/intake/private/splits.parquet")
        self.half = pd.read_parquet(REPO / "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet")

    def sets(self, pid):
        p = pid.split("/")
        r, f = int(p[1][1:]), int(p[2][1:])
        s = self.splits[(self.splits.repeat == r) & (self.splits.fold == f)]
        ev = np.sort(s.loc[s.outer_role == "outer_eval", "row_index"].to_numpy())
        if p[0] == "full":
            t = s[s.outer_role == "train"]
            fold = dict(zip(t.row_index, t.cal_research_fold))
        else:
            t = self.half[(self.half.repeat == r) & (self.half.fold == f) & (self.half.half == int(p[3][1:]))]
            fold = dict(zip(t.row_index, t.cal_fold))
        rows = np.sort(np.array(list(fold)))
        return rows, np.array([fold[x] for x in rows]), ev


def check_f0(root, rep):
    p = root / "freezes/F0.json"
    if not p.exists():
        rep.add("missing_payload", False, "freezes/F0.json")
        return
    exp = json.loads(json.dumps(rd(p)["identity"]))
    for a in sorted((root / "freezes").glob("F0_AMENDMENT_*.json")):
        for f, ch in rd(a)["changed_sources"].items():
            rep.add("f0_amendment_chain", exp["sources"].get(f) == ch["from"], f)
            exp["sources"][f] = ch["to"]
    bad = [f for f, h in {**exp["sources"], **exp["configs"], **exp["data_inputs"]}.items() if sha(REPO / f) != h]
    rep.add("f0_current", not bad, observed=bad[:3])


def expected_graph():
    ebm, sigs = [], []
    for pid in pids():
        if pid.startswith("full") and pid not in V5PROF:
            if pid not in EXACT:
                ebm.append(f"{pid}/parent")
            ebm += [f"{pid}/calibration/c{j}" for j in range(3)]
            sigs += [f"{pid}/{KEYS[a]}/sig/{s}" for a in ALPHAS for s in ("meta0", "meta1", "meta2", "final")]
    return ebm, sigs


def check_ledger(root, rep):
    ebm, sigs = expected_graph()
    rep.add("graph_counts", (len(ebm), len(sigs)) == (51, 260), observed=(len(ebm), len(sigs)))
    g = rd(root / "intake/identity_graph.json")
    rep.add("producer_graph_matches", sorted(g["ebm"]) == sorted(ebm) and sorted(g["sigmoid"]) == sorted(sigs))
    ev = [json.loads(x) for x in (root / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    for kind, ids, cap in (("ebm", ebm, 102), ("sigmoid", sigs, 520)):
        st = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        per = {}
        for e in st:
            per[e["identity"]] = per.get(e["identity"], 0) + 1
        rep.add(f"ledger_{kind}", set(per) <= set(ids) and max(per.values()) <= 2 and len(st) <= cap and
                {e["identity"] for e in ev if e["kind"] == kind and e["event"] == "complete"} == set(ids),
                observed=len(st))


def model_recipe_ok(m):
    p = m.get_params()
    return p["interactions"] == 50 and p["max_interaction_bins"] == 16 and p["max_bins"] == 128 and \
        float(p["reg_lambda"]) == 1.0


def synthetic_identity(m):

    from interpret.glassbox._ebm._bin import eval_terms
    from interpret.utils._clean_x import preclean_X
    X = np.random.default_rng(7).normal(size=(32, m.n_features_in_))
    X[::5, 3] = np.nan
    X1, n = preclean_X(X, m.feature_names_in_, m.feature_types_in_)
    idx = list(eval_terms(X1, n, m.feature_names_in_, m.feature_types_in_, m.bins_, m.term_features_))
    contrib = np.column_stack([np.asarray(m.term_scores_[i])[idx[i]] for i in range(len(idx))])
    z = float(np.asarray(m.intercept_).reshape(-1)[0]) + contrib.sum(1)
    return float(np.max(np.abs(z - m.decision_function(X))))


def check_context(root, data, pid, man, ctl, rep, cache):
    import joblib
    d = root / "private/contexts" / pid
    try:
        fz, rec = rd(d / "scoring_freeze.json"), rd(d / "evaluation_receipt.json")
        pred = pd.read_parquet(d / "profile_predictions.parquet")
        lab = pd.read_parquet(d / "eval_labels.parquet")
    except FileNotFoundError as e:
        rep.add("missing_payload", False, pid, observed=str(e))
        return
    rows, folds, ev = data.sets(pid)
    rep.add("freeze_binding", rec["scoring_freeze_sha256"] == sha(d / "scoring_freeze.json") and
            rec["profile_predictions_sha256"] == sha(d / "profile_predictions.parquet") and
            rec["eval_labels_sha256"] == sha(d / "eval_labels.parquet") and fz["created_utc"] <= rec["completed_utc"],
            pid)
    rep.add("eval_membership", np.array_equal(lab.row_index.to_numpy(), ev) and
            np.array_equal(lab.label.to_numpy(), data.y[ev]) and not set(data.group[ev]) & set(data.group[rows]) and
            not set(ev) & set(rows), pid)
    ok_rows = True
    for k in KEYS.values():
        q = pred[pred.profile_key == k]
        ok_rows &= np.array_equal(q.row_index.to_numpy(), ev)
    ok_rows = ok_rows and len(pred) == 5 * len(ev) and not pred.duplicated(["profile_key", "row_index"]).any()
    rep.add("prediction_rows", ok_rows, pid)
    if not ok_rows:
        rep.add("context_rowwise_checks_skipped", False, pid, observed="prediction rows misaligned")
        return

    fl = {a: fz["profiles"][KEYS[a]]["meta_fold_bce"] for a in ALPHAS}
    best, cons, se = own_select(fl)
    s = fz["selector"]
    rep.add("selector_recomputed", s["RAW_ADAPT_alpha"] == best and s["RAW_1SE_BASELINE_alpha"] == cons and
            abs(s["s_best"] - se) <= 1e-15 and cons >= best, pid)
    rep.add("arm_alias", fz["arms"] == {"GLOBAL": KEYS[1.0], "RAW_ZERO": KEYS[0.0], "RAW_ADAPT": KEYS[best],
                                        "RAW_1SE_BASELINE": KEYS[cons]}, pid)

    mp = REPO / fz["parent_model_path"]
    rep.add("parent_model_hash", sha(mp) == fz["parent_model_sha256"], pid)
    m = joblib.load(mp)
    rep.add("fixed_recipe_model", model_recipe_ok(m), pid, observed={k: m.get_params()[k] for k in (
        "interactions", "max_interaction_bins", "max_bins", "reg_lambda")})
    if rec["source"] == "v6_new":
        rep.add("synthetic_score_identity", synthetic_identity(m) <= 1e-9, pid)
        oof = pd.read_parquet(d / "component_oof.parquet")
        y = data.y[rows].astype(int)
        rep.add("oof_membership", np.array_equal(oof.row_index.to_numpy(), rows) and
                np.array_equal(oof.cal_fold.to_numpy(), folds), pid)
        evc = pd.read_parquet(d / "eval_components.parquet")
        for a in ALPHAS:
            p = fz["profiles"][KEYS[a]]
            z = oof.z_base.to_numpy() + (a - 1) * oof.I_raw.to_numpy()
            raw = sig(z)
            for j in range(3):
                c = p["sigmoids"][f"meta{j}"]["calibrator"]
                _, gi = platt_grad(raw[folds != j], y[folds != j], c["a_"], c["b_"])
                rep.add("sigmoid_stationarity", gi <= 1e-5, f"{pid}/{KEYS[a]}/meta{j}", observed=gi)
                q = np.clip(calib(raw[folds == j], c), 1e-15, 1 - 1e-15)
                yy = y[folds == j]
                rep.add("meta_bce", abs(float(-np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))) -
                                        p["meta_fold_bce"][j]) <= 1e-12, f"{pid}/{KEYS[a]}/meta{j}")
            c = p["sigmoids"]["final"]["calibrator"]
            _, gi = platt_grad(raw, y, c["a_"], c["b_"])
            rep.add("sigmoid_stationarity", gi <= 1e-5, f"{pid}/{KEYS[a]}/final", observed=gi)
            rep.add("cutoff_recomputed", own_threshold(y, calib(raw, c)) == p["cutoff"] or
                    abs(own_threshold(y, calib(raw, c)) - p["cutoff"]) <= 1e-12, f"{pid}/{KEYS[a]}")
            ze = evc.z_base.to_numpy() + (a - 1) * evc.I_raw.to_numpy()
            q = pred[pred.profile_key == KEYS[a]]
            ce = calib(sig(ze), c)
            rep.add("prediction_recomputed", np.max(np.abs(q.raw.to_numpy() - sig(ze))) <= 1e-12 and
                    np.max(np.abs(q.calibrated.to_numpy() - ce)) <= 1e-12, f"{pid}/{KEYS[a]}")
            rep.add("policy_recomputed", np.array_equal(q.policy_positive.to_numpy(),
                                                        q.calibrated.to_numpy() >= p["cutoff"]), f"{pid}/{KEYS[a]}")
    else:
        v5d = V5 / f"private/parents/{pid}"
        v5idx = {e["path"]: e["sha256"] for e in rd(V5 / "ARTIFACT_INDEX.json")["artifacts"]}
        rep.add("v5_sealed_source", all(sha(v5d / n) == v5idx[f"private/parents/{pid}/{n}"] for n in
                                        ("parent_freeze.json", "profile_predictions.parquet")), pid)
        v5p = pd.read_parquet(v5d / "profile_predictions.parquet")
        v5p = v5p[v5p.profile_key.isin(KEYS.values())].reset_index(drop=True)
        rep.add("alias_equals_v5", np.array_equal(v5p.raw.to_numpy(), pred.raw.to_numpy()) and
                np.array_equal(v5p.calibrated.to_numpy(), pred.calibrated.to_numpy()) and
                np.array_equal(v5p.policy_positive.to_numpy(), pred.policy_positive.to_numpy()) and
                np.array_equal(v5p.row_index.to_numpy(), pred.row_index.to_numpy()), pid)
        v5fz = rd(v5d / "parent_freeze.json")
        rep.add("inherited_coefficients_cutoffs", all(
            v5fz["profiles"][k]["sigmoids"]["final"]["calibrator"] == fz["profiles"][k]["sigmoids"]["final"]["calibrator"]
            and v5fz["profiles"][k]["cutoff"] == fz["profiles"][k]["cutoff"] and
            v5fz["profiles"][k]["meta_fold_bce"] == fz["profiles"][k]["meta_fold_bce"] for k in KEYS.values()), pid)
        for k in KEYS.values():
            q = pred[pred.profile_key == k]
            rep.add("policy_recomputed", np.array_equal(q.policy_positive.to_numpy(),
                                                        q.calibrated.to_numpy() >= fz["profiles"][k]["cutoff"]), pid)
    cache[pid] = {"y": data.y[ev].astype(int), "pred": pred, "fz": fz}


def check_tables(root, cache, ctl, rep):
    t = root / "tables"
    try:
        am, pm = pd.read_csv(t / "arm_metrics.csv"), pd.read_csv(t / "profile_metrics.csv")
    except FileNotFoundError as e:
        rep.add("missing_payload", False, "tables", observed=str(e))
        return None
    rep.add("cells_270", am[["context", "arm"]].drop_duplicates().shape[0] == 270 and len(am) == 2700,
            observed=len(am))
    rep.add("profiles_225", pm[["context", "profile_key"]].drop_duplicates().shape[0] == 225 and len(pm) == 2250)
    worst, n = 0.0, 0
    cby = {(c["context"], c["arm"]): c for c in ctl}
    for pid, c in cache.items():
        for a in ARMS:
            if a in c["fz"]["arms"]:
                p = c["pred"][c["pred"].profile_key == c["fz"]["arms"][a]]
            else:
                p = pd.read_parquet(REPO / cby[(pid, a)]["predictions_path"])
            for view in ("raw", "calibrated"):
                mine = own_metrics(c["y"], p[view].to_numpy())
                q = am[(am.context == pid) & (am.arm == a) & (am.view == view)].set_index("metric").value
                for k in METRICS:
                    dd = abs(float(q.get(k, np.inf)) - mine[k]) if k in q.index else np.inf
                    worst, n = max(worst, dd), n + 1
        for k in KEYS.values():
            p = c["pred"][c["pred"].profile_key == k]
            for view in ("raw", "calibrated"):
                mine = own_metrics(c["y"], p[view].to_numpy())
                q = pm[(pm.context == pid) & (pm.profile_key == k) & (pm.view == view)].set_index("metric").value
                for kk in METRICS:
                    dd = abs(float(q[kk]) - mine[kk]) if kk in q.index else np.inf
                    worst, n = max(worst, dd), n + 1
    rep.add("metrics_recomputed", worst <= 1e-12, observed=f"{n} values, worst {worst}")
    return am


def own_units(am, lane, a, view, m):
    q = am[(am.lane == lane) & (am.arm == a) & (am.view == view) & (am.metric == m)]
    return {(r, f): float(q[(q.repeat == r) & (q.fold == f)].value.mean()) for r in REPEATS for f in FOLDS}


def own_agg(u):
    reps = [float(np.mean([u[(r, f)] for f in FOLDS])) for r in REPEATS]
    return reps, float(np.mean(reps))


def check_contrasts(root, am, rep):
    con = pd.read_csv(root / "tables/contrasts.csv")
    pairs = con[["a", "b"]].drop_duplicates().values.tolist()
    rep.add("ten_contrasts", len(pairs) == 10)
    worst = 0.0
    for lane in ("full", "half"):
        for a, b in pairs:
            for view in ("raw", "calibrated"):
                for m in METRICS:
                    ua, ub = own_units(am, lane, a, view, m), own_units(am, lane, b, view, m)
                    reps, ov = own_agg({k: ua[k] - ub[k] for k in ua})
                    q = con[(con.lane == lane) & (con.a == a) & (con.b == b) & (con.view == view) & (con.metric == m)]
                    worst = max(worst, abs(float(q[q.level == "overall"]["diff"].iloc[0]) - ov))
    rep.add("contrasts_recomputed", worst <= 1e-12, observed=worst)
    ta = pd.read_csv(root / "tables/training_amount_interactions.csv")
    w2 = 0.0
    for a in ("RAW_ADAPT", "RAW_1SE_BASELINE"):
        for view in ("raw", "calibrated"):
            for m in METRICS:
                fa, fg = own_units(am, "full", a, view, m), own_units(am, "full", "GLOBAL", view, m)
                ha, hg = own_units(am, "half", a, view, m), own_units(am, "half", "GLOBAL", view, m)
                _, ov = own_agg({k: (ha[k] - hg[k]) - (fa[k] - fg[k]) for k in fa})
                q = ta[(ta.intervention == a) & (ta.view == view) & (ta.metric == m) & (ta.level == "overall")]
                w2 = max(w2, abs(float(q.half_minus_full.iloc[0]) - ov))
    rep.add("training_amount_recomputed", w2 <= 1e-12, observed=w2)
    r = rd(root / "tables/routing.json")
    v = {}
    for lane in ("full", "half"):
        g = lambda a, b, m: own_agg({k: own_units(am, lane, a, "calibrated", m)[k] -
                                     own_units(am, lane, b, "calibrated", m)[k] for k in
                                     own_units(am, lane, a, "calibrated", m)})[1]
        v[lane] = (g("RAW_1SE_BASELINE", "GLOBAL", "bce"), g("RAW_1SE_BASELINE", "RAW_ADAPT", "bce"),
                   g("RAW_1SE_BASELINE", "GLOBAL", "ap"), g("RAW_1SE_BASELINE", "GLOBAL", "pauc"))
    fav = all(x[0] < 0 and x[1] < 0 and x[2] >= 0 and x[3] >= 0 for x in v.values())
    adv = all(x[0] > 0 for x in v.values())
    route = "COMPLETE_FAVORABLE_POINT_PATTERN" if fav else ("COMPLETE_ADVERSE_POINT_PATTERN" if adv else
                                                           "COMPLETE_MIXED_OR_NULL")
    rep.add("routing_recomputed", r["route"] == route, observed=r["route"])


def check_privacy(rep):
    bad = []
    tr = REPO / "docs/results/smart_recipe_shrinkage_v6"
    for p in tr.rglob("*") if tr.exists() else []:
        if p.suffix in (".parquet", ".joblib", ".npz") or (p.suffix == ".csv" and {"row_index", "label"} &
                                                             set(pd.read_csv(p, nrows=0).columns)):
            bad.append(str(p))
    rep.add("tracked_privacy", not bad, observed=bad[:3])


def check_package(root, rep):
    try:
        idx, f2 = rd(root / "ARTIFACT_INDEX.json"), rd(root / "freezes/F2.json")
    except FileNotFoundError as e:
        rep.add("missing_payload", False, "closure", observed=str(e))
        return
    miss = [e["path"] for e in idx["artifacts"] if not (root / e["path"]).exists() or sha(root / e["path"]) != e["sha256"]]
    rep.add("artifact_index", not miss, observed=miss[:3])
    rep.add("closure_acyclic", f2["artifact_index_sha256"] == sha(root / "ARTIFACT_INDEX.json") and
            all("F2.json" not in e["path"] for e in idx["artifacts"]) and f2["f0_sha256"] == sha(root / "freezes/F0.json"))


def run(root, stage, subset=None):
    rep = Rep()
    t0 = time.time()
    check_f0(root, rep)
    try:
        check_ledger(root, rep)
    except FileNotFoundError as e:
        rep.add("missing_payload", False, "ledger", observed=str(e))
    data = Data()
    man = {json.loads(x)["parent_id"]: json.loads(x) for x in (root / "intake/source_manifest.jsonl").read_text()
           .splitlines()}
    ctl = [json.loads(x) for x in (root / "intake/control_inventory.jsonl").read_text().splitlines()]
    rep.add("manifest_45", sorted(man) == sorted(pids()) and len(ctl) == 90)
    for pid, r in man.items():
        if r["category"] != "new_parent_new_clones_new_profiles":
            rep.add("reused_parent_signature", all(r["parent_signature_match"].values()), pid)
    cache = {}
    for pid in pids():
        if subset is None or pid in subset:
            check_context(root, data, pid, man, ctl, rep, cache)
    if subset is None:
        am = check_tables(root, cache, ctl, rep)
        if am is not None:
            check_contrasts(root, am, rep)
    check_privacy(rep)
    if stage == "package":
        check_package(root, rep)
    return {"stage": stage, "n_checks": len(rep.rows), "n_failed": len(rep.failed()), "failed": rep.failed()[:100],
            "seconds": time.time() - t0, "fitting_calls": 0, "subset": sorted(subset or []),
            "independence": "no import of ecg_smart_recipe_v6; own parsing/partitions/selector/metrics/thresholds"}



PID = "full/r2027/f0"


def symcopy(root, dest):
    for p in root.rglob("*"):
        if p.is_file():
            q = dest / p.relative_to(root)
            q.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(p, q)


def mat(p):
    if p.is_symlink():
        t = p.resolve()
        p.unlink()
        shutil.copyfile(t, p)
        os.chmod(p, 0o644)


def jedit(p, fn):
    mat(p)
    d = rd(p)
    fn(d)
    p.write_text(json.dumps(d, indent=2))


def rebind(c, key, fname):
    d = c / "private/contexts" / PID
    jedit(d / "evaluation_receipt.json", lambda x: x.__setitem__(key, sha(d / fname)))


def pq(p, fn):
    mat(p)
    fn(pd.read_parquet(p)).to_parquet(p, index=False)


def c_source(c):
    jedit(c / "freezes/F0.json", lambda d: d["identity"]["sources"].__setitem__("scripts/smart_recipe_shrinkage_v6.py",
                                                                               "0" * 64))


def c_recipe(c):
    d = c / "private/contexts" / PID
    bad = "artifacts/smart_capacity_alignment/v3/cells/r2027/f0/NAT_F_K50_B16/attempt_001/model.joblib"

    def f(x):
        x["parent_model_path"], x["parent_model_sha256"] = bad, sha(REPO / bad)
    jedit(d / "scoring_freeze.json", f)
    rebind(c, "scoring_freeze_sha256", "scoring_freeze.json")


def c_alias(c):
    d = c / "private/contexts" / PID

    def f(x):
        cur = x["arms"]["RAW_1SE_BASELINE"]
        x["arms"]["RAW_1SE_BASELINE"] = "RAW/alpha_0p0" if cur != "RAW/alpha_0p0" else "RAW/alpha_0p5"
    jedit(d / "scoring_freeze.json", f)
    rebind(c, "scoring_freeze_sha256", "scoring_freeze.json")


def c_drop(c):
    pq(c / "private/contexts" / PID / "profile_predictions.parquet", lambda d: d.iloc[1:])
    rebind(c, "profile_predictions_sha256", "profile_predictions.parquet")


def c_dup(c):
    pq(c / "private/contexts" / PID / "eval_labels.parquet", lambda d: pd.concat([d.iloc[:1], d.iloc[:-1]]))
    rebind(c, "eval_labels_sha256", "eval_labels.parquet")


def c_coef(c):
    d = c / "private/contexts" / PID
    jedit(d / "scoring_freeze.json", lambda x: x["profiles"]["RAW/alpha_0p5"]["sigmoids"]["final"]["calibrator"]
          .__setitem__("a_", x["profiles"]["RAW/alpha_0p5"]["sigmoids"]["final"]["calibrator"]["a_"] * 1.01))
    rebind(c, "scoring_freeze_sha256", "scoring_freeze.json")


def c_cutoff(c):
    d = c / "private/contexts" / PID
    jedit(d / "scoring_freeze.json", lambda x: x["profiles"]["COMMON/alpha_1p0"].__setitem__(
        "cutoff", x["profiles"]["COMMON/alpha_1p0"]["cutoff"] * 0.9))
    rebind(c, "scoring_freeze_sha256", "scoring_freeze.json")


def c_missing(c):
    (c / "private/contexts" / PID / "eval_labels.parquet").unlink()


CORR = [("changed_source_identity", c_source, "f0_current"), ("wrong_parent_recipe", c_recipe, "fixed_recipe_model"),
        ("wrong_alpha_alias", c_alias, "arm_alias"), ("dropped_prediction_rows", c_drop, "prediction_rows"),
        ("duplicated_evaluation_keys", c_dup, "eval_membership"),
        ("corrupted_coefficient", c_coef, "sigmoid_stationarity"), ("corrupted_cutoff", c_cutoff, "cutoff_recomputed"),
        ("missing_payload_file", c_missing, "missing_payload")]


def corruption(root):
    res = []
    tmp = Path(tempfile.mkdtemp(prefix="v6corr_", dir=os.environ.get("TMPDIR")))
    try:
        b = tmp / "base"
        symcopy(root, b)
        o = run(b, "science", {PID})
        res.append({"corruption": "UNMODIFIED", "n_failed": o["n_failed"], "pass": o["n_failed"] == 0,
                    "failed": sorted({f["check"] for f in o["failed"]})})
        for name, fn, exp in CORR:
            c = tmp / name
            symcopy(root, c)
            fn(c)
            try:
                o = run(c, "science", {PID})
                names = sorted({f["check"] for f in o["failed"]})
                res.append({"corruption": name, "expected": exp, "failed": names, "crashed": False,
                            "pass": exp in names})
            except Exception as e:
                res.append({"corruption": name, "expected": exp, "crashed": True, "error": repr(e)[:200],
                            "pass": False})
            shutil.rmtree(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    allp = all(r["pass"] for r in res)
    out = root / "independent_check" / ("corruption_postclosure.json" if (root / "freezes/F2.json").exists()
                                        else "corruption.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"results": res, "all_pass": allp, "checker_sha256": sha(__file__)}, indent=2))
    for r in res:
        print("OK " if r["pass"] else "BAD", r["corruption"], r.get("expected"), r.get("failed", r.get("error")))
    return 0 if allp else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["science", "package", "corruption"])
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    root = Path(a.root)
    if a.stage == "corruption":
        return corruption(root)
    o = run(root, a.stage)
    o.update(checker_sha256=sha(__file__), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             invocation=" ".join(sys.argv))
    d = root / "independent_check"
    d.mkdir(exist_ok=True)
    p = d / f"{a.stage}.json"
    if p.exists():
        p = d / f"{a.stage}_run{len(list(d.glob(a.stage + '*.json'))) + 1}.json"
    p.write_text(json.dumps(o, indent=2, default=str))
    print(json.dumps({k: o[k] for k in ("stage", "n_checks", "n_failed", "seconds")}))
    for f in o["failed"][:15]:
        print("FAIL", f)
    return 0 if o["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
