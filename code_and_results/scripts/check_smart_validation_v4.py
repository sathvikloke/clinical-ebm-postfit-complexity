#!/usr/bin/env python3










from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import csv
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = REPO / "artifacts/smart_validation/v4"
OUT = ROOT / "independent_check"
OUTCOME = "Outcome_Occlusion_MI"
ARMS = ("NAT_F_ADAPT", "NAT_C_ADAPT", "NAT_F_K10_B16", "ADD_F", "HGB24_F", "HGB24_C", "HGB4_F", "HGB4_C")
STAB = ("STAB_NATIVE10_F", "STAB_NATIVE50_F", "STAB_ADD_F", "STAB_HGB4_F")
REPEATS = (2027, 2028, 2029)
TOL = 1e-12
EXPORT_COLS = ["external_row", "arm", "repeat", "raw", "calibrated", "policy_positive", "model_identity",
               "model_sha256", "source_sha256", "within_external_group_size", "cross_derivation_overlap"]


class CheckFail(AssertionError):
    pass



def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def adigest(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def choose(rows, tol=TOL):

    keep = [r for r in rows if r["pauc"] >= max(x["pauc"] for x in rows) - tol]
    keep = [r for r in keep if r["ap"] >= max(x["ap"] for x in keep) - tol]
    keep = [r for r in keep if r["bce"] <= min(x["bce"] for x in keep) + tol]
    return min(r["position"] for r in keep)


def fold_means(inner, positions):
    out = []
    for p in positions:
        s = inner[inner.candidate_position == p]
        if len(s) != 3:
            raise CheckFail(f"candidate {p} lacks 3 inner folds")
        out.append({"position": int(p), "pauc": s.pauc.mean(), "ap": s.ap.mean(), "bce": s.bce.mean()})
    return out


def two_stage(inner):
    winners = []
    for cp in range(6):
        sub = inner[inner.capacity_position == cp]
        rows = fold_means(sub, sorted(sub.candidate_position.unique()))
        w = choose(rows)
        wr = next(r for r in rows if r["position"] == w)
        winners.append({"position": cp, "pauc": wr["pauc"], "ap": wr["ap"], "bce": wr["bce"], "cand": w})
    cp = choose(winners)
    return winners[cp]["cand"], [w["cand"] for w in winners]


def logit_clip(p):
    q = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return np.log(q / (1 - q))


def calibrate(p, c):
    return 1.0 / (1.0 + np.exp(c["a_"] * logit_clip(p) + c["b_"]))


def refit_sigmoid(p, y):
    from sklearn.calibration import _SigmoidCalibration
    s = _SigmoidCalibration().fit(logit_clip(p), y)
    return float(s.a_), float(s.b_)


def platt_objective(p, y, a, b):


    F = logit_clip(p)
    m = float(np.max(np.abs(F)))
    s = m if m >= 30 else 1.0
    Fs, A = F / s, a * s
    n1 = float(np.sum(y > 0))
    n0 = float(len(y) - n1)
    T = np.where(y > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    r = -(A * Fs + b)
    loss = float(np.sum(np.logaddexp(0.0, r) - T * r))
    g = np.where(r >= 0, 1.0 / (1.0 + np.exp(-r)), np.exp(r) / (1.0 + np.exp(r))) - T
    return loss, np.array([-g @ Fs, -g.sum()])


GRAD_TOL = 1e-5


def check_sigmoid_optimum(p, y, cal):



    l_saved, g_saved = platt_objective(p, y, cal["a_"], cal["b_"])
    a2, b2 = refit_sigmoid(p, y)
    l_own, _ = platt_objective(p, y, a2, b2)
    gmax = float(np.max(np.abs(g_saved)))
    if gmax > GRAD_TOL:
        raise CheckFail(f"saved sigmoid not stationary: grad {gmax}")
    if l_saved > l_own + 1e-9 * max(1.0, abs(l_own)):
        raise CheckFail(f"saved sigmoid objective {l_saved} worse than independent refit {l_own}")
    return {"grad_inf": gmax, "loss_saved_minus_own": l_saved - l_own,
            "coef_abs_diff": float(max(abs(a2 - cal["a_"]), abs(b2 - cal["b_"])))}


def threshold(y, p, target=0.9):
    cuts = np.append(np.unique(p), np.nextafter(np.max(p), np.inf))
    neg = np.sort(p[y == 0])
    for c in cuts:
        if np.searchsorted(neg, c, side="left") / neg.size >= target:
            return float(c)
    raise CheckFail("no cutoff")


def metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": float(roc_auc_score(y, p, max_fpr=.1)), "ap": float(average_precision_score(y, p)),
            "auroc": float(roc_auc_score(y, p)), "bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
            "brier": float(np.mean((p - y) ** 2))}


def pair_stats(a, b):
    A = {tuple(sorted(map(int, x))) for x in a}
    B = {tuple(sorted(map(int, x))) for x in b}
    i, u = len(A & B), len(A | B)
    m = min(len(A), len(B))
    return {"intersection": i, "union": u, "jaccard": i / u if u else None, "overlap": i / m if m else None,
            "flag": "empty_both" if not A and not B else ("empty_one" if not A or not B else None)}


def model_terms(model):
    if not hasattr(model, "term_features_"):
        return None
    tf = [tuple(int(v) for v in t) for t in model.term_features_]
    pairs = sorted(tuple(sorted(t)) for t in tf if len(t) == 2)
    nz = sum(bool(np.any(np.asarray(s) != 0)) for t, s in zip(model.term_features_, model.term_scores_) if len(t) == 2)
    return {"mains": sorted(t for t in tf if len(t) == 1), "pairs": pairs, "nonzero_pairs": nz,
            "higher": [t for t in tf if len(t) > 2]}



def check_inventory(entries, arms=ARMS, repeats=REPEATS):
    keys = [(e["arm"], e["repeat"]) for e in entries]
    if len(keys) != len(set(keys)):
        raise CheckFail("duplicate inventory entries")
    missing = sorted(set((a, r) for a in arms for r in repeats) - set(keys))
    if missing:
        raise CheckFail(f"missing inventory slots {missing}")
    for e in entries:
        if e["disposition"] == "aliased_verified":
            src = [x for x in entries if x["arm"] == e.get("alias_of") and x["repeat"] == e["repeat"]]
            if len(src) != 1 or src[0]["disposition"] == "aliased_verified" or \
                    src[0]["model_sha256"] != e["model_sha256"] or src[0]["physical_owner"] != e["physical_owner"] or \
                    src[0]["cutoff"] != e["cutoff"] or src[0]["calibration"]["a_"] != e["calibration"]["a_"]:
                raise CheckFail(f"inconsistent alias {e['arm']} r{e['repeat']}")
    return True


def check_model_hash(path, expected):
    if sha(path) != expected:
        raise CheckFail(f"model hash differs {path}")
    return True


def check_feature_order(features, manifest_list):
    if list(features) != list(manifest_list):
        raise CheckFail("feature order differs from manifest")
    return True


def check_calibrator(cal):
    slope = -cal["a_"]
    if abs(cal.get("effective_slope", slope) - slope) > 0 or (slope <= 0) != bool(cal.get("orientation_flag", slope <= 0)):
        raise CheckFail("calibrator sign/orientation inconsistent")
    return True


def check_export_frame(df, n, arm, repeat):
    if OUTCOME in df.columns or list(df.columns) != EXPORT_COLS:
        raise CheckFail("export schema (forbidden or missing column)")
    if len(df) != n or not np.array_equal(df.external_row.to_numpy(), np.arange(n)):
        raise CheckFail("export row ordinals")
    if (df.arm != arm).any() or (df.repeat != repeat).any():
        raise CheckFail("export identity columns")
    if not (np.isfinite(df.raw).all() and df.raw.between(0, 1).all() and df.calibrated.between(0, 1).all()):
        raise CheckFail("probability bounds")
    return True


def check_f1_current(f1_inventory, current):
    for e in f1_inventory:
        if current[(e["arm"], e["repeat"])] != e["model_sha256"]:
            raise CheckFail(f"stale F1 model {e['arm']} r{e['repeat']}")
    return True


def check_ledger(events, reported):
    starts = [e["fit_id"] for e in events if e["event"] == "start"]
    if len(starts) != len(set(starts)):
        raise CheckFail("duplicate start for a fit identity")
    comp = {e["fit_id"] for e in events if e["event"] == "complete"}
    fail = {e["fit_id"] for e in events if e["event"] == "failed"}
    recount = {"start_events": len(starts), "completed": len(comp), "failed": len(fail),
               "interrupted": len(set(starts) - comp - fail)}
    for k, v in recount.items():
        if reported.get(k) != v:
            raise CheckFail(f"ledger {k} reported {reported.get(k)} != recount {v}")
    return recount


def check_accepted_unique(fit_ids):
    if len(fit_ids) != len(set(fit_ids)):
        raise CheckFail("duplicate accepted fit")
    return True


def check_stability_coverage(cells):
    need = {(a, r, f, h) for a in STAB for r in REPEATS for f in range(5) for h in (0, 1)}
    got = set(cells)
    if got != need:
        raise CheckFail(f"stability coverage: missing {sorted(need - got)[:3]}")
    return True



class Report:
    def __init__(self, stage):
        self.stage, self.records = stage, []

    def add(self, cid, fn, severity="error", evidence=None):
        try:
            obs = fn()
            self.records.append({"check": cid, "stage": self.stage, "severity": severity, "status": "PASS",
                                 "observed": obs if isinstance(obs, (dict, list, int, float, str, bool)) else True,
                                 "evidence": evidence})
        except Exception as exc:
            self.records.append({"check": cid, "stage": self.stage, "severity": severity, "status": "FAIL",
                                 "observed": repr(exc)[:500], "evidence": evidence})

    def write(self, name, extra):
        n_fail = sum(r["status"] == "FAIL" for r in self.records)
        body = {"stage": self.stage, "utc": datetime.now(timezone.utc).isoformat(),
                "status": "PASS" if n_fail == 0 else "FAIL", "n_checks": len(self.records), "n_fail": n_fail,
                "records": self.records,
                "shared_dependencies": ["ecg_smart_interactions.data", "ecg_smart_interactions.plan.Manifests",
                                        "ecg_smart_reciprocal.data._parse_numeric/row_vector_hashes",
                                        "sklearn _SigmoidCalibration/roc_auc_score/average_precision_score", "joblib"],
                "not_performed": ["refitting", "bag regeneration (needs frozen v2 seed helper)",
                                  "latency re-measurement", "external outcome access or any external metric"],
                **extra}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(json.dumps(body, indent=2, default=str) + "\n")
        print(json.dumps({k: v for k, v in body.items() if k != "records"}, indent=1, default=str))
        return n_fail == 0


def load_intake():
    from ecg_smart_interactions.data import load_dataset, load_splits
    from ecg_smart_interactions.plan import Manifests
    v1 = read(REPO / "configs/smart_interactions_v1.json")
    ds = load_dataset(v1)
    return ds, Manifests(ds, load_splits(v1, ds))


def own_inventory():

    out = []
    for r in REPEATS:
        for a in ARMS:
            p = ROOT / "private/final" / a / f"r{r}" / "completion.json"
            c = read(p)
            if c["state"] == "historical_reuse_verified":
                d = REPO / c["source_dir"]
                out.append({"arm": a, "repeat": r, "disposition": c["state"], "dir": d, "model_sha256": c["model_sha256"],
                            "calibration": c["calibration"], "cutoff": c["cutoff"],
                            "physical_owner": f"v1:{c['historical_arm']}:r{r}", "input": "F" if a.endswith("_F") else "C"})
                continue
            if c["state"] == "aliased_verified":
                sp = ROOT / Path(c["source_completion"])
                sc = read(sp)
                d = sp.parent / sc["attempt"]
                phys, alias = f"v4:{c['alias_of']}:r{r}", c["alias_of"]
            else:
                d = p.parent / c["attempt"]
                phys, alias = f"v4:{a}:r{r}", None
                for f, h in c["files"].items():
                    if sha(d / f) != h:
                        raise CheckFail(f"{a} r{r} {f} hash")
            res = read(d / "result.json")
            out.append({"arm": a, "repeat": r, "disposition": c["state"], "dir": d, "model_sha256": sha(d / "model.joblib"),
                        "calibration": res["calibration"], "cutoff": res["cutoff"], "physical_owner": phys,
                        "alias_of": alias, "input": res["input"], "result": res})
    return out


def f0_sources_current(f0):

    expected = dict(f0["identity"]["sources"])
    used = []
    for q in sorted((ROOT / "freezes").glob("F0_AMENDMENT_*.json")):
        am = read(q)
        for f, ch in am["changed_sources"].items():
            if expected.get(f) != ch["from"]:
                raise CheckFail(f"amendment {am['id']} does not chain for {f}")
            expected[f] = ch["to"]
        used.append(am["id"])
    changed = [p for p, h in expected.items() if sha(REPO / p) != h]
    if changed:
        raise CheckFail(f"F0 sources changed without amendment: {changed}")
    return {"amendments_applied": used}


def preexport_stage():
    import joblib
    rep = Report("preexport")
    f0 = read(ROOT / "freezes/F0.json")
    rep.add("V09.F0.SOURCES", lambda: f0_sources_current(f0))
    rep.add("V09.F0.INPUTS", lambda: all(sha(REPO / p) == h for p, h in f0["identity"]["data_inputs"].items()) or
            (_ for _ in ()).throw(CheckFail("F0 input changed")))
    base = read(ROOT / "verification/preservation_baseline.json")
    rep.add("V09.PRESERVATION", lambda: (lambda ch: ch == [] or (_ for _ in ()).throw(CheckFail(ch[:3])))(
        [p for p, h in base["hashes"].items() if not (REPO / p).exists() or sha(REPO / p) != h]) or base["n_files"])
    ds, M = load_intake()
    man = read(REPO / "artifacts/smart_reciprocal/v1/intake/feature_manifest.json")
    full, compact = list(man["full_predictors"]), list(man["compact_predictors"])
    rep.add("V09.FEATURES", lambda: check_feature_order(ds.full, full) and check_feature_order(ds.compact, compact)
            and len(full) == 74 and len(compact) == 25)
    inv = own_inventory()
    rep.add("V09.INVENTORY.SLOTS", lambda: check_inventory(inv))
    cols = {"F": full, "C": compact}

    def X(rows, iid):
        pos = np.searchsorted(ds.row_index, rows)
        return np.ascontiguousarray(ds.X[pos][:, [full.index(c) for c in cols[iid]]])

    def Y(rows):
        return ds.y[np.searchsorted(ds.row_index, rows)].astype(int)
    accepted = []
    for e in inv:
        cid = f"V09.FINAL.{e['arm']}.r{e['repeat']}"
        fs = M.final_sets(e["repeat"])
        rows = np.sort(fs["rows"])

        def chk_final(e=e, fs=fs, rows=rows):
            if e["disposition"] == "historical_reuse_verified":
                fr = read(REPO / "artifacts/smart_interactions/v1/external/freeze_receipt.json")
                ent = [x for x in fr["final_models"] if x["dir"] == str(e["dir"].relative_to(REPO / "artifacts/smart_interactions/v1"))]
                if len(ent) != 1 or ent[0]["model_sha256"] != e["model_sha256"] or sha(e["dir"] / "model.joblib") != e["model_sha256"]:
                    raise CheckFail("historical model hash vs v1 freeze")
                if sha(e["dir"] / "calibrator.json") != ent[0]["calibrator_sha256"] or ent[0]["cutoff"] != e["cutoff"]:
                    raise CheckFail("historical calibrator/cutoff")
                oof = pd.read_parquet(e["dir"] / "oof.parquet").sort_values("row_index")
                inner = pd.read_csv(e["dir"] / "inner_scores.csv")
                res = read(e["dir"] / "result.json")
                pos = choose(fold_means(inner, range(4)))
                if pos != res["selected_position"]:
                    raise CheckFail("historical selection")
            else:
                res = e["result"]
                d = e["dir"]
                inner_path = d / "inner_scores.csv"
                if e["arm"] == "NAT_F_K10_B16":
                    pd_ = ROOT / "private/final/NAT_F_ADAPT" / f"r{e['repeat']}"
                    pc = read(pd_ / "completion.json")
                    inner = pd.read_csv(pd_ / pc["attempt"] / "inner_scores.csv")
                    sub = inner[inner.capacity_position == 0]
                    pos = choose(fold_means(sub, sorted(sub.candidate_position.unique())))
                    adapt_pos = read(pd_ / pc["attempt"] / "result.json")["selected_position"]
                    if (e["disposition"] == "aliased_verified") != (pos == adapt_pos):
                        raise CheckFail("alias decision disagrees with independent selection")
                else:
                    inner = pd.read_csv(inner_path)
                    if e["arm"].endswith("_ADAPT"):
                        pos, _ = two_stage(inner)
                    else:
                        pos = choose(fold_means(inner, sorted(inner.candidate_position.unique())))
                if pos != res["selected_position"]:
                    raise CheckFail(f"selection {pos} != producer {res['selected_position']}")
                fits = read(d / "fits.json")
                need = {f"cal_{j}": t for j, (t, _) in enumerate(fs["cal"])}
                need["final"] = fs["rows"]
                if e["disposition"] != "aliased_verified" and e["arm"] != "NAT_F_K10_B16":
                    for p_ in sorted(inner.candidate_position.unique()):
                        for j, (t, _) in enumerate(fs["inner"]):
                            need[f"inner_{p_}_{j}"] = t
                if e["disposition"] != "aliased_verified":
                    if sorted(f["role"] for f in fits) != sorted(need):
                        raise CheckFail("fit role coverage")
                    for f in fits:
                        rr = np.sort(need[f["role"]])
                        if f["rows_digest"] != adigest(rr) or f["n"] != len(rr):
                            raise CheckFail(f"fit rows {f['role']}")
                        g = ds.group[np.searchsorted(ds.row_index, rr)]
                        if f["groups_digest"] != adigest(g):
                            raise CheckFail("fit groups")
                        if f["recipe"]["kind"] == "ebm" and f["integer_interactions"] != f["recipe"]["k"]:
                            raise CheckFail("native interactions must be integer k")
                        accepted.append(f["fit_id"])
                oof = pd.read_parquet(d / "calibration_oof.parquet").sort_values("row_index")
            if not np.array_equal(oof.row_index.to_numpy(), rows):
                raise CheckFail("OOF coverage")
            y = Y(rows)
            sig = check_sigmoid_optimum(oof.raw_oof.to_numpy(), y, e["calibration"])
            check_calibrator(e["calibration"])
            if threshold(y, calibrate(oof.raw_oof.to_numpy(), e["calibration"])) != e["cutoff"]:
                raise CheckFail("threshold")
            model = joblib.load(e["dir"] / "model.joblib")
            if list(model.classes_) != [0, 1] or int(model.n_features_in_) != len(cols[e["input"]]):
                raise CheckFail("class order / dimension")
            raw = np.asarray(model.predict_proba(X(rows, e["input"]))[:, 1], float)
            if e["disposition"] != "historical_reuse_verified":
                sc = pd.read_parquet(e["dir"] / "derivation_scores.parquet")
                if np.max(np.abs(raw - sc.raw)) != 0 or np.max(np.abs(calibrate(raw, e["calibration"]) - sc.calibrated)) > 1e-15:
                    raise CheckFail("derivation re-score")
                t = model_terms(model)
                k = e["result"]["selected_recipe"].get("k")
                if t is not None:
                    if t["higher"] or len(t["mains"]) != len(cols[e["input"]]) or len(t["pairs"]) != (k or 0):
                        raise CheckFail("term inventory")
            return {"selected_position": int(e["result"]["selected_position"]) if "result" in e else None,
                    "sigmoid": sig}
        rep.add(cid, chk_final)
    rep.add("V09.FINAL.ACCEPTED_UNIQUE", lambda: check_accepted_unique(accepted))
    cells = []
    pair_rows = pd.read_csv(ROOT / "tables/stability_paired_halves.csv")
    for a in STAB:
        for r in REPEATS:
            for f in range(5):
                got = {}
                for h in (0, 1):
                    def chk_cell(a=a, r=r, f=f, h=h):
                        p = ROOT / "private/stability" / a / f"r{r}" / f"f{f}" / f"h{h}"
                        c = read(p / "completion.json")
                        d = p / c["attempt"]
                        for fn, hh in c["files"].items():
                            if sha(d / fn) != hh:
                                raise CheckFail("stability artifact hash")
                        res = read(d / "result.json")
                        rows, calf = M.half_rows(r, f, h)
                        other, _ = M.half_rows(r, f, 1 - h)
                        op = M.outer(r, f)
                        if set(rows) & set(other) or set(rows) | set(other) != set(op.train) or set(rows) & set(op.eval):
                            raise CheckFail("half membership")
                        fits = read(d / "fits.json")
                        need = {f"cal_{j}": t for j, (t, _) in enumerate(calf)}
                        need["final"] = rows
                        if sorted(x["role"] for x in fits) != sorted(need) or any(
                                x["rows_digest"] != adigest(np.sort(need[x["role"]])) for x in fits):
                            raise CheckFail("stability fit rows")
                        accepted.extend(x["fit_id"] for x in fits)
                        oof = pd.read_parquet(d / "calibration_oof.parquet").sort_values("row_index")
                        if not np.array_equal(oof.row_index.to_numpy(), np.sort(rows)):
                            raise CheckFail("half OOF coverage")
                        yh = Y(np.sort(rows))
                        sig = check_sigmoid_optimum(oof.raw_oof.to_numpy(), yh, res["calibration"])
                        if threshold(yh, calibrate(oof.raw_oof.to_numpy(), res["calibration"])) != res["cutoff"]:
                            raise CheckFail("half threshold")
                        pred = pd.read_parquet(d / "predictions.parquet")
                        if not np.array_equal(pred.row_index.to_numpy(), op.eval):
                            raise CheckFail("half eval rows")
                        model = joblib.load(d / "model.joblib")
                        raw = np.asarray(model.predict_proba(X(op.eval, "F"))[:, 1], float)
                        cal = calibrate(raw, res["calibration"])
                        if np.max(np.abs(raw - pred.raw)) != 0 or np.max(np.abs(cal - pred.calibrated)) > 1e-15 or \
                                not np.array_equal(pred.policy_positive.to_numpy(), pred.calibrated.to_numpy() >= res["cutoff"]):
                            raise CheckFail("half reproduction")
                        m = metrics(Y(op.eval), pred.calibrated.to_numpy())
                        if max(abs(m[k] - res["calibrated"][k]) for k in m) > 1e-12:
                            raise CheckFail("half metrics")
                        got[h] = (model_terms(model), pred)
                        cells.append((a, r, f, h))
                        return {"sigmoid": sig}
                    rep.add(f"V09.STAB.{a}.r{r}.f{f}.h{h}", chk_cell)

                def chk_pair(a=a, r=r, f=f):
                    if 0 not in got or 1 not in got:
                        raise CheckFail("half missing")
                    row = pair_rows[(pair_rows.arm == a) & (pair_rows.repeat == r) & (pair_rows.fold == f)]
                    if len(row) != 1:
                        raise CheckFail("paired row missing")
                    row = row.iloc[0]
                    (t0, p0), (t1, p1) = got[0], got[1]
                    if a in ("STAB_NATIVE10_F", "STAB_NATIVE50_F"):
                        s = pair_stats(t0["pairs"], t1["pairs"])
                        for k_ in ("jaccard", "overlap"):
                            v = row[f"selected_{k_}"]
                            if (s[k_] is None) != pd.isna(v) or (s[k_] is not None and abs(s[k_] - v) > 1e-12):
                                raise CheckFail(f"pair {k_}")
                    from scipy.stats import spearmanr
                    for view in ("raw", "calibrated"):
                        x0, x1 = p0[view].to_numpy(), p1[view].to_numpy()
                        const = np.all(x0 == x0[0]) or np.all(x1 == x1[0])
                        v = row[f"spearman_{view}"]
                        if const != pd.isna(v) or (not const and abs(float(spearmanr(x0, x1).statistic) - v) > 1e-12):
                            raise CheckFail("spearman")
                        if abs(np.mean(np.abs(x0 - x1)) - row[f"mean_abs_diff_{view}"]) > 1e-12:
                            raise CheckFail("mean abs diff")
                    if abs(np.mean(p0.policy_positive.to_numpy() == p1.policy_positive.to_numpy()) - row["policy_agreement"]) > 1e-12:
                        raise CheckFail("policy agreement")
                    return True
                rep.add(f"V09.STABPAIR.{a}.r{r}.f{f}", chk_pair)
    rep.add("V09.STAB.COVERAGE", lambda: check_stability_coverage(cells))
    ev = [json.loads(x) for x in (ROOT / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    led = read(ROOT / "tables/fit_ledger.json")
    rep.add("V04.LEDGER.RECOUNT", lambda: check_ledger(ev, led))
    rep.add("V04.LEDGER.ACCEPTED", lambda: (len(set(accepted)) == led["accepted"] and set(accepted) <=
                                            {e["fit_id"] for e in ev if e["event"] == "complete"}) or
            (_ for _ in ()).throw(CheckFail("accepted fits vs ledger")))
    rep.add("V04.CAPS", lambda: (led["start_events"] <= 3096 and len(set(accepted)) <= 1452) or
            (_ for _ in ()).throw(CheckFail("cap exceeded")))
    lat = pd.read_csv(ROOT / "tables/latency.csv")
    samp = pd.read_csv(ROOT / "tables/latency_samples.csv")
    rep.add("V06.LATENCY.PROTOCOL", lambda: (set(lat.batch) == {1, 128} and (lat.warmup_calls == 5).all() and
                                             (lat.timed_calls == 20).all() and len(lat) == 24 * 4 and
                                             len(samp) == samp.physical_owner.nunique() * 80) or
            (_ for _ in ()).throw(CheckFail("latency protocol")))
    return rep.write("preexport.json", {"accepted_fits": len(set(accepted)), "stability_cells": len(cells)})


def read_allowlisted(path, allowlist):
    with open(path, newline="") as fh:
        header = next(csv.reader(fh))
    if len(header) != len(set(header)) or any(c not in header for c in allowlist) or OUTCOME in allowlist:
        raise CheckFail("external header")
    fr = pd.read_csv(path, usecols=allowlist, dtype=str, keep_default_na=False, na_filter=False)
    if OUTCOME in fr.columns:
        raise CheckFail("outcome parsed")
    return fr[allowlist]


def postexport_stage():
    import joblib
    from ecg_smart_reciprocal.data import _parse_numeric, row_vector_hashes
    rep = Report("postexport")
    f1 = read(ROOT / "freezes/F1.json")
    inv = own_inventory()
    rep.add("V09.F1.INVENTORY_CURRENT", lambda: check_f1_current(f1["inventory"],
                                                                {(e["arm"], e["repeat"]): e["model_sha256"] for e in inv}))
    cfg = read(REPO / "configs/smart_validation_v4.json")
    src = REPO / cfg["data"]["external"]
    rep.add("V09.EXT.SOURCE_HASH", lambda: sha(src) == cfg["data"]["external_sha256"] or
            (_ for _ in ()).throw(CheckFail("source hash")))
    man = read(REPO / "artifacts/smart_reciprocal/v1/intake/feature_manifest.json")
    full, compact = list(man["full_predictors"]), list(man["compact_predictors"])
    fr = read_allowlisted(src, full)
    Xe, _ = _parse_numeric(fr, full)
    n = len(Xe)
    ds, _ = load_intake()
    flags = pd.read_parquet(ROOT / "external/private/overlap_flags.parquet")

    def chk_flags():
        eh = row_vector_hashes(Xe)
        dh = set(row_vector_hashes(ds.X))
        cnt = pd.Series(eh).value_counts()
        if list(flags.vector_hash) != eh or list(flags.within_external_group_size) != [int(cnt[h]) for h in eh] or \
                list(flags.cross_derivation_overlap) != [h in dh for h in eh]:
            raise CheckFail("overlap flags")
        return {"within_dup_rows": int((flags.within_external_group_size > 1).sum()),
                "cross_overlap_rows": int(flags.cross_derivation_overlap.sum())}
    rep.add("V08.FLAGS", chk_flags)
    masks = pd.read_parquet(ROOT / "external/private/support_masks.parquet")

    def chk_masks():
        age = Xe[:, full.index("Age")]
        ci = [full.index(c) for c in compact]
        exp = {"age_lt65": (~np.isnan(age)) & (age < 65), "age_ge65": (~np.isnan(age)) & (age >= 65),
               "age_missing": np.isnan(age), "full74_complete": ~np.isnan(Xe).any(axis=1),
               "compact25_complete": ~np.isnan(Xe[:, ci]).any(axis=1)}
        if any(not np.array_equal(masks[k].to_numpy(), v) for k, v in exp.items()) or OUTCOME in masks.columns:
            raise CheckFail("support masks")
        return True
    rep.add("V08.MASKS", chk_masks)
    exp_inv = read(ROOT / "external/export_inventory.json")
    by_owner = {}
    for e in inv:
        def chk_export(e=e):
            p = ROOT / "external/private/predictions" / f"{e['arm']}__r{e['repeat']}.parquet"
            df = pd.read_parquet(p)
            check_export_frame(df, n, e["arm"], e["repeat"])
            rec = [x for x in exp_inv["exports"] if x["arm"] == e["arm"] and x["repeat"] == e["repeat"]]
            if len(rec) != 1 or rec[0]["sha256"] != sha(p):
                raise CheckFail("export inventory hash")
            check_model_hash(e["dir"] / "model.joblib", e["model_sha256"])
            model = joblib.load(e["dir"] / "model.joblib")
            cols = full if e["input"] == "F" else compact
            raw = np.asarray(model.predict_proba(np.ascontiguousarray(Xe[:, [full.index(c) for c in cols]]))[:, 1], float)
            cal = calibrate(raw, e["calibration"])
            if np.max(np.abs(raw - df.raw)) != 0 or np.max(np.abs(cal - df.calibrated)) > 1e-15:
                raise CheckFail("external reproduction")
            if not np.array_equal(df.policy_positive.to_numpy(), df.calibrated.to_numpy() >= e["cutoff"]):
                raise CheckFail("policy")
            if (df.model_sha256 != e["model_sha256"]).any() or (df.source_sha256 != cfg["data"]["external_sha256"]).any():
                raise CheckFail("identity columns")
            if not (df.within_external_group_size.to_numpy() == flags.within_external_group_size.to_numpy()).all():
                raise CheckFail("flag columns")
            by_owner.setdefault(e["physical_owner"], []).append(df[["raw", "calibrated", "policy_positive"]])
            return True
        rep.add(f"V09.EXPORT.{e['arm']}.r{e['repeat']}", chk_export)
    rep.add("V09.EXPORT.ALIASES_IDENTICAL", lambda: all(all(x.equals(v[0]) for x in v[1:]) for v in by_owner.values())
            or (_ for _ in ()).throw(CheckFail("alias exports differ")))
    rep.add("V09.EXPORT.COUNT", lambda: (len(list((ROOT / "external/private/predictions").glob("*.parquet"))) == 24) or
            (_ for _ in ()).throw(CheckFail("export count")))
    return rep.write("postexport.json", {"rows": n, "exports": 24})


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in ("preexport", "postexport"):
        print("usage: check_smart_validation_v4.py {preexport|postexport}")
        return 2
    try:
        ok = preexport_stage() if argv[0] == "preexport" else postexport_stage()
        return 0 if ok else 1
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{argv[0]}_crash.json").write_text(json.dumps({"status": "FAIL", "trace": traceback.format_exc()}, indent=2))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
