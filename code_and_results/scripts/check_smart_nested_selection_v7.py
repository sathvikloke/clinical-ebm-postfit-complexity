#!/usr/bin/env python












from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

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
sys.path.insert(0, str(REPO / "src"))
ROOT = REPO / "artifacts/smart_nested_selection/v7"
CFG = json.loads((REPO / "configs/smart_nested_selection_v7.json").read_text())
ALPHAS = tuple(float(a) for a in CFG["alphas"])
PK = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
A_OF = dict(zip(PK, ALPHAS))
K_OF = dict(zip(ALPHAS, PK))
TIE = float(CFG["rules"]["tie_tolerance"])
EPS = 1e-15


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def adig(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p))))


def calib(a, b, p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    z = np.log(p) - np.log1p(-p)
    return expit(-(a * z + b)), z


def prof(z, I, a):
    return expit(np.asarray(z) + (a - 1.0) * np.asarray(I)) if a != 1.0 else expit(np.asarray(z))


def own_min(L):
    m = {a: float(np.mean(L[a])) for a in ALPHAS}
    mn = min(m.values())
    return min(a for a in ALPHAS if m[a] <= mn + TIE), m


def own_paired(L):
    ab, _ = own_min(L)
    el = []
    for a in ALPHAS:
        d = np.array(L[a]) - np.array(L[ab])
        if d.mean() <= d.std(ddof=1) / math.sqrt(3) + TIE:
            el.append(a)
    return max(el)


def own_abs(L):
    ab, m = own_min(L)
    thr = m[ab] + float(np.std(L[ab], ddof=1) / math.sqrt(3)) + TIE
    return max(a for a in ALPHAS if m[a] <= thr)


class Fail(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Fail(msg)



_DATA = {}


def data():


    if not _DATA:
        from ecg_smart_attenuation_v5.core import DevIntake
        d = CFG["data"]
        _DATA["intake"] = DevIntake({"data": {"derivation": d["derivation"], "derivation_sha256": d["sha256"],
                                              "feature_manifest": d["feature_manifest"],
                                              "feature_manifest_sha256": d["feature_manifest_sha256"],
                                              "rows": d["rows"], "events": d["events"], "features": 74}})
    return _DATA["intake"]


def registry():
    return {json.loads(x)["context"]: json.loads(x) for x in (ROOT / "intake/registry.jsonl").read_text().splitlines()}



def check_context(ctx, cdir: Path, inner_root: Path, deep=True) -> dict:

    it = data()
    ds = it.ds
    pid = ctx["context"]
    sets = it.parent_sets(pid)
    T, E = sets["rows"], sets["eval"]
    other = np.array([], dtype=np.int64)
    if ctx["lane"] == "half":
        p = pid.split("/")
        other = np.sort(it.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other)
    meta = rd(cdir / "nested_memberships.json")
    need(sha(cdir / "nested_memberships.parquet") == meta["table_sha256"], "membership table hash")
    tab = pd.read_parquet(cdir / "nested_memberships.parquet").sort_values("row_index", kind="mergesort")
    r = tab.row_index.to_numpy()
    need(len(np.unique(r)) == len(r), "duplicate row in membership table")
    need(np.array_equal(r, T), "membership table rows differ from context training rows")
    need(not (set(r.tolist()) & set(E.tolist())) and not (set(r.tolist()) & set(other.tolist())),
         "membership rows overlap outer/opposite half")
    from ecg_smart_interactions.core import derive_seed
    from ecg_smart_interactions.data import grouped_folds
    fz = rd(cdir / "selector_freeze.json")
    need(fz["context"] == pid and fz["outer_payloads_opened"] is False and fz["outer_labels_read"] is False,
         "freeze identity/flags")
    banned = {"outer", "eval_bce", "auroc", "pauc", "hindsight"}
    need(not any(b in json.dumps(fz["selectors"]).lower() for b in banned), "forbidden field in selector records")
    orig = pd.read_parquet(REPO / ctx["component_path"])
    need(sha(REPO / ctx["component_path"]) == ctx["component_sha256"], "original component source hash")
    grids = {"RAW_BCE": {a: [None] * 3 for a in ALPHAS}, "LEGACY_CAL": {a: [None] * 3 for a in ALPHAS},
             "NEST_CAL": {a: [None] * 3 for a in ALPHAS}}
    v6fz = rd(REPO / ctx["scoring_freeze_path"])
    need(sha(REPO / ctx["scoring_freeze_path"]) == ctx["scoring_freeze_sha256"], "v6 scoring freeze hash")
    sigdir = cdir / "nested_sigmoids"
    amend = ROOT / "freezes/F0_AMENDMENT_A1.json"
    blocked = {}
    if amend.exists() and rd(amend)["context"] == pid:
        bid = rd(amend)["blocked_identity"]
        blocked = {int(bid.split("/")[-2][1:]): [int(bid.split("/")[-1][1:])]}
    max_grad = 0.0
    nsig = 0
    for j in range(3):
        cal_tr, cal_va = sets["cal"][j]
        V = r[tab.cal_fold.to_numpy() == j]
        D = r[tab.cal_fold.to_numpy() != j]
        need(np.array_equal(np.sort(V), np.sort(cal_va)) and np.array_equal(np.sort(D), np.sort(cal_tr)),
             f"c{j}: held fold differs from original calibration fold")
        col = tab[f"inner_j{j}"].to_numpy()
        need(set(col[tab.cal_fold.to_numpy() == j].tolist()) == {-1}, f"c{j}: held row assigned an inner fold")
        need(set(col[tab.cal_fold.to_numpy() != j].tolist()) <= {0, 1, 2}, f"c{j}: invalid inner fold label")
        s = derive_seed(ctx["repeat"], D, "final_calibration_assignment", 0)
        need(s == meta["seeds"][j], f"c{j}: split seed differs from the specified derivation")
        ref = grouped_folds(ds, D, 3, s)
        pieces = []
        for k in range(3):
            W = r[col == k]
            A = np.setdiff1d(D, W)
            need(len(W) > 0, f"c{j} w{k}: missing inner fold")
            need(np.array_equal(np.sort(ref[k][1]), np.sort(W)), f"c{j} w{k}: inner fold not reproducible")
            forb = set(W.tolist()) | set(V.tolist()) | set(E.tolist()) | set(other.tolist())
            need(not (set(A.tolist()) & forb), f"c{j} w{k}: inner fit rows include forbidden rows")
            gA = set(ds.groups_of(A).tolist())
            need(not (gA & set(ds.groups_of(W).tolist())) and not (gA & set(ds.groups_of(V).tolist())),
                 f"c{j} w{k}: exact-vector group crosses the nesting boundary")
            ip = inner_root / pid / f"c{j}" / f"w{k}"
            if k in blocked.get(j, []):
                need(not (ip / "completion.json").exists(), f"c{j} w{k}: blocked identity has a completion")
                fl = rd(ip / "attempt_001/failure.json")
                need("single-class internal bag" in fl["error"] and fl["fit_started"] is False,
                     f"c{j} w{k}: blocked identity lacks its deterministic failure record")
                ys = ds.labels(A)
                from sklearn.model_selection import StratifiedGroupKFold
                from ecg_smart_capacity_v3 import science as _S3
                zero = []
                for b in range(4):
                    cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=_S3.seed(ctx["repeat"], A, "bag", b))
                    _, va = next(cv.split(np.zeros(len(ys)), ys, ds.groups_of(A)))
                    zero.append(int(ys[va].sum()) == 0)
                need(any(zero), f"c{j} w{k}: claimed single-class bag not reproduced")
                continue
            comp = rd(ip / "completion.json")
            for fn, h in comp["files"].items():
                need(sha(ip / comp["attempt"] / fn) == h, f"c{j} w{k}: inner payload hash {fn}")
            need(comp["identity"]["fit_rows"] == adig(A) and comp["identity"]["held_rows"] == adig(W),
                 f"c{j} w{k}: inner identity rows")
            tr = rd(ip / comp["attempt"] / "fit_trace.json")
            need(tr["rows_digest"] == adig(A) and tr["n"] == len(A), f"c{j} w{k}: fitted rows differ from A")
            need(tr["native_bags"] == 4 and len(tr["bag_seeds"]) == 4, f"c{j} w{k}: bag count")
            ck = rd(ip / comp["attempt"] / "check.json")
            need(ck["pass"] and ck["guards"]["weight_membership"]["bin_weight_total"] == float(len(A)),
                 f"c{j} w{k}: bin-weight total differs from |A|")
            if deep:
                import joblib
                m = joblib.load(ip / comp["attempt"] / "model.joblib")
                need(sorted({float(np.asarray(w).sum()) for w in m.bin_weights_}) == [float(len(A))],
                     f"c{j} w{k}: model bin weights not fitted on |A| rows")
            cp = pd.read_parquet(ip / comp["attempt"] / "components.parquet")
            need(np.array_equal(cp.row_index.to_numpy(), W), f"c{j} w{k}: components rows differ from W")
            pieces.append(cp)
        yD, yV = ds.labels(np.sort(D)), ds.labels(np.sort(V))
        held = orig[orig.cal_fold == j].sort_values("row_index", kind="mergesort")
        need(np.array_equal(held.row_index.to_numpy(), np.sort(V)), f"c{j}: original M_j rows differ from V")
        for pk in PK:
            a = A_OF[pk]
            rawV = prof(held.z_base.to_numpy(), held.I_raw.to_numpy(), a)
            grids["RAW_BCE"][a][j] = loss(yV, rawV)
            lv = float(v6fz["profiles"][pk]["meta_fold_bce"][j])
            mc = v6fz["profiles"][pk]["sigmoids"][f"meta{j}"]["calibrator"]
            pl, _ = calib(mc["a_"], mc["b_"], rawV)
            need(abs(loss(yV, pl) - lv) <= 1e-15, f"{pid} c{j} {pk}: legacy loss not reproduced from saved v6 calibrator")
            grids["LEGACY_CAL"][a][j] = lv
        if j in blocked:
            for pk in PK:
                need(not (sigdir / (f"{pid}/nest/c{j}/{pk}".replace("/", "__") + ".json")).exists(),
                     f"c{j}: sigmoid exists for a blocked fold")
            continue
        oof = pd.concat(pieces).sort_values("row_index", kind="mergesort")
        need(np.array_equal(oof.row_index.to_numpy(), np.sort(D)), f"c{j}: nested OOF does not cover D once")
        for pk in PK:
            a = A_OF[pk]
            key = f"{pid}/nest/c{j}/{pk}"
            sp = sigdir / (key.replace("/", "__") + ".json")
            sr = rd(sp)
            nsig += 1
            rawD = prof(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), a)
            need(sr["identity"]["input_digest"] == adig(rawD), f"{key}: sigmoid input digest")
            need(sr["identity"]["fit_rows"] == adig(np.sort(D)) and sr["identity"]["held_rows"] == adig(np.sort(V)),
                 f"{key}: sigmoid fit/held rows")
            ca, cb = sr["calibrator"]["a_"], sr["calibrator"]["b_"]
            need(math.isfinite(ca) and math.isfinite(cb), f"{key}: nonfinite coefficients")

            n1 = yD.sum()
            n0 = len(yD) - n1
            tgt = np.where(yD > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
            pD, zD = calib(ca, cb, rawD)
            g = np.array([np.sum((tgt - pD) * zD), np.sum(tgt - pD)]) / len(yD)
            max_grad = max(max_grad, float(np.max(np.abs(g))))
            rawV = prof(held.z_base.to_numpy(), held.I_raw.to_numpy(), a)
            pV, _ = calib(ca, cb, rawV)
            grids["NEST_CAL"][a][j] = loss(yV, pV)

    lt = pd.read_csv(cdir / "training_control_losses.csv", float_precision="round_trip")
    need(len(lt) == 45 and not lt.duplicated(["grid", "alpha", "held_fold"]).any(), "loss table keys")
    worst = 0.0
    for _, row in lt.iterrows():
        v = grids[row.grid][float(row.alpha)][int(row.held_fold)]
        if v is None:
            need(row.grid == "NEST_CAL" and int(row.held_fold) in blocked and not math.isfinite(float(row.loss))
                 and row.get("status") == "BLOCKED" and
                 fz["grids"][row.grid][repr(float(row.alpha))][int(row.held_fold)] is None,
                 "unexplained missing loss cell")
            continue
        worst = max(worst, abs(v - float(row.loss)))
        need(abs(fz["grids"][row.grid][repr(float(row.alpha))][int(row.held_fold)] - float(row.loss)) == 0.0,
             "freeze grid differs from loss table")
    need(worst <= 1e-14, f"loss table differs from independent recomputation ({worst})")

    sel = {}
    for sid, rec in fz["selectors"].items():
        need(rec["grid"] == CFG["selectors"][sid]["grid"], f"{sid}: grid differs from configuration")
        need(rec["rule"] == {"minimum": "minimum", "paired_allowance": "paired_allowance",
                             "absolute_1se": "absolute_1se"}[CFG["selectors"][sid]["rule"]],
             f"{sid}: rule differs from configuration")
        g = rec["grid"]
        L = {a: grids[g][a] for a in ALPHAS}
        if any(v is None for a in ALPHAS for v in L[a]):
            need(rec["status"] == "BLOCKED" and rec["selected_alpha"] is None and blocked, f"{sid}: incomplete grid "
                 "must yield a BLOCKED record")
            continue
        need(rec["status"] != "BLOCKED", f"{sid}: BLOCKED although its grid is complete")
        rule = {"minimum": lambda L: own_min(L)[0], "paired_allowance": own_paired, "absolute_1se": own_abs}[rec["rule"]]
        mine = rule(L)
        need(mine == rec["selected_alpha"], f"{sid}: selected alpha {rec['selected_alpha']} != independent {mine}")
        need(rec["selected_profile"] == K_OF[mine], f"{sid}: selected profile key")
        sel[sid] = mine
    need(sorted(fz["selectors"]) == sorted(["RAW_BCE_MIN", "LEGACY_CAL_MIN", "LEGACY_CAL_ABS1SE",
                                            "LEGACY_CAL_PAIRED", "NEST_CAL_MIN", "NEST_CAL_PAIRED"]), "selector set")
    need(set(fz["selectors"]) - set(sel) == ({"NEST_CAL_MIN", "NEST_CAL_PAIRED"} if blocked else set()),
         "blocked selector set")
    need(sel["LEGACY_CAL_MIN"] == float(v6fz["selector"]["RAW_ADAPT_alpha"]), "LEGACY_CAL_MIN != v6 RAW_ADAPT")
    need(sel["LEGACY_CAL_ABS1SE"] == float(v6fz["selector"]["RAW_1SE_BASELINE_alpha"]),
         "LEGACY_CAL_ABS1SE != v6 RAW_1SE_BASELINE")

    refs = rd(cdir / "references.json")
    need(refs["selector_freeze_sha256"] == sha(cdir / "selector_freeze.json"), "references not bound to freeze")
    need(sha(REPO / ctx["profile_predictions_path"]) == ctx["profile_predictions_sha256"], "v6 prediction hash")
    pp = pd.read_parquet(REPO / ctx["profile_predictions_path"])
    prof_dig = {}
    for pk in PK:
        s = pp[pp.profile_key == pk]
        cut = v6fz["profiles"][pk]["cutoff_repr"]
        d = {"row_order_digest": adig(s.row_index.to_numpy()), "raw_digest": adig(s.raw.to_numpy()),
             "calibrated_digest": adig(s.calibrated.to_numpy()), "policy_digest": adig(s.policy_positive.to_numpy()),
             "cutoff_repr": cut}
        need(d["row_order_digest"] == ctx["eval_rows_digest"], f"{pk}: row order")
        need(np.array_equal(s.policy_positive.to_numpy(), s.calibrated.to_numpy() >= float(cut)), f"{pk}: policy")
        for k2, v2 in d.items():
            need(refs["profiles"][pk][k2] == v2, f"{pk}: profile reference {k2}")
        prof_dig[pk] = d
    want = {**{sid: K_OF[a] for sid, a in sel.items()}, "GLOBAL": "COMMON/alpha_1p0"}
    for arm, pk in want.items():
        ar = refs["arms"][arm]
        need(ar["profile_key"] == pk, f"{arm}: arm references the wrong profile")
        for k2, v2 in prof_dig[pk].items():
            need(ar[k2] == v2, f"{arm}: alias {k2} differs from selected source")
    for arm in ("ADD_F", "HGB4_F"):
        c = ctx["controls"][arm]
        ar = refs["arms"][arm]
        need(ar["source_sha256"] == c["predictions_sha256"] == sha(REPO / c["predictions_path"]),
             f"{arm}: control alias hash")
    need(len(refs["arms"]) == 9 - (2 if blocked else 0) and len(refs["profiles"]) == 5, "reference counts")
    return {"context": pid, "nested_sigmoids": nsig, "blocked": {str(k): v for k, v in blocked.items()}, "selected": sel, "max_platt_gradient": max_grad,
            "loss_recompute_max_abs": worst}



def cmd_full():
    t0 = time.time()
    reg = registry()
    out = {"utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "contexts": {}, "failures": []}
    for pid, ctx in reg.items():
        try:
            out["contexts"][pid] = check_context(ctx, ROOT / "private/contexts" / pid, ROOT / "private/inner")
        except Exception as exc:  # noqa: BLE001
            out["failures"].append({"context": pid, "error": repr(exc)[:500]})

    inner = list((ROOT / "private/inner").glob("**/completion.json"))
    sig = list((ROOT / "private/contexts").glob("**/nested_sigmoids/*.json"))
    cnt = rd(ROOT / "ledger_counters.json")
    ev = [json.loads(x) for x in (ROOT / "fit_events.jsonl").read_text().splitlines() if x.strip()]
    comp = {k: sum(e["event"] == "complete" and e["kind"] == k for e in ev) for k in ("ebm", "sigmoid")}
    fail = {k: sum(e["event"] == "failed" and e["kind"] == k for e in ev) for k in ("ebm", "sigmoid")}
    lt = pd.concat([pd.read_csv(ROOT / "private/contexts" / p / "training_control_losses.csv", float_precision="round_trip") for p in reg])
    out["counts"] = {"contexts_checked": len(out["contexts"]), "inner_completions": len(inner),
                     "sigmoid_receipts": len(sig), "ledger_started": {k: v["started"] for k, v in cnt.items()},
                     "ledger_completed": comp, "ledger_failed": fail, "loss_entries": int(len(lt)),
                     "loss_keys_unique": int(len(lt.drop_duplicates(["context", "grid", "alpha", "held_fold"]))),
                     "selector_records": 6 * len(out["contexts"]), "arm_cells": 9 * len(out["contexts"]),
                     "profiles": 5 * len(out["contexts"])}
    out["max_platt_gradient"] = max((c["max_platt_gradient"] for c in out["contexts"].values()), default=None)

    base = rd(ROOT / "intake/preservation_baseline.json")["files"]
    changed = [p for p, h in base.items() if sha(REPO / p) != h]
    out["protected_inputs"] = {"n": len(base), "changed": changed,
                               "v6_F2": sha(REPO / "artifacts/smart_recipe_shrinkage/v6/freezes/F2.json")}
    nb = sum(1 for c in out["contexts"].values() if c["blocked"])
    out["counts"]["loss_entries_finite"] = int(np.isfinite(lt.loss.to_numpy(dtype=float)).sum())
    out["counts"]["blocked_contexts"] = nb
    exp = {"contexts_checked": 45, "inner_completions": 405 - nb, "sigmoid_receipts": 675 - 5 * nb,
           "loss_entries": 2025, "loss_keys_unique": 2025, "loss_entries_finite": 2025 - 5 * nb,
           "selector_records": 270, "arm_cells": 405, "profiles": 225}
    out["expected_counts"] = exp
    out["expected_counts_ok"] = all(out["counts"][k] == v for k, v in exp.items()) and \
        out["counts"]["ledger_completed"] == {"ebm": 405 - nb, "sigmoid": 675 - 5 * nb} and \
        out["counts"]["ledger_started"] == {"ebm": 405 - nb, "sigmoid": 675 - 5 * nb}
    out["pass"] = bool(not out["failures"] and out["expected_counts_ok"] and not changed and
                       out["protected_inputs"]["v6_F2"] == CFG["source"]["F2_sha256"])
    out["seconds"] = time.time() - t0
    out["checker_sha256"] = sha(__file__)
    out["outer_labels_read"] = False
    out["models_refit"] = 0
    p = ROOT / "independent_check"
    p.mkdir(exist_ok=True)
    (p / "full_check.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print(json.dumps({k: out[k] for k in ("counts", "pass", "seconds", "max_platt_gradient")}, default=float))
    print("failures:", out["failures"][:5])
    return 0 if out["pass"] else 1



def cmd_corruption():

    reg = registry()
    pid = "full/r2027/f1"
    ctx = reg[pid]
    src_c, src_i = ROOT / "private/contexts" / pid, ROOT / "private/inner" / pid
    results = []

    def fresh():
        d = Path(tempfile.mkdtemp(prefix="v7corrupt_"))
        shutil.copytree(src_c, d / "ctx")
        shutil.copytree(src_i, d / "inner" / pid)
        return d, d / "ctx", d / "inner"

    def mut_json(p, fn):
        o = rd(p)
        fn(o)
        p.write_text(json.dumps(o))

    def fx_source_hash(c, cd, ir):
        c["component_sha256"] = "0" * 64

    def fx_missing_inner(c, cd, ir):
        t = pd.read_parquet(cd / "nested_memberships.parquet")
        t.loc[t.inner_j0 == 2, "inner_j0"] = 1
        t.to_parquet(cd / "nested_memberships.parquet", index=False)
        mut_json(cd / "nested_memberships.json", lambda o: o.update(table_sha256=sha(cd / "nested_memberships.parquet")))

    def fx_duplicate_row(c, cd, ir):
        t = pd.read_parquet(cd / "nested_memberships.parquet")
        t = pd.concat([t, t.iloc[:1]])
        t.to_parquet(cd / "nested_memberships.parquet", index=False)
        mut_json(cd / "nested_memberships.json", lambda o: o.update(table_sha256=sha(cd / "nested_memberships.parquet")))

    def fx_heldj_ancestor(c, cd, ir):

        t = pd.read_parquet(cd / "nested_memberships.parquet")
        i = t.index[t.cal_fold == 0][0]
        t.loc[i, "cal_fold"] = 1
        t.loc[i, "inner_j0"] = 0
        t.to_parquet(cd / "nested_memberships.parquet", index=False)
        mut_json(cd / "nested_memberships.json", lambda o: o.update(table_sha256=sha(cd / "nested_memberships.parquet")))

    def fx_wrong_fold(c, cd, ir):
        t = pd.read_parquet(cd / "nested_memberships.parquet")
        a = t.index[t.inner_j1 == 0][0]
        b = t.index[t.inner_j1 == 1][0]
        t.loc[a, "inner_j1"], t.loc[b, "inner_j1"] = 1, 0
        t.to_parquet(cd / "nested_memberships.parquet", index=False)
        mut_json(cd / "nested_memberships.json", lambda o: o.update(table_sha256=sha(cd / "nested_memberships.parquet")))

    def fx_wrong_selector_profile(c, cd, ir):
        def f(o):
            s = o["selectors"]["NEST_CAL_MIN"]
            s["selected_alpha"] = 0.0 if s["selected_alpha"] != 0.0 else 0.25
            s["selected_profile"] = K_OF[s["selected_alpha"]]
        mut_json(cd / "selector_freeze.json", f)

    def fx_tie_direction(c, cd, ir):
        def f(o):
            s = o["selectors"]["NEST_CAL_PAIRED"]
            alt = [a for a in ALPHAS if a != s["selected_alpha"]][0]
            s["selected_alpha"], s["selected_profile"] = alt, K_OF[alt]
        mut_json(cd / "selector_freeze.json", f)

    def fx_swapped_source(c, cd, ir):
        mut_json(cd / "selector_freeze.json", lambda o: o["selectors"]["NEST_CAL_MIN"].update(grid="LEGACY_CAL"))

    def fx_missing_alpha(c, cd, ir):
        t = pd.read_csv(cd / "training_control_losses.csv", float_precision="round_trip")
        t = t[~((t.grid == "NEST_CAL") & (t.alpha == 0.5) & (t.held_fold == 2))]
        t.to_csv(cd / "training_control_losses.csv", index=False)

    def fx_duplicate_alpha(c, cd, ir):
        t = pd.read_csv(cd / "training_control_losses.csv", float_precision="round_trip")
        t = pd.concat([t, t.iloc[[3]]])
        t.to_csv(cd / "training_control_losses.csv", index=False)

    def fx_changed_threshold(c, cd, ir):
        mut_json(cd / "references.json", lambda o: o["arms"]["GLOBAL"].update(cutoff_repr="0.5"))

    def fx_mismatched_alias(c, cd, ir):
        def f(o):
            o["arms"]["NEST_CAL_MIN"]["calibrated_digest"] = o["profiles"]["RAW/alpha_0p0"]["raw_digest"]
        mut_json(cd / "references.json", f)

    def fx_altered_loss(c, cd, ir):
        t = pd.read_csv(cd / "training_control_losses.csv", float_precision="round_trip")
        t.loc[t.grid == "NEST_CAL", "loss"] += 1e-6
        t.to_csv(cd / "training_control_losses.csv", index=False)

    def fx_inner_payload(c, cd, ir):
        comp = rd(ir / pid / "c2/w1/completion.json")
        p = ir / pid / "c2/w1" / comp["attempt"] / "components.parquet"
        df = pd.read_parquet(p)
        df.loc[0, "z_base"] += 0.1
        df.to_parquet(p, index=False)

    fixtures = {"altered_source_hash": fx_source_hash, "missing_inner_fold": fx_missing_inner,
                "duplicate_row": fx_duplicate_row, "held_j_ancestor_contamination": fx_heldj_ancestor,
                "wrong_inner_fold": fx_wrong_fold, "wrong_selector_profile": fx_wrong_selector_profile,
                "incorrect_tie_direction": fx_tie_direction, "swapped_selector_source": fx_swapped_source,
                "missing_alpha_cell": fx_missing_alpha, "duplicate_alpha_cell": fx_duplicate_alpha,
                "changed_final_threshold": fx_changed_threshold, "mismatched_alias": fx_mismatched_alias,
                "altered_training_loss": fx_altered_loss, "altered_inner_payload": fx_inner_payload}
    d, cd, ir = fresh()
    try:
        check_context(dict(ctx), cd, ir, deep=False)
        clean = "pass"
    except Exception as exc:  # noqa: BLE001
        clean = f"UNEXPECTED FAIL {exc!r}"
    shutil.rmtree(d)
    for name, fn in fixtures.items():
        d, cd, ir = fresh()
        c = json.loads(json.dumps(ctx))
        try:
            fn(c, cd, ir)
            check_context(c, cd, ir, deep=False)
            results.append({"fixture": name, "rejected": False, "reason": None})
        except Exception as exc:  # noqa: BLE001
            results.append({"fixture": name, "rejected": True, "reason": repr(exc)[:300]})
        finally:
            shutil.rmtree(d)
    out = {"context": pid, "clean_copy": clean, "fixtures": results,
           "all_rejected": all(r["rejected"] for r in results), "checker_sha256": sha(__file__),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (ROOT / "independent_check").mkdir(exist_ok=True)
    (ROOT / "independent_check/corruption.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"clean": clean, "all_rejected": out["all_rejected"],
                      "not_rejected": [r["fixture"] for r in results if not r["rejected"]]}))
    return 0 if out["all_rejected"] and clean == "pass" else 1


if __name__ == "__main__":
    sys.exit({"full": cmd_full, "corruption": cmd_corruption}[sys.argv[1]]())
