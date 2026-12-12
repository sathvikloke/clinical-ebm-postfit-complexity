






from __future__ import annotations

import json
import time
import traceback
import uuid
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_attenuation_v5.fitting import Ledger, sigmoid_fit
from ecg_smart_interactions.estimators import apply_sigmoid
from ecg_smart_nested_v7 import selectors as SEL
from ecg_smart_nested_v7_a2 import bags as B
from ecg_smart_recipe_v6.pipeline import profile_raw, raw_components
from ecg_smart_reciprocal.metrics import bce, design_threshold, metric_values

from . import common as C
from . import data as D



EBM_BASE = {"max_bins": 128, "max_interaction_bins": 16, "learning_rate": 0.015, "min_samples_leaf": 20,
            "outer_bags": 4, "inner_bags": 0, "validation_size": 0.15, "early_stopping_rounds": 100,
            "greedy_ratio": 10.0, "cyclic_progress": False, "smoothing_rounds": 75,
            "interaction_smoothing_rounds": 75, "missing": "separate", "n_jobs": 1, "objective": "log_loss",
            "max_rounds": 5000, "max_leaves": 2, "early_stopping_tolerance": 1e-05, "min_hessian": 0.0001,
            "reg_lambda": 1.0}
HGB_BASE = {"max_iter": 200, "learning_rate": 0.05, "early_stopping": False, "min_samples_leaf": 20,
            "class_weight": None, "max_bins": 255}
BAG_RULE = ("A2 support-aware bags (prospective v8 recipe): four bag seeds, 6-fold StratifiedGroupKFold per bag, "
            "first yielded fold whose fit and stop parts both contain both classes and share no group; block if none")



def make_ledger(registry: dict, session: str) -> Ledger:
    allow = {k: set(registry[k]) for k in ("ebm", "hgb", "sigmoid")}
    return Ledger(C.ROOT / "ledger", allow, dict(C.CAPS), C.MAX_ATTEMPTS, session, C.FIT_CUTOFF_EPOCH)


def counted_fit(ledger: Ledger, kind: str, identity: str, rel: dict, model, X, y, bags=None) -> dict:
    att = ledger.reserve(kind, identity, rel)
    t, c = time.perf_counter(), time.process_time()
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            if bags is None:
                model.fit(X, y)
            else:
                model.fit(X, y, bags=bags)
    except BaseException as exc:
        ledger.finish(att, False, {"error": type(exc).__name__, "message": str(exc)[:300],
                                   "wall": time.perf_counter() - t, "fit_started": True, "budget_consumed": 1})
        raise
    secs, cpu = time.perf_counter() - t, time.process_time() - c
    ledger.finish(att, True, {"wall": secs, "cpu": cpu, "n_warnings": len(ws)})
    return {"attempt_id": att["attempt_id"], "attempt_ordinal": att["ordinal"], "seconds": secs, "cpu_seconds": cpu,
            "warnings": sorted({str(w.message)[:160] for w in ws}), "n_warnings": len(ws)}



def bag_cache_path(lane_name, rows) -> Path:
    return C.ROOT / "intake" / lane_name / "private" / "bags" / f"{C.ids_digest(np.sort(np.asarray(rows)))}.npz"


def cached_bags(lane_name, rows, seeds, y, g):


    p = bag_cache_path(lane_name, rows)
    if p.exists():
        z = np.load(p, allow_pickle=False)
        if [int(v) for v in z["seeds"]] == [int(v) for v in seeds] and z["bags"].shape == (len(rows), 4):
            return z["bags"].astype(np.int8), json.loads(str(z["record"])), [int(v) for v in seeds]
    bags, rec = B.support_bags(y, g, seeds)
    return bags, rec, [int(v) for v in seeds]


def store_bags(lane_name, rows, seeds, bags, rec):
    p = bag_cache_path(lane_name, rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{__import__('os').getpid()}.tmp.npz")
    np.savez(tmp, seeds=np.asarray(seeds, np.int64), bags=bags.astype(np.int8),
             record=np.array(json.dumps(rec, default=C._default)))
    __import__("os").replace(tmp, p)
    return p



class PublicLane:


    def __init__(self, co: D.Cohort, mem: dict, f0: str):
        self.co, self.mem, self.f0 = co, mem, f0
        self.name = co.name
        self.ctx = mem["ctx"]
        self.repeat = int(self.ctx.split("/r")[1].split("/")[0])
        self.P = mem["P"]
        self.forbidden = np.concatenate([mem["E"], mem["other"]]).astype(np.int64)
        self.nominal = co.nominal_mask
        self.features = list(co.features)

    def labels(self, rows):
        return self.co.labels(rows)

    def groups_of(self, rows):
        return self.co.groups_of(rows)

    def seed(self, purpose, slot, rows):
        return C.public_seed(self.name, self.co.source_sha256, self.repeat, purpose, slot, self.co.keys_of(rows))

    def prep_fit(self, rows):
        enc = D.fit_encoder(self.co, rows)
        return enc, self.apply(enc, rows)

    def apply(self, enc, rows):
        return D.transform(enc, self.co.xnum[rows], self.co.xcat[rows])

    def apply_view(self, enc, view: D.PredictorView):
        D.require_view(view)
        return D.transform(enc, view.xnum, view.xcat)

    def bags(self, rows):
        seeds = [self.seed("ebm_bag", b, rows)[0] for b in range(4)]
        return cached_bags(self.name, rows, seeds, self.labels(rows), self.groups_of(rows))

    def build_ebm(self, k, rows):
        s, sd = self.seed("ebm_learner", 0, rows)
        from interpret.glassbox import ExplainableBoostingClassifier
        ft = ["nominal" if m else "continuous" for m in self.nominal]
        params = {**EBM_BASE, "feature_types": ft, "interactions": int(k), "random_state": int(s)}
        return ExplainableBoostingClassifier(**params), params, s

    def build_hgb(self, cand: int, rows):
        s, sd = self.seed("hgb_learner", cand, rows)
        from sklearn.ensemble import HistGradientBoostingClassifier
        params = {**HGB_BASE, **C.HGB_GRID[cand], "categorical_features": [bool(b) for b in self.nominal],
                  "random_state": int(s)}
        return HistGradientBoostingClassifier(**params), params, s



def ctx_dir(lane_name: str, ctx: str) -> Path:
    return C.ROOT / "private" / lane_name / "contexts" / ctx.split("/", 1)[1]


def accepted(path: Path, ident_digest: str):
    p = path / "completion.json"
    if not p.exists():
        return None
    comp = C.read(p)
    if comp["identity_digest"] != ident_digest:
        raise C.IntegrityError(f"resume identity mismatch at {path}")
    for name, h in comp["files"].items():
        if C.filehash(path / comp["attempt"] / name) != h:
            raise C.IntegrityError(f"accepted payload changed: {path}/{name}")
    return comp


def publish(path: Path, attempt: str, ident: dict, extra: dict):
    files = {p.name: C.filehash(p) for p in sorted((path / attempt).iterdir()) if p.is_file()}
    C.write(path / "completion.json", {"identity_digest": C.digest(ident), "identity": ident, "attempt": attempt,
                                       "files": files, "utc": C.utc(), **extra})


def struct_check(model, n_feat, k):
    terms = [tuple(int(v) for v in t) for t in model.term_features_]
    mains = sorted(t for t in terms if len(t) == 1)
    pairs = [tuple(sorted(t)) for t in terms if len(t) == 2]
    if mains != [(i,) for i in range(n_feat)] or any(len(t) > 2 for t in terms):
        raise C.IntegrityError("EBM main/higher-order term inventory differs")
    if len(set(pairs)) != len(pairs) or len(pairs) != k:
        raise C.IntegrityError(f"EBM has {len(pairs)} unique pairs, requested {k}")
    totals = sorted({float(np.asarray(w).sum()) for w in model.bin_weights_})
    return {"n_pairs": len(pairs), "pairs": [list(p) for p in pairs], "bin_weight_totals": totals}



def ebm_identity(lane, role, k, fit_rows, held_rows, bags_digest, seed, params) -> dict:
    co = getattr(lane, "co", None)
    return {"study": C.STUDY, "lane": lane.name, "ctx": lane.ctx, "role": role, "k": int(k), "f0": lane.f0,
            "fit_rows": C.ids_digest(np.asarray(fit_rows)), "held_rows": C.ids_digest(np.asarray(held_rows)),
            "fit_keys": C.digest(sorted(co.keys_of(fit_rows))) if co is not None else None,
            "bags": bags_digest, "seed": int(seed),
            "params": C.digest({kk: (vv if kk != "categorical_features" else list(vv)) for kk, vv in params.items()
                                if kk != "random_state"})}


def run_ebm(lane, ledger, role, k, fit_rows, held_rows, store: Path, kind_tag: str) -> dict:

    path = store / "fits" / role.replace("/", "__")
    fit_rows = np.sort(np.asarray(fit_rows, np.int64))
    held_rows = np.sort(np.asarray(held_rows, np.int64))
    if set(fit_rows.tolist()) & set(lane.forbidden.tolist()):
        raise C.IntegrityError(f"{role}: fit rows include forbidden rows")
    y = lane.labels(fit_rows)
    if y.min() == y.max():
        raise C.BlockedIdentity(f"{role}: single-class fitting subset")
    bags, bag_rec, bag_seeds = lane.bags(fit_rows)
    model, params, seed = lane.build_ebm(k, fit_rows)
    ident = ebm_identity(lane, role, k, fit_rows, held_rows, C.float_digest(bags), seed, params)
    comp = accepted(path, C.digest(ident))
    if comp is not None:
        return load_ebm(path, comp)
    attempt = f"attempt_{len(list(path.glob('attempt_*'))) + 1}" if path.exists() else "attempt_1"
    (path / attempt).mkdir(parents=True, exist_ok=True)
    tp = time.perf_counter()
    enc, X = lane.prep_fit(fit_rows)
    prep_s = time.perf_counter() - tp
    identity = f"{lane.ctx}/{role}"
    rec = counted_fit(ledger, "ebm", identity, {"lane": lane.name, "ctx": lane.ctx, "role": role}, model, X, y, bags)
    struct = struct_check(model, X.shape[1], k)
    if struct["bin_weight_totals"] != [float(len(fit_rows))]:
        raise C.IntegrityError(f"{role}: bin weight totals {struct['bin_weight_totals'][:3]} != fit rows")
    Xh = lane.apply(enc, held_rows) if len(held_rows) else None
    comps = raw_components(model, Xh) if Xh is not None else None
    joblib.dump(model, path / attempt / "model.joblib")
    if enc is not None:
        C.write(path / attempt / "encoder.json", enc)
    held = pd.DataFrame({"row": held_rows, "z_base": comps["z_base"] if comps else np.zeros(0),
                         "I_raw": comps["I_raw"] if comps else np.zeros(0)})
    C.atomic_parquet(held, path / attempt / "held.parquet")
    trace = {"identity": ident, "ledger_identity": identity, **rec, "prep_seconds": prep_s,
             "n_fit": int(len(fit_rows)), "events": int(y.sum()), "n_held": int(len(held_rows)),
             "bag_rule": BAG_RULE, "bag_seeds": bag_seeds, "bag_chosen": [r["chosen_index"] for r in bag_rec],
             "bag_candidates": bag_rec, "bags_digest": C.float_digest(bags), "learner_seed": int(seed),
             "encoder_digest": enc["digest"] if enc is not None else None,
             "matrix_digest": C.matrix_digest(X, lane.nominal, lane.features,
                                              enc["digest"] if enc is not None else None),
             "struct": struct, "score_reconstruction_max_abs": comps["score_reconstruction_max_abs"] if comps else None,
             "alpha_one_probability_max_abs": comps["alpha_one_probability_max_abs"] if comps else None,
             "maxrss_mb": C.maxrss_mb(), "kind_tag": kind_tag, "utc": C.utc(),
             "params_resolved": {kk: (list(vv) if isinstance(vv, (list, tuple)) else vv) for kk, vv in params.items()}}
    C.write(path / attempt / "trace.json", trace)
    publish(path, attempt, ident, {"seconds": rec["seconds"]})
    return load_ebm(path, C.read(path / "completion.json"))


def load_ebm(path: Path, comp: dict) -> dict:
    a = path / comp["attempt"]
    held = pd.read_parquet(a / "held.parquet")
    enc = C.read(a / "encoder.json") if (a / "encoder.json").exists() else None
    return {"path": path, "attempt": comp["attempt"], "held": held, "encoder": enc,
            "model_sha256": comp["files"]["model.joblib"], "trace": C.read(a / "trace.json")}



def run_hgb(lane, ledger, role, cand, fit_rows, held_rows, store: Path) -> dict:
    path = store / "fits" / role.replace("/", "__")
    fit_rows = np.sort(np.asarray(fit_rows, np.int64))
    held_rows = np.sort(np.asarray(held_rows, np.int64))
    if set(fit_rows.tolist()) & set(lane.forbidden.tolist()):
        raise C.IntegrityError(f"{role}: fit rows include forbidden rows")
    y = lane.labels(fit_rows)
    if y.min() == y.max():
        raise C.BlockedIdentity(f"{role}: single-class fitting subset")
    model, params, seed = lane.build_hgb(cand, fit_rows)
    ident = {"study": C.STUDY, "lane": lane.name, "ctx": lane.ctx, "role": role, "cand": int(cand), "f0": lane.f0,
             "fit_rows": C.ids_digest(fit_rows), "held_rows": C.ids_digest(held_rows),
             "fit_keys": C.digest(sorted(lane.co.keys_of(fit_rows))), "seed": int(seed),
             "params": C.digest({k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()
                                 if k != "random_state"})}
    comp = accepted(path, C.digest(ident))
    if comp is not None:
        return load_hgb(path, comp)
    attempt = f"attempt_{len(list(path.glob('attempt_*'))) + 1}" if path.exists() else "attempt_1"
    (path / attempt).mkdir(parents=True, exist_ok=True)
    enc, X = lane.prep_fit(fit_rows)
    identity = f"{lane.ctx}/{role}"
    rec = counted_fit(ledger, "hgb", identity, {"lane": lane.name, "ctx": lane.ctx, "role": role}, model, X, y)
    if list(model.classes_) != [0, 1]:
        raise C.IntegrityError("HGB class order")
    if list(np.asarray(model.is_categorical_ if model.is_categorical_ is not None else np.zeros(X.shape[1], bool))) \
            != [bool(b) for b in lane.nominal]:
        raise C.IntegrityError("HGB learned categorical mask differs from the source passport")
    p = np.asarray(model.predict_proba(lane.apply(enc, held_rows))[:, 1], np.float64) if len(held_rows) else np.zeros(0)
    joblib.dump(model, path / attempt / "model.joblib")
    C.write(path / attempt / "encoder.json", enc)
    C.atomic_parquet(pd.DataFrame({"row": held_rows, "p": p}), path / attempt / "held.parquet")
    C.write(path / attempt / "trace.json", {"identity": ident, "ledger_identity": identity, **rec,
                                            "n_fit": int(len(fit_rows)), "events": int(y.sum()),
                                            "learner_seed": int(seed), "encoder_digest": enc["digest"],
                                            "matrix_digest": C.matrix_digest(X, lane.nominal, lane.co.features,
                                                                             enc["digest"]),
                                            "maxrss_mb": C.maxrss_mb(), "utc": C.utc(),
                                            "params_resolved": {k: (list(v) if isinstance(v, (list, tuple)) else v)
                                                                for k, v in params.items()}})
    publish(path, attempt, ident, {"seconds": rec["seconds"]})
    return load_hgb(path, C.read(path / "completion.json"))


def load_hgb(path, comp):
    a = path / comp["attempt"]
    return {"path": path, "attempt": comp["attempt"], "held": pd.read_parquet(a / "held.parquet"),
            "encoder": C.read(a / "encoder.json"), "model_sha256": comp["files"]["model.joblib"],
            "trace": C.read(a / "trace.json")}


def hgb_select(means: list, rule: str) -> dict:

    stages = ([("pauc", "max"), ("ap", "max"), ("bce", "min")] if rule == "HGB4"
              else [("bce", "min"), ("ap", "max"), ("pauc", "max")])
    alive = list(means)
    trail = []
    for m, how in stages:
        vals = [r[m] for r in alive]
        best = max(vals) if how == "max" else min(vals)
        alive = [r for r in alive if (r[m] >= best - C.TIE if how == "max" else r[m] <= best + C.TIE)]
        trail.append({"metric": m, "direction": how, "best": best, "survivors": [r["cand"] for r in alive]})
    sel = min(r["cand"] for r in alive)
    return {"rule": rule, "stages": trail, "selected_candidate": int(sel), "recipe": C.HGB_GRID[sel]}



def sig(ledger, store, key, raw, y, ident_extra):
    ident = {"key": key, **ident_extra, "raw": C.float_digest(raw), "y": C.digest([int(v) for v in y])}
    return sigmoid_fit(ledger, key, {"key": key}, np.asarray(raw, np.float64), np.asarray(y), store / "sigmoids",
                       ident)


def oof_table(results, rows_order) -> pd.DataFrame:
    df = pd.concat([r["held"] for r in results], ignore_index=True)
    if df.row.duplicated().any() or set(df.row.tolist()) != set(np.asarray(rows_order).tolist()):
        raise C.IntegrityError("OOF panel does not cover the rows exactly once")
    return df.set_index("row").loc[np.asarray(rows_order)].reset_index()


def grid_records(grid, L, src):
    return [{"grid": grid, "alpha": a, "held_fold": j, "loss": float(L[a][j]), "source_digest": src}
            for a in C.ALPHAS for j in range(3)]


def select_all(grids: dict, src: dict) -> dict:
    out = {}
    for s in C.SELECTORS:
        g = C.SELECTOR_GRID[s]
        L = SEL.grid_table(grid_records(g, grids[g], src[g]), g, src[g])
        out[s] = {**SEL.RULES[C.SELECTOR_RULE[s]](L), "grid": g, "grid_source_digest": src[g],
                  "selected_profile": C.KEY_OF_ALPHA[SEL.RULES[C.SELECTOR_RULE[s]](L)["selected_alpha"]]}
    return out



def main_menu(lane, ledger, store: Path, info: dict) -> dict:

    P = lane.P
    cal = lane.mem["cal"]
    yP = lane.labels(P)
    clones = [run_ebm(lane, ledger, f"ebm/main/clone/c{f['j']}", 50, f["D"], f["V"], store, "main_clone")
              for f in cal]
    nested = {f["j"]: [run_ebm(lane, ledger, f"ebm/main/nest/c{f['j']}/w{i['k']}", 50, i["A"], i["W"], store,
                               "main_nested") for i in f["inner"]] for f in cal}
    parent = run_ebm(lane, ledger, "ebm/main/parent", 50, P, np.array([], np.int64), store, "main_parent")
    oof = oof_table(clones, P)
    ypos = {int(r): i for i, r in enumerate(P)}
    grids = {g: {a: [None] * 3 for a in C.ALPHAS} for g in C.GRIDS}
    held_n = {}
    sig_rec = {}
    for f in cal:
        j, V, Dj = f["j"], f["V"], f["D"]
        iv = np.array([ypos[int(r)] for r in V])
        idd = np.array([ypos[int(r)] for r in Dj])
        nest = oof_table(nested[j], Dj)
        yV, yD = yP[iv], yP[idd]
        held_n[j] = {"rows": int(len(V)), "events": int(yV.sum())}
        for a, pk in zip(C.ALPHAS, C.PROFILE_KEYS):
            pV = profile_raw(oof.z_base.to_numpy()[iv], oof.I_raw.to_numpy()[iv], a)
            grids["RAW_BCE"][a][j] = bce(yV, pV)[0]
            pD = profile_raw(oof.z_base.to_numpy()[idd], oof.I_raw.to_numpy()[idd], a)
            s1 = sig(ledger, store, f"{lane.ctx}/sig/legacy/c{j}/{pk}", pD, yD, {"ctx": lane.ctx, "f0": lane.f0})
            grids["LEGACY_CAL"][a][j] = bce(yV, apply_sigmoid(s1["calibrator"], pV)[0])[0]
            pN = profile_raw(nest.z_base.to_numpy(), nest.I_raw.to_numpy(), a)
            s2 = sig(ledger, store, f"{lane.ctx}/sig/nest/c{j}/{pk}", pN, lane.labels(nest.row.to_numpy()),
                     {"ctx": lane.ctx, "f0": lane.f0})
            grids["NEST_CAL"][a][j] = bce(yV, apply_sigmoid(s2["calibrator"], pV)[0])[0]
            sig_rec[f"legacy/c{j}/{pk}"] = _sig_summary(s1)
            sig_rec[f"nest/c{j}/{pk}"] = _sig_summary(s2)
    finals, thresholds = {}, {}
    for a, pk in zip(C.ALPHAS, C.PROFILE_KEYS):
        pT = profile_raw(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), a)
        s3 = sig(ledger, store, f"{lane.ctx}/sig/final/{pk}", pT, yP, {"ctx": lane.ctx, "f0": lane.f0})
        finals[pk] = s3["calibrator"]
        sig_rec[f"final/{pk}"] = _sig_summary(s3)
        cT, _ = apply_sigmoid(s3["calibrator"], pT)
        cut, _, tinfo = design_threshold(yP, cT, 0.9)
        thresholds[pk] = {"cutoff": cut, "cutoff_repr": repr(cut), **tinfo}
    src = {g: C.digest({"grid": g, "ctx": lane.ctx, "oof": C.float_digest(oof[["z_base", "I_raw"]].to_numpy()),
                        "y": C.digest([int(v) for v in yP])}) for g in C.GRIDS}
    sels = select_all(grids, src)
    return {"clones": clones, "nested": nested, "parent": parent, "grids": grids, "grid_src": src,
            "held_support": held_n, "selectors": sels, "finals": finals, "thresholds": thresholds,
            "sigmoids": sig_rec, "oof_digest": C.float_digest(oof[["z_base", "I_raw"]].to_numpy())}


def _sig_summary(s):
    c = s["calibrator"]
    return {"a_": c["a_"], "b_": c["b_"], "effective_slope": c["effective_slope"],
            "orientation_flag": c["orientation_flag"], "degenerate_flag": c["degenerate_flag"],
            "oof_clipped": c["oof_clipped"], "n_warnings": len(s.get("warnings", []))}


def additive_and_hgb(lane, ledger, store: Path) -> dict:
    P = lane.P
    yP = lane.labels(P)
    cal = lane.mem["cal"]

    aclones = [run_ebm(lane, ledger, f"ebm/add/clone/c{f['j']}", 0, f["D"], f["V"], store, "add_clone") for f in cal]
    aparent = run_ebm(lane, ledger, "ebm/add/parent", 0, P, np.array([], np.int64), store, "add_parent")
    aoof = oof_table(aclones, P)
    praw = expit(aoof.z_base.to_numpy())
    sA = sig(ledger, store, f"{lane.ctx}/sig/add/final", praw, yP, {"ctx": lane.ctx, "f0": lane.f0})
    cA, _ = apply_sigmoid(sA["calibrator"], praw)
    cutA, _, tA = design_threshold(yP, cA, 0.9)

    rows = []
    tune_res = {}
    for c in range(4):
        for t, (tr, va) in enumerate(lane.mem["hgb"]):
            r = run_hgb(lane, ledger, f"hgb/tune/cand{c}/t{t}", c, tr, va, store)
            tune_res[(c, t)] = r
            m = metric_values(lane.labels(r["held"].row.to_numpy()), r["held"].p.to_numpy())
            rows.append({"cand": c, "fold": t, "pauc": m["pauc"], "ap": m["ap"], "bce": m["bce"],
                         "held_rows": m["n"], "held_events": m["events"]})
    tab = pd.DataFrame(rows)
    means = [{"cand": c, "pauc": float(g.pauc.mean()), "ap": float(g.ap.mean()), "bce": float(g.bce.mean())}
             for c, g in tab.groupby("cand")]
    h4, hb = hgb_select(means, "HGB4"), hgb_select(means, "HGB4_BCE")
    distinct = sorted({h4["selected_candidate"], hb["selected_candidate"]})
    hfinal = {}
    for c in distinct:
        hc = [run_hgb(lane, ledger, f"hgb/cand{c}/clone/c{f['j']}", c, f["D"], f["V"], store) for f in cal]
        hp = run_hgb(lane, ledger, f"hgb/cand{c}/parent", c, P, np.array([], np.int64), store)
        hoof = oof_table(hc, P)
        s = sig(ledger, store, f"{lane.ctx}/sig/hgb/cand{c}/final", hoof.p.to_numpy(), yP,
                {"ctx": lane.ctx, "f0": lane.f0})
        cH, _ = apply_sigmoid(s["calibrator"], hoof.p.to_numpy())
        cut, _, tinfo = design_threshold(yP, cH, 0.9)
        hfinal[c] = {"clones": hc, "parent": hp, "final": s["calibrator"], "sig": _sig_summary(s),
                     "threshold": {"cutoff": cut, "cutoff_repr": repr(cut), **tinfo}}
    return {"add": {"clones": aclones, "parent": aparent, "final": sA["calibrator"], "sig": _sig_summary(sA),
                    "threshold": {"cutoff": cutA, "cutoff_repr": repr(cutA), **tA}},
            "hgb_tuning": tab.to_dict("records"), "hgb_means": means, "HGB4": h4, "HGB4_BCE": hb,
            "hgb_distinct": distinct, "hgb_same": len(distinct) == 1, "hgb_final": hfinal}



def run_public_context(name: str, ctx: str, f0: str, registry: dict, session: str) -> dict:
    t0 = time.time()
    co, tab = load_public(name)
    mem = D.memberships(tab, ctx)
    lane = PublicLane(co, mem, f0)
    store = ctx_dir(name, ctx)
    if (store / "context_completion.json").exists():
        return {"ctx": ctx, "status": "already_complete"}
    store.mkdir(parents=True, exist_ok=True)
    ledger = make_ledger(registry, session)
    try:
        main = main_menu(lane, ledger, store, {})
        ah = additive_and_hgb(lane, ledger, store)
        fz = context_freeze(lane, store, main, ah)
        out = score_public(lane, store, main, ah, fz)
        C.write(store / "context_completion.json", {"ctx": ctx, "status": "complete", "freeze_sha256": fz["sha"],
                                                    "arm_refs_sha256": out["arm_refs_sha256"],
                                                    "seconds": time.time() - t0, "maxrss_mb": C.maxrss_mb(),
                                                    "utc": C.utc()})
        return {"ctx": ctx, "status": "complete", "seconds": time.time() - t0}
    except BaseException as exc:
        C.write(store / f"failure_{uuid.uuid4().hex[:8]}.json",
                {"ctx": ctx, "error": type(exc).__name__, "message": str(exc)[:2000],
                 "traceback": traceback.format_exc()[-4000:], "utc": C.utc(),
                 "class": "support_block" if isinstance(exc, (C.BlockedIdentity, B.BagSupportBlocked)) else
                 ("budget" if type(exc).__name__ == "BudgetExceeded" else "technical")})
        return {"ctx": ctx, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


_CACHE = {}


def load_public(name):
    if name not in _CACHE:
        ii = C.read(C.ROOT / "intake" / name / "intake_receipt.json")
        cp = C.ROOT / "intake" / name / "private" / "cohort.parquet"
        mp = C.ROOT / "intake" / name / "private" / "memberships.parquet"
        if C.filehash(cp) != ii["cohort_parquet_sha256"] or C.filehash(mp) != ii["memberships_sha256"]:
            raise C.IntegrityError(f"{name}: frozen cohort/memberships changed")
        co = D.cohort_from_frame(name, ii["source_sha256"], pd.read_parquet(cp), ii["features"], ii["types"])
        _CACHE[name] = (co, pd.read_parquet(mp))
    return _CACHE[name]


def context_freeze(lane, store, main, ah) -> dict:

    content = {"kind": "v8_context_freeze", "lane": lane.name, "ctx": lane.ctx, "f0": lane.f0,
               "grids": {g: {C.KEY_OF_ALPHA[a]: v for a, v in L.items()} for g, L in main["grids"].items()},
               "grid_source_digests": main["grid_src"], "held_support": main["held_support"],
               "selectors": main["selectors"], "finals": main["finals"], "thresholds": main["thresholds"],
               "sigmoids": main["sigmoids"],
               "models": {"main_parent": main["parent"]["model_sha256"],
                          "main_clones": [c["model_sha256"] for c in main["clones"]],
                          "main_nested": {str(j): [r["model_sha256"] for r in v] for j, v in main["nested"].items()}},
               "encoders": {"main_parent": (main["parent"]["encoder"] or {}).get("digest")},
               "oof_digest": main["oof_digest"], "utc": C.utc()}
    if ah is not None:
        content["additive"] = {"parent": ah["add"]["parent"]["model_sha256"], "final": ah["add"]["final"],
                               "threshold": ah["add"]["threshold"], "sig": ah["add"]["sig"],
                               "encoder": ah["add"]["parent"]["encoder"]["digest"]}
        content["hgb"] = {"tuning": ah["hgb_tuning"], "means": ah["hgb_means"], "HGB4": ah["HGB4"],
                          "HGB4_BCE": ah["HGB4_BCE"], "distinct": ah["hgb_distinct"], "same": ah["hgb_same"],
                          "finals": {str(c): {"parent": v["parent"]["model_sha256"], "final": v["final"],
                                              "threshold": v["threshold"], "sig": v["sig"],
                                              "encoder": v["parent"]["encoder"]["digest"]}
                                     for c, v in ah["hgb_final"].items()}}
    p = store / "context_freeze.json"
    if p.exists():
        old = C.read(p)
        a = {k: v for k, v in old.items() if k != "utc"}
        b = {k: v for k, v in json.loads(json.dumps(content, default=C._default)).items() if k != "utc"}
        if a != b:
            raise C.IntegrityError(f"{lane.ctx}: recomputed freeze differs from the existing freeze")
    else:
        C.write(p, content, mode=0o444)
    return {"sha": C.filehash(p), "content": C.read(p)}


def _write_pred(store, profile_id, keys, raw, cal, cutoff, meta) -> dict:
    d = store / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    dec = np.asarray(cal, np.float64) >= cutoff
    df = pd.DataFrame({"row_key": np.asarray(keys).astype(str), "raw": np.asarray(raw, np.float64),
                       "calibrated": np.asarray(cal, np.float64), "policy_positive": dec})
    p = d / f"{profile_id}.parquet"
    C.atomic_parquet(df, p)
    back = pd.read_parquet(p)
    if not (np.array_equal(back.raw.to_numpy(), df.raw.to_numpy()) and
            np.array_equal(back.calibrated.to_numpy(), df.calibrated.to_numpy()) and
            list(back.row_key) == list(df.row_key)):
        raise C.IntegrityError("prediction save/reload not exact")
    m = {"profile_id": profile_id, "path": C.rel(p), "sha256": C.filehash(p), "rows": int(len(df)),
         "row_order_digest": C.ids_digest(df.row_key.to_numpy(dtype=object)), "raw_digest": C.float_digest(df.raw),
         "calibrated_digest": C.float_digest(df.calibrated), "cutoff": float(cutoff), "cutoff_repr": repr(float(cutoff)),
         "positives_by_policy": int(dec.sum()), **meta}
    C.write(d / f"{profile_id}.json", m)
    return m


def score_public(lane, store, main, ah, fz) -> dict:
    view = lane.co.predictor_view(lane.mem["E"])
    fzc = fz["content"]
    preds = {}
    model = joblib.load(main["parent"]["path"] / main["parent"]["attempt"] / "model.joblib")
    X = lane.apply_view(main["parent"]["encoder"], view)
    comps = raw_components(model, X)
    for a, pk in zip(C.ALPHAS, C.PROFILE_KEYS):
        raw = profile_raw(comps["z_base"], comps["I_raw"], a)
        cal, nclip = apply_sigmoid(fzc["finals"][pk], raw)
        preds[pk] = _write_pred(store, pk, view.keys, raw, cal, fzc["thresholds"][pk]["cutoff"],
                                {"ctx": lane.ctx, "alpha": a, "family": "main_ebm_profile",
                                 "model_sha256": main["parent"]["model_sha256"],
                                 "calibrator_digest": C.digest(fzc["finals"][pk]),
                                 "encoder_digest": main["parent"]["encoder"]["digest"], "logit_clipped": nclip,
                                 "score_reconstruction_max_abs": comps["score_reconstruction_max_abs"],
                                 "alpha_one_probability_max_abs": comps["alpha_one_probability_max_abs"]})

    again = raw_components(joblib.load(main["parent"]["path"] / main["parent"]["attempt"] / "model.joblib"), X)
    if not (np.array_equal(again["z_base"], comps["z_base"]) and np.array_equal(again["I_raw"], comps["I_raw"])):
        raise C.IntegrityError("parent reload does not reproduce components exactly")
    am = joblib.load(ah["add"]["parent"]["path"] / ah["add"]["parent"]["attempt"] / "model.joblib")
    XA = lane.apply_view(ah["add"]["parent"]["encoder"], view)
    rawA = np.asarray(am.predict_proba(XA)[:, 1], np.float64)
    calA, nA = apply_sigmoid(fzc["additive"]["final"], rawA)
    preds["ADD_FIXED"] = _write_pred(store, "ADD_FIXED", view.keys, rawA, calA, fzc["additive"]["threshold"]["cutoff"],
                                     {"ctx": lane.ctx, "family": "additive_ebm_fixed_k0",
                                      "model_sha256": ah["add"]["parent"]["model_sha256"],
                                      "calibrator_digest": C.digest(fzc["additive"]["final"]),
                                      "encoder_digest": ah["add"]["parent"]["encoder"]["digest"], "logit_clipped": nA})
    for c, v in ah["hgb_final"].items():
        hm = joblib.load(v["parent"]["path"] / v["parent"]["attempt"] / "model.joblib")
        XH = lane.apply_view(v["parent"]["encoder"], view)
        rawH = np.asarray(hm.predict_proba(XH)[:, 1], np.float64)
        f = fzc["hgb"]["finals"][str(c)]
        calH, nH = apply_sigmoid(f["final"], rawH)
        preds[f"HGB_cand{c}"] = _write_pred(store, f"HGB_cand{c}", view.keys, rawH, calH, f["threshold"]["cutoff"],
                                            {"ctx": lane.ctx, "family": "hgb_selected_recipe", "candidate": int(c),
                                             "recipe": C.HGB_GRID[c], "model_sha256": v["parent"]["model_sha256"],
                                             "calibrator_digest": C.digest(f["final"]),
                                             "encoder_digest": v["parent"]["encoder"]["digest"], "logit_clipped": nH})
    arms = {}
    for s in C.SELECTORS:
        arms[s] = (fzc["selectors"][s]["selected_profile"], f"selector {s} ({fzc['selectors'][s]['grid']})")
    arms["GLOBAL"] = ("alpha_1p0", "unedited native EBM (alpha 1)")
    arms["ADD_FIXED"] = ("ADD_FIXED", "new fixed additive EBM k=0")
    arms["HGB4"] = (f"HGB_cand{fzc['hgb']['HGB4']['selected_candidate']}", "ranking-selected HGB4")
    arms["HGB4_BCE"] = (f"HGB_cand{fzc['hgb']['HGB4_BCE']['selected_candidate']}",
                        "raw-BCE-selected HGB4_BCE (shares the 12 tuning fits; alias when recipes agree)")
    refs = []
    for arm in C.PUBLIC_ARMS:
        pid, prov = arms[arm]
        m = preds[pid]
        refs.append({"dataset_id": lane.name, "context_id": lane.ctx, "arm": arm, "status": "complete",
                     "profile_key": pid, "prediction_path": m["path"], "prediction_sha256": m["sha256"],
                     "row_order_digest": m["row_order_digest"], "raw_digest": m["raw_digest"],
                     "calibrated_digest": m["calibrated_digest"], "cutoff": m["cutoff_repr"],
                     "selector_freeze_sha256": fz["sha"], "provenance": prov})
    C.write(store / "arm_refs.json", refs)
    return {"arm_refs_sha256": C.filehash(store / "arm_refs.json"), "preds": preds}
