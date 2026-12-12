#!/usr/bin/env python



















from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_public_selection_v8 as O  # noqa: E402  (original independent checker, unchanged)

ROOT = O.ROOT
REC = ROOT / "recovery_a1"
Fail = O.Fail
rd, dig, fhash, float_digest, ids_digest = O.rd, O.dig, O.fhash, O.float_digest, O.ids_digest
PINNED = {"config": "a175067b5ae9497e2ad3dbb7a8edc075785d2802fe73cea17c1b7c4e6b813edd",
          "master": "1eebf2d20849ddb930745297cc21ddb6a89a8790028eb32e13af9e8dcacba711",
          "F0_common": "669d52b56e5a8e1b07790883d560cd62d37924785be663b75df1d56bcf83b293"}
MASTER = REPO / "docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md"
SOURCES = {"checker_a1": Path(__file__), "checker_original": Path(O.__file__)}
CLIP = 1e-15


def fin(name, *arrays):
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        if not np.isfinite(a).all():
            raise Fail("nonfinite", f"{name}: nonfinite value")



_bce, _apply, _prof, _cut, _grad = O.bce, O.apply_sig, O.prof, O.design_cut, O.platt_grad


def bce(y, p):
    fin("bce input", p)
    if (np.asarray(p) < 0).any() or (np.asarray(p) > 1).any():
        raise Fail("nonfinite", "bce probabilities outside [0,1]")
    v = _bce(y, p)
    fin("bce value", v)
    return v


def apply_sig(c, p):
    fin("sigmoid coefficients", c["a_"], c["b_"])
    fin("sigmoid input", p)
    out = _apply(c, p)
    fin("calibrated output", out)
    return out


def prof(z, I, a):
    fin("profile components", z, I)
    out = _prof(z, I, a)
    fin("profile output", out)
    return out


def design_cut(y, p, target=0.9):
    fin("threshold input", p)
    c = _cut(y, p, target)
    fin("cutoff", c)
    return c


def platt_grad(p, y, a, b):
    fin("platt coefficients", a, b)
    g = _grad(p, y, a, b)
    if not math.isfinite(g):
        raise Fail("nonfinite", "Platt gradient nonfinite")
    return g


O.bce, O.apply_sig, O.prof, O.design_cut, O.platt_grad = bce, apply_sig, prof, design_cut, platt_grad

_check_pred_file = O.check_pred_file


def check_pred_file(path, meta_p, keys, cal_params, cutoff, R):
    df = pd.read_parquet(path)
    if len(df) != len(keys):
        raise Fail("row_order", f"{Path(path).name}: row count {len(df)} != {len(keys)}")
    fin(f"{Path(path).name} raw", df.raw.to_numpy())
    fin(f"{Path(path).name} calibrated", df.calibrated.to_numpy())
    fin(f"{Path(path).name} cutoff", cutoff)
    for c in ("raw", "calibrated"):
        v = df[c].to_numpy()
        if (v < 0).any() or (v > 1).any():
            raise Fail("prediction", f"{Path(path).name}: {c} outside [0,1]")
    out = _check_pred_file(path, meta_p, keys, cal_params, cutoff, R)
    R["finite_prediction_files"] = R.get("finite_prediction_files", 0) + 1
    return out


O.check_pred_file = check_pred_file


def platt_detail(p, y, a, b):

    from scipy.special import logit as _logit
    F = _logit(np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP))
    m = float(np.max(np.abs(F)))
    sc = m if m >= 30 else 1.0
    Fs, A = F / sc, a * sc
    n1 = float(np.sum(y > 0)); n0 = float(len(y) - n1)
    T = np.where(y > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    r = -(A * Fs + b)
    loss = float(np.sum(np.logaddexp(0.0, r) - T * r))
    return loss, int(len(y)), int(n1)


def check_sig(st, key, raw, y, R):


    s = O.sig_rec(st, key)
    if s["identity"]["raw"] != float_digest(raw) or s["identity"]["y"] != dig([int(v) for v in y]):
        raise Fail("sigmoid_inputs", f"{key}: sigmoid inputs differ from recomputed training inputs")
    c = s["calibrator"]
    g = platt_grad(raw, y, c["a_"], c["b_"])
    R["max_platt_gradient"] = max(R["max_platt_gradient"], g)
    R["gradients_evaluated"] = R.get("gradients_evaluated", 0) + 1
    if g > 1e-5:
        loss, n, n1 = platt_detail(raw, y, c["a_"], c["b_"])
        R.setdefault("gradient_gate", []).append({"key": key, "gradient_inf_norm": g, "n": n, "events": n1,
                                                  "objective": loss, "gradient_per_row": g / n})
    R["sigmoids_checked"] += 1
    return c


O.check_sig = check_sig


def freeze_finite(fz, ctx):
    for g, d in fz["grids"].items():
        for pk, v in d.items():
            if v is None or len(v) != 3 or any(x is None for x in v):
                raise Fail("grid", f"{ctx}: {g}/{pk} incomplete")
            fin(f"{ctx} grid {g}/{pk}", v)
    for pk, c in fz["finals"].items():
        fin(f"{ctx} final {pk}", c["a_"], c["b_"])
        fin(f"{ctx} cutoff {pk}", fz["thresholds"][pk]["cutoff"])
    if "additive" in fz:
        fin(f"{ctx} additive final", fz["additive"]["final"]["a_"], fz["additive"]["final"]["b_"],
            fz["additive"]["threshold"]["cutoff"])
        for c, v in fz["hgb"]["finals"].items():
            fin(f"{ctx} hgb{c} final", v["final"]["a_"], v["final"]["b_"], v["threshold"]["cutoff"])



class A1Env(O.Env):
    def __init__(self, lane, root=ROOT):
        super().__init__(lane, root)
        self.f0 = authenticate_f0(lane, root)
        self.f0_sha = fhash(root / "freezes" / f"F0_{lane}.json")
        ident = rd(root / "freezes/F0_common.json")["identity"]
        self.ebm_base, self.hgb_base = ident["ebm_base"], ident["hgb_base"]
        check_base_vs_config(self.cfg, self.ebm_base, self.hgb_base)
        if lane == "smart_transport":
            d = self.cfg["datasets"]["smart_transport"]
            man = rd(REPO / d["feature_manifest"])
            if d["feature_key"] in man:
                self.features, self.feature_key_note = list(man[d["feature_key"]]), None
            elif len(man.get("full_predictors", [])) == 74:
                self.features = list(man["full_predictors"])
                self.feature_key_note = (f"config feature_key {d['feature_key']!r} is absent from the manifest; the "
                                         "manifest's 74-name 'full_predictors' list was used (same list the producer used)")
            else:
                raise Fail("schema", "SMART feature manifest lacks the 74-predictor list")
            self.types = ["continuous"] * len(self.features)
            fr = pd.read_csv(REPO / d["derivation_path"], usecols=self.features, dtype=str, keep_default_na=False,
                             na_filter=False)[self.features]
            self.smart_X = parse_numeric(fr, self.features)
        else:
            self.features, self.types = self.receipt["features"], self.receipt["types"]
            n, p = len(self.co), len(self.features)
            self.xnum = np.full((n, p), np.nan)
            self.xcat = np.full((n, p), None, dtype=object)
            for j, t in enumerate(self.types):
                col = self.co[f"x{j}"]
                if t == "continuous":
                    self.xnum[:, j] = col.to_numpy(dtype=np.float64)
                else:
                    self.xcat[:, j] = [None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
                                       for v in col]
        self.mask = [t == "nominal" for t in self.types]


def parse_numeric(frame, cols):
    out = np.empty((len(frame), len(cols)), dtype=np.float64)
    for j, c in enumerate(cols):
        raw = frame[c]
        miss = raw.isin(frozenset({""}))
        parsed = pd.to_numeric(raw.where(~miss), errors="coerce")
        if ((~miss) & parsed.isna()).any():
            raise Fail("source", f"unparseable numeric token in {c}")
        out[:, j] = parsed.to_numpy(dtype=np.float64)
    return out


def authenticate_f0(lane, root=ROOT):
    c_p, l_p = root / "freezes/F0_common.json", root / "freezes" / f"F0_{lane}.json"
    if not c_p.exists() or not l_p.exists():
        raise Fail("f0", "F0 records missing")
    if fhash(c_p) != PINNED["F0_common"]:
        raise Fail("f0", "F0_common bytes differ from the pinned original")
    fl = rd(l_p)
    if fl["F0_common_sha256"] != fhash(c_p):
        raise Fail("f0", "lane F0 does not bind F0_common")
    for key, fn in (("intake_receipt_sha256", "intake_receipt.json"), ("bag_preflight_sha256", "bag_preflight.json"),
                    ("registry_sha256", "registry.json")):
        if fhash(root / "intake" / lane / fn) != fl[key]:
            raise Fail("f0", f"{fn} differs from its lane F0 binding")
    ident = rd(c_p)["identity"]
    if ident["config_sha256"] != PINNED["config"] or fhash(O.CONFIG) != PINNED["config"]:
        raise Fail("f0", "configuration hash")
    if ident["master_sha256"] != PINNED["master"] or fhash(MASTER) != PINNED["master"]:
        raise Fail("f0", "master hash")
    bad = [p for p, v in {**ident["sources"], **ident["reused_sources"]}.items() if fhash(REPO / p) != v]
    if bad:
        raise Fail("f0", f"F0-bound sources differ: {bad}")
    import interpret
    import sklearn
    now = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
           "sklearn": sklearn.__version__, "interpret": interpret.__version__}
    if now != ident["runtime"]:
        raise Fail("f0", f"runtime differs from F0: {now}")
    return {"F0_common": fhash(c_p), "F0_lane": fhash(l_p), "sources_checked": len(ident["sources"]) +
            len(ident["reused_sources"]), "runtime": now}


def check_base_vs_config(cfg, eb, hb):
    e, h = cfg["ebm"], cfg["hgb"]
    want = {"max_bins": e["max_bins"], "max_interaction_bins": e["bins"], "reg_lambda": e["reg_lambda"],
            "outer_bags": e["outer_bags"], "inner_bags": e["inner_bags"], "max_rounds": e["max_rounds"],
            "early_stopping_rounds": e["early_stopping_rounds"], "early_stopping_tolerance": e["early_stopping_tolerance"],
            "learning_rate": e["learning_rate"], "max_leaves": e["max_leaves"], "min_samples_leaf": e["min_samples_leaf"],
            "min_hessian": e["min_hessian"], "smoothing_rounds": e["smoothing_rounds"],
            "interaction_smoothing_rounds": e["interaction_smoothing_rounds"], "greedy_ratio": e["greedy_ratio"],
            "cyclic_progress": e["cyclic_progress"], "missing": e["missing"], "n_jobs": e["n_jobs"],
            "validation_size": e["validation_size"]}
    bad = {k: (eb.get(k), v) for k, v in want.items() if eb.get(k) != v}
    hw = {"max_iter": h["max_iter"], "learning_rate": h["learning_rate"], "min_samples_leaf": h["min_samples_leaf"],
          "early_stopping": h["early_stopping"], "class_weight": h["class_weight"], "max_bins": h["max_bins"]}
    bad.update({f"hgb.{k}": (hb.get(k), v) for k, v in hw.items() if hb.get(k) != v})
    if bad:
        raise Fail("recipe", f"frozen constructor differs from the configured recipe: {bad}")


def rebuild_encoder(env, rows):
    state = {"features": list(env.features), "types": list(env.types), "nominal": {}}
    x = env.xcat[np.sort(rows)]
    for j, t in enumerate(env.types):
        if t != "nominal":
            continue
        counts = {}
        for v in x[:, j]:
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        el = sorted((k for k, c in counts.items() if c >= 5), key=lambda k: (-counts[k], k.encode("utf-8")))[:252]
        rare = sorted((k for k in counts if k not in set(el)), key=lambda s: s.encode("utf-8"))
        state["nominal"][str(j)] = {"retained": el, "rare": rare, "other_code": len(el) if rare else None,
                                    "retained_counts": [counts[k] for k in el]}
    return state


def own_transform(env, enc, rows):
    rows = np.sort(np.asarray(rows, np.int64))
    X = env.xnum[rows].copy()
    for js, s in enc["nominal"].items():
        j = int(js)
        codes = {t: float(i) for i, t in enumerate(s["retained"])}
        rare = set(s["rare"])
        col = np.full(len(rows), np.nan)
        for i, v in enumerate(env.xcat[rows, j]):
            if v is None:
                continue
            if v in codes:
                col[i] = codes[v]
            elif v in rare:
                col[i] = float(s["other_code"])
        X[:, j] = col
    return X


def expected_params(env, kind, k, cand, seed):
    if kind == "ebm":
        return {**env.ebm_base, "feature_types": list(env.types), "interactions": int(k), "random_state": int(seed)}
    return {**env.hgb_base, **O.rd(O.CONFIG)["hgb"]["grid_order"][cand], "categorical_features": list(env.mask),
            "random_state": int(seed)}


def norm(o):
    return json.loads(json.dumps(o, sort_keys=True, default=lambda x: list(x) if isinstance(x, tuple) else str(x)))


_check_fit = O.check_fit


def check_fit(env, ctx, st, role, fit_rows, held_rows, kind, R, bags=True):
    f = _check_fit(env, ctx, st, role, fit_rows, held_rows, kind, R, bags)
    if not isinstance(env, A1Env):
        return f
    ident, tr = f["comp"]["identity"], f["trace"]
    if ident.get("f0") != env.f0_sha:
        raise Fail("f0_binding", f"{ctx}/{role}: identity bound to F0 {str(ident.get('f0'))[:12]}, expected lane F0")
    if f["comp"]["identity_digest"] != dig(ident):
        raise Fail("identity", f"{ctx}/{role}: identity digest")
    rows = np.sort(np.asarray(fit_rows, np.int64))
    rep = int(ctx.split("/r")[1].split("/")[0])
    cand = int(role.split("cand")[1].split("/")[0]) if kind == "hgb" else None
    if env.lane == "smart_transport":
        seed = O.v2_seed(rep, rows, "learner")
    else:
        seed = O.pub_seed(env.lane, env.src, rep, "ebm_learner" if kind == "ebm" else "hgb_learner",
                          0 if kind == "ebm" else cand, env.keys[rows])
    if ident["seed"] != seed or tr["learner_seed"] != seed:
        raise Fail("seed", f"{ctx}/{role}: learner seed differs from purpose/slot derivation")
    k = (0 if "/add/" in f"/{role}" else 50) if kind == "ebm" else None
    exp = expected_params(env, kind, k, cand, seed)
    if norm(tr["params_resolved"]) != norm(exp):
        raise Fail("recipe", f"{ctx}/{role}: resolved constructor differs from the frozen recipe")
    if ident["params"] != dig(norm({kk: vv for kk, vv in exp.items() if kk != "random_state"})):
        raise Fail("recipe", f"{ctx}/{role}: identity params digest")
    if kind == "ebm" and (ident["k"] != k or tr["struct"]["n_pairs"] != k):
        raise Fail("recipe", f"{ctx}/{role}: interaction count")
    if env.lane == "smart_transport":
        X = env.smart_X[rows]
        md = dig({"matrix": float_digest(X), "nominal_mask": [False] * len(env.features), "features": env.features,
                  "encoder": None})
    else:
        enc = rebuild_encoder(env, rows)
        saved = f["enc"]
        want_keys = {str(j) for j, t in enumerate(env.types) if t == "nominal"}
        if set(saved["nominal"]) != want_keys:
            raise Fail("encoder", f"{ctx}/{role}: nominal key set differs from the passport")
        if {k2: v for k2, v in saved.items() if k2 != "digest"} != enc:
            raise Fail("encoder", f"{ctx}/{role}: encoder differs from its rebuild on its own fitting rows")
        ed = dig(enc)
        if saved["digest"] != ed or tr["encoder_digest"] != ed:
            raise Fail("encoder", f"{ctx}/{role}: encoder digest")
        X = own_transform(env, enc, rows)
        md = dig({"matrix": float_digest(X), "nominal_mask": list(env.mask), "features": env.features, "encoder": ed})
    if tr["matrix_digest"] != md:
        raise Fail("matrix", f"{ctx}/{role}: encoded matrix digest differs from the independent rebuild")
    R["a1_identities_checked"] = R.get("a1_identities_checked", 0) + 1
    return f


O.check_fit = check_fit



_check_refs = O.check_refs
RESOLVE = {"root": ROOT}
V8_PREFIX = "artifacts/public_selection/v8/"


def resolve(path):

    if Path(path).is_absolute():
        return Path(path)
    if path.startswith(V8_PREFIX):
        q = RESOLVE["root"] / path[len(V8_PREFIX):]
        if q.exists():
            return q
    return REPO / path


def check_refs(refs, arms, expect, metas, fz_sha, ctx, R):
    _check_refs(refs, arms, expect, metas, fz_sha, ctx, R)
    for r in refs:
        p = resolve(r["prediction_path"])
        if not p.exists():
            raise Fail("arm_ref", f"{ctx}: {r['arm']} path does not resolve")
        if fhash(p) != r["prediction_sha256"]:
            raise Fail("arm_ref", f"{ctx}: {r['arm']} resolved file bytes differ from its bound digest")
        want = metas[expect[r["arm"]]].get("path")
        if want is not None and r["prediction_path"] != want:
            raise Fail("arm_ref", f"{ctx}: {r['arm']} path is not its frozen profile")
        if want is None and not (r["prediction_path"].startswith("artifacts/smart_validation/v4/external/private/predictions/")
                                 and r["prediction_path"].endswith(f"{r['arm']}__r{ctx.split('/r')[1]}.parquet")):
            raise Fail("arm_ref", f"{ctx}: {r['arm']} is not its historical v4 control")
        R["arm_paths_resolved"] = R.get("arm_paths_resolved", 0) + 1


O.check_refs = check_refs



def main_raws(model, X):
    z = np.asarray(model.decision_function(X), dtype=np.float64)
    terms = model.eval_terms(X)
    cols = [i for i, t in enumerate(model.term_features_) if len(t) == 2]
    I = terms[:, cols].sum(axis=1) if cols else np.zeros(len(z))
    from scipy.special import expit
    return {pk: (expit(np.array(z, dtype=np.float64, copy=True)) if a == 1.0 else expit(z + (a - 1.0) * I))
            for a, pk in zip(O.ALPHAS, O.PKS)}


def compare(saved_p, raw, cal_params, cutoff, label):
    df = pd.read_parquet(saved_p)
    fin(f"{label} reloaded raw", raw)
    if not np.array_equal(df.raw.to_numpy(), raw):
        d = np.abs(df.raw.to_numpy() - raw)
        raise Fail("reload", f"{label}: reloaded raw differs (max {float(np.nanmax(d)) if np.isfinite(d).any() else 'nan'})")
    cal = _apply(cal_params, raw)
    if not np.array_equal(df.calibrated.to_numpy(), cal):
        raise Fail("reload", f"{label}: recalibrated values differ from saved")
    if not np.array_equal(df.policy_positive.to_numpy(), cal >= cutoff):
        raise Fail("reload", f"{label}: policy bits differ")


def reload_ctx(env, ctx, R):
    import joblib
    t = time.time()
    st = O.ctx_store(env, ctx)
    fz = rd(st / "context_freeze.json")

    def load(role):
        d = st / "fits" / role.replace("/", "__")
        c = rd(d / "completion.json")
        mp = d / c["attempt"] / "model.joblib"
        if fhash(mp) != c["files"]["model.joblib"]:
            raise Fail("artifact_hash", f"{ctx}/{role}: model bytes")
        enc = rd(d / c["attempt"] / "encoder.json") if (d / c["attempt"] / "encoder.json").exists() else None
        return joblib.load(mp), enc

    calls = 0
    if env.lane == "smart_transport":
        X = env.release_X
        m, _ = load("ebm/main/parent")
        raws = main_raws(m, X)
        calls += 2
        for pk in O.PKS:
            compare(st / f"predictions/{pk}.parquet", raws[pk], fz["finals"][pk], fz["thresholds"][pk]["cutoff"],
                    f"{ctx}/{pk}")
    else:
        E = O.memb(env, ctx)["E"]
        m, enc = load("ebm/main/parent")
        raws = main_raws(m, own_transform(env, enc, E))
        calls += 2
        for pk in O.PKS:
            compare(st / f"predictions/{pk}.parquet", raws[pk], fz["finals"][pk], fz["thresholds"][pk]["cutoff"],
                    f"{ctx}/{pk}")
        m, enc = load("ebm/add/parent")
        compare(st / "predictions/ADD_FIXED.parquet",
                np.asarray(m.predict_proba(own_transform(env, enc, E))[:, 1], np.float64),
                fz["additive"]["final"], fz["additive"]["threshold"]["cutoff"], f"{ctx}/ADD_FIXED")
        calls += 1
        for c in fz["hgb"]["distinct"]:
            m, enc = load(f"hgb/cand{c}/parent")
            if list(m.classes_) != [0, 1]:
                raise Fail("reload", f"{ctx}: HGB class order")
            f = fz["hgb"]["finals"][str(c)]
            compare(st / f"predictions/HGB_cand{c}.parquet",
                    np.asarray(m.predict_proba(own_transform(env, enc, E))[:, 1], np.float64), f["final"],
                    f["threshold"]["cutoff"], f"{ctx}/HGB_cand{c}")
            calls += 1
    R["reload_parents_checked"] = R.get("reload_parents_checked", 0) + (1 if env.lane == "smart_transport" else 2 + len(fz["hgb"]["distinct"]))
    R["reload_model_calls"] = R.get("reload_model_calls", 0) + calls
    R["reload_seconds"] = R.get("reload_seconds", 0.0) + time.time() - t



_check_context = O.check_context


def check_context_a1(env, ctx, R, bags=True, reload=True):
    RESOLVE["root"] = env.root
    st = O.ctx_store(env, ctx)
    if (st / "context_freeze.json").exists():
        freeze_finite(rd(st / "context_freeze.json"), ctx)
    fz = _check_context(env, ctx, R, bags)
    if reload and env.lane != "smart_transport":
        reload_ctx(env, ctx, R)
    return fz


def new_R():
    R = O.new_R()
    R.update(a1_identities_checked=0, arm_paths_resolved=0, reload_parents_checked=0, reload_model_calls=0,
             reload_seconds=0.0, finite_prediction_files=0)
    return R


def _ctx_job(args):
    lane, ctx = args
    env = A1Env(lane)
    R = new_R()
    try:
        check_context_a1(env, ctx, R)
        R.pop("_bagcache")
        gate = R.pop("gradient_gate", [])
        return {"ctx": ctx, "ok": True, "gradient_gate": gate, **R}
    except Fail as e:
        return {"ctx": ctx, "ok": False, "code": e.code, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"ctx": ctx, "ok": False, "code": "checker_exception", "error": f"{type(e).__name__}: {e}"}



def input_manifest(lane, root=ROOT, repo=REPO):
    files = []
    for r in (root / "intake" / lane, root / "private" / lane / "contexts"):
        files += [p for p in sorted(r.rglob("*")) if p.is_file() and "bags" not in p.parts]
    files += [root / "freezes/F0_common.json", root / f"freezes/F0_{lane}.json", O.CONFIG, MASTER,
              SOURCES["checker_a1"], SOURCES["checker_original"]]
    if lane == "smart_transport":
        d = rd(O.CONFIG)["datasets"]["smart_transport"]
        files += [root / "freezes/F1_smart_transport.json", root / "private/smart_transport/arm_refs.json",
                  REPO / d["derivation_path"], REPO / d["evaluation_path"], REPO / d["feature_manifest"],
                  REPO / d["final_assignments"], REPO / "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
                  REPO / "docs/results/smart_validation_v4/external/export_inventory.json"]
        files += sorted((REPO / "artifacts/smart_validation/v4/external/private/predictions").glob("ADD_F__r*.parquet"))
        files += sorted((REPO / "artifacts/smart_validation/v4/external/private/predictions").glob("HGB4_F__r*.parquet"))
    ents = []
    for p in sorted(set(files)):
        try:
            rp = str(p.resolve().relative_to(repo))
        except ValueError:
            rp = str(p.resolve())
        ents.append({"path": rp, "sha256": fhash(p), "bytes": p.stat().st_size})
    return {"files": ents, "digest": dig(ents)}


def stale(manifest, repo=REPO):
    return [e["path"] for e in manifest["files"]
            if not (repo / e["path"]).exists() or fhash(repo / e["path"]) != e["sha256"]]



def full_check(lane, procs):
    t0 = time.time()
    env = A1Env(lane)
    ctxs = O.lane_ctxs(lane)
    out = {"lane": lane, "checker_sha256": fhash(SOURCES["checker_a1"]),
           "original_checker_sha256": fhash(SOURCES["checker_original"]), "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "f0_chain": env.f0}
    O.check_registry(env, ctxs)
    present = [c for c in ctxs if (O.ctx_store(env, c) / "context_freeze.json").exists()]
    out["contexts_required"], out["contexts_with_freeze"] = len(ctxs), len(present)
    if lane != "smart_transport":
        R0 = {}
        O.check_partitions(env, set(ctxs), R0)
        out.update(R0)
    with ProcessPoolExecutor(max_workers=procs) as ex:
        res = list(ex.map(_ctx_job, [(lane, c) for c in present]))
    agg = new_R()
    agg.pop("_bagcache")
    agg["gradients_evaluated"] = 0
    gate = []
    for r in res:
        if r["ok"]:
            gate += [{"ctx": r["ctx"], **g} for g in r.get("gradient_gate", [])]
            for k in agg:
                agg[k] = max(agg[k], r.get(k, 0)) if k.startswith("max_") else agg[k] + r.get(k, 0)
    out["aggregate"] = agg
    out["context_results"] = [{k: v for k, v in r.items() if k in ("ctx", "ok", "code", "error")} for r in res]
    out["failures"] = [r for r in out["context_results"] if not r["ok"]]
    if lane == "smart_transport":
        R = new_R()
        try:
            O.check_smart_scoring(env, R)
            env.release_X = release_predictors(env)
            for c in ctxs:
                reload_ctx(env, c, R)
            out["smart_scoring"] = {k: v for k, v in R.items() if k != "_bagcache"}
        except Fail as e:
            out["failures"].append({"ctx": "smart_transport/scoring", "ok": False, "code": e.code, "error": str(e)})
    arms = 9 if lane == "smart_transport" else 10
    got_refs = (out.get("smart_scoring", {}).get("arm_refs_checked", 0) if lane == "smart_transport"
                else agg["arm_refs_checked"])
    out["expected"] = {"contexts": len(ctxs), "arm_refs": len(ctxs) * arms}
    out["integrity_pass"] = not out["failures"]
    out["sigmoid_gradient_gate"] = {"bound_inf_norm": 1e-5, "bound_changed": False, "evaluated": agg["gradients_evaluated"],
                                    "exceeding": len(gate), "contexts_with_exceedance": len({g["ctx"] for g in gate}),
                                    "max_gradient": max([g["gradient_inf_norm"] for g in gate], default=None),
                                    "exceedances": gate,
                                    "diagnosis": ("prescribed sklearn 1.6.1 _SigmoidCalibration uses L-BFGS-B with "
                                                  "gtol=1e-6 and ftol=64*eps on the UNAVERAGED objective; with large n the "
                                                  "solver can terminate on the relative-objective (ftol) criterion while the "
                                                  "absolute gradient inf-norm slightly exceeds the frozen 1e-5 gate. No v8 "
                                                  "code path changes the solver; no refit or tolerance change was made.")
                                    if gate else None}
    out["sigmoid_gradient_gate_pass"] = not gate
    if getattr(env, "feature_key_note", None):
        out["feature_key_note"] = env.feature_key_note
    out["matrix_complete"] = (len(present) == len(ctxs) and not out["failures"] and got_refs == len(ctxs) * arms)
    out["ready_for_codex_analysis"] = out["matrix_complete"] and out["sigmoid_gradient_gate_pass"]
    out["label_access"] = {"public_cohort_labels_read_for": ["split reconstruction", "training-side loss/selector/"
                                                             "threshold/HGB-tuning recomputation"] if lane != "smart_transport" else [],
                           "smart_derivation_labels_read_for": ["training-side recomputation"] if lane == "smart_transport" else [],
                           "smart_external_outcome_read": False, "final_heldout_metrics_computed": False,
                           "evaluation_labels_joined_to_predictions": False}
    out["historical_training_probe"] = ("not saved by the original producer (absent before serialization); A1 reload "
                                        "reproduces the saved predictor-only exports instead and cannot establish what "
                                        "an unsaved in-memory model produced")
    out["models_fitted"] = 0
    out["input_manifest"] = input_manifest(lane)
    out["seconds"] = time.time() - t0
    return out


def release_predictors(env):
    d = env.cfg["datasets"]["smart_transport"]
    fr = pd.read_csv(REPO / d["evaluation_path"], usecols=env.features, dtype=str, keep_default_na=False,
                     na_filter=False)
    if d["target"] in fr.columns:
        raise Fail("schema", "outcome column parsed")
    return parse_numeric(fr[env.features], env.features)



A1_CASES = {"wrong_f0_binding": "f0_binding", "wrong_learner_seed": "seed", "wrong_recipe": "recipe",
            "incomplete_nominal_keys": "encoder", "corrupted_matrix_digest": "matrix",
            "foreign_arm_path": "arm_ref", "nonfinite_calibrated": "nonfinite", "nonfinite_sigmoid": "nonfinite",
            "reload_baseline_mismatch": "reload", "stale_receipt": "stale_receipt", "freeze_F0_tampered": "f0"}


def scratch(lane, ctx, tmp):
    sroot = Path(tmp) / "root"
    shutil.copytree(ROOT / "intake" / lane, sroot / "intake" / lane, ignore=shutil.ignore_patterns("bags"))
    (sroot / "freezes").mkdir(parents=True)
    for n in ("F0_common.json", f"F0_{lane}.json") + (("F1_smart_transport.json",) if lane == "smart_transport" else ()):
        shutil.copyfile(ROOT / "freezes" / n, sroot / "freezes" / n)
    if lane == "smart_transport":
        shutil.copytree(ROOT / "private/smart_transport", sroot / "private/smart_transport",
                        ignore=shutil.ignore_patterns("seal", "exports"))
    else:
        shutil.copytree(O.ctx_store(O.Env(lane), ctx), sroot / "private" / lane / "contexts" / ctx.split("/", 1)[1])

    return sroot, sroot / "private" / lane / "contexts" / ctx.split("/", 1)[1]


def _rehash_completion(fitdir, name):
    cp = fitdir / "completion.json"
    c = rd(cp)
    c["files"][name] = fhash(fitdir / c["attempt"] / name)
    cp.write_text(json.dumps(c))


def _reident(fitdir, fn):
    cp = fitdir / "completion.json"
    c = rd(cp)
    fn(c["identity"])
    c["identity_digest"] = dig(c["identity"])
    cp.write_text(json.dumps(c))


def a1_case(lane, ctx, name):
    if name == "incomplete_nominal_keys" and lane != "diabetes":
        return {"name": name, "applicable": False, "reason": "lane has no nominal predictors"}
    if name == "reload_baseline_mismatch" and lane == "smart_transport":
        return {"name": name, "applicable": False, "reason": "SMART reuses historical controls (no new baseline parent); "
                                                            "main-parent reload covered by the clean run"}
    with tempfile.TemporaryDirectory() as tmp:
        sroot, st = scratch(lane, ctx, tmp)
        par = st / "fits/ebm__main__parent"
        pa = par / rd(par / "completion.json")["attempt"]
        manifest = None
        if name == "wrong_f0_binding":
            _reident(par, lambda i: i.update(f0="0" * 64))
        elif name == "wrong_learner_seed":
            t = rd(pa / "trace.json"); t["learner_seed"] += 1; (pa / "trace.json").write_text(json.dumps(t))
            _rehash_completion(par, "trace.json"); _reident(par, lambda i: i.update(seed=i["seed"] + 1))
        elif name == "wrong_recipe":
            t = rd(pa / "trace.json"); t["params_resolved"]["reg_lambda"] = 2.0; (pa / "trace.json").write_text(json.dumps(t))
            _rehash_completion(par, "trace.json")
            pr = {k: v for k, v in t["params_resolved"].items() if k != "random_state"}
            _reident(par, lambda i: i.update(params=dig(norm(pr))))
        elif name == "incomplete_nominal_keys":
            e = rd(pa / "encoder.json"); e["nominal"].pop(sorted(e["nominal"])[0]); (pa / "encoder.json").write_text(json.dumps(e))
            _rehash_completion(par, "encoder.json")
        elif name == "corrupted_matrix_digest":
            t = rd(pa / "trace.json"); t["matrix_digest"] = "0" * 64; (pa / "trace.json").write_text(json.dumps(t))
            _rehash_completion(par, "trace.json")
        elif name == "foreign_arm_path":
            if lane == "smart_transport":
                q = sroot / "private/smart_transport/arm_refs.json"
                refs = rd(q)
                h = next(r for r in refs if r["context_id"] == ctx and r["arm"] == "HGB4_F")
                for r in refs:
                    if r["context_id"] == ctx and r["arm"] == "ADD_F":
                        r["prediction_path"] = h["prediction_path"]
                q.write_text(json.dumps(refs))
            else:
                refs = rd(st / "arm_refs.json")
                add = next(r for r in refs if r["arm"] == "ADD_FIXED")
                for r in refs:
                    if r["arm"] == "HGB4":
                        r["prediction_path"] = add["prediction_path"]
                (st / "arm_refs.json").write_text(json.dumps(refs))
        elif name == "nonfinite_calibrated":
            p = st / "predictions/alpha_0p5.parquet"
            df = pd.read_parquet(p); df.loc[0, "calibrated"] = np.nan; df.to_parquet(p, index=False)
            m = rd(st / "predictions/alpha_0p5.json"); m["sha256"] = fhash(p); m["calibrated_digest"] = float_digest(df.calibrated)
            (st / "predictions/alpha_0p5.json").write_text(json.dumps(m))
        elif name == "nonfinite_sigmoid":
            q = st / "context_freeze.json"; os.chmod(q, 0o644)
            f = rd(q); f["finals"]["alpha_0p25"]["a_"] = float("nan"); q.write_text(json.dumps(f))
        elif name == "reload_baseline_mismatch":
            p = st / "predictions/ADD_FIXED.parquet"
            fz = rd(st / "context_freeze.json")
            df = pd.read_parquet(p)
            raw = df.raw.to_numpy().copy(); raw[0] = min(1.0, raw[0] + 1e-9)
            cal = _apply(fz["additive"]["final"], raw)
            df["raw"], df["calibrated"] = raw, cal
            df["policy_positive"] = cal >= fz["additive"]["threshold"]["cutoff"]
            df.to_parquet(p, index=False)
            m = rd(st / "predictions/ADD_FIXED.json")
            m.update(sha256=fhash(p), raw_digest=float_digest(df.raw), calibrated_digest=float_digest(df.calibrated))
            (st / "predictions/ADD_FIXED.json").write_text(json.dumps(m))
            refs = rd(st / "arm_refs.json")
            for r in refs:
                if r["arm"] == "ADD_FIXED":
                    r.update(prediction_sha256=m["sha256"], raw_digest=m["raw_digest"], calibrated_digest=m["calibrated_digest"])
            (st / "arm_refs.json").write_text(json.dumps(refs))
        elif name == "stale_receipt":
            manifest = {"files": [{"path": str(p), "sha256": fhash(p)} for p in sorted(st.rglob("*.json"))]}
            q = st / "predictions/alpha_0p75.json"
            m = rd(q); m["note"] = "modified after check"; q.write_text(json.dumps(m))
        elif name == "freeze_F0_tampered":
            q = sroot / "freezes" / f"F0_{lane}.json"; os.chmod(q, 0o644)
            f = rd(q); f["registry_sha256"] = "0" * 64; q.write_text(json.dumps(f))
        try:
            if name == "stale_receipt":
                bad = [e["path"] for e in manifest["files"] if fhash(e["path"]) != e["sha256"]]
                if bad:
                    raise Fail("stale_receipt", f"{len(bad)} bound inputs changed after the check")
                return {"name": name, "rejected": False, "expected_code": A1_CASES[name]}
            env = A1Env(lane, sroot)
            R = new_R()
            if lane == "smart_transport":
                check_context_a1(env, ctx, R, bags=False, reload=False)
                O.check_smart_scoring(env, R)
                env.release_X = release_predictors(env)
                reload_ctx(env, ctx, R)
            else:
                check_context_a1(env, ctx, R, bags=False, reload=True)
            return {"name": name, "rejected": False, "expected_code": A1_CASES[name]}
        except Fail as e:
            return {"name": name, "rejected": True, "code": e.code, "expected_code": A1_CASES[name],
                    "as_intended": e.code == A1_CASES[name], "reason": str(e)[:300]}


def corruption(lane):
    if lane == "smart_transport":
        ctx = "smart_transport/full/r2028"
    else:
        ctx = next(c for c in O.lane_ctxs(lane) if "/half/" in c and
                   (ROOT / "private" / lane / "contexts" / c.split("/", 1)[1] / "arm_refs.json").exists())
    RESOLVE["root"] = ROOT
    with tempfile.TemporaryDirectory() as tmp:
        sroot, _ = scratch(lane, ctx, tmp)
        try:
            env = A1Env(lane, sroot)
            R = new_R()
            check_context_a1(env, ctx, R, bags=True, reload=lane != "smart_transport")
            if lane == "smart_transport":
                O.check_smart_scoring(env, R)
                env.release_X = release_predictors(env)
                reload_ctx(env, ctx, R)
            clean = {"pass": True}
        except Fail as e:
            clean = {"pass": False, "reason": str(e)}
    RESOLVE["root"] = ROOT
    orig = []
    if clean["pass"]:
        orig = [O.smart_one(n) for n in O.SMART_CORRUPTIONS] if lane == "smart_transport" else \
            [O.run_one(lane, ctx, n) for n in O.CORRUPTIONS]
    a1 = [a1_case(lane, ctx, n) for n in A1_CASES] if clean["pass"] else []
    res = orig + a1
    app = [r for r in res if r.get("applicable", True)]
    return {"lane": lane, "ctx": ctx, "clean_control_pass": clean["pass"], "clean_control": clean,
            "original_cases": orig, "a1_cases": a1, "applicable": len(app),
            "all_rejected_as_intended": bool(app) and all(r.get("as_intended") for r in app),
            "checker_sha256": fhash(SOURCES["checker_a1"]), "original_checker_sha256": fhash(SOURCES["checker_original"]),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--corruption", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    out_dir = REC / "verification" / a.lane
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.corruption:
        r = corruption(a.lane)
        (out_dir / "corruption.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps({k: v for k, v in r.items() if k not in ("original_cases", "a1_cases")}),
              [(x["name"], x.get("code")) for x in r["original_cases"] + r["a1_cases"]])
        sys.exit(0 if r["all_rejected_as_intended"] and r["clean_control_pass"] else 1)
    r = full_check(a.lane, a.procs)
    (out_dir / "check.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: v for k, v in r.items() if k not in ("context_results", "input_manifest")}, default=float)[:3000])
    sys.exit(0 if r["integrity_pass"] else 1)
