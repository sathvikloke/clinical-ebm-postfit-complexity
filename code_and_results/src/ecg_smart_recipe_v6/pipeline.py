







from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_smart_attenuation_v5.core import REPO, S3, BlockedIdentity, IntegrityError, array_digest, digest, \
    filehash, read, utc, write
from ecg_smart_attenuation_v5.fitting import CloneRuntime, SCIENTIFIC_TRACE_FIELDS, accepted_clone, sigmoid_fit, \
    v3_params_digest, weight_membership
from ecg_smart_attenuation_v5.profiles import alignment_digest, exact_cover, json_roundtrip, normalized_policy
from ecg_smart_attenuation_v5.sources import check_model
from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba
from ecg_smart_reciprocal.metrics import bce, design_threshold
from ecg_smart_validation_v4 import final as V4F

from . import selectors as SEL
from .sources import ALPHA_OF, FIXED_RECIPE, RAW_KEYS, V5_ROOT, _v3_fixed_parent, require_fixed

KEY_OF_ALPHA = {v: k for k, v in ALPHA_OF.items()}
CLONE_FILES = ("model.joblib", "fit_trace.json", "components.parquet", "bridge.json")
PARENT_FILES = ("model.joblib", "fit_trace.json", "fit_check.json")
STAGES = ("meta0", "meta1", "meta2", "final")



def raw_components(model, X) -> dict:

    cols = [i for i, t in enumerate(model.term_features_) if len(t) == 2]
    terms = model.eval_terms(X)
    z = np.asarray(model.decision_function(X), dtype=np.float64)
    icpt = float(np.asarray(model.intercept_, dtype=float).reshape(-1)[0])
    i_raw = terms[:, cols].sum(axis=1) if cols else np.zeros(len(z))
    p_native = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    for name, a in (("z_base", z), ("I_raw", i_raw), ("terms", terms)):
        if not np.isfinite(a).all():
            raise BlockedIdentity(f"nonfinite evaluated {name}")
    recon = float(np.max(np.abs(icpt + terms.sum(axis=1) - z))) if len(z) else 0.0
    pdiff = float(np.max(np.abs(expit(z) - p_native))) if len(z) else 0.0
    if recon > 1e-9:
        raise BlockedIdentity(f"native score reconstruction {recon} > 1e-9")
    if pdiff > 1e-12:
        raise BlockedIdentity(f"alpha-one probability vs predict_proba {pdiff} > 1e-12")
    return {"z_base": z, "I_raw": i_raw, "p_native": p_native, "score_reconstruction_max_abs": recon,
            "alpha_one_probability_max_abs": pdiff, "n_pairs": len(cols)}


def profile_raw(z, I, alpha):
    a = float(alpha)
    s = np.array(z, dtype=np.float64, copy=True) if a == 1.0 else z + (a - 1.0) * I
    if not np.isfinite(s).all():
        raise BlockedIdentity("nonfinite attenuated score")
    return expit(s)



def _attempt_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    a = path / f"attempt_{len(list(path.glob('attempt_*'))) + 1:03d}"
    a.mkdir()
    return a


def _publish(path, attempt, ident, files, extra):
    write(path / "completion.json", {"state": "accepted", "identity": ident, "identity_digest": digest(ident),
                                     "attempt": attempt.name, "files": {f: filehash(attempt / f) for f in files},
                                     "published_utc": utc(), **extra})


def parent_identity(f0, row) -> dict:
    return {"f0": f0, "parent_id": row["parent_id"], "recipe": FIXED_RECIPE,
            "rows": row["membership"]["train_rows_digest"], "features": "full74",
            "seed_scheme": "v2 seed(repeat,rows,'learner'); grouped_bags purpose 'bag' 0-3; salt smart_repair_dev_v2"}


def run_new_parent(root, ledger, intake, row, f0, settings) -> dict:
    pid = row["parent_id"]
    ident = parent_identity(f0, row)
    path = root / "private/parents" / pid / "parent"
    done = accepted_clone(path, ident)
    if done is not None:
        return {"state": "reused_accepted", "key": f"{pid}/parent"}
    for a in sorted(path.glob("attempt_*")) if path.exists() else []:
        if all((a / f).exists() for f in PARENT_FILES) and read(a / "fit_check.json").get("pass"):
            _publish(path, a, ident, PARENT_FILES, {"recovered_without_refit": True})
            return {"state": "recovered_unpublished", "key": f"{pid}/parent"}
    attempt = _attempt_dir(path)
    key = f"{pid}/parent"
    rt = CloneRuntime(ledger, settings, key, {"parent_id": pid, "relationship": "full_parent",
                                              "fit_kind": "ebm_parent"})
    sets = intake.parent_sets(pid)
    try:
        model, rec = V4F.fit_on_rows(rt, intake.ds, intake.fs, row["repeat"], sets["rows"], FIXED_RECIPE,
                                     f"v6:{key}:{attempt.name}", "parent", {"arm": "V6_FIXED_PARENT", "input": "F"})
        rec.update(role="final", attempt_id=rt.attempt["attempt_id"], attempt_ordinal=rt.attempt["ordinal"])
        guards = check_model(model, FIXED_RECIPE, intake.fs.n)
        guards["weight_membership"] = weight_membership(model, len(sets["rows"]))
        _, params, _ = V4F.build(settings, intake.fs, FIXED_RECIPE, rec["seed"])
        rec["params_digest_v3_style"] = v3_params_digest(params)
        write(attempt / "fit_trace.json", rec)
        exp = row["expected_new_parent_signature"]
        sig = {k: rec.get(k) == exp[k] for k in ("rows_digest", "labels_digest", "groups_digest", "feature_digest",
                                                 "matrix_digest", "seed", "bag_seeds", "bags_digest")}
        sig["params_digest"] = rec["params_digest_v3_style"] == exp["params_digest_v3_style"]
        Xt = S3.matrix(intake.ds, intake.fs, sets["rows"])
        comp = raw_components(model, Xt)
        joblib.dump(model, attempt / "model.joblib")
        rel = joblib.load(attempt / "model.joblib")
        ser = bool(np.array_equal(positive_proba(rel, Xt), comp["p_native"]))
        chk = {"signature_match": sig, "guards": guards, "train_score_reconstruction": comp[
            "score_reconstruction_max_abs"], "train_alpha_one_probability": comp["alpha_one_probability_max_abs"],
               "serialization_reproduces_training_scores": ser, "n_pairs": comp["n_pairs"],
               "pass": bool(all(sig.values()) and ser), "utc": utc()}
        write(attempt / "fit_check.json", chk)
        if not chk["pass"]:
            raise BlockedIdentity(f"{key}: new parent signature/serialization check failed {sig}")
        _publish(path, attempt, ident, PARENT_FILES, {"attempt_id": rt.attempt["attempt_id"]})
        return {"state": "accepted", "key": key, "fit_seconds": rec["seconds"]}
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                         "fit_started": rt.attempt is not None, "utc": utc()})
        raise


def clone_identity(f0, row, j, tr, va) -> dict:
    return {"f0": f0, "parent_id": row["parent_id"], "calibration_fold": int(j), "fit_rows": array_digest(tr),
            "held_rows": array_digest(va), "recipe": FIXED_RECIPE, "features": "full74",
            "seed_scheme": "v2 seed(repeat,rows,'learner'); grouped_bags purpose 'bag' 0-3; salt smart_repair_dev_v2"}


def run_clone(root, ledger, intake, row, j, f0, settings, touched=None) -> dict:
    pid = row["parent_id"]
    sets = intake.parent_sets(pid)
    tr, va = sets["cal"][j]
    ident = clone_identity(f0, row, j, tr, va)
    key = f"{pid}/calibration/c{j}"
    path = root / "private/clones" / pid / f"c{j}"
    done = accepted_clone(path, ident)
    if done is not None:
        return {"state": "reused_accepted", "key": key}
    for a in sorted(path.glob("attempt_*")) if path.exists() else []:
        if all((a / f).exists() for f in CLONE_FILES) and read(a / "bridge.json").get("pass"):
            _publish(path, a, ident, CLONE_FILES, {"recovered_without_refit": True})
            return {"state": "recovered_unpublished", "key": key}
    attempt = _attempt_dir(path)
    rt = CloneRuntime(ledger, settings, key, {"parent_id": pid, "relationship": "calibration_clone",
                                              "calibration_fold": j, "fit_kind": "ebm_clone"})
    try:
        model, rec = V4F.fit_on_rows(rt, intake.ds, intake.fs, row["repeat"], tr, FIXED_RECIPE,
                                     f"v6:{key}:{attempt.name}", "clone", {"arm": "V6_CLONE", "input": "F"})
        rec.update(role=f"cal_{j}", attempt_id=rt.attempt["attempt_id"], attempt_ordinal=rt.attempt["ordinal"])
        guards = check_model(model, FIXED_RECIPE, intake.fs.n)
        guards["weight_membership"] = weight_membership(model, len(tr))
        _, params, _ = V4F.build(settings, intake.fs, FIXED_RECIPE, rec["seed"])
        rec["params_digest_v3_style"] = v3_params_digest(params)
        write(attempt / "fit_trace.json", rec)
        Xv = S3.matrix(intake.ds, intake.fs, va)
        comp = raw_components(model, Xv)
        bridge = {"identity": ident, "key": key, "attempt_id": rt.attempt["attempt_id"], "guards": guards,
                  "score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
                  "alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"], "n_held": int(len(va))}
        if row["category"] == "reuse_parent_new_clones_new_profiles":
            hist = _v3_fixed_parent(intake, row["repeat"], row["fold"], touched or _NullTouched())["_traces"][f"cal_{j}"]
            sci = {f: hist.get(f) == rec.get(f) for f in SCIENTIFIC_TRACE_FIELDS}
            sci["params_digest"] = hist.get("params_digest") == rec["params_digest_v3_style"]
            sci["pairs"] = sorted(map(tuple, hist["pairs"])) == sorted(map(tuple, rec["pairs"]))
            src = pd.read_parquet(REPO / row["historical_oof_path"])
            if filehash(REPO / row["historical_oof_path"]) != row["historical_oof_sha256"]:
                raise IntegrityError("historical v3 OOF changed")
            sub = src[src.cal_fold == j].sort_values("row_index")
            if not np.array_equal(sub.row_index.to_numpy(), va):
                raise IntegrityError("historical OOF rows differ from clone held rows")
            d = float(np.max(np.abs(sub.raw_oof.to_numpy() - comp["p_native"])))
            bridge.update(historical_source="v3 NAT_F_K50_B16 r2028/f4 calibration clone (same fixed recipe)",
                          trace_comparison=sci, trace_ok=all(sci.values()), raw_oof_bridge_max_abs=d,
                          pass_=bool(all(sci.values()) and d <= 1e-10))
        else:
            bridge.update(historical_source=None,
                          note="no historical same-recipe OOF export exists; native predict_proba versus "
                               "intercept+terms reconstruction recorded instead (not a historical bridge)",
                          pass_=True)
        bridge["pass"] = bridge.pop("pass_")
        pd.DataFrame({"row_index": va, "cal_fold": j, "z_base": comp["z_base"], "I_raw": comp["I_raw"],
                      "p_native": comp["p_native"]}).to_parquet(attempt / "components.parquet", index=False)
        joblib.dump(model, attempt / "model.joblib")
        if not np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xv), comp["p_native"]):
            raise IntegrityError("clone serialization does not reproduce held predictions")
        bridge["utc"] = utc()
        write(attempt / "bridge.json", bridge)
        if not bridge["pass"]:
            raise BlockedIdentity(f"{key}: historical bridge failed")
        _publish(path, attempt, ident, CLONE_FILES, {"attempt_id": rt.attempt["attempt_id"]})
        return {"state": "accepted", "key": key, "fit_seconds": rec["seconds"],
                "bridge": bridge.get("raw_oof_bridge_max_abs")}
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(),
                                         "fit_started": rt.attempt is not None, "utc": utc()})
        raise


class _NullTouched:
    def hash(self, p):
        return filehash(p)



def _cdir(root, pid):
    d = root / "private/contexts" / pid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_parent_model(root, row):
    if row["category"] == "new_parent_new_clones_new_profiles":
        path = root / "private/parents" / row["parent_id"] / "parent"
        m = read(path / "completion.json")
        mp = path / m["attempt"] / "model.joblib"
        if filehash(mp) != m["files"]["model.joblib"]:
            raise IntegrityError("new parent model hash changed")
        return joblib.load(mp), filehash(mp), str(mp.relative_to(REPO))
    mp = REPO / row["model_path"]
    if filehash(mp) != row["model_sha256"]:
        raise IntegrityError("reused parent model hash changed")
    return joblib.load(mp), row["model_sha256"], row["model_path"]


def arms_from(sel: dict) -> dict:
    return {"GLOBAL": "COMMON/alpha_1p0", "RAW_ZERO": "RAW/alpha_0p0",
            "RAW_ADAPT": KEY_OF_ALPHA[sel["RAW_ADAPT_alpha"]],
            "RAW_1SE_BASELINE": KEY_OF_ALPHA[sel["RAW_1SE_BASELINE_alpha"]]}


def _freeze(cdir, content):
    p = cdir / "scoring_freeze.json"
    if p.exists():
        old = read(p)
        strip = lambda d: {k: v for k, v in d.items() if k != "created_utc"}
        if digest(strip(old)) != digest(strip(json_roundtrip(content))):
            raise IntegrityError("existing scoring freeze differs from recomputed content")
    else:
        write(p, content)
    return filehash(p)


def run_new_context(root, ledger, intake, row, f0) -> dict:

    pid = row["parent_id"]
    cdir = _cdir(root, pid)
    if (cdir / "evaluation_receipt.json").exists():
        r = read(cdir / "evaluation_receipt.json")
        if r["scoring_freeze_sha256"] != filehash(cdir / "scoring_freeze.json"):
            raise IntegrityError("evaluation receipt lineage")
        return {"state": "reused_accepted", "parent_id": pid}
    t0 = time.perf_counter()
    ds, sets = intake.ds, intake.parent_sets(pid)
    rows = sets["rows"]
    y = ds.labels(rows)
    pieces, clones = [], []
    for j, (tr, va) in enumerate(sets["cal"]):
        path = root / "private/clones" / pid / f"c{j}"
        m = accepted_clone(path, clone_identity(f0, row, j, tr, va))
        if m is None:
            raise IntegrityError(f"{pid} clone c{j} not accepted")
        df = pd.read_parquet(path / m["attempt"] / "components.parquet")
        if not np.array_equal(df.row_index.to_numpy(), va):
            raise IntegrityError("clone component rows")
        pieces.append(df)
        clones.append({"clone": f"c{j}", "completion_sha256": filehash(path / "completion.json")})
    oof = pd.concat(pieces).sort_values("row_index", kind="mergesort").reset_index(drop=True)
    exact_cover(rows, oof.row_index.to_numpy(), pid)
    if set(oof.row_index.tolist()) & set(sets["eval"].tolist()):
        raise IntegrityError("outer evaluation row in OOF table")
    total_bridge = None
    if row["category"] == "reuse_parent_new_clones_new_profiles":
        src = pd.read_parquet(REPO / row["historical_oof_path"]).sort_values("row_index", kind="mergesort")
        if not (np.array_equal(src.row_index.to_numpy(), oof.row_index.to_numpy()) and
                np.array_equal(src.cal_fold.to_numpy(), oof.cal_fold.to_numpy())):
            raise IntegrityError("historical OOF alignment")
        total_bridge = float(np.max(np.abs(src.raw_oof.to_numpy() - oof.p_native.to_numpy())))
        if total_bridge > 1e-10:
            raise BlockedIdentity(f"assembled raw OOF bridge {total_bridge}")
    oof.to_parquet(cdir / "component_oof.parquet", index=False)
    pd.DataFrame({"row_index": rows, "label": y.astype(np.int8)}).to_parquet(cdir / "oof_labels.parquet", index=False)
    align = alignment_digest(oof)
    folds = oof.cal_fold.to_numpy()
    store = cdir / "sigmoids"
    store.mkdir(exist_ok=True)
    profiles = {}
    for pk in RAW_KEYS:
        alpha = ALPHA_OF[pk]
        raw = profile_raw(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), alpha)
        sd = array_digest(raw)
        fb, sig = [], {}
        for j in range(3):
            fm, hm = folds != j, folds == j
            key = f"{pid}/{pk}/sig/meta{j}"
            ident = {"f0": f0, "profile": pk, "parent_id": pid, "stage": f"meta{j}", "input_digest": sd,
                     "fit_rows": array_digest(oof.row_index.to_numpy()[fm]), "alignment": align,
                     "labels": array_digest(y[fm].astype(np.int8)), "clip": 1e-15,
                     "formula": "expit(-(a_*logit(clip(p))+b_))", "solver": "sklearn 1.6.1 _SigmoidCalibration"}
            s = sigmoid_fit(ledger, key, {"parent_id": pid, "profile": pk, "stage": f"meta{j}",
                                          "relationship": "meta_fold_sigmoid"}, raw[fm], y[fm], store, ident)
            held, _ = apply_sigmoid(s["calibrator"], raw[hm])
            loss, nclip = bce(y[hm], held)
            fb.append(loss)
            sig[f"meta{j}"] = {"key": key, "attempt_id": s["attempt_id"], "calibrator": s["calibrator"],
                               "held_bce": loss, "held_bce_clipped": nclip, "n_fit": int(fm.sum()),
                               "n_held": int(hm.sum()), "warnings": s["warnings"], "solver_status": s["solver_status"]}
        key = f"{pid}/{pk}/sig/final"
        ident = {"f0": f0, "profile": pk, "parent_id": pid, "stage": "final", "input_digest": sd,
                 "fit_rows": array_digest(oof.row_index.to_numpy()), "alignment": align,
                 "labels": array_digest(y.astype(np.int8)), "clip": 1e-15,
                 "formula": "expit(-(a_*logit(clip(p))+b_))", "solver": "sklearn 1.6.1 _SigmoidCalibration"}
        s = sigmoid_fit(ledger, key, {"parent_id": pid, "profile": pk, "stage": "final",
                                      "relationship": "final_sigmoid"}, raw, y, store, ident)
        cal_oof, nclip = apply_sigmoid(s["calibrator"], raw)
        cutoff, _, tpol = design_threshold(y, cal_oof, 0.9)
        sig["final"] = {"key": key, "attempt_id": s["attempt_id"], "calibrator": s["calibrator"],
                        "warnings": s["warnings"], "solver_status": s["solver_status"]}
        profiles[pk] = {"profile_key": pk, "basis": "COMMON" if alpha == 1.0 else "RAW", "alpha": alpha,
                        "raw_oof_digest": sd, "meta_fold_bce": fb, "mean_meta_bce": float(np.mean(fb)),
                        "sigmoids": sig, "cutoff": cutoff, "cutoff_repr": repr(cutoff), "train_policy": tpol,
                        "effective_slope": s["calibrator"]["effective_slope"],
                        "orientation_flag": s["calibrator"]["orientation_flag"],
                        "degenerate_flag": s["calibrator"]["degenerate_flag"], "oof_calibrated_clipped": nclip}
    tc = {"parent_id": pid, "source": "v6 new profile pipeline",
          "rows": [{"profile_key": k, "alpha": p["alpha"], "meta_fold_bce": p["meta_fold_bce"],
                    "mean_meta_bce": p["mean_meta_bce"], "label": "training_control_not_validation"}
                   for k, p in profiles.items()]}
    write(cdir / "training_controls.json", tc)
    src_hash = filehash(cdir / "training_controls.json")
    recs, stored = SEL.records_from_profiles(profiles, KEY_OF_ALPHA, src_hash)
    sel = SEL.select(recs, src_hash, stored)
    model, mhash, mpath = _load_parent_model(root, row)
    check_model(model, FIXED_RECIPE, intake.fs.n)
    content = {"kind": "v6_context_scoring_freeze", "f0": f0, "parent_id": pid, "category": row["category"],
               "created_utc": utc(), "parent_model_sha256": mhash, "parent_model_path": mpath, "clones": clones,
               "component_oof_sha256": filehash(cdir / "component_oof.parquet"), "oof_alignment_digest": align,
               "training_controls_sha256": src_hash, "profiles": profiles, "selector": sel,
               "selector_rule_sha256": filehash(Path(SEL.__file__)), "arms": arms_from(sel),
               "raw_oof_total_bridge_max_abs": total_bridge, "outer_rows_used": False}
    fz_sha = _freeze(cdir, content)

    fz = read(cdir / "scoring_freeze.json")
    if filehash(REPO / fz["parent_model_path"]) != fz["parent_model_sha256"]:
        raise IntegrityError("scoring freeze recheck failed")
    ev = sets["eval"]
    Xe = S3.matrix(ds, intake.fs, ev)
    comp = raw_components(model, Xe)
    preds = []
    for pk, p in fz["profiles"].items():
        raw = profile_raw(comp["z_base"], comp["I_raw"], p["alpha"])
        cal, _ = apply_sigmoid(p["sigmoids"]["final"]["calibrator"], raw)
        preds.append(pd.DataFrame({"profile_key": pk, "row_index": ev, "raw": raw, "calibrated": cal,
                                   "policy_positive": cal >= p["cutoff"]}))
    pd.concat(preds, ignore_index=True).to_parquet(cdir / "profile_predictions.parquet", index=False)
    pd.DataFrame({"row_index": ev, "z_base": comp["z_base"], "I_raw": comp["I_raw"], "p_native": comp["p_native"]}
                 ).to_parquet(cdir / "eval_components.parquet", index=False)
    pd.DataFrame({"row_index": ev, "label": ds.labels(ev).astype(np.int8)}).to_parquet(cdir / "eval_labels.parquet",
                                                                                      index=False)
    hist = None
    if row["category"] == "reuse_parent_new_clones_new_profiles":
        h = pd.read_parquet(REPO / _v3_fixed_parent(intake, row["repeat"], row["fold"], _NullTouched())[
            "predictions_path"])
        hist = float(np.max(np.abs(h.raw.to_numpy() - expit(comp["z_base"]))))
        if hist > 1e-12:
            raise BlockedIdentity("alpha-one outer raw differs from historical v3 parent predictions")
    rec = {"parent_id": pid, "f0": f0, "scoring_freeze_sha256": fz_sha, "source": "v6_new",
           "profile_predictions_sha256": filehash(cdir / "profile_predictions.parquet"),
           "eval_labels_sha256": filehash(cdir / "eval_labels.parquet"),
           "eval_components_sha256": filehash(cdir / "eval_components.parquet"),
           "outer_score_reconstruction_max_abs": comp["score_reconstruction_max_abs"],
           "outer_alpha_one_probability_max_abs": comp["alpha_one_probability_max_abs"],
           "historical_raw_alpha_one_max_abs": hist, "scored_after_freeze": True,
           "seconds": time.perf_counter() - t0, "completed_utc": utc()}
    write(cdir / "evaluation_receipt.json", rec)
    return {"state": "accepted", "parent_id": pid}


def run_reused_context(root, intake, row, f0) -> dict:


    pid = row["parent_id"]
    cdir = _cdir(root, pid)
    if (cdir / "evaluation_receipt.json").exists():
        r = read(cdir / "evaluation_receipt.json")
        if r["scoring_freeze_sha256"] != filehash(cdir / "scoring_freeze.json"):
            raise IntegrityError("evaluation receipt lineage")
        return {"state": "reused_accepted", "parent_id": pid}
    v5d = V5_ROOT / row["v5_parent_dir"]
    for n, h in row["v5_files"].items():
        if filehash(v5d / n) != h:
            raise IntegrityError(f"v5 {n} changed since intake")
    v5fz = read(v5d / "parent_freeze.json")
    profiles = {k: v5fz["profiles"][k] for k in RAW_KEYS}
    for k, p in profiles.items():
        if float(p["alpha"]) != ALPHA_OF[k]:
            raise IntegrityError("v5 profile alpha mismatch")
    src_hash = row["v5_files"]["parent_freeze.json"]
    recs, stored = SEL.records_from_profiles(profiles, KEY_OF_ALPHA, src_hash)
    sel = SEL.select(recs, src_hash, stored)
    if sel["RAW_ADAPT_alpha"] != float(v5fz["selection"]["RAW"]["selected_alpha"]):
        raise IntegrityError("RAW_ADAPT does not reproduce the v5 RAW selection")
    v5p = pd.read_parquet(v5d / "profile_predictions.parquet")
    ev = intake.parent_sets(pid)["eval"]
    lab = pd.read_parquet(v5d / "eval_labels.parquet")
    y = intake.ds.labels(ev).astype(np.int8)
    if not (np.array_equal(lab.row_index.to_numpy(), ev) and np.array_equal(lab.label.to_numpy(), y)):
        raise IntegrityError("v5 eval labels differ from intake")
    content = {"kind": "v6_context_scoring_freeze", "f0": f0, "parent_id": pid, "category": row["category"],
               "created_utc": utc(), "parent_model_sha256": row["model_sha256"], "parent_model_path": row["model_path"],
               "v5_parent_freeze_sha256": src_hash, "v5_F2_sha256": row["v5_F2_sha256"],
               "v5_clones": row["v5_clones"], "training_controls_sha256": src_hash,
               "profiles": {k: {kk: p[kk] for kk in ("profile_key", "basis", "alpha", "meta_fold_bce", "mean_meta_bce",
                                                    "sigmoids", "cutoff", "cutoff_repr", "effective_slope",
                                                    "orientation_flag", "degenerate_flag")} for k, p in profiles.items()},
               "selector": sel, "selector_rule_sha256": filehash(Path(SEL.__file__)), "arms": arms_from(sel),
               "outer_rows_used": False, "reuse": "v5 profiles, calibrators and cutoffs aliased; no refit"}
    fz_sha = _freeze(cdir, content)
    sub = v5p[v5p.profile_key.isin(RAW_KEYS)][["profile_key", "row_index", "raw", "calibrated", "policy_positive"]]
    sub = sub.reset_index(drop=True)
    for k in RAW_KEYS:
        s = sub[sub.profile_key == k]
        if not np.array_equal(s.row_index.to_numpy(), ev):
            raise IntegrityError(f"v5 {k} prediction rows differ")
        if not np.array_equal(s.policy_positive.to_numpy(), s.calibrated.to_numpy() >= profiles[k]["cutoff"]):
            raise IntegrityError(f"v5 {k} policy differs from its frozen cutoff")
    sub.to_parquet(cdir / "profile_predictions.parquet", index=False)
    pd.DataFrame({"row_index": ev, "label": y}).to_parquet(cdir / "eval_labels.parquet", index=False)
    rec = {"parent_id": pid, "f0": f0, "scoring_freeze_sha256": fz_sha, "source": "v5_alias",
           "v5_profile_predictions_sha256": row["v5_files"]["profile_predictions.parquet"],
           "profile_predictions_sha256": filehash(cdir / "profile_predictions.parquet"),
           "eval_labels_sha256": filehash(cdir / "eval_labels.parquet"), "scored_after_freeze": True,
           "model_inference": False, "fits": 0, "completed_utc": utc()}
    write(cdir / "evaluation_receipt.json", rec)
    return {"state": "accepted", "parent_id": pid}
