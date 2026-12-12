




from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.cells import TIE_TOL, select_candidate
from ecg_smart_interactions.estimators import apply_sigmoid, ebm_reconstruct_check, fit_sigmoid, positive_proba
from ecg_smart_reciprocal.metrics import apply_policy, design_threshold, metric_values

from .core import (HGB4_SOURCE, METRICS, REPO, ROOT, V1_ROOT, IntegrityError, S3, array_digest, digest, filehash, json_safe,
                   read, write)

FINAL_SPECS = {
    "NAT_F_ADAPT": {"family": "native_adaptive", "input": "F", "role": "primary"},
    "NAT_C_ADAPT": {"family": "native_adaptive", "input": "C", "role": "input ablation"},
    "NAT_F_K10_B16": {"family": "native_fixed_from_adaptive", "input": "F", "role": "fixed-capacity secondary",
                      "parent": "NAT_F_ADAPT", "capacity": (10, 16)},
    "ADD_F": {"family": "additive", "input": "F", "role": "main-effect control"},
    "HGB24_F": {"family": "hgb24", "input": "F", "role": "expanded-search comparator"},
    "HGB24_C": {"family": "hgb24", "input": "C", "role": "compact expanded comparator"},
    "HGB4_F": {"family": "hgb4_reuse", "input": "F", "role": "primary comparator"},
    "HGB4_C": {"family": "hgb4_reuse", "input": "C", "role": "compact historical comparator"},
}
FILES = ("result.json", "fits.json", "calibration_oof.parquet", "derivation_scores.parquet", "model.joblib",
         "calibrator.json")



def candidates(settings, family):

    out = []
    if family == "native_adaptive":
        for cp, (k, b) in enumerate(settings.capacities):
            for ri, c in enumerate(settings.reg_grid):
                out.append({"position": len(out), "capacity_position": cp, "k": k, "bins": b, "reg_position": ri,
                            "recipe": {"kind": "ebm", "k": k, "bins": b, **c}})
    elif family == "additive":
        for ri, c in enumerate(settings.reg_grid):
            out.append({"position": ri, "capacity_position": None, "k": 0, "bins": 16, "reg_position": ri,
                        "recipe": {"kind": "ebm", "k": 0, "bins": 16, **c}})
    elif family == "hgb24":
        for ci, c in enumerate(settings.hgb_grid):
            out.append({"position": ci, "capacity_position": None, "k": None, "bins": None, "reg_position": ci,
                        "recipe": {"kind": "hgb", **c}})
    else:
        raise ValueError(family)
    return out


def build(settings, fs, recipe, model_seed):
    if recipe["kind"] == "hgb":
        cand = {k: recipe[k] for k in ("max_leaf_nodes", "l2_regularization", "min_samples_leaf")}
        params = settings.hgb_params(cand, model_seed)
        return S3.build_hgb(params), params, "hgb"
    cand = {"max_bins": recipe["max_bins"], "reg_lambda": recipe["reg_lambda"]}
    params = settings.reg_params(fs.n, cand, int(recipe["k"]), int(recipe["bins"]), model_seed)
    if not isinstance(params["interactions"], int):
        raise IntegrityError("native/additive recipes must pass integer interactions")
    return S3.build_ebm(params), params, ("native" if recipe["k"] > 0 else "additive")


def fit_on_rows(rt, ds, fs, repeat, rows, recipe, fit_id, kind, meta):

    rows = np.sort(np.asarray(rows, dtype=np.int64))
    X, y = S3.matrix(ds, fs, rows), ds.labels(rows)
    if y.min() == y.max():
        raise IntegrityError(f"single-class fitting subset {kind}")
    s = S3.seed(repeat, rows, "learner")
    model, params, family = build(rt.settings, fs, recipe, s)
    bags = None if family == "hgb" else S3.grouped_bags(y, ds.groups_of(rows), repeat, rows)
    rec = rt.fit(model, X, y, bags, fit_id, kind, meta)
    struct = S3.check_structure(model, fs, family, int(recipe.get("k") or 0))
    rec.update(S3.subset_trace(ds, fs, rows, X, y))
    rec.update(recipe=recipe, seed=s, seed_scheme="v2 seed(repeat,rows,'learner')",
               params_digest=digest(json_safe({k: v for k, v in params.items() if k != "random_state"})),
               pairs=struct["pairs"], n_pairs=struct["n_pairs"], nonzero_pairs=struct["nonzero_pairs"],
               integer_interactions=(params.get("interactions") if family != "hgb" else None))
    if bags is not None:
        rec["bag_seeds"] = [S3.seed(repeat, rows, "bag", b) for b in range(bags.shape[1])]
        rec["stopping"] = S3.stopping_summary(model, fs.n, struct["n_pairs"], params["max_rounds"])
    return model, rec



def validate_inner(inner: pd.DataFrame, cand_list, n_folds=3):

    need = {(c["position"], j) for c in cand_list for j in range(n_folds)}
    got = list(zip(inner.candidate_position.astype(int), inner.inner_fold.astype(int)))
    if len(got) != len(set(got)):
        raise IntegrityError("duplicated candidate/fold rows in inner scores")
    if set(got) != need:
        raise IntegrityError("inner scores missing candidate/fold rows")
    if not np.isfinite(inner[["pauc", "ap", "bce"]].to_numpy(dtype=float)).all():
        raise IntegrityError("nonfinite inner metric")
    return True


def means(inner: pd.DataFrame, positions=None) -> pd.DataFrame:
    sub = inner if positions is None else inner[inner.candidate_position.isin(positions)]
    return (sub.groupby("candidate_position").agg(mean_pauc=("pauc", "mean"), mean_ap=("ap", "mean"),
                                                  mean_bce=("bce", "mean"), n_folds=("pauc", "size")).reset_index())


def select(family, inner, cand_list, capacities=None, capacity=None):

    validate_inner(inner, cand_list)
    if family == "native_adaptive" or capacity is not None:
        stage1 = []
        for cp, (k, b) in enumerate(capacities):
            pos = [c["position"] for c in cand_list if c["capacity_position"] == cp]
            m = means(inner, pos)
            m = m.assign(candidate_position=[next(c["reg_position"] for c in cand_list if c["position"] == p)
                                             for p in m.candidate_position])
            stage1.append({"arm": f"K{k}_B{b}", "inner_means": m.to_dict("records")})
        if capacity is not None:
            cp = capacities.index(tuple(capacity))
            w = select_candidate(pd.DataFrame(stage1[cp]["inner_means"]), TIE_TOL)
            pos = next(c["position"] for c in cand_list if c["capacity_position"] == cp and c["reg_position"] == w)
            return pos, {"rule": "stage-1 winner within the fixed capacity", "capacity_position": cp,
                         "winner_reg_position": int(w), "stage1": stage1[cp],
                         "ties": S3.tie_summary(pd.DataFrame(stage1[cp]["inner_means"]))}
        choice = S3.adaptive_choice(stage1, TIE_TOL)
        cp = choice["capacity_position"]
        w = choice["stage2_table"][cp]["winner_candidate"]
        pos = next(c["position"] for c in cand_list if c["capacity_position"] == cp and c["reg_position"] == w)
        return pos, {"rule": "v3 two-stage: within-capacity winner, then among six winners in capacity order",
                     "capacity_position": cp, "winner_reg_position": int(w), "stage1": stage1,
                     "stage2": choice["stage2_table"], "stage2_ties": choice["stage2_ties"]}
    m = means(inner)
    pos = select_candidate(m, TIE_TOL)
    return int(pos), {"rule": "select_candidate pAUC/AP/BCE/order", "means": m.to_dict("records"),
                      "ties": S3.tie_summary(m)}



def final_identity(frozen, arm, repeat, fs, sets, settings_digest):
    return {"freeze": frozen, "arm": arm, "repeat": int(repeat), "input": fs.input_id, "names": fs.digest,
            "rows": array_digest(sets["rows"]), "inner": [array_digest(t) for t, _ in sets["inner"]],
            "cal": [array_digest(t) for t, _ in sets["cal"]], "settings": settings_digest}


def completed(path: Path, ident):
    p = path / "completion.json"
    if not p.exists():
        return None
    m = read(p)
    if m["identity"] != ident:
        raise IntegrityError(f"resume identity mismatch at {path}")
    if m["state"] == "aliased_verified":
        return m
    d = path / m["attempt"]
    for f, h in m["files"].items():
        if not (d / f).exists() or filehash(d / f) != h:
            raise IntegrityError(f"completed artifact missing or changed: {d / f}")
    return m


def new_attempt(path: Path, max_attempts):
    path.mkdir(parents=True, exist_ok=True)
    tries = sorted(path.glob("attempt_*"))
    if len(tries) >= max_attempts:
        raise IntegrityError(f"attempt limit reached at {path}")
    a = path / f"attempt_{len(tries) + 1:03d}"
    a.mkdir()
    return a


def calibrate_and_fit(rt, ds, fs, repeat, sets, recipe, prefix, traces, attempt, meta, kind="final"):
    t0 = time.perf_counter()
    pieces = []
    for j, (tr, va) in enumerate(sets["cal"]):
        model, rec = fit_on_rows(rt, ds, fs, repeat, tr, recipe, f"{prefix}:cal_{j}", kind, meta)
        rec["role"] = f"cal_{j}"
        traces.append(rec)
        write(attempt / "fits.json", traces)
        pieces.append(pd.DataFrame({"row_index": va, "raw_oof": positive_proba(model, S3.matrix(ds, fs, va)),
                                    "cal_fold": j}))
    oof = pd.concat(pieces).sort_values("row_index").reset_index(drop=True)
    rows = np.sort(np.asarray(sets["rows"], dtype=np.int64))
    if not np.array_equal(oof.row_index.to_numpy(), rows):
        raise IntegrityError("calibration OOF must cover the parent exactly once")
    y = ds.labels(rows)
    cal = fit_sigmoid(oof.raw_oof.to_numpy(), y)
    oof["calibrated_oof"] = apply_sigmoid(cal, oof.raw_oof.to_numpy())[0]
    cutoff, _, policy = design_threshold(y, oof.calibrated_oof.to_numpy(), 0.9)
    oof.to_parquet(attempt / "calibration_oof.parquet", index=False)
    cal_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    model, rec = fit_on_rows(rt, ds, fs, repeat, rows, recipe, f"{prefix}:final", kind, meta)
    rec["role"] = "final"
    traces.append(rec)
    write(attempt / "fits.json", traces)
    final_seconds = time.perf_counter() - t1
    X = S3.matrix(ds, fs, rows)
    raw = positive_proba(model, X)
    calp = apply_sigmoid(cal, raw)[0]
    joblib.dump(model, attempt / "model.joblib")
    reloaded = joblib.load(attempt / "model.joblib")
    if not np.array_equal(positive_proba(reloaded, X), raw):
        raise IntegrityError("serialized final model does not reproduce derivation scores exactly")
    pd.DataFrame({"row_index": rows, "raw": raw, "calibrated": calp,
                  "policy_positive": calp >= cutoff}).to_parquet(attempt / "derivation_scores.parquet", index=False)
    write(attempt / "calibrator.json", {**{k: cal[k] for k in cal}, "cutoff": cutoff,
                                        "cutoff_repr": repr(cutoff), "policy_rule": policy["rule"]})
    controls = {"view_note": "training controls: selection and sigmoid used parent/OOF labels; not generalization",
                "raw_oof": metric_values(y, oof.raw_oof.to_numpy()),
                "calibrated_oof": metric_values(y, oof.calibrated_oof.to_numpy()),
                "train_policy_oof": policy, "in_sample_final_raw": metric_values(y, raw)}
    return model, rec, cal, cutoff, controls, {"calibration_stage": cal_seconds, "final_fit_stage": final_seconds}


def term_summary(model, fs, family):
    if family.startswith("hgb"):
        preds = model._predictors
        nodes = sum(len(p[0].nodes) for p in preds)
        leaves = sum(int(p[0].nodes["is_leaf"].sum()) for p in preds)
        return {"n_iter": int(model.n_iter_), "n_trees": len(preds), "total_nodes": int(nodes),
                "total_leaves": int(leaves), "n_features": int(model.n_features_in_)}
    t = S3.ebm_terms(model)
    cells = int(sum(np.asarray(s).size for s in model.term_scores_))
    pair_cells = int(sum(np.asarray(s).size for tf, s in zip(model.term_features_, model.term_scores_) if len(tf) == 2))
    return {"n_main": len(t["mains"]), "n_pairs": len(t["pairs"]), "nonzero_mains": t["nonzero_mains"],
            "nonzero_pairs": t["nonzero_pairs"], "total_cells": cells, "pair_cells": pair_cells,
            "pairs": [list(p) for p in t["pairs"]], "pair_names": fs.pair_names(t["pairs"]),
            "n_features": int(model.n_features_in_)}


def run_final(rt, intake, arm, repeat, verbose=True):

    spec = FINAL_SPECS[arm]
    family = spec["family"]
    ds, fs, sets = intake.ds, intake.fs(spec["input"]), intake.final_sets(repeat)
    settings = rt.settings
    cand_list = candidates(settings, family)
    sdig = digest(json_safe([c["recipe"] for c in cand_list]))
    ident = final_identity(rt.frozen, arm, repeat, fs, sets, sdig)
    path = rt.root / "private" / "final" / arm / f"r{repeat}"
    prior = completed(path, ident)
    if prior is not None:
        return prior
    attempt = new_attempt(path, rt.max_attempts)
    prefix = f"final:{arm}:r{repeat}:{attempt.name}"
    meta = {"arm": arm, "input": fs.input_id}
    traces, scores = [], []
    t0 = time.perf_counter()
    try:
        for c in cand_list:
            for j, (tr, va) in enumerate(sets["inner"]):
                model, rec = fit_on_rows(rt, ds, fs, repeat, tr, c["recipe"], f"{prefix}:inner_{c['position']}_{j}",
                                         "final", meta)
                rec.update(role=f"inner_{c['position']}_{j}", candidate_position=c["position"])
                traces.append(rec)
                write(attempt / "fits.json", traces)
                m = metric_values(ds.labels(va), positive_proba(model, S3.matrix(ds, fs, va)))
                scores.append({"candidate_position": c["position"], "capacity_position": c["capacity_position"],
                               "reg_position": c["reg_position"], "k": c["k"], "bins": c["bins"],
                               "recipe": json.dumps(c["recipe"], sort_keys=True), "inner_fold": j,
                               "fit_id": rec["fit_id"], "rows_digest": rec["rows_digest"], "n_val": len(va),
                               "val_events": int(ds.labels(va).sum()), **{k: m[k] for k in METRICS}})
        inner = pd.DataFrame(scores)
        inner.to_csv(attempt / "inner_scores.csv", index=False)
        inner_seconds = time.perf_counter() - t0
        pos, evidence = select(family, inner, cand_list, settings.capacities)
        recipe = cand_list[pos]["recipe"]
        model, rec, cal, cutoff, controls, timing = calibrate_and_fit(rt, ds, fs, repeat, sets, recipe, prefix,
                                                                      traces, attempt, meta)
        expected = len(cand_list) * 3 + 4
        if len(traces) != expected:
            raise IntegrityError(f"{arm}: {len(traces)} fits, expected {expected}")
        result = {"arm": arm, "repeat": repeat, "role": spec["role"], "family": family, "input": fs.input_id,
                  "identity": ident, "identity_digest": digest(ident), "selected_position": pos,
                  "selected_recipe": recipe, "selection": evidence, "calibration": cal, "cutoff": cutoff,
                  "controls": controls, "terms": term_summary(model, fs, family),
                  "model_bytes": (attempt / "model.joblib").stat().st_size,
                  "reconstruction_error": ebm_reconstruct_check(model, S3.matrix(ds, fs, sets["rows"]))
                  if family != "hgb24" else None,
                  "fits": len(traces), "fit_seconds": float(sum(t["seconds"] for t in traces)),
                  "timing": {"inner_stage": inner_seconds, **timing, "task_wall": time.perf_counter() - t0},
                  "warnings": sorted({w for t in traces for w in t["warnings"]}), "alias": None, "recovery": None,
                  "synthetic": settings.synthetic}
        write(attempt / "result.json", result)
        files = list(FILES) + ["inner_scores.csv"]
        comp = {"state": "completed_verified", "identity": ident, "attempt": attempt.name,
                "files": {f: filehash(attempt / f) for f in files}}
        write(path / "completion.json", comp)
        if verbose:
            print(f"FINAL {arm} r{repeat} selected={pos} {recipe}", flush=True)
        return comp
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(), "fits": len(traces)})
        raise


def run_fixed_from_adaptive(rt, intake, arm, repeat, verbose=True):


    spec = FINAL_SPECS[arm]
    parent = spec["parent"]
    ds, fs, sets = intake.ds, intake.fs(spec["input"]), intake.final_sets(repeat)
    settings = rt.settings
    cand_list = candidates(settings, "native_adaptive")
    sdig = digest(json_safe([c["recipe"] for c in cand_list]))
    ident = final_identity(rt.frozen, arm, repeat, fs, sets, sdig)
    ppath = rt.root / "private" / "final" / parent / f"r{repeat}"
    pident = final_identity(rt.frozen, parent, repeat, fs, sets, sdig)
    pcomp = completed(ppath, pident)
    if pcomp is None:
        raise IntegrityError("parent adaptive entry incomplete")
    path = rt.root / "private" / "final" / arm / f"r{repeat}"
    prior = completed(path, ident)
    if prior is not None:
        return prior
    pdir = ppath / pcomp["attempt"]
    pres = read(pdir / "result.json")
    inner = pd.read_csv(pdir / "inner_scores.csv")
    pos, evidence = select("native_fixed", inner, cand_list, settings.capacities, capacity=spec["capacity"])
    recipe = cand_list[pos]["recipe"]
    shared = inner[inner.capacity_position == cand_list[pos]["capacity_position"]][["candidate_position",
                                                                                     "inner_fold", "fit_id"]]
    shared_ref = {"parent_completion": str((ppath / "completion.json").relative_to(rt.root)),
                  "parent_completion_sha256": filehash(ppath / "completion.json"),
                  "shared_inner_fit_ids": shared.fit_id.tolist(), "n_shared_inner_fits": int(len(shared))}
    same = (pres["selected_position"] == pos and pres["selected_recipe"] == recipe)
    if same:
        alias = {"state": "aliased_verified", "identity": ident, "alias_of": parent, "repeat": repeat,
                 "source_completion": str((ppath / "completion.json").relative_to(rt.root)),
                 "source_completion_sha256": filehash(ppath / "completion.json"),
                 "source_attempt": pcomp["attempt"], "source_files": pcomp["files"], "selected_position": pos,
                 "selected_recipe": recipe, "selection": evidence, "shared_inner": shared_ref,
                 "equivalence": {"rows": True, "cal_folds": True, "seeds": "row-derived, identical rows",
                                 "recipe": recipe, "code_runtime": "same F0"},
                 "new_fits": 0}
        write(path / "alias.json", alias)
        write(path / "completion.json", alias)
        if verbose:
            print(f"FINAL {arm} r{repeat} ALIAS of {parent}", flush=True)
        return alias
    attempt = new_attempt(path, rt.max_attempts)
    prefix = f"final:{arm}:r{repeat}:{attempt.name}"
    meta = {"arm": arm, "input": fs.input_id}
    traces = []
    t0 = time.perf_counter()
    try:
        model, rec, cal, cutoff, controls, timing = calibrate_and_fit(rt, ds, fs, repeat, sets, recipe, prefix,
                                                                      traces, attempt, meta)
        if len(traces) != 4:
            raise IntegrityError("fixed arm needs 4 own fits")
        result = {"arm": arm, "repeat": repeat, "role": spec["role"], "family": spec["family"], "input": fs.input_id,
                  "identity": ident, "identity_digest": digest(ident), "selected_position": pos,
                  "selected_recipe": recipe, "selection": evidence, "shared_inner": shared_ref,
                  "calibration": cal, "cutoff": cutoff, "controls": controls,
                  "terms": term_summary(model, fs, "native"), "model_bytes": (attempt / "model.joblib").stat().st_size,
                  "reconstruction_error": ebm_reconstruct_check(model, S3.matrix(ds, fs, sets["rows"])),
                  "fits": len(traces), "fit_seconds": float(sum(t["seconds"] for t in traces)),
                  "timing": {**timing, "task_wall": time.perf_counter() - t0},
                  "warnings": sorted({w for t in traces for w in t["warnings"]}), "alias": None, "recovery": None,
                  "synthetic": settings.synthetic}
        write(attempt / "result.json", result)
        comp = {"state": "completed_verified", "identity": ident, "attempt": attempt.name,
                "files": {f: filehash(attempt / f) for f in FILES}}
        write(path / "completion.json", comp)
        if verbose:
            print(f"FINAL {arm} r{repeat} own fits selected={pos}", flush=True)
        return comp
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(), "fits": len(traces)})
        raise



def hgb4_bridge(intake, arm, repeat):




    from ecg_smart_interactions.core import derive_seed, scientific_code_digest
    src = HGB4_SOURCE[arm]
    ds = intake.ds
    fs = intake.fs("F" if arm == "HGB4_F" else "C")
    rec = {"arm": arm, "repeat": repeat, "historical_arm": src, "checks": {}}
    try:
        st = read(V1_ROOT / "state/state.json")["tasks"][f"F|r{repeat}|{src}"]
        fr = read(V1_ROOT / "external/freeze_receipt.json")
        entry = [e for e in fr["final_models"] if e["arm"] == src and e["repeat"] == repeat]
        if st["state"] != "completed" or len(entry) != 1 or entry[0]["dir"] != st["result"]["dir"]:
            return "integrity_block", {**rec, "error": "v1 state/freeze inventory disagree"}
        entry = entry[0]
        d = V1_ROOT / st["result"]["dir"]
        res = read(d / "result.json")
        c = rec["checks"]
        c["result_identity"] = res["identity"] == entry["identity"] == st["result"]["identity"]
        c["calibration_metadata"] = (res["calibration"] == entry["calibration"] and
                                     res["threshold"]["cutoff"] == entry["cutoff"])
        c["calibrator_file"] = filehash(d / "calibrator.json") == entry["calibrator_sha256"]
        cj = read(d / "calibrator.json")
        c["calibrator_values"] = (cj["a_"] == res["calibration"]["a_"] and cj["b_"] == res["calibration"]["b_"]
                                  and cj["cutoff"] == entry["cutoff"])
        c["scientific_code_unchanged"] = scientific_code_digest() == fr["scientific_code"]
        c["derivation_hash"] = fr["derivation_sha256"] == intake.cfg["data"]["derivation_sha256"]
        man = read(V1_ROOT / "intake/feature_manifest.json")
        c["feature_order"] = list(man["full"]) == list(ds.full) and list(man["compact"]) == list(ds.compact)
        sets = intake.final_sets(repeat)
        fits = read(d / "fits.json")
        kinds = {f"inner_c{ci}_f{j}": sets["inner"][j][0] for ci in range(4) for j in range(3)}
        kinds.update({f"calibration_clone_{j}": sets["cal"][j][0] for j in range(3)})
        kinds["final_refit"] = sets["rows"]
        c["fit_coverage"] = sorted(f["kind"] for f in fits) == sorted(kinds)
        c["fit_rows"] = all(f["rows_digest"] == array_digest(np.sort(kinds[f["kind"]])) for f in fits)
        c["fit_seeds_v1_scheme"] = all(f["seed"] == derive_seed(repeat, kinds[f["kind"]], "final_learner") for f in fits)
        hist_grid = intake.v1cfg["hgb"]["grid_order"]
        c["recipe_four_candidates"] = all(f["candidate"] in hist_grid for f in fits) and \
            res["selected_candidate"] == hist_grid[res["selected_position"]]
        inner = pd.read_csv(d / "inner_scores.csv")
        m = (inner.groupby("candidate_position").agg(mean_pauc=("pauc", "mean"), mean_ap=("ap", "mean"),
                                                     mean_bce=("bce", "mean")).reset_index())
        c["selection_recomputed"] = select_candidate(m) == res["selected_position"] and len(inner) == 12
        oof = pd.read_parquet(d / "oof.parquet").sort_values("row_index")
        c["oof_coverage"] = np.array_equal(oof.row_index.to_numpy(), np.sort(sets["rows"]))
        y = ds.labels(np.sort(sets["rows"]))
        refit = fit_sigmoid(oof.raw_oof.to_numpy(), y)
        c["calibrator_refit_abs"] = float(max(abs(refit["a_"] - res["calibration"]["a_"]),
                                              abs(refit["b_"] - res["calibration"]["b_"])))
        c["calibrator_refit"] = c["calibrator_refit_abs"] <= 1e-12
        cut, _, _ = design_threshold(y, apply_sigmoid(res["calibration"], oof.raw_oof.to_numpy())[0], 0.9)
        c["threshold_recomputed"] = cut == entry["cutoff"]
        payload_ok = (d / "model.joblib").exists() and filehash(d / "model.joblib") == entry["model_sha256"] == res["model_sha256"]
        c["model_payload_hash"] = payload_ok
        identity_ok = all(v is True for k, v in c.items() if k not in ("model_payload_hash", "calibrator_refit_abs"))
        if not identity_ok:
            return "integrity_block", {**rec, "error": "historical identity check failed"}
        if not payload_ok:
            return "recovery_eligible", {**rec, "reason": "model payload missing or hash mismatch with intact identity"}
        try:
            model = joblib.load(d / "model.joblib")
            X = S3.matrix(ds, fs, np.sort(sets["rows"]))
            raw = positive_proba(model, X)
            c["deserialize_and_score_derivation"] = bool(np.isfinite(raw).all() and int(model.n_features_in_) == fs.n)
        except Exception as exc:
            return "recovery_eligible", {**rec, "reason": f"payload unusable: {exc!r}"}
        if not c["deserialize_and_score_derivation"]:
            return "recovery_eligible", {**rec, "reason": "payload scores invalid"}
        rec.update(source_dir=str(d.relative_to(REPO)), model_sha256=entry["model_sha256"],
                   calibrator_sha256=entry["calibrator_sha256"], calibration=res["calibration"], cutoff=entry["cutoff"],
                   cutoff_repr=repr(entry["cutoff"]), historical_identity=res["identity"],
                   selected_candidate=res["selected_candidate"], selected_position=res["selected_position"],
                   v1_freeze_receipt_sha256=filehash(V1_ROOT / "external/freeze_receipt.json"),
                   v1_state_sha256=filehash(V1_ROOT / "state/state.json"),
                   seed_scheme="v1 derive_seed(repeat, rows, 'final_learner') with campaign salt smart_interactions_v1",
                   input=fs.input_id, n_features=fs.n, model_bytes=(d / "model.joblib").stat().st_size,
                   terms=term_summary(model, fs, "hgb"))
        return "historical_reuse_verified", rec
    except Exception as exc:
        return "integrity_block", {**rec, "error": repr(exc), "trace": traceback.format_exc()}


def publish_hgb4(root, frozen, arm, repeat, status, rec):
    path = Path(root) / "private" / "final" / arm / f"r{repeat}"
    path.mkdir(parents=True, exist_ok=True)
    ident = {"freeze": frozen, "arm": arm, "repeat": int(repeat), "historical": rec.get("historical_identity")}
    body = {"state": status, "identity": ident, **json_safe(rec)}
    write(path / "historical_reuse.json", body)
    if status == "historical_reuse_verified":
        write(path / "completion.json", body)
    return body


def run_hgb4_recovery(intake, arm, repeat, root, frozen):


    from ecg_smart_interactions import cells as v1cells
    sets = intake.final_sets(repeat)
    src = HGB4_SOURCE[arm]
    out = Path(root) / "private" / "final" / arm / f"r{repeat}" / "recovery"
    out.mkdir(parents=True, exist_ok=True)
    ident = {"freeze": frozen, "arm": arm, "repeat": int(repeat), "recovery_of": src}
    task = {"experiment": "E7", "arm": src, "repeat": repeat, "fold": None, "half": None,
            "fit_rows": sets["rows"], "eval_rows": None, "inner": sets["inner"], "cal": sets["cal"],
            "fixed_recipe": None, "ident": {"runtime_key": None, "screening_code": None, "config_sha256": None},
            "identity": digest(ident), "parent": None}
    res = v1cells.run_cell(intake.ds, intake.v1cfg, task, out)
    return {"state": "recovered_verified", "identity": ident, "dir": str(out.relative_to(root)), "result": res}
