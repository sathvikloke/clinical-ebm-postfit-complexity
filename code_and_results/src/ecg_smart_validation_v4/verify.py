
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from ecg_smart_capacity_v3.verify import check_bags
from ecg_smart_interactions.estimators import apply_sigmoid, fit_sigmoid, positive_proba
from ecg_smart_reciprocal.metrics import design_threshold, metric_values

from .core import (FINAL_ARMS, FOLDS, HALVES, METRICS, REPEATS, STAB_ARMS, IntegrityError, S3, array_digest,
                   filehash, read)
from .final import FINAL_SPECS, candidates, completed, final_identity, hgb4_bridge, select
from .stability import stability_recipes


def _check(records, cid, ok, observed=None, scope=None):
    records.append({"check": cid, "status": "PASS" if ok else "FAIL", "observed": observed, "scope": scope})
    return ok


def check_fit_traces(ds, fs, traces, permitted, repeat, family, k=None):

    roles = sorted(t["role"] for t in traces)
    if roles != sorted(permitted):
        raise IntegrityError(f"fit roles differ: {sorted(set(roles) ^ set(permitted))[:5]}")
    for t in traces:
        rows = np.sort(np.asarray(permitted[t["role"]], dtype=np.int64))
        y = ds.labels(rows)
        if (t["rows_digest"], t["labels_digest"], t["groups_digest"]) != (
                array_digest(rows), array_digest(y.astype(np.int8)), array_digest(ds.groups_of(rows))):
            raise IntegrityError(f"{t['fit_id']}: rows/labels/groups differ from permitted subset")
        if t["feature_digest"] != fs.digest or t["n_features_fitted"] != fs.n or \
                t["matrix_digest"] != array_digest(S3.matrix(ds, fs, rows)):
            raise IntegrityError(f"{t['fit_id']}: feature/matrix identity")
        if t["seed"] != S3.seed(repeat, rows, "learner"):
            raise IntegrityError(f"{t['fit_id']}: learner seed")
        if t["recipe"]["kind"] == "ebm":
            if not isinstance(t["integer_interactions"], int) or t["integer_interactions"] != t["recipe"]["k"]:
                raise IntegrityError(f"{t['fit_id']}: native selection must be integer k inside this fit")
            if t["n_pairs"] != t["recipe"]["k"]:
                raise IntegrityError(f"{t['fit_id']}: pair count {t['n_pairs']} != k")
            check_bags(ds, rows, repeat, t["bags_digest"])
        elif t["bags_digest"] is not None:
            raise IntegrityError("HGB fit should carry no EBM bags")
    return True


def verify_calibration_chain(ds, fs, d, res, rows):
    oof = pd.read_parquet(d / "calibration_oof.parquet").sort_values("row_index")
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    if not np.array_equal(oof.row_index.to_numpy(), rows):
        raise IntegrityError("calibration OOF coverage")
    y = ds.labels(rows)
    refit = fit_sigmoid(oof.raw_oof.to_numpy(), y)
    err = max(abs(refit["a_"] - res["calibration"]["a_"]), abs(refit["b_"] - res["calibration"]["b_"]))
    if err > 1e-12:
        raise IntegrityError(f"calibrator refit differs by {err}")
    cut, _, _ = design_threshold(y, apply_sigmoid(res["calibration"], oof.raw_oof.to_numpy())[0], 0.9)
    if cut != res["cutoff"]:
        raise IntegrityError("threshold reconstruction differs")
    cj = read(d / "calibrator.json")
    if cj["a_"] != res["calibration"]["a_"] or cj["b_"] != res["calibration"]["b_"] or cj["cutoff"] != res["cutoff"]:
        raise IntegrityError("calibrator.json differs from result")
    return float(err)


def verify_final(intake, root, frozen, settings, arm, repeat):
    spec = FINAL_SPECS[arm]
    ds, fs, sets = intake.ds, intake.fs(spec["input"]), intake.final_sets(repeat)
    path = root / "private" / "final" / arm / f"r{repeat}"
    if spec["family"] == "hgb4_reuse":
        status, rec = hgb4_bridge(intake, arm, repeat)
        if status != "historical_reuse_verified":
            raise IntegrityError(f"HGB4 bridge: {status}")
        saved = read(path / "completion.json")
        if saved["model_sha256"] != rec["model_sha256"] or saved["cutoff"] != rec["cutoff"]:
            raise IntegrityError("historical reuse receipt differs from re-bridge")
        return {"disposition": "historical_reuse_verified", "fits": 0}
    fam = "native_adaptive" if spec["family"] == "native_fixed_from_adaptive" else spec["family"]
    cand_list = candidates(settings, fam)
    from .core import digest, json_safe
    ident = final_identity(frozen, arm, repeat, fs, sets, digest(json_safe([c["recipe"] for c in cand_list])))
    comp = completed(path, ident)
    if comp is None:
        raise IntegrityError("missing completion")
    if comp["state"] == "aliased_verified":
        ppath = root / "private" / "final" / spec["parent"] / f"r{repeat}"
        pcomp = read(ppath / "completion.json")
        pres = read(ppath / pcomp["attempt"] / "result.json")
        inner = pd.read_csv(ppath / pcomp["attempt"] / "inner_scores.csv")
        pos, _ = select("native_fixed", inner, cand_list, settings.capacities, capacity=spec["capacity"])
        if filehash(ppath / "completion.json") != comp["source_completion_sha256"] or pos != pres["selected_position"] \
                or comp["selected_recipe"] != pres["selected_recipe"]:
            raise IntegrityError("alias equivalence fails")
        return {"disposition": "aliased_verified", "fits": 0}
    d = path / comp["attempt"]
    res = read(d / "result.json")
    traces = read(d / "fits.json")
    permitted = {f"cal_{j}": tr for j, (tr, _) in enumerate(sets["cal"])}
    permitted["final"] = sets["rows"]
    if spec["family"] == "native_fixed_from_adaptive":
        ppath = root / "private" / "final" / spec["parent"] / f"r{repeat}"
        pcomp = read(ppath / "completion.json")
        inner = pd.read_csv(ppath / pcomp["attempt"] / "inner_scores.csv")
        pos, _ = select("native_fixed", inner, cand_list, settings.capacities, capacity=spec["capacity"])
        if read(ppath / pcomp["attempt"] / "result.json")["selected_position"] == pos:
            raise IntegrityError("fixed arm should have been an alias")
    else:
        for c in cand_list:
            for j, (tr, _) in enumerate(sets["inner"]):
                permitted[f"inner_{c['position']}_{j}"] = tr
        inner = pd.read_csv(d / "inner_scores.csv")
        pos, _ = select(spec["family"], inner, cand_list, settings.capacities)
    if pos != res["selected_position"] or cand_list[pos]["recipe"] != res["selected_recipe"]:
        raise IntegrityError("selection recomputation differs")
    check_fit_traces(ds, fs, traces, permitted, repeat, spec["family"])
    for t in traces:
        if not t["role"].startswith("inner_") and t["recipe"] != res["selected_recipe"]:
            raise IntegrityError("calibration/final fit recipe differs from selection")
    cal_err = verify_calibration_chain(ds, fs, d, res, sets["rows"])
    model = joblib.load(d / "model.joblib")
    X = S3.matrix(ds, fs, sets["rows"])
    raw = positive_proba(model, X)
    sc = pd.read_parquet(d / "derivation_scores.parquet")
    calp = apply_sigmoid(res["calibration"], raw)[0]
    diff = float(max(np.max(np.abs(raw - sc.raw)), np.max(np.abs(calp - sc.calibrated))))
    if diff != 0.0 or not np.array_equal(sc.policy_positive.to_numpy(), calp >= res["cutoff"]):
        raise IntegrityError(f"derivation re-score differs ({diff})")
    fam2 = "hgb" if spec["family"] == "hgb24" else ("additive" if spec["family"] == "additive" else "native")
    struct = S3.check_structure(model, fs, fam2, int(res["selected_recipe"].get("k") or 0))
    if struct["pairs"] != res["terms"].get("pairs", []) and fam2 != "hgb":
        raise IntegrityError("final term inventory differs")
    return {"disposition": "completed_verified", "fits": len(traces), "calibrator_refit_abs": cal_err,
            "rescore_max_diff": diff}


def verify_stability(intake, root, frozen, settings, cfg, arm, repeat, fold, half):
    ds, fs = intake.ds, intake.fs("F")
    rows, cal_folds, op = intake.half(repeat, fold, half)
    recipe = stability_recipes(cfg)[arm]
    ident = {"freeze": frozen, "arm": arm, "repeat": int(repeat), "fold": int(fold), "half": int(half),
             "rows": array_digest(rows), "cal": [array_digest(t) for t, _ in cal_folds], "eval": array_digest(op.eval),
             "recipe": recipe, "names": fs.digest}
    path = root / "private" / "stability" / arm / f"r{repeat}" / f"f{fold}" / f"h{half}"
    comp = completed(path, ident)
    if comp is None:
        raise IntegrityError("missing stability completion")
    d = path / comp["attempt"]
    res = read(d / "result.json")
    traces = read(d / "fits.json")
    permitted = {f"cal_{j}": tr for j, (tr, _) in enumerate(cal_folds)}
    permitted["final"] = rows
    check_fit_traces(ds, fs, traces, permitted, repeat, "stability")
    if any(t["recipe"] != recipe for t in traces):
        raise IntegrityError("stability recipe changed between fits")
    verify_calibration_chain(ds, fs, d, res, rows)
    pred = pd.read_parquet(d / "predictions.parquet")
    if not np.array_equal(pred.row_index.to_numpy(), op.eval):
        raise IntegrityError("half evaluation rows")
    model = joblib.load(d / "model.joblib")
    raw = positive_proba(model, S3.matrix(ds, fs, op.eval))
    calp = apply_sigmoid(res["calibration"], raw)[0]
    diff = float(max(np.max(np.abs(raw - pred.raw)), np.max(np.abs(calp - pred.calibrated))))
    if diff != 0.0 or not np.array_equal(pred.policy_positive.to_numpy(), calp >= res["cutoff"]):
        raise IntegrityError("half prediction reproduction")
    ye = ds.labels(op.eval)
    merr = 0.0
    for view, p in (("raw", raw), ("calibrated", calp)):
        m = metric_values(ye, p)
        merr = max(merr, max(abs(m[k] - res[view][k]) for k in METRICS))
    if merr > 1e-12:
        raise IntegrityError("half metric recomputation")
    return {"fits": len(traces), "metric_err": merr}


def preexport(intake, root, frozen, settings, cfg):
    records, errors = [], []
    n_final_fits = n_stab_fits = 0
    dispositions = {}
    for r in REPEATS:
        for a in FINAL_ARMS:
            try:
                v = verify_final(intake, root, frozen, settings, a, r)
                n_final_fits += v["fits"]
                dispositions[f"{a}:r{r}"] = v["disposition"]
                _check(records, f"V05.FINAL.{a}.r{r}", True, v)
            except Exception as exc:
                errors.append({"entry": f"{a}:r{r}", "error": repr(exc)})
                _check(records, f"V05.FINAL.{a}.r{r}", False, repr(exc))
    n_cells = 0
    for a in STAB_ARMS:
        for r in REPEATS:
            for f in FOLDS:
                for h in HALVES:
                    try:
                        v = verify_stability(intake, root, frozen, settings, cfg, a, r, f, h)
                        n_stab_fits += v["fits"]
                        n_cells += 1
                        _check(records, f"V06.STAB.{a}.r{r}.f{f}.h{h}", True, v)
                    except Exception as exc:
                        errors.append({"cell": f"{a}:r{r}:f{f}:h{h}", "error": repr(exc)})
                        _check(records, f"V06.STAB.{a}.r{r}.f{f}.h{h}", False, repr(exc))
    complete = not errors and len(dispositions) == 24 and n_cells == 120
    return {"complete": complete, "errors": errors, "n_final_entries": len(dispositions),
            "dispositions": dispositions, "final_fit_records": n_final_fits, "stability_cells": n_cells,
            "stability_fit_records": n_stab_fits, "records": records,
            "scope": "producer pre-export verification: full enumeration of 24 final entries and 120 half cells"}
