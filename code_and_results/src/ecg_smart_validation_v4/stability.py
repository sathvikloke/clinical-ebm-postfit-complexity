




from __future__ import annotations

import math
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ecg_smart_interactions.estimators import apply_sigmoid, ebm_reconstruct_check, fit_sigmoid, positive_proba
from ecg_smart_reciprocal.metrics import apply_policy, design_threshold, metric_values

from .core import METRICS, IntegrityError, S3, array_digest, digest, filehash, read, write
from .final import completed, fit_on_rows, new_attempt, term_summary

STAB_FILES = ("result.json", "fits.json", "calibration_oof.parquet", "predictions.parquet", "model.joblib",
              "calibrator.json")


def stability_recipes(cfg):
    e = cfg["stability"]
    h = e["hgb_fixed"]
    ebm = {"kind": "ebm", "bins": 16, "max_bins": 128, "reg_lambda": 1.0}
    return {"STAB_NATIVE10_F": {**ebm, "k": 10}, "STAB_NATIVE50_F": {**ebm, "k": 50},
            "STAB_ADD_F": {**ebm, "k": 0},
            "STAB_HGB4_F": {"kind": "hgb", "max_leaf_nodes": h["max_leaf_nodes"],
                            "l2_regularization": h["l2_regularization"], "min_samples_leaf": h["min_samples_leaf"]}}


def check_hgb_fixed(settings, cfg):
    h = cfg["stability"]["hgb_fixed"]
    p = settings.hgb_params({k: h[k] for k in ("max_leaf_nodes", "l2_regularization", "min_samples_leaf")}, 0)
    for k in ("max_iter", "learning_rate", "early_stopping", "class_weight"):
        if p[k] != h[k]:
            raise IntegrityError(f"stability HGB {k} {p[k]} != {h[k]}")


def run_stability(rt, intake, cfg, arm, repeat, fold, half, verbose=True):
    recipe = stability_recipes(cfg)[arm]
    if recipe["kind"] == "hgb":
        check_hgb_fixed(rt.settings, cfg)
    ds, fs = intake.ds, intake.fs("F")
    rows, cal_folds, op = intake.half(repeat, fold, half)
    ident = {"freeze": rt.frozen, "arm": arm, "repeat": int(repeat), "fold": int(fold), "half": int(half),
             "rows": array_digest(rows), "cal": [array_digest(t) for t, _ in cal_folds], "eval": array_digest(op.eval),
             "recipe": recipe, "names": fs.digest}
    path = rt.root / "private" / "stability" / arm / f"r{repeat}" / f"f{fold}" / f"h{half}"
    prior = completed(path, ident)
    if prior is not None:
        return prior
    attempt = new_attempt(path, rt.max_attempts)
    prefix = f"stab:{arm}:r{repeat}:f{fold}:h{half}:{attempt.name}"
    meta = {"arm": arm, "input": "F"}
    traces = []
    t0 = time.perf_counter()
    try:
        pieces = []
        for j, (tr, va) in enumerate(cal_folds):
            model, rec = fit_on_rows(rt, ds, fs, repeat, tr, recipe, f"{prefix}:cal_{j}", "stability", meta)
            rec["role"] = f"cal_{j}"
            traces.append(rec)
            write(attempt / "fits.json", traces)
            pieces.append(pd.DataFrame({"row_index": va, "raw_oof": positive_proba(model, S3.matrix(ds, fs, va)),
                                        "cal_fold": j}))
        oof = pd.concat(pieces).sort_values("row_index").reset_index(drop=True)
        if not np.array_equal(oof.row_index.to_numpy(), np.sort(rows)):
            raise IntegrityError("half calibration OOF coverage")
        yh = ds.labels(np.sort(rows))
        cal = fit_sigmoid(oof.raw_oof.to_numpy(), yh)
        oof["calibrated_oof"] = apply_sigmoid(cal, oof.raw_oof.to_numpy())[0]
        cutoff, _, policy = design_threshold(yh, oof.calibrated_oof.to_numpy(), 0.9)
        oof.to_parquet(attempt / "calibration_oof.parquet", index=False)
        model, rec = fit_on_rows(rt, ds, fs, repeat, rows, recipe, f"{prefix}:final", "stability", meta)
        rec["role"] = "final"
        traces.append(rec)
        write(attempt / "fits.json", traces)
        Xe = S3.matrix(ds, fs, op.eval)
        raw = positive_proba(model, Xe)
        calp, n_clip = apply_sigmoid(cal, raw)
        pd.DataFrame({"row_index": op.eval, "raw": raw, "calibrated": calp,
                      "policy_positive": calp >= cutoff}).to_parquet(attempt / "predictions.parquet", index=False)
        joblib.dump(model, attempt / "model.joblib")
        if not np.array_equal(positive_proba(joblib.load(attempt / "model.joblib"), Xe), raw):
            raise IntegrityError("serialization does not reproduce half predictions")
        write(attempt / "calibrator.json", {**cal, "cutoff": cutoff, "cutoff_repr": repr(cutoff)})
        ye = ds.labels(op.eval)
        fam = "hgb24" if recipe["kind"] == "hgb" else "native"
        result = {"arm": arm, "repeat": repeat, "fold": fold, "half": half, "identity": ident,
                  "identity_digest": digest(ident), "recipe": recipe, "calibration": cal, "cutoff": cutoff,
                  "train_policy": policy, "n_half": int(len(rows)), "half_events": int(yh.sum()),
                  "half_groups": int(len(set(ds.groups_of(np.sort(rows))))), "n_eval": int(len(op.eval)),
                  "eval_events": int(ye.sum()), "raw": metric_values(ye, raw), "calibrated": metric_values(ye, calp),
                  "policy": apply_policy(ye, calp, cutoff), "calibrated_clipped": int(n_clip),
                  "raw_distinct": int(len(np.unique(raw))), "raw_std": float(np.std(raw)),
                  "terms": term_summary(model, fs, fam), "model_bytes": (attempt / "model.joblib").stat().st_size,
                  "reconstruction_error": ebm_reconstruct_check(model, Xe) if fam != "hgb24" else None,
                  "stopping": rec.get("stopping"), "fits": len(traces),
                  "fit_seconds": float(sum(t["seconds"] for t in traces)), "cell_wall": time.perf_counter() - t0,
                  "warnings": sorted({w for t in traces for w in t["warnings"]}), "synthetic": rt.settings.synthetic}
        if len(traces) != 4:
            raise IntegrityError("stability cell needs 4 fits")
        write(attempt / "result.json", result)
        comp = {"state": "completed_verified", "identity": ident, "attempt": attempt.name,
                "files": {f: filehash(attempt / f) for f in STAB_FILES}}
        write(path / "completion.json", comp)
        if verbose:
            print(f"STAB {arm} r{repeat} f{fold} h{half} pAUC={result['calibrated']['pauc']:.4f}", flush=True)
        return comp
    except BaseException as exc:
        write(attempt / "failure.json", {"error": repr(exc), "trace": traceback.format_exc(), "fits": len(traces)})
        raise



def pair_agreement(a, b):


    A = {tuple(sorted(map(int, p))) for p in a}
    B = {tuple(sorted(map(int, p))) for p in b}
    inter, union = len(A & B), len(A | B)
    flag = "empty_both" if not A and not B else ("empty_one" if not A or not B else None)
    jac = inter / union if union else None
    ov = inter / min(len(A), len(B)) if min(len(A), len(B)) else None
    return {"n_a": len(A), "n_b": len(B), "intersection": inter, "union": union, "jaccard": jac, "overlap": ov,
            "undefined_flag": flag}


def spearman_or_reason(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None, "constant_prediction_vector"
    r = float(spearmanr(x, y).statistic)
    return (r, None) if math.isfinite(r) else (None, "nonfinite_spearman")


def paired_half_row(arm, repeat, fold, ra, rb, pa, pb, pair_applicable):
    if not np.array_equal(pa.row_index.to_numpy(), pb.row_index.to_numpy()):
        raise IntegrityError("halves scored on different evaluation rows")
    row = {"arm": arm, "repeat": repeat, "fold": fold, "identity_h0": ra["identity_digest"],
           "identity_h1": rb["identity_digest"], "n_eval": int(len(pa))}
    if pair_applicable:
        sel = pair_agreement(ra["terms"]["pairs"], rb["terms"]["pairs"])
        row.update({f"selected_{k}": v for k, v in sel.items()})
        row.update(nonzero_pairs_h0=ra["terms"]["nonzero_pairs"], nonzero_pairs_h1=rb["terms"]["nonzero_pairs"])
    else:
        row.update(selected_undefined_flag="structurally_inapplicable_no_native_pairs")
    for view in ("raw", "calibrated"):
        r, why = spearman_or_reason(pa[view], pb[view])
        row[f"spearman_{view}"], row[f"spearman_{view}_reason"] = r, why
        row[f"mean_abs_diff_{view}"] = float(np.mean(np.abs(pa[view].to_numpy() - pb[view].to_numpy())))
    row["policy_agreement"] = float(np.mean(pa.policy_positive.to_numpy() == pb.policy_positive.to_numpy()))
    for m in METRICS:
        row[f"cal_{m}_h0"], row[f"cal_{m}_h1"] = ra["calibrated"][m], rb["calibrated"][m]
    return row
