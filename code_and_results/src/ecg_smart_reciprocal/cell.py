
from __future__ import annotations

import resource
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from . import models as M
from .common import (SmartError, append_jsonl, derive_seed, now, read_json, sha256_file, write_csv, write_joblib,
                     write_json, write_parquet)
from .metrics import apply_policy, bce, design_threshold, metric_values
from .splits import to_relative

TIE_TOL = 1e-12


class ConvergenceFailure(SmartError):
    pass


class WarningLog:


    def __init__(self):
        self.records = []

    def run(self, label, fn, *args, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn(*args, **kwargs)
        for w in caught:
            rec = {"fit": label, "category": w.category.__name__, "message": str(w.message)[:300]}
            self.records.append(rec)
            if issubclass(w.category, ConvergenceWarning):
                raise ConvergenceFailure(f"ConvergenceWarning in {label}: {str(w.message)[:200]}")
        return result


def select_candidate(table: pd.DataFrame, tol: float = TIE_TOL) -> int:


    t = table.sort_values("candidate_position").reset_index(drop=True)
    keep = t[t.mean_pauc >= t.mean_pauc.max() - tol]
    keep = keep[keep.mean_ap >= keep.mean_ap.max() - tol]
    keep = keep[keep.mean_bce <= keep.mean_bce.min() + tol]
    return int(keep.candidate_position.min())


def inner_selection(cfg, arm, X, y, inner_splits, seed, max_iter, wlog: WarningLog, prefix="inner"):

    from .metrics import metric_values as mv
    rows = []
    for c_pos, cand in enumerate(M.candidates(cfg, arm)):
        for k, (tr, va) in enumerate(inner_splits):
            pipe = M.build_pipeline(cfg, arm, cand, seed, max_iter)
            wlog.run(f"{prefix}|cand{c_pos}|fold{k}", pipe.fit, X[tr], y[tr])
            p = M.predict_positive(pipe, X[va])
            m = mv(y[va], p)
            rows.append({"candidate_position": c_pos, "candidate": canonical_candidate(cand), "inner_fold": k,
                         "n_train": int(tr.size), "n_val": int(va.size), "val_events": int(y[va].sum()),
                         "pauc": m["pauc"], "ap": m["ap"], "auroc": m["auroc"], "bce": m["bce"],
                         "bce_clipped": m["bce_clipped"]})
    folds = pd.DataFrame(rows)
    means = (folds.groupby(["candidate_position", "candidate"], sort=True)
             .agg(mean_pauc=("pauc", "mean"), mean_ap=("ap", "mean"), mean_bce=("bce", "mean"),
                  mean_auroc=("auroc", "mean"), n_folds=("pauc", "size")).reset_index())
    return folds, means


def canonical_candidate(cand: dict) -> str:
    import json
    return json.dumps(cand, sort_keys=True)


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"cpu_user_s": r.ru_utime, "cpu_sys_s": r.ru_stime, "maxrss_bytes": int(r.ru_maxrss)}


def run_cell(cfg, data, split, *, arm_id: str, repeat: int, fold: int, attempt_dir, identity: dict,
             max_iter: int | None = None) -> dict:

    attempt_dir = Path(attempt_dir)
    arm = next(a for a in M.arms(cfg) if a["id"] == arm_id)
    col_idx = [data["columns"].index(c) for c in M.arm_columns(cfg, arm)]
    X = data["X"][:, col_idx]
    y = data["y"].astype(np.int64)
    train, test = split["train"], split["test"]
    est_seed = int(identity["seeds"]["estimator"])
    is_published = arm["family"] == "published_rf"
    cal_key = "cal_published" if is_published else "cal_research"
    lr_max_iter = max_iter or cfg["grids"]["lr"]["max_iter"]
    wlog = WarningLog()
    t0, r0 = time.perf_counter(), rusage()
    timings = {}


    t = time.perf_counter()
    if is_published:
        cand_pos, cand = 0, M.candidates(cfg, arm)[0]
        fold_table = pd.DataFrame()
        cand_table = pd.DataFrame([{"candidate_position": 0, "candidate": canonical_candidate(cand),
                                    "selection": "fixed_single_published_configuration"}])
        n_inner_fits = 0
    else:
        fold_table, cand_table = inner_selection(cfg, arm, X, y, split["inner"], est_seed, lr_max_iter, wlog)
        cand_pos = select_candidate(cand_table)
        cand = M.candidates(cfg, arm)[cand_pos]
        cand_table["selected"] = cand_table.candidate_position == cand_pos
        n_inner_fits = int(len(fold_table))
    timings["inner_selection_s"] = time.perf_counter() - t


    t = time.perf_counter()
    cal_abs = split[cal_key]
    cal_rel = to_relative(train, cal_abs)
    calibrated = M.build_calibrated(cfg, arm, cand, est_seed, cal_rel, lr_max_iter)
    wlog.run("calibrated_refit", calibrated.fit, X[train], y[train])
    spec = M.calibration_spec(cfg, arm)
    n_cal_fits = len(cal_rel) + (0 if spec["ensemble"] else 1)
    timings["calibrated_fit_s"] = time.perf_counter() - t
    pos_col = M.positive_column(calibrated)


    t = time.perf_counter()
    p_test = M.predict_positive(calibrated, X[test])
    p_train = M.predict_positive(calibrated, X[train])
    cutoff, thr_table, thr_info = design_threshold(y[train], p_train,
                                                   cfg["evaluation"]["policy"]["target_training_specificity"])
    timings["predict_and_threshold_s"] = time.perf_counter() - t
    model_sha = write_joblib(attempt_dir / "model.joblib", calibrated)
    preds = pd.DataFrame({"row_index": test.astype(np.int64), "repeat": repeat, "fold": fold, "arm": arm_id,
                          "probability": p_test, "policy_positive": p_test >= cutoff, "model_sha256": model_sha,
                          "fit_identity": identity["digest"]})
    write_parquet(attempt_dir / "predictions.parquet", preds)
    write_parquet(attempt_dir / "threshold_candidates.parquet", thr_table)
    pred_sha = sha256_file(attempt_dir / "predictions.parquet")
    append_jsonl(attempt_dir / "events.jsonl", {"utc": now(), "event": "predictions_frozen", "sha256": pred_sha})


    t = time.perf_counter()
    dev = metric_values(y[test], p_test)
    policy = apply_policy(y[test], p_test, cutoff)
    timings["scoring_s"] = time.perf_counter() - t


    diagnostics = {}
    if is_published:
        oob = [float(cc.estimator.named_steps["model"].oob_score_) for cc in calibrated.calibrated_classifiers_]
        diagnostics["published_rf_oob_accuracy_per_calibration_estimator"] = oob
    train_loss, train_clipped = bce(y[train], p_train)
    diagnostics["train_in_sample_bce"] = train_loss
    diagnostics["train_in_sample_bce_clipped"] = train_clipped

    dims = M.fitted_dimensions(calibrated)
    write_json(attempt_dir / "feature_names.json", dims["feature_names"])
    if not fold_table.empty:
        write_csv(attempt_dir / "inner_fold_scores.csv", fold_table)
    write_csv(attempt_dir / "candidates.csv", cand_table)
    r1 = rusage()
    result = {
        "status": "completed", "completed_utc": now(), "arm": arm_id, "repeat": repeat, "fold": fold,
        "identity": identity, "selected_candidate_position": cand_pos, "selected_candidate": cand,
        "n_candidates": int(len(cand_table)), "inner_fits": n_inner_fits,
        "calibration": {"context": spec["context"], "method": spec["method"], "folds": spec["folds"],
                        "ensemble": spec["ensemble"], "fits": n_cal_fits, "split_seed": identity["seeds"][cal_key],
                        "n_calibrated_classifiers": len(calibrated.calibrated_classifiers_),
                        "classes": [int(c) for c in calibrated.classes_], "positive_column": pos_col,
                        "fold_sizes": [[int(a.size), int(b.size)] for a, b in cal_rel]},
        "effective_logistic_max_iter": int(lr_max_iter) if arm["family"] in ("logistic", "spline_logistic") else None,
        "transformed_dim": dims["transformed_dim"], "raw_input_dim": len(col_idx),
        "all_missing_training_columns": M.all_missing_logs(calibrated), "knot_rules": M.knot_rules(calibrated),
        "n_train": int(train.size), "n_eval": int(test.size), "train_events": int(y[train].sum()),
        "eval_events": int(y[test].sum()),
        "metrics": dev, "policy": {**policy, **{"cutoff": cutoff}}, "threshold": thr_info,
        "diagnostics": diagnostics, "warnings": wlog.records,
        "artifacts": {"model.joblib": model_sha, "predictions.parquet": pred_sha,
                      "threshold_candidates.parquet": sha256_file(attempt_dir / "threshold_candidates.parquet"),
                      "candidates.csv": sha256_file(attempt_dir / "candidates.csv")},
        "model_bytes": (attempt_dir / "model.joblib").stat().st_size,
        "resources": {"wall_s": time.perf_counter() - t0, **timings,
                      "cpu_s": (r1["cpu_user_s"] - r0["cpu_user_s"]) + (r1["cpu_sys_s"] - r0["cpu_sys_s"]),
                      "worker_maxrss_bytes": r1["maxrss_bytes"]},
    }
    write_json(attempt_dir / "result.json", result)
    return result


def failure_record(attempt_dir, exc, identity, extra=None) -> dict:
    rec = {"status": "failed", "failed_utc": now(), "identity": identity, "error_type": type(exc).__name__,
           "error": str(exc)[:2000], "traceback": traceback.format_exc()[-6000:],
           "convergence_failure": isinstance(exc, ConvergenceFailure)}
    if extra:
        rec.update(extra)
    write_json(Path(attempt_dir) / "failure.json", rec)
    return rec


def load_result(attempt_dir):
    path = Path(attempt_dir) / "result.json"
    return read_json(path) if path.exists() else None


__all__ = ["run_cell", "select_candidate", "inner_selection", "ConvergenceFailure", "WarningLog", "failure_record",
           "derive_seed"]
