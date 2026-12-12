

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_reciprocal.metrics import apply_policy, design_threshold, metric_values

from .core import ARMS, array_digest, derive_seed, write_csv, write_joblib, write_json, write_parquet
from .data import Dataset
from .estimators import (apply_sigmoid, build_ebm, build_hgb, ebm_reconstruct_check, ebm_structure, fit_quiet,
                         fit_sigmoid, positive_proba)
from .screening import load_context
from .selectors import fast_select, frequency_select, mean_rank_select, random_pairs

TIE_TOL = 1e-12


class CellError(RuntimeError):
    pass


def candidates(cfg, arm: str) -> list:
    return list(cfg["ebm"]["grid_order"] if ARMS[arm]["family"] == "ebm" else cfg["hgb"]["grid_order"])


def select_candidate(means: pd.DataFrame, tol: float = TIE_TOL) -> int:
    t = means.sort_values("candidate_position").reset_index(drop=True)
    keep = t[t.mean_pauc >= t.mean_pauc.max() - tol]
    keep = keep[keep.mean_ap >= keep.mean_ap.max() - tol]
    keep = keep[keep.mean_bce <= keep.mean_bce.min() + tol]
    return int(keep.candidate_position.min())


class Fitter:



    def __init__(self, ds: Dataset, cfg, repeat: int, ident: dict):
        self.ds, self.cfg, self.repeat, self.ident = ds, cfg, repeat, ident
        self.fits, self.trace = [], []

    def pairs_for(self, arm: str, rows) -> tuple[list, dict]:
        spec = ARMS[arm]
        if spec["selector"] == "none":
            return [], {"selector": "none"}
        if spec["selector"] == "random":
            return random_pairs(spec["random_seed"], spec["k"]), {"selector": "random", "seed": spec["random_seed"]}
        ctx = load_context(self.ds, self.cfg, self.repeat, rows, self.ident["runtime_key"],
                           self.ident["screening_code"], self.ident["config_sha256"])
        if ctx["rows_digest"] != array_digest(np.sort(rows)):
            raise CellError("screening context rows do not match fitting rows")
        k = spec["k"]
        if spec["selector"] == "fast":
            pairs, info = fast_select(ctx["full_order"], k), {}
        elif spec["selector"] == "freq":
            pairs, info = frequency_select(ctx["sub_orders"], k)
        else:
            pairs, info = mean_rank_select(ctx["sub_orders"], k)
        return pairs, {"selector": spec["selector"], "k": k, "screening_key": ctx["key"],
                       "screening_producer": ctx["producer"], **info}

    def fit(self, arm: str, cand: dict, rows, kind: str):
        rows = np.sort(np.asarray(rows, dtype=np.int64))
        spec = ARMS[arm]
        X = self.ds.matrix(rows, spec["input"])
        y = self.ds.labels(rows)
        if y.min() == y.max():
            raise CellError(f"single-class fitting partition for {kind}")
        t0 = time.perf_counter()
        pairs, sel = self.pairs_for(arm, rows)
        t_sel = time.perf_counter() - t0
        seed = derive_seed(self.repeat, rows, "final_learner")
        if spec["family"] == "ebm":
            model = build_ebm(self.cfg, X.shape[1], pairs, cand["max_rounds"], cand["max_leaves"], seed)
        else:
            model = build_hgb(self.cfg, cand["max_leaf_nodes"], cand["l2_regularization"], seed)
        t1 = time.perf_counter()
        warns = fit_quiet(model, X, y)
        t_fit = time.perf_counter() - t1
        struct = ebm_structure(model, X.shape[1], pairs) if spec["family"] == "ebm" else {"ok": True}
        if not struct["ok"]:
            raise CellError(f"EBM term structure mismatch: {struct}")
        rec = {"kind": kind, "arm": arm, "candidate": cand, "n_rows": int(rows.size), "events": int(y.sum()),
               "rows_digest": array_digest(rows), "labels_digest": array_digest(y.astype(np.int8)),
               "select_seconds": t_sel, "fit_seconds": t_fit, "seed": seed, "pairs": [list(p) for p in pairs],
               "selection": sel, "warnings": warns, "screening_cache_hit": "screening_key" in sel}
        self.fits.append(rec)
        return model, pairs, rec


def _metrics(y, p) -> dict:
    m = metric_values(y, p)
    return {k: float(m[k]) for k in ("pauc", "ap", "auroc", "bce", "brier")} | {"bce_clipped": int(m["bce_clipped"])}


def calibrate(fitter: Fitter, arm: str, cand: dict, cal_folds: list, parent_rows) -> tuple[dict, pd.DataFrame]:

    parent_rows = np.sort(np.asarray(parent_rows))
    parts = []
    for c, (tr, va) in enumerate(cal_folds):
        model, _, _ = fitter.fit(arm, cand, tr, f"calibration_clone_{c}")
        Xv = fitter.ds.matrix(va, ARMS[arm]["input"])
        parts.append(pd.DataFrame({"row_index": va, "raw_oof": positive_proba(model, Xv), "cal_fold": c}))
    oof = pd.concat(parts).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(oof.row_index.to_numpy(), parent_rows):
        raise CellError("calibration OOF does not cover parent rows exactly once")
    y = fitter.ds.labels(oof.row_index.to_numpy())
    params = fit_sigmoid(oof.raw_oof.to_numpy(), y)
    oof["cal_oof"], _ = apply_sigmoid(params, oof.raw_oof.to_numpy())
    oof["y"] = y
    return params, oof


def _save_model_and_check(path: Path, model, X) -> dict:
    digest = write_joblib(path, model)
    reloaded = joblib.load(path)
    p0, p1 = positive_proba(model, X), positive_proba(reloaded, X)
    return {"model_sha256": digest, "model_bytes": path.stat().st_size,
            "reload_max_abs_diff": float(np.max(np.abs(p0 - p1))) if len(X) else 0.0}


def run_cell(ds: Dataset, cfg, task: dict, outdir: Path) -> dict:

    t_start = time.perf_counter()
    outdir.mkdir(parents=True, exist_ok=True)
    arm, repeat = task["arm"], task["repeat"]
    spec = ARMS[arm]
    fitter = Fitter(ds, cfg, repeat, task["ident"])
    fit_rows = np.sort(np.asarray(task["fit_rows"]))
    inner_table = None
    if task.get("fixed_recipe") is None:
        rows = []
        for c_pos, cand in enumerate(candidates(cfg, arm)):
            for k, (tr, va) in enumerate(task["inner"]):
                model, _, _ = fitter.fit(arm, cand, tr, f"inner_c{c_pos}_f{k}")
                yv = ds.labels(va)
                p = positive_proba(model, ds.matrix(va, spec["input"]))
                m = _metrics(yv, p)
                rows.append({"candidate_position": c_pos, "candidate": str(cand), "inner_fold": k,
                             "n_train": len(tr), "n_val": len(va), "val_events": int(yv.sum()), **m})
        inner_table = pd.DataFrame(rows)
        means = (inner_table.groupby("candidate_position")
                 .agg(mean_pauc=("pauc", "mean"), mean_ap=("ap", "mean"), mean_bce=("bce", "mean")).reset_index())
        sel_pos = select_candidate(means)
        cand = candidates(cfg, arm)[sel_pos]
        write_csv(outdir / "inner_scores.csv", inner_table)
    else:
        cand, sel_pos = dict(task["fixed_recipe"]), None
    params, oof = calibrate(fitter, arm, cand, task["cal"], fit_rows)
    cutoff, _, thr_info = design_threshold(oof.y.to_numpy(), oof.cal_oof.to_numpy(),
                                           0.9)
    train_policy = apply_policy(oof.y.to_numpy(), oof.cal_oof.to_numpy(), cutoff)
    final, pairs, frec = fitter.fit(arm, cand, fit_rows, "final_refit")
    result = {"experiment": task["experiment"], "arm": arm, "repeat": repeat, "fold": task.get("fold"),
              "half": task.get("half"), "identity": task["identity"], "selected_candidate": cand,
              "selected_position": sel_pos, "pairs": [list(p) for p in pairs], "calibration": params,
              "threshold": {**thr_info, "cutoff": cutoff, "train_policy": train_policy,
                            "source": "calibrated OOF training probabilities"},
              "fit_rows_digest": array_digest(fit_rows), "n_fit": int(fit_rows.size),
              "fit_events": int(ds.labels(fit_rows).sum()), "parent": task.get("parent")}
    write_parquet(outdir / "oof.parquet", oof.drop(columns=["y"]))
    eval_rows = task.get("eval_rows")
    if eval_rows is not None:
        eval_rows = np.sort(np.asarray(eval_rows))
        Xe = ds.matrix(eval_rows, spec["input"])
        ye = ds.labels(eval_rows)
        raw = positive_proba(final, Xe)
        cal, n_clip = apply_sigmoid(params, raw)
        flag = cal >= cutoff
        pred = pd.DataFrame({"row_index": eval_rows, "raw": raw, "calibrated": cal, "policy_positive": flag})
        write_parquet(outdir / "predictions.parquet", pred)
        result["eval"] = {"n": int(eval_rows.size), "events": int(ye.sum()), "eval_rows_digest": array_digest(eval_rows),
                          "raw": _metrics(ye, raw), "calibrated": _metrics(ye, cal), "calibrated_clipped": n_clip,
                          "policy": apply_policy(ye, cal, cutoff),
                          "prediction_digest": array_digest(np.column_stack([raw, cal]))}
        save = _save_model_and_check(outdir / "model.joblib", final, Xe)
        if spec["family"] == "ebm":
            result["reconstruction_max_abs"] = ebm_reconstruct_check(final, Xe)
    else:
        Xf = ds.matrix(fit_rows[:256], spec["input"])
        save = _save_model_and_check(outdir / "model.joblib", final, Xf)
        if spec["family"] == "ebm":
            result["reconstruction_max_abs"] = ebm_reconstruct_check(final, Xf)
    result.update(save)
    if save["reload_max_abs_diff"] != 0.0:
        raise CellError("serialized model does not reproduce predictions exactly")
    write_json(outdir / "calibrator.json", params | {"cutoff": cutoff})
    write_json(outdir / "fits.json", fitter.fits)
    result["n_fits"] = len(fitter.fits)
    result["fit_seconds_total"] = float(sum(f["fit_seconds"] + f["select_seconds"] for f in fitter.fits))
    result["screening_cache_hits"] = int(sum(f["screening_cache_hit"] for f in fitter.fits))
    result["warnings_total"] = int(sum(len(f["warnings"]) for f in fitter.fits))
    result["warning_kinds"] = sorted({w["message"] for f in fitter.fits for w in f["warnings"]})
    result["trace_ok"] = all(f["n_rows"] > 0 for f in fitter.fits)
    result["wall_seconds"] = time.perf_counter() - t_start
    result["status"] = "completed"
    write_json(outdir / "result.json", result)
    return result
