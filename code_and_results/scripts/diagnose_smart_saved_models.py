#!/usr/bin/env python3






from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ecg_smart_interactions.core import array_digest, load_config, runtime_identity
from ecg_smart_interactions.data import load_dataset, load_splits, outer_partition

SOURCE = REPO / "artifacts/smart_interactions/v1"
OUTPUT = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/saved_model_checks"
ARMS = ("C_EBM0", "C_FAST10", "C_FREQ10", "C_HGB_NATIVE")
REPEATS = (2027, 2028, 2029)
CLIP = 1e-15


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metrics(y, p):
    assert len(y) == len(p) and set(np.unique(y)) == {0, 1}
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    q = np.clip(p, CLIP, 1 - CLIP)
    return {
        "bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
        "brier": float(brier_score_loss(y, p)),
        "pauc": float(roc_auc_score(y, p, max_fpr=0.1)),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
    }


def predict(model, X):
    assert list(model.classes_) == [0, 1]
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    assert p.ndim == 1 and np.isfinite(p).all()
    return p


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    ds = load_dataset(cfg)
    splits = load_splits(cfg, ds)
    inputs = {}

    def bind(path: Path):
        key = str(path.relative_to(REPO))
        inputs[key] = sha(path)
        return inputs[key]

    for path in [REPO / "configs/smart_interactions_v1.json",
                 REPO / cfg["inputs"]["derivation"],
                 REPO / cfg["inputs"]["group_source"],
                 REPO / cfg["inputs"]["split_source"],
                 REPO / cfg["inputs"]["feature_source"], Path(__file__)]:
        bind(path)
    source_hashes = {str(p.relative_to(REPO)): sha(p) for p in sorted((REPO / "src/ecg_smart_interactions").glob("*.py"))}
    rows = []
    for repeat in REPEATS:
        for fold in range(5):
            op = outer_partition(splits, repeat, fold)
            assert not (set(ds.groups_of(op.train)) & set(ds.groups_of(op.eval)))
            xt, xe = ds.matrix(op.train, "compact"), ds.matrix(op.eval, "compact")
            yt, ye = ds.labels(op.train), ds.labels(op.eval)
            for arm in ARMS:
                paths = list((SOURCE / f"cells/E1/r{repeat}/f{fold}/{arm}").glob("*/attempt_*/result.json"))
                assert len(paths) == 1, (arm, repeat, fold, "unexpected attempt count")
                rp = paths[0]
                result = read_json(rp)
                model_path, pred_path = rp.parent / "model.joblib", rp.parent / "predictions.parquet"
                bind(rp)
                assert bind(model_path) == result["model_sha256"]
                bind(pred_path)
                assert result["status"] == "completed"
                assert (result["arm"], result["repeat"], result["fold"]) == (arm, repeat, fold)
                assert result["fit_rows_digest"] == array_digest(op.train)
                assert result["eval"]["eval_rows_digest"] == array_digest(op.eval)
                assert result["n_fit"] == len(yt) and result["fit_events"] == int(yt.sum())
                model = joblib.load(model_path)
                pt, pe = predict(model, xt), predict(model, xe)
                saved = pd.read_parquet(pred_path).sort_values("row_index")
                assert np.array_equal(saved.row_index.to_numpy(), op.eval)
                raw_delta = float(np.max(np.abs(saved.raw.to_numpy() - pe)))
                cal = result["calibration"]
                ce = expit(-(cal["a_"] * logit(np.clip(pe, CLIP, 1 - CLIP)) + cal["b_"]))
                cal_delta = float(np.max(np.abs(saved.calibrated.to_numpy() - ce)))
                assert raw_delta <= 1e-12 and cal_delta <= 1e-12
                mt, me = metrics(yt, pt), metrics(ye, pe)
                metric_delta = max(abs(me[k] - result["eval"]["raw"][k]) for k in me)
                assert metric_delta < 1e-10
                row = {
                    "arm": arm, "repeat": repeat, "fold": fold, "model_sha256": result["model_sha256"],
                    "n_train": len(yt), "events_train": int(yt.sum()), "groups_train": len(np.unique(ds.groups_of(op.train))),
                    "n_eval": len(ye), "events_eval": int(ye.sum()), "groups_eval": len(np.unique(ds.groups_of(op.eval))),
                    "train_missing_any": int(np.isnan(xt).any(axis=1).sum()),
                    "train_all_missing": int(np.isnan(xt).all(axis=1).sum()),
                    "effective_calibration_slope": float(-cal["a_"]),
                    "selected_candidate": json.dumps(result["selected_candidate"], sort_keys=True),
                    "selected_position": int(result["selected_position"]),
                    "train_p_below_1e4": int((pt < 1e-4).sum()),
                    "train_p_above_9999": int((pt > 0.9999).sum()),
                    "train_fraction_below_1e4": float(np.mean(pt < 1e-4)),
                    "train_fraction_above_9999": float(np.mean(pt > .9999)),
                    "eval_p_below_1e4": int((pe < 1e-4).sum()),
                    "raw_prediction_max_abs_difference": raw_delta,
                    "calibrated_prediction_max_abs_difference": cal_delta,
                    "saved_metric_max_abs_difference": metric_delta,
                }
                for key in mt:
                    row[f"train_{key}"] = mt[key]
                    row[f"eval_{key}"] = me[key]
                    row[f"eval_minus_train_{key}"] = me[key] - mt[key]


                complete = ~np.isnan(xe).any(axis=1)
                cm = metrics(ye[complete], pe[complete])
                row["eval_complete_n"] = int(complete.sum())
                row["eval_complete_events"] = int(ye[complete].sum())
                for key, value in cm.items():
                    row[f"eval_complete_{key}"] = value
                if arm != "C_HGB_NATIVE":
                    h = pt * (1 - pt)
                    terms = [tuple(t) for t in model.term_features_]
                    mains = [i for i, t in enumerate(terms) if len(t) == 1]
                    pairs = [i for i, t in enumerate(terms) if len(t) == 2]
                    values = model.eval_terms(xt)
                    row.update({
                        "hessian_sum_train": float(h.sum()), "hessian_min_train": float(h.min()),
                        "hessian_mean_train": float(h.mean()), "hessian_below_1e4_count": int((h < 1e-4).sum()),
                        "effective_min_hessian": float(model.get_params()["min_hessian"]),
                        "main_term_max_abs_stored": float(max(np.max(np.abs(model.term_scores_[i])) for i in mains)),
                        "pair_term_max_abs_stored": float(max([np.max(np.abs(model.term_scores_[i])) for i in pairs] or [0.])),
                        "main_contribution_max_abs_observed": float(np.abs(values[:, mains]).max()),
                        "pair_contribution_max_abs_observed": float(np.abs(values[:, pairs]).max()) if pairs else 0.,
                        "missing_bin_max_abs": float(max(np.abs(np.asarray(model.term_scores_[i])[0]).max() for i in mains)),
                        "nonmissing_main_bin_max_abs": float(max(np.abs(np.asarray(model.term_scores_[i])[1:]).max() for i in mains)),
                        "pair_terms": len(pairs),
                        "zero_pair_terms": sum(int(np.all(np.asarray(model.term_scores_[i]) == 0)) for i in pairs),
                        "raw_score_reconstruction_max_abs": float(np.abs(np.asarray(model.intercept_) + values.sum(axis=1) - model.decision_function(xt)).max()),
                    })
                    assert row["raw_score_reconstruction_max_abs"] < 1e-9
                rows.append(row)
    table = pd.DataFrame(rows)
    assert len(table) == 60 and not table.duplicated(["arm", "repeat", "fold"]).any()
    table.to_csv(OUTPUT / "model_diagnostics.csv", index=False)
    numeric = table.select_dtypes(include=[np.number]).columns.difference(["repeat", "fold"])
    summaries = []
    for arm, subset in table.groupby("arm"):
        entry = {"arm": arm, "models": len(subset)}
        for col in numeric:
            v = subset[col].dropna()
            if len(v):
                entry[col] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        entry["smallest_candidate_count"] = int((subset.selected_position == 0).sum())
        entry["eval_bce_exceeds_train_all_models"] = bool((subset.eval_bce > subset.train_bce).all())
        summaries.append(entry)
    degeneration_path = SOURCE / "tables/pair_term_degeneracy_models.csv"
    adequacy_path = SOURCE / "tables/training_adequacy.csv"
    bind(degeneration_path); bind(adequacy_path)
    deg = pd.read_csv(degeneration_path)
    paired = deg[deg.n_pairs > 0].copy()
    paired["all_pairs_zero"] = paired.n_pairs == paired.zero_score_pairs
    degeneration = paired.groupby("experiment").agg(models=("all_pairs_zero", "size"), all_pairs_zero=("all_pairs_zero", "sum")).reset_index().to_dict("records")
    adeq = pd.read_csv(adequacy_path)
    adequacy = adeq.groupby(["arm", "probability_version", "metric"]).difference.agg(["mean", "min", "max", "size"]).reset_index().to_dict("records")
    unchanged = {name: sha(REPO / name) == digest for name, digest in inputs.items()}
    assert all(unchanged.values()), "a bound input changed during diagnosis"
    summary = {
        "scope": "60 frozen E1 models, derivation only; no training and no external feature/outcome access",
        "aggregation": "arithmetic mean of15 model-level fold values, equivalent to fivefold means then three repeats",
        "by_arm": summaries,
        "e3_e4_pair_degeneracy_from_existing_table": degeneration,
        "adequacy_existing_table": adequacy,
        "prediction_reproduction": {
            "models": 60,
            "max_raw_difference": float(table.raw_prediction_max_abs_difference.max()),
            "max_calibrated_difference": float(table.calibrated_prediction_max_abs_difference.max()),
            "max_metric_difference": float(table.saved_metric_max_abs_difference.max()),
        },
        "limits": ["train versus evaluation gap demonstrates generalization loss, not its unique causal mechanism", "Hessian diagnostics here are final E1 models, not discarded screening references", "E3/E4 degeneracy and adequacy summaries read existing aggregate tables rather than refitting models", "exact feature groups cannot establish true patient independence", "no final external evaluation or uncertainty inference performed"],
    }
    write_json(OUTPUT / "summary.json", summary)
    write_json(OUTPUT / "provenance.json", {
        "utc": datetime.now(timezone.utc).isoformat(),
        "command": ".venv/bin/python scripts/diagnose_smart_saved_models.py",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "runtime": runtime_identity(), "source_hashes": source_hashes, "input_hashes": inputs,
        "inputs_unchanged": unchanged, "script_sha256": sha(Path(__file__)),
        "output_hashes": {name: sha(OUTPUT / name) for name in ("summary.json", "model_diagnostics.csv")},
        "exit_code": 0,
    })
    print(json.dumps({"status": "PASS", "models": len(table), "output": str(OUTPUT.relative_to(REPO)),
                      "prediction_reproduction": summary["prediction_reproduction"]}))
    print(table.groupby("arm")[["train_bce", "eval_bce", "train_pauc", "eval_pauc", "train_fraction_below_1e4", "effective_calibration_slope"]].mean().to_string())


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_json(OUTPUT / "failure.json", {"utc": datetime.now(timezone.utc).isoformat(), "exit_code": 1,
                                            "type": type(exc).__name__, "traceback": traceback.format_exc()})
        print(f"FAIL: {type(exc).__name__}; see ignored failure.json", file=sys.stderr)
        raise SystemExit(1)
