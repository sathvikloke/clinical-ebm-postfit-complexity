#!/usr/bin/env python3





from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from ecg_smart_interactions.core import array_digest, runtime_identity
from ecg_smart_interactions.data import load_dataset, load_splits, outer_partition

RUN_ROOT = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2"
OUTPUT = REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/independent_check"
V1_ROOT = REPO / "artifacts/smart_interactions/v1"
REPEATS = (2027, 2028, 2029)
FAMILIES = ("SHORT", "REG")
SELECTORS = ("NONE", "FAST", "FREQ", "MEAN")
BASELINES = ("C_EBM0", "C_FAST10", "C_FREQ10", "C_MEAN10", "C_HGB_NATIVE", "F_HGB_NATIVE")
METRICS = ("pauc", "ap", "auroc", "bce", "brier")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metric(y, p):
    assert set(np.unique(y)) == {0, 1}
    assert len(p) == len(y) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": float(roc_auc_score(y, p, max_fpr=.1)),
            "ap": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
            "bce": float(-np.mean(y * np.log(q) + (1-y) * np.log1p(-q))),
            "brier": float(brier_score_loss(y, p))}


def raw_predict(model, X):
    assert list(model.classes_) == [0, 1]
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def calibrate(p, c):
    return expit(-(c["a_"] * logit(np.clip(p, 1e-15, 1-1e-15)) + c["b_"]))


def compare_table(expected, filename, keys, values):
    actual = pd.read_csv(RUN_ROOT / "tables" / filename)
    assert not actual.duplicated(keys).any(), (filename, "duplicate rows")
    assert not expected.duplicated(keys).any()
    merged = expected.merge(actual, on=keys, suffixes=("_computed", "_saved"), how="outer", indicator=True)
    assert (merged._merge == "both").all(), (filename, "key coverage")
    error = {}
    for value in values:
        delta = np.abs(merged[value + "_computed"].to_numpy() - merged[value + "_saved"].to_numpy())
        error[value] = float(delta.max()) if len(delta) else 0.
        assert np.isfinite(delta).all() and error[value] < 1e-10, (filename, value, error[value])
    return {"rows": len(actual), "maximum_differences": error}


def main():
    complete = read(RUN_ROOT / "completion.json")
    assert complete["status"] == "DEVELOPMENT_READY_FOR_CODEX", "not complete; checker must wait"
    assert complete["external_access"] is False
    cfg = read(REPO / "configs/smart_repair_dev_v2.json")
    old = read(REPO / cfg["source_config"])
    freeze = read(RUN_ROOT / "freeze.json")
    assert canonical_digest(freeze["identity"]) == freeze["identity_digest"]
    assert cfg == freeze["identity"]["config"] and cfg["external_access"] is False
    frozen_hashes = freeze["identity"]["hashes"]
    for name, expected in frozen_hashes.items():
        assert sha(REPO / name) == expected, (name, "frozen source/input changed")


    prior = read(REPO / "artifacts/smart_interactions_diagnosis/2026-11-27/saved_model_checks/provenance.json")
    prior_hashes = {name: value for name, value in prior["input_hashes"].items()
                    if name.startswith("artifacts/smart_interactions/v1/cells/E1/")}
    for name, expected in prior_hashes.items():
        assert sha(REPO / name) == expected, (name, "earlier v1 evidence changed")
    ds = load_dataset(old)
    splits = load_splits(old, ds)
    source_hashes = {}
    fold_values, model_checks = [], []
    max_prediction = max_calibration = max_saved_metric = max_train_metric = 0.
    expected_cells = set()
    for repeat in REPEATS:
        for fold in range(5):
            op = outer_partition(splits, repeat, fold)
            y = ds.labels(op.eval)
            assert not set(ds.groups_of(op.train)) & set(ds.groups_of(op.eval))
            for family in FAMILIES:
                for selector in SELECTORS:
                    arm = f"{family}_{selector}"
                    cell = RUN_ROOT / "cells" / f"r{repeat}" / f"f{fold}" / arm
                    cp = cell / "completion.json"
                    expected_cells.add(cp)
                    cm = read(cp)
                    expected_id = {"freeze": freeze["identity_digest"], "repeat": repeat, "fold": fold,
                        "family": family, "selector": selector.lower(),
                        "train": array_digest(op.train), "eval": array_digest(op.eval)}
                    assert cm["identity"] == expected_id
                    d = cell / cm["attempt"]
                    for f, h in cm["files"].items():
                        assert sha(d / f) == h, (arm, repeat, fold, f, "file hash")
                        source_hashes[str((d/f).relative_to(REPO))] = h
                    source_hashes[str(cp.relative_to(REPO))] = sha(cp)
                    r = read(d / "result.json")
                    assert r["identity"] == expected_id
                    assert r["n_eval"] == len(op.eval) and r["eval_events"] == int(y.sum())
                    assert r["n_train"] == len(op.train) and r["train_events"] == int(ds.labels(op.train).sum())
                    pred = pd.read_parquet(d / "predictions.parquet")
                    assert not pred.row_index.duplicated().any()
                    assert np.array_equal(pred.row_index.to_numpy(), op.eval)
                    model = joblib.load(d / "model.joblib")
                    raw = raw_predict(model, ds.matrix(op.eval, "compact"))
                    cal = calibrate(raw, r["calibrator"])
                    delta_raw = float(np.max(np.abs(raw - pred.raw.to_numpy())))
                    delta_cal = float(np.max(np.abs(cal - pred.calibrated.to_numpy())))
                    max_prediction = max(max_prediction, delta_raw)
                    max_calibration = max(max_calibration, delta_cal)
                    assert delta_raw < 1e-12 and delta_cal < 1e-12
                    assert np.array_equal(pred.policy_positive.to_numpy(), cal >= r["cutoff"])
                    counts = dict(TP=int(np.sum((cal >= r["cutoff"]) & (y == 1))),
                                  FP=int(np.sum((cal >= r["cutoff"]) & (y == 0))),
                                  TN=int(np.sum((cal < r["cutoff"]) & (y == 0))),
                                  FN=int(np.sum((cal < r["cutoff"]) & (y == 1))))
                    for view, probs in [("raw", raw), ("calibrated", cal)]:
                        values = metric(y, probs)
                        for m, value in values.items():
                            max_saved_metric = max(max_saved_metric, abs(value-r[view][m]))
                            fold_values.append(dict(arm=arm, repeat=repeat, fold=fold, view=view, metric=m, value=value, source="v2"))
                    trp = raw_predict(model, ds.matrix(op.train, "compact"))
                    trc = calibrate(trp, r["calibrator"])
                    for view, probs in [("train_raw", trp), ("train_calibrated", trc)]:
                        values = metric(ds.labels(op.train), probs)
                        max_train_metric = max(max_train_metric, max(abs(value-r[view][m]) for m, value in values.items()))
                    pairs = [np.asarray(s) for t, s in zip(model.term_features_, model.term_scores_) if len(t) == 2]
                    nonzero = sum(bool(np.any(p != 0)) for p in pairs)
                    assert len(pairs) == r["n_pairs"] and nonzero == r["nonzero_pairs"]
                    assert len(pairs) == (0 if selector == "NONE" else 10)
                    model_checks.append(dict(arm=arm, repeat=repeat, fold=fold, n_eval=len(y), events=int(y.sum()),
                        raw_reproduction_difference=delta_raw, calibrated_reproduction_difference=delta_cal,
                        pairs=len(pairs), nonzero_pairs=nonzero,
                        train_bce=metric(ds.labels(op.train), trp)["bce"],
                        outer_bce=metric(y, raw)["bce"], effective_calibration_slope=-r["calibrator"]["a_"], **counts))
            for arm in BASELINES:
                files = list((V1_ROOT / "cells/E1" / f"r{repeat}" / f"f{fold}" / arm).glob("*/attempt_*/result.json"))
                assert len(files) == 1
                rp = files[0]; r = read(rp); d = rp.parent
                assert sha(d / "model.joblib") == r["model_sha256"]
                pred = pd.read_parquet(d / "predictions.parquet")
                assert np.array_equal(pred.row_index.to_numpy(), op.eval)
                model = joblib.load(d / "model.joblib")
                raw = raw_predict(model, ds.matrix(op.eval, "full" if arm == "F_HGB_NATIVE" else "compact"))
                cal = calibrate(raw, r["calibration"])
                assert np.max(np.abs(raw-pred.raw.to_numpy())) < 1e-12
                assert np.max(np.abs(cal-pred.calibrated.to_numpy())) < 1e-12
                for f in ("result.json", "predictions.parquet", "model.joblib"):
                    source_hashes[str((d/f).relative_to(REPO))] = sha(d/f)
                for view, probs in [("raw", raw), ("calibrated", cal)]:
                    values = metric(y, probs)
                    for m, value in values.items():
                        assert abs(value-r["eval"][view][m]) < 1e-10
                        fold_values.append(dict(arm="V1_"+arm, repeat=repeat, fold=fold, view=view, metric=m, value=value, source="frozen_v1"))
    assert expected_cells == set((RUN_ROOT / "cells").glob("r*/f*/*/completion.json"))
    assert len(model_checks) == 120 and max_saved_metric < 1e-10 and max_train_metric < 1e-10
    values = pd.DataFrame(fold_values)
    repeats = values.groupby(["arm", "view", "metric", "repeat"]).agg(value=("value", "mean"), n_folds=("value", "size")).reset_index()
    assert (repeats.n_folds == 5).all()
    overall = repeats.groupby(["arm", "view", "metric"]).agg(value=("value", "mean"), n_repeats=("value", "size"), repeat_min=("value", "min"), repeat_max=("value", "max")).reset_index()
    assert (overall.n_repeats == 3).all()
    contrasts = []
    selector_to_old = {"NONE": "EBM0", "FAST": "FAST10", "FREQ": "FREQ10", "MEAN": "MEAN10"}
    pairs = []
    for family in FAMILIES:
        for selector in SELECTORS:
            a = family + "_" + selector
            pairs += [(a, b) for b in ("V1_C_HGB_NATIVE", "V1_F_HGB_NATIVE", "V1_C_"+selector_to_old[selector])]
        pairs += [(family+"_FREQ", family+"_"+s) for s in ("NONE", "FAST", "MEAN")]
    for a, b in pairs:
        joined = repeats[repeats.arm == a].merge(repeats[repeats.arm == b], on=["view", "metric", "repeat"], suffixes=("_a", "_b"))
        assert len(joined) == 30
        for x in joined.itertuples():
            contrasts.append(dict(a=a, b=b, view=x.view, metric=x.metric, repeat=x.repeat, difference=x.value_a-x.value_b))
    contrasts = pd.DataFrame(contrasts)
    overall_contrasts = contrasts.groupby(["a", "b", "view", "metric"]).agg(difference=("difference", "mean"), n_repeats=("difference", "size"), minimum=("difference", "min"), maximum=("difference", "max")).reset_index()
    table_checks = {
        "fold": compare_table(values, "fold_metrics.csv", ["arm", "view", "metric", "repeat", "fold"], ["value"]),
        "repeat": compare_table(repeats, "repeat_metrics.csv", ["arm", "view", "metric", "repeat"], ["value", "n_folds"]),
        "overall": compare_table(overall, "overall_metrics.csv", ["arm", "view", "metric"], ["value", "n_repeats", "repeat_min", "repeat_max"]),
        "repeat_contrasts": compare_table(contrasts, "repeat_contrasts.csv", ["a", "b", "view", "metric", "repeat"], ["difference"]),
        "overall_contrasts": compare_table(overall_contrasts, "overall_contrasts.csv", ["a", "b", "view", "metric"], ["difference", "n_repeats", "minimum", "maximum"]),
    }

    for name, h in source_hashes.items():
        assert sha(REPO/name) == h
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_checks).to_csv(OUTPUT / "model_checks.csv", index=False)
    overall.to_csv(OUTPUT / "recomputed_overall_metrics.csv", index=False)
    overall_contrasts.to_csv(OUTPUT / "recomputed_overall_contrasts.csv", index=False)
    report = {"status": "PASS", "utc": datetime.now(timezone.utc).isoformat(), "new_cells": 120,
        "baseline_cells": 90, "outer_metric_values": len(values), "max_new_saved_metric_difference": max_saved_metric,
        "max_new_train_metric_difference": max_train_metric, "max_raw_prediction_difference": max_prediction,
        "max_calibrated_prediction_difference": max_calibration, "table_checks": table_checks,
        "source_identity": freeze["identity_digest"], "frozen_sources_unchanged": len(frozen_hashes),
        "prior_baseline_files_unchanged": len(prior_hashes), "external_access": False, "training_performed": False,
        "limits": ["Same observed development dataset; no independent clinical validation", "No uncertainty inference", "Not a full audit of all1920 nested fits; checker verifies final predictions, alignment, supplied train metrics, baselines and aggregates"]}
    write(OUTPUT / "verification.json", report)
    write(OUTPUT / "provenance.json", {"input_hashes": source_hashes, "runtime": runtime_identity(),
        "script_sha256": sha(Path(__file__)), "freeze_sha256": sha(RUN_ROOT / "freeze.json"),
        "completion_sha256": sha(RUN_ROOT / "completion.json"), "exit_code": 0,
        "command": ".venv/bin/python scripts/check_smart_repair_results.py"})
    print(json.dumps(report, indent=2))
    print(overall[(overall.view == "calibrated") & (overall.metric.isin(["pauc", "ap", "bce"]))].pivot(index="arm", columns="metric", values="value").to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write(OUTPUT / "failure.json", {"type": type(exc).__name__, "traceback": traceback.format_exc(), "exit_code": 1})
        print(f"FAIL: {type(exc).__name__}; see ignored independent_check/failure.json", file=sys.stderr)
        raise SystemExit(1)
