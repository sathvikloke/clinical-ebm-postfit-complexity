
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba

from .core import (FINAL_ARMS, FOLDS, HALVES, METRICS, REPEATS, REPO, STAB_ARMS, IntegrityError, S3, array_digest,
                   filehash, ledger_events, read, write)
from .final import FINAL_SPECS
from .stability import paired_half_row


def final_entry(root, intake, arm, repeat):
    path = root / "private" / "final" / arm / f"r{repeat}"
    comp = read(path / "completion.json")
    spec = FINAL_SPECS[arm]
    fs = intake.fs(spec["input"])
    base = {"arm": arm, "repeat": repeat, "role": spec["role"], "input": spec["input"], "features": list(fs.names),
            "feature_digest": fs.digest, "disposition": comp["state"],
            "completion": str((path / "completion.json").relative_to(root)),
            "completion_sha256": filehash(path / "completion.json")}
    if comp["state"] == "historical_reuse_verified":
        d = REPO / comp["source_dir"]
        return {**base, "physical_owner": f"v1:{comp['historical_arm']}:r{repeat}", "source_campaign": "smart_interactions_v1 E7",
                "model_path": str((d / "model.joblib").relative_to(REPO)), "model_sha256": comp["model_sha256"],
                "calibrator_path": str((d / "calibrator.json").relative_to(REPO)),
                "calibrator_sha256": comp["calibrator_sha256"], "calibration": comp["calibration"],
                "cutoff": comp["cutoff"], "cutoff_repr": comp["cutoff_repr"], "model_identity": comp["historical_identity"],
                "selection_rule": "v1 four-candidate select_candidate (historical, unchanged)",
                "selected_recipe": comp["selected_candidate"], "inner_scores": str((d / "inner_scores.csv").relative_to(REPO)),
                "calibration_oof": str((d / "oof.parquet").relative_to(REPO)), "terms": comp["terms"],
                "model_bytes": comp["model_bytes"], "seed_scheme": comp["seed_scheme"]}
    src_path = path
    if comp["state"] == "aliased_verified":
        src_path = root / Path(comp["source_completion"]).parent
        scomp = read(src_path / "completion.json")
        attempt = scomp["attempt"]
    else:
        attempt = comp["attempt"]
    d = src_path / attempt
    res = read(d / "result.json")
    physical_arm = comp.get("alias_of", arm)
    return {**base, "physical_owner": f"v4:{physical_arm}:r{repeat}", "source_campaign": "smart_validation_v4",
            "model_path": str((d / "model.joblib").relative_to(REPO)), "model_sha256": filehash(d / "model.joblib"),
            "calibrator_path": str((d / "calibrator.json").relative_to(REPO)),
            "calibrator_sha256": filehash(d / "calibrator.json"), "calibration": res["calibration"],
            "cutoff": res["cutoff"], "cutoff_repr": repr(res["cutoff"]), "model_identity": res["identity_digest"],
            "selection_rule": res["selection"]["rule"], "selected_recipe": res["selected_recipe"],
            "selected_position": res["selected_position"],
            "inner_scores": str((d / "inner_scores.csv").relative_to(root)) if (d / "inner_scores.csv").exists() else
            comp.get("shared_inner", res.get("shared_inner", {})).get("parent_completion"),
            "calibration_oof": str((d / "calibration_oof.parquet").relative_to(root)), "terms": res["terms"],
            "model_bytes": res["model_bytes"], "seed_scheme": "v2 seed(repeat,rows,'learner') via frozen v2 helper",
            "alias_of": comp.get("alias_of")}


def build_inventory(root, intake):
    inv = []
    for r in REPEATS:
        for a in FINAL_ARMS:
            inv.append(final_entry(root, intake, a, r))
    if len(inv) != 24:
        raise IntegrityError("final inventory needs 24 entries")
    return inv


def inventory_table(inv):
    rows = []
    for e in inv:
        rec = e["selected_recipe"]
        rows.append({"arm": e["arm"], "repeat": e["repeat"], "role": e["role"], "input": e["input"],
                     "disposition": e["disposition"], "physical_owner": e["physical_owner"],
                     "source_campaign": e["source_campaign"], "selection_rule": e["selection_rule"],
                     "selected_k": rec.get("k"), "selected_interaction_bins": rec.get("bins"),
                     "selected_max_bins": rec.get("max_bins"), "selected_reg_lambda": rec.get("reg_lambda"),
                     "selected_max_leaf_nodes": rec.get("max_leaf_nodes"),
                     "selected_l2": rec.get("l2_regularization"), "selected_min_samples_leaf": rec.get("min_samples_leaf"),
                     "inner_scores": e["inner_scores"], "calibration_oof": e["calibration_oof"],
                     "model_sha256": e["model_sha256"], "calibrator_sha256": e["calibrator_sha256"],
                     "cutoff": e["cutoff"], "effective_slope": e["calibration"]["effective_slope"],
                     "model_identity": e["model_identity"]})
    return pd.DataFrame(rows)


def complexity_table(inv):
    rows = []
    for e in inv:
        t = e["terms"]
        rows.append({"arm": e["arm"], "repeat": e["repeat"], "physical_owner": e["physical_owner"],
                     "model_bytes_joblib": e["model_bytes"],
                     "calibrator_bytes_json": len(json.dumps({k: e["calibration"][k] for k in ("a_", "b_")}).encode()) +
                     len(e["cutoff_repr"]),
                     "requested_k": e["selected_recipe"].get("k"), "n_main": t.get("n_main"), "n_pairs": t.get("n_pairs"),
                     "nonzero_mains": t.get("nonzero_mains"), "nonzero_pairs": t.get("nonzero_pairs"),
                     "total_cells": t.get("total_cells"), "pair_cells": t.get("pair_cells"),
                     "hgb_trees": t.get("n_trees"), "hgb_total_nodes": t.get("total_nodes"),
                     "hgb_total_leaves": t.get("total_leaves"), "n_features": t.get("n_features"),
                     "serialization": "joblib.dump default (no compression); calibrator stored as JSON parameters"})
    return pd.DataFrame(rows)


def pair_inventory(inv):
    rows = []
    for e in inv:
        for p, nm in zip(e["terms"].get("pairs", []), e["terms"].get("pair_names", [])):
            rows.append({"arm": e["arm"], "repeat": e["repeat"], "i": p[0], "j": p[1], "feature_i": nm[0],
                         "feature_j": nm[1]})
    return pd.DataFrame(rows)


def latency(inv, intake, warmup=5, timed=20):


    ds = intake.ds
    order = np.sort(ds.row_index)
    measured, samples, rows = {}, [], []
    load0 = os.getloadavg()
    for e in inv:
        owner = e["physical_owner"]
        if owner not in measured:
            model = joblib.load(REPO / e["model_path"])
            fs = intake.fs(e["input"])
            res = {}
            for batch in (1, 128):
                ids = order[:batch]
                X = S3.matrix(ds, fs, ids)
                for path_name in ("raw_model", "model_plus_calibrator"):
                    def call():
                        p = positive_proba(model, X)
                        return apply_sigmoid(e["calibration"], p)[0] if path_name == "model_plus_calibrator" else p
                    for _ in range(warmup):
                        call()
                    ts = []
                    for i in range(timed):
                        t0 = time.perf_counter_ns()
                        call()
                        ts.append((time.perf_counter_ns() - t0) / 1e3)
                        samples.append({"physical_owner": owner, "batch": batch, "path": path_name, "call": i,
                                        "elapsed_us": ts[-1]})
                    a = np.asarray(ts)
                    res[(batch, path_name)] = {"median_us": float(np.median(a)), "min_us": float(a.min()),
                                               "max_us": float(a.max()),
                                               "iqr_us": float(np.percentile(a, 75) - np.percentile(a, 25)),
                                               "membership_digest": array_digest(ids)}
            measured[owner] = res
        for (batch, path_name), v in measured[owner].items():
            rows.append({"arm": e["arm"], "repeat": e["repeat"], "physical_owner": owner, "batch": batch,
                         "path": path_name, "warmup_calls": warmup, "timed_calls": timed, **v,
                         "linked_measurement": owner != f"v4:{e['arm']}:r{e['repeat']}" and owner.startswith("v4")})
    ctx = {"loadavg_start": load0, "loadavg_end": os.getloadavg(), "machine": platform.machine(),
           "platform": platform.platform(), "threads": {k: os.environ.get(k) for k in
                                                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "physical_models_measured": len(measured), "logical_entries": len(inv),
           "exclusions": "CSV parsing, disk loading, feature extraction; data already in memory",
           "process": "single coordinator process after the fitting pool exited"}
    return pd.DataFrame(rows), pd.DataFrame(samples), ctx


def stability_tables(root, intake):
    cov, pairs, problems = [], [], []
    for arm in STAB_ARMS:
        for r in REPEATS:
            for f in FOLDS:
                got = {}
                for h in HALVES:
                    path = root / "private" / "stability" / arm / f"r{r}" / f"f{f}" / f"h{h}"
                    comp = read(path / "completion.json")
                    d = path / comp["attempt"]
                    res = read(d / "result.json")
                    got[h] = (res, pd.read_parquet(d / "predictions.parquet"))
                    t = res["terms"]
                    cov.append({"arm": arm, "repeat": r, "fold": f, "half": h, "n_half": res["n_half"],
                                "half_events": res["half_events"], "half_groups": res["half_groups"],
                                "n_eval": res["n_eval"], "eval_events": res["eval_events"],
                                "calibration_folds": 3, "fits": res["fits"], "identity": res["identity_digest"],
                                "n_pairs": t.get("n_pairs"), "nonzero_pairs": t.get("nonzero_pairs"),
                                "nonzero_mains": t.get("nonzero_mains"), "raw_distinct": res["raw_distinct"],
                                "effective_slope": res["calibration"]["effective_slope"],
                                "orientation_flag": res["calibration"]["orientation_flag"],
                                "cutoff": res["cutoff"], "sentinel": res["train_policy"]["is_no_positive_sentinel"],
                                **{f"raw_{m}": res["raw"][m] for m in METRICS},
                                **{f"cal_{m}": res["calibrated"][m] for m in METRICS},
                                **{f"policy_{k}": res["policy"][k] for k in ("sensitivity", "observed_specificity",
                                                                              "TP", "FP", "TN", "FN")},
                                "zero_pair_degenerate": bool((t.get("n_pairs") or 0) > 0 and t.get("nonzero_pairs") == 0),
                                "prediction_artifact": str((d / "predictions.parquet").relative_to(root)),
                                "warnings": len(res["warnings"])})
                pairs.append(paired_half_row(arm, r, f, got[0][0], got[1][0], got[0][1], got[1][1],
                                             arm in ("STAB_NATIVE10_F", "STAB_NATIVE50_F")))
    cov, pairs = pd.DataFrame(cov), pd.DataFrame(pairs)
    num = [c for c in pairs.columns if pairs[c].dtype.kind in "fi" and c not in ("repeat", "fold")]
    summ = []
    for arm, g in pairs.groupby("arm"):
        row = {"arm": arm, "paired_partitions": len(g)}
        for c in num:
            v = g[c].dropna()
            row[f"{c}_mean"] = float(v.mean()) if len(v) else None
            row[f"{c}_n_defined"] = int(len(v))
        summ.append(row)
    return cov, pairs, pd.DataFrame(summ)


def fit_ledger(root):
    ev = ledger_events(root)
    starts = {e["fit_id"]: e for e in ev if e["event"] == "start"}
    done = {e["fit_id"]: e for e in ev if e["event"] == "complete"}
    failed = {e["fit_id"]: e for e in ev if e["event"] == "failed"}
    interrupted = [f for f in starts if f not in done and f not in failed]
    accepted = set()
    for p in list((root / "private" / "final").glob("*/r*/completion.json")) + \
            list((root / "private" / "stability").glob("*/r*/f*/h*/completion.json")):
        c = read(p)
        if c["state"] != "completed_verified":
            continue
        for f in read(p.parent / c["attempt"] / "fits.json"):
            accepted.add(f["fit_id"])
    fam = {}
    for fid, e in starts.items():
        key = e["kind"]
        x = fam.setdefault(key, {"started": 0, "completed": 0, "failed": 0, "interrupted": 0, "accepted": 0,
                                 "completed_not_accepted": 0, "bag_or_estimator_completed": 0, "fit_seconds": 0.0})
        x["started"] += 1
        if fid in done:
            x["completed"] += 1
            x["bag_or_estimator_completed"] += done[fid]["native_bags"] or 1
            x["fit_seconds"] += done[fid]["seconds"]
            if fid in accepted:
                x["accepted"] += 1
            else:
                x["completed_not_accepted"] += 1
        elif fid in failed:
            x["failed"] += 1
        else:
            x["interrupted"] += 1
    attempts = {"final_attempt_dirs": len(list((root / "private" / "final").glob("*/r*/attempt_*"))),
                "stability_attempt_dirs": len(list((root / "private" / "stability").glob("*/r*/f*/h*/attempt_*"))),
                "failure_receipts": len(list((root / "private").rglob("failure.json")))}
    return {"start_events": len(starts), "completed": len(done), "failed": len(failed), "interrupted": len(interrupted),
            "accepted": len(accepted), "by_kind": fam, "attempt_dirs": attempts,
            "bag_or_estimator_completed": int(sum(v["bag_or_estimator_completed"] for v in fam.values()))}


def training_controls(root, inv):
    rows = []
    for e in inv:
        if e["source_campaign"] != "smart_validation_v4":
            continue
        d = REPO / Path(e["model_path"]).parent
        res = read(d / "result.json")
        c = res["controls"]
        rows.append({"arm": e["arm"], "repeat": e["repeat"], "physical_owner": e["physical_owner"],
                     "view_note": "training control (parent-label selection + all-OOF sigmoid)",
                     **{f"oof_raw_{m}": c["raw_oof"][m] for m in METRICS},
                     **{f"oof_cal_{m}": c["calibrated_oof"][m] for m in METRICS},
                     "oof_policy_specificity": c["train_policy_oof"]["train_specificity"],
                     "oof_policy_sensitivity": c["train_policy_oof"]["train_sensitivity"],
                     "in_sample_final_raw_pauc": c["in_sample_final_raw"]["pauc"], "fits": res["fits"],
                     "fit_seconds": res["fit_seconds"]})
    return pd.DataFrame(rows)


def selection_table(root, inv):
    rows = []
    for e in inv:
        if e["source_campaign"] != "smart_validation_v4" or e["disposition"] == "aliased_verified":
            continue
        res = read(REPO / Path(e["model_path"]).parent / "result.json")
        sel = res["selection"]
        if "stage2" in sel:
            for w in sel["stage2"]:
                rows.append({"arm": e["arm"], "repeat": e["repeat"], "stage": "stage2_capacity_winner",
                             "capacity": w["arm"], "winner_reg_position": w["winner_candidate"],
                             "mean_pauc": w["mean_pauc"], "mean_ap": w["mean_ap"], "mean_bce": w["mean_bce"],
                             "chosen": w["candidate_position"] == sel["capacity_position"]})
        rows.append({"arm": e["arm"], "repeat": e["repeat"], "stage": "final_choice",
                     "capacity": f"K{e['selected_recipe'].get('k')}_B{e['selected_recipe'].get('bins')}",
                     "winner_reg_position": sel.get("winner_reg_position"), "chosen": True,
                     "selected_position": res["selected_position"]})
    return pd.DataFrame(rows)
