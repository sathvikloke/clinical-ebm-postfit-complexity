
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import data as D
from . import models as M
from .aggregate import build_tables  # noqa: F401  (tables are regenerated in memory below)
from .aggregate import load_cells, overall_means, paired_differences, repeat_means
from .common import REPO, digest_json, read_json, rel, sha256_file
from .coordinator import cell_inventory, load_intake
from .metrics import design_threshold
from .protect import compare, snapshot
from .splits import cell_splits

TABLE_TOL = 1e-12


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=None, kind="fresh_recomputation"):
        self.items.append({"check": name, "ok": bool(ok), "kind": kind, **({"detail": detail} if detail is not None else {})})
        return ok

    @property
    def failed(self):
        return [c for c in self.items if not c["ok"]]


def independent_gate(fold: pd.DataFrame) -> dict:

    means = {}
    for arm in M.ARM_ORDER:
        reps = {}
        for repeat in sorted(set(fold.repeat)):
            vals = fold[(fold.arm == arm) & (fold.repeat == repeat)]
            reps[repeat] = {m: sum(vals[m]) / len(vals) for m in ("pauc", "ap", "bce")}
        means[arm] = {"rep": reps, **{m: sum(r[m] for r in reps.values()) / len(reps) for m in ("pauc", "ap", "bce")}}
    best = None
    for arm in M.FULL_ARMS:
        if best is None:
            best = arm
            continue
        a, b = means[arm], means[best]
        if (a["pauc"], a["ap"], -a["bce"]) > (b["pauc"], b["ap"], -b["bce"]):
            best = arm
    R, G = means["R_GAM"], means["C_GAM"]
    pos = sum(1 for k in R["rep"] if R["rep"][k]["pauc"] - G["rep"][k]["pauc"] > 0)
    flags = [R["pauc"] - G["pauc"] > 0, pos >= 2, R["pauc"] - means["S_A_GAM"]["pauc"] > 0,
             R["pauc"] - means["S_B_GAM"]["pauc"] > 0, R["pauc"] >= means[best]["pauc"] - 0.01,
             R["ap"] >= means[best]["ap"] - 0.02, R["pauc"] >= means["C_HGB"]["pauc"] - 0.005]
    return {"best_full": best, "flags": flags, "all_pass": all(flags)}


def _close_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            if not np.allclose(x.astype(float), y.astype(float), rtol=0, atol=TABLE_TOL, equal_nan=True):
                return False
        elif not (pd.Series(x).astype(str).to_numpy() == pd.Series(y).astype(str).to_numpy()).all():
            return False
    return True


def verify_development(ctx, deep: bool = True) -> dict:
    ch = Checks()
    cfg = ctx.cfg
    man = read_json(ctx.intake_dir / "intake_manifest.json")
    paths = D.input_paths(cfg, ctx.input_root)
    ch.add("derivation_sha_unchanged", sha256_file(paths["derivation"]) == man["derivation"]["sha256"] == cfg["inputs"]["derivation"]["sha256"])
    ch.add("external_byte_hash_unchanged", sha256_file(paths["external"]) == cfg["inputs"]["external"]["sha256"],
           "byte hash only")
    ch.add("config_sha_unchanged", sha256_file(ctx.config_path) == man["config"]["sha256"])
    ch.add("analysis_config_sha_unchanged", (sha256_file(ctx.analysis_config_path) if ctx.analysis_config_path.exists() else None)
           == man["analysis_config"]["sha256"])
    ch.add("semantic_gate_passed", read_json(ctx.intake_dir / "semantic_evidence.json")["passed"], kind="stored_record")
    snap = read_json(ctx.intake_dir / "protected_snapshot.json")["snapshot"]
    problems = compare(snap, snapshot(tuple(snap.keys())))
    ch.add("protected_roots_unchanged", not problems, problems or "metadata+small-file content snapshot equal")
    rec = load_intake(ctx)
    y = rec["data"]["y"].astype(np.int64)
    groups = rec["groups"]
    ch.add("labels_match_private_copy", np.array_equal(
        pd.read_parquet(ctx.intake_dir / "private" / "derivation_labels.parquet")["y"].to_numpy(), y))

    inv = cell_inventory(ctx, verify_hashes=True)
    expected = len(ctx.expected_cells())
    done = [r for r in inv if r["completed_dir"]]
    ch.add("all_outer_cells_completed", len(done) == expected == cfg["evaluation"]["outer_completed_cells"],
           f"{len(done)}/{expected}")
    n_rows = y.size
    cov_ok = True
    for repeat in cfg["repeats"]:
        for f in range(cfg["evaluation"]["outer_folds"]):
            sp = cell_splits(rec["splits"], repeat, f)
            if np.intersect1d(groups[sp["train"]], groups[sp["test"]]).size:
                cov_ok = False
            for name in ("inner", "cal_research", "cal_published"):
                for tr, te in sp[name]:
                    if np.intersect1d(groups[tr], groups[te]).size or np.setdiff1d(np.union1d(tr, te), sp["train"]).size:
                        cov_ok = False
        tests = np.concatenate([cell_splits(rec["splits"], repeat, f)["test"] for f in range(cfg["evaluation"]["outer_folds"])])
        cov_ok = cov_ok and tests.size == n_rows and np.unique(tests).size == n_rows
    ch.add("splits_partition_rows_and_no_group_crossing", cov_ok)

    pred_ok, prob_ok, thr_ok, repro_ok, hash_ok = True, True, True, True, True
    details = []
    for r in done:
        d = Path(r["completed_dir"])
        res = read_json(d / "result.json")
        sp = cell_splits(rec["splits"], r["repeat"], r["fold"])
        p = pd.read_parquet(d / "predictions.parquet")
        if not np.array_equal(np.sort(p.row_index.to_numpy()), sp["test"]) or p.row_index.duplicated().any():
            pred_ok = False; details.append(f"rows {d}")
        pr = p.probability.to_numpy()
        if not (np.isfinite(pr).all() and (pr >= 0).all() and (pr <= 1).all()):
            prob_ok = False
        if (p.model_sha256 != res["artifacts"]["model.joblib"]).any() or (p.fit_identity != res["identity"]["digest"]).any():
            hash_ok = False
        if not np.array_equal(p.policy_positive.to_numpy(), pr >= res["policy"]["cutoff"]):
            thr_ok = False; details.append(f"policy flags {d}")
        if deep:
            model = joblib.load(d / "model.joblib")
            arm = next(a for a in M.arms(cfg) if a["id"] == r["arm"])
            cols = [rec["data"]["columns"].index(c) for c in M.arm_columns(cfg, arm)]
            Xa = rec["data"]["X"][:, cols]
            p_test = M.predict_positive(model, Xa[p.row_index.to_numpy()])
            if not np.array_equal(p_test, pr):
                repro_ok = False; details.append(f"prediction regeneration {d}")
            p_train = M.predict_positive(model, Xa[sp["train"]])
            cut, table, _ = design_threshold(y[sp["train"]], p_train, cfg["evaluation"]["policy"]["target_training_specificity"])
            stored = pd.read_parquet(d / "threshold_candidates.parquet")
            if cut != res["policy"]["cutoff"] or not table.equals(stored):
                thr_ok = False; details.append(f"threshold regeneration {d}")
    ch.add("predictions_cover_exact_eval_rows", pred_ok)
    ch.add("probabilities_finite_in_unit_interval", prob_ok)
    ch.add("prediction_model_and_identity_hashes_consistent", hash_ok)
    ch.add("threshold_provenance_and_policy_flags_regenerated", thr_ok, "deep" if deep else "flags only")
    if deep:
        ch.add("stored_models_regenerate_predictions_exactly", repro_ok)
    if details:
        ch.add("detail_list_empty", False, details[:20])

    loaded = load_cells(inv, y)
    fold = loaded["fold"]
    stored_metric_ok = True
    for _, row in fold.iterrows():
        res = read_json(Path(row.attempt_dir) / "result.json")
        for m in ("pauc", "ap", "auroc", "bce", "brier"):
            if res["metrics"][m] != row[m]:
                stored_metric_ok = False
    ch.add("cell_result_metrics_equal_recomputation", stored_metric_ok)

    indep = True
    for _, row in fold.iterrows():
        p = pd.read_parquet(Path(row.attempt_dir) / "predictions.parquet")
        yy = y[p.row_index.to_numpy()]
        if roc_auc_score(yy, p.probability, max_fpr=0.1) != row.pauc or average_precision_score(yy, p.probability) != row.ap:
            indep = False
    ch.add("direct_sklearn_pauc_ap_recomputation", indep)

    tables = ctx.out / "tables"
    if len(fold):
        rep = repeat_means(fold)
        ovr = overall_means(rep)
        diffs = paired_differences(fold, rep)
        regen = {"fold_metrics.csv": fold.drop(columns=["attempt_dir"]), "repeat_means.csv": rep,
                 "overall_means.csv": ovr, "paired_differences_fold.csv": diffs["fold"],
                 "paired_differences_repeat.csv": diffs["repeat"], "paired_differences_mean.csv": diffs["mean"]}
        for name, frame in regen.items():
            path = tables / name
            ok = path.exists() and _close_frame(pd.read_csv(path), frame.reset_index(drop=True))
            ch.add(f"table_regenerates:{name}", ok)
        oof = read_json(tables / "oof_index.json") if (tables / "oof_index.json").exists() else []
        oof_ok = len(oof) == len(M.ARM_ORDER) * len(cfg["repeats"]) and all(
            o["rows"] == n_rows == o["unique_rows"] and sha256_file(o["path"]) == o["sha256"] for o in oof)
        ch.add("oof_exports_complete_and_hashed", oof_ok, f"{len(oof)} files")
        gate_path = ctx.out / "gate.json"
        if gate_path.exists() and len(done) == expected:
            gate = read_json(gate_path)
            ig = independent_gate(fold)
            stored_flags = [c["passed"] for c in gate.get("conditions", [])]
            ch.add("gate_recomputed_independently", stored_flags == ig["flags"] and
                   gate["comparator_selection"]["selected"] == ig["best_full"],
                   {"independent_flags": ig["flags"], "best_full": ig["best_full"]})
    ch.add("output_root_git_ignored", _git_ignored(ctx.out))
    events = (ctx.out / "events.jsonl").read_text() if (ctx.out / "events.jsonl").exists() else ""
    ext_loaded = '"external_predictors_load"' in events
    gate_cat = read_json(ctx.out / "gate.json")["category"] if (ctx.out / "gate.json").exists() else None
    if gate_cat != "DEV_GATE_PASS":
        ch.add("no_external_inference_without_pass", not ext_loaded and not (ctx.out / "external" / "predictions").exists(),
               "event log and filesystem; not a proof of every access boundary")
    return {"checks": ch.items, "n_checks": len(ch.items), "n_failed": len(ch.failed),
            "development_ok": not ch.failed, "deep": deep}


def verify_final_and_export(ctx) -> dict:
    from .final import check_export_preconditions, final_inventory
    ch = Checks()
    inv = final_inventory(ctx)
    ch.add("final_models_complete", all(r["result"] for r in inv) and len(inv) == 30, f"{sum(bool(r['result']) for r in inv)}/30")
    try:
        fr = check_export_preconditions(ctx)
        ch.add("export_preconditions_hold", True)
    except Exception as exc:
        ch.add("export_preconditions_hold", False, str(exc))
        return {"checks": ch.items, "n_failed": len(ch.failed), "ok": False}
    idx_path = ctx.out / "external" / "EXPORT_INDEX.json"
    if idx_path.exists():
        idx = read_json(idx_path)
        ok = idx["n_exports"] == 30 and all(sha256_file(REPO / e["path"] if not Path(e["path"]).is_absolute() else e["path"]) == e["sha256"]
                                            for e in idx["exports"])
        ch.add("external_exports_hashed", ok)
        cols_ok = True
        for e in idx["exports"]:
            p = pd.read_parquet(REPO / e["path"] if not Path(e["path"]).is_absolute() else e["path"])
            if D.OUTCOME in p.columns or len(p) != ctx.cfg["inputs"]["external"]["published_rows"]:
                cols_ok = False
            if not np.isfinite(p.probability).all():
                cols_ok = False
        ch.add("external_exports_have_no_outcome_and_all_rows", cols_ok)
        ch.add("exports_bound_to_freeze", idx["freeze_digest"] == fr["freeze_digest"])
    return {"checks": ch.items, "n_failed": len(ch.failed), "ok": not ch.failed}


def _git_ignored(path) -> bool:
    try:
        r = subprocess.run(["git", "check-ignore", "-q", str(Path(path) / "probe.parquet")], cwd=REPO,
                           capture_output=True)
        if Path(path).resolve().is_relative_to(REPO):
            return r.returncode == 0
        return True
    except Exception:
        return False


__all__ = ["verify_development", "verify_final_and_export", "independent_gate", "digest_json", "rel", "math"]
