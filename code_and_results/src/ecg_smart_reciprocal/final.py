
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from .aggregate import GATE_PASS
from .common import (SmartError, derive_seed, digest_json, full_source_identity, now, read_json, rel,
                     scientific_source_digest, sha256_file, write_csv, write_joblib, write_json, write_parquet)
from .metrics import design_threshold
from .splits import group_kfold, to_relative


def model_dir(stored: str) -> Path:
    from .common import REPO
    return Path(stored) if Path(stored).is_absolute() else REPO / stored


def final_seeds(cfg, repeat) -> dict:
    return {"inner": derive_seed("final_inner", repeat), "cal_research": derive_seed("final_calibration_research", repeat),
            "cal_published": derive_seed("final_calibration_published", repeat),
            "estimator": derive_seed("final_estimator", repeat)}


def final_task(task: dict) -> dict:

    from .cell import WarningLog, canonical_candidate, failure_record, inner_selection, select_candidate
    from .coordinator import Ctx, _limit_threads, load_intake
    _limit_threads()
    ctx = Ctx.from_dict(task["ctx"])
    rec = load_intake(ctx)
    cfg = ctx.cfg
    arm_id, repeat = task["arm"], int(task["repeat"])
    arm = next(a for a in M.arms(cfg) if a["id"] == arm_id)
    X = rec["data"]["X"][:, [rec["data"]["columns"].index(c) for c in M.arm_columns(cfg, arm)]]
    y = rec["data"]["y"].astype(np.int64)
    groups = rec["groups"]
    all_idx = np.arange(y.size, dtype=np.int64)
    seeds = final_seeds(cfg, repeat)
    if arm["family"] == "published_rf":
        seeds["published_rf_internal_random_state"] = M.PUBLISHED_RF_SEED
    ev = cfg["evaluation"]
    inner = group_kfold(all_idx, y, groups, ev["inner_folds"], seeds["inner"])
    published = arm["family"] == "published_rf"
    spec = M.calibration_spec(cfg, arm)
    cal = group_kfold(all_idx, y, groups, spec["folds"], seeds["cal_published" if published else "cal_research"])
    identity_body = {"stage": "final", "config_sha256": cfg["_sha256"], "arm": arm, "seed_context": repeat,
                     "seeds": seeds, "derivation_sha256": rec["manifest"]["derivation"]["sha256"],
                     "group_digest": rec["manifest"]["groups"]["digest"],
                     "inner_digest": digest_json([(a.tolist(), b.tolist()) for a, b in inner]),
                     "cal_digest": digest_json([(a.tolist(), b.tolist()) for a, b in cal]),
                     "versions": rec["manifest"]["versions"], "scientific_source": scientific_source_digest()}
    identity = {**identity_body, "digest": digest_json(identity_body)}
    root = ctx.out / "final" / f"{arm_id}__s{repeat}" / identity["digest"][:16]
    for a in sorted(root.glob("attempt_*")):
        if (a / "result.json").exists():
            res = read_json(a / "result.json")
            if res["identity"]["digest"] == identity["digest"] and sha256_file(a / "model.joblib") == res["model_sha256"]:
                return {"status": "reused", "dir": str(a), "arm": arm_id, "repeat": repeat}
    attempts = len(list(root.glob("attempt_*")))
    max_attempts = int(cfg["operations"]["max_attempts_per_fit"])
    while attempts < max_attempts:
        attempts += 1
        adir = root / f"attempt_{attempts:03d}"
        adir.mkdir(parents=True, exist_ok=False)
        prior_conv = any((p / "failure.json").exists() and read_json(p / "failure.json").get("convergence_failure")
                         for p in root.glob("attempt_*") if p != adir)
        max_iter = M.RETRY_MAX_ITER if prior_conv else cfg["grids"]["lr"]["max_iter"]
        try:
            t0 = time.perf_counter()
            wlog = WarningLog()
            if published:
                pos, cand = 0, M.candidates(cfg, arm)[0]
                cand_table = pd.DataFrame([{"candidate_position": 0, "candidate": canonical_candidate(cand),
                                            "selection": "fixed_single_published_configuration"}])
            else:
                folds, cand_table = inner_selection(cfg, arm, X, y, inner, seeds["estimator"], max_iter, wlog, "final_inner")
                pos = select_candidate(cand_table)
                cand = M.candidates(cfg, arm)[pos]
                cand_table["selected"] = cand_table.candidate_position == pos
                write_csv(adir / "inner_fold_scores.csv", folds)
            calibrated = M.build_calibrated(cfg, arm, cand, seeds["estimator"], to_relative(all_idx, cal), max_iter)
            wlog.run("final_calibrated_refit", calibrated.fit, X, y)
            p_all = M.predict_positive(calibrated, X)
            cutoff, thr_table, thr_info = design_threshold(y, p_all, ev["policy"]["target_training_specificity"])
            model_sha = write_joblib(adir / "model.joblib", calibrated)
            write_parquet(adir / "threshold_candidates.parquet", thr_table)
            write_csv(adir / "candidates.csv", cand_table)
            dims = M.fitted_dimensions(calibrated)
            res = {"status": "completed", "completed_utc": now(), "identity": identity, "arm": arm_id,
                   "seed_context": repeat, "selected_candidate_position": pos, "selected_candidate": cand,
                   "calibration": {**spec, "classes": [int(c) for c in calibrated.classes_],
                                   "n_calibrated_classifiers": len(calibrated.calibrated_classifiers_)},
                   "effective_logistic_max_iter": int(max_iter), "threshold": thr_info, "cutoff": cutoff,
                   "transformed_dim": dims["transformed_dim"], "feature_names": dims["feature_names"],
                   "model_sha256": model_sha, "model_bytes": (adir / "model.joblib").stat().st_size,
                   "warnings": wlog.records, "wall_s": time.perf_counter() - t0, "pid": os.getpid(),
                   "threshold_scope": "explicitly in-sample: calibrated model on all derivation rows"}
            write_json(adir / "result.json", res)
            return {"status": "completed", "dir": str(adir), "arm": arm_id, "repeat": repeat}
        except Exception as exc:
            failure_record(adir, exc, identity, {"attempt": attempts})
    return {"status": "exhausted", "dir": str(root), "arm": arm_id, "repeat": repeat}


def final_inventory(ctx) -> list:
    rows = []
    for repeat in ctx.cfg["repeats"]:
        for arm_id in M.ARM_ORDER:
            base = ctx.out / "final" / f"{arm_id}__s{repeat}"
            done = sorted(base.glob("*/attempt_*/result.json")) if base.exists() else []
            res = [read_json(p) for p in done]
            res = [r for r in res if r.get("identity", {}).get("scientific_source") == scientific_source_digest()]
            rows.append({"arm": arm_id, "repeat": repeat, "result": res[-1] if res else None,
                         "dir": str(done[-1].parent) if res else None})
    return rows


def freeze(ctx, gate: dict) -> dict:

    if gate.get("category") != GATE_PASS:
        raise SmartError("freeze refused: development gate did not pass")
    inv = final_inventory(ctx)
    expected = int(ctx.cfg["final_export"]["expected_models_if_gate_passes"])
    missing = [(r["arm"], r["repeat"]) for r in inv if r["result"] is None]
    if missing or len(inv) != expected:
        raise SmartError(f"freeze refused: final models missing {missing}")
    if not ctx.analysis_config_path.exists():
        raise SmartError("freeze refused: analysis contract configs/smart_reciprocal_analysis_v1.json missing")
    intake_manifest = read_json(ctx.intake_dir / "intake_manifest.json")
    models = []
    for r in inv:
        d = Path(r["dir"])
        if sha256_file(d / "model.joblib") != r["result"]["model_sha256"]:
            raise SmartError(f"final model hash mismatch {d}")
        models.append({"arm": r["arm"], "seed_context": r["repeat"], "dir": rel(d), "model_sha256": r["result"]["model_sha256"],
                       "selected_candidate": r["result"]["selected_candidate"], "cutoff": r["result"]["cutoff"],
                       "calibration": r["result"]["calibration"], "seeds": r["result"]["identity"]["seeds"],
                       "identity": r["result"]["identity"]["digest"]})
    body = {"frozen_utc": now(), "study_id": ctx.cfg["study_id"], "primary_method": ctx.cfg["primary_candidate"],
            "config": {"path": rel(ctx.config_path), "sha256": sha256_file(ctx.config_path)},
            "analysis_contract": {"path": rel(ctx.analysis_config_path), "sha256": sha256_file(ctx.analysis_config_path)},
            "feature_manifest": read_json(ctx.intake_dir / "feature_manifest.json"),
            "source": full_source_identity(), "derivation_sha256": intake_manifest["derivation"]["sha256"],
            "external_sha256_expected": ctx.cfg["inputs"]["external"]["sha256"],
            "selected_full_comparator": gate["comparator_selection"]["selected"],
            "gate_digest": digest_json(gate), "models": models, "versions": intake_manifest["versions"]}
    body["freeze_digest"] = digest_json({k: v for k, v in body.items() if k != "frozen_utc"})
    path = ctx.out / "freeze" / "freeze.json"
    if path.exists():
        old = read_json(path)
        if old["freeze_digest"] != body["freeze_digest"]:
            raise SmartError("existing freeze differs; refusing to overwrite")
        return old
    write_json(path, body)
    ctx.event("freeze_written", freeze_digest=body["freeze_digest"])
    return body


def check_export_preconditions(ctx) -> dict:

    gate_path = ctx.out / "gate.json"
    if not gate_path.exists():
        raise SmartError("export refused: no gate record")
    gate = read_json(gate_path)
    if gate.get("category") != GATE_PASS or not gate.get("verification_ok"):
        raise SmartError(f"export refused: gate category {gate.get('category')}")
    ver = ctx.out / "verification.json"
    if not ver.exists() or not read_json(ver).get("development_ok"):
        raise SmartError("export refused: development verification missing or failed")
    fpath = ctx.out / "freeze" / "freeze.json"
    if not fpath.exists():
        raise SmartError("export refused: no freeze record")
    fr = read_json(fpath)
    if len(fr["models"]) != int(ctx.cfg["final_export"]["expected_models_if_gate_passes"]):
        raise SmartError("export refused: freeze lacks the expected 30 models")
    if not ctx.analysis_config_path.exists() or sha256_file(ctx.analysis_config_path) != fr["analysis_contract"]["sha256"]:
        raise SmartError("export refused: analysis contract missing or changed since freeze")
    if sha256_file(ctx.config_path) != fr["config"]["sha256"]:
        raise SmartError("export refused: config changed since freeze")
    if full_source_identity()["scientific_digest"] != fr["source"]["scientific_digest"]:
        raise SmartError("export refused: scientific source changed since freeze")
    if digest_json(gate) != fr["gate_digest"]:
        raise SmartError("export refused: gate record changed since freeze")
    for m in fr["models"]:
        mp = model_dir(m["dir"]) / "model.joblib"
        if not mp.exists() or sha256_file(mp) != m["model_sha256"]:
            raise SmartError(f"export refused: frozen model changed {m['dir']}")
    return fr


def export_external(ctx) -> dict:
    import joblib
    fr = check_export_preconditions(ctx)
    ext_dir = ctx.out / "external"
    index_path = ext_dir / "EXPORT_INDEX.json"
    if index_path.exists():
        idx = read_json(index_path)
        if idx.get("freeze_digest") == fr["freeze_digest"] and idx.get("n_exports") == len(fr["models"]):
            return idx
    ctx.event("external_predictors_load", columns="explicit 74-predictor usecols allowlist; outcome never loaded")
    first_utc = now()
    ext = D.load_external_predictors(ctx.cfg, fr["feature_manifest"]["full_predictors"], ctx.input_root)
    if D.OUTCOME in ext["loaded_columns"]:
        raise SmartError("outcome loaded")
    deriv = D.load_derivation(ctx.cfg, ctx.input_root)
    dhash = set(D.row_vector_hashes(deriv["X"]))
    ehash = D.row_vector_hashes(ext["X"])
    overlap = pd.DataFrame({"source_row_index": ext["row_index"], "vector_hash": ehash,
                            "exact_derivation_vector_overlap": [h in dhash for h in ehash]})
    write_parquet(ext_dir / "cross_cohort_overlap.parquet", overlap)
    diag = {"rows": int(ext["X"].shape[0]), "columns": ext["loaded_columns"], "missing_by_column": ext["missing_by_column"],
            "rows_with_any_missing": int(np.isnan(ext["X"]).any(axis=1).sum()),
            "exact_vector_overlap_rows": int(overlap.exact_derivation_vector_overlap.sum()),
            "external_within_duplicate_vectors": int(len(ehash) - len(set(ehash))), "label_blind": True}
    write_json(ext_dir / "label_blind_diagnostics.json", diag)
    exports = []
    for m in fr["models"]:
        mdir = model_dir(m["dir"])
        model = joblib.load(mdir / "model.joblib")
        arm = next(a for a in M.arms(ctx.cfg) if a["id"] == m["arm"])
        cols = [ext["columns"].index(c) for c in M.arm_columns(ctx.cfg, arm)]
        p = M.predict_positive(model, ext["X"][:, cols])
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise SmartError(f"invalid external probabilities for {m['arm']} s{m['seed_context']}")
        frame = pd.DataFrame({"source_row_index": ext["row_index"], "seed_context": m["seed_context"], "arm": m["arm"],
                              "probability": p, "policy_positive": p >= m["cutoff"], "policy_cutoff": m["cutoff"],
                              "model_sha256": m["model_sha256"], "config_sha256": fr["config"]["sha256"],
                              "source_digest": fr["source"]["digest"], "freeze_digest": fr["freeze_digest"],
                              "exact_derivation_vector_overlap": overlap.exact_derivation_vector_overlap.to_numpy()})
        path = ext_dir / "predictions" / f"{m['arm']}__s{m['seed_context']}.parquet"
        write_parquet(path, frame)
        exports.append({"arm": m["arm"], "seed_context": m["seed_context"], "path": rel(path),
                        "sha256": sha256_file(path), "rows": int(len(frame))})
    idx = {"first_external_inference_utc": first_utc, "completed_utc": now(), "n_exports": len(exports),
           "freeze_digest": fr["freeze_digest"], "exports": exports, "diagnostics": diag,
           "outcome_source_for_codex": rel(D.input_paths(ctx.cfg, ctx.input_root)["external"]),
           "no_outcome_column_read": True, "no_external_metric_computed": True}
    write_json(index_path, idx)
    ctx.event("external_export_complete", n_exports=len(exports))
    return idx
