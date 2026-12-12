
from __future__ import annotations

import fcntl
import json
import os
import socket
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from .common import (REPO, SmartError, append_jsonl, digest_json, full_source_identity, now, read_json, rel,
                     runtime_versions, scientific_source_digest, sha256_file, thread_environment, write_json,
                     write_parquet)
from .protect import PROTECTED_ROOTS, snapshot
from .splits import build_split_manifest, cell_splits, split_table_digest

EXPOSURE_STATEMENT = (
    "SMART external aggregate support was previously inspected (artifacts/public_readiness/acs/smart_counts.json: "
    "row/event counts, duplicate counts, missing-row counts and an exact cross-cohort feature-vector overlap count); "
    "a read-only exploration of the authors' notebook displayed its published five-row external preview. In this "
    "session Claude downloaded the authors' pinned notebook and extracted code cells only (no rendered outputs read). "
    "No project-specific external model evaluation was found. The external release is not an untouched or fully "
    "blinded dataset.")


class Ctx:
    def __init__(self, config_path=D.DEFAULT_CONFIG, output_root=None, input_root=None,
                 analysis_config_path=D.DEFAULT_ANALYSIS_CONFIG, max_workers=None, protected_roots=PROTECTED_ROOTS):
        self.config_path = Path(config_path)
        self.cfg = D.load_config(self.config_path)
        self.out = Path(output_root) if output_root else REPO / self.cfg["output_root"]
        self.input_root = Path(input_root) if input_root else None
        self.analysis_config_path = Path(analysis_config_path)
        self.protected_roots = tuple(protected_roots)
        ops = self.cfg["operations"]
        self.max_workers = int(max_workers or ops["max_parallel_jobs"])
        if self.max_workers > ops["max_parallel_jobs"]:
            raise SmartError(f"max_workers {self.max_workers} exceeds declared {ops['max_parallel_jobs']}")

    def to_dict(self):
        return {"config_path": str(self.config_path), "output_root": str(self.out),
                "input_root": None if self.input_root is None else str(self.input_root),
                "analysis_config_path": str(self.analysis_config_path), "max_workers": self.max_workers,
                "protected_roots": list(self.protected_roots)}

    @classmethod
    def from_dict(cls, d):
        return cls(d["config_path"], d["output_root"], d["input_root"], d["analysis_config_path"], d["max_workers"],
                   d.get("protected_roots", PROTECTED_ROOTS))


    @property
    def intake_dir(self): return self.out / "intake"
    @property
    def cells_dir(self): return self.out / "cells"
    @property
    def events(self): return self.out / "events.jsonl"
    @property
    def state_path(self): return self.out / "state.json"

    def expected_cells(self):
        return [(a, r, f) for r in self.cfg["repeats"] for f in range(self.cfg["evaluation"]["outer_folds"])
                for a in M.ARM_ORDER]

    def event(self, kind, **fields):
        append_jsonl(self.events, {"utc": now(), "event": kind, "pid": os.getpid(), **fields})


class CoordinatorLock:


    def __init__(self, ctx: Ctx, command: str):
        self.path = ctx.out / "coordinator.lock"
        self.command = command
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.seek(0)
            holder = self.handle.read().strip()
            self.handle.close()
            raise SmartError(f"another coordinator holds {self.path}: {holder}")
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "start_utc": now(),
                                      "command": self.command}) + "\n")
        self.handle.flush()
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def lock_holder(ctx: Ctx):

    path = ctx.out / "coordinator.lock"
    if not path.exists():
        return None
    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            text = fh.read().strip()
            return json.loads(text) if text else {"held": True}
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return None




def semantic_evidence(cfg, X, columns) -> dict:

    df = pd.DataFrame(X, columns=columns)
    amp = [c for c in columns if c.startswith(("st80_", "tamp_"))]
    per_col = {}
    for c in amp:
        v = df[c].dropna().to_numpy()
        per_col[c] = {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()),
                      "max": float(v.max()), "frac_pos": float((v > 0).mean()), "frac_neg": float((v < 0).mean()),
                      "frac_zero": float((v == 0).mean()), "all_integer": bool(np.all(v == np.round(v)))}

    def relation(name, predictor, target):
        mask = predictor.notna() & target.notna()
        slope, intercept = np.polyfit(predictor[mask], target[mask], 1)
        r = float(np.corrcoef(predictor[mask], target[mask])[0, 1])
        return {"relation": name, "n": int(mask.sum()), "pearson_r": r, "slope": float(slope),
                "intercept": float(intercept)}

    rel_checks = [
        relation("st80_aVL ~ (st80_I - st80_III)/2", (df.st80_I - df.st80_III) / 2, df.st80_aVL),
        relation("st80_aVF ~ (st80_I + 2*st80_III)/2", (df.st80_I + 2 * df.st80_III) / 2, df.st80_aVF),
        relation("tamp_III ~ tamp_II - tamp_I", df.tamp_II - df.tamp_I, df.tamp_III),
        relation("tamp_aVL ~ (tamp_I - tamp_III)/2", (df.tamp_I - df.tamp_III) / 2, df.tamp_aVL),
        relation("tamp_aVR ~ -(tamp_I + tamp_II)/2", -(df.tamp_I + df.tamp_II) / 2, df.tamp_aVR),
    ]
    prefix_ranges = {p: sorted({(per_col[c]["min"], per_col[c]["max"]) for c in amp if c.startswith(p + "_")})
                     for p in ("st80", "tamp")}
    prefix_envelope = {p: (min(per_col[c]["min"] for c in amp if c.startswith(p + "_")),
                           max(per_col[c]["max"] for c in amp if c.startswith(p + "_"))) for p in ("st80", "tamp")}
    not_standardized = all(abs(r["mean"]) > 1.0 or abs(r["sd"] - 1.0) > 0.5 for r in per_col.values())
    checks = {
        "values_not_z_scored": not_standardized,
        "integer_released_values": all(r["all_integer"] for r in per_col.values()),
        "both_signs_present_every_amplitude_column": all(r["frac_pos"] > 0 and r["frac_neg"] > 0 for r in per_col.values()),
        "tamp_aVR_predominantly_negative": per_col["tamp_aVR"]["frac_neg"] > 0.75,
        "tamp_II_predominantly_positive": per_col["tamp_II"]["frac_pos"] > 0.75,
        "limb_lead_einthoven_relations_r_gt_0_85_slope_0_8_to_1_2": all(
            r["pearson_r"] > 0.85 and 0.8 < r["slope"] < 1.2 for r in rel_checks),
        "same_prefix_columns_reach_shared_clipping_cap": all(
            all(per_col[c]["min"] == env[0] or per_col[c]["max"] == env[1]
                for c in amp if c.startswith(p + "_"))
            for p, env in prefix_envelope.items()),
    }
    return {
        "documented_evidence": {
            "source": cfg["features"]["semantic_gate"]["basis_document"],
            "required": cfg["features"]["semantic_gate"]["required"],
            "summary": ("Codex intake: the official Philips 12-lead algorithm guide (Table 5-15) defines ST80 "
                        "elevation/depression and T amplitude relative to baseline; the authors' pinned notebook "
                        "(commit 6fa548e, blob 340b9d44) loads the CSVs and applies StandardScaler afterwards "
                        "(confirmed in this session from its code cells), so the release itself is not standardized."),
            "unsupported": cfg["features"]["semantic_gate"]["unsupported"],
        },
        "numeric_derivation_only_checks": checks, "per_column": per_col, "relations": rel_checks,
        "prefix_value_bounds": {k: [list(t) for t in v] for k, v in prefix_ranges.items()},
        "prefix_clipping_envelope": {k: list(v) for k, v in prefix_envelope.items()},
        "conclusion": ("PASS: released amplitudes are signed, baseline-relative, uncentered and share units within "
                       "each prefix; absolute physical units remain unverified (released amplitude units)")
        if all(checks.values()) else "BLOCK: numeric evidence contradicts documented sign semantics",
        "passed": bool(all(checks.values())),
    }


def intake(ctx: Ctx) -> dict:

    cfg = ctx.cfg
    path = ctx.intake_dir / "intake_manifest.json"
    deriv = D.load_derivation(cfg, ctx.input_root)
    ext_path = D.input_paths(cfg, ctx.input_root)["external"]
    ctx.event("external_byte_hash", purpose="source integrity only; no parsing of values", file=rel(ext_path))
    ext_sha = sha256_file(ext_path)
    ctx.event("external_header_read", purpose="schema integrity only; first line", file=rel(ext_path))
    ext_header = D.read_header(ext_path)
    groups, gtable = D.duplicate_groups(deriv["X"], deriv["y"])
    split = build_split_manifest(cfg, deriv["y"], groups)
    fm = D.feature_manifest(cfg)
    sem = semantic_evidence(cfg, deriv["X"], deriv["columns"])
    analysis_sha = sha256_file(ctx.analysis_config_path) if ctx.analysis_config_path.exists() else None
    group_digest = digest_json(groups.tolist())
    manifest = {
        "study_id": cfg["study_id"], "config": {"path": rel(ctx.config_path), "sha256": cfg["_sha256"]},
        "analysis_config": {"path": rel(ctx.analysis_config_path), "sha256": analysis_sha},
        "derivation": {"path": rel(deriv["path"]), "sha256": deriv["sha256"], "rows": int(deriv["y"].size),
                       "events": int(deriv["y"].sum()), "columns": 1 + len(deriv["columns"]),
                       "missing_by_column": deriv["missing_by_column"],
                       "rows_with_any_missing": int(np.isnan(deriv["X"]).any(axis=1).sum()),
                       "row_index": "0-based data-row position in the verified CSV (header excluded)"},
        "external": {"path": rel(ext_path), "sha256": ext_sha, "expected_sha256": cfg["inputs"]["external"]["sha256"],
                     "sha_matches": ext_sha == cfg["inputs"]["external"]["sha256"],
                     "header_matches_derivation": ext_header == [cfg["inputs"]["outcome"]] + deriv["columns"],
                     "access_before_gate": "byte hash and header line only (logged as separate events)",
                     "exposure_statement": EXPOSURE_STATEMENT},
        "feature_manifest_digest": fm["digest"],
        "groups": {"n_rows": int(groups.size), "n_groups": int(groups.max() + 1), "digest": group_digest,
                   "multi_row_groups": gtable.attrs["multi_groups"],
                   "definition": "sha256 of canonical tokens of all 74 raw predictors (NaN->'NA', -0.0->0.0, "
                                 "float64 repr); outcome excluded"},
        "splits": {"digest": split["digest"], "seeds": split["seeds"]},
        "semantic_gate_passed": sem["passed"],
        "authors_code_verification": {
            "repository": "zeineb-bouzid/sharing-github-nature-medicine", "commit": cfg["inputs"]["source_commit"],
            "main_ipynb_git_blob": "340b9d4459cb5bc5f757ecdf517639292b9c7be2",
            "matches_tree_listing": True, "read": "code cells only",
            "published_rf": "RandomForestClassifier(class_weight='balanced_subsample', criterion='entropy', n_jobs=-1, "
                            "random_state=42, max_features='log2', n_estimators=20, min_samples_split=0.01, "
                            "min_samples_leaf=0.005, min_impurity_decrease=1e-2, bootstrap=True, ccp_alpha=1e-2, "
                            "max_samples=0.75, oob_score=True); CalibratedClassifierCV(cv=5, method='isotonic')",
            "preprocessing": "per-column training mode fillna (pandas mode()[0]: smallest value on ties), "
                             "StandardScaler fitted on the whole training split before calibration",
            "departures_here": ["imputer and scaler refit inside every calibration fold (fold-local)",
                                "group-respecting StratifiedGroupKFold calibration splits instead of ungrouped cv=5",
                                "nested inside 5x3 outer CV instead of one 80/20 split (random_state=99)",
                                "n_jobs=1 (no effect on fitted trees given random_state=42)"],
        },
        "versions": runtime_versions(), "thread_environment": thread_environment(),
        "source": full_source_identity(),
    }
    manifest["scientific_identity"] = digest_json({
        "config": cfg["_sha256"], "derivation": deriv["sha256"], "features": fm["digest"], "groups": group_digest,
        "splits": split["digest"], "versions": manifest["versions"], "source": scientific_source_digest()})
    if path.exists():
        old = read_json(path)
        keys = ("config", "derivation", "feature_manifest_digest", "groups", "splits", "scientific_identity")
        diffs = [k for k in keys if old.get(k) != manifest.get(k)]
        if diffs:
            raise SmartError(f"stored intake differs in {diffs}; refusing to overwrite immutable intake "
                             f"(a source/config/data change needs a new output identity)")
        return old
    if not sem["passed"]:
        write_json(ctx.intake_dir / "semantic_evidence.json", sem)
        raise SmartError("semantic gate failed: numeric derivation checks contradict documented sign semantics")
    write_json(ctx.intake_dir / "feature_manifest.json", fm)
    write_json(ctx.intake_dir / "semantic_evidence.json", sem)
    write_parquet(ctx.intake_dir / "private" / "groups.parquet", gtable)
    write_parquet(ctx.intake_dir / "private" / "splits.parquet", split["table"])
    write_parquet(ctx.intake_dir / "private" / "derivation_labels.parquet",
                  pd.DataFrame({"row_index": deriv["row_index"], "y": deriv["y"].astype(np.int8)}))
    write_json(ctx.intake_dir / "split_summary.json", split_summary(cfg, split["table"], deriv["y"], groups))
    write_json(ctx.intake_dir / "protected_snapshot.json", {"utc": now(), "snapshot": snapshot(ctx.protected_roots)})
    write_json(path, manifest)
    ctx.event("intake_written", scientific_identity=manifest["scientific_identity"])
    return manifest


def split_summary(cfg, table, y, groups) -> dict:
    out = []
    for (r, f), t in table.groupby(["repeat", "fold"]):
        tr = t.loc[t.outer_role == "train", "row_index"].to_numpy()
        te = t.loc[t.outer_role == "outer_eval", "row_index"].to_numpy()
        out.append({"repeat": int(r), "fold": int(f), "n_train": int(tr.size), "n_eval": int(te.size),
                    "train_events": int(y[tr].sum()), "eval_events": int(y[te].sum()),
                    "group_overlap": int(np.intersect1d(groups[tr], groups[te]).size)})
    return {"cells": out, "repeats": cfg["repeats"], "outer_folds": cfg["evaluation"]["outer_folds"]}


_CACHE = {}


def load_intake(ctx: Ctx) -> dict:
    key = str(ctx.out)
    if key in _CACHE:
        return _CACHE[key]
    manifest = read_json(ctx.intake_dir / "intake_manifest.json")
    deriv = D.load_derivation(ctx.cfg, ctx.input_root)
    if deriv["sha256"] != manifest["derivation"]["sha256"]:
        raise SmartError("derivation changed since intake")
    table = pd.read_parquet(ctx.intake_dir / "private" / "splits.parquet")
    if split_table_digest(table) != manifest["splits"]["digest"]:
        raise SmartError("split manifest digest mismatch")
    groups = pd.read_parquet(ctx.intake_dir / "private" / "groups.parquet")["group"].to_numpy()
    if digest_json(groups.tolist()) != manifest["groups"]["digest"]:
        raise SmartError("group digest mismatch")
    _CACHE[key] = {"manifest": manifest, "data": deriv, "splits": table, "groups": groups}
    return _CACHE[key]




def cell_identity(ctx: Ctx, intake_rec: dict, arm_id: str, repeat: int, fold: int, split: dict) -> dict:
    cfg = ctx.cfg
    arm = next(a for a in M.arms(cfg) if a["id"] == arm_id)
    seeds = intake_rec["manifest"]["splits"]["seeds"]
    s = {"estimator": seeds[f"estimator|{repeat}|{fold}"], "inner": seeds[f"inner|{repeat}|{fold}"],
         "cal_research": seeds[f"calibration_research|{repeat}|{fold}"],
         "cal_published": seeds[f"calibration_published|{repeat}|{fold}"], "outer": seeds[f"outer|{repeat}"]}
    if arm["family"] == "published_rf":
        s["published_rf_internal_random_state"] = M.PUBLISHED_RF_SEED
    body = {
        "study_id": cfg["study_id"], "config_sha256": cfg["_sha256"],
        "derivation_sha256": intake_rec["manifest"]["derivation"]["sha256"],
        "feature_manifest": intake_rec["manifest"]["feature_manifest_digest"],
        "group_digest": intake_rec["manifest"]["groups"]["digest"], "split_cell_digest": split["digest"],
        "arm": arm, "candidates": M.candidates(cfg, arm), "repeat": int(repeat), "fold": int(fold),
        "calibration": M.calibration_spec(cfg, arm), "threshold_policy": cfg["evaluation"]["policy"],
        "metrics": cfg["evaluation"]["metrics"], "selection": cfg["evaluation"]["selection_order"],
        "seeds": s, "versions": intake_rec["manifest"]["versions"], "scientific_source": scientific_source_digest(),
    }
    return {**body, "digest": digest_json(body)}


def cell_root(ctx: Ctx, arm_id, repeat, fold, identity) -> Path:
    return ctx.cells_dir / f"r{repeat}" / f"f{fold}" / arm_id / identity["digest"][:16]


def inspect_cell(root: Path, identity: dict, verify_hashes: bool = True) -> dict:

    attempts = sorted(root.glob("attempt_*")) if root.exists() else []
    info = {"attempts": [], "completed": None}
    for a in attempts:
        res_path, fail_path = a / "result.json", a / "failure.json"
        if res_path.exists():
            res = read_json(res_path)
            ok = res.get("status") == "completed" and res.get("identity", {}).get("digest") == identity["digest"]
            ok = ok and all((a / name).exists() and (not verify_hashes or sha256_file(a / name) == h)
                            for name, h in res["artifacts"].items())
            info["attempts"].append({"dir": str(a), "state": "completed" if ok else "completed_invalid"})
            if ok and info["completed"] is None:
                info["completed"] = {"dir": str(a), "result": res}
        elif fail_path.exists():
            info["attempts"].append({"dir": str(a), "state": "failed", **{k: v for k, v in read_json(fail_path).items()
                                                                        if k in ("error_type", "convergence_failure")}})
        else:
            info["attempts"].append({"dir": str(a), "state": "interrupted"})
    return info




def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # pragma: no cover
        pass


def execute_cell(task: dict) -> dict:

    from .cell import failure_record, run_cell
    _limit_threads()
    ctx = Ctx.from_dict(task["ctx"])
    rec = load_intake(ctx)
    arm_id, repeat, fold = task["arm"], task["repeat"], task["fold"]
    split = cell_splits(rec["splits"], repeat, fold)
    identity = cell_identity(ctx, rec, arm_id, repeat, fold, split)
    root = cell_root(ctx, arm_id, repeat, fold, identity)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "identity.json", identity)
    info = inspect_cell(root, identity)
    if info["completed"]:
        return {"status": "reused", "dir": info["completed"]["dir"], "arm": arm_id, "repeat": repeat, "fold": fold}
    max_attempts = int(ctx.cfg["operations"]["max_attempts_per_fit"])
    history = info["attempts"]
    while len(history) < max_attempts:
        n = len(history) + 1
        prior_conv = any(h.get("convergence_failure") for h in history)
        max_iter = M.RETRY_MAX_ITER if prior_conv else None
        adir = root / f"attempt_{n:03d}"
        adir.mkdir(parents=True, exist_ok=False)
        meta = {"attempt": n, "start_utc": now(), "pid": os.getpid(),
                "effective_logistic_max_iter": max_iter or ctx.cfg["grids"]["lr"]["max_iter"],
                "reason": "original" if n == 1 else ("convergence_retry_max_iter_10000" if prior_conv else
                                                     "technical_retry_same_recipe")}
        write_json(adir / "attempt.json", meta)
        try:
            res = run_cell(ctx.cfg, rec["data"], split, arm_id=arm_id, repeat=repeat, fold=fold, attempt_dir=adir,
                           identity=identity, max_iter=max_iter)
            return {"status": "completed", "dir": str(adir), "arm": arm_id, "repeat": repeat, "fold": fold,
                    "wall_s": res["resources"]["wall_s"], "attempt": n, "pauc": res["metrics"]["pauc"]}
        except Exception as exc:
            f = failure_record(adir, exc, identity, {"attempt": n})
            history.append({"dir": str(adir), "state": "failed", "convergence_failure": f["convergence_failure"],
                            "error_type": f["error_type"]})
    return {"status": "exhausted", "dir": str(root), "arm": arm_id, "repeat": repeat, "fold": fold,
            "attempts": history}


def run_tasks(ctx: Ctx, tasks: list, label: str) -> list:

    results = []
    payload = [{"ctx": ctx.to_dict(), **t} for t in tasks]
    ctx.event("phase_start", phase=label, n_tasks=len(tasks), workers=ctx.max_workers)
    t0 = time.perf_counter()
    if ctx.max_workers == 1:
        for p in payload:
            res = execute_cell(p)
            results.append(res)
            _record_result(ctx, res)
    else:
        with ProcessPoolExecutor(max_workers=ctx.max_workers, mp_context=get_context("spawn")) as pool:
            futs = {pool.submit(execute_cell, p): p for p in payload}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"status": "worker_error", "arm": p["arm"], "repeat": p["repeat"], "fold": p["fold"],
                           "error": repr(exc)[:500]}
                results.append(res)
                _record_result(ctx, res)
    ctx.event("phase_end", phase=label, wall_s=time.perf_counter() - t0,
              statuses={s: sum(r["status"] == s for r in results) for s in {r["status"] for r in results}})
    return results


def _record_result(ctx, res):
    ctx.event("cell_" + res["status"], arm=res["arm"], repeat=res["repeat"], fold=res["fold"],
              dir=rel(res.get("dir", "")), wall_s=res.get("wall_s"), attempt=res.get("attempt"))
    write_state(ctx)


def cell_inventory(ctx: Ctx, verify_hashes: bool = False) -> list:
    rec = load_intake(ctx)
    rows = []
    for arm_id, repeat, fold in ctx.expected_cells():
        split = cell_splits(rec["splits"], repeat, fold)
        identity = cell_identity(ctx, rec, arm_id, repeat, fold, split)
        root = cell_root(ctx, arm_id, repeat, fold, identity)
        info = inspect_cell(root, identity, verify_hashes)
        rows.append({"arm": arm_id, "repeat": repeat, "fold": fold, "identity": identity["digest"],
                     "root": str(root), "completed_dir": info["completed"]["dir"] if info["completed"] else None,
                     "attempts": info["attempts"],
                     "state": "completed" if info["completed"] else
                     ("exhausted" if len(info["attempts"]) >= ctx.cfg["operations"]["max_attempts_per_fit"]
                      else ("pending" if not info["attempts"] else "retryable"))})
    return rows


def write_state(ctx: Ctx, extra=None):
    try:
        inv = cell_inventory(ctx)
    except Exception as exc:
        inv, extra = [], {**(extra or {}), "inventory_error": repr(exc)}
    counts = {}
    for r in inv:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    state = {"updated_utc": now(), "expected_cells": len(ctx.expected_cells()), "counts": counts,
             "lock_holder_pid": os.getpid()}
    if ctx.state_path.exists():
        old = read_json(ctx.state_path)
        for k in ("stage", "gate", "final", "external", "profile"):
            if k in old:
                state[k] = old[k]
    if extra:
        state.update(extra)
    write_json(ctx.state_path, state)
    return state


def profile_and_forecast(ctx: Ctx, first_results: list, n_remaining_by_arm: dict) -> dict:

    per_arm = {}
    for r in first_results:
        if r["status"] in ("completed", "reused"):
            res = read_json(Path(r["dir"]) / "result.json")
            per_arm[r["arm"]] = {"wall_s": res["resources"]["wall_s"], "cpu_s": res["resources"]["cpu_s"],
                                 "inner_fits": res["inner_fits"], "calibration_fits": res["calibration"]["fits"],
                                 "inner_selection_s": res["resources"]["inner_selection_s"],
                                 "calibrated_fit_s": res["resources"]["calibrated_fit_s"],
                                 "predict_and_threshold_s": res["resources"]["predict_and_threshold_s"],
                                 "model_bytes": res["model_bytes"]}
    jobs = []
    for arm, n in n_remaining_by_arm.items():
        jobs += [per_arm.get(arm, {}).get("wall_s", float("nan"))] * n
    jobs = sorted([j for j in jobs if np.isfinite(j)], reverse=True)
    loads = [0.0] * ctx.max_workers
    for j in jobs:
        loads[loads.index(min(loads))] += j
    prof = {"utc": now(), "first_fold_per_arm": per_arm, "workers": ctx.max_workers,
            "remaining_cells": int(sum(n_remaining_by_arm.values())),
            "forecast_remaining_wall_s_list_scheduling": max(loads) if loads else 0.0,
            "forecast_basis": "measured first-fold wall time per arm (all candidate, calibration and threshold work), "
                              "longest-first list scheduling on the declared worker count; ignores contention"}
    write_json(ctx.out / "profile.json", prof)
    return prof
