#!/usr/bin/env python
















from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import math
import resource
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ecg_public.common import (append_jsonl, digest_json, read_json, runtime_identity,  # noqa: E402
                               sha256_file, source_identity, training_source_identity, write_json,
                               write_parquet)

SCHEMA_VERSION = 1
METRICS = ("ap", "pauc", "auroc", "bce", "brier")
DIRECTIONS = {"ap": "higher_favors_new", "pauc": "higher_favors_new", "auroc": "higher_favors_new",
              "bce": "lower_favors_new", "brier": "lower_favors_new"}
COMPLETE_CATEGORIES = ("COMPLETE_DEV_GAINS_BOTH", "COMPLETE_MIXED", "COMPLETE_NO_DEV_GAIN")
NEW_METHOD, BASE_METHOD = "AUX_PLUS_PAIR", "C_AUX_STEMI"
SCOPE = "validation_representative"
STATES = ("pending", "running", "completed", "failed", "blocked")


class DevError(RuntimeError):
    pass


class DevBoundaryError(DevError):
    pass


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def file_entry(path, role):
    path = Path(path)
    return {"path": rel(path), "role": role, "bytes": path.stat().st_size, "sha256": sha256_file(path)}




def load_config(path, output_root=None, input_root=None):
    path = Path(path)
    cfg = read_json(path)
    if cfg.get("schema_version") != SCHEMA_VERSION:
        raise DevError(f"unsupported config schema {cfg.get('schema_version')}")
    cfg["_path"] = path.resolve()
    cfg["_config_sha256"] = sha256_file(path)
    cfg["_input_root"] = (REPO / cfg["input_root"]) if input_root is None else Path(input_root)
    cfg["_output_root"] = (REPO / cfg["output_root"]) if output_root is None else Path(output_root)
    return cfg


def cell_id(seed):
    return f"DEV_AUX_PAIR__s{int(seed)}"


def build_spec(cfg, seed):
    t = cfg["spec_template"]
    return {"cell_id": cell_id(seed), "family": t["family"], "method": t["method"], "mode": t["mode"],
            "seed": int(seed), "input_contract": t["input_contract"],
            "method_cfg": json.loads(json.dumps(t["method_cfg"])),
            "hyperparameters": dict(t["hyperparameters"])}


def scientific_config(cfg):
    return {k: cfg[k] for k in ("follow_up_id", "scope", "objective", "seeds", "spec_template", "comparator",
                                "expected_populations", "metrics")}




def development_metrics(y, logits, max_fpr=0.10):

    from scipy.special import expit
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("development labels must be binary before conversion")
    y = y.astype(np.int64)
    z = np.asarray(logits, dtype=np.float64)
    if y.ndim != 1 or z.shape != y.shape or len(y) == 0:
        raise ValueError("invalid development arrays")
    if not np.isfinite(z).all() or set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("finite logits and both outcome classes required")
    p = expit(z)
    return {"ap": float(average_precision_score(y, z)),
            "pauc": float(roc_auc_score(y, z, max_fpr=max_fpr)),
            "auroc": float(roc_auc_score(y, z)),
            "bce": float(np.mean(np.logaddexp(0.0, z) - y * z)),
            "brier": float(np.mean((p - y) ** 2))}


def paired_differences(new, base, seeds):

    rows = []
    for seed in seeds:
        if seed not in new or seed not in base:
            continue
        for m in METRICS:
            rows.append({"metric": m, "seed": int(seed), "new_value": new[seed][m], "baseline_value": base[seed][m],
                         "difference": new[seed][m] - base[seed][m], "direction": DIRECTIONS[m]})
    return rows


def mean_differences(new, base, seeds):

    seeds = [int(s) for s in seeds]
    present = [s for s in seeds if s in new and s in base]
    complete = present == seeds and all(math.isfinite(new[s][m]) and math.isfinite(base[s][m])
                                        for s in present for m in METRICS)
    rows = []
    for m in METRICS:
        diffs = [new[s][m] - base[s][m] for s in present]
        row = {"metric": m, "direction": DIRECTIONS[m], "seed_coverage": ";".join(str(s) for s in present),
               "complete": bool(complete)}
        for s in seeds:
            row[f"difference_s{s}"] = (new[s][m] - base[s][m]) if s in present else None
        if complete:
            row.update({"new_mean": float(np.mean([new[s][m] for s in seeds])),
                        "baseline_mean": float(np.mean([base[s][m] for s in seeds])),
                        "mean_difference": float(np.mean(diffs)),
                        "min_difference": float(min(diffs)), "max_difference": float(max(diffs))})
        else:
            row.update({"new_mean": None, "baseline_mean": None, "mean_difference": None,
                        "min_difference": None, "max_difference": None})
        rows.append(row)
    return rows


def mechanical_category(mean_rows):

    by = {r["metric"]: r for r in mean_rows}
    if not all(by.get(m, {}).get("complete") for m in METRICS):
        return "INCOMPLETE"
    values = [by[m]["mean_difference"] for m in METRICS]
    if any(v is None or not math.isfinite(v) for v in values):
        return "INCOMPLETE"
    gains = int(by["ap"]["mean_difference"] > 0) + int(by["pauc"]["mean_difference"] > 0)
    return {2: "COMPLETE_DEV_GAINS_BOTH", 1: "COMPLETE_MIXED", 0: "COMPLETE_NO_DEV_GAIN"}[gains]




def ordered_keyset_digest(record_ids):
    ids = [str(r) for r in record_ids]
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def join_validation(pred, val):

    for col in ("record_id", "logit"):
        if col not in pred.columns:
            raise DevError(f"prediction file lacks {col}")
    rid = pred["record_id"]
    if not all(isinstance(r, str) for r in rid):
        raise DevError("record identifiers must be strings (no numeric coercion)")
    if rid.duplicated().any():
        raise DevError(f"duplicate validation record keys: {int(rid.duplicated().sum())}")
    if not bool(val["is_representative"].all()) or val["record_id"].duplicated().any():
        raise DevError("validation frame is not a unique representative set")
    expected, got = set(val["record_id"]), set(rid)
    if expected != got:
        raise DevError(f"validation keyset mismatch: missing {len(expected - got)}, unexpected {len(got - expected)}")
    merged = val[["record_id", "patient_id", "omi"]].merge(pred[["record_id", "logit"]], on="record_id",
                                                           how="left", validate="one_to_one")
    if len(merged) != len(val) or (merged["record_id"].to_numpy() != val["record_id"].to_numpy()).any():
        raise DevError("join did not preserve the fixed validation order")
    z = merged["logit"].to_numpy(dtype=np.float64)
    if not np.isfinite(z).all():
        raise DevError("nonfinite validation logits")
    if merged["patient_id"].nunique() != len(merged):
        raise DevError("validation representatives are not one per patient")
    return merged


def development_allowed_mask(n_cache_rows, train, val):
    train_idx = np.asarray(train["cache_index"], dtype=np.int64)
    val_idx = np.asarray(val["cache_index"], dtype=np.int64)
    if np.intersect1d(train_idx, val_idx).size:
        raise DevBoundaryError("train and validation cache rows overlap")
    mask = np.zeros(int(n_cache_rows), dtype=bool)
    mask[train_idx] = True
    mask[val_idx] = True
    return mask


def check_indices(indices, allowed_mask):
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return
    if idx.min() < 0 or idx.max() >= len(allowed_mask) or not allowed_mask[idx].all():
        raise DevBoundaryError("waveform request outside permitted train/validation development rows")


def guarded_waves_class(allowed_mask, counter=None):

    from ecg_public.train import Waves

    class GuardedWaves(Waves):
        def __init__(self, path):
            super().__init__(path)
            if self.array.shape[0] != len(allowed_mask):
                raise DevBoundaryError("allowed mask does not match cache rows")

        def batch(self, cache_index, device):
            check_indices(cache_index, allowed_mask)
            if counter is not None:
                counter["rows"] = counter.get("rows", 0) + int(np.asarray(cache_index).size)
            return super().batch(cache_index, device)

    return GuardedWaves


@contextlib.contextmanager
def guarded_trainer(allowed_mask, counter=None):
    import ecg_public.train as train_mod
    original = train_mod.Waves
    train_mod.Waves = guarded_waves_class(allowed_mask, counter)
    try:
        yield
    finally:
        train_mod.Waves = original




def tensor_digest(named_tensors):
    h = hashlib.sha256()
    for name, t in sorted(named_tensors, key=lambda kv: kv[0]):
        arr = t.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(tuple(arr.shape)).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def component_digests(model):
    out = {"backbone_and_omi_head": tensor_digest(
        [(f"backbone.{k}", v) for k, v in model.backbone.state_dict().items()]
        + [(f"head.{k}", v) for k, v in model.head.state_dict().items()])}
    out["aux_head"] = None if model.aux is None else tensor_digest(model.aux.state_dict().items())
    out["projector"] = None if model.projector is None else tensor_digest(model.projector.state_dict().items())
    return out


def initialization_record(seeds):
    import torch
    from ecg_public.model import OMINet
    before = torch.random.get_rng_state().clone()
    record = {}
    for seed in seeds:
        aux = component_digests(OMINet(seed, projector=False, aux_head=True))
        combined = component_digests(OMINet(seed, projector=True, aux_head=True))
        record[str(seed)] = {"aux_only": aux, "aux_plus_pair": combined,
                             "shared_backbone_equal": aux["backbone_and_omi_head"] == combined["backbone_and_omi_head"],
                             "shared_aux_head_equal": aux["aux_head"] == combined["aux_head"]}
    if not torch.equal(before, torch.random.get_rng_state()):
        raise DevError("initialization digest altered the global torch RNG state")
    return record




def recipe_config():

    return read_json(REPO / "configs" / "public_omi_recipe.json")


def recipe_config_digest():
    return digest_json(recipe_config())


def expected_recipe_hash(spec, input_root, device, torch_version):

    data = Path(input_root) / "data"
    identity = {"spec": spec, "recipe_config_sha256": recipe_config_digest(),
                "dataset_manifest_sha256": sha256_file(data / "dataset_manifest.json"),
                "split_summary_sha256": sha256_file(data / "split_summary.json"),
                "training_source_sha256": training_source_identity()["training_source_sha256"],
                "device": device, "torch": torch_version}
    return digest_json(identity), identity


def check_baseline_recipe(recipe, result, seed, cfg, current):

    exp_hp = cfg["comparator"]["expected_hyperparameters"]
    spec = recipe["spec"]
    problems = []
    if spec.get("seed") != int(seed):
        problems.append(f"seed {spec.get('seed')} != {seed}")
    if spec.get("cell_id") != cfg["comparator"]["cells"][str(seed)]:
        problems.append("cell id mismatch")
    if spec.get("method") != BASE_METHOD:
        problems.append("method mismatch")
    mc = spec.get("method_cfg", {})
    if not (mc.get("aux") is True and mc.get("pair") is None and mc.get("loss") == "bce" and mc.get("sampler") == "uniform"):
        problems.append("objective is not uniform BCE + auxiliary STEMI without pairs")
    hp = spec.get("hyperparameters", {})
    if any(hp.get(k) != v for k, v in exp_hp.items()):
        problems.append(f"hyperparameters {hp} != {exp_hp}")
    if spec.get("input_contract", "primary") != "primary" or spec.get("mode") != "core":
        problems.append("input contract/mode mismatch")
    for key in ("budget", "fixed_updates", "preflight", "assignment_stream"):
        if spec.get(key) is not None:
            problems.append(f"unexpected {key}")
    if recipe.get("recipe_hash") != result.get("recipe_hash"):
        problems.append("recipe/result hash mismatch")
    for key in ("training_source_sha256", "dataset_manifest_sha256", "split_summary_sha256"):
        if recipe.get(key) != current[key]:
            problems.append(f"{key} differs from current input")
    if result.get("status") != "completed" or result.get("inference_checkpoint", {}).get("policy") != "best_validation_checkpoint":
        problems.append("baseline result not a completed best-validation fit")
    if problems:
        raise DevError(f"baseline seed {seed}: " + "; ".join(problems))


def load_dev_frames(cfg):
    from ecg_public.train import load_training_data
    train, val = load_training_data(cfg["_input_root"])
    exp = cfg["expected_populations"]
    observed = {"training_records": int(len(train)), "training_patients": int(train["patient_id"].nunique()),
                "validation_representatives": int(len(val)), "validation_patients": int(val["patient_id"].nunique())}
    if observed != exp:
        raise DevError(f"population mismatch: {observed} != {exp}")
    if set(train["patient_id"]) & set(val["patient_id"]):
        raise DevBoundaryError("train/validation patient overlap")
    for frame in (train, val):
        if not all(isinstance(r, str) for r in frame["record_id"]) or not all(isinstance(p, str) for p in frame["patient_id"]):
            raise DevError("identifiers must be strings")
    if not np.isin(val["omi"], [0, 1]).all():
        raise DevError("validation OMI labels must be binary")
    return train, val


def intake(cfg, val=None, train=None):

    import torch
    root = cfg["_input_root"]
    data = root / "data"
    if train is None or val is None:
        train, val = load_dev_frames(cfg)
    files = [file_entry(data / "training_control.parquet", "control_table"),
             file_entry(data / "waveforms_250hz.npy", "waveform_cache_whole_file_hash"),
             file_entry(data / "dataset_manifest.json", "dataset_manifest"),
             file_entry(data / "split_summary.json", "split_summary"),
             file_entry(REPO / "configs" / "public_omi_recipe.json", "original_recipe_config"),
             file_entry(root / cfg["comparator"]["selection_record"], "comparator_selection_record")]
    for role, path in (("protected_inventory", root / "queue" / "inventory.json"),
                       ("protected_freeze", root / "freeze" / "analysis_freeze.json"),
                       ("protected_export_index", root / "export" / "ARTIFACT_INDEX.json"),
                       ("protected_registry", REPO / "experiments" / "REGISTRY.csv"),
                       ("protected_execution_config", REPO / "configs" / "public_execution.json")):
        if path.exists():
            files.append(file_entry(path, role))
    selection = read_json(root / cfg["comparator"]["selection_record"])
    if selection.get("method") != BASE_METHOD or selection.get("selected_trial") != cfg["comparator"]["expected_selected_trial"] \
            or any(selection["hyperparameters"].get(k) != v for k, v in cfg["comparator"]["expected_hyperparameters"].items()):
        raise DevError("comparator selection record does not match the fixed t1 / lr 3e-4 / aux 0.5 selection")
    current = {"training_source_sha256": training_source_identity()["training_source_sha256"],
               "dataset_manifest_sha256": sha256_file(data / "dataset_manifest.json"),
               "split_summary_sha256": sha256_file(data / "split_summary.json")}
    baselines = {}
    for seed in cfg["seeds"]:
        cid = cfg["comparator"]["cells"][str(seed)]
        rdir = root / "runs" / cid
        recipe, result = read_json(rdir / "recipe.json"), read_json(rdir / "result.json")
        check_baseline_recipe(recipe, result, seed, cfg, current)
        sel_sha = sha256_file(rdir / "selected.pt")
        inf = result["inference_checkpoint"]
        if sel_sha != inf["checkpoint_sha256"]:
            raise DevError(f"baseline {cid} selected checkpoint hash differs from result.json")
        ckpt = torch.load(rdir / "selected.pt", map_location="cpu", weights_only=False)
        if ckpt.get("recipe_hash") != result["recipe_hash"] or ckpt.get("epoch") != inf["epoch"] or ckpt.get("updates") != inf["updates"]:
            raise DevError(f"baseline {cid} checkpoint metadata disagrees with result.json")
        if any(k.startswith("projector") for k in ckpt["model"]) or not any(k.startswith("aux") for k in ckpt["model"]):
            raise DevError(f"baseline {cid} checkpoint branches are not aux-only")
        joined = join_validation(pd.read_parquet(rdir / "val_logits_selected.parquet"), val)
        m = development_metrics(joined["omi"], joined["logit"])
        if abs(m["ap"] - inf["val_ap"]) > 1e-9 or abs(m["bce"] - inf["val_bce"]) > 1e-9:
            raise DevError(f"baseline {cid} validation logits do not reproduce recorded AP/BCE")
        if str(seed) == "2027" and selection.get("selected_checkpoint_updates") != inf["updates"]:
            raise DevError("seed-2027 baseline is not the selected t1 checkpoint")
        for name, role in (("recipe.json", "recipe"), ("result.json", "result"), ("selected.pt", "selected_checkpoint"),
                           ("val_logits_selected.parquet", "validation_logits")):
            files.append(file_entry(rdir / name, f"baseline_s{seed}_{role}"))
        baselines[str(seed)] = {"cell_id": cid, "run_dir": rel(rdir), "selected_epoch": inf["epoch"],
                                "selected_updates": inf["updates"], "recorded_val_ap": inf["val_ap"],
                                "recorded_val_bce": inf["val_bce"], "checkpoint_sha256": sel_sha,
                                "recipe_hash": result["recipe_hash"], "epochs": result["epochs"],
                                "updates": result["updates"], "stop_reason": result["stop_reason"],
                                "wall_seconds": result["wall_seconds"],
                                "driver_allocated_bytes": result.get("driver_allocated_bytes"),
                                "validation_ap_bce_reproduced": True}
    populations = {"training_records": int(len(train)), "training_patients": int(train["patient_id"].nunique()),
                   "validation_representatives": int(len(val)), "validation_patients": int(val["patient_id"].nunique()),
                   "validation_events": int(val["omi"].sum()), "validation_nonevents": int((val["omi"] == 0).sum()),
                   "train_validation_patient_overlap": 0,
                   "train_validation_cache_row_overlap": int(np.intersect1d(train["cache_index"], val["cache_index"]).size)}
    return {"schema_version": SCHEMA_VERSION, "created_at_utc": now(), "follow_up_id": cfg["follow_up_id"],
            "input_root": rel(root), "files": files, "populations": populations,
            "validation_keyset_sha256": ordered_keyset_digest(val["record_id"]),
            "training_membership_sha256": ordered_keyset_digest(sorted(train["record_id"])),
            "comparators": baselines, "current_identity": current,
            "data_access_statement": ("Read data/training_control.parquet (train+val rows only), dataset/split metadata, the "
                                      "original recipe, the comparator selection record and the three comparator run "
                                      "directories. The full waveform cache file was byte-hashed for integrity (this reads "
                                      "every row's bytes but is not model access); model access is restricted by "
                                      "GuardedWaves to train and validation-representative rows. Locked labels, clinical "
                                      "labels, analysis masks, frozen mixed exports and the final-analysis root were not read."),
            "locked_labels_read": False}


def runtime_record(device):
    import torch
    rt = runtime_identity(device)
    rt["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO")
    rt["torch_mps_built"] = bool(torch.backends.mps.is_built())
    return rt


def scientific_identity(cfg, manifest, device):
    import torch
    sci_roles = {e["role"]: e["sha256"] for e in manifest["files"] if not e["role"].startswith("protected_")}
    rt = runtime_record(device)
    return {"config": scientific_config(cfg),
            "specs": {str(s): build_spec(cfg, s) for s in cfg["seeds"]},
            "inputs": sci_roles,
            "training_source_sha256": manifest["current_identity"]["training_source_sha256"],
            "validation_keyset_sha256": manifest["validation_keyset_sha256"],
            "training_membership_sha256": manifest["training_membership_sha256"],
            "runtime": {k: rt[k] for k in ("python", "machine", "numpy", "scipy", "sklearn", "torch", "pandas",
                                           "pyarrow", "device", "PYTORCH_MPS_LOW_WATERMARK_RATIO")},
            "torch": torch.__version__}


def wrapper_identity(cfg):
    files = {rel(Path(__file__)): sha256_file(Path(__file__)), rel(cfg["_path"]): cfg["_config_sha256"]}
    src = source_identity()
    return {"files": files, "wrapper_sha256": digest_json(files), "full_source_sha256": src["source_sha256"],
            "git_revision": src["git_revision"], "git_dirty_public_paths": src["git_dirty_public_paths"]}




class CoordinatorLock:


    def __init__(self, out_root, command):
        self.path = Path(out_root) / "coordinator.lock"
        self.command = command
        self.handle = None
        self.previous = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.seek(0)
            holder = self.handle.read()
            self.handle.close()
            raise DevError(f"another coordinator holds {rel(self.path)}: {holder.strip()}")
        self.handle.seek(0)
        self.previous = self.handle.read().strip() or None
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "start_utc": now(),
                                      "process_start_epoch": time.time(), "command": self.command}) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        return self

    def __exit__(self, *exc):
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.flush()
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def event(cfg, name, **fields):
    append_jsonl(cfg["_output_root"] / "events.jsonl", {"event": name, "time_utc": now(), "pid": os.getpid(), **fields})


def load_state(cfg):
    path = cfg["_output_root"] / "state.json"
    if path.exists():
        return read_json(path)
    return {"schema_version": SCHEMA_VERSION, "follow_up_id": cfg["follow_up_id"], "overall": "pending",
            "cells": {cell_id(s): {"seed": int(s), "status": "pending", "attempts": []} for s in cfg["seeds"]}}


def save_state(cfg, state):
    state["updated_at_utc"] = now()
    write_json(cfg["_output_root"] / "state.json", state)


def run_command(verb):
    return (f"PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTHONPATH=src .venv/bin/python scripts/public_omi_aux_pair_dev.py "
            f"--config configs/public_omi_aux_pair_dev.json {verb}")




def attempt_dir(cfg, seed, n):
    return cfg["_output_root"] / "runs" / cell_id(seed) / f"attempt_{n:03d}"


def inspect_attempt(out):

    import torch
    out = Path(out)
    last, sel, result = out / "last.pt", out / "selected.pt", out / "result.json"
    if not last.exists():
        if sel.exists() or (out / "val_logits_selected.parquet").exists():
            return {"condition": "selected_without_durable_state"}
        return {"condition": "absent"}
    saved = torch.load(last, map_location="cpu", weights_only=False)
    st = saved["state"]
    info = {"durable_epoch": st["epoch"], "durable_updates": st["updates"], "best": st["best"],
            "recipe_hash": saved["recipe_hash"], "completed": bool(saved.get("completed"))}
    best_sha = (st["best"] or {}).get("checkpoint_sha256")
    sel_sha = sha256_file(sel) if sel.exists() else None
    if sel_sha != best_sha:
        info.update({"condition": "selected_ahead_of_durable_state" if sel_sha is not None else "selected_missing",
                     "selected_sha256_on_disk": sel_sha, "durable_best_sha256": best_sha})
        return info
    if saved.get("completed"):
        info["condition"] = "completed" if result.exists() else "completed_missing_result"
        return info
    info["condition"] = "partial"
    return info


def preserve_files(cfg, out, names, reason, info):

    rdir = Path(out) / f"recovery_{time.strftime('%Y%m%dT%H%M%S')}"
    rdir.mkdir(parents=True)
    moved = []
    for name in names:
        src = Path(out) / name
        if src.exists():
            moved.append({"file": name, "sha256": sha256_file(src), "bytes": src.stat().st_size})
            shutil.move(str(src), rdir / name)
    receipt = {"time_utc": now(), "condition": reason, "attempt_dir": rel(out), "preserved": moved,
               "preserved_to": rel(rdir), "durable_state": {k: v for k, v in info.items() if k != "condition"},
               "operation": "moved ahead-of-state selection artifacts aside; resume from last.pt re-runs the "
                            "interrupted epoch under the unchanged recipe",
               "training_updates_performed": 0, "validation_model_passes": 0}
    write_json(rdir / "receipt.json", receipt)
    event(cfg, "recovery_preserve", **{k: receipt[k] for k in ("condition", "attempt_dir", "preserved_to")})
    return receipt


def finalize_completed_without_result(cfg, out, spec, train_counts, val_count):

    import torch
    from ecg_public.model import OMINet, parameter_count
    from ecg_public.sampling import n_steps
    out = Path(out)
    last_sha = sha256_file(out / "last.pt")
    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    if not saved.get("completed"):
        raise DevError("last.pt is not marked completed")
    identity = saved["identity"]
    if identity["spec"] != spec or digest_json(identity) != saved["recipe_hash"]:
        raise DevError("completed checkpoint identity does not match the fixed spec")
    recipe_cfg = recipe_config()
    if digest_json(recipe_cfg) != identity["recipe_config_sha256"]:
        raise DevError("recipe configuration differs from the completed checkpoint identity")
    st = saved["state"]
    if st["best"] is None or sha256_file(out / "selected.pt") != st["best"]["checkpoint_sha256"]:
        raise DevError("selected checkpoint does not match the completed durable state")
    if st["epoch"] >= recipe_cfg["max_epochs"]:
        stop = "max_epochs"
    elif st["stale"] >= recipe_cfg["patience"]:
        stop = "early_stopping_patience"
    else:
        raise DevError("completed checkpoint satisfies no stop condition")
    if len(st["history"]) != st["epoch"]:
        raise DevError("history length differs from durable epoch")
    steps = n_steps(train_counts["patients"], recipe_cfg["batch_size"])
    model = OMINet(spec["seed"], projector=True, aux_head=True)
    result = {"status": "completed", "cell_id": spec["cell_id"], "recipe_hash": saved["recipe_hash"], "stop_reason": stop,
              "epochs": st["epoch"], "updates": st["updates"],
              "inference_checkpoint": {"policy": "best_validation_checkpoint", "checkpoint": "selected.pt", **st["best"]},
              "history": st["history"], "parameter_count": parameter_count(model), "device": identity["device"],
              "driver_allocated_bytes": None,
              "driver_allocated_bytes_null_reason": "terminal allocator reading is not preserved in last.pt; "
                                                    "result.json reconstructed by metadata-only finalization",
              "wall_seconds": st["elapsed"], "training_patients": train_counts["patients"],
              "training_records": train_counts["records"], "validation_representatives": val_count,
              "positive_weight": None, "steps_per_epoch": steps, "cosine_horizon_updates": recipe_cfg["max_epochs"] * steps,
              "reconstructed_by": "public_omi_aux_pair_dev.finalize_completed_without_result"}
    write_json(out / "result.json", result)
    receipt = {"time_utc": now(), "condition": "completed_checkpoint_without_result_json", "attempt_dir": rel(out),
               "last_pt_sha256": last_sha, "selected_sha256": st["best"]["checkpoint_sha256"],
               "durable_epoch": st["epoch"], "durable_updates": st["updates"],
               "reconstructed_fields": sorted(result), "operation": "metadata-only result.json reconstruction",
               "training_updates_performed": 0, "validation_model_passes": 0,
               "checkpoint_bytes_preserved": sha256_file(out / "last.pt") == last_sha}
    write_json(out / "finalization_receipt.json", receipt)
    event(cfg, "recovery_finalize_metadata", attempt_dir=rel(out))
    return result


def regenerate_validation_logits(ckpt_path, seed, waves, val, device, chunk):
    import torch
    from ecg_public.model import OMINet
    from ecg_public.train import validation_scores
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = OMINet(seed, projector=True, aux_head=True)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    logits, ap, loss = validation_scores(model, waves, val, device, chunk=chunk)
    return np.asarray(logits, dtype=np.float64), ap, loss, ckpt


def replay_selection(history):

    from ecg_public.train import selection_better
    best = None
    for h in history:
        if selection_better(h["val_ap"], h["val_bce"], best):
            best = {"epoch": h["epoch"], "val_ap": h["val_ap"], "val_bce": h["val_bce"]}
    return None if best is None else best["epoch"]


def verify_new_cell(cfg, seed, out, val, allowed_mask, device):

    out = Path(out)
    spec = build_spec(cfg, seed)
    result = read_json(out / "result.json")
    recipe = read_json(out / "recipe.json")
    info = inspect_attempt(out)
    problems = []
    if result.get("status") != "completed" or info["condition"] != "completed":
        problems.append(f"not completed ({info['condition']})")
    if recipe.get("spec") != spec:
        problems.append("recipe spec differs from fixed spec")
    if result.get("recipe_hash") != recipe.get("recipe_hash") or result.get("recipe_hash") != info.get("recipe_hash"):
        problems.append("recipe hash mismatch across recipe/result/last.pt")
    import torch
    exp_hash, _ = expected_recipe_hash(spec, cfg["_input_root"], device, torch.__version__)
    if result.get("recipe_hash") != exp_hash:
        problems.append("recipe hash does not reproduce from current inputs")
    inf = result["inference_checkpoint"]
    sel_sha = sha256_file(out / "selected.pt")
    if sel_sha != inf["checkpoint_sha256"]:
        problems.append("selected.pt hash differs from result.json")
    hist = result["history"]
    finite_keys = ("train_supervised_loss", "train_aux_loss", "train_pair_loss", "val_ap", "val_bce",
                   "grad_norm_mean_preclip", "grad_norm_max_preclip")
    if any(h.get(k) is None or not math.isfinite(h[k]) for h in hist for k in finite_keys):
        problems.append("nonfinite or missing recorded history value")
    if len(hist) != result["epochs"]:
        problems.append("history length differs from epochs")
    if replay_selection(hist) != inf["epoch"]:
        problems.append("selected epoch does not follow the AP-first/BCE-tie rule over the history")
    trainer_file = out / "val_logits_selected.parquet"
    joined = join_validation(pd.read_parquet(trainer_file), val)
    m_file = development_metrics(joined["omi"], joined["logit"])
    file_reproduces = abs(m_file["ap"] - inf["val_ap"]) <= 1e-9 and abs(m_file["bce"] - inf["val_bce"]) <= 1e-9
    waves = guarded_waves_class(allowed_mask)(cfg["_input_root"] / "data" / "waveforms_250hz.npy")
    regen, regen_ap, regen_bce, ckpt = regenerate_validation_logits(out / "selected.pt", seed, waves, val, device,
                                                                    cfg["runtime_policy"]["validation_regeneration_chunk"])
    if ckpt.get("recipe_hash") != result["recipe_hash"] or ckpt.get("epoch") != inf["epoch"] or ckpt.get("updates") != inf["updates"]:
        problems.append("selected checkpoint metadata disagrees with result.json")
    max_abs = float(np.max(np.abs(regen - joined["logit"].to_numpy(np.float64))))
    tol = cfg["runtime_policy"]["logit_regeneration_abs_tolerance"]
    regen_reproduces = abs(regen_ap - inf["val_ap"]) <= 1e-6 and abs(regen_bce - inf["val_bce"]) <= 1e-6
    if file_reproduces and max_abs <= tol:
        origin = "new_trainer_selected_export"
    elif regen_reproduces:
        origin = "validation_only_regeneration"
    else:
        origin = None
        problems.append("neither trainer logits nor regenerated logits reproduce the recorded selection AP/BCE")
    return {"cell_id": cell_id(seed), "seed": int(seed), "attempt_dir": rel(out), "problems": problems,
            "verified": not problems, "prediction_origin": origin, "selected_checkpoint_sha256": sel_sha,
            "selected_epoch": inf["epoch"], "selected_updates": inf["updates"],
            "recorded_val_ap": inf["val_ap"], "recorded_val_bce": inf["val_bce"],
            "trainer_file_sha256": sha256_file(trainer_file), "trainer_file_reproduces_selection": file_reproduces,
            "regenerated_val_ap": regen_ap, "regenerated_val_bce": regen_bce,
            "regeneration_max_abs_logit_difference": max_abs, "regeneration_tolerance": tol,
            "regenerated_logits": regen if origin == "validation_only_regeneration" else None,
            "recipe_hash": result["recipe_hash"]}




def make_logger(cfg, out, seed, state):
    import torch
    log_path, tele_path = Path(out) / "train.log", Path(out) / "telemetry.jsonl"

    def log(message):
        line = f"{now()} {message}"
        print(f"[{cell_id(seed)}] {line}", flush=True)
        with open(log_path, "a") as stream:
            stream.write(line + "\n")
        tele = {"time_utc": now(), "message": message,
                "process_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "process_max_rss_meaning": "peak resident set size of the coordinator process so far (macOS bytes)"}
        if torch.backends.mps.is_available():
            tele["mps_current_allocated_bytes"] = int(torch.mps.current_allocated_memory())
            tele["mps_driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
            tele["mps_meaning"] = "instantaneous readings after the epoch's durable save, not peaks"
        append_jsonl(tele_path, tele)
        parts = message.split()
        if parts[:1] == ["epoch"] and len(parts) > 3:
            cell = state["cells"][cell_id(seed)]
            cell["last_durable_epoch"], cell["last_durable_updates"] = int(parts[1]), int(parts[3])
            cell["last_progress_utc"] = now()
            save_state(cfg, state)
    return log




def ensure_identity(cfg, manifest, device):
    out = cfg["_output_root"]
    sci = scientific_identity(cfg, manifest, device)
    sci_digest = digest_json(sci)
    wrapper = wrapper_identity(cfg)
    run_manifest_path = out / "run_manifest.json"
    if run_manifest_path.exists():
        existing = read_json(run_manifest_path)
        if existing["scientific_identity_sha256"] != sci_digest:
            changed = [k for k in sci if digest_json(sci[k]) != digest_json(existing["scientific_identity"].get(k))]
            raise DevError(f"scientific identity changed in {changed}; preserve this root and start a new version")
        if existing["wrapper_identity_at_creation"]["wrapper_sha256"] != wrapper["wrapper_sha256"]:
            event(cfg, "wrapper_revision", wrapper_sha256=wrapper["wrapper_sha256"],
                  note="non-scientific wrapper/config bytes differ from creation; scientific identity unchanged")
        return existing
    rm = {"schema_version": SCHEMA_VERSION, "follow_up_id": cfg["follow_up_id"], "created_at_utc": now(),
          "specification": cfg["specification"], "specification_sha256": cfg["specification_sha256"],
          "scope": cfg["scope"], "scope_statement": cfg["scope_statement"],
          "hypothesis_provenance": "Specified after the original locked OMI results were inspected; exploratory.",
          "repository_revision": wrapper["git_revision"], "repository_dirty_paths": git_dirty_paths(),
          "input_root": cfg["input_root"], "output_root": cfg["output_root"], "objective": cfg["objective"],
          "seed_order": [int(s) for s in cfg["seeds"]],
          "fixed_specs": {cell_id(s): build_spec(cfg, s) for s in cfg["seeds"]},
          "baseline_mapping": {cell_id(s): cfg["comparator"]["cells"][str(s)] for s in cfg["seeds"]},
          "runtime_policy": cfg["runtime_policy"],
          "scientific_identity": sci, "scientific_identity_sha256": sci_digest,
          "wrapper_identity_at_creation": wrapper,
          "input_manifest_sha256": sha256_file(out / "inputs" / "manifest.json"),
          "development_boundary": "GuardedWaves restricts model access to train and validation-representative rows"}
    write_json(run_manifest_path, rm)
    event(cfg, "run_manifest_created", scientific_identity_sha256=sci_digest)
    return rm


def git_dirty_paths():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True,
                                      stderr=subprocess.DEVNULL)
        return [line[3:] for line in out.splitlines()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run_one_cell(cfg, seed, state, allowed_mask, device, train_counts, val):
    from ecg_public.train import fit_cell
    cid = cell_id(seed)
    cell = state["cells"][cid]
    spec = build_spec(cfg, seed)
    max_attempts = cfg["runtime_policy"]["max_attempts_per_cell"]
    n = max([a["attempt"] for a in cell["attempts"]], default=1)
    while n <= max_attempts:
        out = attempt_dir(cfg, seed, n)
        if not any(a["attempt"] == n for a in cell["attempts"]):
            cell["attempts"].append({"attempt": n, "path": rel(out), "started_utc": now(), "status": "running",
                                     "parent_attempt": n - 1 if n > 1 else None})
        att = next(a for a in cell["attempts"] if a["attempt"] == n)
        info = inspect_attempt(out)
        if info["condition"] == "completed_missing_result":
            finalize_completed_without_result(cfg, out, spec, train_counts, len(val))
            info = inspect_attempt(out)
        elif info["condition"] in ("selected_ahead_of_durable_state", "selected_without_durable_state"):
            preserve_files(cfg, out, ["selected.pt", "val_logits_selected.parquet"], info["condition"], info)
            info = inspect_attempt(out)
        if info["condition"] == "selected_missing" and info.get("completed"):

            att["status"] = "failed"
            att["error"] = "durable best checkpoint is unavailable after completion; earlier selection cannot be reconstructed"
            event(cfg, "attempt_unrecoverable", cell=cid, attempt=n, condition=info["condition"])
            save_state(cfg, state)
            n += 1
            continue


        if info["condition"] != "completed":
            att["status"] = "running"
            cell["status"] = "running"
            state["active"] = {"cell": cid, "attempt": n, "pid": os.getpid(), "command": run_command("run")}
            save_state(cfg, state)
            event(cfg, "fit_start" if info["condition"] == "absent" else "fit_resume", cell=cid, attempt=n,
                  durable_epoch=info.get("durable_epoch"))
            try:
                with guarded_trainer(allowed_mask):
                    fit_cell(spec, cfg["_input_root"], out, device=device, log=make_logger(cfg, out, seed, state),
                             stop_after_epochs=None)
            except Exception as exc:
                att["status"] = cell["status"] = "failed"
                att["error"] = f"{type(exc).__name__}: {exc}"
                att["traceback_tail"] = traceback.format_exc()[-2000:]
                state["active"] = None
                save_state(cfg, state)
                event(cfg, "fit_failed", cell=cid, attempt=n, error=att["error"])
                return False
            state["active"] = None
        check = verify_new_cell(cfg, seed, out, val, allowed_mask, device)
        cell_check = {k: v for k, v in check.items() if k != "regenerated_logits"}
        write_json(out / "cell_verification.json", cell_check)
        if check["regenerated_logits"] is not None:
            write_parquet(pd.DataFrame({"record_id": val["record_id"].to_numpy(), "logit": check["regenerated_logits"]}),
                          out / "val_logits_regenerated.parquet")
        if not check["verified"]:
            att["status"] = cell["status"] = "failed"
            att["error"] = "; ".join(check["problems"])
            save_state(cfg, state)
            event(cfg, "cell_verification_failed", cell=cid, attempt=n, problems=check["problems"])
            return False
        result = read_json(out / "result.json")
        att.update({"status": "completed", "finished_utc": now(), "selected_checkpoint_sha256": check["selected_checkpoint_sha256"],
                    "selected_epoch": check["selected_epoch"], "selected_updates": check["selected_updates"],
                    "epochs": result["epochs"], "updates": result["updates"], "stop_reason": result["stop_reason"]})
        cell.update({"status": "completed", "attempt": n, "attempt_dir": rel(out), "prediction_origin": check["prediction_origin"],
                     "next_command": None})
        save_state(cfg, state)
        event(cfg, "cell_completed", cell=cid, attempt=n, epochs=result["epochs"], updates=result["updates"],
              selected_epoch=check["selected_epoch"])
        return True
    cell["status"] = "blocked"
    cell["error"] = "UNRESOLVED_HARD_BLOCK: attempt budget exhausted after unrecoverable checkpoint states"
    save_state(cfg, state)
    return False


def cell_prediction_frame(cfg, seed, which, state, val, manifest):

    if which == "new":
        cell = state["cells"][cell_id(seed)]
        out = REPO / cell["attempt_dir"]
        src = out / ("val_logits_regenerated.parquet" if cell["prediction_origin"] == "validation_only_regeneration"
                     else "val_logits_selected.parquet")
        result = read_json(out / "result.json")
        prov = {"cell_id": cell_id(seed), "method": NEW_METHOD, "source_artifact_cell": cell_id(seed),
                "checkpoint_sha256": result["inference_checkpoint"]["checkpoint_sha256"],
                "recipe_sha256": result["recipe_hash"], "prediction_origin": cell["prediction_origin"],
                "selected_epoch": result["inference_checkpoint"]["epoch"],
                "selected_updates": result["inference_checkpoint"]["updates"],
                "selection_val_ap": result["inference_checkpoint"]["val_ap"],
                "selection_val_bce": result["inference_checkpoint"]["val_bce"]}
    else:
        b = manifest["comparators"][str(seed)]
        src = REPO / b["run_dir"] / "val_logits_selected.parquet"
        prov = {"cell_id": f"COMPARATOR_{b['cell_id']}", "method": BASE_METHOD, "source_artifact_cell": b["cell_id"],
                "checkpoint_sha256": b["checkpoint_sha256"], "recipe_sha256": b["recipe_hash"],
                "prediction_origin": "copied_original_baseline", "selected_epoch": b["selected_epoch"],
                "selected_updates": b["selected_updates"], "selection_val_ap": b["recorded_val_ap"],
                "selection_val_bce": b["recorded_val_bce"]}
    joined = join_validation(pd.read_parquet(src), val)
    prov.update({"seed": int(seed), "source_path": rel(src), "source_sha256": sha256_file(src)})
    return joined, prov


def build_package(cfg, state, val, manifest):
    out = cfg["_output_root"]
    keyset = manifest["validation_keyset_sha256"]
    labels = val[["record_id", "patient_id", "omi"]].copy()
    labels["scope"] = SCOPE
    labels["validation_keyset_sha256"] = keyset
    label_path = out / "private" / "labels" / "validation_labels.parquet"
    label_sha = write_parquet(labels, label_path)
    pred_entries, metric_rows, new_m, base_m = [], [], {}, {}
    n_events, n_non = int(val["omi"].sum()), int((val["omi"] == 0).sum())
    for seed in cfg["seeds"]:
        for which in ("new", "baseline"):
            if which == "new" and state["cells"][cell_id(seed)]["status"] != "completed":
                continue
            joined, prov = cell_prediction_frame(cfg, seed, which, state, val, manifest)
            from scipy.special import expit
            z = joined["logit"].to_numpy(np.float64)
            frame = pd.DataFrame({"record_id": joined["record_id"], "patient_id": joined["patient_id"], "scope": SCOPE,
                                  "cell_id": prov["cell_id"], "method": prov["method"], "seed": int(seed),
                                  "source_artifact_cell": prov["source_artifact_cell"],
                                  "checkpoint_sha256": prov["checkpoint_sha256"], "recipe_sha256": prov["recipe_sha256"],
                                  "validation_keyset_sha256": keyset, "logit": z, "probability": expit(z)})
            path = out / "private" / "predictions" / f"{prov['cell_id']}.parquet"
            sha = write_parquet(frame, path)
            m = development_metrics(joined["omi"], z, cfg["metrics"]["pauc_max_fpr"])
            (new_m if which == "new" else base_m)[int(seed)] = m
            pred_entries.append({**prov, "path": rel(path), "sha256": sha, "rows": int(len(frame)),
                                 "validation_keyset_sha256": keyset, "scope": SCOPE,
                                 "original_source_unchanged": (prov["prediction_origin"] != "copied_original_baseline")
                                 or prov["source_sha256"] == next(e["sha256"] for e in manifest["files"]
                                                                   if e["role"] == f"baseline_s{seed}_validation_logits")})
            for name in METRICS:
                metric_rows.append({"schema_version": SCHEMA_VERSION, "analysis_scope": cfg["scope"], "method": prov["method"],
                                    "seed": int(seed), "cell_id": prov["cell_id"],
                                    "source_artifact_cell": prov["source_artifact_cell"],
                                    "checkpoint_sha256": prov["checkpoint_sha256"], "recipe_sha256": prov["recipe_sha256"],
                                    "input_manifest_sha256": sha256_file(out / "inputs" / "manifest.json"),
                                    "validation_keyset_sha256": keyset, "metric": name, "value": m[name],
                                    "direction": DIRECTIONS[name], "n_records": int(len(joined)),
                                    "n_patients": int(joined["patient_id"].nunique()), "n_events": n_events,
                                    "n_nonevents": n_non, "prediction_origin": prov["prediction_origin"],
                                    "status": "completed"})
    diffs = paired_differences(new_m, base_m, [int(s) for s in cfg["seeds"]])
    for d in diffs:
        d["new_cell_id"] = cell_id(d["seed"])
        d["baseline_cell_id"] = cfg["comparator"]["cells"][str(d["seed"])]
        d["new_checkpoint_sha256"] = next(p["checkpoint_sha256"] for p in pred_entries
                                          if p["method"] == NEW_METHOD and p["seed"] == d["seed"])
        d["baseline_checkpoint_sha256"] = manifest["comparators"][str(d["seed"])]["checkpoint_sha256"]
    means = mean_differences(new_m, base_m, [int(s) for s in cfg["seeds"]])
    category = mechanical_category(means)
    tables = out / "tables"
    write_csv(tables / "metrics.csv", metric_rows)
    write_csv(tables / "paired_differences.csv", diffs)
    write_csv(tables / "mean_differences.csv", means)
    write_csv(tables / "training_summary.csv", training_summary_rows(cfg, state))
    write_csv(tables / "support_summary.csv", support_summary_rows(cfg, state))
    write_csv(tables / "comparator_summary.csv", comparator_rows(manifest))
    return {"labels": {"path": rel(label_path), "sha256": label_sha, "rows": int(len(labels))},
            "predictions": pred_entries, "new_metrics": new_m, "baseline_metrics": base_m, "differences": diffs,
            "means": means, "category": category}


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(tmp, "w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (repr(r[k]) if isinstance(r[k], float) else r[k])) for k in keys})
    os.replace(tmp, path)


def training_summary_rows(cfg, state):
    rows = []
    for seed in cfg["seeds"]:
        cell = state["cells"][cell_id(seed)]
        row = {"cell_id": cell_id(seed), "seed": int(seed), "status": cell["status"],
               "attempt_lineage": ";".join(f"{a['attempt']}:{a['status']}" for a in cell["attempts"])}
        if cell["status"] == "completed":
            out = REPO / cell["attempt_dir"]
            r = read_json(out / "result.json")
            recipe = read_json(out / "recipe.json")
            inf = r["inference_checkpoint"]
            hist = r["history"]
            row.update({"attempt_dir": cell["attempt_dir"], "selected_checkpoint_sha256": inf["checkpoint_sha256"],
                        "selected_epoch": inf["epoch"], "selected_updates": inf["updates"],
                        "selection_val_ap": inf["val_ap"], "selection_val_bce": inf["val_bce"],
                        "completed_epochs": r["epochs"], "completed_updates": r["updates"], "stop_reason": r["stop_reason"],
                        "cosine_horizon_updates": r["cosine_horizon_updates"], "steps_per_epoch": r["steps_per_epoch"],
                        "training_patients": r["training_patients"], "training_records": r["training_records"],
                        "validation_representatives": r["validation_representatives"],
                        "wall_seconds_through_stop": r["wall_seconds"],
                        "epoch_seconds_through_selected": float(sum(h["seconds"] for h in hist if h["epoch"] <= inf["epoch"])),
                        "epoch_seconds_through_stop": float(sum(h["seconds"] for h in hist)),
                        "median_epoch_seconds": float(np.median([h["seconds"] for h in hist])),
                        "terminal_driver_allocated_bytes": r.get("driver_allocated_bytes"),
                        "terminal_driver_allocated_meaning": "torch.mps.driver_allocated_memory() once at completion; not a peak",
                        "parameter_count": r["parameter_count"], "recipe_hash": r["recipe_hash"],
                        "training_source_sha256": recipe["training_source_sha256"],
                        "runtime_torch": recipe["runtime"]["torch"],
                        "runtime_watermark_ratio": run_manifest_watermark(cfg),
                        "history_path": rel(out / "result.json"), "prediction_origin": cell.get("prediction_origin")})
        rows.append(row)
    return rows


def run_manifest_watermark(cfg):
    path = cfg["_output_root"] / "run_manifest.json"
    if not path.exists():
        return None
    return read_json(path)["scientific_identity"]["runtime"]["PYTORCH_MPS_LOW_WATERMARK_RATIO"]


def support_summary_rows(cfg, state):
    rows = []
    for seed in cfg["seeds"]:
        cell = state["cells"][cell_id(seed)]
        if cell["status"] != "completed":
            rows.append({"cell_id": cell_id(seed), "seed": int(seed), "status": cell["status"]})
            continue
        r = read_json(REPO / cell["attempt_dir"] / "result.json")
        hist = r["history"]
        sel_epoch = r["inference_checkpoint"]["epoch"]
        frac = [h["pair_anchors"] / h["supervised_slots"] for h in hist]
        neg = np.sum([h["negative_count_distribution"] for h in hist], axis=0).tolist()
        neg_sel = np.sum([h["negative_count_distribution"] for h in hist if h["epoch"] <= sel_epoch], axis=0).tolist()
        rows.append({"cell_id": cell_id(seed), "seed": int(seed), "status": "completed", "epochs": len(hist),
                     "selected_epoch": sel_epoch,
                     "supported_anchors_total": int(sum(h["pair_anchors"] for h in hist)),
                     "supervised_slots_total": int(sum(h["supervised_slots"] for h in hist)),
                     "support_fraction_total": float(sum(h["pair_anchors"] for h in hist) / sum(h["supervised_slots"] for h in hist)),
                     "support_fraction_epoch_min": float(min(frac)), "support_fraction_epoch_max": float(max(frac)),
                     "positive_fallback_total": int(sum(h["positive_fallback"] for h in hist)),
                     "positive_fallback_through_selected": int(sum(h["positive_fallback"] for h in hist if h["epoch"] <= sel_epoch)),
                     "missing_positive_total": int(sum(h["missing_positive"] for h in hist)),
                     "missing_negative_total": int(sum(h["missing_negative"] for h in hist)),
                     "negative_count_distribution_0to4_total": json.dumps(neg),
                     "negative_count_distribution_0to4_through_selected": json.dumps(neg_sel),
                     "gathered_unique_records_total": int(sum(h["gathered_unique_records"] for h in hist)),
                     "grad_norm_preclip_mean_of_epoch_means": float(np.mean([h["grad_norm_mean_preclip"] for h in hist])),
                     "grad_norm_preclip_max": float(max(h["grad_norm_max_preclip"] for h in hist)),
                     "all_recorded_values_finite": bool(all(math.isfinite(h[k]) for h in hist for k in
                                                            ("train_supervised_loss", "train_aux_loss", "train_pair_loss",
                                                             "grad_norm_mean_preclip", "grad_norm_max_preclip"))),
                     "per_step_traces": None,
                     "per_step_traces_null_reason": "trainer records per-epoch aggregates only",
                     "fallback_meaning": "core mode uses another same-OMI positive when no across-STEMI positive exists; "
                                         "part of the declared intervention"})
    return rows


def comparator_rows(manifest):
    rows = []
    for seed, b in manifest["comparators"].items():
        rows.append({"seed": int(seed), "cell_id": b["cell_id"], "run_dir": b["run_dir"],
                     "selected_checkpoint_sha256": b["checkpoint_sha256"], "selected_epoch": b["selected_epoch"],
                     "selected_updates": b["selected_updates"], "selection_val_ap": b["recorded_val_ap"],
                     "selection_val_bce": b["recorded_val_bce"], "completed_epochs": b["epochs"],
                     "completed_updates": b["updates"], "stop_reason": b["stop_reason"],
                     "wall_seconds_through_stop": b["wall_seconds"],
                     "terminal_driver_allocated_bytes": b["driver_allocated_bytes"],
                     "timing_caveat": "historical November 14 run under the original queue's contention; not comparable "
                                      "as a controlled timing measurement"})
    return rows


def seed_milestone(cfg, seed, state, val, manifest):

    new, pn = cell_prediction_frame(cfg, seed, "new", state, val, manifest)
    base, pb = cell_prediction_frame(cfg, seed, "baseline", state, val, manifest)
    mn, mb = development_metrics(new["omi"], new["logit"]), development_metrics(base["omi"], base["logit"])
    rec = {"seed": int(seed), "scope": cfg["scope"], "new": mn, "baseline": mb,
           "difference_new_minus_baseline": {m: mn[m] - mb[m] for m in METRICS}, "directions": DIRECTIONS,
           "new_selected_epoch": pn["selected_epoch"], "baseline_selected_epoch": pb["selected_epoch"],
           "note": "single-seed milestone; the fixed three-seed matrix continues regardless of direction"}
    write_json(cfg["_output_root"] / "milestones" / f"seed_{seed}.json", rec)
    event(cfg, "seed_milestone", seed=int(seed))
    return rec


def cmd_run(cfg, device):
    out = cfg["_output_root"]
    if device == "mps" and os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO") != cfg["runtime_policy"]["PYTORCH_MPS_LOW_WATERMARK_RATIO"]:
        raise DevError("PYTORCH_MPS_LOW_WATERMARK_RATIO must equal the runtime policy before torch import")
    import torch
    if device == "mps" and not torch.backends.mps.is_available():
        raise DevError("MPS device unavailable in this process")
    out.mkdir(parents=True, exist_ok=True)
    with CoordinatorLock(out, " ".join(sys.argv)) as lock:
        if lock.previous:
            event(cfg, "stale_lock_recovered", previous_holder=lock.previous)
        event(cfg, "command", verb="run", argv=sys.argv, device=device, wrapper_sha256=wrapper_identity(cfg)["wrapper_sha256"])
        train, val = load_dev_frames(cfg)
        manifest = intake(cfg, val=val, train=train)
        man_path = out / "inputs" / "manifest.json"
        if man_path.exists():
            old = read_json(man_path)
            old_files = {e["role"]: e["sha256"] for e in old["files"]}
            new_files = {e["role"]: e["sha256"] for e in manifest["files"]}
            if old_files != new_files or old["validation_keyset_sha256"] != manifest["validation_keyset_sha256"]:
                changed = sorted(k for k in set(old_files) | set(new_files) if old_files.get(k) != new_files.get(k))
                raise DevError(f"input identity changed since intake: {changed}")
            manifest = old
            event(cfg, "intake_rechecked")
        else:
            write_json(man_path, manifest)
            event(cfg, "intake_written", files=len(manifest["files"]))
        ensure_identity(cfg, manifest, device)
        init_path = out / "inputs" / "initialization.json"
        if not init_path.exists():
            init = initialization_record([int(s) for s in cfg["seeds"]])
            if not all(v["shared_backbone_equal"] and v["shared_aux_head_equal"] for v in init.values()):
                raise DevError("shared component initialization differs between AUX and AUX_PLUS_PAIR")
            write_json(init_path, init)
        mask = development_allowed_mask(np.load(cfg["_input_root"] / "data" / "waveforms_250hz.npy", mmap_mode="r").shape[0],
                                        train, val)
        state = load_state(cfg)
        state["overall"] = "running"
        save_state(cfg, state)
        counts = {"patients": int(train["patient_id"].nunique()), "records": int(len(train))}
        for seed in cfg["seeds"]:
            cid = cell_id(seed)
            cell = state["cells"][cid]
            if cell["status"] == "completed":
                check = verify_new_cell(cfg, seed, REPO / cell["attempt_dir"], val, mask, device)
                if not check["verified"]:
                    raise DevError(f"previously completed {cid} no longer verifies: {check['problems']}")
                event(cfg, "cell_reused", cell=cid)
            elif not run_one_cell(cfg, seed, state, mask, device, counts, val):
                cell["next_command"] = run_command("run") + "  # after diagnosing the recorded failure"
                save_state(cfg, state)
                continue
            if not (out / "milestones" / f"seed_{seed}.json").exists():
                seed_milestone(cfg, seed, state, val, manifest)
        complete = all(state["cells"][cell_id(s)]["status"] == "completed" for s in cfg["seeds"])
        state["overall"] = "packaging" if complete else "incomplete"
        save_state(cfg, state)
        package = build_package(cfg, state, val, manifest)
        event(cfg, "package_built", category=package["category"])
        result = cmd_verify(cfg, device, state=state, val=val, package=package, lock_held=True)
        state["overall"] = "completed" if result["mechanical_state"] == "COMPLETE" else "incomplete"
        save_state(cfg, state)
        return 0 if result["mechanical_state"] == "COMPLETE" else 2




def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def cmd_verify(cfg, device, state=None, val=None, package=None, lock_held=False):
    out = cfg["_output_root"]
    checks = []

    def check(name, ok, expected=None, observed=None):
        checks.append({"check": name, "status": "pass" if ok else "fail", "expected": expected, "observed": observed})
        return ok

    if state is None:
        state = load_state(cfg)
    if val is None:
        _, val = load_dev_frames(cfg)
    manifest = read_json(out / "inputs" / "manifest.json")
    rm = read_json(out / "run_manifest.json")

    for e in manifest["files"]:
        if e["role"] == "waveform_cache_whole_file_hash":
            continue
        p = REPO / e["path"]
        check(f"input_unchanged:{e['role']}", p.exists() and sha256_file(p) == e["sha256"], e["sha256"],
              sha256_file(p) if p.exists() else None)
    check("validation_keyset", ordered_keyset_digest(val["record_id"]) == manifest["validation_keyset_sha256"],
          manifest["validation_keyset_sha256"], ordered_keyset_digest(val["record_id"]))
    completed = [s for s in cfg["seeds"] if state["cells"][cell_id(s)]["status"] == "completed"]
    check("new_cells_completed", len(completed) == len(cfg["seeds"]), len(cfg["seeds"]), len(completed))
    for s in completed:
        cv = read_json(REPO / state["cells"][cell_id(s)]["attempt_dir"] / "cell_verification.json")
        check(f"cell_verified:{cell_id(s)}", cv["verified"], True, cv["problems"] or True)
        r = read_json(REPO / state["cells"][cell_id(s)]["attempt_dir"] / "recipe.json")
        check(f"fixed_spec:{cell_id(s)}", r["spec"] == build_spec(cfg, s))

    labels = pd.read_parquet(out / "private" / "labels" / "validation_labels.parquet")
    check("labels_keyset", ordered_keyset_digest(labels["record_id"]) == manifest["validation_keyset_sha256"])
    check("labels_rows", len(labels) == manifest["populations"]["validation_representatives"],
          manifest["populations"]["validation_representatives"], len(labels))
    saved_metrics = read_csv(out / "tables" / "metrics.csv")
    new_m, base_m = {}, {}
    for row_seed in cfg["seeds"]:
        for which, cell_name in (("new", cell_id(row_seed)), ("baseline", f"COMPARATOR_{cfg['comparator']['cells'][str(row_seed)]}")):
            path = out / "private" / "predictions" / f"{cell_name}.parquet"
            if not path.exists():
                check(f"prediction_present:{cell_name}", False, "file", None)
                continue
            frame = pd.read_parquet(path)
            ok = (len(frame) == len(labels) and not frame["record_id"].duplicated().any()
                  and (frame["record_id"].to_numpy() == labels["record_id"].to_numpy()).all()
                  and (frame["patient_id"].to_numpy() == labels["patient_id"].to_numpy()).all()
                  and frame["patient_id"].nunique() == len(frame) and (frame["scope"] == SCOPE).all()
                  and (frame["seed"] == int(row_seed)).all())
            check(f"prediction_alignment:{cell_name}", ok, len(labels), len(frame))
            m = development_metrics(labels["omi"], frame["logit"].to_numpy(np.float64), cfg["metrics"]["pauc_max_fpr"])
            (new_m if which == "new" else base_m)[int(row_seed)] = m
            for name in METRICS:
                saved = [float(r["value"]) for r in saved_metrics if r["cell_id"] == cell_name and r["metric"] == name]
                check(f"metric_recomputed:{cell_name}:{name}", len(saved) == 1 and saved[0] == m[name], m[name],
                      saved[0] if saved else None)
            if which == "baseline":
                orig = pd.read_parquet(REPO / manifest["comparators"][str(row_seed)]["run_dir"] / "val_logits_selected.parquet")
                j = join_validation(orig, val)
                check(f"baseline_copy_equals_original:{cell_name}",
                      np.array_equal(j["logit"].to_numpy(np.float64), frame["logit"].to_numpy(np.float64)))
    check("metric_rows", len(saved_metrics) == 30, 30, len(saved_metrics))
    diffs = paired_differences(new_m, base_m, [int(s) for s in cfg["seeds"]])
    saved_diffs = read_csv(out / "tables" / "paired_differences.csv")
    check("difference_rows", len(saved_diffs) == 15 and len(diffs) == 15, 15, len(saved_diffs))
    for d in diffs:
        saved = [float(r["difference"]) for r in saved_diffs if r["metric"] == d["metric"] and int(r["seed"]) == d["seed"]]
        check(f"difference_recomputed:{d['metric']}:s{d['seed']}", len(saved) == 1 and saved[0] == d["difference"],
              d["difference"], saved[0] if saved else None)
    means = mean_differences(new_m, base_m, [int(s) for s in cfg["seeds"]])
    saved_means = read_csv(out / "tables" / "mean_differences.csv")
    check("mean_rows", len(saved_means) == 5, 5, len(saved_means))
    for mrow in means:
        saved = [r for r in saved_means if r["metric"] == mrow["metric"]]
        if mrow["complete"]:
            seed_diffs = [mrow[f"difference_s{s}"] for s in cfg["seeds"]]
            check(f"mean_is_mean_of_paired:{mrow['metric']}",
                  abs(mrow["mean_difference"] - float(np.mean(seed_diffs))) <= 1e-15
                  and len(saved) == 1 and saved[0]["mean_difference"] != ""
                  and float(saved[0]["mean_difference"]) == mrow["mean_difference"],
                  mrow["mean_difference"], saved[0]["mean_difference"] if saved else None)
    category = mechanical_category(means)
    check("category_complete", category in COMPLETE_CATEGORIES, "one of COMPLETE_*", category)

    events = [json.loads(line) for line in open(out / "events.jsonl")] if (out / "events.jsonl").exists() else []
    verbs = {e.get("verb") for e in events if e["event"] == "command"}
    check("only_followup_verbs_invoked", verbs <= {"run", "verify", "status"}, ["run", "verify", "status"], sorted(v for v in verbs if v))
    forbidden_hits = [p for p in cfg["forbidden_inputs"] if any(p in json.dumps(e) for e in events)]
    check("no_forbidden_inputs_in_events", not forbidden_hits, [], forbidden_hits)
    try:
        ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", rel(out / "private")]).returncode == 0
    except FileNotFoundError:
        ignored = False
    check("private_outputs_git_ignored", ignored)
    junit = out / "tests" / "junit_prerequisites.xml"
    test_record = None
    if junit.exists():
        import xml.etree.ElementTree as ET
        suite = ET.parse(junit).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        test_record = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
        check("prerequisite_tests_passed", test_record["failures"] == 0 and test_record["errors"] == 0 and test_record["tests"] > 0,
              "0 failures/errors", test_record)
    else:
        check("prerequisite_tests_recorded", False, rel(junit), None)
    failed = [c for c in checks if c["status"] == "fail"]
    mech = "COMPLETE" if not failed and category in COMPLETE_CATEGORIES else "INCOMPLETE"
    verification = {"schema_version": SCHEMA_VERSION, "time_utc": now(), "command": run_command("verify"),
                    "invoked_as": " ".join(sys.argv), "checks": checks, "n_checks": len(checks), "n_failed": len(failed),
                    "prerequisite_tests": test_record,
                    "failed_attempt_lineage": {cell_id(s): [a for a in state["cells"][cell_id(s)]["attempts"] if a["status"] != "completed"]
                                               for s in cfg["seeds"]}}
    write_json(out / "verification.json", verification)
    index_and_completion(cfg, state, manifest, rm, means, category, mech, new_m, base_m, diffs, verification)
    if not lock_held:
        event(cfg, "command", verb="verify", argv=sys.argv, mechanical_state=mech)
    else:
        event(cfg, "verify_within_run", mechanical_state=mech, n_failed=len(failed))
    print(json.dumps({"mechanical_state": mech, "category": category, "n_checks": len(checks), "n_failed": len(failed)}))
    return {"mechanical_state": mech, "category": category, "failed": failed}


def index_and_completion(cfg, state, manifest, rm, means, category, mech, new_m, base_m, diffs, verification):
    out = cfg["_output_root"]
    roles = [("run_manifest.json", "immutable run manifest"), ("state.json", "operational state"),
             ("events.jsonl", "append-only event log"), ("inputs/manifest.json", "development intake manifest"),
             ("inputs/initialization.json", "initial component digests"),
             ("private/labels/validation_labels.parquet", "PRIVATE validation labels"),
             ("tables/metrics.csv", "30 per-cell development metrics"),
             ("tables/paired_differences.csv", "15 within-seed differences"),
             ("tables/mean_differences.csv", "5 mean paired differences"),
             ("tables/training_summary.csv", "new-fit training summary"),
             ("tables/support_summary.csv", "pair-support diagnostics"),
             ("tables/comparator_summary.csv", "reused comparator summary"),
             ("verification.json", "verification checks"),
             ("tests/junit_prerequisites.xml", "prerequisite test record")]
    entries = []
    for p, role in roles:
        f = out / p
        if f.exists():
            entries.append({"path": rel(f), "role": role, "schema_version": SCHEMA_VERSION, "bytes": f.stat().st_size,
                            "sha256": sha256_file(f), "private": p.startswith("private/")})
    for f in sorted((out / "private" / "predictions").glob("*.parquet")):
        entries.append({"path": rel(f), "role": "PRIVATE validation-representative predictions", "schema_version": SCHEMA_VERSION,
                        "bytes": f.stat().st_size, "sha256": sha256_file(f), "private": True})
    for f in sorted((out / "milestones").glob("*.json")):
        entries.append({"path": rel(f), "role": "per-seed milestone", "schema_version": SCHEMA_VERSION,
                        "bytes": f.stat().st_size, "sha256": sha256_file(f), "private": False})
    for s in cfg["seeds"]:
        cell = state["cells"][cell_id(s)]
        if cell["status"] != "completed":
            continue
        d = REPO / cell["attempt_dir"]
        for name, role in (("selected.pt", "PRIVATE selected checkpoint"), ("last.pt", "PRIVATE resumable terminal checkpoint"),
                           ("result.json", "trainer result with full history"), ("recipe.json", "trainer recipe identity"),
                           ("val_logits_selected.parquet", "PRIVATE trainer validation logits"),
                           ("cell_verification.json", "per-cell verification"), ("train.log", "training log"),
                           ("telemetry.jsonl", "per-epoch telemetry"), ("events.jsonl", "trainer events")):
            f = d / name
            if f.exists():
                entries.append({"path": rel(f), "role": role, "schema_version": None, "bytes": f.stat().st_size,
                                "sha256": sha256_file(f), "private": name.endswith((".pt", ".parquet"))})
    write_json(out / "ARTIFACT_INDEX.json", {"schema_version": SCHEMA_VERSION, "time_utc": now(), "entries": entries,
                                             "note": "private entries are local-only; no patient rows embedded"})
    by = {r["metric"]: r for r in means}
    completion = {"schema_version": SCHEMA_VERSION, "time_utc": now(), "follow_up_id": cfg["follow_up_id"],
                  "mechanical_state": mech, "mechanical_category": category,
                  "category_basis": "unrounded mean AP and mean standardized pAUC(FPR<=0.10) paired differences; zero is not positive",
                  "mean_differences": {m: by[m]["mean_difference"] for m in METRICS},
                  "new_cells_completed": sum(state["cells"][cell_id(s)]["status"] == "completed" for s in cfg["seeds"]),
                  "reused_baselines": len(manifest["comparators"]), "seeds": [int(s) for s in cfg["seeds"]],
                  "missing_artifacts": [c["check"] for c in verification["checks"] if c["status"] == "fail"],
                  "input_manifest_sha256": sha256_file(out / "inputs" / "manifest.json"),
                  "scientific_identity_sha256": rm["scientific_identity_sha256"],
                  "training_source_sha256": rm["scientific_identity"]["training_source_sha256"],
                  "validation_population": manifest["populations"],
                  "private_data_local_only": True, "locked_labels_read": False, "locked_inference_run": False,
                  "final_analysis_run": False, "confidence_intervals_computed": False,
                  "waveform_cache_whole_file_hashed": True,
                  "waveform_cache_note": "whole-file byte hash for integrity only; model access restricted to train/validation rows",
                  "development_selection_limitation": ("validation representatives already selected the original "
                                                       "configurations and checkpoints and select this experiment's "
                                                       "checkpoints; values are not held-out estimates"),
                  "exploratory_status": cfg["scope_statement"],
                  "scientific_success": None, "scientific_success_owner": "Codex",
                  "next_owner": "Codex", "next_action": "interpret the complete development return; decide whether any further comparison is justified"}
    write_json(out / "completion.json", completion)
    write_codex_return(cfg, state, manifest, rm, means, category, mech, new_m, base_m, diffs, verification)


def write_codex_return(cfg, state, manifest, rm, means, category, mech, new_m, base_m, diffs, verification):
    out = cfg["_output_root"]
    seeds = [int(s) for s in cfg["seeds"]]
    lines = [f"# AUX_PLUS_PAIR development return ({cfg['follow_up_id']})", "",
             f"Generated {now()} by `scripts/public_omi_aux_pair_dev.py`. Mechanical state **{mech}**; category "
             f"**{category}** (arithmetic on unrounded mean AP and pAUC differences, not a significance test or verdict).", "",
             f"Scope: {cfg['scope_statement']}", "",
             f"Population: {manifest['populations']['validation_representatives']} validation representatives / "
             f"{manifest['populations']['validation_patients']} patients, {manifest['populations']['validation_events']} OMI events, "
             f"{manifest['populations']['validation_nonevents']} non-events. Objective `{cfg['objective']}`.", "",
             "## Per-cell development metrics", "",
             "| Seed | Method | AP | pAUC (FPR≤0.10, std.) | AUROC | BCE | Brier |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in seeds:
        for name, m in ((NEW_METHOD, new_m.get(s)), (BASE_METHOD, base_m.get(s))):
            lines.append(f"| {s} | {name} | " + " | ".join("—" if m is None else f"{m[k]:.6f}" for k in METRICS) + " |")
    lines += ["", "## Paired differences (AUX_PLUS_PAIR − C_AUX_STEMI)", "",
              "AP/pAUC/AUROC: positive favors the combined procedure. BCE/Brier: negative means lower loss.", "",
              "| Metric | s2027 | s2028 | s2029 | Mean difference | New mean | Baseline mean |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in means:
        lines.append(f"| {r['metric']} | " + " | ".join("—" if r[f'difference_s{s}'] is None else f"{r[f'difference_s{s}']:+.6f}" for s in seeds)
                     + " | " + ("—" if r["mean_difference"] is None else f"{r['mean_difference']:+.6f}")
                     + " | " + ("—" if r["new_mean"] is None else f"{r['new_mean']:.6f}")
                     + " | " + ("—" if r["baseline_mean"] is None else f"{r['baseline_mean']:.6f}") + " |")
    lines += ["", "The seed range is descriptive arithmetic, not a confidence interval. No confidence intervals, p-values, "
              "locked-cohort inference or final analysis were run.", "", "## Training facts", "",
              "| Cell | Status | Attempts | Selected epoch / update | Epochs / updates run | Stop | Wall s (through stop) | Support fraction | Fallbacks |",
              "|---|---|---|---|---|---|---:|---:|---:|"]
    ts = {r["cell_id"]: r for r in training_summary_rows(cfg, state)}
    ss = {r["cell_id"]: r for r in support_summary_rows(cfg, state)}
    for s in seeds:
        t, sp = ts[cell_id(s)], ss[cell_id(s)]
        if t["status"] == "completed":
            lines.append(f"| {cell_id(s)} | completed | {t['attempt_lineage']} | {t['selected_epoch']} / {t['selected_updates']} | "
                         f"{t['completed_epochs']} / {t['completed_updates']} | {t['stop_reason']} | {t['wall_seconds_through_stop']:.0f} | "
                         f"{sp['support_fraction_total']:.4f} | {sp['positive_fallback_total']} |")
        else:
            lines.append(f"| {cell_id(s)} | {t['status']} | {t['attempt_lineage']} | — | — | — | — | — | — |")
    lines += ["", "Comparators reused unchanged: " + ", ".join(f"`{b['cell_id']}` (epoch {b['selected_epoch']})"
                                                             for b in manifest["comparators"].values()) + ".", "",
              "## Identities", "",
              f"- Scientific identity: `{rm['scientific_identity_sha256']}`",
              f"- Training source: `{rm['scientific_identity']['training_source_sha256']}` (unchanged from the original 117 fits)",
              f"- Input manifest: `{sha256_file(out / 'inputs' / 'manifest.json')}`",
              f"- Validation ordered keyset: `{manifest['validation_keyset_sha256']}`",
              f"- Wrapper at creation: `{rm['wrapper_identity_at_creation']['wrapper_sha256']}`",
              f"- Specification: `{cfg['specification']}` sha256 `{cfg['specification_sha256']}`", "",
              "## Verification", "", f"{verification['n_checks']} checks, {verification['n_failed']} failed. See `verification.json`.", "",
              "## Files (local, under the ignored artifact root)", ""]
    for p in ("tables/metrics.csv", "tables/paired_differences.csv", "tables/mean_differences.csv", "tables/training_summary.csv",
              "tables/support_summary.csv", "tables/comparator_summary.csv", "ARTIFACT_INDEX.json", "verification.json",
              "completion.json", "run_manifest.json", "state.json", "events.jsonl", "inputs/manifest.json"):
        lines.append(f"- `{rel(out / p)}`")
    lines += ["", "## Reproduction", "", "```sh", run_command("run"), run_command("verify"), run_command("status"), "```", "",
              "## Boundary", "", "Locked labels were not read, no locked inference ran, no final analysis ran. Codex owns "
              "interpretation and any contribution decision.", ""]
    (out / "CODEX_RETURN.md").write_text("\n".join(lines))




def cmd_status(cfg):
    out = cfg["_output_root"]
    if not (out / "state.json").exists():
        print(json.dumps({"overall": "pending", "note": "no follow-up state yet"}))
        return 0
    state = read_json(out / "state.json")
    summary = {"overall": state["overall"], "updated_at_utc": state.get("updated_at_utc"), "active": state.get("active"),
               "cells": {}}
    for cid, cell in state["cells"].items():
        entry = {k: cell.get(k) for k in ("status", "attempt", "last_durable_epoch", "last_durable_updates",
                                          "last_progress_utc", "error")}
        att = cell["attempts"][-1] if cell["attempts"] else None
        if att:
            log = REPO / att["path"] / "train.log"
            if log.exists():
                tail = log.read_text().strip().splitlines()[-1:]
                entry["last_log"] = tail[0] if tail else None
        summary["cells"][cid] = entry
    lock = out / "coordinator.lock"
    summary["lock_holder"] = lock.read_text().strip() or None if lock.exists() else None
    if (out / "completion.json").exists():
        c = read_json(out / "completion.json")
        summary["completion"] = {k: c[k] for k in ("mechanical_state", "mechanical_category")}
    print(json.dumps(summary, indent=2))
    return 0




def build_parser():
    p = argparse.ArgumentParser(prog="public_omi_aux_pair_dev.py",
                                description="AUX_PLUS_PAIR exploratory development follow-up (validation only).")
    p.add_argument("--config", required=True, help="portable follow-up configuration JSON")
    p.add_argument("--output-root", default=None, help="override output root (tests only)")
    p.add_argument("--input-root", default=None, help="override input root (tests only)")
    p.add_argument("--device", default=None, help="override runtime device (tests only; production uses the config)")
    sub = p.add_subparsers(dest="verb", required=True)
    sub.add_parser("run", help="intake, train remaining seeds, score, package and verify")
    sub.add_parser("status", help="read compact state; no training or outcome access")
    sub.add_parser("verify", help="re-derive and check the completed development package")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, output_root=args.output_root, input_root=args.input_root)
    device = args.device or cfg["runtime_policy"]["device"]
    if args.verb == "status":
        return cmd_status(cfg)
    if args.verb == "verify":
        with CoordinatorLock(cfg["_output_root"], " ".join(sys.argv)):
            return 0 if cmd_verify(cfg, device)["mechanical_state"] == "COMPLETE" else 2
    return cmd_run(cfg, device)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DevError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        sys.exit(3)
