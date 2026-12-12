





from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import (PROJECT_ROOT, append_jsonl, digest_json, read_json, sha256_file, source_identity,
                     write_json, write_parquet)
from .data import CANONICAL_LEADS
from .model import OMINet

RELEASE_ID = "figshare_29925314_v1"
DATASET_ID = "acs_ecg_figshare_29925314_v1"
FORBIDDEN_INPUTS = ("locked_labels.parquet", "clinical_labels.parquet", "analysis_masks.parquet")
RECIPE_PATH = PROJECT_ROOT / "configs" / "public_omi_recipe.json"
INFERENCE_FILES = ("src/ecg_public/model.py", "src/ecg_public/export.py", "src/ecg_public/data.py",
                   "src/ecg_public/common.py", "configs/public_omi_recipe.json")
SCOPES = ("locked_all_records", "validation_representative")
PREDICTION_COLUMNS = ("dataset_id", "release_id", "split_id", "scope", "is_representative", "patient_key",
                      "record_key", "model_id", "artifact_cell", "family", "method", "recipe_sha256",
                      "checkpoint_sha256", "seed", "input_contract_sha256", "logit", "probability",
                      "validation_threshold", "threshold_decision", "prediction_unit", "aggregation_rule_id",
                      "freeze_sha256", "inference_source_sha256")


class FreezeError(RuntimeError):
    pass


def inference_source_identity(project_root=PROJECT_ROOT):
    files = {rel: sha256_file(Path(project_root) / rel) for rel in INFERENCE_FILES}
    return {"files": files, "inference_source_sha256": digest_json(files)}


def input_contract(name, root, recipe_cfg=None):

    recipe_cfg = recipe_cfg or read_json(RECIPE_PATH)
    spec = recipe_cfg["input_contracts"][name]
    path = Path(root) / "data" / spec["cache"]
    array = np.load(path, mmap_mode="r")
    return {"name": name, "cache": spec["cache"], "cache_sha256": sha256_file(path), "fs": spec["fs"],
            "samples": spec["samples"], "array_shape": list(array.shape), "dtype": str(array.dtype),
            "lead_order": list(CANONICAL_LEADS), "units": "mV", "layout": "[record, lead, time]"}


def validation_threshold(logits, labels):

    negatives = np.sort(np.asarray(logits, dtype=np.float64)[np.asarray(labels) == 0])
    if len(negatives) == 0:
        raise FreezeError("no validation negatives for threshold")
    return float(negatives[math.ceil(0.90 * len(negatives)) - 1])


def record_lists(root):

    parts = pd.read_parquet(Path(root) / "data" / "partition_records.parquet",
                            columns=["source_row", "cache_index", "patient_id", "record_id", "partition",
                                     "is_representative", "eligible"])
    locked = parts[(parts["partition"] == "test") & parts["eligible"]].sort_values("record_id")
    val = parts[(parts["partition"] == "val") & parts["is_representative"]].sort_values("record_id")
    return {"locked_all_records": locked, "locked_representative": locked[locked["is_representative"]],
            "validation_representative": val}


def _export_cells(root):
    from .inventory import select_trial
    from .queue import resolve_alias
    inventory = read_json(Path(root) / "queue" / "inventory.json")
    rows = []
    for cell in inventory["cells"]:
        if not cell.get("export"):
            continue
        source = cell["cell_id"]
        if cell["kind"] == "alias":
            sel = select_trial(root, cell["method"])
            if sel is None:
                raise FreezeError(f"missing selection for {cell['cell_id']}")
            source = f"E1__{cell['method']}__{sel['selected_trial']}__s2027"
        alias = resolve_alias(root, cell) if cell["kind"] == "fit" else None
        if alias:
            source = alias
        rows.append({"cell_id": cell["cell_id"], "family": cell["family"], "method": cell["method"],
                     "seed": cell["seed"], "artifact_cell": source, "alias": source != cell["cell_id"],
                     "input_contract": cell.get("input_contract", "primary")})
    return inventory, rows


def freeze(root, bstar_provider=None):

    from .inventory import select_bstar
    root = Path(root)
    path = root / "freeze" / "analysis_freeze.json"
    if path.exists():
        raise FreezeError("freeze already exists; a changed family needs a new freeze revision")
    inventory, rows = _export_cells(root)
    bstar = (bstar_provider or select_bstar)(root)
    if bstar is None:
        raise FreezeError("B* not selected")
    recipe_cfg = read_json(RECIPE_PATH)
    lists = record_lists(root)
    control = pd.read_parquet(root / "data" / "training_control.parquet")
    val = control[(control["partition"] == "val") & control["is_representative"]].set_index("record_id")
    if set(val.index) != set(lists["validation_representative"]["record_id"]):
        raise FreezeError("training-control validation set differs from the frozen representative list")
    data_manifest = read_json(root / "data" / "dataset_manifest.json")
    contracts = {}
    for name in sorted({r["input_contract"] for r in rows}):
        contracts[name] = input_contract(name, root, recipe_cfg)
        if contracts[name]["cache_sha256"] != data_manifest["cache_sha256"][contracts[name]["cache"]]:
            raise FreezeError(f"cache bytes for {name} differ from the dataset manifest")
    missing = []
    for row in rows:
        run = root / "runs" / row["artifact_cell"]
        result_path = run / "result.json"
        if not result_path.exists():
            missing.append(row["cell_id"])
            continue
        result = read_json(result_path)
        if result.get("status") != "completed":
            missing.append(row["cell_id"])
            continue
        ckpt = run / result["inference_checkpoint"]["checkpoint"]
        sha = sha256_file(ckpt)
        if sha != result["inference_checkpoint"]["checkpoint_sha256"]:
            raise FreezeError(f"checkpoint hash mismatch for {row['cell_id']}")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("recipe_hash") != result["recipe_hash"]:
            raise FreezeError(f"checkpoint recipe mismatch for {row['cell_id']}")
        recipe = read_json(run / "recipe.json")
        if recipe["recipe_hash"] != result["recipe_hash"] or recipe["spec"]["seed"] != row["seed"]:
            raise FreezeError(f"recipe/seed mismatch for {row['cell_id']}")
        if recipe["spec"].get("input_contract", "primary") != row["input_contract"]:
            raise FreezeError(f"input contract mismatch for {row['cell_id']}")
        logits = pd.read_parquet(run / "val_logits_selected.parquet")
        if logits["record_id"].duplicated().any() or set(logits["record_id"]) != set(val.index):
            raise FreezeError(f"validation logits for {row['cell_id']} do not cover the declared representatives")
        labels = val.loc[logits["record_id"], "omi"].to_numpy()
        frozen_ckpt = root / "freeze" / "checkpoints" / f"{row['artifact_cell']}.pt"
        frozen_ckpt.parent.mkdir(parents=True, exist_ok=True)
        if not frozen_ckpt.exists():
            tmp = frozen_ckpt.with_name(frozen_ckpt.name + ".tmp")
            shutil.copy2(ckpt, tmp)
            tmp.replace(frozen_ckpt)
        if sha256_file(frozen_ckpt) != sha:
            raise FreezeError(f"frozen checkpoint copy differs for {row['cell_id']}")
        row.update(checkpoint=str(frozen_ckpt.relative_to(root)), checkpoint_sha256=sha,
                   checkpoint_policy=result["inference_checkpoint"]["policy"], recipe_hash=result["recipe_hash"],
                   projector=recipe["spec"]["method_cfg"].get("pair") is not None,
                   aux_head=bool(recipe["spec"]["method_cfg"].get("aux")),
                   resolved_method=recipe["spec"].get("resolved_method", recipe["spec"].get("method")),
                   training_source_sha256=recipe.get("training_source_sha256"),
                   input_contract_sha256=contracts[row["input_contract"]]["cache_sha256"],
                   validation_threshold=validation_threshold(logits["logit"].to_numpy(), labels),
                   threshold_rule="ceil(0.90*n_val_neg)-1 order statistic; positive iff logit > cutoff")
    if missing:
        raise FreezeError(f"cannot freeze; missing completed artifacts for {len(missing)} cells: {missing[:6]}")
    body = {"schema_version": 2, "frozen_at_unix": time.time(), "inventory_revision": inventory["inventory_revision"],
            "inventory_sha256": sha256_file(root / "queue" / "inventory.json"),
            "dataset_manifest_sha256": sha256_file(root / "data" / "dataset_manifest.json"),
            "split_summary_sha256": sha256_file(root / "data" / "split_summary.json"),
            "partition_records_sha256": sha256_file(root / "data" / "partition_records.parquet"),
            "recipe_config_sha256": sha256_file(RECIPE_PATH), "input_contracts": contracts,
            "inference_source": inference_source_identity(), "bstar": bstar, "source_identity": source_identity(),
            "record_counts": {k: int(len(v)) for k, v in lists.items()}, "cells": rows,
            "declared_contrasts_for_codex": recipe_cfg["factorial"]["contrasts_declared_for_codex"],
            "scopes": ["locked_representative (subset of locked_all_records via is_representative)",
                       "locked_all_records", "validation_representative"]}
    body["freeze_sha256"] = digest_json(body)
    write_json(path, body)
    return {"summary": {"frozen_cells": len(rows), "aliases": sum(r["alias"] for r in rows), "bstar": bstar["bstar"]},
            "freeze": body}


def check_freeze(root, project_root=PROJECT_ROOT):

    root = Path(root)
    body = read_json(root / "freeze" / "analysis_freeze.json")
    claimed = body.pop("freeze_sha256")
    if digest_json(body) != claimed:
        raise FreezeError("freeze manifest was modified")
    for key, rel in (("dataset_manifest_sha256", "data/dataset_manifest.json"),
                     ("split_summary_sha256", "data/split_summary.json"),
                     ("partition_records_sha256", "data/partition_records.parquet"),
                     ("inventory_sha256", "queue/inventory.json")):
        if key in body and sha256_file(root / rel) != body[key]:
            raise FreezeError(f"{rel} changed after freeze")
    if "recipe_config_sha256" in body and sha256_file(Path(project_root) / "configs" / "public_omi_recipe.json") != body["recipe_config_sha256"]:
        raise FreezeError("recipe configuration changed after freeze")
    if "inference_source" in body:
        current = inference_source_identity(project_root)
        if current["inference_source_sha256"] != body["inference_source"]["inference_source_sha256"]:
            changed = [k for k, v in current["files"].items() if body["inference_source"]["files"].get(k) != v]
            raise FreezeError(f"inference code/configuration changed after freeze: {changed}")
    for name, contract in body.get("input_contracts", {}).items():
        path = root / "data" / contract["cache"]
        if sha256_file(path) != contract["cache_sha256"]:
            raise FreezeError(f"cache bytes for input contract {name} changed after freeze")
        array = np.load(path, mmap_mode="r")
        if list(array.shape) != contract["array_shape"] or str(array.dtype) != contract["dtype"] \
                or array.shape[1] != len(contract["lead_order"]) or array.shape[2] != contract["samples"]:
            raise FreezeError(f"cache layout for {name} violates the frozen contract")
    return {**body, "freeze_sha256": claimed}


def coverage(table, lists, row=None, freeze_sha=None):

    report = {"scopes": {}, "identity_errors": []}
    complete = True
    missing_cols = [c for c in PREDICTION_COLUMNS if c not in table.columns]
    if missing_cols:
        report["identity_errors"].append(f"missing columns {missing_cols}")
        report["complete"] = False
        return report
    for scope in SCOPES:
        records = lists[scope]
        sub = table[table["scope"] == scope]
        expected, actual = set(records["record_id"]), list(sub["record_key"])
        dup = len(actual) - len(set(actual))
        miss = len(expected - set(actual))
        extra = len(set(actual) - expected)
        nonfinite = int((~np.isfinite(sub["logit"].to_numpy())).sum())
        bad_prob = int(((sub["probability"] < 0) | (sub["probability"] > 1)).sum())
        rep_expected = records.set_index("record_id")["is_representative"]
        joined = sub.set_index("record_key")["is_representative"]
        rep_mismatch = int((joined.reindex(rep_expected.index) != rep_expected).sum()) if not (miss or dup or extra) else -1
        pat_expected = records.set_index("record_id")["patient_id"]
        pat_mismatch = int((sub.set_index("record_key")["patient_key"].reindex(pat_expected.index) != pat_expected).sum()) \
            if not (miss or dup or extra) else -1
        ok = dup == miss == extra == nonfinite == bad_prob == rep_mismatch == pat_mismatch == 0
        complete &= ok
        report["scopes"][scope] = {"expected": len(expected), "rows": len(actual), "duplicates": dup, "missing": miss,
                                   "unexpected": extra, "nonfinite": nonfinite, "probability_out_of_range": bad_prob,
                                   "representative_flag_mismatch": rep_mismatch, "patient_key_mismatch": pat_mismatch,
                                   "ok": ok}
    unknown_scopes = sorted(set(table["scope"]) - set(SCOPES))
    if unknown_scopes:
        report["identity_errors"].append(f"unexpected scopes {unknown_scopes}")
    rep = table[(table["scope"] == "locked_all_records") & table["is_representative"]]
    report["locked_representative_rows"] = int(len(rep))
    report["locked_representative_expected"] = int(len(lists["locked_representative"]))
    if report["locked_representative_rows"] != report["locked_representative_expected"]:
        report["identity_errors"].append("locked representative count mismatch")
    if row is not None:
        checks = {"model_id": row["cell_id"], "artifact_cell": row["artifact_cell"], "seed": row["seed"],
                  "checkpoint_sha256": row["checkpoint_sha256"], "recipe_sha256": row["recipe_hash"],
                  "input_contract_sha256": row["input_contract_sha256"],
                  "validation_threshold": row["validation_threshold"]}
        if freeze_sha is not None:
            checks["freeze_sha256"] = freeze_sha
        for column, expected in checks.items():
            values = table[column].unique().tolist()
            if values != [expected]:
                report["identity_errors"].append(f"{column} != frozen value")
    complete &= not report["identity_errors"]
    report["complete"] = bool(complete)
    return report


def _existing_export_valid(root, row, freeze_sha, lists):
    cov_path = Path(root) / "export" / "coverage" / f"{row['cell_id']}.json"
    pred_path = Path(root) / "export" / "predictions" / f"{row['cell_id']}.parquet"
    if not (cov_path.exists() and pred_path.exists()):
        return False, "absent"
    report = read_json(cov_path)
    if report.get("freeze_sha256") != freeze_sha or report.get("checkpoint_sha256") != row["checkpoint_sha256"]:
        return False, "identity differs from current freeze"
    if sha256_file(pred_path) != report.get("file_sha256"):
        return False, "prediction file hash differs from its report"
    recomputed = coverage(pd.read_parquet(pred_path), lists, row, freeze_sha)
    if not recomputed["complete"]:
        return False, "recomputed coverage/identity check failed"
    return True, "valid"


def export_all(root, device="mps", cells=None, log=print, project_root=PROJECT_ROOT):
    root = Path(root)
    freeze_body = check_freeze(root, project_root)
    freeze_sha = freeze_body["freeze_sha256"]
    inference_sha = freeze_body.get("inference_source", {}).get("inference_source_sha256", "")
    lists = record_lists(root)
    caches = {}
    out = root / "export" / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    events = root / "export" / "export_events.jsonl"
    recipe_cfg = read_json(Path(project_root) / "configs" / "public_omi_recipe.json")
    for row in freeze_body["cells"]:
        if cells is not None and row["cell_id"] not in cells:
            continue
        ok, reason = _existing_export_valid(root, row, freeze_sha, lists)
        if ok:
            append_jsonl(events, {"cell": row["cell_id"], "skipped": "existing export revalidated", "time": time.time()})
            continue
        if reason != "absent":
            stamp = time.strftime("%Y%m%dT%H%M%S")
            superseded = root / "export" / "superseded" / stamp
            superseded.mkdir(parents=True, exist_ok=True)
            for sub, suffix in (("predictions", ".parquet"), ("coverage", ".json")):
                old = root / "export" / sub / f"{row['cell_id']}{suffix}"
                if old.exists():
                    old.replace(superseded / old.name)
            append_jsonl(events, {"cell": row["cell_id"], "superseded": reason, "to": str(superseded), "time": time.time()})
        ckpt = root / row["checkpoint"]
        if sha256_file(ckpt) != row["checkpoint_sha256"]:
            raise FreezeError(f"frozen checkpoint changed: {row['cell_id']}")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["recipe_hash"] != row["recipe_hash"]:
            raise FreezeError(f"checkpoint recipe mismatch: {row['cell_id']}")
        model = OMINet(row["seed"], projector=row["projector"], aux_head=row["aux_head"])
        model.load_state_dict(state["model"])
        model.to(device).eval()
        contract = recipe_cfg["input_contracts"][row["input_contract"]]
        if contract["cache"] not in caches:
            caches[contract["cache"]] = np.load(root / "data" / contract["cache"], mmap_mode="r")
        waves = caches[contract["cache"]]
        frames = []
        for scope in SCOPES:
            records = lists[scope]
            logits = []
            with torch.no_grad():
                for i in range(0, len(records), 256):
                    idx = records["cache_index"].to_numpy()[i:i + 256]
                    order = np.argsort(idx)
                    block = np.empty((len(idx),) + waves.shape[1:], dtype=np.float32)
                    block[order] = waves[idx[order]]
                    logits.append(model(torch.from_numpy(block).to(device)).float().cpu().numpy())
            logits = np.concatenate(logits).astype(np.float32)
            frames.append(pd.DataFrame({
                "dataset_id": DATASET_ID, "release_id": RELEASE_ID,
                "split_id": "locked_test" if scope.startswith("locked") else "validation",
                "scope": scope, "is_representative": records["is_representative"].to_numpy(),
                "patient_key": records["patient_id"].to_numpy(), "record_key": records["record_id"].to_numpy(),
                "model_id": row["cell_id"], "artifact_cell": row["artifact_cell"], "family": row["family"],
                "method": row["method"], "recipe_sha256": row["recipe_hash"],
                "checkpoint_sha256": row["checkpoint_sha256"], "seed": row["seed"],
                "input_contract_sha256": row["input_contract_sha256"], "logit": logits,
                "probability": 1.0 / (1.0 + np.exp(-logits.astype(np.float64))),
                "validation_threshold": row["validation_threshold"],
                "threshold_decision": logits.astype(np.float64) > row["validation_threshold"],
                "prediction_unit": "record", "aggregation_rule_id": "single_10s_window_no_aggregation",
                "freeze_sha256": freeze_sha, "inference_source_sha256": inference_sha}))
        table = pd.concat(frames, ignore_index=True)
        path = out / f"{row['cell_id']}.parquet"
        sha = write_parquet(table, path)
        report = coverage(table, lists, row, freeze_sha)
        report.update(cell_id=row["cell_id"], file=str(path.relative_to(root)), file_sha256=sha,
                      checkpoint_sha256=row["checkpoint_sha256"], freeze_sha256=freeze_sha,
                      inference_source_sha256=inference_sha)
        write_json(root / "export" / "coverage" / f"{row['cell_id']}.json", report)
        append_jsonl(events, {"cell": row["cell_id"], "ok": report["complete"], "time": time.time()})
        if not report["complete"]:
            raise FreezeError(f"export coverage failed for {row['cell_id']}: {report['identity_errors']}")
        log(f"{row['cell_id']}: rows={len(table)} complete={report['complete']}")
