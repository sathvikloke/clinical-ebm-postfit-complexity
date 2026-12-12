





from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd
import torch

from .common import PROJECT_ROOT, read_json, runtime_identity, sha256_file, source_identity, write_json, \
    write_parquet

FIT_ARTIFACTS = ("recipe.json", "result.json", "last.pt", "events.jsonl", "val_logits_selected.parquet")
LOCKED_LABEL_COLUMNS = ("dataset_id", "source_row", "patient_id", "record_id", "omi", "stemi", "OMI", "STEMI",
                        "Time_Interval", "age", "gender", "Paced", "VF_VT", "Prior_PCI", "component_id",
                        "is_representative")
MASK_COLUMNS = ("source_row", "patient_id", "record_id", "partition", "is_representative", "window_full",
                "window_le_1440min", "window_le_360min", "time_interval_min")
VALIDATION_LABEL_COLUMNS = ("patient_id", "record_id", "omi", "stemi", "is_representative", "partition")
LABEL_FILES = ("locked_labels.parquet", "analysis_masks.parquet", "validation_labels.parquet", "DATA_DICTIONARY.json")
READY, BLOCKED, INCOMPLETE = "EXECUTION_READY_FOR_CODEX", "UNRESOLVED_HARD_BLOCK", "INCOMPLETE"


class Ledger:
    def __init__(self):
        self.items = []

    def add(self, scope, item, state, detail=""):
        self.items.append({"scope": scope, "item": item, "state": state, "detail": str(detail)[:500]})
        return state == "ok"


def _read_json(ledger, scope, path):
    if not Path(path).exists():
        ledger.add(scope, str(path), "missing")
        return None
    try:
        return read_json(path)
    except (OSError, ValueError) as exc:
        ledger.add(scope, str(path), "unreadable", repr(exc))
        return None


def _read_parquet(ledger, scope, path, columns=None):
    if not Path(path).exists():
        ledger.add(scope, str(path), "missing")
        return None
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        ledger.add(scope, str(path), "unreadable", repr(exc))
        return None
    if columns:
        absent = [c for c in columns if c not in frame.columns]
        if absent:
            ledger.add(scope, str(path), "mismatch", f"missing columns {absent}")
            return None
    return frame




def package_labels(root):

    root = Path(root)
    dest = root / "export" / "labels"
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("locked_labels.parquet", "analysis_masks.parquet"):
        tmp = dest / (name + ".tmp")
        shutil.copy2(root / "data" / name, tmp)
        tmp.replace(dest / name)
        out[name] = sha256_file(dest / name)
    control = pd.read_parquet(root / "data" / "training_control.parquet")
    val = control[(control["partition"] == "val") & control["is_representative"]].sort_values("record_id")
    out["validation_labels.parquet"] = write_parquet(val, dest / "validation_labels.parquet")
    write_json(dest / "DATA_DICTIONARY.json", {
        "locked_labels.parquet": "locked-partition records: released OMI (omi int; OMI original string, target), "
                                 "STEMI (stemi; STEMI original), original CSV clinical columns as strings, age, gender, "
                                 "Paced, VF_VT, Prior_PCI, Time_Interval, component_id, is_representative. "
                                 "Record-level values; no recoding.",
        "analysis_masks.parquet": "Time_Interval windows (window_le_360min, window_le_1440min, window_full) per labeled "
                                  "record, all partitions; retrospective cohort masks, never model inputs.",
        "validation_labels.parquet": "validation representatives with omi/stemi (training-control rows used for "
                                     "mechanical selection and threshold freezing).",
        "join_keys": "record_id == predictions.record_key; patient_id == predictions.patient_key",
        "vessel_codes": "LM..DRCA retain source codes 0/1/2; no >0 conversion applied.",
        "unavailable_fields": ["acquisition date", "site", "encounter id", "troponin", "EF", "wall thickness"],
        "sha256": out,
        "source_tables_sha256": {n: sha256_file(root / "data" / n) for n in
                                 ("locked_labels.parquet", "analysis_masks.parquet", "training_control.parquet")}})
    return out


def check_labels(ledger, root, lists):
    root = Path(root)
    dest = root / "export" / "labels"
    dictionary = _read_json(ledger, "labels", dest / "DATA_DICTIONARY.json")
    locked = _read_parquet(ledger, "labels", dest / "locked_labels.parquet", LOCKED_LABEL_COLUMNS)
    masks = _read_parquet(ledger, "labels", dest / "analysis_masks.parquet", MASK_COLUMNS)
    val = _read_parquet(ledger, "labels", dest / "validation_labels.parquet", VALIDATION_LABEL_COLUMNS)
    if dictionary is not None:
        for name in ("locked_labels.parquet", "analysis_masks.parquet", "validation_labels.parquet"):
            path = dest / name
            if path.exists() and dictionary.get("sha256", {}).get(name) != sha256_file(path):
                ledger.add("labels", name, "mismatch", "hash differs from DATA_DICTIONARY")
        for name in ("locked_labels.parquet", "analysis_masks.parquet"):
            if (dest / name).exists() and sha256_file(dest / name) != sha256_file(root / "data" / name):
                ledger.add("labels", name, "mismatch", "packaged copy differs from frozen source table")
    if locked is not None:
        ok = (not locked["record_id"].duplicated().any()
              and set(locked["record_id"]) == set(lists["locked_all_records"]["record_id"])
              and locked["omi"].isin([0, 1]).all() and locked["stemi"].isin([0, 1]).all())
        ledger.add("labels", "locked_labels coverage", "ok" if ok else "mismatch",
                   "" if ok else "record set/uniqueness/binary-domain differs from frozen locked list")
    if val is not None:
        ok = (not val["record_id"].duplicated().any()
              and set(val["record_id"]) == set(lists["validation_representative"]["record_id"]))
        ledger.add("labels", "validation_labels coverage", "ok" if ok else "mismatch")
    if masks is not None:
        need = set(lists["locked_all_records"]["record_id"]) | set(lists["validation_representative"]["record_id"])
        ok = need <= set(masks["record_id"]) and not masks["record_id"].duplicated().any()
        ledger.add("labels", "analysis_masks coverage", "ok" if ok else "mismatch")




def support_status(result):

    history = result.get("history", [])
    per_epoch = [h.get("pair_anchors", 0) for h in history]
    total = int(sum(per_epoch))
    return {"total_pair_anchors": total, "per_epoch": per_epoch,
            "empty_epochs": int(sum(1 for v in per_epoch if v == 0)),
            "structurally_unexecutable": total == 0}


def check_support(ledger, root, inventory):

    root = Path(root)
    groups = {}
    blocked = []
    for cell in inventory["cells"]:
        if cell["family"] not in ("E2", "E3") or cell["kind"] != "fit":
            continue
        path = root / "runs" / cell["cell_id"] / "result.json"
        if not path.exists():
            continue
        status = support_status(read_json(path))
        write_json(root / "runs" / cell["cell_id"] / "support_status.json", status)
        if status["structurally_unexecutable"]:
            blocked.append(cell["cell_id"])
            ledger.add("support", cell["cell_id"], "structurally_blocked",
                       "zero pair anchors across the entire prescribed execution")
        else:
            ledger.add("support", cell["cell_id"], "ok", f"{status['total_pair_anchors']} pair anchors; "
                                                         f"{status['empty_epochs']} empty epochs")
        groups.setdefault((cell["family"], cell["seed"]), {})[cell["method"]] = status["per_epoch"]
    for (family, seed), arms in groups.items():
        sequences = {json.dumps(v) for v in arms.values()}
        expected_arms = 4 if family == "E2" else 3
        if len(arms) == expected_arms:
            ledger.add("support", f"{family} seed {seed} common support",
                       "ok" if len(sequences) == 1 else "mismatch",
                       "" if len(sequences) == 1 else "pair-anchor counts differ across arms sharing common support")
    return blocked




def write_artifact_index(root, registry=None):

    from .registry import DEFAULT_REGISTRY
    root = Path(root)
    registry = Path(registry or DEFAULT_REGISTRY)
    entries = {}
    for pattern in ("freeze/analysis_freeze.json", "queue/inventory.json", "data/dataset_manifest.json",
                    "data/split_summary.json", "data/partition_records.parquet", "selection/*.json",
                    "export/predictions/*.parquet", "export/coverage/*.json", "export/labels/*",
                    "export/ENVIRONMENT.json", "freeze/checkpoints/*.pt"):
        for path in sorted(root.glob(pattern)):
            entries[str(path.relative_to(root))] = sha256_file(path)
    index = {"root_mapping": "paths relative to artifacts/public_omi", "files": entries,
             "registry": {"path": str(registry), "sha256": sha256_file(registry)}, "written_unix": time.time()}
    write_json(root / "export" / "ARTIFACT_INDEX.json", index)
    return index


def write_environment(root):
    write_json(Path(root) / "export" / "ENVIRONMENT.json",
               {"runtime": runtime_identity("mps"), "source_identity": source_identity(),
                "requirements_sha256": sha256_file(PROJECT_ROOT / "requirements-tested.txt"),
                "recreate": "python3.13 -m venv .venv && .venv/bin/pip install -r requirements-tested.txt"})


def verify(root, registry=None, project_root=PROJECT_ROOT):
    from .export import SCOPES, check_freeze, coverage, record_lists, FreezeError
    from .queue import cell_state
    from .registry import DEFAULT_REGISTRY, check as check_registry
    root = Path(root)
    registry = Path(registry or DEFAULT_REGISTRY)
    ledger = Ledger()
    inventory = _read_json(ledger, "global", root / "queue" / "inventory.json")
    if inventory is None:
        return _finish(root, ledger, [], [])
    for rel in ("data/dataset_manifest.json", "data/split_summary.json"):
        _read_json(ledger, "global", root / rel)
    lists = record_lists(root) if (root / "data" / "partition_records.parquet").exists() else None
    if lists is None:
        ledger.add("global", "data/partition_records.parquet", "missing")
    by_id = {c["cell_id"]: c for c in inventory["cells"]}
    freeze, frozen = None, {}
    if not (root / "freeze" / "analysis_freeze.json").exists():
        ledger.add("global", "freeze/analysis_freeze.json", "missing")
    else:
        try:
            freeze = check_freeze(root, project_root)
            frozen = {c["cell_id"]: c for c in freeze["cells"]}
            ledger.add("global", "freeze integrity (digest, tables, cache bytes, inference code)", "ok")
            if freeze.get("inventory_revision") != inventory["inventory_revision"]:
                ledger.add("global", "freeze inventory revision", "mismatch")
        except (FreezeError, OSError, ValueError, KeyError) as exc:
            ledger.add("global", "freeze integrity", "mismatch", repr(exc))

    methods = sorted({c["method"] for c in inventory["cells"] if c["family"] == "E1"})
    for method in methods:
        _read_json(ledger, "selection", root / "selection" / f"trial_{method}.json")
    if any(c["family"] in ("E5", "E6") for c in inventory["cells"]):
        _read_json(ledger, "selection", root / "selection" / "bstar.json")
    _read_json(ledger, "global", root / "export" / "ENVIRONMENT.json")
    rows = []
    for cell in inventory["cells"]:
        state = cell_state(root, cell, by_id)
        row = {"cell_id": cell["cell_id"], "family": cell["family"], "kind": cell["kind"], "state": state,
               "export_required": bool(cell.get("export")), "problems": []}
        if cell["kind"] == "fit" and state == "ARTIFACTS_WRITTEN":
            run = root / "runs" / cell["cell_id"]
            row["problems"] += [f"missing:{a}" for a in FIT_ARTIFACTS if not (run / a).exists()]
            result = read_json(run / "result.json")
            recipe = read_json(run / "recipe.json") if (run / "recipe.json").exists() else {}
            if recipe.get("recipe_hash") != result["recipe_hash"]:
                row["problems"].append("mismatch:recipe_hash")
            ckpt = run / result["inference_checkpoint"]["checkpoint"]
            if not ckpt.exists():
                row["problems"].append(f"missing:{result['inference_checkpoint']['checkpoint']}")
            elif sha256_file(ckpt) != result["inference_checkpoint"]["checkpoint_sha256"]:
                row["problems"].append("mismatch:checkpoint_sha256")
            else:
                try:
                    state_dict = torch.load(ckpt, map_location="cpu", weights_only=False)
                    if state_dict.get("recipe_hash") != result["recipe_hash"]:
                        row["problems"].append("mismatch:checkpoint_recipe")
                except Exception as exc:
                    row["problems"].append(f"unreadable:checkpoint:{exc!r}")
            row.update(recipe_hash=result["recipe_hash"], stop_reason=result["stop_reason"],
                       updates=result["updates"], epochs=result["epochs"], wall_seconds=result["wall_seconds"],
                       checkpoint_policy=result["inference_checkpoint"]["policy"])
            failures = run / "failures.jsonl"
            row["failed_attempts"] = sum(1 for _ in open(failures)) if failures.exists() else 0
        elif cell["kind"] == "fit" and state != "VERIFIED_ALIAS":
            row["problems"].append(f"incomplete:{state}")
        elif cell["kind"] == "alias" and state != "VERIFIED_ALIAS":
            row["problems"].append(f"incomplete_alias:{state}")
        if cell.get("export"):
            frozen_row = frozen.get(cell["cell_id"])
            pred = root / "export" / "predictions" / f"{cell['cell_id']}.parquet"
            cov = root / "export" / "coverage" / f"{cell['cell_id']}.json"
            if frozen_row is None:
                row["problems"].append("missing:freeze_entry")
            elif not pred.exists():
                row["problems"].append("missing:prediction_export")
            elif not cov.exists():
                row["problems"].append("missing:coverage_report")
            elif lists is not None:
                report = read_json(cov)
                if report.get("file_sha256") != sha256_file(pred):
                    row["problems"].append("mismatch:prediction_file_hash")
                try:
                    recomputed = coverage(pd.read_parquet(pred), lists, frozen_row, freeze["freeze_sha256"])
                    if not recomputed["complete"]:
                        row["problems"].append(f"mismatch:recomputed_coverage:{recomputed['identity_errors'][:3]}"
                                               f"{[s for s, v in recomputed['scopes'].items() if not v['ok']]}")
                except (OSError, ValueError, KeyError) as exc:
                    row["problems"].append(f"unreadable:prediction_export:{exc!r}")
        row["verified"] = not row["problems"]
        rows.append(row)
    blocked = check_support(ledger, root, inventory)
    if lists is not None:
        check_labels(ledger, root, lists)
    registry_errors = check_registry(root, registry) if registry.exists() else [f"registry missing: {registry}"]
    ledger.add("registry", str(registry), "ok" if not registry_errors else "mismatch", "; ".join(registry_errors[:5]))
    index = _read_json(ledger, "global", root / "export" / "ARTIFACT_INDEX.json")
    if index is not None:
        bad = [p for p, h in index["files"].items() if not (root / p).exists() or sha256_file(root / p) != h]
        if bad:
            ledger.add("global", "ARTIFACT_INDEX", "mismatch", f"{len(bad)} entries differ: {bad[:3]}")
        if not registry.exists() or index["registry"]["sha256"] != sha256_file(registry):
            ledger.add("global", "ARTIFACT_INDEX registry hash", "mismatch")
        required = [f"export/labels/{n}" for n in LABEL_FILES] + ["freeze/analysis_freeze.json", "queue/inventory.json"]
        absent = [r for r in required if r not in index["files"]]
        if absent:
            ledger.add("global", "ARTIFACT_INDEX coverage", "missing", absent)
    return _finish(root, ledger, rows, blocked)


def _finish(root, ledger, rows, blocked):
    matrix = pd.DataFrame(rows)
    if len(matrix):
        matrix["problems"] = matrix["problems"].map(lambda m: ";".join(m))
    out = Path(root) / "verify"
    out.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out / "completeness_matrix.csv", index=False)
    bad_global = [i for i in ledger.items if i["state"] != "ok"]
    bad_cells = [r for r in rows if not r["verified"]]
    if blocked:
        state = BLOCKED
    elif bad_global or bad_cells or not rows:
        state = INCOMPLETE
    else:
        state = READY
    summary = {"state": state, "cells": len(rows), "verified_cells": len(rows) - len(bad_cells),
               "unverified_cells": len(bad_cells), "global_problems": bad_global[:20],
               "first_unverified": [(r["cell_id"], r["problems"]) for r in bad_cells[:10]],
               "structurally_unexecutable": blocked, "checked_unix": time.time()}
    write_json(out / "global_checks.json", ledger.items)
    write_json(out / "completeness_summary.json", summary)
    return {"summary": summary, "matrix": matrix}
