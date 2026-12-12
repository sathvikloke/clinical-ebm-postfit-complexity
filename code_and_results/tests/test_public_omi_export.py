
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg_public import export as ex
from ecg_public.common import digest_json, sha256_file, write_json
from ecg_public.model import OMINet


def _synthetic_root(tmp_path):
    root = tmp_path / "root"
    data = root / "data"
    data.mkdir(parents=True)
    n = 12
    np.save(data / "waveforms_250hz.npy", np.random.default_rng(0).normal(size=(n, 12, 2500)).astype(np.float32))
    parts = pd.DataFrame({"source_row": range(n), "cache_index": range(n),
                          "patient_id": [f"P{i // 2:03d}" for i in range(n)], "record_id": [f"{i:05d}.dat" for i in range(n)],
                          "partition": ["test"] * 6 + ["val"] * 6, "is_representative": [i % 2 == 0 for i in range(n)],
                          "eligible": True})
    parts.to_parquet(data / "partition_records.parquet")
    write_json(data / "dataset_manifest.json", {"cache_sha256": {"waveforms_250hz.npy": sha256_file(data / "waveforms_250hz.npy")}})
    write_json(data / "split_summary.json", {"x": 1})
    model = OMINet(2027)
    ckpt = root / "freeze" / "checkpoints" / "CELL.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "recipe_hash": "r"}, ckpt)
    body = {"dataset_manifest_sha256": sha256_file(data / "dataset_manifest.json"),
            "split_summary_sha256": sha256_file(data / "split_summary.json"),
            "partition_records_sha256": sha256_file(data / "partition_records.parquet"),
            "cells": [{"cell_id": "CELL", "artifact_cell": "CELL", "family": "E1", "method": "C_BCE", "seed": 2027,
                       "checkpoint": "freeze/checkpoints/CELL.pt", "checkpoint_sha256": sha256_file(ckpt),
                       "recipe_hash": "r", "projector": False, "aux_head": False, "input_contract": "primary",
                       "input_contract_sha256": "x", "validation_threshold": 0.0}]}
    body["freeze_sha256"] = digest_json(body)
    write_json(root / "freeze" / "analysis_freeze.json", body)
    return root


def test_export_runs_without_any_label_file(tmp_path):
    root = _synthetic_root(tmp_path)
    assert not any((root / "data" / f).exists() for f in ex.FORBIDDEN_INPUTS)
    ex.export_all(root, device="cpu", log=lambda m: None)
    table = pd.read_parquet(root / "export" / "predictions" / "CELL.parquet")
    assert set(table["scope"]) == {"locked_all_records", "validation_representative"}
    assert not {"omi", "stemi", "OMI", "target_value"} & set(table.columns)
    report = json.loads((root / "export" / "coverage" / "CELL.json").read_text())
    assert report["complete"] and report["locked_representative_rows"] == 3


def test_export_module_has_no_metric_interface():
    source = Path(ex.__file__).read_text()
    for forbidden in ("roc_auc", "average_precision", "bootstrap", "locked_labels.parquet\")", "sensitivity("):
        assert forbidden not in source


def test_coverage_detects_missing_and_duplicate_rows(tmp_path):
    root = _synthetic_root(tmp_path)
    lists = ex.record_lists(root)
    ex.export_all(root, device="cpu", log=lambda m: None)
    table = pd.read_parquet(root / "export" / "predictions" / "CELL.parquet")
    broken = pd.concat([table.iloc[1:], table.iloc[[2]]])
    assert len(broken) == len(table)
    assert not ex.coverage(broken, lists)["complete"]


def test_freeze_tamper_rejected(tmp_path):
    root = _synthetic_root(tmp_path)
    body = json.loads((root / "freeze" / "analysis_freeze.json").read_text())
    body["cells"][0]["seed"] = 2028
    write_json(root / "freeze" / "analysis_freeze.json", body)
    try:
        ex.export_all(root, device="cpu", log=lambda m: None)
    except ex.FreezeError:
        return
    raise AssertionError("tampered freeze accepted")


def test_verify_fails_when_required_seed_missing(tmp_path):
    from ecg_public.verify import verify
    root = _synthetic_root(tmp_path)
    write_json(root / "queue" / "inventory.json", {"inventory_revision": "x", "cells": [
        {"cell_id": "E1__C_BCE__sel__s2029", "family": "E1", "kind": "fit", "method": "C_BCE", "seed": 2029,
         "depends_on": [], "export": True}]})
    result = verify(root)
    assert result["summary"]["state"] != "EXECUTION_READY_FOR_CODEX"
    assert result["summary"]["first_unverified"][0][0] == "E1__C_BCE__sel__s2029"
