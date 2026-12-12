
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ecg_public import export as ex
from ecg_public.common import PROJECT_ROOT, sha256_file, write_json
from ecg_public.model import OMINet
from ecg_public.verify import BLOCKED, INCOMPLETE, READY, verify

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from public_omi_finalize import finalize  # noqa: E402

E1 = "E1__C_BCE__sel__s2028"
E3 = [f"E3__{a}__s2027" for a in ("REAL", "SHUF2031", "SHUF2032")]
BSTAR = lambda root: {"bstar": "C_BCE"}  # noqa: E731


def _cell_run(root, cell, seed, pair, val_ids, history):
    run = root / "runs" / cell
    run.mkdir(parents=True)
    model = OMINet(seed, projector=pair)
    recipe_hash = f"recipe-{cell}"
    torch.save({"model": model.state_dict(), "recipe_hash": recipe_hash}, run / "selected.pt")
    torch.save({"recipe_hash": recipe_hash, "completed": True}, run / "last.pt")
    write_json(run / "recipe.json", {"recipe_hash": recipe_hash, "training_source_sha256": "t",
                                     "full_source_identity": {"git_revision": "abc"},
                                     "spec": {"seed": seed, "input_contract": "primary", "method": cell.split("__")[1],
                                              "method_cfg": {"pair": {"positive": "p", "negative": "n"} if pair else None}}})
    write_json(run / "result.json", {"status": "completed", "recipe_hash": recipe_hash, "stop_reason": "x",
                                     "epochs": len(history), "updates": 10, "wall_seconds": 1.0, "device": "cpu",
                                     "history": [{"pair_anchors": h} for h in history],
                                     "inference_checkpoint": {"policy": "best_validation_checkpoint",
                                                              "checkpoint": "selected.pt", "val_ap": 0.1, "val_bce": 0.2,
                                                              "updates": 10,
                                                              "checkpoint_sha256": sha256_file(run / "selected.pt")}})
    (run / "events.jsonl").write_text(json.dumps({"event": "start", "time": 1.0}) + "\n"
                                      + json.dumps({"event": "completed", "time": 2.0}) + "\n")
    pd.DataFrame({"record_id": val_ids, "logit": np.linspace(-1, 1, len(val_ids))}).to_parquet(run / "val_logits_selected.parquet")


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "root"
    data = root / "data"
    data.mkdir(parents=True)
    n = 16
    np.save(data / "waveforms_250hz.npy", np.random.default_rng(0).normal(size=(n, 12, 2500)).astype(np.float32))
    ids = [f"{i:05d}.dat" for i in range(n)]
    parts = pd.DataFrame({"source_row": range(n), "cache_index": range(n), "patient_id": [f"P{i // 2:03d}" for i in range(n)],
                          "record_id": ids, "eligible": True, "exclusion_reason": "",
                          "component_id": [f"P{i // 2:03d}" for i in range(n)],
                          "partition": ["test"] * 8 + ["val"] * 8, "is_representative": [i % 2 == 0 for i in range(n)],
                          "rep_digest": "d"})
    parts.to_parquet(data / "partition_records.parquet")
    val = parts[(parts.partition == "val") & parts.is_representative].copy()
    val["omi"] = [0, 1, 0, 0]
    val["stemi"] = [0, 1, 0, 1]
    val.to_parquet(data / "training_control.parquet")
    locked = parts[parts.partition == "test"].copy()
    locked["dataset_id"] = "acs"
    for col, val_ in (("omi", 0), ("stemi", 0), ("OMI", "0"), ("STEMI", "0"), ("Time_Interval", "60"), ("age", "60"),
                      ("gender", "1"), ("Paced", "0"), ("VF_VT", "0"), ("Prior_PCI", "0")):
        locked[col] = val_
    locked.to_parquet(data / "locked_labels.parquet")
    masks = parts[["source_row", "patient_id", "record_id", "partition", "is_representative"]].copy()
    masks["time_interval_min"] = 60.0
    masks["window_full"] = masks["window_le_1440min"] = masks["window_le_360min"] = True
    masks.to_parquet(data / "analysis_masks.parquet")
    write_json(data / "dataset_manifest.json", {"cache_sha256": {"waveforms_250hz.npy": sha256_file(data / "waveforms_250hz.npy")}})
    write_json(data / "split_summary.json", {"split": "synthetic"})
    cells = [{"cell_id": E1, "family": "E1", "kind": "fit", "method": "C_BCE", "seed": 2028, "depends_on": [], "export": True}]
    cells += [{"cell_id": c, "family": "E3", "kind": "fit", "method": c.split("__")[1], "seed": 2027, "depends_on": [],
               "export": True} for c in E3]
    write_json(root / "queue" / "inventory.json", {"inventory_revision": "rev1", "recipe_sha256": "cfg", "cells": cells})
    val_ids = val["record_id"].tolist()
    _cell_run(root, E1, 2028, False, val_ids, [0, 0])
    for c in E3:
        _cell_run(root, c, 2027, True, val_ids, [5, 0, 7])
    write_json(root / "selection" / "trial_C_BCE.json", {"method": "C_BCE", "selected_trial": "t0"})
    registry = tmp_path / "REGISTRY.csv"
    with open(PROJECT_ROOT / "experiments" / "REGISTRY.csv", newline="") as handle:
        reader = csv.DictReader(handle)
        fields, first = reader.fieldnames, next(reader)
    with open(registry, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(first)
    return root, registry


def _final(root, registry):
    return finalize(root, device="cpu", registry=registry, bstar_provider=BSTAR, wait=False)


def test_1_valid_package_passes_and_preserves_history(package):
    root, registry = package
    assert _final(root, registry) == 0
    assert json.loads((root / "verify" / "completeness_summary.json").read_text())["state"] == READY
    rows = list(csv.DictReader(open(registry)))
    assert sum(r["cohort"] != "acs_omi_public_v1" for r in rows) == 1 and len(rows) == 5


@pytest.mark.parametrize("victim", ["export/labels/locked_labels.parquet", "export/labels/DATA_DICTIONARY.json",
                                    "export/labels/validation_labels.parquet", "export/ENVIRONMENT.json",
                                    "selection/trial_C_BCE.json"])
def test_2_missing_required_package_item_fails(package, victim):
    root, registry = package
    assert _final(root, registry) == 0
    (root / victim).unlink()
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE


def test_3a_cache_bytes_change_rejected_before_export(package):
    root, registry = package
    assert _final(root, registry) == 0
    arr = np.load(root / "data" / "waveforms_250hz.npy")
    arr[0, 0, 0] += 1.0
    np.save(root / "data" / "waveforms_250hz.npy", arr)
    with pytest.raises(ex.FreezeError, match="cache bytes"):
        ex.export_all(root, device="cpu", log=lambda m: None)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE


def test_3b_inference_code_change_rejected(package, tmp_path):
    root, registry = package
    assert _final(root, registry) == 0
    fake = tmp_path / "project"
    for rel in ex.INFERENCE_FILES:
        (fake / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / rel, fake / rel)
    with open(fake / "src/ecg_public/model.py", "a") as handle:
        handle.write("\n# changed\n")
    with pytest.raises(ex.FreezeError, match="inference code"):
        ex.check_freeze(root, project_root=fake)


def test_3c_frozen_checkpoint_change_rejected(package):
    root, registry = package
    assert _final(root, registry) == 0
    ckpt = root / "freeze" / "checkpoints" / f"{E1}.pt"
    state = torch.load(ckpt, weights_only=False)
    state["recipe_hash"] = "other"
    torch.save(state, ckpt)
    for p in (root / "export" / "predictions").glob("*.parquet"):
        p.unlink()
    with pytest.raises(ex.FreezeError, match="frozen checkpoint changed"):
        ex.export_all(root, device="cpu", log=lambda m: None)


def test_4_stale_or_wrong_coverage_cannot_pass(package):
    root, registry = package
    assert _final(root, registry) == 0
    pred = root / "export" / "predictions" / f"{E1}.parquet"
    cov = root / "export" / "coverage" / f"{E1}.json"
    table = pd.read_parquet(pred)

    wrong = pd.read_parquet(root / "export" / "predictions" / f"{E3[0]}.parquet")
    wrong.to_parquet(pred)
    report = json.loads(cov.read_text())
    report["file_sha256"] = sha256_file(pred)
    write_json(cov, report)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE

    broken = pd.concat([table.iloc[1:], table.iloc[[2]]])
    assert len(broken) == len(table)
    broken.to_parquet(pred)
    report["file_sha256"] = sha256_file(pred)
    write_json(cov, report)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE

    extra = table.copy()
    extra.loc[0, "record_key"] = "99999.dat"
    extra.to_parquet(pred)
    report["file_sha256"] = sha256_file(pred)
    write_json(cov, report)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE


def test_5_registry_failure_blocks_success(package, tmp_path):
    root, registry = package
    missing = tmp_path / "absent" / "REGISTRY.csv"
    assert finalize(root, device="cpu", registry=missing, bstar_provider=BSTAR, wait=False) == 4
    assert json.loads((root / "verify" / "completeness_summary.json").read_text())["state"] == INCOMPLETE
    assert _final(root, registry) == 0
    text = registry.read_text().replace("completed", "planned")
    registry.write_text(text)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE


def test_6_empty_e3_support_is_a_hard_block(package):
    root, registry = package
    for c in E3:
        path = root / "runs" / c / "result.json"
        result = json.loads(path.read_text())
        result["history"] = [{"pair_anchors": 0} for _ in result["history"]]
        write_json(path, result)
    assert _final(root, registry) == 2
    summary = json.loads((root / "verify" / "completeness_summary.json").read_text())
    assert summary["state"] == BLOCKED and set(summary["structurally_unexecutable"]) == set(E3)


def test_6b_partially_empty_epochs_are_fine_but_arm_disagreement_fails(package):
    root, registry = package
    assert _final(root, registry) == 0
    path = root / "runs" / E3[1] / "result.json"
    result = json.loads(path.read_text())
    result["history"][0]["pair_anchors"] = 4
    write_json(path, result)
    assert verify(root, registry)["summary"]["state"] == INCOMPLETE


def test_7_interrupted_finalization_resumes_without_overwriting_valid_exports(package):
    root, registry = package
    assert _final(root, registry) == 0
    valid = root / "export" / "predictions" / f"{E3[2]}.parquet"
    valid_hash = sha256_file(valid)
    (root / "export" / "predictions" / f"{E3[0]}.parquet").unlink()
    bad = root / "export" / "predictions" / f"{E3[1]}.parquet"
    pd.read_parquet(bad).iloc[:-1].to_parquet(bad)
    assert _final(root, registry) == 0
    assert sha256_file(valid) == valid_hash
    superseded = list((root / "export" / "superseded").rglob(f"{E3[1]}.parquet"))
    assert len(superseded) == 1
    events = [json.loads(l) for l in (root / "export" / "export_events.jsonl").read_text().splitlines()]
    assert any(e.get("skipped") and e["cell"] == E3[2] for e in events)
    assert len(list((root / "export" / "predictions").glob("*.parquet"))) == 4


def test_registry_written_with_lf_so_checkout_keeps_verified_hash(package):

    root, registry = package
    assert _final(root, registry) == 0
    data = registry.read_bytes()
    assert b"\r\n" not in data
    registry.write_bytes(data.replace(b"\r\n", b"\n"))
    assert verify(root, registry)["summary"]["state"] == READY
