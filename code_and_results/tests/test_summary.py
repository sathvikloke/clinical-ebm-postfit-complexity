
import copy
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("summarize_public_runs",
    Path(__file__).resolve().parents[1] / "scripts/summarize_public_runs.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_registry_merge_preserves_unrelated_and_failed_attempts():
    existing = [{"run_id": "failed-attempt", "status": "failed", "exit_code": "1"},
                {"run_id": "future-family", "status": "completed", "notes": "preserve"},
                {"run_id": "known", "status": "completed", "notes": "old", "parent_attempt": "preserve-lineage"}]
    generated = [{"run_id": "known", "status": "completed", "notes": "new"},
                 {"run_id": "new", "status": "completed"}]
    original = copy.deepcopy(existing)
    merged = summary.merge_registry_rows(existing, generated)
    assert merged[:2] == existing[:2]
    assert len(merged) == 4
    assert existing == original
    assert next(r for r in merged if r["run_id"] == "known")["notes"] == "new"
    assert next(r for r in merged if r["run_id"] == "known")["parent_attempt"] == "preserve-lineage"
    with pytest.raises(ValueError, match="status"):
        summary.merge_registry_rows(existing, [{"run_id": "failed-attempt", "status": "completed"}])


def test_unrecorded_logistic_revision_is_not_invented():
    value = summary.logistic_provenance({"script_sha256": "recorded-script-hash"},
                                       {"git_commit": "dad4f26"})
    assert value["git_commit"] == ""
    assert "recorded-script-hash" in value["notes"]
    assert "not_recorded" in value["notes"]
    assert "legacy_exporter_git_commit=dad4f26" in value["notes"]
    recorded = summary.logistic_provenance({"script_sha256": "hash", "execution_environment": {
        "git_revision": "actual-head", "git_dirty": True}})
    assert recorded["git_commit"] == "actual-head"
    assert "run_git_dirty=True" in recorded["notes"]


def test_registry_export_preserves_failed_history_and_is_idempotent(tmp_path, monkeypatch):
    root = tmp_path
    folder = root / "artifacts/public_vhd/logistic_diagnostic_v1"
    (folder / "fold_0").mkdir(parents=True)
    (folder / "protocol.json").write_text(json.dumps({"script_sha256": "saved-hash"}))
    (folder / "fold_0/candidates.json").write_text(json.dumps({"trials": [{"converged_below_cap": True}]}))
    (root / "artifacts/public_vhd/features_v1.npz").write_bytes(b"synthetic")
    split = root / "artifacts/public_vhd/pilot_v1/fold_0/split_bundle.npz"
    split.parent.mkdir(parents=True); split.write_bytes(b"synthetic-split")
    registry = root / "experiments/REGISTRY.csv"
    registry.parent.mkdir(parents=True)
    columns = ["run_id", "task_id", "status", "started_utc", "finished_utc", "git_commit",
               "config_sha256", "dataset_manifest_sha256", "split_manifest_sha256", "checkpoint_sha256",
               "seed", "model", "cohort", "artifact_uri", "exit_code", "notes"]
    with registry.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow({"run_id": "failed-attempt", "status": "failed", "exit_code": 1})
        writer.writerow({"run_id": "another-family", "status": "completed", "notes": "retain"})
    original = registry.read_bytes()
    monkeypatch.setattr(summary, "ROOT", root)
    monkeypatch.setattr(summary, "OUT", root / "experiments/results")
    assert summary.registry() == 3
    rows = list(csv.DictReader(registry.open()))
    assert rows[0]["status"] == "failed" and rows[0]["exit_code"] == "1"
    assert rows[1]["notes"] == "retain"
    assert rows[2]["git_commit"] == ""
    archives = list((root / "experiments/results/history").glob("REGISTRY.*.csv"))
    assert len(archives) == 1 and archives[0].read_bytes() == original
    before = registry.read_bytes()
    assert summary.registry() == 3
    assert registry.read_bytes() == before


def test_historical_site_correction_is_additive_and_idempotent(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts/public_vhd/logistic_diagnostic_v1"
    output = tmp_path / "experiments/results"
    folder.mkdir(parents=True); output.mkdir(parents=True)
    y = np.array([1, 1, 0, 0, 0, 1, 1, 0, 0, 0])
    scores = np.linspace(.9, 0, 10)
    ids = np.array([f"synthetic-{i}" for i in range(10)])
    sites = np.repeat(["a", "b"], 5)
    original = {"pooled_oof": {"primary_sensitivity": .5}, "within_site": {
        s: {"N": 5, "n_positive": 2, "selected_count": 1,
            "selected_positive": 1, "primary_sensitivity": .5, "auroc": 1} for s in ("a", "b")}}
    for path in (folder / "aggregate_results.json", output / "logistic_diagnostic_v1.json"):
        path.write_text(json.dumps(original))
    np.savez_compressed(folder / "oof_predictions.npz", y=y, scores=scores, ids=ids, site=sites)
    original_raw = (folder / "aggregate_results.json").read_bytes()
    original_export = (output / "logistic_diagnostic_v1.json").read_bytes()
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    monkeypatch.setattr(summary, "OUT", output)
    corrected = summary.export_logistic_diagnostic()
    assert corrected["pooled_oof"] == original["pooled_oof"]
    assert corrected["within_site"]["a"]["primary_sensitivity"] == 1
    assert corrected["within_site"]["b"]["selected_count"] == 0
    assert (folder / "aggregate_results.json").read_bytes() == original_raw
    record = json.loads((output / "logistic_diagnostic_v1_correction_20261113.json").read_text())
    assert (tmp_path / record["previous_export_archive"]).read_bytes() == original_export
    assert record["original_raw_sha256"] == summary.sha(folder / "aggregate_results.json")
    assert record["corrected_export_sha256"] == summary.sha(output / "logistic_diagnostic_v1.json")
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    summary.export_logistic_diagnostic()
    assert before == {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
