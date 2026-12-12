




from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from ecg_public_analysis import __main__ as stages
from ecg_public_analysis.contrasts import definitions


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _synthetic_cells():
    methods = ["C_BCE", "C_WEIGHTED", "C_FOCAL", "C_GROUP_SAMPLER",
               "C_SUPCON_OMI", "C_SUPCON_JOINT", "C_AUX_STEMI", "C_HARD_NEG",
               "C_MATCHED_BCE", "M_FULL", "A_NEG_ONLY", "A_POS_ONLY"]
    cells = []

    def add(family, names, fraction=None):
        for method in names:
            for seed in (2027, 2028, 2029):
                suffix = "sel" if fraction is None else f"f{fraction}"
                cells.append({"family": family, "method": method, "seed": seed,
                              "cell_id": f"{family}__{method}__{suffix}__s{seed}"})

    add("E1", methods)
    add("E2", ["F00", "F10", "F01", "F11"])
    add("E3", ["REAL", "SHUF2031", "SHUF2032"])
    add("E5", ["C_BCE", "BSTAR", "M_FULL"], 25)
    add("E5", ["C_BCE", "BSTAR", "M_FULL"], 50)
    add("E6", ["BSTAR", "M_FULL"])
    assert len(cells) == 81
    return cells


@pytest.fixture
def complete_output(tmp_path, monkeypatch):

    out = tmp_path / "analysis"
    tables = out / "tables"
    tables.mkdir(parents=True)
    cells = _synthetic_cells()
    pd.DataFrame([{"population": "representative", "cell_id": c["cell_id"],
                   "metric": "pauc", "value": .65} for c in cells]).to_csv(
                       tables / "per_seed_metrics.csv", index=False)
    pd.DataFrame([
        {"population": "representative", "ci_eligible": True},
        {"population": "representative_6h", "ci_eligible": True},
        {"population": "subgroup/synthetic/sparse", "ci_eligible": False},
    ]).to_csv(tables / "populations.csv", index=False)
    rows = []
    for pop in ("representative", "representative_6h"):
        for name in ("PRIMARY_M_MINUS_BSTAR", "M_MINUS_C_BCE"):
            for metric in stages.SCORES + stages.CAPS:
                rows.append({"population": pop, "contrast_id": name,
                             "metric": metric, "estimate": .01,
                             "valid_replicates": 10000})
    present = {(r["population"], r["contrast_id"], r["metric"]) for r in rows}
    for spec in definitions(cells):
        key = ("representative", spec["contrast_id"], "pauc")
        if key not in present:
            rows.append({"population": key[0], "contrast_id": key[1],
                         "metric": key[2], "estimate": .01,
                         "valid_replicates": 10000})
    pd.DataFrame(rows).to_csv(tables / "contrasts.csv", index=False)
    derived_inputs = {"arrays/locked.npz": "synthetic-array-hash",
                      "tables/per_seed_metrics.csv": "synthetic-metric-hash"}
    bootstrap_identity = {
        "plan_digest": "synthetic-plan",
        "config_digest": stages.digest_json({}),
        "derived_inputs": derived_inputs,
        "source": {"digest": "synthetic-code"},
    }
    _write_json(out / "bootstrap/identity.json", {
        **bootstrap_identity, "digest": stages.digest_json(bootstrap_identity)})
    _write_json(out / "bootstrap/replicate_manifest.json", {
        "identity": bootstrap_identity,
        "replicates": 10000,
        "populations": [
            {"population": "representative", "status": "complete"},
            {"population": "representative_6h", "status": "complete"},
            {"population": "subgroup/synthetic/sparse", "status": "descriptive_only_sparse"},
        ],
    })
    _write_json(out / "metrics_complete.json", {"outputs": derived_inputs})
    (out / "events.jsonl").write_text(json.dumps({
        "stage": "bootstrap", "status": "completed",
        "source": {"digest": "synthetic-code"}}) + "\n")
    _write_json(out / "arrays/identity.json", {"cells": cells})
    _write_json(out / "plan/analysis_plan.json", {"digest": "synthetic-plan"})
    monkeypatch.setattr(stages, "source_identity", lambda: {"digest": "synthetic-code"})
    monkeypatch.setattr(stages, "utcnow", lambda: "2000-01-01T00:00:00+00:00")
    return out


def test_complete_synthetic_package_passes_and_writes_scoped_completion(complete_output):
    stages.verify_stage({}, complete_output)
    result = json.loads((complete_output / "numerical_completion.json").read_text())
    assert result["status"] == "NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING"
    assert result["point_cells"] == 81
    assert result["primary_replicates"] == 10000
    evidence = json.loads((complete_output / "evidence_index.json").read_text())
    assert evidence["plan_digest"] == "synthetic-plan"
    assert {r["path"] for r in evidence["tables"]} == {
        "tables/contrasts.csv", "tables/per_seed_metrics.csv", "tables/populations.csv"}


def test_primary_only_bootstrap_without_final_manifest_is_not_complete(complete_output):
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    frame[(frame.population == "representative") &
          (frame.contrast_id == "PRIMARY_M_MINUS_BSTAR") &
          (frame.metric == "pauc")].to_csv(path, index=False)
    (complete_output / "bootstrap/replicate_manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="replicate_manifest.json"):
        stages.verify_stage({}, complete_output)
    assert not (complete_output / "numerical_completion.json").exists()


def test_altered_final_manifest_identity_is_rejected(complete_output):
    path = complete_output / "bootstrap/replicate_manifest.json"
    obj = json.loads(path.read_text())
    obj["identity"]["source"]["digest"] = "different-code"
    _write_json(path, obj)
    with pytest.raises(ValueError, match="Final bootstrap manifest identity mismatch"):
        stages.verify_stage({}, complete_output)


def test_bootstrap_identity_digest_must_match_its_payload(complete_output):
    path = complete_output / "bootstrap/identity.json"
    obj = json.loads(path.read_text())
    obj["digest"] = "corrupted-digest"
    _write_json(path, obj)
    with pytest.raises(ValueError, match="Final bootstrap manifest identity mismatch"):
        stages.verify_stage({}, complete_output)


def test_verification_refuses_a_different_analysis_configuration(complete_output):
    with pytest.raises(ValueError, match="Bootstrap plan/config identity mismatch"):
        stages.verify_stage({"different_config": True}, complete_output)


def test_altered_derived_input_identity_is_rejected(complete_output):
    path = complete_output / "metrics_complete.json"
    obj = json.loads(path.read_text())
    obj["outputs"]["arrays/locked.npz"] = "different-array-hash"
    _write_json(path, obj)
    with pytest.raises(ValueError, match="Bootstrap derived-input identity mismatch"):
        stages.verify_stage({}, complete_output)


def test_running_bootstrap_event_is_not_completion_evidence(complete_output):
    (complete_output / "events.jsonl").write_text(json.dumps({
        "stage": "bootstrap", "status": "running",
        "source": {"digest": "synthetic-code"}}) + "\n")
    with pytest.raises(ValueError, match="Missing matching completed bootstrap execution"):
        stages.verify_stage({}, complete_output)


def test_completed_bootstrap_event_must_match_executed_source(complete_output):
    (complete_output / "events.jsonl").write_text(json.dumps({
        "stage": "bootstrap", "status": "completed",
        "source": {"digest": "different-code"}}) + "\n")
    with pytest.raises(ValueError, match="Missing matching completed bootstrap execution"):
        stages.verify_stage({}, complete_output)


def test_missing_manifest_population_blocks_completion(complete_output):
    path = complete_output / "bootstrap/replicate_manifest.json"
    obj = json.loads(path.read_text())
    obj["populations"] = obj["populations"][:1]
    _write_json(path, obj)
    with pytest.raises(ValueError, match="population matrix incomplete"):
        stages.verify_stage({}, complete_output)


def test_missing_eligible_population_comparison_blocks_completion(complete_output):
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    removed = ((frame.population == "representative_6h") &
               (frame.contrast_id == "M_MINUS_C_BCE") &
               (frame.metric == "cap20_ppv"))
    assert removed.sum() == 1
    frame.loc[~removed].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required secondary comparison: representative_6h"):
        stages.verify_stage({}, complete_output)
    assert not (complete_output / "numerical_completion.json").exists()


@pytest.mark.parametrize("valid", [0, 9999])
def test_defined_comparison_needs_all_10000_accepted_replicates(complete_output, valid):
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    chosen = ((frame.population == "representative_6h") &
              (frame.contrast_id == "PRIMARY_M_MINUS_BSTAR") &
              (frame.metric == "sensitivity"))
    frame.loc[chosen, "valid_replicates"] = valid
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="incomplete uncertainty: representative_6h"):
        stages.verify_stage({}, complete_output)


def test_mathematically_undefined_secondary_is_not_fabricated_to_complete(complete_output):
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    chosen = ((frame.population == "representative_6h") &
              (frame.contrast_id == "PRIMARY_M_MINUS_BSTAR") &
              (frame.metric == "cap10_ppv"))
    frame.loc[chosen, "estimate"] = np.nan
    frame.loc[chosen, "valid_replicates"] = 0
    frame.to_csv(path, index=False)
    stages.verify_stage({}, complete_output)
    assert (complete_output / "numerical_completion.json").is_file()


def test_missing_factorial_contrast_is_not_complete(complete_output):
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    frame[frame.contrast_id != "E2_INTERACTION"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incomplete contrast matrix"):
        stages.verify_stage({}, complete_output)


def test_missing_selected_export_is_not_complete(complete_output):
    path = complete_output / "tables/per_seed_metrics.csv"
    frame = pd.read_csv(path)
    frame.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incomplete point matrix"):
        stages.verify_stage({}, complete_output)


@pytest.fixture
def freeze_environment(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    root.mkdir()
    prompt = root / "synthetic_prompt.md"
    prompt.write_text("Synthetic plan fixture; no study outcomes.\n")
    out = root / "local_analysis"
    _write_json(out / "inputs/manifest.json", {"digest": "synthetic-input-identity"})
    config = {"prompt": "synthetic_prompt.md", "bootstrap": {"replicates": 10000}}
    monkeypatch.setattr(stages, "ROOT", root)
    monkeypatch.setattr(stages, "utcnow", lambda: "2000-01-01T00:00:00+00:00")
    monkeypatch.setattr(stages, "environment", lambda: {"runtime": "synthetic"})
    monkeypatch.setattr(stages, "source_identity", lambda: {"digest": "synthetic-code"})
    return config, out


def test_plan_freeze_reuses_identical_plan_without_rewriting_it(freeze_environment):
    config, out = freeze_environment
    original = stages.freeze_plan(config, out)
    path = out / "plan/analysis_plan.json"
    before = path.read_bytes()
    returned = stages.freeze_plan(deepcopy(config), out)
    assert original == returned
    assert path.read_bytes() == before
    assert original["outcomes_previously_viewed_by_this_execution"] is False


def test_existing_different_plan_is_refused_without_overwriting(freeze_environment):
    config, out = freeze_environment
    stages.freeze_plan(config, out)
    path = out / "plan/analysis_plan.json"
    before = path.read_bytes()
    changed = deepcopy(config)
    changed["bootstrap"]["replicates"] = 20000
    with pytest.raises(ValueError, match="Different plan already frozen"):
        stages.freeze_plan(changed, out)
    assert path.read_bytes() == before


def test_cannot_create_new_unseen_freeze_when_first_join_exists(freeze_environment):
    config, out = freeze_environment
    _write_json(out / "plan/first_outcome_join.json", {"at": "2000-01-01T01:00:00Z"})
    with pytest.raises(ValueError, match="Cannot declare an unseen freeze after outcome opening"):
        stages.freeze_plan(config, out)
    assert not (out / "plan/analysis_plan.json").exists()


def test_reopening_original_plan_preserves_prior_outcome_exposure_record(freeze_environment):
    config, out = freeze_environment
    original = stages.freeze_plan(config, out)
    join_path = out / "plan/first_outcome_join.json"
    _write_json(join_path, {"at": "2000-01-01T01:00:00Z", "plan_digest": original["digest"]})
    join_bytes = join_path.read_bytes()
    original_plan_bytes = (out / "plan/analysis_plan.json").read_bytes()
    assert stages.freeze_plan(config, out) == original
    assert join_path.read_bytes() == join_bytes
    assert (out / "plan/analysis_plan.json").read_bytes() == original_plan_bytes




def test_reverification_preserves_completed_interpretation_and_stage_receipts(complete_output, monkeypatch):
    stages.verify_stage({}, complete_output)
    final = {"status": "ANALYSIS_COMPLETE_PRIMARY_CLAIM_ADVERSE", "completed_at_utc": "original-time"}
    _write_json(complete_output / "completion.json", final)
    paths = [complete_output / name for name in (
        "completion.json", "numerical_completion.json", "evidence_index.json")]
    before = {p: p.read_bytes() for p in paths}
    monkeypatch.setattr(stages, "utcnow", lambda: "2099-01-01T00:00:00Z")
    stages.verify_stage({}, complete_output)
    assert all(p.read_bytes() == data for p, data in before.items())


def test_first_verification_after_interpretation_does_not_create_pending_status(complete_output):
    _write_json(complete_output / "completion.json", {
        "status": "ANALYSIS_COMPLETE_PRIMARY_CLAIM_ADVERSE"})
    stages.verify_stage({}, complete_output)
    assert json.loads((complete_output / "numerical_completion.json").read_text())["status"] == (
        "ANALYSIS_COMPLETE_PRIMARY_CLAIM_ADVERSE")


@pytest.fixture
def reusable_output(complete_output, monkeypatch, tmp_path):

    out = complete_output
    root = tmp_path / "source"
    root.mkdir()
    original = root / "original.bin"
    original.write_bytes(b"synthetic original input")
    monkeypatch.setattr(stages, "ROOT", root)
    old_source = {"digest": "synthetic-code"}
    new_source = {"digest": "synthetic-verifier-repair"}
    monkeypatch.setattr(stages, "source_identity", lambda: new_source)
    monkeypatch.setattr(stages, "numerical_source_identity", lambda: "unchanged-numerics")
    _write_json(out / "inputs/manifest.json", {
        "digest": "synthetic-inputs", "input_files": [
            {"path": "original.bin", "sha256": stages.sha256_file(original)}]})
    plan = {"digest": "synthetic-plan", "config": {}, "source": old_source,
            "input_manifest_digest": "synthetic-inputs"}
    _write_json(out / "plan/analysis_plan.json", plan)
    _write_json(out / "plan/first_outcome_join.json", {"at": "original-time"})
    (out / "arrays/locked.npz").write_bytes(b"synthetic numeric input")
    derived = {rel: stages.sha256_file(out / rel) for rel in (
        "arrays/locked.npz", "tables/per_seed_metrics.csv")}
    _write_json(out / "metrics_complete.json", {"outputs": derived})
    identity_path = out / "bootstrap/identity.json"
    identity = json.loads(identity_path.read_text())
    identity["derived_inputs"] = derived
    identity.pop("digest")
    identity["digest"] = stages.digest_json(identity)
    _write_json(identity_path, identity)
    manifest_path = out / "bootstrap/replicate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["identity"] = {k: v for k, v in identity.items() if k != "digest"}
    _write_json(manifest_path, manifest)
    stages.verify_stage({}, out)
    _write_json(out / "completion.json", {"status": "ANALYSIS_COMPLETE_PRIMARY_CLAIM_ADVERSE"})
    authorization = {
        "bootstrap_identity_digest": identity["digest"],
        "numerical_source_digest": "unchanged-numerics",
        "outputs_digest": stages.completed_bootstrap_outputs_digest(out),
    }
    _write_json(out / "plan/code_amendments/0001.json", {
        "plan_digest": plan["digest"], "previous_source": old_source,
        "new_source": new_source, "completed_bootstrap_reuse": authorization})
    return out, root


def _all_bytes(out):
    return {str(p.relative_to(out)): p.read_bytes() for p in out.rglob('*') if p.is_file()}


def test_completed_reuse_checks_and_preserves_all_saved_files(reusable_output, monkeypatch):
    out, _ = reusable_output
    before = _all_bytes(out)
    monkeypatch.setattr(stages, "load_arrays", lambda *_: pytest.fail("must not enter numerical computation"))
    assert stages.bootstrap_stage({}, out) is True
    assert _all_bytes(out) == before


def test_reuse_rejects_changed_numerical_implementation(reusable_output, monkeypatch):
    out, _ = reusable_output
    monkeypatch.setattr(stages, "numerical_source_identity", lambda: "changed-estimator")
    with pytest.raises(ValueError, match="Numerical implementation changed"):
        stages.bootstrap_stage({}, out)


def test_reuse_rejects_changed_config(reusable_output):
    out, _ = reusable_output
    with pytest.raises(ValueError, match="plan/config identity mismatch"):
        stages.bootstrap_stage({"changed": True}, out)


def test_reuse_rejects_changed_original_input(reusable_output):
    out, root = reusable_output
    (root / "original.bin").write_bytes(b"changed input")
    with pytest.raises(ValueError, match="Original input changed"):
        stages.bootstrap_stage({}, out)


@pytest.mark.parametrize("relative", ["arrays/locked.npz", "tables/contrasts.csv",
                                     "bootstrap/replicate_manifest.json"])
def test_reuse_rejects_changed_saved_numeric_outputs(reusable_output, relative):
    out, _ = reusable_output
    with (out / relative).open("ab") as f:
        f.write(b"\n ")
    with pytest.raises(ValueError, match="outputs changed"):
        stages.bootstrap_stage({}, out)


@pytest.mark.parametrize("mutation,message", [
    ("broken_chain", "Broken analysis-code amendment chain"),
    ("missing_authorization", "explicit numerical compatibility authorization"),
    ("wrong_identity", "identity differs from authorization"),
    ("wrong_source", "outside the reviewed amendment chain"),
])
def test_reuse_rejects_unreviewed_or_mismatched_provenance(reusable_output, monkeypatch, mutation, message):
    out, _ = reusable_output
    path = out / "plan/code_amendments/0001.json"
    obj = json.loads(path.read_text())
    if mutation == "broken_chain":
        obj["previous_source"] = {"digest": "unrelated"}
    elif mutation == "missing_authorization":
        obj.pop("completed_bootstrap_reuse")
    elif mutation == "wrong_identity":
        obj["completed_bootstrap_reuse"]["bootstrap_identity_digest"] = "another-bootstrap"
    elif mutation == "wrong_source":
        monkeypatch.setattr(stages, "source_identity", lambda: {"digest": "unrecorded"})
    _write_json(path, obj)
    with pytest.raises(ValueError, match=message):
        stages.bootstrap_stage({}, out)


def test_reuse_requires_matching_original_completed_execution(reusable_output):
    out, _ = reusable_output
    (out / "events.jsonl").write_text(json.dumps({
        "stage": "bootstrap", "status": "running", "source": {"digest": "synthetic-code"}}) + "\n")
    with pytest.raises(ValueError, match="Missing matching completed bootstrap execution"):
        stages.bootstrap_stage({}, out)


def test_partial_resume_still_rejects_changed_full_source(reusable_output, monkeypatch):
    out, _ = reusable_output
    (out / "bootstrap/replicate_manifest.json").unlink()
    assert stages._reuse_completed_bootstrap({}, out) is False
    monkeypatch.setattr(stages, "load_arrays", lambda *_: ({}, None, []))
    np.savez(out / "arrays/populations.npz")
    np.savez(out / "arrays/policies.npz")
    with pytest.raises(ValueError, match="Bootstrap code/input identity changed"):
        stages.bootstrap_stage({"bootstrap": {"replicates": 10000, "checkpoint_replicates": 1000}}, out)


def test_numerical_fingerprint_ignores_verifier_but_detects_estimator_changes(tmp_path, monkeypatch):
    package = tmp_path / "src/ecg_public_analysis"
    package.mkdir(parents=True)
    path = package / "__main__.py"
    original = "import numpy as np\n\ndef bootstrap_stage(c, o):\n    return .7\n\ndef verify_stage(c, o):\n    return True\n"
    path.write_text(original)
    metric_file = package / "metrics.py"
    metric_file.write_text("def metric(x): return x\n")
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    initial = stages.numerical_source_identity()
    path.write_text(original.replace("return True", "return False"))
    assert stages.numerical_source_identity() == initial
    path.write_text(original.replace("return .7", "return .8"))
    assert stages.numerical_source_identity() != initial
    path.write_text(original)
    metric_file.write_text("def metric(x): return x + 1\n")
    assert stages.numerical_source_identity() != initial


def test_reuse_event_does_not_replace_original_bootstrap_execution(reusable_output):
    out, _ = reusable_output
    with (out / "events.jsonl").open("a") as f:
        f.write(json.dumps({"stage": "bootstrap", "status": "reused",
                            "source": {"digest": "synthetic-verifier-repair"}}) + "\n")
    before = _all_bytes(out)
    assert stages.bootstrap_stage({}, out) is True
    stages.verify_stage({}, out)
    assert _all_bytes(out) == before


def test_reverification_rejects_changed_contrast_values_with_intact_matrix(complete_output):
    stages.verify_stage({}, complete_output)
    path = complete_output / "tables/contrasts.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "estimate"] += .01
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Historical evidence table integrity mismatch: tables/contrasts.csv"):
        stages.verify_stage({}, complete_output)


def test_reverification_rejects_historical_index_from_another_plan(complete_output):
    stages.verify_stage({}, complete_output)
    path = complete_output / "evidence_index.json"
    obj = json.loads(path.read_text())
    obj["plan_digest"] = "another-plan"
    _write_json(path, obj)
    with pytest.raises(ValueError, match="Historical evidence index plan mismatch"):
        stages.verify_stage({}, complete_output)


def test_reverification_allows_separately_identified_additional_tables(complete_output):
    stages.verify_stage({}, complete_output)
    index = complete_output / "evidence_index.json"
    before = index.read_bytes()
    (complete_output / "tables/new_supplement.csv").write_text("status\nsynthetic supplemental table\n")
    stages.verify_stage({}, complete_output)
    assert index.read_bytes() == before
