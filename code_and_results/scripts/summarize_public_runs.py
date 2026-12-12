




from __future__ import annotations

import csv
import copy
import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from ecg_as.metrics import evaluate_site_predictions


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def timestamp(path, start=False):
    stat = path.stat()
    value = getattr(stat, "st_birthtime", stat.st_mtime) if start else stat.st_mtime
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def merge_registry_rows(existing, generated):

    for rows in (existing, generated):
        if any(not r.get("run_id") for r in rows) or len({r["run_id"] for r in rows}) != len(rows):
            raise ValueError("Registry contains missing or duplicate run IDs")
    replacements = {r["run_id"]: r for r in generated}
    merged = []
    for row in existing:
        replacement = replacements.pop(row["run_id"], None)
        if replacement is not None and row["status"] != replacement["status"]:
            raise ValueError("Recorded attempt status conflicts with reconstructed run; preserve a distinct attempt ID")
        merged.append(copy.deepcopy({**row, **replacement} if replacement is not None else row))
    merged.extend(copy.deepcopy(list(replacements.values())))
    return merged


def logistic_provenance(protocol, previous=None):
    runtime = protocol.get("execution_environment", {})
    revision = runtime.get("git_revision") or ""
    notes = f"script_sha256={protocol['script_sha256']}; execution_git_revision={revision or 'not_recorded'}"
    if revision:
        notes += f"; run_git_dirty={runtime.get('git_dirty', 'not_recorded')}"
    elif previous:
        legacy = previous.get("git_commit")
        if not legacy:
            match = re.search(r"legacy_exporter_git_commit=([^; ]+)", previous.get("notes", ""))
            legacy = match.group(1) if match else None
        if legacy:
            notes += f"; legacy_exporter_git_commit={legacy}; legacy_revision_unverified=True"
    return {"git_commit": revision, "notes": notes}


def export_logistic_diagnostic():

    folder = ROOT / "artifacts/public_vhd/logistic_diagnostic_v1"
    source_path, prediction_path = folder / "aggregate_results.json", folder / "oof_predictions.npz"
    destination = OUT / "logistic_diagnostic_v1.json"
    original = read(source_path)
    with np.load(prediction_path, allow_pickle=False) as saved:
        groups = evaluate_site_predictions(saved["y"], saved["scores"], saved["ids"], saved["site"])
    corrected = copy.deepcopy(original)
    corrected["within_site"] = groups
    corrected["evaluation_correction"] = {
        "correction_id": "global_site_referrals_2026_11_13",
        "source_aggregate_sha256": sha(source_path), "source_predictions_sha256": sha(prediction_path),
        "scope": "Site capture reuses the pooled top-K selection; within-site discrimination is unchanged",
        "retraining_performed": False, "pooled_results_changed": False,
    }
    changes = {site: {key: {"before": original["within_site"][site][key], "after": groups[site][key]}
                     for key in ("selected_count", "selected_positive", "primary_sensitivity")
                     if original["within_site"][site][key] != groups[site][key]} for site in groups}
    archive = OUT / "history/logistic_diagnostic_v1.before_20261113.json"
    record_path = OUT / "logistic_diagnostic_v1_correction_20261113.json"
    if record_path.exists():
        record = read(record_path)
        expected = hashlib.sha256((json.dumps(corrected, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        if (record["original_raw_sha256"] != sha(source_path)
                or record["source_predictions_sha256"] != sha(prediction_path)
                or record["corrected_export_sha256"] != expected
                or record["previous_export_sha256"] != sha(archive)):
            raise ValueError("Historical correction sources changed; record a separate correction")
        if not destination.exists() or sha(destination) != expected:
            write(destination, corrected)
        return corrected
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        archive.write_bytes(destination.read_bytes() if destination.exists() else source_path.read_bytes())
    write(destination, corrected)
    write(record_path, {
        "correction_id": "global_site_referrals_2026_11_13", "date": "2026-11-13",
        "original_raw_sha256": sha(source_path), "previous_export_sha256": sha(archive),
        "previous_export_archive": str(archive.relative_to(ROOT)),
        "source_predictions_sha256": sha(prediction_path), "corrected_export_sha256": sha(destination),
        "exporter_sha256": sha(Path(__file__)), "changed_fields": changes,
        "raw_artifacts_modified": False, "retraining_performed": False, "pooled_results_changed": False,
        "description": "Replaced site-local referral allocations with capture under the original pooled top-K policy."
    })
    return corrected


def summarize_pilot(name):
    path = ROOT / "artifacts/public_vhd" / name
    raw = read(path / "aggregate_results.json")
    recipe = read(path / "pilot_recipe.json")
    fits = sorted(path.glob("fold_*/fits/*/*/result.json"))
    if len(fits) != 240 or any(not read(p)["completed"] for p in fits):
        raise ValueError(f"Expected 240 complete fits for {name}")
    cap = recipe["study"]["optimization"]["max_epochs"]
    summary = {"run_id": name, "status": raw["status"], "evidence_level": raw["evidence_level"],
        "actual_dataset": "VHD100 v1.0", "actual_inputs": "48 fixed lead-I ECG features; no pretrained encoder",
        "main_12_lead_study_validated": False, "clinical_contribution_established": False,
        "N": raw["N"], "n_positive": raw["n_positive"], "n_independent_datasets": 1,
        "n_outer_folds": 5, "n_core_seeds": 3, "n_candidate_fits": len(fits),
        "max_epochs": cap, "early_stopping_patience": recipe["study"]["optimization"]["early_stopping_patience"],
        "prior_outcomes_seen": bool(recipe["study"].get("pilot_amendment", {}).get("prior_results_seen", False)),
        "aggregate_artifact_sha256": sha(path / "aggregate_results.json"),
        "recipe_sha256": sha(path / "pilot_recipe.json"), "source_code_sha256": recipe["source_code_sha256"],
        "fits_reaching_epoch_cap": sum(read(p)["epochs_run"] == cap for p in fits),
        "summed_fit_elapsed_seconds": sum(read(p)["elapsed_seconds"] for p in fits),
        "methods": {}, "comparison": raw["proposed_minus_selected_baseline"],
        "site_only": {k: raw["site_only_control"][k] for k in ("N", "n_positive", "selected_count", "primary_sensitivity", "auroc")},
        "fold_selected_comparators": [f["selected_comparator"] for f in raw["outer_folds"]],
        "within_sites": raw["within_sites"],
        "limitations": raw["limitations"] + ["B3 full-batch sampling retains every training patient; it is not an effective resampling comparison here",
            "Main-study secondary10%/30% policies and subgroup uncertainty are not implemented in this exploratory report"]}
    for method, values in raw["methods"].items():
        summary["methods"][method] = {"mean_sensitivity": values["mean_sensitivity"],
            "mean_auroc": values["mean_auroc"], "mean_auprc": values["mean_auprc"],
            "seed_sensitivity": [x["primary_sensitivity"] for x in values["per_seed"]],
            "seed_subgroups": [x["subgroups"] for x in values["per_seed"]]}
    write(OUT / f"{name}.json", summary)
    return summary


def registry():
    path = ROOT / "experiments/REGISTRY.csv"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        columns, existing = reader.fieldnames, list(reader)
    prior = {row["run_id"]: row for row in existing}
    rows = []
    bundle_hash = sha(ROOT / "artifacts/public_vhd/features_v1.npz")
    for group in ("pilot_v1", "pilot_convergence_v1"):
        folder = ROOT / "artifacts/public_vhd" / group
        for result_path in sorted(folder.glob("fold_*/fits/*/*/result.json")):
            run = result_path.parent
            result, recipe = read(result_path), read(run / "recipe.json")
            fold = run.parents[2]
            env = read(fold / "fits/environment.json")
            checkpoint_hash = sha(run / "checkpoint.pt")
            if result["checkpoint_sha256"] != checkpoint_hash:
                raise ValueError("Checkpoint changed since result generation")
            rows.append(dict(run_id=f"{group}__{fold.name}__{run.parent.name}__{run.name}",
                task_id="P04-P05-public", status="completed", started_utc=timestamp(run / "recipe.json", True),
                finished_utc=timestamp(result_path), git_commit=env["git_revision"],
                config_sha256=result["recipe_sha256"], dataset_manifest_sha256=bundle_hash,
                split_manifest_sha256=sha(fold / "split_bundle.npz"), checkpoint_sha256=checkpoint_hash,
                seed=result["seed"], model=result["method"], cohort="vhd100_exploratory",
                artifact_uri=str(run.relative_to(ROOT)), exit_code=0,
                notes=f"file timestamps; run_git_dirty={env['git_dirty']}; source_sha256={recipe['source_sha256']}; best_epoch={result['best_epoch']}; epochs={result['epochs_run']}"))
    folder = ROOT / "artifacts/public_vhd/logistic_diagnostic_v1"
    protocol = read(folder / "protocol.json")
    for fold in sorted(folder.glob("fold_*")):
        candidates = read(fold / "candidates.json")["trials"]
        for i, trial in enumerate(candidates):
            run_id = f"logistic_diagnostic_v1__{fold.name}__trial_{i}"
            provenance = logistic_provenance(protocol, prior.get(run_id))
            rows.append(dict(run_id=run_id, task_id="P04-public-diagnostic",
                status="completed", started_utc=timestamp(folder / "protocol.json", True),
                finished_utc=timestamp(fold / "candidates.json"), git_commit=provenance["git_commit"],
                config_sha256=sha(folder / "protocol.json"), dataset_manifest_sha256=bundle_hash,
                split_manifest_sha256=sha(ROOT / "artifacts/public_vhd/pilot_v1" / fold.name / "split_bundle.npz"),
                checkpoint_sha256="", seed=2027, model="logistic_lbfgs", cohort="vhd100_postpilot_diagnostic",
                artifact_uri=str(fold.relative_to(ROOT)), exit_code=0,
                notes=f"file timestamps; {provenance['notes']}; candidate_index={i}; converged_below_cap={trial['converged_below_cap']}; selected models only retained"))

    smoke = ROOT / "artifacts/smoke/eight-methods"
    for result_path in sorted(smoke.glob("*/tune_*/result.json")):
        result = read(result_path)
        run = result_path.parent
        recipe = read(run / "recipe.json")
        env = read(smoke / "environment.json")
        rows.append(dict(run_id=f"synthetic_smoke__{run.parent.name}", task_id="P02", status="completed",
            started_utc=timestamp(run / "recipe.json", True), finished_utc=timestamp(result_path),
            git_commit=env["git_revision"], config_sha256=result["recipe_sha256"],
            dataset_manifest_sha256=sha(ROOT / "artifacts/smoke/features.npz"),
            split_manifest_sha256=sha(ROOT / "artifacts/smoke/features.npz"),
            checkpoint_sha256=sha(run / "checkpoint.pt"), seed=result["seed"], model=result["method"],
            cohort="synthetic_engineering_only", artifact_uri=str(run.relative_to(ROOT)), exit_code=0,
            notes=f"not clinical evidence; file timestamps; source_sha256={recipe.get('source_sha256', env.get('source_sha256', 'not_recorded'))}"))
    rows = merge_registry_rows(existing, rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    replacement = stream.getvalue().encode()
    if replacement != path.read_bytes():

        archive = OUT / "history" / f"REGISTRY.{sha(path)}.csv"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            archive.write_bytes(path.read_bytes())
        temporary = path.with_suffix(".csv.tmp")
        temporary.write_bytes(replacement)
        os.replace(temporary, path)
    return len(rows)


def main():
    first = summarize_pilot("pilot_v1")
    second = summarize_pilot("pilot_convergence_v1")
    diagnostic = export_logistic_diagnostic()
    count = registry()
    table = []
    for method in first["methods"]:
        a, b = first["methods"][method], second["methods"][method]
        table.append(f"| {method} | {100*a['mean_sensitivity']:.2f}% | {100*b['mean_sensitivity']:.2f}% | {b['mean_auroc']:.4f} |")
    a, b = first["comparison"], second["comparison"]
    report = f'''# Preliminary public-data results — 2026-11-11

**Audit update, 2026-11-13:** the [implementation audit](audit/2026-11-13/REPORT.md) repaired code defects and reproduced the primary results below. The logistic diagnostic's site-specific capture export was corrected to use global referrals; the prior export and hash lineage are preserved. No clinical model was refitted for this audit.

**The proposed contribution is not established.** Real public-data experiments completed; neither the initial neural run nor the longer-budget follow-up improved the prespecified primary capture metric over its validation-selected comparator. These experiments do not disprove the larger12-lead hypothesis.

## What was actually run

VHD100v1.0:100independent patients,39AS-positive/61negative,99with usable EF+both-wall conditioning. The input is48fixed lead-I ECG features, not EchoNext Mini embeddings. All source downloads passed published checksums. US30/30are AS-positive; China9/70are positive. This makes site confounding a major limitation. See [data implementation](PUBLIC_DATA_IMPLEMENTATION.md).

Five patient-disjoint outer folds, each60train/20inner-validation/20outer-test. Eight methods, four validation-selected trials each, and three fitted seeds:240candidate fits per neural attempt. The same patients, features and folds were used for both attempts. The second attempt was a documented exploratory optimization follow-up after the initial outcomes were seen. A further20converged logistic fits form a separate diagnostic. There are **one dataset and500real-data model fits**, not500independent validations. Eight synthetic smoke fits are engineering checks; the registry contains{count}rows in total.

## Primary evidence

At20%simulated referral capacity, pooled out-of-fold sensitivity is averaged across the three fitted seeds:

| Attempt | Proposed M | Validation-selected comparator | Difference | Conditional95%bootstrap interval |
|---|---:|---:|---:|---:|
| Initial30-epoch cap | {100*a['mean_sensitivity_a']:.2f}% | {100*a['mean_sensitivity_b']:.2f}% | {100*a['observed_delta']:+.2f}points | [{100*a['ci_lower']:+.2f}, {100*a['ci_upper']:+.2f}]points |
| Exploratory300-epoch cap | {100*b['mean_sensitivity_a']:.2f}% | {100*b['mean_sensitivity_b']:.2f}% | {100*b['observed_delta']:+.2f}points | [{100*b['ci_lower']:+.2f}, {100*b['ci_upper']:+.2f}]points |

Both intervals use2,000paired patient resamples and condition on fitted predictions. They omit fold-training/model-selection uncertainty. The follow-up reuses inspected outer patients, so its interval is descriptive, not confirmatory.

| Method | Initial sensitivity | Follow-up sensitivity | Follow-up AUROC |
|---|---:|---:|---:|
''' + "\n".join(table) + f'''

The site-only diagnostic achieves51.28%sensitivity and0.8728AUROC. It is a confounding control, not a proposed clinical screening model. The converged logistic diagnostic captures10/39positives(25.64%)with AUROC0.5906; China-only AUROC is0.3989among just9positives. Improved pooled discrimination is not evidence of a site-independent AS signal. See [optimization diagnostic](PUBLIC_OPTIMIZATION_DIAGNOSTIC.md).

## Limits that govern interpretation

- The initial recipe allowed only30updates per fit here. {first['fits_reaching_epoch_cap']}of240fits reached that cap. The longer-budget attempt allowed300updates; {second['fits_reaching_epoch_cap']}of240reached its cap. Longer training is not itself a convergence proof. The separate convex diagnostic converged numerically.
- B3's batch includes the entire60-person training pool; its matching changes order, not the supervised sampling distribution. These runs cannot establish an advantage over substantive matched resampling.
- Inner validation has only20people and exactly8AS-positive per fold, so model selection is coarse. Outer-test folds have7–8positives. Pooled ranking mixes fitted score scales across folds.
- This is reduced-lead fixed-feature research, not the planned12-lead backbone. Severe-AS labels are unavailable. Main-study10%/30%analyses, subgroup uncertainty and automatic low-EF tradeoff flags are not implemented in this exploratory report.
- Five folds are one cohort. No independent external AS validation, clinical outcome improvement or deployment benefit has been demonstrated.

## Decision

Keep the implementation and all outcomes. Do not write a positive-result paper from this evidence or select a favorable seed/secondary metric. Do not expand this inspected cohort into an unbounded search for a win. Further public work should be justified by a new data or method feasibility finding. Larger EchoNext development and later authorized independent validation remain necessary to evaluate the main hypothesis. Manuscript drafting is deferred.

The [29-family public audit](PUBLIC_DATA_AUDIT.md) explains available alternatives and their label boundaries. SHDB-AF's actual metadata has zeroAS-positive cases, so it cannot supply an independent AS discrimination test. EchoXFlow remains an unverified label-curation candidate; large rhythm or coronary datasets do not validate this AS endpoint.

## Reproducibility

Aggregate machine-readable evidence is under `experiments/results/`; every fit is in `experiments/REGISTRY.csv`. Full predictions, split bundles, source files and checkpoints remain local/ignored. Regenerate these aggregates with `python scripts/summarize_public_runs.py`. Saved hashes identify source code, recipes, inputs, splits and checkpoints. See [implemented commands](IMPLEMENTATION_PLAN.md) and [execution decisions](EXPERIMENT_FIRST.md). No patient rows or weights are published.
'''

    report = "\n".join(re.sub(r"(?<=\d)(?=[A-Za-z])|(?<=%)(?=[A-Za-z])", " ", line)
                       if "`" not in line and "](" not in line else line
                       for line in report.split("\n"))
    report = report.replace("only20", "only 20").replace("exactly8", "exactly 8").replace("have7", "have 7")
    report = report.replace("US30", "US 30").replace("China9", "China 9").replace("zeroAS", "zero AS")
    (ROOT / "docs/PRELIMINARY_RESULTS.md").write_text(report)
    print(json.dumps({"registry_rows": count, "real_data_fits": 500, "independent_datasets": 1,
                      "positive_contribution_established": False}))


if __name__ == "__main__":
    main()
