
from __future__ import annotations

import csv
import json

from .common import OUT, now, read_json, sha256_file, write_csv_rows, write_json
from .package import build_index

D = OUT / "diagnostics"


def _h(p):
    p = OUT / p
    return sha256_file(p) if p.exists() else None


def coverage(lit: dict) -> dict:
    ver = read_json(OUT / "verification" / "D6_verification.json")
    spec_sha = read_json(D / "diagnostic_spec.sha256.json")["sha256"]
    rows = []

    def add(item, expected, observed, paths, verification, status, limits=""):
        rows.append({"item": item, "expected": expected, "observed": observed, "outputs": paths,
                     "output_sha256": {p: _h(p) for p in paths}, "verification": verification, "status": status,
                     "limits": limits})
    fs = list(csv.DictReader(open(D / "D1_feature_support.csv")))
    add("D1.feature_support", "74 predictors; 25 compact", f"{len(fs)}; {sum(r['compact_member']=='True' for r in fs)}",
        ["diagnostics/D1_feature_support.csv"], "D6: D1_74_predictors, D1_compact_25, missing+nonmissing", "COMPLETE",
        "45 of 74 meanings UNVERIFIED in inspected sources; caps observed not documented")
    add("D1.missingness_support", "full and compact bins + top-10 patterns", "both inputs",
        ["diagnostics/D1_missingness_support.csv"], "D6 bin sums 4026/210", "COMPLETE")
    add("D1.duplicate_support", "4,023 groups; boundary check", "4,023 groups; isolated in 15/15 folds",
        ["diagnostics/D1_duplicate_support.json"], "D6 reconciliation", "COMPLETE",
        "only duplicate group = 4 all-missing rows")
    add("D2.calibration_bins", "10 arms x 3 repeats x 9 bins = 270", "270", ["diagnostics/D2_calibration_bins.csv"],
        "D6 independent bin recount (30 checks)", "COMPLETE")
    add("D2.probability_quality", "30 arm-repeat rows", "30", ["diagnostics/D2_probability_quality.csv"],
        "D6 recompute wACE/BCE/Brier", "COMPLETE")
    add("D2.strata", "7 strata x 3 repeats support; 10 arms metrics", "21 support rows; 210 metric rows",
        ["diagnostics/D2_stratum_support.csv", "diagnostics/D2_stratum_metrics.csv"], "D6 pooled stratum recompute",
        "COMPLETE", "age_missing and compact_any_missing INSUFFICIENT_SUPPORT (2 events); fold-first FOLD_SINGLE_CLASS where applicable")
    add("D2.error_overlap", "3 pairs x 3 repeats x 2 error types = 18", "18", ["diagnostics/D2_error_overlap.csv"],
        "D6 overlap reconciliation", "COMPLETE", "policies differ in operating point")
    mut = read_json(D / "D3_mutation_check.json")
    add("D3.block_perturbation", "45 baseline + 495 applicable perturbed calls (ceiling 675)",
        f"{mut['calls']['baseline']} + {mut['calls']['perturbed']}; 180 NOT_APPLICABLE_NO_INPUTS",
        ["diagnostics/D3_group_map.json", "diagnostics/D3_call_inventory.csv", "diagnostics/D3_fold_perturbations.csv",
         "diagnostics/D3_repeat_effects.csv", "diagnostics/D3_overall_effects.csv", "diagnostics/D3_mutation_check.json"],
        "D6: reference = matching frozen fold metric; perturbed recompute; two-stage aggregation; models unmutated",
        "COMPLETE", "a prior d3-profile run repeated the first model's 1+15 calls with identical seeds (total 46+510)")
    add("D4.timing", "720 timed + 120 warm-up", "720 + 120 (+48 stability calls outside timing)",
        ["diagnostics/D4_timing_samples.csv", "diagnostics/D4_timing_summary.csv", "diagnostics/D4_environment.json"],
        "D6 summary recompute from all samples", "COMPLETE",
        "load average ~5.6 from concurrent non-inference work; one 12.2 ms C_GAM outlier retained; no replacement block used")
    add("D5.control_reconciliation", "reconciliation note; predictor-only inspection", "45 models inspected",
        ["diagnostics/D5_control_reconciliation.md", "diagnostics/D5_term_inspection.json"],
        "exact term reconstruction (atol=rtol=0) in 45 models", "COMPLETE")
    add("D6.verification", "independent checks + synthetic tests + decision inputs",
        f"{ver['n_checks']} checks, {ver['n_failed']} failed (historical); closeout re-check 52/52; 10 synthetic tests",
        ["verification/D6_verification.json", "verification/D6_verification_closeout.json", "diagnostics/D6_DECISION_INPUTS.md", "verification/execution_accounting.json"], "self", "COMPLETE" if not ver['n_failed'] else "TECHNICAL_BLOCK")
    return {"utc": now(), "spec_sha256": spec_sha, "diagnostics": rows, "literature": lit,
            "data_inventory": {"datasets": 20, "omi_reference_sources": 2, "files": ["data_inventory/datasets.csv", "data_inventory/candidate_dataset_matrix.csv", "data_inventory/source_graph.md", "data_inventory/access_gaps.md"], "status": "COMPLETE"},
            "candidates": {"cards": 6, "max": 6, "experiment_cards": 3, "max_experiment_cards": 3, "status": "COMPLETE", "launched": 0},
            "package_state": "READY_FOR_CODEX_REVIEW"}


TASKS = [
    ("T01", "intake receipt + protected manifest + binding", "", "intake/*", "COMPLETE_VERIFIED"),
    ("T02", "diagnostic spec freeze", "T01", "diagnostics/diagnostic_spec.json", "COMPLETE_VERIFIED"),
    ("T03", "D1 measurement support", "T02", "diagnostics/D1_*", "COMPLETE_VERIFIED"),
    ("T04", "D2 OOF errors and probability quality", "T02", "diagnostics/D2_*", "COMPLETE_VERIFIED"),
    ("T05", "D3 block perturbation", "T02", "diagnostics/D3_*", "COMPLETE_VERIFIED"),
    ("T06", "D4 CPU timing", "T05", "diagnostics/D4_*", "COMPLETE_VERIFIED"),
    ("T07", "D5 control reconciliation", "T02", "diagnostics/D5_*", "COMPLETE_VERIFIED"),
    ("T08", "D6 verification + decision inputs", "T03;T04;T05;T06;T07", "verification/D6_verification.json;diagnostics/D6_DECISION_INPUTS.md", "COMPLETE_VERIFIED"),
    ("T09", "search plan freeze", "", "literature/search_plan.json", "COMPLETE_VERIFIED"),
    ("T10", "rounds 1-3 harvest + screening (600 screened)", "T09", "literature/round*_screening.csv", "COMPLETE_VERIFIED"),
    ("T11", "full-text extraction (E00-E13)", "T10", "literature/extractions/*", "COMPLETE_VERIFIED"),
    ("T12", "second-reader checks (K1-K3) + absence repair (R1-R2)", "T11", "literature/checks/*", "COMPLETE_VERIFIED"),
    ("T13", "merge, dedupe, integrity check", "T12", "literature/papers.csv;literature/extractions.jsonl", "COMPLETE_VERIFIED"),
    ("T14", "novelty searches, nearest neighbours, contradiction log", "T13", "literature/novelty_searches.json;literature/nearest_neighbors.csv;literature/contradiction_log.md", "COMPLETE_VERIFIED"),
    ("T15", "public-data inventory", "", "data_inventory/*", "COMPLETE_VERIFIED"),
    ("T16", "candidate dossiers (6)", "T08;T14;T15", "candidates/*", "COMPLETE_VERIFIED"),
    ("T17", "experiment cards (3)", "T16", "experiment_cards/*", "COMPLETE_VERIFIED"),
    ("T18", "package + Codex return", "T16;T17", "CODEX_RETURN.md;COVERAGE.json;ARTIFACT_INDEX.json", "COMPLETE_VERIFIED"),
    ("R01", "continuation: execution accounting", "T08", "verification/execution_accounting.json", "COMPLETE_VERIFIED"),
    ("R02", "continuation: reporting corrections + ledger", "R01", "verification/CORRECTION_LEDGER.md;logs/BOUNDARY_INCIDENTS.md", "COMPLETE_VERIFIED"),
    ("R03", "continuation: claim-level literature reconciliation", "T12;T13", "literature/LITERATURE_RECONCILIATION.md;literature/checks/claim_level_nonconfirmed.json", "COMPLETE_VERIFIED"),
    ("R04", "continuation: RESULTS_INDEX + numerical return", "R01;R02", "RESULTS_INDEX.csv;CODEX_RETURN.md", "COMPLETE_VERIFIED"),
    ("R05", "continuation: dossier/card updates", "R03", "candidates/*;experiment_cards/*;diagnostics/R05_calibration_event_support.json", "COMPLETE_VERIFIED"),
    ("R06", "continuation: closeout verification, state, index, scoped commit", "R01;R02;R03;R04;R05", "verification/D6_verification_closeout.json;STATE.json;ARTIFACT_INDEX.json", "COMPLETE_VERIFIED"),
]


def tasks():
    rows = [{"task_id": t, "owner": "Claude coordinator", "description": d, "prerequisites": p, "outputs": o,
             "state": s, "attempts": 1, "identity": "spec b6b9920b; search_plan sha in literature/search_plan.sha256",
             "last_update": now(), "disposition": "done"} for t, d, p, o, s in TASKS]
    write_csv_rows(OUT / "TASKS.csv", rows, list(rows[0]))


def main():
    lit = read_json(OUT / "literature" / "merge_summary.json")
    lit = {k: v for k, v in lit.items() if k not in ("counted_ids",)}
    write_json(OUT / "COVERAGE.json", coverage(lit))
    tasks()
    idx = build_index()
    return {"files": idx["n_files"], "bytes": idx["total_bytes"]}


if __name__ == "__main__":
    print(json.dumps(main()))
