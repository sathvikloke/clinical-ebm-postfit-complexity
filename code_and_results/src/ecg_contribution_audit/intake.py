
from __future__ import annotations

import platform
import subprocess
from pathlib import Path

from ecg_smart_reciprocal import protect
from ecg_smart_reciprocal.common import runtime_versions

from .common import (CONFIG, DERIVATION, DERIVATION_SHA256, EXTERNAL_SHA256, MASTER, MASTER_SHA256, OUT,
                     PROTECTED_ROOTS, REPO, REVIEW, SMART, SMART_CONFIG, AuditError, digest_json, event,
                     guard, invocation, now, read_json, rel, sha256_file, write_json)

ARMS_ALL = ("F_LR", "F_RF", "F_HGB", "F_PUBLISHED_RF", "C_LR", "C_GAM", "C_HGB", "R_GAM", "S_A_GAM", "S_B_GAM")
REPEATS = (2027, 2028, 2029)
FOLDS = (0, 1, 2, 3, 4)
D3_ARMS = ("F_HGB", "C_HGB", "C_GAM")
D4_ARMS = ("C_GAM", "R_GAM", "C_HGB", "F_HGB")
CAL_EDGES = [0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0]
D2_PAIRS = (("R_GAM", "C_GAM"), ("C_HGB", "F_HGB"), ("C_GAM", "C_HGB"))
AUDIT_MODULES = ("common", "intake", "diagnostics", "verify", "cli")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def audit_source_identity() -> dict:
    base = Path(__file__).resolve().parent
    files = {m: sha256_file(base / f"{m}.py") for m in AUDIT_MODULES if (base / f"{m}.py").exists()}
    wrapper = REPO / "scripts" / "contribution_audit.py"
    if wrapper.exists():
        files["scripts/contribution_audit.py"] = sha256_file(wrapper)
    return {"files": files, "digest": digest_json(files)}


def state_receipt() -> dict:
    master_sha = sha256_file(MASTER)
    if master_sha != MASTER_SHA256:
        raise AuditError(f"master hash {master_sha} != {MASTER_SHA256}")
    head = git("rev-parse", "HEAD")
    anchor_ok = subprocess.run(["git", "merge-base", "--is-ancestor", "c072674", "HEAD"], cwd=REPO).returncode == 0
    return {
        "utc": now(), "repo_root": git("rev-parse", "--show-toplevel"), "branch": git("branch", "--show-current"),
        "head": head, "head_subject": git("log", "-1", "--format=%s"),
        "scientific_anchor_c072674_is_ancestor": anchor_ok,
        "working_tree_status_porcelain": git("status", "--porcelain"),
        "master": {"path": rel(MASTER), "sha256": master_sha, "words": len(MASTER.read_text().split())},
        "config": {"path": rel(CONFIG), "sha256": sha256_file(CONFIG)},
        "coordinator": {"identity": "Claude coordinator session (existing OMI chat)", "invocation": invocation(),
                        "owned_output_root": rel(OUT)},
        "process_note": ("Sandboxed shell cannot enumerate other processes (ps not permitted); no SMART/AUX job was "
                         "launched by this coordinator after c072674 and SMART coordinator.lock is inspected below."),
        "smart_lock": _lock_state(),
        "runtime": runtime_versions(), "platform": platform.platform(),
    }


def _lock_state() -> dict:
    p = SMART / "coordinator.lock"
    if not p.exists():
        return {"exists": False}
    import fcntl
    with open(p, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return {"exists": True, "held_by_live_process": False}
        except BlockingIOError:
            return {"exists": True, "held_by_live_process": True}


def bind_models_and_oof() -> dict:

    inv = read_json(guard(SMART / "fit_inventory.json"))
    oof_index = read_json(guard(SMART / "tables" / "oof_index.json"))
    models = []
    for e in inv:
        if e["state"] != "completed":
            raise AuditError(f"incomplete inventory entry {e['arm']} r{e['repeat']} f{e['fold']}")
        d = guard(Path(e["completed_dir"]))
        res = read_json(d / "result.json")
        arts = res["artifacts"]
        if isinstance(arts, str):
            raise AuditError("unexpected artifact record format")
        if (res["arm"], res["repeat"], res["fold"]) != (e["arm"], e["repeat"], e["fold"]):
            raise AuditError(f"receipt metadata mismatch at {d}")
        models.append({"arm": e["arm"], "repeat": e["repeat"], "fold": e["fold"], "identity": e["identity"],
                       "dir": rel(d), "model_sha256": arts["model.joblib"],
                       "predictions_sha256": arts["predictions.parquet"], "n_eval": res["n_eval"],
                       "eval_events": res["eval_events"], "cutoff": res["policy"]["cutoff"],
                       "model_bytes": res["model_bytes"], "resources": res["resources"],
                       "selected_candidate": res["selected_candidate"]})
    oof = [{"arm": o["arm"], "repeat": o["repeat"], "path": rel(o["path"]), "sha256": o["sha256"], "rows": o["rows"]}
           for o in oof_index]
    return {"models": sorted(models, key=lambda m: (ARMS_ALL.index(m["arm"]), m["repeat"], m["fold"])),
            "oof": sorted(oof, key=lambda o: (ARMS_ALL.index(o["arm"]), o["repeat"]))}


def verify_bound_hashes(binding: dict, arms=None) -> dict:

    bad, checked = [], 0
    for m in binding["models"]:
        if arms is not None and m["arm"] not in arms:
            continue
        got = sha256_file(REPO / m["dir"] / "model.joblib")
        checked += 1
        if got != m["model_sha256"]:
            bad.append(f"model {m['arm']} r{m['repeat']} f{m['fold']}")
    for o in binding["oof"]:
        if sha256_file(REPO / o["path"]) != o["sha256"]:
            bad.append(f"oof {o['arm']} r{o['repeat']}")
    return {"models_checked": checked, "oof_checked": len(binding["oof"]), "mismatches": bad}


def protected_manifest() -> dict:
    snap = protect.snapshot(PROTECTED_ROOTS, base=REPO)
    sources = {"derivation": {"path": rel(DERIVATION), "sha256": sha256_file(DERIVATION),
                              "expected": DERIVATION_SHA256}}
    ext = DERIVATION.parent / "SMART_External_validation_dataset.csv"

    sources["external_bytes_only"] = {"path": rel(ext), "sha256": sha256_file(ext), "expected": EXTERNAL_SHA256,
                                      "access": "byte hash only; not parsed, no header read"}
    for k, v in sources.items():
        if v["sha256"] != v["expected"]:
            raise AuditError(f"{k} hash mismatch")
    configs = {rel(p): sha256_file(p) for p in [SMART_CONFIG, REPO / "configs" / "smart_reciprocal_analysis_v1.json",
                                                 REPO / "configs" / "public_execution.json"] if p.exists()}
    review = {rel(p): sha256_file(p) for p in sorted(REVIEW.iterdir()) if p.is_file()}
    return {"utc": now(), "roots": snap, "sources": sources, "scientific_configs": configs, "prior_review": review,
            "method": "metadata (size, mtime_ns) for all files; sha256 for files <= 2 MiB; full sha256 for sources"}


def feature_groups(manifest: dict) -> dict:
    full = manifest["full_predictors"]
    compact = manifest["compact_predictors"]
    basic = ["Age", "HR", "PR", "QRSd"]
    order = ["basic_context", "lead_ST80", "lead_T_amplitude", "other_lead_morphology", "remaining_released_features"]

    def block_of(c):
        if c in basic:
            return "basic_context"
        if c.startswith("st80_"):
            return "lead_ST80"
        if c.startswith("tamp_"):
            return "lead_T_amplitude"
        if c.startswith(("qdur_", "ramp_", "vat_")):
            return "other_lead_morphology"
        return "remaining_released_features"

    blocks = {b: [c for c in full if block_of(c) == b] for b in order}
    per_input = {"full": {b: blocks[b] for b in order},
                 "compact": {b: [c for c in compact if c in blocks[b]] for b in order}}
    sizes = {k: [len(v[b]) for b in order] for k, v in per_input.items()}
    expected = {"full": [4, 10, 12, 8, 40], "compact": [3, 10, 12, 0, 0]}
    return {"order": order, "membership": per_input, "sizes": sizes, "expected_sizes": expected,
            "sizes_match_master": sizes == expected,
            "rule": ("basic_context = {Age,HR,PR,QRSd} intersect arm columns; lead_ST80 = prefix st80_; "
                     "lead_T_amplitude = prefix tamp_; other_lead_morphology = prefixes qdur_/ramp_/vat_; "
                     "remaining_released_features = every other original predictor, listed explicitly")}


def build_spec(binding: dict) -> dict:
    manifest = read_json(guard(SMART / "intake" / "feature_manifest.json"))
    groups = feature_groups(manifest)
    return {
        "spec_version": 1, "audit_id": "ecg_contribution_audit_2026_11_26", "created_utc": now(),
        "status": "FROZEN_BEFORE_ADDITIONAL_OUTCOME_CALCULATIONS",
        "exploratory_note": ("Development data whose previous results are already known; freezing makes these "
                             "diagnostics reproducible, not confirmatory."),
        "work_packages": ["D1", "D2", "D3", "D4", "D5", "D6"],
        "permitted_inputs": {
            "derivation_csv": {"path": rel(DERIVATION), "sha256": DERIVATION_SHA256, "rows": 4026, "events": 210},
            "labels": "artifacts/smart_reciprocal/v1/intake/private/derivation_labels.parquet (row_index, y)",
            "groups": "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
            "splits": "artifacts/smart_reciprocal/v1/intake/private/splits.parquet",
            "oof": "artifacts/smart_reciprocal/v1/private/oof/*.parquet (30 files, bound by oof_index sha256)",
            "models": "completed_dir/model.joblib for each fit_inventory entry, digest checked against result.json",
            "refused": ["SMART external CSV (content)", "final/external export dirs", "ACS locked labels/rows",
                        "PhysioNet data"],
        },
        "feature_manifest_digest": manifest["digest"],
        "feature_groups": groups,
        "join_rule": "explicit join on unique, verified row_index; never by file order",
        "metrics": {
            "pauc": "sklearn roc_auc_score(y, p, max_fpr=0.1) (McClish-standardized partial AUROC)",
            "ap": "sklearn average_precision_score",
            "auroc": "sklearn roc_auc_score",
            "bce": "mean of -[y log p + (1-y) log(1-p)] with p clipped to [1e-15, 1-1e-15]; clipped count recorded",
            "brier": "mean (p-y)^2",
            "implementation": "ecg_smart_reciprocal.metrics.metric_values (same as the 150-cell package)",
            "benefit_direction": {"pauc": "higher", "ap": "higher", "auroc": "higher", "bce": "lower",
                                  "brier": "lower"},
        },
        "aggregation": {
            "primary": "mean of five fold metrics within each repeat, then mean of three repeat means",
            "secondary_small_strata": "pooled OOF rows within a repeat (labeled secondary); repeats never concatenated",
        },
        "D1": {"population": "all 4,026 derivation rows once", "expected": {"rows": 4026, "events": 210, "groups": 4023},
               "missingness_bins": ["0", "1", "2-4", ">=5"], "top_patterns": 10,
               "pattern_tie_rule": "frequency descending, then lexical pattern string ascending",
               "pattern_encoding": "string of 0/1 per column in manifest order (1 = missing)",
               "clip_caps": {"st80_": [-400.0, 700.0], "tamp_": [-1000.0, 1000.0],
                             "cap_status": ("shared prefix extremes observed in derivation-only semantic intake; "
                                            "not source-documented limits"),
                             "other_columns": "NO_DOCUMENTED_CAP"}},
        "D2": {"arms": list(ARMS_ALL), "repeats": list(REPEATS), "bin_edges": CAL_EDGES,
               "bin_rule": "left-closed right-open; final bin includes 1.0",
               "calibration_summary": "count-weighted mean absolute (mean predicted - observed fraction) over nonempty bins",
               "strata": {"age": ["age_lt_65", "age_ge_65", "age_missing"],
                          "compact_missing": ["compact_complete", "compact_any_missing"],
                          "full_missing": ["full_complete", "full_any_missing"]},
               "stratum_min_support": {"positives": 20, "negatives": 20,
                                       "rule": "within each repeat over pooled OOF rows; else INSUFFICIENT_SUPPORT"},
               "stratum_primary": ("fold-first mean where every fold has >=1 positive and >=1 negative in the stratum; "
                                   "pooled-within-repeat secondary always reported when support met"),
               "pairs": [list(p) for p in D2_PAIRS],
               "policy": "frozen policy_positive flags from OOF files; no threshold optimization",
               "jaccard": "|A and B| / |A or B|; null when the union is empty"},
        "D3": {"arms": list(D3_ARMS), "repeats": list(REPEATS), "folds": list(FOLDS), "permutations": [0, 1, 2],
               "seed": "numpy.random.SeedSequence([20261126, repeat, fold, block_index, permutation_index])",
               "block_index": "position in feature_groups.order (0-4)",
               "donor_rule": ("within the outer-evaluation rows of (repeat, fold): sort duplicate-group ids, stratify by "
                              "group size, permute groups within each size stratum with "
                              "default_rng(SeedSequence).permutation; receiving group copies the donor group's first "
                              "member's block vector to every member; same assignment across arms"),
               "baseline_tolerance": 1e-12, "perturbation_scope": "outer-evaluation rows only; raw array; NaNs travel",
               "effect": "perturbed minus original metric; mean over 3 permutations, then folds, then repeats",
               "calls": {"baseline": 45, "perturbed_applicable": 495, "perturbed_ceiling": 675},
               "not_applicable": "NOT_APPLICABLE_NO_INPUTS for blocks with zero arm inputs"},
        "D4": {"arms": list(D4_ARMS), "fold": 0, "repeats": list(REPEATS), "batch_sizes": [1, 128],
               "rows": "first 1 or 128 outer-evaluation rows of fold 0 sorted by row_index (shared across arms)",
               "warmup": 5, "timed": 30, "clock": "time.perf_counter_ns",
               "measure": "loaded_model_end_to_end_prediction (predict_proba of saved calibrated pipeline)",
               "order": "rotating fixed order: repeat k uses D4_ARMS rotated left by k",
               "threads": 1, "replacement_blocks_max": 1},
        "D5": "reconciliation of term_diagnostics.json and prior read-only review; predictor-only transforms on saved models if needed",
        "D6": "independent recomputation checks of new tables; synthetic helper tests; coverage matrix",
        "audit_source_identity": audit_source_identity(),
        "binding_digest": digest_json(binding),
        "runtime": runtime_versions(),
    }


def run_intake() -> dict:
    (OUT / "intake").mkdir(parents=True, exist_ok=True)
    receipt = state_receipt()
    write_json(OUT / "intake" / "current_state_receipt.json", receipt)
    event("state_receipt", head=receipt["head"])
    pm = protected_manifest()
    write_json(OUT / "intake" / "protected_manifest_before.json", pm)
    binding = bind_models_and_oof()
    check = verify_bound_hashes(binding)
    if check["mismatches"]:
        raise AuditError(f"bound hash mismatches: {check['mismatches']}")
    binding["byte_verification"] = check
    write_json(OUT / "intake" / "model_oof_binding.json", binding)
    event("binding_verified", **{k: v for k, v in check.items() if k != "mismatches"})
    spec_path = OUT / "diagnostics" / "diagnostic_spec.json"
    if spec_path.exists():
        prior = read_json(spec_path)
        event("spec_exists_not_overwritten", sha256=sha256_file(spec_path))
        return {"receipt": receipt, "spec": prior, "spec_sha256": sha256_file(spec_path)}
    spec = build_spec({k: v for k, v in binding.items() if k != "byte_verification"})
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(spec_path, spec)
    digest = sha256_file(spec_path)
    write_json(OUT / "diagnostics" / "diagnostic_spec.sha256.json", {"path": rel(spec_path), "sha256": digest,
                                                                      "frozen_utc": now()})
    event("spec_frozen", sha256=digest)
    return {"receipt": receipt, "spec": spec, "spec_sha256": digest}
