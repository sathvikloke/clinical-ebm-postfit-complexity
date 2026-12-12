#!/usr/bin/env python3










from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_validation_v4 import core as C  # noqa: E402

ROOT = C.ROOT
SCIENTIFIC_SOURCES = [
    "configs/smart_validation_v4.json", "configs/smart_validation_analysis_v4.json",
    "configs/smart_capacity_alignment_v3.json", "configs/smart_repair_dev_v2.json", "configs/smart_interactions_v1.json",
    "scripts/smart_validation_v4.py", "scripts/check_smart_validation_v4.py", "scripts/smart_repair_dev_v2.py",
    "src/ecg_smart_validation_v4/__init__.py", "src/ecg_smart_validation_v4/core.py",
    "src/ecg_smart_validation_v4/final.py", "src/ecg_smart_validation_v4/stability.py",
    "src/ecg_smart_validation_v4/external.py", "src/ecg_smart_validation_v4/extract.py",
    "src/ecg_smart_validation_v4/verify.py", "src/ecg_smart_capacity_v3/__init__.py",
    "src/ecg_smart_capacity_v3/science.py", "src/ecg_smart_capacity_v3/verify.py",
    "src/ecg_smart_capacity_v3/analysis.py", "src/ecg_smart_interactions/__init__.py",
    "src/ecg_smart_interactions/cells.py", "src/ecg_smart_interactions/core.py", "src/ecg_smart_interactions/data.py",
    "src/ecg_smart_interactions/estimators.py", "src/ecg_smart_interactions/selectors.py",
    "src/ecg_smart_interactions/plan.py", "src/ecg_smart_interactions/screening.py",
    "src/ecg_smart_reciprocal/__init__.py", "src/ecg_smart_reciprocal/data.py", "src/ecg_smart_reciprocal/metrics.py",
    "src/ecg_smart_reciprocal/common.py"]
DATA_INPUTS = ["artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
               "artifacts/public_readiness/acs/SMART_External_validation_dataset.csv",
               "artifacts/smart_reciprocal/v1/intake/feature_manifest.json",
               "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
               "artifacts/smart_reciprocal/v1/intake/private/splits.parquet",
               "artifacts/smart_interactions/v1/intake/private/final_assignments.parquet",
               "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet",
               "artifacts/smart_interactions/v1/intake/feature_manifest.json",
               "artifacts/smart_interactions/v1/intake/pre_execution_receipt.json",
               "artifacts/smart_interactions/v1/state/state.json",
               "artifacts/smart_interactions/v1/external/freeze_receipt.json",
               "artifacts/smart_interactions/v1/external/export_inventory.json",
               "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2/freeze.json"]
PROTECTED = ["artifacts/smart_interactions/v1", "artifacts/smart_interactions_diagnosis/2026-11-27",
             "artifacts/smart_capacity_alignment/v3"]
FINAL_NEW = ("NAT_F_ADAPT", "NAT_C_ADAPT", "ADD_F", "HGB24_F", "HGB24_C")


def settings():
    from ecg_smart_capacity_v3.science import Settings
    return Settings()



def library_sources():
    import interpret
    import sklearn
    ip, sp = Path(interpret.__file__).parent, Path(sklearn.__file__).parent
    files = {"interpret/glassbox/_ebm/_ebm.py": ip / "glassbox/_ebm/_ebm.py",
             "interpret/glassbox/_ebm/_boost.py": ip / "glassbox/_ebm/_boost.py",
             "sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py":
                 sp / "ensemble/_hist_gradient_boosting/gradient_boosting.py",
             "sklearn/calibration.py": sp / "calibration.py", "sklearn/metrics/_ranking.py": sp / "metrics/_ranking.py",
             "sklearn/model_selection/_split.py": sp / "model_selection/_split.py"}
    return {k: C.filehash(v) for k, v in files.items()}


def runtime():
    from ecg_smart_interactions.core import runtime_identity
    rt = runtime_identity()
    for x in ("platform", "interpret_location", "threads"):
        rt.pop(x, None)
    if (rt["interpret"], rt["sklearn"], rt["numpy"], rt["scipy"], rt["pandas"]) != ("0.7.8", "1.6.1", "2.1.3", "1.15.3", "2.2.3"):
        raise C.IntegrityError(f"pinned runtime differs: {rt}")
    return rt


def preservation_snapshot():
    out = {}
    for r in PROTECTED:
        for p in sorted((REPO / r).rglob("*")):
            if p.is_file() and not p.name.endswith(".lock"):
                out[str(p.relative_to(REPO))] = C.filehash(p)
    return out


def intake_cmd():
    from ecg_smart_validation_v4.final import hgb4_bridge, publish_hgb4
    cfg = C.load_config()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "verification").mkdir(exist_ok=True)
    if C.ledger_events(ROOT):
        raise C.IntegrityError("real fits already recorded; intake is pre-F0 only")
    intake = C.Intake(cfg)
    records = []
    ds = intake.ds
    rec = lambda cid, ok, obs=None: records.append({"check": cid, "status": "PASS" if ok else "FAIL", "observed": obs})
    rec("V01.DATA.DERIVATION", True, {"rows": int(len(ds.row_index)), "events": int(ds.y.sum()),
                                      "sha256": C.filehash(REPO / cfg["data"]["derivation"])})
    rec("V01.DATA.EXTERNAL_HASH", C.filehash(REPO / cfg["data"]["external"]) == cfg["data"]["external_sha256"],
        "whole-file sha256 only; no rows parsed")
    groups = C.pd.Series(ds.group).value_counts()
    rec("V01.DATA.GROUPS", True, {"groups": int(len(groups)), "multi_row_groups": int((groups > 1).sum()),
                                  "largest_group": int(groups.max())})
    full_miss = int(C.np.isnan(ds.X).any(axis=1).sum())
    cidx = [list(ds.full).index(c) for c in ds.compact]
    rec("V01.DATA.MISSINGNESS", True, {"rows_full_missing": full_miss,
                                       "rows_compact_missing": int(C.np.isnan(ds.X[:, cidx]).any(axis=1).sum())})
    fsC, fsF = intake.fs("C"), intake.fs("F")
    rec("V01.FEATURES.ORDER", (fsC.n, fsF.n, len(fsC.pairs), len(fsF.pairs)) == (25, 74, 300, 2701),
        {"compact_digest": fsC.digest, "full_digest": fsF.digest,
         "compact_to_full": [list(ds.full).index(c) for c in ds.compact]})
    for r in C.REPEATS:
        fs = intake.final_sets(r)
        rec(f"V01.MANIFEST.FINAL.r{r}", True, {"rows": int(len(fs["rows"])), "rows_digest": C.array_digest(fs["rows"]),
                                              "inner": [C.array_digest(t) for t, _ in fs["inner"]],
                                              "cal": [C.array_digest(t) for t, _ in fs["cal"]]})
        for f in C.FOLDS:
            for h in C.HALVES:
                rows, cal, op = intake.half(r, f, h)
                rec(f"V01.MANIFEST.HALF.r{r}.f{f}.h{h}", True,
                    {"rows": int(len(rows)), "events": int(ds.labels(rows).sum()), "eval": int(len(op.eval)),
                     "rows_digest": C.array_digest(rows), "eval_digest": C.array_digest(op.eval)})
    bridges = {}
    for r in C.REPEATS:
        for arm in ("HGB4_F", "HGB4_C"):
            status, b = hgb4_bridge(intake, arm, r)
            bridges[f"{arm}:r{r}"] = status
            rec(f"V01.HGB4.{arm}.r{r}", status == "historical_reuse_verified", {"status": status, "checks": b.get("checks"),
                                                                               "error": b.get("error")})
            if status == "historical_reuse_verified":
                C.write(ROOT / "verification" / "hgb4_bridge" / f"{arm}__r{r}.json", C.json_safe(b))
    snap = preservation_snapshot()
    C.write(ROOT / "verification" / "preservation_baseline.json", {"utc": C.utc(), "n_files": len(snap), "hashes": snap})
    rec("V01.PRESERVATION.BASELINE", True, {"n_files": len(snap), "roots": PROTECTED})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    gstat = subprocess.run(["git", "status", "--short"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
    rec("V01.GIT", True, {"head": head, "status": gstat})
    out = {"utc": C.utc(), "records": records, "n_fail": sum(r["status"] == "FAIL" for r in records),
           "hgb4_bridges": bridges, "inherited": {"v3_return": "docs/results/SMART_CAPACITY_ALIGNMENT_V3_RETURN_2026-11-27.md",
                                                  "v1_freeze_receipt": "artifacts/smart_interactions/v1/external/freeze_receipt.json"},
           "seed_schemes": {"v1_hgb4": "derive_seed(repeat, rows, purpose) campaign smart_interactions_v1",
                            "v2_v3_v4": "smart_repair_dev_v2 seed(repeat, rows, purpose, index)"},
           "external_access": "file hash only"}
    C.write(ROOT / "verification" / "preflight.json", out)
    print(json.dumps({"preflight_fail": out["n_fail"], "hgb4": bridges, "preserved_files": len(snap)}, indent=1))
    return 0 if out["n_fail"] == 0 else 1



def workload_graph():
    final = [{"task": f"F:{a}:r{r}", "arm": a, "repeat": r, "max_fits": {"NAT_F_ADAPT": 76, "NAT_C_ADAPT": 76,
              "ADD_F": 16, "HGB24_F": 76, "HGB24_C": 76}[a]} for r in C.REPEATS for a in FINAL_NEW]
    fixed = [{"task": f"F:NAT_F_K10_B16:r{r}", "arm": "NAT_F_K10_B16", "repeat": r, "max_fits": 4,
              "depends_on": f"F:NAT_F_ADAPT:r{r}", "shares_inner_with": f"F:NAT_F_ADAPT:r{r}"} for r in C.REPEATS]
    reuse = [{"task": f"F:{a}:r{r}", "arm": a, "repeat": r, "max_fits": 0, "historical_reuse": True}
             for r in C.REPEATS for a in ("HGB4_F", "HGB4_C")]
    stab = [{"task": f"S:{a}:r{r}:f{f}:h{h}", "arm": a, "repeat": r, "fold": f, "half": h, "max_fits": 4}
            for a in C.STAB_ARMS for r in C.REPEATS for f in C.FOLDS for h in C.HALVES]
    exports = [{"export": f"{a}__r{r}", "arm": a, "repeat": r} for r in C.REPEATS for a in C.FINAL_ARMS]
    return {"final_new": final, "final_fixed": fixed, "final_reuse": reuse, "stability": stab, "exports": exports,
            "ceilings": {"final": 972, "stability": 480, "standard": 1452, "with_recovery": 1548,
                         "absolute_attempts": 3096, "bag_or_estimator_standard": 4080,
                         "bag_or_estimator_recovery": 4176},
            "counts": {"logical_final": 24, "new_final_max": 18, "reused_hgb4": 6, "stability_cells": 120,
                       "exports": 24}}


def f0_identity():
    from ecg_smart_capacity_v3.science import resolved_parameter_maps
    from ecg_smart_validation_v4.stability import stability_recipes
    st = settings()
    cfg = C.load_config()
    return {"study_id": "smart_validation_v4",
            "sources": {p: C.filehash(REPO / p) for p in SCIENTIFIC_SOURCES},
            "data_inputs": {p: C.filehash(REPO / p) for p in DATA_INPUTS},
            "library_sources": library_sources(), "runtime": runtime(),
            "resolved_parameters": resolved_parameter_maps(st), "stability_recipes": stability_recipes(cfg),
            "workload_graph": workload_graph(), "numeric_policy": C.NUMERIC_POLICY,
            "preflight_sha256": C.filehash(ROOT / "verification" / "preflight.json"),
            "preservation_baseline_sha256": C.filehash(ROOT / "verification" / "preservation_baseline.json"),
            "synthetic_tests_sha256": C.filehash(ROOT / "verification" / "synthetic_tests.json"),
            "seed_contract": cfg["seed_contract"], "external_access": "none before F1"}


def f0_amendments():
    return [C.read(q) for q in sorted((ROOT / "freezes").glob("F0_AMENDMENT_*.json"))]


def ensure_f0(create=False):
    p = ROOT / "freezes" / "F0.json"
    ident = f0_identity()
    if p.exists():
        saved = C.read(p)
        expected = json.loads(json.dumps(saved["identity"]))
        for am in f0_amendments():
            for f, ch in am["changed_sources"].items():
                if expected["sources"].get(f) != ch["from"]:
                    raise C.IntegrityError(f"amendment {am['id']} does not chain from the frozen hash of {f}")
                expected["sources"][f] = ch["to"]
        if expected != ident:
            diff = sorted({k for k in ident if expected.get(k) != ident[k]})
            files = [f for f in ident["sources"] if expected["sources"].get(f) != ident["sources"][f]]
            raise C.IntegrityError(f"F0 mismatch in {diff}; changed sources {files} (Case I: amendment required)")
        return saved["identity_digest"]
    if not create:
        raise C.IntegrityError("F0 missing")
    if C.ledger_events(ROOT):
        raise C.IntegrityError("fits exist before F0")
    pre = C.read(ROOT / "verification" / "preflight.json")
    if pre["n_fail"]:
        raise C.IntegrityError("preflight has failures")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    gstat = subprocess.run(["git", "status", "--short"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
    C.write(p, {"identity": ident, "identity_digest": C.digest(ident), "utc": C.utc(), "git_head": head,
                "git_status": gstat, "note": "uncommitted v4 implementation files are bound by content hash"})
    return C.digest(ident)



_CTX = {}


def _ctx(frozen):
    if "intake" not in _CTX:
        if ensure_f0() != frozen:
            raise C.IntegrityError("worker F0 differs from coordinator")
        _CTX.update(intake=C.Intake(), settings=settings(), cfg=C.load_config())
    return _CTX


def run_task(task, frozen, deadline):
    ctx = _ctx(frozen)
    from ecg_smart_capacity_v3.science import Runtime
    from ecg_smart_validation_v4.final import run_final, run_fixed_from_adaptive
    from ecg_smart_validation_v4.stability import run_stability
    rt = Runtime(ROOT, frozen, deadline, ctx["settings"], max_attempts=2,
                 attempt_cap=ctx["cfg"]["operations"]["absolute_fit_attempt_cap"])
    t0 = time.time()
    errors = []
    fn = None
    if task["kind"] == "final":
        fn = lambda: run_final(rt, ctx["intake"], task["arm"], task["repeat"])
    elif task["kind"] == "fixed":
        fn = lambda: run_fixed_from_adaptive(rt, ctx["intake"], task["arm"], task["repeat"])
    else:
        fn = lambda: run_stability(rt, ctx["intake"], ctx["cfg"], task["arm"], task["repeat"], task["fold"], task["half"])
    try:
        try:
            fn()
        except C.BudgetExceeded:
            raise
        except Exception as first:
            errors.append({"attempt": 1, "error": repr(first)})
            try:
                fn()
            except C.BudgetExceeded:
                raise
            except Exception as second:
                errors.append({"attempt": 2, "error": repr(second), "terminal": "exhausted_failure"})
    except C.BudgetExceeded as exc:
        return {"task": task["name"], "budget": str(exc), "errors": errors}
    return {"task": task["name"], "errors": errors, "seconds": time.time() - t0, "pid": os.getpid(),
            "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def done(task):
    if task["kind"] in ("final", "fixed"):
        return (ROOT / "private/final" / task["arm"] / f"r{task['repeat']}" / "completion.json").exists()
    return (ROOT / "private/stability" / task["arm"] / f"r{task['repeat']}" / f"f{task['fold']}" / f"h{task['half']}" /
            "completion.json").exists()


def tasks():
    out = []
    order = ("NAT_F_ADAPT", "NAT_C_ADAPT", "HGB24_F", "HGB24_C", "ADD_F")
    for r in C.REPEATS:
        for a in order:
            out.append({"name": f"F:{a}:r{r}", "kind": "final", "arm": a, "repeat": r})
    for a in C.STAB_ARMS:
        for r in C.REPEATS:
            for f in C.FOLDS:
                for h in C.HALVES:
                    out.append({"name": f"S:{a}:r{r}:f{f}:h{h}", "kind": "stab", "arm": a, "repeat": r, "fold": f, "half": h})
    return out


def _heartbeat(path, stop):
    while not stop.wait(30):
        try:
            c = C.read(path)
            c["heartbeat"] = time.time()
            C.write(path, c)
        except Exception:
            pass


def charge(state, cap):
    return cap - state["active_seconds"]


def fit_pool(frozen, workers, deadline, max_tasks=None):
    pending_tasks = [t for t in tasks() if not done(t)]
    fixed = [{"name": f"F:NAT_F_K10_B16:r{r}", "kind": "fixed", "arm": "NAT_F_K10_B16", "repeat": r}
             for r in C.REPEATS]
    fixed = [t for t in fixed if not done(t)]
    if max_tasks is not None:
        pending_tasks = pending_tasks[:max_tasks]
        fixed = [t for t in fixed if (ROOT / "private/final/NAT_F_ADAPT" / f"r{t['repeat']}" / "completion.json").exists()]
    results = []
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(run_task, t, frozen, deadline): t for t in pending_tasks}
        submitted_fixed = set()

        def submit_ready_fixed():
            for t in fixed:
                if t["name"] in submitted_fixed:
                    continue
                if (ROOT / "private/final/NAT_F_ADAPT" / f"r{t['repeat']}" / "completion.json").exists():
                    futs[pool.submit(run_task, t, frozen, deadline)] = t
                    submitted_fixed.add(t["name"])
        submit_ready_fixed()
        while futs:
            finished, _ = cf.wait(list(futs), timeout=60, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                t = futs.pop(f)
                try:
                    results.append(f.result())
                except Exception as exc:
                    results.append({"task": t["name"], "worker_error": repr(exc)})
            submit_ready_fixed()
            nf = len(list((ROOT / "private/final").glob("*/r*/completion.json")))
            ns = len(list((ROOT / "private/stability").glob("*/r*/f*/h*/completion.json")))
            print(json.dumps({"utc": time.strftime("%H:%M:%S"), "final_completions": nf, "stability_cells": ns,
                              "in_flight": len(futs), "task_errors": sum(bool(r.get("errors") or r.get("worker_error"))
                                                                         for r in results)}), flush=True)
    return results


def post_fit(frozen, intake):

    from ecg_smart_validation_v4 import extract as X
    from ecg_smart_validation_v4.verify import preexport
    t = ROOT / "tables"
    t.mkdir(exist_ok=True)
    inv = X.build_inventory(ROOT, intake)
    C.write(ROOT / "inventory" / "final_inventory.json", inv)
    X.inventory_table(inv).to_csv(t / "final_inventory.csv", index=False)
    X.complexity_table(inv).to_csv(t / "complexity.csv", index=False)
    X.pair_inventory(inv).to_csv(t / "final_pair_inventory.csv", index=False)
    X.training_controls(ROOT, inv).to_csv(t / "final_training_controls.csv", index=False)
    X.selection_table(ROOT, inv).to_csv(t / "final_selection.csv", index=False)
    cov, pairs, summ = X.stability_tables(ROOT, intake)
    cov.to_csv(t / "stability_coverage.csv", index=False)
    pairs.to_csv(t / "stability_paired_halves.csv", index=False)
    summ.to_csv(t / "stability_summary.csv", index=False)
    if not (t / "latency.csv").exists():
        lat, samples, ctx = X.latency(inv, intake)
        lat.to_csv(t / "latency.csv", index=False)
        samples.to_csv(t / "latency_samples.csv", index=False)
        C.write(t / "latency_context.json", ctx)
    C.write(t / "fit_ledger.json", X.fit_ledger(ROOT))
    pre = preexport(intake, ROOT, frozen, settings(), C.load_config())
    C.write(ROOT / "verification" / "preexport.json", pre)
    chk = subprocess.run([sys.executable, str(REPO / "scripts/check_smart_validation_v4.py"), "preexport"],
                         cwd=REPO, capture_output=True, text=True)
    C.write(ROOT / "verification" / "independent_preexport_exit.json",
            {"returncode": chk.returncode, "stdout_tail": chk.stdout[-3000:], "stderr_tail": chk.stderr[-3000:]})
    src = ROOT / "tables" / "source_evidence"
    fd = src / "feature_dictionary.csv"
    ts = src / "targeted_sources.csv"
    source_ok = fd.exists() and ts.exists() and len(C.pd.read_csv(fd)) == 74 and len(C.pd.read_csv(ts)) <= 12
    if source_ok:
        d = C.pd.read_csv(fd)
        source_ok = list(d.feature) == list(intake.ds.full)
    return {"producer": pre["complete"], "independent": chk.returncode == 0, "source_evidence": source_ok,
            "inventory": inv}


def make_f1(frozen, inv, intake):
    p = ROOT / "freezes" / "F1.json"
    from ecg_smart_validation_v4.external import READER
    body = {"f0_sha256": C.filehash(ROOT / "freezes" / "F0.json"), "f0_identity_digest": frozen,
            "f0_amendments": {q.name: C.filehash(q) for q in sorted((ROOT / "freezes").glob("F0_AMENDMENT_*.json"))},
            "inventory": inv, "inventory_digest": C.digest(C.json_safe(inv)),
            "analysis_contract_sha256": C.filehash(C.ANALYSIS), "config_sha256": C.filehash(C.CONFIG),
            "external_reader": READER, "external_reader_source_sha256": C.filehash(REPO / "src/ecg_smart_validation_v4/external.py"),
            "allowlist": list(intake.ds.full), "allowlist_digest": C.digest(list(intake.ds.full)),
            "preexport_sha256": C.filehash(ROOT / "verification" / "preexport.json"),
            "independent_preexport_sha256": C.filehash(ROOT / "independent_check" / "preexport.json"),
            "evidence_tables": {str(q.relative_to(ROOT)): C.filehash(q) for q in sorted((ROOT / "tables").rglob("*"))
                                if q.is_file()},
            "fit_ledger_sha256": C.filehash(ROOT / "tables" / "fit_ledger.json"),
            "bi1": C.load_config()["data"]["exposure"],
            "utc_immediately_before_external_read": C.utc(),
            "note": "Outcome direction did not affect this gate."}
    if p.exists():
        saved = C.read(p)
        if saved["inventory_digest"] != body["inventory_digest"]:
            raise C.IntegrityError("F1 exists with a different inventory")
        return C.filehash(p), saved["inventory"]
    C.write(p, body)
    return C.filehash(p), inv


def artifact_index():

    skip = {"ARTIFACT_INDEX.json", "completion.json", "CODEX_RETURN.md", "coordinator.json", "run_state.json"}
    entries = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name in skip or p.name.endswith((".lock", ".tmp")) or p == ROOT / "freezes" / "F2.json":
            continue
        rel = str(p.relative_to(ROOT))
        privacy = "private_row_level" if rel.startswith(("private/", "external/private/")) else "aggregate_or_receipt"
        role = ("freeze" if rel.startswith("freezes/") else "export" if "predictions/" in rel else
                "final_model" if rel.startswith("private/final/") else "stability" if rel.startswith("private/stability/")
                else "verification" if rel.startswith(("verification/", "independent_check/")) else
                "table" if rel.startswith("tables/") else "receipt")
        entries.append({"path": rel, "role": role, "privacy": privacy, "bytes": p.stat().st_size,
                        "sha256": C.filehash(p)})
    hist = [{"path": e["model_path"], "role": "historical_model_reuse", "privacy": "private_row_level",
             "sha256": e["model_sha256"]} for e in C.read(ROOT / "inventory" / "final_inventory.json")
            if e["source_campaign"] != "smart_validation_v4"]
    retained_failures = [e["path"] for e in entries if e["path"].endswith("failure.json")]
    return {"schema": 1, "utc": C.utc(), "root": "artifacts/smart_validation/v4", "entries": entries,
            "historical_references": hist, "retained_failures": retained_failures,
            "excluded_from_hashing": sorted(skip | {"freezes/F2.json"})}


def run(workers, max_tasks=None, stop_before_f1=False):
    cfg = C.load_config()
    workers = min(workers, cfg["operations"]["max_workers"])
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another v4 coordinator owns the lock")
        frozen = ensure_f0(create=True)
        cpath, spath = ROOT / "coordinator.json", ROOT / "run_state.json"
        state = C.read(spath) if spath.exists() else {"active_seconds": 0.0, "sessions": []}
        last_hb = C.read(cpath).get("heartbeat") if cpath.exists() else None
        for s in state["sessions"]:
            if s.get("end") is None:
                s["end"] = max(s["start"], last_hb or time.time())
                state["active_seconds"] += s["end"] - s["start"]
                s["interrupted"] = True
        available = charge(state, cfg["operations"]["active_wall_cap_hours"] * 3600)
        if available <= 0:
            raise C.BudgetExceeded("active cap reached")
        start = time.time()
        state["sessions"].append({"start": start, "end": None, "workers": workers, "pid": os.getpid(),
                                  "max_tasks": max_tasks})
        C.write(spath, state)
        C.write(cpath, {"pid": os.getpid(), "ppid": os.getppid(), "start": start, "heartbeat": start,
                        "freeze": frozen, "workers": workers, "cwd": str(REPO)})
        stop = threading.Event()
        threading.Thread(target=_heartbeat, args=(cpath, stop), daemon=True).start()
        if not (ROOT / "milestones.json").exists() or "first_real_fit_submitted_utc" not in C.read(ROOT / "milestones.json"):
            m = C.read(ROOT / "milestones.json") if (ROOT / "milestones.json").exists() else {}
            m["first_real_fit_submitted_utc"] = C.utc()
            C.write(ROOT / "milestones.json", m)
        results = []
        status = "PARTIAL_OR_BLOCKED"
        try:
            from ecg_smart_validation_v4.final import hgb4_bridge, publish_hgb4
            intake0 = C.Intake(cfg)
            for r in C.REPEATS:
                for arm in ("HGB4_F", "HGB4_C"):
                    if not (ROOT / "private/final" / arm / f"r{r}" / "completion.json").exists():
                        st, rec = hgb4_bridge(intake0, arm, r)
                        publish_hgb4(ROOT, frozen, arm, r, st, rec)
                        if st != "historical_reuse_verified":
                            print(json.dumps({"hgb4_block": f"{arm}:r{r}", "status": st}), flush=True)
            results = fit_pool(frozen, workers, start + available, max_tasks)
            state["sessions"][-1]["task_returns"] = results
            if max_tasks is not None:
                return 0
            intake = C.Intake(cfg)
            remaining = [t for t in tasks() if not done(t)] + [t for t in (
                {"kind": "fixed", "arm": "NAT_F_K10_B16", "repeat": r} for r in C.REPEATS) if not done(t)]
            if remaining:
                print(json.dumps({"incomplete_tasks": len(remaining)}), flush=True)
                return 1
            gate = post_fit(frozen, intake)
            C.write(ROOT / "verification" / "f1_gate.json", {k: v for k, v in gate.items() if k != "inventory"})
            if not (gate["producer"] and gate["independent"] and gate["source_evidence"]) or stop_before_f1:
                print(json.dumps({"f1_gate": {k: v for k, v in gate.items() if k != "inventory"}}), flush=True)
                return 1
            from ecg_smart_validation_v4.external import export_all, verify_exports
            f1_sha, inv = make_f1(frozen, gate["inventory"], intake)
            if not (ROOT / "external" / "export_inventory.json").exists():
                export_all(ROOT, inv, f1_sha, cfg, intake.ds)
            post = verify_exports(ROOT, inv, cfg, intake.ds)
            C.write(ROOT / "verification" / "postexport.json", post)
            chk = subprocess.run([sys.executable, str(REPO / "scripts/check_smart_validation_v4.py"), "postexport"],
                                 cwd=REPO, capture_output=True, text=True)
            C.write(ROOT / "verification" / "independent_postexport_exit.json",
                    {"returncode": chk.returncode, "stdout_tail": chk.stdout[-3000:], "stderr_tail": chk.stderr[-3000:]})
            if not post["complete"] or chk.returncode != 0:
                return 1
            C.write(ROOT / "tables" / "fit_ledger.json", __import__("ecg_smart_validation_v4.extract",
                                                                    fromlist=["fit_ledger"]).fit_ledger(ROOT))
            idx = artifact_index()
            C.write(ROOT / "ARTIFACT_INDEX.json", idx)
            f2 = {"f1_sha256": f1_sha, "artifact_index_sha256": C.filehash(ROOT / "ARTIFACT_INDEX.json"),
                  "exports": {e["path"]: e["sha256"] for e in C.read(ROOT / "external" / "export_inventory.json")["exports"]},
                  "postexport_sha256": C.filehash(ROOT / "verification" / "postexport.json"),
                  "independent_postexport_sha256": C.filehash(ROOT / "independent_check" / "postexport.json"),
                  "fit_ledger_sha256": C.filehash(ROOT / "tables" / "fit_ledger.json"), "utc": C.utc(),
                  "meaning": "immutable Codex intake boundary; EXECUTION_READY_FOR_CODEX is not scientific success"}
            if not (ROOT / "freezes" / "F2.json").exists():
                C.write(ROOT / "freezes" / "F2.json", f2)
            status = "EXECUTION_READY_FOR_CODEX"
            return 0
        finally:
            end = time.time()
            state["sessions"][-1]["end"] = end
            state["active_seconds"] += end - start
            C.write(spath, state)
            stop.set()
            if max_tasks is None:
                led = __import__("ecg_smart_validation_v4.extract", fromlist=["fit_ledger"]).fit_ledger(ROOT)
                comp = {"status": status, "utc": C.utc(), "active_hours": state["active_seconds"] / 3600,
                        "f0_sha256": C.filehash(ROOT / "freezes" / "F0.json"),
                        "f1_sha256": C.filehash(ROOT / "freezes" / "F1.json") if (ROOT / "freezes" / "F1.json").exists() else None,
                        "f2_sha256": C.filehash(ROOT / "freezes" / "F2.json") if (ROOT / "freezes" / "F2.json").exists() else None,
                        "ledger": led, "external_outcomes_semantically_accessed": False,
                        "coordinator_exited": True}
                C.write(ROOT / "completion.json", comp)


def status_cmd():
    out = {"final_completions": len(list((ROOT / "private/final").glob("*/r*/completion.json"))),
           "stability_cells": len(list((ROOT / "private/stability").glob("*/r*/f*/h*/completion.json"))),
           "freezes": sorted(p.name for p in (ROOT / "freezes").glob("*.json")),
           "exports": len(list((ROOT / "external/private/predictions").glob("*.parquet"))),
           "fit_events": len([e for e in C.ledger_events(ROOT) if e["event"] == "start"])}
    cp = ROOT / "coordinator.json"
    if cp.exists():
        c = C.read(cp)
        try:
            os.kill(c["pid"], 0)
            alive = True
        except OSError:
            alive = False
        out["coordinator"] = {"pid": c["pid"], "alive": alive, "heartbeat_age_s": time.time() - c["heartbeat"]}
    if (ROOT / "run_state.json").exists():
        out["active_hours_closed"] = C.read(ROOT / "run_state.json")["active_seconds"] / 3600
    if (ROOT / "completion.json").exists():
        out["completion"] = C.read(ROOT / "completion.json")["status"]
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["intake", "run", "status", "verify"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tasks", type=int, default=None, help="profile: run at most N pending fit tasks then stop")
    p.add_argument("--stage", choices=["preexport", "postexport"], default="preexport")
    p.add_argument("--stop-before-f1", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.command == "intake":
        return intake_cmd()
    if a.command == "status":
        return status_cmd()
    if a.command == "verify":
        from ecg_smart_validation_v4.verify import preexport
        frozen = ensure_f0()
        intake = C.Intake()
        if a.stage == "preexport":
            r = preexport(intake, ROOT, frozen, settings(), C.load_config())
        else:
            from ecg_smart_validation_v4.external import verify_exports
            r = verify_exports(ROOT, C.read(ROOT / "freezes" / "F1.json")["inventory"], C.load_config(), intake.ds)
        print(json.dumps({k: v for k, v in r.items() if k not in ("records", "checks")}, indent=1))
        return 0 if r["complete"] else 1
    return run(a.workers, a.max_tasks, a.stop_before_f1)


if __name__ == "__main__":
    raise SystemExit(main())
