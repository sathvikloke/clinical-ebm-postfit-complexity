


from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba

from . import components as K
from .core import REPO, S3, TRACKED, DevIntake, IntegrityError, filehash, parent_ids, read, utc, write
from .fitting import ledger_events

EXCLUDED = {"ARTIFACT_INDEX.json", "freezes/F2.json", "completion.json", "CODEX_RETURN.md",
            "verification/final_packaging_check.json", "coordinator.json", "coordinator.lock", "run_state.json",
            "fit_events.lock", "tasks.lock"}
POST_CLOSURE_PREFIXES = ("independent_check/package", "independent_check/corruption_postclosure")


def _time(fn, reps=20, warm=5):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return {"median_ms": float(np.median(out) * 1e3), "p90_ms": float(np.quantile(out, 0.9) * 1e3),
            "reps": reps, "warmup": warm}


def extract_costs(root: Path) -> dict:
    intake = DevIntake()
    inv = {json.loads(x)["parent_id"]: json.loads(x) for x in
           (root / "intake/source_parent_inventory.jsonl").read_text().splitlines()}
    chosen = ["full/r2027/f0", "half/r2027/f0/h0"]
    lat = []
    for pid in chosen:
        rec = inv[pid]
        t = time.perf_counter()
        model = joblib.load(REPO / rec["model_path"])
        cold = time.perf_counter() - t
        pdir = root / "private/parents" / pid
        t = time.perf_counter()
        arrays = dict(np.load(pdir / "parent_sidecar.npz"))
        cold_side = time.perf_counter() - t
        fz = read(pdir / "parent_freeze.json")
        ev = intake.parent_sets(pid)["eval"]
        X = S3.matrix(intake.ds, intake.fs, ev)
        evs = K.evaluators(model, arrays)
        sel = fz["selection"]["PURE"]["selected_profile"]
        prof = fz["profiles"][sel]
        for bs in (1, 128):
            Xb = np.ascontiguousarray(X[:bs])

            def native():
                apply_sigmoid(fz["profiles"]["COMMON/alpha_1p0"]["sigmoids"]["final"]["calibrator"],
                              positive_proba(model, Xb))

            def wrapped():
                c = K.components(model, arrays, Xb, evs)
                z = K.profile_score(c["z_base"], c["I_raw"], c["I_pure"], "PURE", prof["alpha"])
                apply_sigmoid(prof["sigmoids"]["final"]["calibrator"], 1 / (1 + np.exp(-z)))
            lat.append({"parent_id": pid, "batch": bs, "path": "native GLOBAL (predict_proba + sigmoid)",
                        **_time(native)})
            lat.append({"parent_id": pid, "batch": bs, "path": "canonical wrapped PURE_ADAPT (decision_function, "
                        "eval_terms x3 incl. pure and support copies, profile, sigmoid)", **_time(wrapped)})
        lat.append({"parent_id": pid, "batch": None, "path": "cold load model.joblib", "median_ms": cold * 1e3})
        lat.append({"parent_id": pid, "batch": None, "path": "cold load parent_sidecar.npz",
                    "median_ms": cold_side * 1e3})
    sizes = []
    for pid in parent_ids():
        pdir = root / "private/parents" / pid
        man = read(pdir / "parent_sidecar.json")
        terms = man["terms"]
        sizes.append({"parent_id": pid, "model_bytes": (REPO / inv[pid]["model_path"]).stat().st_size,
                      "sidecar_npz_bytes": (pdir / "parent_sidecar.npz").stat().st_size,
                      "pair_terms": len(terms), "active_cells": sum(t["active_cells"] for t in terms),
                      "joint_empty_active_cells": sum(t["joint_empty_active_cells"] for t in terms),
                      "unsupported_cells": sum(t["unsupported_cells"] for t in terms),
                      "nonfinite_outside_support": sum(t["nonfinite_outside_support"] for t in terms),
                      "max_reference_pure_diff": max(t["reference_pure_max_abs_diff"] for t in terms),
                      "max_tensor_reconstruction": max(t["reconstruction"] for t in terms),
                      "max_tensor_purity": max(max(t["row_purity"], t["col_purity"]) for t in terms),
                      "eval_off_support_rows": read(pdir / "evaluation_receipt.json")["eval_off_support_rows"],
                      "n_eval": read(pdir / "evaluation_receipt.json")["n_eval"]})
    clone_side = []
    for pid in parent_ids():
        for j in range(3):
            d = root / "private/clones" / pid / f"c{j}"
            m = read(d / "completion.json")
            b = read(d / m["attempt"] / "bridge.json")
            man = read(d / m["attempt"] / "sidecar.json")
            clone_side.append({"parent_id": pid, "clone": j, "fit_s": b["timing"]["fit"],
                               "sidecar_s": b["timing"]["sidecar"], "components_s": b["timing"]["components"],
                               "raw_oof_bridge_max_abs": b["raw_oof_bridge_max_abs"],
                               "raw_oof_bridge_exact": b["raw_oof_bridge_exact"], "trace_ok": b["trace_ok"],
                               "score_reconstruction_max_abs": b["score_reconstruction_max_abs"],
                               "held_off_support_rows": b["held_off_support_rows"], "n_held": b["n_held"],
                               "pair_terms": man["n_pair_terms"],
                               "joint_empty_active_cells": sum(t["joint_empty_active_cells"] for t in man["terms"]),
                               "max_reference_pure_diff": max([t["reference_pure_max_abs_diff"] for t in
                                                               man["terms"]] or [0.0])})
    ev = ledger_events(root)
    res = {}
    for kind in ("ebm", "sigmoid"):
        st = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        co = [e for e in ev if e["kind"] == kind and e["event"] == "complete"]
        fa = [e for e in ev if e["kind"] == kind and e["event"] == "failed"]
        res[kind] = {"requested_identities": 135 if kind == "ebm" else 1620, "started": len(st),
                     "completed": len(co), "failed": len(fa), "unique_completed": len({e["identity"] for e in co}),
                     "wall_seconds_sum": float(sum(e.get("wall", 0.0) for e in co)),
                     "cpu_seconds_sum": float(sum(e.get("cpu", 0.0) for e in co))}
    res["ebm"]["internal_bag_instances_completed"] = int(sum(e.get("native_bags", 0) for e in ev
                                                              if e["kind"] == "ebm" and e["event"] == "complete"))
    tasks = [json.loads(x) for x in (root / "tasks.jsonl").read_text().splitlines()]
    rss = [t.get("maxrss_bytes") for t in tasks if t.get("maxrss_bytes")]
    rs = read(root / "run_state.json")
    par = [read(root / "private/parents" / p / "evaluation_receipt.json")["timing"] for p in parent_ids()]
    du = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    resource = {"calls": res, "reused_parent_models": 45, "reused_control_cells": 105, "logical_arm_aliases": 330,
                "new_parent_fits": 0, "new_baseline_fits": 0, "verifier_fitting_calls": 0,
                "active_wall_seconds_total": rs["active_seconds"], "sessions": rs["sessions"],
                "peak_worker_maxrss_bytes": max(rss) if rss else None,
                "phase_seconds": {"clone_fit_sum": float(sum(c["fit_s"] for c in clone_side)),
                                  "clone_sidecar_sum": float(sum(c["sidecar_s"] for c in clone_side)),
                                  "clone_components_sum": float(sum(c["components_s"] for c in clone_side)),
                                  "parent_sigmoids_and_selection_sum": float(sum(p["sigmoids_and_selection"]
                                                                                 for p in par)),
                                  "parent_outer_scoring_sum": float(sum(p["outer_scoring"] for p in par)),
                                  "parent_wall_sum": float(sum(p["parent_wall"] for p in par))},
                "storage_bytes_private_root": du, "threads_per_fit": 1,
                "load_average_at_extraction": os.getloadavg(),
                "caveat": "latency measured on a shared machine; wrapped path is the canonical auditable adapter "
                          "(no optimized zero-alpha scorer implemented)"}
    out = root / "tables"
    pd.DataFrame(lat).to_csv(out / "latency.csv", index=False)
    pd.DataFrame(sizes).to_csv(out / "parent_sidecar_support.csv", index=False)
    pd.DataFrame(clone_side).to_csv(out / "clone_bridge_support.csv", index=False)
    write(out / "resource_summary.json", resource)
    return resource


def copy_tracked(root: Path):
    TRACKED.mkdir(parents=True, exist_ok=True)
    t = root / "tables"
    for f in sorted(t.glob("*")):
        if f.suffix in (".csv", ".json"):
            if f.suffix == ".csv" and {"row_index", "label"} & set(pd.read_csv(f, nrows=0).columns):
                raise IntegrityError(f"row-level column in aggregate table {f.name}")
            shutil.copy2(f, TRACKED / f.name)
    rd = TRACKED / "receipts"
    rd.mkdir(exist_ok=True)
    for rel in ("intake/source_parent_inventory.jsonl", "intake/control_inventory.jsonl", "intake/reuse_bridge.json",
                "intake/expected_graph.json", "intake/schemas.json", "intake/intake_receipt.json",
                "freezes/F0.json"):
        shutil.copy2(root / rel, rd / Path(rel).name)
    for f in sorted((root / "freezes").glob("F0_AMENDMENT_*.json")):
        shutil.copy2(f, rd / f.name)
    for f in sorted((root / "verification").glob("*.json")):
        shutil.copy2(f, rd / f.name)
    for f in sorted((root / "independent_check").glob("*.json")):
        shutil.copy2(f, rd / f"checker_{f.name}")


def artifact_index(root: Path) -> Path:
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        r = str(p.relative_to(root))
        if r in EXCLUDED or r.endswith(".tmp") or ".lock" in r or r.startswith(POST_CLOSURE_PREFIXES):
            continue
        priv = "private_row_level" if r.startswith("private/") or p.suffix in (".joblib", ".npz") or \
            "fit_events" in r else "aggregate_or_receipt"
        rows.append({"path": r, "sha256": filehash(p), "bytes": p.stat().st_size, "privacy": priv,
                     "role": r.split("/")[0]})
    out = root / "ARTIFACT_INDEX.json"
    write(out, {"kind": "v5_artifact_index", "created_utc": utc(), "n": len(rows), "artifacts": rows,
                "excluded_from_hash_members": sorted(EXCLUDED) + [f"{x}*" for x in POST_CLOSURE_PREFIXES]})
    return out


def f2(root: Path, disposition: str, coverage: dict) -> Path:
    p = root / "freezes/F2.json"
    if p.exists():
        raise IntegrityError("F2 already exists; a correction is a separately named amendment package")
    rec = {"kind": "v5_F2", "created_utc": utc(), "f0_sha256": filehash(root / "freezes/F0.json"),
           "amendments": {f.name: filehash(f) for f in sorted((root / "freezes").glob("F0_AMENDMENT_*.json"))},
           "artifact_index_sha256": filehash(root / "ARTIFACT_INDEX.json"),
           "verification": {f"verification/{f.name}": filehash(f) for f in sorted((root / "verification")
                                                                                   .glob("*.json"))},
           "independent_check": {f"independent_check/{f.name}": filehash(f) for f in
                                 sorted((root / "independent_check").glob("*.json"))
                                 if not str(f.relative_to(root)).startswith(POST_CLOSURE_PREFIXES)},
           "coverage": coverage, "disposition": disposition, "external_access": False}
    write(p, rec)
    os.chmod(p, 0o444)
    return p


def coverage(root: Path) -> dict:
    t = root / "tables"
    ev = ledger_events(root)
    am = pd.read_csv(t / "arm_metrics.csv")
    pm = pd.read_csv(t / "profile_metrics.csv")
    tasks = {}
    for x in (root / "tasks.jsonl").read_text().splitlines():
        e = json.loads(x)
        tasks[e["task"]] = e["state"]
    blocked = sorted(k for k, v in tasks.items() if v.startswith(("blocked", "failed")))
    ver = read(root / "verification/producer_complete.json")
    chk = read(root / "independent_check/science.json")
    cor = read(root / "independent_check/corruption.json")
    counts = {"parents_authenticated": 45,
              "clones_accepted": sum(v == "accepted" for k, v in tasks.items() if k.startswith("clone::")),
              "ebm_completed_identities": len({e["identity"] for e in ev if e["kind"] == "ebm" and
                                               e["event"] == "complete"}),
              "sigmoid_completed_identities": len({e["identity"] for e in ev if e["kind"] == "sigmoid" and
                                                   e["event"] == "complete"}),
              "profiles_evaluated": int(pm[["context", "profile_key"]].drop_duplicates().shape[0]),
              "logical_cells": int(am[["context", "arm"]].drop_duplicates().shape[0])}
    ready = counts == {"parents_authenticated": 45, "clones_accepted": 135, "ebm_completed_identities": 135,
                       "sigmoid_completed_identities": 1620, "profiles_evaluated": 405, "logical_cells": 330} and \
        not blocked and ver["n_errors"] == 0 and chk["n_failed"] == 0 and cor["all_pass"]
    cards = {"V5-01": ["intake/source_parent_inventory.jsonl", "intake/control_inventory.jsonl",
                       "intake/reuse_bridge.json", "intake/input_manifest.json", "intake/expected_graph.json"],
             "V5-02": ["verification/synthetic_tests.json", "private/*/parent_sidecar.json",
                       "tables/parent_sidecar_support.csv"],
             "V5-03": ["private/clones/*/c*/attempt_*/bridge.json", "tables/clone_bridge_support.csv",
                       "fit_events.jsonl"],
             "V5-04": ["private/parents/*/parent_freeze.json", "tables/training_controls.csv",
                       "tables/selected_alpha.csv", "tables/profile_inventory.csv"],
             "V5-05": ["tables/arm_metrics.csv (full)", "tables/profile_metrics.csv (full)",
                       "tables/policy_counts.csv", "tables/subgroup_metrics.csv", "tables/contrasts.csv"],
             "V5-06": ["tables/arm_metrics.csv (half)", "tables/half_agreement.csv",
                       "tables/component_magnitudes.csv"],
             "V5-07": ["tables/latency.csv", "tables/resource_summary.json", "tables/parent_sidecar_support.csv"],
             "V5-08": ["tables/contrasts.csv", "tables/profile_curve_contrasts.csv", "tables/routing.json"],
             "V5-09": ["verification/producer_complete.json", "independent_check/science.json",
                       "independent_check/corruption.json", "ARTIFACT_INDEX.json", "freezes/F2.json"],
             "V5-10": ["CODEX_RETURN.md", "completion.json"]}
    out = {"counts": counts, "blocked_tasks": blocked, "producer_errors": ver["n_errors"],
           "checker_failed": chk["n_failed"], "corruption_all_pass": cor["all_pass"], "work_cards": cards,
           "disposition": "EXECUTION_READY_FOR_CODEX" if ready else "UNRESOLVED_HARD_BLOCK"}
    write(t / "coverage.json", out)
    return out


def complete(root: Path) -> Path:
    f2p = root / "freezes/F2.json"
    post = {str(f.relative_to(root)): filehash(f) for f in sorted((root / "independent_check").glob("*.json"))
            if str(f.relative_to(root)).startswith(POST_CLOSURE_PREFIXES)}
    cov = read(root / "tables/coverage.json")
    ret = root / "CODEX_RETURN.md"
    rec = {"kind": "v5_completion", "utc": utc(), "f2_sha256": filehash(f2p), "disposition": cov["disposition"],
           "post_closure_receipts": post, "return_sha256": filehash(ret) if ret.exists() else None,
           "counts": cov["counts"]}
    write(root / "completion.json", rec)
    return root / "completion.json"


def final_check(root: Path) -> dict:
    idx = read(root / "ARTIFACT_INDEX.json")
    f2r = read(root / "freezes/F2.json")
    comp = read(root / "completion.json")
    bad = [e["path"] for e in idx["artifacts"] if filehash(root / e["path"]) != e["sha256"]]
    out = {"utc": utc(), "index_members_unchanged": not bad, "changed": bad[:5],
           "f2_binds_index": f2r["artifact_index_sha256"] == filehash(root / "ARTIFACT_INDEX.json"),
           "completion_binds_f2": comp["f2_sha256"] == filehash(root / "freezes/F2.json"),
           "return_bound": comp["return_sha256"] == filehash(root / "CODEX_RETURN.md"),
           "f0_bound": f2r["f0_sha256"] == filehash(root / "freezes/F0.json"),
           "f2_sha256": filehash(root / "freezes/F2.json"), "completion_sha256": filehash(root / "completion.json")}
    out["pass"] = all(out[k] for k in ("index_members_unchanged", "f2_binds_index", "completion_binds_f2",
                                       "return_bound", "f0_bound"))
    write(root / "verification/final_packaging_check.json", out)
    return out


def main(root: Path, args) -> int:
    step = getattr(args, "step", "all")
    if step == "coverage":
        print(json.dumps(coverage(root)["counts"]), coverage(root)["disposition"])
    if step == "complete":
        print("completion", filehash(complete(root)))
    if step == "final-check":
        r = final_check(root)
        print(json.dumps(r))
        return 0 if r["pass"] else 1
    if step in ("extract", "all"):
        r = extract_costs(root)
        print(json.dumps({"ebm": r["calls"]["ebm"], "sigmoid": r["calls"]["sigmoid"]}, indent=1))
    if step in ("tables", "all"):
        copy_tracked(root)
        print("tracked aggregates copied")
    if step == "index":
        p = artifact_index(root)
        print("ARTIFACT_INDEX", filehash(p))
    if step == "f2":
        cov = read(root / "tables/coverage.json")
        p = f2(root, cov["disposition"], cov)
        print("F2", filehash(p))
    return 0
