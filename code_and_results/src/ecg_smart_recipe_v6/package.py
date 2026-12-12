

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_attenuation_v5.core import REPO, IntegrityError, filehash, read, utc, write
from ecg_smart_attenuation_v5.fitting import ledger_events

from . import evaluate as E
from .pipeline import profile_raw, raw_components
from .sources import TRACKED, load_config, parent_ids

EXCLUDED = {"ARTIFACT_INDEX.json", "freezes/F2.json", "completion.json", "CODEX_RETURN.md",
            "verification/final_packaging_check.json", "coordinator.lock", "run_state.json", "fit_events.lock",
            "tasks.lock"}
POST = ("independent_check/package", "independent_check/corruption_postclosure")


def controls(root):
    return [json.loads(x) for x in (root / "intake/control_inventory.jsonl").read_text().splitlines()]


def aggregate(root):
    cfg = load_config()
    t = root / "tables"
    t.mkdir(exist_ok=True)
    b = E.build(root, controls(root))
    for n in ("arm_metrics", "profile_metrics", "policy_counts", "selected_alpha"):
        b[n].to_csv(t / f"{n}.csv", index=False)
    con = E.contrasts(b["arm_metrics"])
    con.to_csv(t / "contrasts.csv", index=False)
    E.repeat_metrics(b["arm_metrics"]).to_csv(t / "repeat_metrics.csv", index=False)
    E.training_amount(b["arm_metrics"]).to_csv(t / "training_amount_interactions.csv", index=False)
    E.policy_rates(b["policy_counts"]).to_csv(t / "policy_rates.csv", index=False)
    E.half_stability(b["_preds"], b["selected_alpha"]).to_csv(t / "half_stability.csv", index=False)
    E.historical_context(con).to_csv(t / "historical_context.csv", index=False)
    tasks = {}
    for x in (root / "tasks.jsonl").read_text().splitlines():
        e = json.loads(x)
        tasks[e["task"]] = e["state"]
    bad = sorted(k for k, v in tasks.items() if v != "accepted")
    r = E.routing(con, cfg["routing"], not bad, bad)
    write(t / "routing.json", r)
    print("route", r["route"])


def runtime(root):
    ev = ledger_events(root)
    out = {}
    for kind in ("ebm", "sigmoid"):
        st = [e for e in ev if e["kind"] == kind and e["event"] == "start"]
        co = [e for e in ev if e["kind"] == kind and e["event"] == "complete"]
        out[kind] = {"started": len(st), "completed": len(co), "failed": sum(e["event"] == "failed" for e in ev
                                                                              if e["kind"] == kind),
                     "wall_seconds_sum": float(sum(e.get("wall", 0) for e in co)),
                     "cpu_seconds_sum": float(sum(e.get("cpu", 0) for e in co))}
    out["ebm"]["internal_bag_instances"] = int(sum(e.get("native_bags", 0) for e in ev if e["kind"] == "ebm" and
                                                   e["event"] == "complete"))
    out["ebm"]["parent_fits"] = sum(1 for e in ev if e["kind"] == "ebm" and e["event"] == "complete" and
                                    e["identity"].endswith("/parent"))
    tasks = [json.loads(x) for x in (root / "tasks.jsonl").read_text().splitlines()]
    rs = read(root / "run_state.json")

    pid = "full/r2027/f0"
    m = read(root / "private/parents" / pid / "parent/completion.json")
    model = joblib.load(root / "private/parents" / pid / "parent" / m["attempt"] / "model.joblib")
    rng = np.random.default_rng(20261129)
    X = rng.normal(size=(128, 74))
    fz = read(root / "private/contexts" / pid / "scoring_freeze.json")
    cal = fz["profiles"][fz["arms"]["RAW_1SE_BASELINE"]]["sigmoids"]["final"]["calibrator"]
    from ecg_smart_interactions.estimators import apply_sigmoid

    def timeit(fn):
        for _ in range(5):
            fn()
        v = []
        for _ in range(20):
            t0 = time.perf_counter()
            fn()
            v.append(time.perf_counter() - t0)
        return float(np.median(v) * 1e3)
    lat = {"fixture": "128 x 74 standard-normal synthetic rows, seed 20261129 (not patient data)",
           "native_predict_proba_plus_sigmoid_ms": timeit(lambda: apply_sigmoid(cal, model.predict_proba(X)[:, 1])),
           "raw_profile_wrapper_ms": timeit(lambda: apply_sigmoid(cal, profile_raw(
               *(lambda c: (c["z_base"], c["I_raw"]))(raw_components(model, X)), fz["selector"][
                   "RAW_1SE_BASELINE_alpha"]))),
           "load_average": os.getloadavg(), "note": "shared machine; descriptive only"}
    du = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    rec = {"fit_counts": out, "active_wall_seconds": rs["active_seconds"], "sessions": rs["sessions"],
           "peak_worker_maxrss_bytes": max([t.get("maxrss_bytes", 0) for t in tasks] or [0]),
           "latency": lat, "storage_bytes_private_root": du, "reused": {"parents": 33, "half_clones": 90,
                                                                        "full_clones": 6, "profiles": 160,
                                                                        "sigmoid_identities": 640, "controls": 90},
           "threads_per_fit": 1}
    write(root / "tables/runtime.json", rec)
    write(root / "tables/fit_counts.json", {"requested": {"ebm": 51, "sigmoid": 260}, **out,
                                            "units": "EBM identities, internal bags, sigmoid identities, profiles "
                                                     "and logical cells are distinct units"})
    print(json.dumps(out))


def coverage(root):
    t = root / "tables"
    tasks = {}
    for x in (root / "tasks.jsonl").read_text().splitlines():
        e = json.loads(x)
        tasks[e["task"]] = e["state"]
    am, pm = pd.read_csv(t / "arm_metrics.csv"), pd.read_csv(t / "profile_metrics.csv")
    ver = read(root / "verification/producer.json")
    chk = read(root / "independent_check/science.json")
    cor = read(root / "independent_check/corruption.json")
    elig = (TRACKED / "data_eligibility.csv").exists() and (TRACKED / "data_eligibility_receipt.json").exists()
    ev = ledger_events(root)
    counts = {"ebm_completed": len({e["identity"] for e in ev if e["kind"] == "ebm" and e["event"] == "complete"}),
              "sigmoid_completed": len({e["identity"] for e in ev if e["kind"] == "sigmoid" and
                                        e["event"] == "complete"}),
              "contexts_accepted": sum(v == "accepted" for k, v in tasks.items() if k.startswith("context::")),
              "profiles": int(pm[["context", "profile_key"]].drop_duplicates().shape[0]),
              "cells": int(am[["context", "arm"]].drop_duplicates().shape[0]),
              "controls": int(am[am.arm.isin(["ADD_F", "HGB4_F"])][["context", "arm"]].drop_duplicates().shape[0]),
              "selectors": int(pd.read_csv(t / "selected_alpha.csv").shape[0])}
    want = {"ebm_completed": 51, "sigmoid_completed": 260, "contexts_accepted": 45, "profiles": 225, "cells": 270,
            "controls": 90, "selectors": 45}
    ready = counts == want and ver["n_errors"] == 0 and chk["n_failed"] == 0 and cor["all_pass"] and elig and \
        all(v == "accepted" for v in tasks.values())
    out = {"counts": counts, "expected": want, "producer_errors": ver["n_errors"], "checker_failed": chk["n_failed"],
           "corruption_all_pass": cor["all_pass"], "lane_B_closed": elig,
           "questions": {"Q1": "contrasts.csv RAW_ADAPT minus GLOBAL (full, half)",
                         "Q2": "contrasts.csv RAW_1SE_BASELINE rows; selected_alpha.csv",
                         "Q3": "contrasts.csv ap/pauc/brier; policy_counts.csv; policy_rates.csv",
                         "Q4": "contrasts.csv vs ADD_F and HGB4_F",
                         "Q5": "data_eligibility.csv (Lane B)", "Q6": "verification.json"},
           "disposition": "EXECUTION_READY_FOR_CODEX" if ready else "UNRESOLVED_HARD_BLOCK"}
    write(t / "coverage.json", out)
    print(json.dumps(counts), out["disposition"])


def tracked(root):
    TRACKED.mkdir(parents=True, exist_ok=True)
    t = root / "tables"
    names = ("arm_metrics.csv", "profile_metrics.csv", "contrasts.csv", "repeat_metrics.csv",
             "training_amount_interactions.csv", "selected_alpha.csv", "policy_counts.csv", "policy_rates.csv",
             "half_stability.csv", "historical_context.csv", "routing.json", "runtime.json", "fit_counts.json",
             "coverage.json")
    for n in names:
        f = t / n
        if f.suffix == ".csv" and {"row_index", "label"} & set(pd.read_csv(f, nrows=0).columns):
            raise IntegrityError(f"row-level column in {n}")
        shutil.copy2(f, TRACKED / n)
    rows = [json.loads(x) for x in (root / "intake/source_manifest.jsonl").read_text().splitlines()]
    write(TRACKED / "source_summary.json", {
        "parents": len(rows), "categories": {c: sum(r["category"] == c for r in rows) for c in
                                             sorted({r["category"] for r in rows})},
        "rows": [{k: r.get(k) for k in ("parent_id", "category", "source_campaign", "source_completion",
                                        "source_completion_sha256", "model_sha256", "fixed_recipe",
                                        "parent_signature_match", "v5_F2_sha256")} for r in rows],
        "controls": len(controls(root)), "fixed_recipe": rows[0]["fixed_recipe"]})
    ver = {"producer": read(root / "verification/producer.json"),
           "independent_science": read(root / "independent_check/science.json"),
           "corruption": read(root / "independent_check/corruption.json"),
           "synthetic": {k: read(root / "verification/synthetic_tests.json")[k] for k in ("n_tests", "failed",
                                                                                         "all_passed", "run")}}
    for k in ("producer", "independent_science"):
        ver[k] = {kk: vv for kk, vv in ver[k].items() if kk not in ("checks",)}
    write(TRACKED / "verification.json", ver)
    rd = TRACKED / "receipts"
    rd.mkdir(exist_ok=True)
    for rel in ("intake/identity_graph.json", "intake/schemas.json", "intake/intake_receipt.json", "freezes/F0.json"):
        shutil.copy2(root / rel, rd / Path(rel).name)
        os.chmod(rd / Path(rel).name, 0o644)
    for f in sorted((root / "freezes").glob("F0_AMENDMENT_*.json")):
        shutil.copy2(f, rd / f.name)
    print("tracked copied")


def index(root):
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        r = str(p.relative_to(root))
        if r in EXCLUDED or r.endswith(".tmp") or r.startswith(POST):
            continue
        rows.append({"path": r, "sha256": filehash(p), "bytes": p.stat().st_size, "schema": "v6.schema.1",
                     "privacy": "private_row_level" if r.startswith("private/") or "fit_events" in r else "aggregate",
                     "role": r.split("/")[0]})
    write(root / "ARTIFACT_INDEX.json", {"kind": "v6_artifact_index", "created_utc": utc(), "n": len(rows),
                                         "artifacts": rows, "excluded": sorted(EXCLUDED) + [f"{x}*" for x in POST]})
    print("index", filehash(root / "ARTIFACT_INDEX.json"))


def f2(root):
    p = root / "freezes/F2.json"
    if p.exists():
        raise IntegrityError("F2 exists")
    cov = read(root / "tables/coverage.json")
    write(p, {"kind": "v6_F2", "created_utc": utc(), "f0_sha256": filehash(root / "freezes/F0.json"),
              "amendments": {f.name: filehash(f) for f in sorted((root / "freezes").glob("F0_AMENDMENT_*.json"))},
              "artifact_index_sha256": filehash(root / "ARTIFACT_INDEX.json"), "coverage": cov,
              "disposition": cov["disposition"], "external_access": False})
    os.chmod(p, 0o444)
    print("F2", filehash(p))


def complete(root):
    cov = read(root / "tables/coverage.json")
    post = {str(f.relative_to(root)): filehash(f) for f in sorted((root / "independent_check").glob("*.json"))
            if str(f.relative_to(root)).startswith(POST)}
    write(root / "completion.json", {"kind": "v6_completion", "utc": utc(), "f2_sha256": filehash(root / "freezes/F2.json"),
                                     "disposition": cov["disposition"], "post_closure_receipts": post,
                                     "return_sha256": filehash(root / "CODEX_RETURN.md"), "counts": cov["counts"]})
    print("completion", filehash(root / "completion.json"))


def final_check(root):
    idx, f2r, c = read(root / "ARTIFACT_INDEX.json"), read(root / "freezes/F2.json"), read(root / "completion.json")
    bad = [e["path"] for e in idx["artifacts"] if filehash(root / e["path"]) != e["sha256"]]
    out = {"utc": utc(), "index_unchanged": not bad, "f2_binds_index": f2r["artifact_index_sha256"] ==
           filehash(root / "ARTIFACT_INDEX.json"), "completion_binds_f2": c["f2_sha256"] == filehash(root / "freezes/F2.json"),
           "return_bound": c["return_sha256"] == filehash(root / "CODEX_RETURN.md"),
           "f2_sha256": filehash(root / "freezes/F2.json"), "completion_sha256": filehash(root / "completion.json")}
    out["pass"] = all(out[k] for k in ("index_unchanged", "f2_binds_index", "completion_binds_f2", "return_bound"))
    write(root / "verification/final_packaging_check.json", out)
    print(json.dumps(out))
    return 0 if out["pass"] else 1


def main(root: Path, step: str) -> int:
    fn = {"aggregate": aggregate, "runtime": runtime, "coverage": coverage, "tracked": tracked, "index": index,
          "f2": f2, "complete": complete, "final-check": final_check}[step]
    r = fn(root)
    return r if isinstance(r, int) else 0
