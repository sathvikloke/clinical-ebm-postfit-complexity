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
import shutil
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_capacity_v3 import science as S  # noqa: E402

CONFIG_EXPECTED_ROOT = "artifacts/smart_capacity_alignment/v3"
DOCS_OUT = REPO / "docs/results/smart_capacity_alignment_v3"
SCIENTIFIC_SOURCES = ["configs/smart_capacity_alignment_v3.json", "configs/smart_repair_dev_v2.json",
                      "configs/smart_interactions_v1.json", "scripts/smart_repair_dev_v2.py",
                      "src/ecg_smart_capacity_v3/__init__.py", "src/ecg_smart_capacity_v3/science.py",
                      "src/ecg_smart_interactions/cells.py", "src/ecg_smart_interactions/core.py",
                      "src/ecg_smart_interactions/data.py", "src/ecg_smart_interactions/estimators.py",
                      "src/ecg_smart_interactions/selectors.py", "src/ecg_smart_reciprocal/data.py",
                      "src/ecg_smart_reciprocal/metrics.py", "src/ecg_smart_reciprocal/common.py"]
OPERATIONAL_SOURCES = ["scripts/smart_capacity_alignment_v3.py", "src/ecg_smart_capacity_v3/analysis.py",
                       "src/ecg_smart_capacity_v3/verify.py"]


def load_settings():
    cfg = S.read(S.CONFIG)
    if cfg["output_root"] != CONFIG_EXPECTED_ROOT or cfg["data_contract"]["external_access"] is not False:
        raise ValueError("development-only output/access contract changed")
    return S.Settings(cfg), REPO / cfg["output_root"]


def library_sources():
    import interpret
    import sklearn
    ip = Path(interpret.__file__).parent
    sp = Path(sklearn.__file__).parent
    files = {"interpret/glassbox/_ebm/_ebm.py": ip / "glassbox/_ebm/_ebm.py",
             "interpret/glassbox/_ebm/_boost.py": ip / "glassbox/_ebm/_boost.py",
             "interpret/utils/_measure_interactions.py": ip / "utils/_measure_interactions.py",
             "sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py":
                 sp / "ensemble/_hist_gradient_boosting/gradient_boosting.py",
             "sklearn/calibration.py": sp / "calibration.py", "sklearn/metrics/_ranking.py": sp / "metrics/_ranking.py",
             "sklearn/model_selection/_split.py": sp / "model_selection/_split.py"}
    return {k: S.filehash(v) for k, v in files.items()}


def confirm_library_locations():

    import interpret
    text = (Path(interpret.__file__).parent / "glassbox/_ebm/_ebm.py").read_text().splitlines()
    def find(needle):
        return [i + 1 for i, line in enumerate(text) if needle in line]
    return {"explicit_bag_column": find("bag = bags[:, idx]"),
            "native_rank_call": find("delayed(rank_interactions)"),
            "native_rank_forwards_reg_lambda": find("reg_lambda=reg_lambda,"),
            "native_rank_average_merge": find("pair_ranks[indices] = old_mean + ("),
            "native_select_nsmallest": find("boost_groups = heapq.nsmallest("),
            "interaction_stage_early_stopping": find("intercept_rounds=0,  # intercept should already be close for pairs")}


def identity(settings):
    from ecg_smart_interactions.core import runtime_identity
    from ecg_smart_interactions.cells import TIE_TOL
    v1 = settings.v1
    data_files = [v1["inputs"]["derivation"], v1["inputs"]["feature_source"], v1["inputs"]["group_source"],
                  v1["inputs"]["split_source"]]
    hashes = {p: S.filehash(REPO / p) for p in SCIENTIFIC_SOURCES + data_files}
    if hashes[v1["inputs"]["derivation"]] != settings.cfg["data_contract"]["derivation_sha256"]:
        raise S.IntegrityError("derivation hash differs from v3 data contract")
    if hashes[v1["inputs"]["feature_source"]] != settings.cfg["data_contract"]["feature_manifest_sha256"]:
        raise S.IntegrityError("feature manifest hash differs from v3 data contract")
    rt = runtime_identity()
    for x in ("platform", "interpret_location", "threads"):
        rt.pop(x, None)
    if rt["interpret"] != "0.7.8" or rt["sklearn"] != "1.6.1" or rt["numpy"] != "2.1.3" or rt["scipy"] != "1.15.3" \
            or rt["pandas"] != "2.2.3":
        raise S.IntegrityError(f"pinned library versions differ: {rt}")
    v2freeze = S.read(S.V2_ROOT / "freeze.json")
    reuse = {}
    for r in (2027, 2028, 2029):
        for f in range(5):
            p = S.V2_ROOT / "cells" / f"r{r}" / f"f{f}" / "REG_NONE" / "completion.json"
            reuse[f"r{r}f{f}"] = S.filehash(p)
    return {"study_id": settings.cfg["study_id"], "hashes": hashes, "library_sources": library_sources(),
            "runtime": rt, "resolved_parameters": S.resolved_parameter_maps(settings),
            "library_locations": confirm_library_locations(),
            "resolutions": {
                "feature_manifest_keys": {"compact_predictors25": "compact_predictors (25)",
                                          "full_predictors74": "full_predictors (74)"},
                "pair_universe": "ascending (i, j), i<j, frozen manifest order; C 300, F 2701",
                "seed_bridge": "v2 seed() with salt 'smart_repair_dev_v2' imported read-only from the frozen v2 runner; "
                               "learner seed(repeat,rows,'learner'); bags grouped_bags(y,groups,repeat,rows); "
                               "selector/input/capacity/candidate excluded",
                "hgb_seed": "v2 learner seed; numerically inert for HGB without early stopping and n<200000 rows",
                "selection": f"ecg_smart_interactions.cells.select_candidate TIE_TOL={TIE_TOL}; inner raw scores",
                "calibration": "ecg_smart_interactions.estimators.fit_sigmoid/apply_sigmoid, CLIP 1e-15",
                "threshold": "ecg_smart_reciprocal.metrics.design_threshold target 0.90; positive iff p>=cutoff",
                "aligned_scoring": "measure_interactions(..., init_score=reference, reg_lambda=candidate, "
                                   "min_samples_leaf=20, min_hessian=1e-4, reg_alpha=0, max_delta_step=0, "
                                   "max_interaction_bins=16, objective=log_loss)",
                "native_selection": "integer interactions=k with explicit (n,4) group bags; pinned InterpretML "
                                    "bag-conditioned FAST ranks averaged across bags",
                "best_iteration": "counts executed boosting steps per stage and bag; cap = max_rounds x stage terms"},
            "reuse": {"v2_freeze_digest": v2freeze["identity_digest"], "v2_reg_none_completions": reuse},
            "external_access": False}


def ensure_freeze(root, ident, create=False):
    p = root / "freeze.json"
    if p.exists():
        saved = S.read(p)
        if saved["identity"] != ident or saved["identity_digest"] != S.digest(ident):
            diff = [k for k in ident if saved["identity"].get(k) != ident[k]]
            raise ValueError(f"resume refused: immutable scientific identity differs in {diff}")
    elif create:
        root.mkdir(parents=True, exist_ok=True)
        S.write(p, {"identity": ident, "identity_digest": S.digest(ident),
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    else:
        raise ValueError("no scientific freeze")
    return S.digest(ident)



def task_graph(settings):
    arms = S.arm_registry(settings)
    parts = [(r, f) for r in (2027, 2028, 2029) for f in range(5)]
    tasks = [{"name": "PROBES", "stage": 1, "kind": "probes"}]
    for r, f in parts:
        for arm in ("NAT_F_K10_B16", "NAT_C_K10_B16", "ADD_F"):
            tasks.append({"name": f"{arm}:r{r}f{f}", "stage": 2, "kind": "cells", "arms": [arm], "repeat": r, "fold": f})
    stage3 = [a for a in arms if a.startswith("NAT_") and a not in ("NAT_F_K10_B16", "NAT_C_K10_B16")]
    stage3 = sorted(stage3, key=lambda a: (a[4] != "F", -int(a.split("_K")[1].split("_")[0]), a)) + ["HGB24_F", "HGB24_C"]
    for arm in stage3:
        for r, f in parts:
            tasks.append({"name": f"{arm}:r{r}f{f}", "stage": 3, "kind": "cells", "arms": [arm], "repeat": r, "fold": f})
    for r, f in parts:
        tasks.append({"name": f"ALN:r{r}f{f}", "stage": 4, "kind": "cells", "arms": ["ALN_FAST_C", "ALN_FREQ_C"],
                      "repeat": r, "fold": f})
    return tasks


def task_done(root, task):
    if task["kind"] == "probes":
        return len(list((root / "probes").glob("*/completion.json"))) == 8
    return all((root / "cells" / f"r{task['repeat']}" / f"f{task['fold']}" / a / "completion.json").exists()
               for a in task["arms"])


_CACHE = {}


def _worker_context(frozen):
    if "ds" not in _CACHE:
        from ecg_smart_interactions.data import load_dataset, load_splits
        settings, root = load_settings()
        if ensure_freeze(root, identity(settings)) != frozen:
            raise ValueError("worker identity differs from coordinator freeze")
        ds = load_dataset(settings.v1)
        _CACHE.update(settings=settings, root=root, ds=ds, splits=load_splits(settings.v1, ds))
    return _CACHE


def run_task(task, frozen, deadline):
    ctx = _worker_context(frozen)
    from ecg_smart_interactions.data import outer_partition
    settings, root, ds, splits = ctx["settings"], ctx["root"], ctx["ds"], ctx["splits"]
    rt = S.Runtime(root, frozen, deadline, settings)
    t0 = time.time()
    errors = []
    try:
        if task["kind"] == "probes":
            op = outer_partition(splits, 2027, 0)
            for context in ("outer_train", "inner0_train"):
                for iid in settings.cfg["diagnostics"]["rank_probe_inputs"]:
                    for cand in settings.cfg["diagnostics"]["rank_probe_candidates"]:
                        cand = {"max_bins": int(cand["max_bins"]), "reg_lambda": float(cand["reg_lambda"])}
                        try:
                            S.run_probe(rt, ds, op, context, iid, cand)
                        except S.BudgetExceeded:
                            raise
                        except Exception:
                            try:
                                S.run_probe(rt, ds, op, context, iid, cand)
                            except S.BudgetExceeded:
                                raise
                            except Exception as exc:
                                errors.append({"probe": f"{context}/{iid}/{cand}", "error": repr(exc)})
        else:
            op = outer_partition(splits, task["repeat"], task["fold"])
            arms = S.arm_registry(settings)
            for arm in task["arms"]:
                try:
                    S.run_cell(rt, ds, op, arm, arms[arm])
                except S.BudgetExceeded:
                    raise
                except Exception:

                    try:
                        S.run_cell(rt, ds, op, arm, arms[arm])
                    except S.BudgetExceeded:
                        raise
                    except Exception as exc:
                        errors.append({"arm": arm, "error": repr(exc)})
    except S.BudgetExceeded as exc:
        return {"task": task["name"], "budget": str(exc), "errors": errors, "seconds": time.time() - t0}
    return {"task": task["name"], "errors": errors, "seconds": time.time() - t0, "pid": os.getpid(),
            "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}



def _heartbeat(path, stop):
    while not stop.wait(30):
        try:
            c = S.read(path)
            c["heartbeat"] = time.time()
            S.write(path, c)
        except Exception:
            pass


def post_fit(settings, root, frozen, ds, splits, state, profile=True):
    from ecg_smart_capacity_v3 import analysis as A
    from ecg_smart_capacity_v3.verify import verify_all
    t = root / "tables"
    t.mkdir(exist_ok=True)
    timings = {}
    t0 = time.time()
    bridge = A.bridge_additive_compact(ds, splits, settings)
    S.write(root / "bridge" / "additive_compact_bridge.json", bridge)
    hist = A.historical_controls(ds, splits)
    S.write(root / "bridge" / "historical_controls.json", {k: v for k, v in hist.items()})
    timings["bridge_seconds"] = time.time() - t0
    t0 = time.time()
    dg = root / "tables" / "diagnostics"
    dg.mkdir(parents=True, exist_ok=True)
    if not (dg / "v2_context_selector_diagnostics.csv").exists():
        import pandas as pd
        d = A.v2_selector_diagnostics(ds, splits)
        pd.DataFrame(d["contexts"]).to_csv(dg / "v2_context_selector_diagnostics.csv", index=False)
        pd.DataFrame(d["prediction_pairs"]).to_csv(dg / "v2_selector_prediction_disagreement.csv", index=False)
        pd.DataFrame(d["cells"]).to_csv(dg / "v2_cell_selection_calibration_stopping.csv", index=False)
    import pandas as pd
    pr = A.probe_summaries(root, ds, splits)
    pd.DataFrame([{k: v for k, v in x.items() if k != "v2_reference_bridge"} for x in pr]).to_csv(
        dg / "rank_probes.csv", index=False)
    S.write(dg / "rank_probe_bridges.json", [{"probe": x["probe"], "v2_reference_bridge": x["v2_reference_bridge"]}
                                             for x in pr])
    timings["diagnostics_seconds"] = time.time() - t0
    aliases = A.build_aliases(root, settings, splits)
    cells_done = len(list((root / "cells").glob("r*/f*/*/completion.json")))
    if profile and cells_done == settings.cfg["matrix"]["new_core_evaluations"] and \
            not (t / "latency.csv").exists():
        t0 = time.time()
        prof = A.profile_models(root, ds, splits, settings, bridge)
        prof.to_csv(t / "latency.csv", index=False)
        S.write(t / "latency_context.json", {"loadavg_start": prof.attrs.get("loadavg_start"),
                                             "loadavg_end": os.getloadavg(), "seconds": time.time() - t0,
                                             "process": "coordinator after worker pool exit",
                                             "exclusions": "CSV parsing, disk loading, feature extraction"})
        timings["profiling_seconds"] = time.time() - t0
    t0 = time.time()
    agg = A.aggregate(root, settings, ds, splits, bridge, hist, aliases)
    A.screening_summary(root).to_csv(t / "screening_contexts.csv", index=False)
    S.write(t / "fit_ledger.json", A.fit_ledger(root))
    timings["aggregation_seconds"] = time.time() - t0
    t0 = time.time()
    receipt = verify_all(root, ds, splits, settings, frozen)
    receipt["bridge_complete"] = bridge["complete"]
    receipt["historical_complete"] = hist["complete"]
    receipt["complete"] = receipt["complete"] and bridge["complete"] and hist["complete"] \
        and not agg["incomplete_contrasts"] and len(aliases["aliases"]) == 30
    timings["verification_seconds"] = time.time() - t0
    receipt["post_fit_timings"] = timings
    S.write(root / "verification.json", receipt)
    return receipt, agg, aliases


def run(settings, root, workers, max_tasks=None, only=None, skip_post=False):
    from ecg_smart_interactions.data import load_dataset, load_splits
    root.mkdir(parents=True, exist_ok=True)
    workers = min(workers, settings.cfg["operations"]["max_workers"])
    with (root / "coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another v3 coordinator owns the lock")
        ident = identity(settings)
        frozen = ensure_freeze(root, ident, True)
        cpath = root / "coordinator.json"
        statepath = root / "run_state.json"
        state = S.read(statepath) if statepath.exists() else {"active_seconds": 0.0, "sessions": []}
        last_hb = S.read(cpath).get("heartbeat") if cpath.exists() else None
        for s in state["sessions"]:
            if s.get("end") is None:
                s["end"] = max(s["start"], last_hb or time.time())
                state["active_seconds"] += s["end"] - s["start"]
                s["interrupted"] = True
                s["charged_through"] = "last_heartbeat" if last_hb else "restart_time"
        cap = settings.cfg["operations"]["active_wall_cap_hours"] * 3600
        available = cap - state["active_seconds"]
        if available <= 0:
            raise S.BudgetExceeded("cumulative active cap already reached")
        start = time.time()
        deadline = start + available
        ops = {p: S.filehash(REPO / p) for p in OPERATIONAL_SOURCES}
        state["sessions"].append({"start": start, "end": None, "workers": workers, "max_tasks": max_tasks,
                                  "only": only, "operational_sources": ops, "pid": os.getpid()})
        S.write(statepath, state)
        S.write(cpath, {"pid": os.getpid(), "ppid": os.getppid(), "sid": os.getsid(0), "start": start,
                        "heartbeat": start, "freeze": frozen, "workers": workers})
        stop = threading.Event()
        hb = threading.Thread(target=_heartbeat, args=(cpath, stop), daemon=True)
        hb.start()
        ds = load_dataset(settings.v1)
        splits = load_splits(settings.v1, ds)
        intake = {"pairs": {i: len(S.feature_set(ds, i).pairs) for i in ("C", "F")},
                  "dims": {i: S.matrix(ds, S.feature_set(ds, i), ds.row_index[:3]).shape[1] for i in ("C", "F")},
                  "rows": int(len(ds.row_index)), "events": int(ds.y.sum()), "groups": int(len(set(ds.group)))}
        S.write(root / "intake_receipt.json", intake)
        tasks = [t for t in task_graph(settings) if not task_done(root, t)]
        if only:
            tasks = [t for t in tasks if t["name"].split(":")[0] in only or any(a in only for a in t.get("arms", []))]
        if max_tasks is not None:
            tasks = tasks[:max_tasks]
        results = []
        try:
            if tasks:
                with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                    futures = {pool.submit(run_task, t, frozen, deadline): t for t in tasks}
                    pending = set(futures)
                    while pending:
                        done, pending = cf.wait(pending, timeout=60, return_when=cf.FIRST_COMPLETED)
                        for f in done:
                            try:
                                results.append(f.result())
                            except Exception as exc:
                                results.append({"task": futures[f]["name"], "worker_error": repr(exc)})
                        n = len(list((root / "cells").glob("r*/f*/*/completion.json")))
                        print(json.dumps({"utc": time.strftime("%H:%M:%S"), "cells": n, "tasks_left": len(pending),
                                          "errors": sum(bool(r.get("errors") or r.get("worker_error")) for r in results)}),
                              flush=True)
        finally:
            end = time.time()
            state["sessions"][-1]["end"] = end
            state["active_seconds"] += end - start
            state["sessions"][-1]["task_returns"] = results
            S.write(statepath, state)
        if skip_post:
            stop.set()
            return 0
        t0 = time.time()
        receipt, agg, aliases = post_fit(settings, root, frozen, ds, splits, state)
        end2 = time.time()
        state = S.read(statepath)
        state["active_seconds"] += end2 - t0
        state["sessions"].append({"start": t0, "end": end2, "post_fit_only": True})
        S.write(statepath, state)
        status_name = "DEVELOPMENT_READY_FOR_CODEX" if receipt["complete"] else "PARTIAL_OR_BLOCKED"
        S.write(root / "completion.json", {"status": status_name, "verification_complete": receipt["complete"],
                                           "n_errors": receipt["n_errors"], "active_hours": state["active_seconds"] / 3600,
                                           "external_access": False, "freeze": frozen})
        if receipt["complete"]:
            export_docs(root)
        stop.set()
        print(json.dumps({"status": status_name, "errors": receipt["n_errors"]}), flush=True)
        return 0 if receipt["complete"] else 1


def export_docs(root):

    DOCS_OUT.mkdir(parents=True, exist_ok=True)
    (DOCS_OUT / "tables").mkdir(exist_ok=True)
    (DOCS_OUT / "tables" / "diagnostics").mkdir(exist_ok=True)
    skip = {"pair_inventory_by_cell.csv"}
    for p in (root / "tables").glob("*"):
        if p.is_file() and p.name not in skip:
            shutil.copy2(p, DOCS_OUT / "tables" / p.name)
    for p in (root / "tables" / "diagnostics").glob("*"):
        shutil.copy2(p, DOCS_OUT / "tables" / "diagnostics" / p.name)
    for name in ("verification.json", "completion.json", "intake_receipt.json"):
        if (root / name).exists():
            shutil.copy2(root / name, DOCS_OUT / name)
    fz = S.read(root / "freeze.json")
    S.write(DOCS_OUT / "freeze_summary.json", {"identity_digest": fz["identity_digest"], "created_utc": fz["created_utc"],
                                               "hashes": fz["identity"]["hashes"],
                                               "library_sources": fz["identity"]["library_sources"],
                                               "runtime": fz["identity"]["runtime"],
                                               "library_locations": fz["identity"]["library_locations"],
                                               "resolutions": fz["identity"]["resolutions"]})


def status(settings, root):
    cells = sorted((root / "cells").glob("r*/f*/*/completion.json"))
    by_arm = {}
    for p in cells:
        by_arm[p.parent.name] = by_arm.get(p.parent.name, 0) + 1
    ev = root / "fit_events.jsonl"
    counts = {"start": 0, "complete": 0, "failed": 0}
    if ev.exists():
        for line in ev.read_text().splitlines():
            if line.strip():
                counts[json.loads(line)["event"]] += 1
    alive = None
    cp = root / "coordinator.json"
    if cp.exists():
        c = S.read(cp)
        try:
            os.kill(c["pid"], 0)
            alive = {"pid": c["pid"], "alive": True, "heartbeat_age_s": time.time() - c["heartbeat"]}
        except OSError:
            alive = {"pid": c["pid"], "alive": False, "heartbeat_age_s": time.time() - c["heartbeat"]}
    st = S.read(root / "run_state.json") if (root / "run_state.json").exists() else {"active_seconds": 0}
    return {"completed_cells": len(cells), "expected_new_cells": settings.cfg["matrix"]["new_core_evaluations"],
            "by_arm": dict(sorted(by_arm.items())),
            "probes": len(list((root / "probes").glob("*/completion.json"))),
            "screen_contexts": len(list((root / "screening").glob("*/manifest.json"))),
            "aliases": len(list((root / "aliases").glob("*/*.json"))), "fit_events": counts,
            "active_hours_closed_sessions": st["active_seconds"] / 3600, "coordinator": alive,
            "completion": S.read(root / "completion.json") if (root / "completion.json").exists() else None,
            "external_access": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "status", "verify"])
    p.add_argument("--workers", type=int, default=4, help="worker processes (capped at config max_workers=4)")
    p.add_argument("--max-tasks", type=int, default=None, help="run at most N pending tasks (resource profiling)")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these arm/task names")
    p.add_argument("--skip-post", action="store_true", help="skip aggregation/verification after the pool")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    settings, root = load_settings()
    if args.command == "status":
        print(json.dumps(status(settings, root), indent=2))
        return 0
    if args.command == "verify":
        from ecg_smart_interactions.data import load_dataset, load_splits
        from ecg_smart_capacity_v3.verify import verify_all
        frozen = ensure_freeze(root, identity(settings))
        ds = load_dataset(settings.v1)
        r = verify_all(root, ds, load_splits(settings.v1, ds), settings, frozen)
        print(json.dumps({k: v for k, v in r.items() if k != "errors"} | {"first_errors": r["errors"][:10]}, indent=2))
        return 0 if r["complete"] else 1
    return run(settings, root, args.workers, args.max_tasks, args.only, args.skip_post)


if __name__ == "__main__":
    raise SystemExit(main())
