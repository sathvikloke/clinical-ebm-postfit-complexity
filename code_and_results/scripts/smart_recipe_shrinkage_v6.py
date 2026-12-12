#!/usr/bin/env python





from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_attenuation_v5 import core as C5  # noqa: E402
from ecg_smart_attenuation_v5 import sources as S5  # noqa: E402
from ecg_smart_recipe_v6 import sources as S6  # noqa: E402

ROOT = S6.ROOT
F0_PATH = ROOT / "freezes/F0.json"
NEW_SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_recipe_v6").glob("*.py")] +
                     ["scripts/smart_recipe_shrinkage_v6.py", "scripts/check_smart_recipe_shrinkage_v6.py",
                      "tests/test_smart_recipe_v6.py"])
REUSED_SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_attenuation_v5").glob("*.py")] +
                        ["src/ecg_smart_capacity_v3/science.py", "src/ecg_smart_validation_v4/final.py",
                         "src/ecg_smart_validation_v4/core.py", "src/ecg_smart_interactions/core.py",
                         "src/ecg_smart_interactions/data.py", "src/ecg_smart_interactions/estimators.py",
                         "src/ecg_smart_interactions/cells.py", "src/ecg_smart_interactions/selectors.py",
                         "src/ecg_smart_interactions/plan.py", "src/ecg_smart_reciprocal/metrics.py",
                         "src/ecg_smart_reciprocal/data.py", "src/ecg_smart_reciprocal/common.py",
                         "scripts/smart_repair_dev_v2.py"])
CONFIGS = ["configs/smart_recipe_shrinkage_v6.json", "configs/smart_interaction_attenuation_v5.json",
           "configs/smart_interactions_v1.json", "configs/smart_repair_dev_v2.json",
           "configs/smart_capacity_alignment_v3.json", "configs/smart_reciprocal_v1.json"]
DATA_INPUTS = ["artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
               "artifacts/smart_reciprocal/v1/intake/feature_manifest.json",
               "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
               "artifacts/smart_reciprocal/v1/intake/private/splits.parquet",
               "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet",
               "docs/superpowers/plans/2026-11-29-claude-smart-recipe-shrinkage-v6.md"]


def log(m):
    print(f"[{C5.utc()}] {m}", flush=True)


def rows_manifest():
    return [json.loads(x) for x in (ROOT / "intake/source_manifest.jsonl").read_text().splitlines()]


def graph(rows):
    ebm = [k for r in rows for k in r["new_ebm_identities"]]
    sig = [f"{r['parent_id']}/{pk}/sig/{st}" for r in rows if r["profile_source"] == "v6_new"
           for pk in S6.RAW_KEYS for st in ("meta0", "meta1", "meta2", "final")]
    cells = [f"{r['parent_id']}::{a}" for r in rows for a in ("GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE",
                                                                "ADD_F", "HGB4_F")]
    profiles = [f"{r['parent_id']}::{pk}" for r in rows for pk in S6.RAW_KEYS]
    g = {"ebm": ebm, "sigmoid": sig, "cells": cells, "profiles": profiles,
         "counts": {"parents": len(rows), "ebm": len(ebm), "ebm_parents": sum(k.endswith("/parent") for k in ebm),
                    "ebm_clones": sum("/calibration/" in k for k in ebm), "sigmoid": len(sig),
                    "profiles": len(profiles), "new_profiles": sum(r["profile_source"] == "v6_new" for r in rows) * 5,
                    "cells": len(cells), "selectors": len(rows)},
         "forbidden": ["half_fit", "baseline_fit", "pure_profile", "global_extra_sigmoid", "external_scoring",
                       "old_coordinator"]}
    exp = {"parents": 45, "ebm": 51, "ebm_parents": 12, "ebm_clones": 39, "sigmoid": 260, "profiles": 225,
           "new_profiles": 65, "cells": 270, "selectors": 45}
    if g["counts"] != exp:
        raise C5.IntegrityError(f"identity graph {g['counts']} != {exp}")
    return g


def cmd_intake(a):
    S6.load_config()
    intake = C5.DevIntake()
    touched = S5.Touched()
    settings = C5.S3.Settings()
    rows, blocked = S6.resolve(intake, settings, touched)
    ctl, cblock = S6.controls(intake, touched)
    for f in DATA_INPUTS:
        touched.hash(REPO / f)
    d = ROOT / "intake"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "source_manifest.jsonl").open("w") as fh:
        for r in rows + blocked:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    with (d / "control_inventory.jsonl").open("w") as fh:
        for c in ctl + cblock:
            fh.write(json.dumps(c, sort_keys=True) + "\n")
    g = graph(rows)
    C5.write(d / "identity_graph.json", g)
    C5.write(d / "preservation_baseline.json", {"files": touched.files, "created_utc": C5.utc()})
    C5.write(d / "schemas.json", SCHEMAS)
    C5.write(d / "intake_receipt.json", {"utc": C5.utc(), "parents": len(rows), "blocked": blocked,
                                         "controls": len(ctl), "controls_blocked": cblock, "counts": g["counts"],
                                         "launch_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                                                       capture_output=True, text=True).stdout.strip(),
                                         "dirty": subprocess.run(["git", "status", "--short"], cwd=REPO,
                                                                 capture_output=True, text=True).stdout.splitlines()})
    log(f"intake parents={len(rows)} blocked={len(blocked)} controls={len(ctl)} counts={g['counts']}")
    return 0 if not blocked and not cblock else 2


SCHEMAS = {"version": "v6.schema.1",
           "source_manifest.jsonl": "one row per expected parent; key parent_id; hashes only",
           "control_inventory.jsonl": "key (context, arm); hashes only",
           "fit_events.jsonl": "append-only ledger; key (kind, identity, attempt_id, event); private",
           "contexts/<pid>/profile_predictions.parquet": "key (profile_key,row_index); raw, calibrated, policy; private",
           "contexts/<pid>/eval_labels.parquet": "key row_index; label separate from predictions; private",
           "arm_metrics.csv": "key (context, arm, view, metric); value, n, events, nonevents, undefined_reason",
           "profile_metrics.csv": "key (context, profile_key, view, metric)",
           "contrasts.csv": "key (lane, a, b, view, metric, level, repeat, fold); direction a minus b",
           "repeat_metrics.csv": "key (lane, arm, view, metric, level, repeat)",
           "training_amount_interactions.csv": "key (intervention, view, metric, level, repeat, fold); "
                                               "(half - GLOBAL) - (full - GLOBAL)",
           "selected_alpha.csv": "key context; training-only selector arithmetic + descriptive outer best",
           "policy_counts.csv": "key (context, arm); tp fp tn fn + rates; null + reason when undefined",
           "policy_rates.csv": "key (lane, arm); macro rates by fold/half/repeat structure + pooled totals",
           "half_stability.csv": "key (repeat, fold, arm)", "routing.json": "mechanical reporting aid",
           "null_policy": "explicit null with reason; never NaN-as-zero"}


def resolved_parameters():
    from ecg_smart_validation_v4 import final as V4F
    fs = C5.S3.FeatureSet("F", "full", tuple(f"f{i}" for i in range(74)), C5.S3.pair_universe(74))
    _, params, _ = V4F.build(C5.S3.Settings(), fs, S6.FIXED_RECIPE, 0)
    return C5.json_safe({k: v for k, v in params.items() if k != "random_state"})


def f0_identity():
    cfg = S6.load_config()
    syn = ROOT / "verification/synthetic_tests.json"
    s = C5.read(syn)
    if not s.get("all_passed"):
        raise C5.IntegrityError("synthetic tests did not pass")
    rp = resolved_parameters()
    for k in ("max_rounds", "early_stopping_rounds", "learning_rate", "max_leaves", "min_samples_leaf",
              "smoothing_rounds", "interaction_smoothing_rounds", "greedy_ratio", "cyclic_progress", "missing",
              "outer_bags", "inner_bags", "n_jobs"):
        if rp[k] != cfg["recipe"][k]:
            raise C5.IntegrityError(f"effective {k}={rp[k]} differs from configuration {cfg['recipe'][k]}")
    return {"study_id": cfg["study_id"], "config_sha256": S6.CONFIG_SHA256, "master_sha256": S6.MASTER_SHA256,
            "sources": {f: C5.filehash(REPO / f) for f in NEW_SOURCES + REUSED_SOURCES},
            "configs": {f: C5.filehash(REPO / f) for f in CONFIGS},
            "data_inputs": {f: C5.filehash(REPO / f) for f in DATA_INPUTS},
            "intake": {f.name: C5.filehash(f) for f in sorted((ROOT / "intake").glob("*")) if f.is_file()},
            "library_sources": C5.library_sources(), "runtime": C5.runtime_identity(), "resolved_parameters": rp,
            "fixed_recipe": S6.FIXED_RECIPE, "synthetic_tests_sha256": C5.filehash(syn),
            "tolerances": cfg["tolerances"], "selectors": cfg["selectors"], "routing_sha256": C5.digest(cfg["routing"]),
            "caps": {k: cfg["operations"][k] for k in ("max_workers", "threads_per_fit", "active_execution_wall_cap_hours",
                                                       "new_ebm_identity_cap", "ebm_attempt_cap",
                                                       "new_sigmoid_identity_cap", "sigmoid_attempt_cap",
                                                       "attempts_per_identity")},
            "v5_F2_sha256": C5.filehash(S6.V5_ROOT / "freezes/F2.json"),
            "seed_contract": cfg["partitions"]["seed_and_bags"], "external_access": False}


def amendments():
    return [C5.read(p) for p in sorted((ROOT / "freezes").glob("F0_AMENDMENT_*.json"))]


def identity_check(saved):
    exp = json.loads(json.dumps(saved["identity"]))
    for am in amendments():
        for f, ch in am["changed_sources"].items():
            if exp["sources"].get(f) != ch["from"]:
                raise C5.IntegrityError(f"amendment {am['amendment']} does not chain for {f}")
            exp["sources"][f] = ch["to"]
    bad = [f for f, h in {**exp["sources"], **exp["configs"], **exp["data_inputs"]}.items()
           if C5.filehash(REPO / f) != h]
    rt = C5.runtime_identity()
    bad += [f"runtime:{k}" for k in ("python", "numpy", "scipy", "pandas", "sklearn", "interpret", "joblib",
                                     "sklearn_calibration_py_sha256", "machine") if rt[k] != exp["runtime"][k]]
    return bad


def cmd_freeze(a):
    if F0_PATH.exists():
        bad = identity_check(C5.read(F0_PATH))
        log(f"F0 exists {C5.filehash(F0_PATH)[:12]} mismatches={bad}")
        return 0 if not bad else 3
    ident = f0_identity()
    F0_PATH.parent.mkdir(parents=True, exist_ok=True)
    C5.write(F0_PATH, {"kind": "v6_F0", "identity": ident, "identity_digest": C5.digest(ident), "created_utc": C5.utc()})
    os.chmod(F0_PATH, 0o444)
    log(f"F0 sha256={C5.filehash(F0_PATH)}")
    return 0


def load_f0():
    if not F0_PATH.exists():
        raise C5.IntegrityError("F0 absent")
    s = C5.read(F0_PATH)
    bad = identity_check(s)
    if bad:
        raise C5.IntegrityError(f"identity differs from F0: {bad[:6]}")
    return s["identity_digest"]


def cmd_tests(a):
    vd = ROOT / "verification"
    vd.mkdir(parents=True, exist_ok=True)
    n = len(list(vd.glob("synthetic_junit_run*.xml"))) + 1
    recf, junit = vd / f"synthetic_assertions_run{n}.jsonl", vd / f"synthetic_junit_run{n}.xml"
    env = dict(os.environ, V6_TEST_RECORD=str(recf), PYTHONPATH=str(REPO / "src"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}",
                        "tests/test_smart_recipe_v6.py"], cwd=REPO, env=env, capture_output=True, text=True)
    asserts = [json.loads(x) for x in recf.read_text().splitlines()] if recf.exists() else []
    import xml.etree.ElementTree as ET
    root = ET.parse(junit).getroot()
    suite = root if root.tag == "testsuite" else root[0]
    cases = [{"test": c.get("name"), "outcome": "failed" if c.find("failure") is not None or c.find("error") is not None
              else "passed"} for c in suite.iter("testcase")]
    out = {"run": n, "utc": C5.utc(), "exit_code": p.returncode, "tests": cases, "n_tests": len(cases),
           "failed": sum(c["outcome"] != "passed" for c in cases), "assertions": asserts,
           "all_passed": p.returncode == 0 and all(x["pass"] for x in asserts), "label": "SYNTHETIC fixtures only",
           "synthetic_ebm_fits": 1, "test_source_sha256": C5.filehash(REPO / "tests/test_smart_recipe_v6.py"),
           "stdout_tail": p.stdout[-2500:]}
    C5.write(vd / f"synthetic_run_{n}.json", out)
    if out["all_passed"]:
        C5.write(vd / "synthetic_tests.json", out)
    log(f"tests run {n}: {out['n_tests']} tests failed={out['failed']} assertions={len(asserts)}")
    print(p.stdout[-2000:])
    return 0 if out["all_passed"] else 1



class Lease:
    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.fh = (ROOT / "coordinator.lock").open("a")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise C5.IntegrityError("another v6 coordinator holds the lease")
        self.session, self.start = str(uuid.uuid4()), time.time()
        st = self.state()
        st["sessions"].append({"session": self.session, "pid": os.getpid(), "host": socket.gethostname(),
                               "cwd": str(Path.cwd()), "start_utc": C5.utc()})
        C5.write(ROOT / "run_state.json", st)

    def state(self):
        p = ROOT / "run_state.json"
        return C5.read(p) if p.exists() else {"active_seconds": 0.0, "sessions": []}

    def consumed(self):
        return sum(s.get("active_seconds", 0) for s in self.state()["sessions"] if s["session"] != self.session) + \
            time.time() - self.start

    def beat(self, extra=None):
        st = self.state()
        for s in st["sessions"]:
            if s["session"] == self.session:
                s["active_seconds"], s["heartbeat_utc"] = time.time() - self.start, C5.utc()
                s.update(extra or {})
        st["active_seconds"] = sum(s.get("active_seconds", 0) for s in st["sessions"])
        C5.write(ROOT / "run_state.json", st)

    def close(self, why):
        self.beat({"end_utc": C5.utc(), "end_reason": why})
        fcntl.flock(self.fh, fcntl.LOCK_UN)


def task_event(task, state, reason="", **kw):
    with (ROOT / "tasks.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        prior = task_states().get(task)
        with (ROOT / "tasks.jsonl").open("a") as f:
            f.write(json.dumps({"task": task, "state": state, "prior": prior, "reason": reason, "utc": C5.utc(),
                                "pid": os.getpid(), **kw}, sort_keys=True) + "\n")
        fcntl.flock(lk, fcntl.LOCK_UN)


def task_states():
    p = ROOT / "tasks.jsonl"
    out = {}
    if p.exists():
        for x in p.read_text().splitlines():
            e = json.loads(x)
            out[e["task"]] = e["state"]
    return out


_W = {}


def _ctx(session, deadline):
    from ecg_smart_attenuation_v5.fitting import Ledger
    if "intake" not in _W:
        cfg = S6.load_config()
        _W["intake"], _W["settings"] = C5.DevIntake(), C5.S3.Settings()
        g = C5.read(ROOT / "intake/identity_graph.json")
        o = cfg["operations"]
        _W["ledger"] = Ledger(ROOT, {"ebm": set(g["ebm"]), "sigmoid": set(g["sigmoid"])},
                              {"ebm": o["ebm_attempt_cap"], "sigmoid": o["sigmoid_attempt_cap"]},
                              o["attempts_per_identity"], session, deadline)
        _W["rows"] = {r["parent_id"]: r for r in rows_manifest()}
    _W["ledger"].session, _W["ledger"].deadline = session, deadline
    return _W


def worker(kind, pid, j, f0, session, deadline):
    import resource
    from ecg_smart_recipe_v6 import pipeline as P
    w = _ctx(session, deadline)
    if load_f0() != f0:
        raise C5.IntegrityError("worker freeze revalidation failed")
    t = time.perf_counter()
    row = w["rows"][pid]
    if kind == "parent":
        r = P.run_new_parent(ROOT, w["ledger"], w["intake"], row, f0, w["settings"])
    elif kind == "clone":
        r = P.run_clone(ROOT, w["ledger"], w["intake"], row, j, f0, w["settings"])
    elif kind == "context_new":
        r = P.run_new_context(ROOT, w["ledger"], w["intake"], row, f0)
    else:
        r = P.run_reused_context(ROOT, w["intake"], row, f0)
    return {"state": r["state"], "seconds": time.perf_counter() - t,
            "maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}


def all_tasks(rows):
    out = []
    for r in rows:
        pid = r["parent_id"]
        for k in r["new_ebm_identities"]:
            if k.endswith("/parent"):
                out.append(("parent", pid, None, f"ebm::{k}", []))
            else:
                out.append(("clone", pid, int(k[-1]), f"ebm::{k}", []))
        deps = [f"ebm::{k}" for k in r["new_ebm_identities"]]
        out.append(("context_new" if r["profile_source"] == "v6_new" else "context_reused", pid, None,
                    f"context::{pid}", deps))
    return out


def cmd_run(a):
    f0 = load_f0()
    cfg = S6.load_config()
    lease = Lease()
    o = cfg["operations"]
    cap = o["active_execution_wall_cap_hours"] * 3600
    stop_dispatch = o["shutdown"]["stop_new_fit_dispatch_active_hours"] * 3600
    deadline = time.time() + max(0.0, cap - lease.consumed())
    dispatch_until = time.time() + max(0.0, stop_dispatch - lease.consumed())
    workers = max(1, min(a.workers, o["max_workers"]))
    rows = rows_manifest()
    tasks = all_tasks(rows)
    st = task_states()
    for t in tasks:
        if t[3] not in st:
            task_event(t[3], "planned")
        elif st[t[3]] in ("claimed", "running", "completed_unverified"):
            task_event(t[3], "failed_retryable", "previous coordinator session ended mid-task")
    log(f"run session={lease.session[:8]} workers={workers} tasks={len(tasks)}")
    started, attempts, reason = 0, {}, "complete"
    try:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {}
            while True:
                st = task_states()
                if time.time() >= dispatch_until:
                    reason = "dispatch_cap"
                for kind, pid, j, key, deps in tasks:
                    if reason != "complete" or len(futs) >= workers or (a.max_tasks and started >= a.max_tasks):
                        break
                    if key in futs.values() or st.get(key) not in ("planned", "ready", "failed_retryable"):
                        continue
                    if not all(st.get(d) == "accepted" for d in deps):
                        continue
                    if attempts.get(key, 0) >= 2:
                        continue
                    task_event(key, "claimed", session=lease.session)
                    task_event(key, "running")
                    futs[ex.submit(worker, kind, pid, j, f0, lease.session, deadline)] = key
                    attempts[key] = attempts.get(key, 0) + 1
                    started += 1
                if not futs:
                    break
                done, _ = cf.wait(list(futs), timeout=60, return_when=cf.FIRST_COMPLETED)
                lease.beat()
                for fu in done:
                    key = futs.pop(fu)
                    try:
                        r = fu.result()
                        task_event(key, "completed_unverified", **{k: v for k, v in r.items() if k != "state"})
                        task_event(key, "accepted", r["state"])
                        log(f"ACCEPTED {key} ({r['state']}, {r['seconds']:.1f}s)")
                    except Exception as exc:
                        text = "".join(traceback.format_exception(exc))[-1500:]
                        integ = any(s in text for s in ("IntegrityError", "BlockedIdentity", "BudgetExceeded",
                                                        "SelectorError"))
                        task_event(key, "blocked_integrity" if integ else
                                   ("failed_exhausted" if attempts[key] >= 2 else "failed_retryable"), text[-600:])
                        log(f"FAILED {key}: {text[-300:]}")
    finally:
        lease.close(reason)
    log(f"run end: {reason}")
    return 0


def cmd_status(a):
    from ecg_smart_attenuation_v5.fitting import ledger_events
    st = task_states()
    by = {}
    for k, v in st.items():
        by.setdefault(k.split("::")[0], {}).setdefault(v, 0)
        by[k.split("::")[0]][v] += 1
    ev = ledger_events(ROOT)
    cnt = {}
    for e in ev:
        cnt[f"{e['kind']}:{e['event']}"] = cnt.get(f"{e['kind']}:{e['event']}", 0) + 1
    rs = C5.read(ROOT / "run_state.json") if (ROOT / "run_state.json").exists() else {}
    print(json.dumps({"tasks": by, "ledger": cnt, "active_hours": round(rs.get("active_seconds", 0) / 3600, 4),
                      "blocked": [k for k, v in st.items() if v.startswith(("blocked", "failed_exhausted"))]}, indent=1))
    return 0


def cmd_verify(a):
    from ecg_smart_recipe_v6 import verify as V
    return V.main(ROOT)


def cmd_package(a):
    from ecg_smart_recipe_v6 import package as P
    return P.main(ROOT, a.step)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("intake", "tests", "freeze", "status", "verify"):
        sub.add_parser(c)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-tasks", type=int, default=0)
    p = sub.add_parser("package")
    p.add_argument("--step", required=True)
    a = ap.parse_args()
    return {"intake": cmd_intake, "tests": cmd_tests, "freeze": cmd_freeze, "run": cmd_run, "status": cmd_status,
            "verify": cmd_verify, "package": cmd_package}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
