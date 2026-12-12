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
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_attenuation_v5 import core as C  # noqa: E402
from ecg_smart_attenuation_v5 import sources as SRC  # noqa: E402

ROOT = C.ROOT
F0_PATH = ROOT / "freezes/F0.json"
NEW_SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_attenuation_v5").glob("*.py")] +
                     ["scripts/smart_interaction_attenuation_v5.py", "scripts/check_smart_interaction_attenuation_v5.py",
                      "tests/test_smart_attenuation_v5.py"])
REUSED_SOURCES = ["src/ecg_smart_capacity_v3/__init__.py", "src/ecg_smart_capacity_v3/science.py",
                  "src/ecg_smart_validation_v4/__init__.py", "src/ecg_smart_validation_v4/core.py",
                  "src/ecg_smart_validation_v4/final.py", "src/ecg_smart_interactions/__init__.py",
                  "src/ecg_smart_interactions/core.py", "src/ecg_smart_interactions/data.py",
                  "src/ecg_smart_interactions/estimators.py", "src/ecg_smart_interactions/cells.py",
                  "src/ecg_smart_interactions/selectors.py", "src/ecg_smart_interactions/plan.py",
                  "src/ecg_smart_reciprocal/__init__.py", "src/ecg_smart_reciprocal/metrics.py",
                  "src/ecg_smart_reciprocal/data.py", "src/ecg_smart_reciprocal/common.py",
                  "scripts/smart_repair_dev_v2.py", "scripts/check_smart_validation_v4.py"]
CONFIGS = ["configs/smart_interaction_attenuation_v5.json", "configs/smart_interactions_v1.json",
           "configs/smart_repair_dev_v2.json", "configs/smart_capacity_alignment_v3.json",
           "configs/smart_reciprocal_v1.json"]
DATA_INPUTS = ["artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
               "artifacts/smart_reciprocal/v1/intake/feature_manifest.json",
               "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
               "artifacts/smart_reciprocal/v1/intake/private/splits.parquet",
               "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet",
               "artifacts/smart_interactions/v1/intake/pre_execution_receipt.json",
               "artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2/freeze.json",
               "docs/superpowers/plans/2026-11-29-claude-smart-attenuation-v5.md"]
MUTABLE = {"coordinator.json", "coordinator.lock", "run_state.json", "fit_events.lock", "tasks.lock"}


def log(msg):
    print(f"[{C.utc()}] {msg}", flush=True)



def expected_graph() -> dict:
    from ecg_smart_attenuation_v5.fitting import clone_key
    from ecg_smart_attenuation_v5.profiles import sigmoid_keys
    pids = C.parent_ids()
    clones = [clone_key(p, j) for p in pids for j in range(3)]
    sig = [k for p in pids for k in sigmoid_keys(p)]
    profiles = [f"{p}::{pk}" for p in pids for pk in C.profile_keys()]
    cells = [f"{p}::{a}" for p in pids for a in (C.FULL_ARMS if p.startswith("full") else C.HALF_ARMS)]
    g = {"parents": pids, "clones": clones, "sigmoids": sig, "profiles": profiles, "arm_cells": cells,
         "task_kinds": ["ebm_clone", "parent_postprocess_and_score", "aggregate", "verify", "package"],
         "forbidden_task_kinds": ["full_parent_fit", "selector_search", "external_scoring", "control_recovery",
                                  "old_coordinator"],
         "counts": {"parents": len(pids), "clones": len(clones), "sigmoids": len(sig), "profiles": len(profiles),
                    "arm_cells": len(cells), "full_cells": sum(c.startswith("full") for c in cells),
                    "half_cells": sum(c.startswith("half") for c in cells),
                    "full_profiles": sum(p.startswith("full") for p in profiles),
                    "half_profiles": sum(p.startswith("half") for p in profiles)}}
    exp = {"parents": 45, "clones": 135, "sigmoids": 1620, "profiles": 405, "arm_cells": 330, "full_cells": 120,
           "half_cells": 210, "full_profiles": 135, "half_profiles": 270}
    if g["counts"] != exp:
        raise C.IntegrityError(f"expected graph counts {g['counts']} != {exp}")
    for k in ("clones", "sigmoids", "profiles", "arm_cells"):
        if len(set(g[k])) != len(g[k]):
            raise C.IntegrityError(f"duplicate {k}")
    return g


SCHEMAS = {
    "version": "v5.schema.1",
    "parent_inventory": {"key": "parent_id", "privacy": "portable (hashes only)"},
    "control_inventory": {"key": ["context", "arm"], "privacy": "portable (hashes only)"},
    "fit_events.jsonl": {"key": ["kind", "identity", "attempt_id", "event"], "privacy": "private"},
    "component_oof.parquet": {"key": ["row_index"], "columns": {"row_index": "int64 derivation row", "cal_fold":
                              "int", "z_base": "float logit", "I_raw": "float", "I_pure": "float",
                              "off_support_any": "bool", "off_support_count": "int", "p_native": "float"},
                              "privacy": "private row-level"},
    "profile_predictions.parquet": {"key": ["profile_key", "row_index"], "privacy": "private row-level"},
    "profile_metrics": {"key": ["context", "profile_key", "view", "population", "metric"], "privacy": "aggregate",
                        "null": "value null with undefined_reason"},
    "arm_metrics": {"key": ["context", "arm", "view", "population", "metric"], "privacy": "aggregate"},
    "subgroup_metrics": {"key": ["context", "arm", "view", "population", "metric"], "privacy": "aggregate",
                         "rule": ">=20 events and >=20 nonevents, else null + reason"},
    "policy_counts": {"key": ["context", "arm"], "fields": "tp fp tn fn sensitivity specificity ppv npv "
                      "flagged_fraction (null + reason on zero denominator)", "privacy": "aggregate"},
    "contrasts": {"key": ["family", "a", "b", "view", "metric", "level", "context/repeat"],
                  "direction": "a minus b", "privacy": "aggregate"},
    "training_controls": {"key": ["parent_id", "profile_key"], "label": "training controls, not validation"},
    "half_agreement": {"key": ["repeat", "fold", "arm"], "privacy": "aggregate"},
    "routing.json": {"privacy": "aggregate"},
}


def cmd_intake(args):
    intake = C.DevIntake()
    touched = SRC.Touched()
    parents, pblock = SRC.parents(intake, touched)
    controls, cblock = SRC.controls(intake, touched)
    for f in DATA_INPUTS:
        touched.hash(REPO / f)
    d = ROOT / "intake"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "source_parent_inventory.jsonl").open("w") as fh:
        for p in parents + pblock:
            fh.write(json.dumps({k: v for k, v in p.items() if not k.startswith("_")}, sort_keys=True) + "\n")
    with (d / "control_inventory.jsonl").open("w") as fh:
        for c in controls + cblock:
            fh.write(json.dumps(c, sort_keys=True) + "\n")
    members = [intake.membership_receipt(pid) for pid in C.parent_ids()]
    C.write(d / "input_manifest.json", {"parents": members, "derivation_sha256": intake.ds.source_sha256,
                                        "feature_manifest_sha256": intake.ds.feature_manifest_sha256,
                                        "rows": int(len(intake.ds.row_index)), "events": int(intake.ds.y.sum()),
                                        "feature_digest": intake.fs.digest,
                                        "groups": "original exact full74 vector groups (not patient/site IDs)"})
    graph = expected_graph()
    C.write(d / "expected_graph.json", graph)
    C.write(d / "schemas.json", SCHEMAS)
    bridge = {"reused_parent_models": len(parents), "new_full_parent_fits": 0, "parent_recovery_fits": 0,
              "reused_control_cells": len(controls), "new_baseline_fits": 0,
              "new_component_clones_planned": 135, "new_sigmoid_fits_planned": 1620, "logical_arm_aliases": 330,
              "profiles_planned": 405,
              "aliases": {"GLOBAL": "common alpha-one v5 profile + its v5 calibration chain (historical parent "
                                    "calibrator retained as a separate receipt)",
                          "RAW_ZERO/PURE_ZERO": "fixed-grid alpha 0 profiles", "RAW_ADAPT/PURE_ADAPT":
                          "training-selected profile in its basis", "NATIVE_RAW": "raw view of GLOBAL (no arm)",
                          "ADD_F/HGB24_F/HGB4_F": "historical authenticated predictions, calibrators and policies"},
              "differences": ["v5 clones are new fits in the v5 root (source-compatible identities)",
                              "v5 GLOBAL calibrator is refit on reconstructed OOF; historical calibrator unchanged",
                              "HGB4_F full maps to producer arm F_HGB_NATIVE via the v3 bridge + v1 state",
                              "half controls map ADD_F->STAB_ADD_F and HGB4_F->STAB_HGB4_F"],
              "blocked_parents": pblock, "blocked_controls": cblock}
    C.write(d / "reuse_bridge.json", bridge)
    C.write(d / "preservation_baseline.json", {"files": touched.files, "created_utc": C.utc()})
    C.write(d / "intake_receipt.json", {"parents": len(parents), "blocked_parents": len(pblock),
                                        "controls": len(controls), "blocked_controls": len(cblock),
                                        "touched_files": len(touched.files), "utc": C.utc(),
                                        "files": {f.name: C.filehash(f) for f in sorted(d.glob("*")) if f.is_file()
                                                  and f.name != "intake_receipt.json"}})
    log(f"intake: parents={len(parents)} blocked={len(pblock)} controls={len(controls)} blocked={len(cblock)}")
    return 0 if not pblock and not cblock else 2



def resolved_parameters():
    from ecg_smart_validation_v4 import final as V4F
    settings = C.S3.Settings()
    intake_rows = [json.loads(x) for x in (ROOT / "intake/source_parent_inventory.jsonl").read_text().splitlines()]
    fs = C.S3.FeatureSet("F", "full", tuple(f"f{i}" for i in range(74)), C.S3.pair_universe(74))
    out = {}
    for rec in intake_rows:
        key = json.dumps(rec["recipe"], sort_keys=True)
        if key not in out:
            _, params, _ = V4F.build(settings, fs, rec["recipe"], 0)
            out[key] = C.json_safe({k: v for k, v in params.items() if k != "random_state"})
    return out


def f0_identity() -> dict:
    cfg = C.load_config()
    d = ROOT / "intake"
    syn = ROOT / "verification/synthetic_tests.json"
    if not syn.exists():
        raise C.IntegrityError("synthetic-test receipt missing; run the test suite first")
    s = C.read(syn)
    if not s.get("all_passed") or s.get("failed", 1) != 0:
        raise C.IntegrityError("synthetic tests did not pass")
    return {"study_id": cfg["study_id"], "config_sha256": C.filehash(C.CONFIG), "master_sha256": C.MASTER_SHA256,
            "sources": {f: C.filehash(REPO / f) for f in NEW_SOURCES + REUSED_SOURCES},
            "configs": {f: C.filehash(REPO / f) for f in CONFIGS},
            "data_inputs": {f: C.filehash(REPO / f) for f in DATA_INPUTS},
            "library_sources": C.library_sources(), "runtime": C.runtime_identity(),
            "resolved_parameters": resolved_parameters(),
            "intake": {f.name: C.filehash(f) for f in sorted(d.glob("*")) if f.is_file()},
            "synthetic_tests_sha256": C.filehash(syn),
            "tolerances": C.TOL, "alphas": list(C.ALPHAS), "bases": list(C.BASES),
            "seed_contract": "v2 seed(repeat, sorted fitting rows, 'learner'); bags grouped_bags purpose 'bag' "
                             "indices 0-3; salt smart_repair_dev_v2 (unchanged); sigmoid/sidecar deterministic "
                             "(seed not_used)",
            "selection_rule": cfg["postprocessor"]["tie_rule"], "policy_rule": cfg["postprocessor"]["policy"],
            "routing_rule_sha256": C.digest(cfg["routing"]), "metrics": list(C.METRICS),
            "caps": {k: cfg["operations"][k] for k in ("max_workers", "threads_per_fit", "active_wall_cap_hours",
                                                       "new_ebm_fit_identity_cap", "ebm_fit_attempt_cap",
                                                       "new_sigmoid_fit_identity_cap", "sigmoid_fit_attempt_cap",
                                                       "max_attempts_per_identity")},
            "external_access": False, "global_F1": "none; per-parent scoring freezes"}


def f0_amendments() -> list:
    return [C.read(p) for p in sorted((ROOT / "freezes").glob("F0_AMENDMENT_*.json"))]


def current_identity_check(saved: dict) -> list:

    expected = json.loads(json.dumps(saved["identity"]))
    for am in f0_amendments():
        for f, ch in am["changed_sources"].items():
            if expected["sources"].get(f) != ch["from"]:
                raise C.IntegrityError(f"amendment {am['amendment']} does not chain from the frozen hash of {f}")
            expected["sources"][f] = ch["to"]
    bad = [f for f, h in expected["sources"].items() if C.filehash(REPO / f) != h]
    bad += [f for f, h in expected["configs"].items() if C.filehash(REPO / f) != h]
    bad += [f for f, h in expected["data_inputs"].items() if C.filehash(REPO / f) != h]
    rt = C.runtime_identity()
    for k in ("python", "numpy", "scipy", "pandas", "sklearn", "interpret", "joblib",
              "sklearn_calibration_py_sha256", "interpret_purify_py_sha256", "machine"):
        if rt[k] != expected["runtime"][k]:
            bad.append(f"runtime:{k}")
    return bad


def cmd_freeze(args):
    if F0_PATH.exists():
        saved = C.read(F0_PATH)
        bad = current_identity_check(saved)
        log(f"F0 exists ({C.filehash(F0_PATH)[:12]}); mismatches={bad}")
        return 0 if not bad else 3
    ident = f0_identity()
    F0_PATH.parent.mkdir(parents=True, exist_ok=True)
    C.write(F0_PATH, {"kind": "v5_F0", "identity": ident, "identity_digest": C.digest(ident),
                      "created_utc": C.utc()})
    os.chmod(F0_PATH, 0o444)
    log(f"F0 written sha256={C.filehash(F0_PATH)} identity={C.digest(ident)[:16]}")
    return 0


def load_f0():
    if not F0_PATH.exists():
        raise C.IntegrityError("F0 absent: no real fit may start")
    saved = C.read(F0_PATH)
    bad = current_identity_check(saved)
    if bad:
        raise C.IntegrityError(f"executing identity differs from F0 (+amendments): {bad[:8]}")
    return saved["identity_digest"]



class Lease:
    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.fh = (ROOT / "coordinator.lock").open("a")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise C.IntegrityError("another v5 coordinator holds the lease")
        self.session = str(uuid.uuid4())
        self.start = time.time()
        st = self.state()
        st.setdefault("sessions", []).append({"session": self.session, "pid": os.getpid(),
                                              "host": socket.gethostname(), "start_utc": C.utc(),
                                              "start_t": self.start, "cwd": str(Path.cwd())})
        self.save(st)

    def state(self):
        p = ROOT / "run_state.json"
        return C.read(p) if p.exists() else {"active_seconds": 0.0, "sessions": []}

    def save(self, st):
        C.write(ROOT / "run_state.json", st)

    def consumed(self) -> float:
        st = self.state()
        prior = sum(s.get("active_seconds", 0.0) for s in st["sessions"] if s["session"] != self.session)
        return prior + (time.time() - self.start)

    def heartbeat(self, extra=None):
        st = self.state()
        for s in st["sessions"]:
            if s["session"] == self.session:
                s["active_seconds"] = time.time() - self.start
                s["heartbeat_utc"] = C.utc()
                if extra:
                    s.update(extra)
        st["active_seconds"] = sum(s.get("active_seconds", 0.0) for s in st["sessions"])
        self.save(st)
        C.write(ROOT / "coordinator.json", {"session": self.session, "pid": os.getpid(),
                                            "host": socket.gethostname(), "start_utc": time.strftime(
                                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.start)),
                                            "heartbeat_utc": C.utc(), "active_seconds_total": st["active_seconds"],
                                            "f0_sha256": C.filehash(F0_PATH) if F0_PATH.exists() else None})

    def close(self, why):
        self.heartbeat({"end_utc": C.utc(), "end_reason": why})
        fcntl.flock(self.fh, fcntl.LOCK_UN)


def task_event(task, state, reason="", **kw):
    with (ROOT / "tasks.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with (ROOT / "tasks.jsonl").open("a") as f:
            f.write(json.dumps({"task": task, "state": state, "reason": reason, "utc": C.utc(), "pid": os.getpid(),
                                **kw}, sort_keys=True) + "\n")
        fcntl.flock(lk, fcntl.LOCK_UN)


def task_states() -> dict:
    p = ROOT / "tasks.jsonl"
    out = {}
    if p.exists():
        for x in p.read_text().splitlines():
            e = json.loads(x)
            out[e["task"]] = e["state"]
    return out



_W = {}


def _ctx(f0, session, deadline):
    from ecg_smart_attenuation_v5.fitting import Ledger
    if "intake" not in _W:
        _W["intake"] = C.DevIntake()
        _W["settings"] = C.S3.Settings()
        cfg = C.load_config()
        g = C.read(ROOT / "intake/expected_graph.json")
        ops = cfg["operations"]
        _W["ledger"] = Ledger(ROOT, {"ebm": set(g["clones"]), "sigmoid": set(g["sigmoids"])},
                              {"ebm": ops["ebm_fit_attempt_cap"], "sigmoid": ops["sigmoid_fit_attempt_cap"]},
                              ops["max_attempts_per_identity"], session, deadline)
        touched = SRC.Touched()
        recs = {}
        for pid in C.parent_ids():
            p = C.parse_parent(pid)
            recs[pid] = (SRC.full_parent(_W["intake"], p["repeat"], p["fold"], touched) if p["family"] == "full"
                         else SRC.half_parent(_W["intake"], p["repeat"], p["fold"], p["half"], touched))
        _W["parents"] = recs
    _W["ledger"].session, _W["ledger"].deadline = session, deadline
    return _W


def worker(kind, pid, j, f0, session, deadline):
    import resource
    from ecg_smart_attenuation_v5 import fitting, profiles
    w = _ctx(f0, session, deadline)
    if load_f0() != f0:
        raise C.IntegrityError("worker freeze revalidation failed")
    t = time.perf_counter()
    if kind == "clone":
        r = fitting.run_clone(ROOT, w["ledger"], w["intake"], w["parents"][pid], j, f0, w["settings"])
    else:
        r = profiles.run_parent(ROOT, w["ledger"], w["intake"], w["parents"][pid], f0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"state": r["state"], "seconds": time.perf_counter() - t, "maxrss_bytes": int(rss),
            "bridge_max_abs": (r.get("bridge") or {}).get("raw_oof_bridge_max_abs")}


def is_integrity(exc_text: str) -> bool:
    return any(k in exc_text for k in ("IntegrityError", "BlockedIdentity", "BudgetExceeded"))


def cmd_run(args):
    f0 = load_f0()
    cfg = C.load_config()
    lease = Lease()
    cap_s = cfg["operations"]["active_wall_cap_hours"] * 3600.0
    deadline = time.time() + max(0.0, cap_s - lease.consumed())
    workers = max(1, min(int(args.workers), cfg["operations"]["max_workers"]))
    log(f"run session={lease.session[:8]} workers={workers} f0={f0[:12]} remaining_active_h="
        f"{(deadline - time.time()) / 3600:.2f}")
    from ecg_smart_attenuation_v5.fitting import clone_key
    states = task_states()
    pids = C.parent_ids()
    for pid in pids:
        for j in range(3):
            k = f"clone::{clone_key(pid, j)}"
            if k not in states:
                task_event(k, "planned")
                task_event(k, "ready")
        if f"parent::{pid}" not in states:
            task_event(f"parent::{pid}", "planned")
    states = task_states()
    attempts = {}
    started = 0
    reason = "complete"
    try:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {}

            def ready():
                st = task_states()
                out = []
                for pid in pids:
                    for j in range(3):
                        k = f"clone::{clone_key(pid, j)}"
                        if st.get(k) in ("ready", "failed_retryable") and k not in futs.values():
                            out.append(("clone", pid, j, k))
                for pid in pids:
                    k = f"parent::{pid}"
                    cl = [st.get(f"clone::{clone_key(pid, j)}") for j in range(3)]
                    if st.get(k) in ("planned", "ready", "failed_retryable") and all(c == "accepted" for c in cl) \
                            and k not in futs.values():
                        if st.get(k) == "planned":
                            task_event(k, "ready", "three clones accepted")
                        out.append(("parent", pid, None, k))
                return out

            while True:
                if time.time() >= deadline:
                    reason = "active_cap"
                    break
                for kind, pid, j, k in ready():
                    if len(futs) >= workers or (args.max_tasks and started >= args.max_tasks):
                        break
                    task_event(k, "claimed", session=lease.session)
                    task_event(k, "running")
                    futs[ex.submit(worker, kind, pid, j, f0, lease.session, deadline)] = k
                    attempts[k] = attempts.get(k, 0) + 1
                    started += 1
                if not futs:
                    break
                done, _ = cf.wait(list(futs), timeout=60, return_when=cf.FIRST_COMPLETED)
                lease.heartbeat()
                for fu in done:
                    k = futs.pop(fu)
                    try:
                        r = fu.result()
                        task_event(k, "completed_unverified", **{x: r[x] for x in r if x != "state"})
                        task_event(k, "accepted", r["state"])
                        log(f"ACCEPTED {k} ({r['state']}, {r['seconds']:.1f}s)")
                    except Exception as exc:
                        text = "".join(traceback.format_exception(exc))[-2000:]
                        if is_integrity(text) or attempts.get(k, 0) >= 2:
                            task_event(k, "blocked_integrity" if is_integrity(text) else "failed_exhausted",
                                       text[-600:])
                        else:
                            task_event(k, "failed_retryable", text[-600:])
                        log(f"FAILED {k}: {text[-300:]}")
        if reason == "complete" and not args.no_aggregate:
            st = task_states()
            if all(st.get(f"parent::{p}") == "accepted" for p in pids):
                task_event("aggregate", "running")
                aggregate(cfg)
                task_event("aggregate", "accepted")
            else:
                reason = "parents_incomplete"
    finally:
        lease.close(reason)
    log(f"run end: {reason}")
    return 0



def load_inventories():
    d = ROOT / "intake"
    parents = {}
    for x in (d / "source_parent_inventory.jsonl").read_text().splitlines():
        r = json.loads(x)
        parents[r["parent_id"]] = r
    controls = [json.loads(x) for x in (d / "control_inventory.jsonl").read_text().splitlines()]
    return parents, controls


def aggregate(cfg):
    import pandas as pd
    from ecg_smart_attenuation_v5 import evaluation as E
    parents, controls = load_inventories()
    t = E.build_tables(ROOT, parents, controls)
    out = ROOT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("profile_metrics", "arm_metrics", "subgroup_metrics", "policy_counts", "arm_alias",
                 "component_magnitudes", "selected_alpha"):
        t[name].to_csv(out / f"{name}.csv", index=False)
    full = E.contrasts(t["arm_metrics"], "full", [E.PRIMARY] + E.SECONDARY)
    half = E.contrasts(t["arm_metrics"], "half", [E.PRIMARY] + [p for p in E.SECONDARY if "HGB24_F" not in p])
    con = pd.concat([full, half], ignore_index=True)
    con.to_csv(out / "contrasts.csv", index=False)

    pm = t["profile_metrics"].rename(columns={"profile_key": "arm"})
    curves = []
    for fam in ("full", "half"):
        pairs = [(pk, "COMMON/alpha_1p0") for pk in C.profile_keys() if pk != "COMMON/alpha_1p0"]
        curves.append(E.contrasts(pm.assign(population="all"), fam, pairs))
    pd.concat(curves, ignore_index=True).to_csv(out / "profile_curve_contrasts.csv", index=False)
    ha = E.half_agreement(t["_arm_preds"], t["selected_alpha"], t["component_magnitudes"], parents)
    ha.to_csv(out / "half_agreement.csv", index=False)
    E.event_cohort_summary(parents, ROOT).to_csv(out / "event_cohort_summary.csv", index=False)
    tc = []
    for pid in parents:
        tc += C.read(ROOT / "private/parents" / pid / "training_controls.json")["rows"]
    pd.DataFrame(tc).to_csv(out / "training_controls.csv", index=False)
    inv = []
    for pid in parents:
        fz = C.read(ROOT / "private/parents" / pid / "parent_freeze.json")
        for pk, p in fz["profiles"].items():
            inv.append({"parent_id": pid, "profile_key": pk, "basis": p["basis"], "alpha": p["alpha"],
                        "common_alpha_one": pk.startswith("COMMON"), "logical_refs": "RAW+PURE" if pk.startswith(
                            "COMMON") else p["basis"], "meta_sigmoids": [p["sigmoids"][f"meta{j}"]["key"] for j in
                                                                         range(3)],
                        "final_sigmoid": p["sigmoids"]["final"]["key"], "cutoff_repr": p["cutoff_repr"],
                        "effective_slope": p["effective_slope"], "orientation_flag": p["orientation_flag"],
                        "degenerate_flag": p["degenerate_flag"], "mean_meta_bce": p["mean_meta_bce"],
                        "status": "accepted", "parent_freeze_sha256": C.filehash(ROOT / "private/parents" / pid /
                                                                                 "parent_freeze.json")})
    pd.DataFrame(inv).to_csv(out / "profile_inventory.csv", index=False)
    blocks = [k for k, v in task_states().items() if v.startswith(("blocked", "failed"))]
    r = E.routing(con, cfg["routing"], integrity_ok=not blocks, reasons=blocks)
    C.write(out / "routing.json", r)
    C.write(out / "aggregate_receipt.json", {"utc": C.utc(), "files": {f.name: C.filehash(f) for f in
                                                                       sorted(out.glob("*")) if f.is_file()}})
    log(f"aggregate: route={r['route']}")



def cmd_status(args):
    from ecg_smart_attenuation_v5.fitting import ledger_events
    st = task_states()
    by = {}
    for k, v in st.items():
        kind = k.split("::")[0]
        by.setdefault(kind, {}).setdefault(v, 0)
        by[kind][v] += 1
    ev = ledger_events(ROOT)
    cnt = {}
    for e in ev:
        cnt.setdefault((e["kind"], e["event"]), 0)
        cnt[(e["kind"], e["event"])] += 1
    rs = C.read(ROOT / "run_state.json") if (ROOT / "run_state.json").exists() else {}
    print(json.dumps({"tasks": by, "ledger": {f"{a}:{b}": n for (a, b), n in sorted(cnt.items())},
                      "active_hours": round(rs.get("active_seconds", 0) / 3600, 4),
                      "f0": C.filehash(F0_PATH) if F0_PATH.exists() else None,
                      "blocked": [k for k, v in st.items() if v.startswith(("blocked", "failed_exhausted"))]},
                     indent=1))
    return 0


def cmd_tests(args):

    import subprocess
    vd = ROOT / "verification"
    vd.mkdir(parents=True, exist_ok=True)
    n = len(list(vd.glob("synthetic_junit_run*.xml"))) + 1
    recf = vd / f"synthetic_assertions_run{n}.jsonl"
    junit = vd / f"synthetic_junit_run{n}.xml"
    env = dict(os.environ, V5_TEST_RECORD=str(recf), PYTHONPATH=str(REPO / "src"))
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}",
                        "tests/test_smart_attenuation_v5.py"], cwd=REPO, env=env, capture_output=True, text=True)
    import xml.etree.ElementTree as ET
    suite = ET.parse(junit).getroot()
    suite = suite if suite.tag == "testsuite" else suite[0]
    cases = [{"test": c.get("name"), "seconds": float(c.get("time", 0)),
              "outcome": "failed" if c.find("failure") is not None or c.find("error") is not None else
              ("skipped" if c.find("skipped") is not None else "passed")} for c in suite.iter("testcase")]
    asserts = [json.loads(x) for x in recf.read_text().splitlines()] if recf.exists() else []
    synth = [a for a in asserts if a["test_id"] == "T99_synthetic_fit_count"]
    out = {"run": n, "utc": C.utc(), "seconds": time.time() - t0, "exit_code": p.returncode,
           "tests": cases, "n_tests": len(cases), "failed": sum(c["outcome"] != "passed" for c in cases),
           "assertions": asserts, "n_assertions": len(asserts),
           "all_passed": p.returncode == 0 and all(a["pass"] for a in asserts),
           "synthetic_ebm_fits": synth[0]["observed"] if synth else None,
           "test_source_sha256": C.filehash(REPO / "tests/test_smart_attenuation_v5.py"),
           "sources": {f: C.filehash(REPO / f) for f in NEW_SOURCES}, "label": "SYNTHETIC fixtures only",
           "stdout_tail": p.stdout[-3000:]}
    C.write(vd / f"synthetic_run_{n}.json", out)
    if out["all_passed"]:
        C.write(vd / "synthetic_tests.json", out)
    log(f"tests run {n}: {out['n_tests']} tests, failed={out['failed']}, assertions={out['n_assertions']}, "
        f"synthetic EBM fits={out['synthetic_ebm_fits']}")
    print(p.stdout[-2500:])
    return 0 if out["all_passed"] else 1


def cmd_verify(args):
    from ecg_smart_attenuation_v5 import verify as V
    return V.main(ROOT, args.stage)


def cmd_package(args):
    from ecg_smart_attenuation_v5 import package as P
    return P.main(ROOT, args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("intake")
    sub.add_parser("tests")
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-tasks", type=int, default=0)
    r.add_argument("--no-aggregate", action="store_true")
    sub.add_parser("status")
    v = sub.add_parser("verify")
    v.add_argument("--stage", default="complete")
    p = sub.add_parser("package")
    p.add_argument("--step", default="all")
    a = ap.parse_args()
    if a.cmd in ("run",) and "external" in " ".join(sys.argv).lower():
        raise SystemExit("external paths are refused")
    return {"intake": cmd_intake, "tests": cmd_tests, "freeze": cmd_freeze, "run": cmd_run, "status": cmd_status, "verify": cmd_verify,
            "package": cmd_package}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
