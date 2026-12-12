#!/usr/bin/env python





from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import calendar  # noqa: E402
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
from ecg_smart_nested_v7 import common as C  # noqa: E402
from ecg_smart_nested_v7 import nesting as N  # noqa: E402
from ecg_smart_nested_v7 import sources as S  # noqa: E402

ROOT = C.ROOT
F0_PATH = ROOT / "freezes/F0.json"
ACK_UTC = "2026-12-02T15:24:05Z"
ACK_EPOCH = calendar.timegm(time.strptime(ACK_UTC, "%Y-%m-%dT%H:%M:%SZ"))
DEADLINE_EPOCH = ACK_EPOCH + 6 * 3600
NEW_SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_nested_v7").glob("*.py")] +
                     ["scripts/smart_nested_selection_v7.py",
                      "tests/test_smart_nested_selection_v7.py"])
REUSED_SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_attenuation_v5").glob("*.py")] +
                        [str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_recipe_v6").glob("*.py")] +
                        ["src/ecg_smart_capacity_v3/science.py", "src/ecg_smart_validation_v4/final.py",
                         "src/ecg_smart_validation_v4/core.py", "src/ecg_smart_interactions/core.py",
                         "src/ecg_smart_interactions/data.py", "src/ecg_smart_interactions/estimators.py",
                         "src/ecg_smart_reciprocal/metrics.py"])
CONFIGS = ["configs/smart_nested_selection_v7.json", "configs/smart_recipe_shrinkage_v6.json",
           "configs/smart_interaction_attenuation_v5.json", "configs/smart_interactions_v1.json",
           "configs/smart_repair_dev_v2.json", "configs/smart_capacity_alignment_v3.json"]
DATA_INPUTS = ["artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
               "artifacts/smart_reciprocal/v1/intake/feature_manifest.json",
               "artifacts/smart_reciprocal/v1/intake/private/groups.parquet",
               "artifacts/smart_reciprocal/v1/intake/private/splits.parquet",
               "artifacts/smart_interactions/v1/intake/private/half_assignments.parquet",
               "docs/superpowers/plans/2026-12-02-claude-smart-nested-selection-v7.md",
               "docs/results/SMART_NESTED_SELECTION_V7_DECISION_2026-12-02.md",
               "docs/CLAUDE_SMART_NESTED_V7_MANIFEST.json"]


def log(m):
    line = f"[{C.utc()}] {m}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "logs/coordinator.log").open("a") as f:
        f.write(line + "\n")


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()


def registry():
    return [json.loads(x) for x in (ROOT / "intake/registry.jsonl").read_text().splitlines()]



def cmd_intake(a):
    cfg = C.load_config()
    intake = C.make_intake(cfg)
    touched = S.Touched()
    for f in DATA_INPUTS:
        touched.hash(REPO / f)
    if touched.files["artifacts/smart_reciprocal/v1/intake/private/groups.parquet"] != C.GROUPS_SHA256 or \
            touched.files["artifacts/smart_reciprocal/v1/intake/private/splits.parquet"] != C.SPLITS_SHA256:
        raise C.IntegrityError("group/split source hashes differ from the master")
    reg = S.registry(intake, touched)
    uni = C.identity_universe()
    d = ROOT / "intake"
    d.mkdir(parents=True, exist_ok=True)
    mreport = {}
    for ctx in reg:
        pid = ctx["context"]
        sets = intake.parent_sets(pid)
        mem = N.context_memberships(intake.ds, ctx["repeat"], sets["rows"], sets["cal"])
        other = []
        if ctx["lane"] == "half":
            p = pid.split("/")
            other = intake.half(int(p[1][1:]), int(p[2][1:]), int(p[3][1:])).other
        rep = N.validate_context(mem, sets["eval"], other, groups_of=intake.ds.groups_of)
        cdir = ROOT / "private/contexts" / pid
        cdir.mkdir(parents=True, exist_ok=True)
        tp = cdir / "nested_memberships.parquet"
        dig = N.membership_digests(mem)
        if tp.exists():
            old = C.read(cdir / "nested_memberships.json")
            if old["digests"] != dig:
                raise C.IntegrityError(f"{pid}: regenerated nested memberships differ from stored")
        else:
            N.membership_table(mem).to_parquet(tp, index=False)
            C.write(cdir / "nested_memberships.json", {"context": pid, "seeds": [f["seed"] for f in mem["folds"]],
                                                       "seed_purpose": C.SPLIT_SEED_PURPOSE,
                                                       "helper": "ecg_smart_interactions.data.grouped_folds",
                                                       "table_sha256": C.filehash(tp), "digests": dig,
                                                       "structural_validation": rep, "created_utc": C.utc()})
        mreport[pid] = {"table_sha256": C.read(cdir / "nested_memberships.json")["table_sha256"],
                        "digests_digest": C.digest(dig), "validation": rep}
    with (d / "registry.jsonl").open("w") as fh:
        for r in reg:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    C.write(d / "identity_universe.json", uni)
    C.write(d / "memberships_receipt.json", mreport)
    C.write(d / "preservation_baseline.json", {"files": touched.files, "created_utc": C.utc()})
    C.write(d / "intake_receipt.json", {
        "utc": C.utc(), "ack_utc": ACK_UTC, "deadline_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                          time.gmtime(DEADLINE_EPOCH)),
        "head": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": git("status", "--short").splitlines(), "contexts": len(reg), "counts": uni["counts"],
        "categories": {c: sum(r["category"] == c for r in reg) for c in sorted({r["category"] for r in reg})},
        "pid": os.getpid(), "host": socket.gethostname(), "cpu_count": os.cpu_count(),
        "label_access": "training labels of each context only (inner fits, nested sigmoids, held-fold training "
                        "losses); outer evaluation labels and external release never read",
        "outer_metrics_computed": False})
    log(f"intake contexts={len(reg)} counts={uni['counts']} memberships={len(mreport)}")
    return 0



def cmd_tests(a):
    out = ROOT / "verification"
    out.mkdir(parents=True, exist_ok=True)
    n = len(list(out.glob("tests_run*.json"))) + 1
    junit = out / f"tests_run{n}.xml"
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_smart_nested_selection_v7.py", f"--junitxml={junit}"],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    (out / f"tests_run{n}.txt").write_text(r.stdout + r.stderr)
    C.write(out / f"tests_run{n}.json", {"exit": r.returncode, "seconds": time.time() - t, "utc": C.utc(),
                                         "tail": (r.stdout + r.stderr).strip().splitlines()[-3:],
                                         "junit_sha256": C.filehash(junit) if junit.exists() else None,
                                         "sources": {p: C.filehash(REPO / p) for p in NEW_SOURCES}})
    log(f"tests run{n} exit={r.returncode} {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    return r.returncode



def resolved_parameters():
    from ecg_smart_validation_v4 import final as V4F
    fs = C5.S3.FeatureSet("F", "full", tuple(f"f{i}" for i in range(74)), C5.S3.pair_universe(74))
    _, params, _ = V4F.build(C5.S3.Settings(), fs, C.FIXED_RECIPE, 0)
    return C5.json_safe({k: v for k, v in params.items() if k != "random_state"})


def identity():
    tests = sorted((ROOT / "verification").glob("tests_run*.json"))
    last = C.read(tests[-1]) if tests else None
    return {"new_sources": {p: C.filehash(REPO / p) for p in NEW_SOURCES},
            "reused_sources": {p: C.filehash(REPO / p) for p in REUSED_SOURCES},
            "configs": {p: C.filehash(REPO / p) for p in CONFIGS},
            "data_inputs": {p: C.filehash(REPO / p) for p in DATA_INPUTS},
            "intake": {p.name: C.filehash(p) for p in sorted((ROOT / "intake").glob("*"))},
            "runtime": C5.runtime_identity(), "library_sources": C5.library_sources(),
            "resolved_ebm_parameters": resolved_parameters(), "fixed_recipe": C.FIXED_RECIPE,
            "alphas": list(C.ALPHAS), "selectors": list(C.SELECTORS), "tie_tolerance": C.TIE, "clip": C.CLIP,
            "expected_counts": C.EXPECTED, "max_workers": 4, "threads_per_fit": 1, "attempts_per_identity": 2,
            "ack_utc": ACK_UTC, "deadline_epoch": DEADLINE_EPOCH,
            "tests": {"receipt": tests[-1].name, "exit": last["exit"], "tail": last["tail"]} if last else None}


def cmd_freeze(a):
    ident = identity()
    if not ident["tests"] or ident["tests"]["exit"] != 0:
        raise C.IntegrityError("freeze refused: latest v7 test receipt is not passing")
    if ident["tests"] and C.read(sorted((ROOT / "verification").glob("tests_run*.json"))[-1])["sources"] != \
            ident["new_sources"]:
        raise C.IntegrityError("freeze refused: sources changed after the passing test run")
    if F0_PATH.exists():
        bad = diff(C.read(F0_PATH)["identity"], ident)
        log(f"F0 exists {C.filehash(F0_PATH)[:12]} mismatches={bad}")
        return 0 if not bad else 2
    F0_PATH.parent.mkdir(parents=True, exist_ok=True)
    C.write(F0_PATH, {"kind": "v7_F0", "identity": ident, "identity_digest": C.digest(ident), "created_utc": C.utc()})
    os.chmod(F0_PATH, 0o444)
    log(f"F0 sha256={C.filehash(F0_PATH)}")
    return 0


def diff(old, new, path=""):
    out = []
    skip = {"tests"}
    for k in sorted(set(old) | set(new)):
        if not path and k in skip:
            continue
        if isinstance(old.get(k), dict) and isinstance(new.get(k), dict):
            out += diff(old[k], new[k], f"{path}{k}/")
        elif old.get(k) != new.get(k):
            out.append(f"{path}{k}")
    return out


def load_f0():
    if not F0_PATH.exists():
        raise C.IntegrityError("F0 absent")
    s = C.read(F0_PATH)
    bad = diff(s["identity"], identity())
    bad = [b for b in bad if not b.startswith("intake/") or b == "intake/registry.jsonl"]
    bad = [b for b in bad if not b.startswith("runtime/threads")]
    if bad:
        raise C.IntegrityError(f"identity differs from F0: {bad[:8]}")
    return C.filehash(F0_PATH)



_W = {}


def _ctx(session):
    if "intake" not in _W:
        from ecg_smart_attenuation_v5.fitting import Ledger
        _W["intake"], _W["settings"] = C.make_intake(), C5.S3.Settings()
        u = C.read(ROOT / "intake/identity_universe.json")
        _W["ledger"] = Ledger(ROOT, {"ebm": set(u["ebm"]), "sigmoid": set(u["sigmoid"])},
                              {"ebm": 810, "sigmoid": 1350}, 2, session, DEADLINE_EPOCH)
        _W["reg"] = {r["context"]: r for r in registry()}
    _W["ledger"].session = session
    return _W


def worker(kind, pid, j, k, f0, session):
    from ecg_smart_nested_v7 import work as Wk
    w = _ctx(session)
    if C.filehash(F0_PATH) != f0:
        raise C.IntegrityError("F0 changed under the worker")
    t = time.time()
    if kind == "inner":
        r = Wk.run_inner(ROOT, w["ledger"], w["intake"], w["reg"][pid], j, k, f0, w["settings"])
    else:
        r = Wk.run_context(ROOT, w["ledger"], w["intake"], w["reg"][pid], f0)
    return {**r, "wall": time.time() - t, "pid": os.getpid()}


def task_event(ev):
    with (ROOT / "tasks.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with (ROOT / "tasks.jsonl").open("a") as f:
            f.write(json.dumps({**ev, "utc": C.utc(), "t": time.time()}, sort_keys=True, default=str) + "\n")
        fcntl.flock(lk, fcntl.LOCK_UN)


def tasks():
    p = ROOT / "tasks.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def inner_done(pid, j, k):
    return (ROOT / "private/inner" / pid / f"c{j}" / f"w{k}" / "completion.json").exists()


def ctx_done(pid):
    return (ROOT / "private/contexts" / pid / "export_receipt.json").exists()


def cmd_run(a):
    f0 = load_f0()
    lockf = (ROOT / "coordinator.lock").open("a")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another coordinator holds the lease; refusing")
        return 3
    session = str(uuid.uuid4())
    C.write(ROOT / "run_state.json", {"session": session, "pid": os.getpid(), "host": socket.gethostname(),
                                      "started_utc": C.utc(), "f0_sha256": f0, "workers": a.workers,
                                      "heartbeat_utc": C.utc()})
    reg = [r["context"] for r in registry()]
    if a.contexts:
        reg = reg[:a.contexts]
    failed = {t["task"] for t in tasks() if t["event"] == "failed"} - {t["task"] for t in tasks()
                                                                       if t["event"] == "complete"}
    pending = []
    for pid in reg:
        for j in range(3):
            for k in range(3):
                key = f"inner::{pid}::{j}::{k}"
                if not inner_done(pid, j, k) and (a.retry_failed or key not in failed):
                    pending.append(("inner", pid, j, k))
    if a.max_ebm is not None:
        pending = pending[:a.max_ebm]
    log(f"run session={session[:8]} workers={a.workers} pending_inner={len(pending)} f0={f0[:12]}")
    t0 = time.time()
    n_ok = n_fail = 0
    blocked_ctx = set()
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        queue = list(pending)
        ctx_q = []

        def ready_contexts():
            for pid in reg:
                if ctx_done(pid) or pid in blocked_ctx or pid in ctx_q or any(
                        f[1] == pid and f[0] == "context" for f in futs.values()):
                    continue
                if all(inner_done(pid, j, k) for j in range(3) for k in range(3)):
                    if (a.retry_failed or f"context::{pid}" not in failed):
                        ctx_q.append(pid)

        ready_contexts()
        while queue or ctx_q or futs:
            if time.time() >= DEADLINE_EPOCH - 120:
                log("deadline guard reached; not submitting new tasks")
                queue, ctx_q = [], []
            while len(futs) < a.workers and (ctx_q or queue):
                if ctx_q:
                    pid = ctx_q.pop(0)
                    spec = ("context", pid, None, None)
                else:
                    spec = queue.pop(0)
                tk = f"{spec[0]}::{spec[1]}" + (f"::{spec[2]}::{spec[3]}" if spec[0] == "inner" else "")
                task_event({"event": "start", "task": tk, "session": session})
                futs[ex.submit(worker, *spec, f0, session)] = (spec[0], spec[1], tk)
            if not futs:
                break
            done, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED, timeout=60)
            C.write(ROOT / "run_state.json", {**C.read(ROOT / "run_state.json"), "heartbeat_utc": C.utc(),
                                              "inflight": len(futs), "queued": len(queue)})
            for fu in done:
                kind, pid, tk = futs.pop(fu)
                try:
                    r = fu.result()
                    n_ok += 1
                    task_event({"event": "complete", "task": tk, "session": session, "result": r})
                    if kind == "context":
                        log(f"context accepted {pid} ({r.get('seconds', 0):.1f}s)")
                except BaseException as exc:
                    n_fail += 1
                    if kind == "context":
                        blocked_ctx.add(pid)
                    task_event({"event": "failed", "task": tk, "session": session, "error": repr(exc)[:2000],
                                "trace": traceback.format_exception(exc)[-3:]})
                    log(f"FAILED {tk}: {repr(exc)[:300]}")
                if (n_ok + n_fail) % 20 == 0:
                    log(f"progress ok={n_ok} fail={n_fail} elapsed={time.time() - t0:.0f}s")
            ready_contexts()
    C.write(ROOT / "run_state.json", {**C.read(ROOT / "run_state.json"), "finished_utc": C.utc(),
                                      "ok": n_ok, "failed": n_fail, "seconds": time.time() - t0})
    log(f"run finished ok={n_ok} failed={n_fail} seconds={time.time() - t0:.1f}")
    return 0 if n_fail == 0 else 1


def cmd_status(a):
    reg = [r["context"] for r in registry()]
    inner = sum(inner_done(p, j, k) for p in reg for j in range(3) for k in range(3))
    ctx = sum(ctx_done(p) for p in reg)
    cnt = C.read(ROOT / "ledger_counters.json") if (ROOT / "ledger_counters.json").exists() else {}
    tl = tasks()
    st = {"inner_accepted": inner, "contexts_exported": ctx, "ledger_started": {k: v["started"] for k, v in cnt.items()},
          "task_failures": sum(t["event"] == "failed" for t in tl), "utc": C.utc(),
          "remaining_s_to_deadline": DEADLINE_EPOCH - time.time()}
    print(json.dumps(st, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["intake", "tests", "freeze", "run", "status"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-ebm", type=int, default=None)
    ap.add_argument("--contexts", type=int, default=None)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    if a.workers < 1 or a.workers > 4:
        raise SystemExit("workers must be 1..4")
    ROOT.mkdir(parents=True, exist_ok=True)
    cmd = {"intake": cmd_intake, "tests": cmd_tests, "freeze": cmd_freeze, "run": cmd_run, "status": cmd_status}
    log(f"invoke {' '.join(sys.argv[1:])} pid={os.getpid()}")
    rc = cmd[a.cmd](a)
    log(f"exit {a.cmd} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
