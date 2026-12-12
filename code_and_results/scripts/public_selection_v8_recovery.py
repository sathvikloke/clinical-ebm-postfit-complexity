#!/usr/bin/env python












from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO / "src"), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ecg_public_selection_v8_recovery import runtime as RT  # noqa: E402

V8, REC = RT.V8, RT.RECOVERY
LANES_TODO = ("diabetes", "arrhythmia")
ALL_LANES = ("smart_transport", "ctg", "diabetes", "arrhythmia")
TOOLS_READY = REC / "a1_tools_ready.json"


def log(m):
    line = f"[{RT.utc()}] {m}"
    print(line, flush=True)
    (REC / "logs").mkdir(parents=True, exist_ok=True)
    with (REC / "logs/coordinator.log").open("a") as f:
        f.write(line + "\n")


def counters():
    c = RT.read(V8 / "ledger/ledger_counters.json")
    return {k: v["started"] for k, v in c.items()}


def context_ids(lane):
    from ecg_public_selection_v8 import data as D
    if lane == "smart_transport":
        return [f"smart_transport/full/r{r}" for r in (2027, 2028, 2029)]
    return D.context_ids(lane)


def ctx_store(lane, ctx):
    return V8 / "private" / lane / "contexts" / ctx.split("/", 1)[1]


def authenticated_complete(lane, ctx) -> dict | None:

    st = ctx_store(lane, ctx)
    p = st / "context_completion.json"
    if not p.exists():
        return None
    c = RT.read(p)
    if RT.sha(st / "context_freeze.json") != c["freeze_sha256"]:
        raise RT.RecoveryError(f"{ctx}: freeze differs from completion receipt")
    if lane != "smart_transport" and RT.sha(st / "arm_refs.json") != c["arm_refs_sha256"]:
        raise RT.RecoveryError(f"{ctx}: arm refs differ from completion receipt")
    return c


def inventory():
    out = {}
    for lane in ALL_LANES:
        ids = context_ids(lane)
        comp = [c for c in ids if authenticated_complete(lane, c)]
        started = [c for c in ids if c not in comp and (ctx_store(lane, c) / "fits").exists()]
        out[lane] = {"required": len(ids), "complete": len(comp), "interrupted": started,
                     "never_started": [c for c in ids if c not in comp and c not in started]}
    return out



def cmd_authorize(a):
    if RT.AUTH.exists():
        log(f"authorization exists (never renewed): {RT.sha(RT.AUTH)}")
        return 0
    if RT.sha(RT.RECOVERY_MASTER) != RT.RECOVERY_MASTER_SHA256 or RT.sha(RT.RECOVERY_CONFIG) != RT.RECOVERY_CONFIG_SHA256:
        raise RT.RecoveryError("recovery master/config hash")
    ack = RT.read(RT.ACK)
    import calendar
    ack_epoch = calendar.timegm(time.strptime(ack["ack_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    cfg = RT.read(RT.RECOVERY_CONFIG)
    bindings = {"configs/public_selection_v8_recovery_a1.json": RT.RECOVERY_CONFIG_SHA256,
                "docs/superpowers/plans/2026-12-03-claude-v8-recovery-and-completion.md": RT.RECOVERY_MASTER_SHA256,
                str(RT.ACK.relative_to(REPO)): RT.sha(RT.ACK)}
    for p, v in cfg["original_bindings"].items():
        if p.startswith("artifacts/public_selection/v8/freezes/F2_"):
            continue
        if RT.sha(REPO / p) != v:
            raise RT.RecoveryError(f"original binding differs: {p}")
        bindings[p] = v
    for p in RT.WRAPPER_SOURCES:
        bindings[p] = RT.sha(REPO / p)
    orig = RT.authenticate_original()
    inv = inventory()
    auth = {"kind": "v8_recovery_a1_authorization", "renewable": False, "created_utc": RT.utc(),
            "ack_utc": ack["ack_utc"], "ack_epoch": ack_epoch, "fit_cutoff_epoch": ack_epoch + 9 * 3600 - 1800,
            "deadline_epoch": ack_epoch + 9 * 3600, "fit_cutoff_utc": RT.utc(ack_epoch + 9 * 3600 - 1800),
            "deadline_utc": RT.utc(ack_epoch + 9 * 3600), "bindings": bindings, "original": orig,
            "counters_at_authorization": counters(), "inventory_at_authorization": {
                k: {"complete": v["complete"], "interrupted": v["interrupted"], "never_started": len(v["never_started"])}
                for k, v in inv.items()},
            "orphans": cfg["orphan_attempts"], "allowed_overrides": cfg["time_authorization"]["allowed_in_memory_overrides"],
            "unchanged": "science, registry, caps (EBM 4668 / HGB 5400 / sigmoid 10470 starts), two attempts per identity",
            "original_deadline_utc": "2026-12-03T11:41:50Z (historical)"}
    REC.mkdir(parents=True, exist_ok=True)
    RT.AUTH.write_text(json.dumps(auth, indent=1, sort_keys=True))
    os.chmod(RT.AUTH, 0o444)
    log(f"authorization {RT.sha(RT.AUTH)} cutoff {auth['fit_cutoff_utc']} deadline {auth['deadline_utc']}")
    return 0



def cmd_reconcile(a):
    auth, s = RT.load_auth()
    p = REC / "orphan_reconciliation.json"
    if p.exists():
        log("reconciliation already recorded")
        return 0
    orphans = []
    for o in auth["orphans"]:
        ident = o["identity"]
        parts = ident.split("/")
        n = 5 if parts[1] == "half" else 4
        ctx, role = "/".join(parts[:n]), "/".join(parts[n:])
        orphans.append({"identity": ident, "completion_path": str(ctx_store("diabetes", ctx) / "fits" /
                                                                   role.replace("/", "__") / "completion.json")})
    rec = RT.reconcile_orphans(V8 / "ledger", orphans, f"recovery-a1-reconcile-{uuid.uuid4()}")
    rec["auth_sha256"] = s
    rec["counters_after"] = counters()
    p.write_text(json.dumps(rec, indent=1))
    os.chmod(p, 0o444)
    log(f"reconciled {[o['disposition'] for o in rec['orphans']]}; counters unchanged {rec['counters_after']}")
    return 0



def heartbeat(state):
    state["utc"] = RT.utc()
    state["rss_mb"] = RT.rss_mb(state.get("worker_pids", []))
    state["aggregate_rss_mb"] = sum(v for v in state["rss_mb"].values() if v)
    tmp = REC / ".heartbeat.tmp"
    tmp.write_text(json.dumps(state, indent=1, default=str))
    os.replace(tmp, REC / "heartbeat.json")


def closure(session, auth):

    while not TOOLS_READY.exists():
        if time.time() >= auth["deadline_epoch"] - 600:
            (REC / "handoff.json").write_text(json.dumps({
                "status": "TRAINING_DONE_CLOSURE_PENDING", "reason": "A1 tools not marked ready before deadline",
                "next": "python scripts/public_selection_v8_recovery.py run  (resumes closure only)", "utc": RT.utc()}))
            log("closure handoff written: A1 tools not ready")
            return
        (REC / "handoff.json").write_text(json.dumps({"status": "WAITING_FOR_A1_TOOLS", "utc": RT.utc(),
                                                       "next": "coordinator polls for a1_tools_ready.json"}))
        time.sleep(30)
    ready = RT.read(TOOLS_READY)
    for p, h in ready["sources"].items():
        if RT.sha(REPO / p) != h:
            log(f"A1 tool {p} changed after ready marker; closure deferred")
            (REC / "handoff.json").write_text(json.dumps({"status": "A1_TOOLS_CHANGED", "path": p, "utc": RT.utc()}))
            return
    for lane in ALL_LANES:
        done = REC / "closures" / lane / "ACTIVE.json"
        if done.exists() and RT.read(done).get("tools_ready_sha256") == RT.sha(TOOLS_READY):
            continue
        for cmd in (["-m", "ecg_public_selection_v8_recovery.closure", "export", lane],
                    ["scripts/check_public_selection_v8_recovery.py", "--lane", lane, "--procs", "4"],
                    ["scripts/check_public_selection_v8_recovery.py", "--lane", lane, "--corruption"],
                    ["-m", "ecg_public_selection_v8_recovery.closure", "package", lane]):
            t = time.time()
            r = subprocess.run([sys.executable] + cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO / "src")},
                               capture_output=True, text=True)
            (REC / "logs").mkdir(parents=True, exist_ok=True)
            with (REC / "logs" / f"closure_{lane}.log").open("a") as f:
                f.write(f"\n== {RT.utc()} {' '.join(cmd)} rc={r.returncode} {time.time() - t:.0f}s\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")
            log(f"closure {lane}: {' '.join(cmd[-2:])} rc={r.returncode} {time.time() - t:.0f}s")
    (REC / "handoff.json").write_text(json.dumps({"status": "CLOSURE_ATTEMPTED_ALL_LANES", "utc": RT.utc()}))


def cmd_run(a):
    auth, auth_sha = RT.load_auth()
    lock = RT.OwnerLock(REC / "coordinator.lock").acquire(
        {"pid": os.getpid(), "start_utc": RT.utc(), "executable": sys.executable, "argv": sys.argv})
    session = f"v8-recovery-a1-{uuid.uuid4()}"
    RT.authenticate_original()
    RT.apply_override(auth)
    if not (REC / "orphan_reconciliation.json").exists():
        raise RT.RecoveryError("reconcile orphans before running")
    from ecg_public_selection_v8 import common as C
    run_rec = {"session": session, "pid": os.getpid(), "start_utc": RT.utc(), "argv": sys.argv,
               "auth_sha256": auth_sha, "fit_cutoff_utc": auth["fit_cutoff_utc"], "deadline_utc": auth["deadline_utc"],
               "wrapper_sources": {p: RT.sha(REPO / p) for p in RT.WRAPPER_SOURCES}, "counters_start": counters()}
    (REC / "runs").mkdir(parents=True, exist_ok=True)
    (REC / "runs" / f"{session}.json").write_text(json.dumps(run_rec, indent=1))
    inv = inventory()
    tasks = []
    for lane in LANES_TODO:
        f0 = RT.sha(V8 / "freezes" / f"F0_{lane}.json")
        reg = RT.sha(V8 / "intake" / lane / "registry.json")
        todo = inv[lane]["interrupted"] + inv[lane]["never_started"]
        order = {c: i for i, c in enumerate(context_ids(lane))}
        for c in sorted(todo, key=lambda c: order[c]):
            tasks.append((lane, c, f0, reg, session))
    log(f"run {session}: {len(tasks)} contexts to finish; cutoff {auth['fit_cutoff_utc']}; inventory "
        f"{ {k: v['complete'] for k, v in inv.items()} }")
    state = {"session": session, "pid": os.getpid(), "phase": "training", "queued": len(tasks), "done": [],
             "running": {}, "worker_pids": [], "deadline_utc": auth["deadline_utc"]}
    ctxm = mp.get_context("spawn")
    it = iter(tasks)
    pending = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=ctxm, initializer=RT.worker_init,
                             initargs=(str(RT.AUTH), auth_sha, str(REC / "workers"), session)) as ex:
        for _ in range(4):
            t = next(it, None)
            if t:
                pending[ex.submit(RT.run_context, t)] = t
                state["running"][t[1]] = RT.utc()
        last = 0
        while pending:
            fin, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            state["worker_pids"] = list(getattr(ex, "_processes", {}).keys())
            for f in fin:
                t = pending.pop(f)
                state["running"].pop(t[1], None)
                try:
                    res = f.result()
                except Exception as exc:
                    res = {"ctx": t[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                state["done"].append(res)
                log(f"{res['ctx']} -> {res['status']} {res.get('wall', 0):.0f}s {res.get('error', '')}")
                if time.time() < C.FIT_CUTOFF_EPOCH:
                    nt = next(it, None)
                    if nt:
                        pending[ex.submit(RT.run_context, nt)] = nt
                        state["running"][nt[1]] = RT.utc()
            if time.time() - last > 30:
                heartbeat(state)
                last = time.time()
    left = [t[1] for t in it]
    state.update(phase="training_finished", not_dispatched=left, counters=counters())
    heartbeat(state)
    run_rec.update(end_training_utc=RT.utc(), not_dispatched=left, counters_end=counters(),
                   results=state["done"])
    (REC / "runs" / f"{session}.json").write_text(json.dumps(run_rec, indent=1))
    log(f"training finished; not dispatched {len(left)}; counters {counters()}")
    state["phase"] = "closure"
    heartbeat(state)
    closure(session, auth)
    state["phase"] = "finished"
    heartbeat(state)
    lock.release()
    log("coordinator exit")
    return 0


def cmd_launch(a):

    (REC / "logs").mkdir(parents=True, exist_ok=True)
    out = open(REC / "logs" / f"run_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.out", "ab")
    p = subprocess.Popen([sys.executable, str(Path(__file__)), "run"], cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    (REC / "launch.json").write_text(json.dumps({"pid": p.pid, "utc": RT.utc(), "log": out.name}))
    log(f"launched coordinator pid {p.pid}")
    return 0


def cmd_status(a):
    hb = RT.read(REC / "heartbeat.json") if (REC / "heartbeat.json").exists() else {}
    launch = RT.read(REC / "launch.json") if (REC / "launch.json").exists() else {}
    inv = inventory()
    print(json.dumps({"utc": RT.utc(), "coordinator_pid": launch.get("pid"),
                      "coordinator_alive": RT.process_alive(launch["pid"]) if launch else None,
                      "phase": hb.get("phase"), "heartbeat_utc": hb.get("utc"),
                      "aggregate_rss_mb": hb.get("aggregate_rss_mb"), "counters": counters(),
                      "inventory": {k: {"complete": v["complete"], "remaining": len(v["interrupted"]) + len(v["never_started"])}
                                    for k, v in inv.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["authorize", "reconcile", "run", "launch", "status"])
    a = ap.parse_args()
    sys.exit({"authorize": cmd_authorize, "reconcile": cmd_reconcile, "run": cmd_run, "launch": cmd_launch,
              "status": cmd_status}[a.cmd](a) or 0)
