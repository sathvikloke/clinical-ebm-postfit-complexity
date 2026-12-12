








import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ecg_public.common import DEFAULT_ROOT, append_jsonl  # noqa: E402
from ecg_public.queue import WORKER_RUNTIME_ENV  # noqa: E402


def worker_pids(worker):
    out = subprocess.run(["pgrep", "-f", f"ecg_public.cli worker .*--worker-id {worker}( |$)"],
                         capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def held_cell(root, pid):
    for lock in (root / "runs").glob("*/.lock"):
        try:
            info = json.loads(lock.read_text())
        except (OSError, ValueError):
            continue
        if int(info.get("pid", -1)) == pid:
            return lock.parent
    return None


def mtime(path):
    return path.stat().st_mtime if path.exists() else None


def launch(worker, kinds, root):
    cmd = [str(PROJECT / ".venv/bin/python"), "-m", "ecg_public.cli", "worker", "--device", "mps",
           "--worker-id", worker, "--kinds", kinds]
    with open(root / "logs" / f"worker_{worker}.log", "a") as log:
        proc = subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **WORKER_RUNTIME_ENV, "PYTHONPATH": "src"}, start_new_session=True)
    subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(proc.pid)], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return proc.pid, cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--kinds", required=True, choices=("all", "nonpair", "pair_first"))
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()
    root = DEFAULT_ROOT
    events = root / "queue" / "supervisor_events.jsonl"
    pids = worker_pids(args.worker)
    if len(pids) != 1:
        print(f"expected exactly one live {args.worker}, found {pids}")
        return 2
    pid = pids[0]
    cell = held_cell(root, pid)
    boundary = "no_cell_held"
    if cell is not None:
        start_last, deadline = mtime(cell / "last.pt"), time.time() + args.timeout
        while time.time() < deadline:
            if (cell / "result.json").exists():
                boundary = "cell_completed"
                break
            if mtime(cell / "last.pt") != start_last:
                boundary = "epoch_checkpoint"
                break
            if not worker_pids(args.worker):
                boundary = "worker_exited"
                break
            time.sleep(1)
        else:
            print("timeout waiting for a checkpoint boundary; worker left untouched")
            append_jsonl(events, {"event": "handover_timeout", "worker": args.worker, "pid": pid,
                                  "cell": cell.name, "time": time.time()})
            return 3
    if worker_pids(args.worker):
        os.kill(pid, signal.SIGTERM)
        for _ in range(60):
            if not worker_pids(args.worker):
                break
            time.sleep(0.5)
        else:
            print("worker did not exit after SIGTERM; not relaunching")
            return 4
    append_jsonl(events, {"event": "handover_stopped", "worker": args.worker, "old_pid": pid,
                          "cell": cell.name if cell else None, "boundary": boundary, "time": time.time()})
    new_pid, cmd = launch(args.worker, args.kinds, root)
    append_jsonl(events, {"event": "handover_relaunched", "worker": args.worker, "pid": new_pid, "cmd": cmd,
                          "runtime_env": WORKER_RUNTIME_ENV,
                          "time": time.time()})
    print(f"{args.worker}: stopped {pid} at {boundary} ({cell.name if cell else '-'}); relaunched as {new_pid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
