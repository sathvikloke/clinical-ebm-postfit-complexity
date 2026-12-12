








import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ecg_public.common import DEFAULT_ROOT, append_jsonl, read_json  # noqa: E402
from ecg_public.queue import WORKER_RUNTIME_ENV, cell_state, is_pair_cell  # noqa: E402



WORKERS = {"w0": "pair_first", "w1": "nonpair"}


STALL_SECONDS = {"pair": 3600, "nonpair": 1800}
MAX_RESTARTS_PER_HOUR = 3


def pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def launch(args, log_path):
    with open(log_path, "a") as log:
        proc = subprocess.Popen(args, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **WORKER_RUNTIME_ENV, "PYTHONPATH": "src"}, start_new_session=True)
    subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(proc.pid)], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return proc.pid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=600)
    args = parser.parse_args()
    root = DEFAULT_ROOT
    events = root / "queue" / "supervisor_events.jsonl"
    restarts = {}
    append_jsonl(events, {"event": "supervisor_start", "pid": os.getpid(), "time": time.time()})
    while True:
        now = time.time()
        inventory = read_json(root / "queue" / "inventory.json")
        by_id = {c["cell_id"]: c for c in inventory["cells"]}
        states = {c["cell_id"]: cell_state(root, c, by_id) for c in inventory["cells"]}
        fit_states = [states[c["cell_id"]] for c in inventory["cells"] if c["kind"] == "fit"]
        remaining = any(s not in ("ARTIFACTS_WRITTEN", "VERIFIED_ALIAS", "RECOVERY_REQUIRED") for s in fit_states)
        for worker, kinds in WORKERS.items():
            alive = pids(f"ecg_public.cli worker .*--worker-id {worker}( |$)")
            if alive or not remaining:
                continue
            history = [t for t in restarts.get(worker, []) if now - t < 3600]
            if len(history) >= MAX_RESTARTS_PER_HOUR:
                append_jsonl(events, {"event": "restart_rate_limited", "worker": worker, "time": now})
                continue
            cmd = [str(PROJECT / ".venv/bin/python"), "-m", "ecg_public.cli", "worker", "--device", "mps",
                   "--worker-id", worker, "--kinds", kinds]
            pid = launch(cmd, root / "logs" / f"worker_{worker}.log")
            restarts[worker] = history + [now]
            append_jsonl(events, {"event": "worker_relaunched", "worker": worker, "pid": pid, "cmd": cmd, "time": now})
        for cell in inventory["cells"]:
            if states[cell["cell_id"]] != "RUNNING":
                continue
            last = root / "runs" / cell["cell_id"] / "last.pt"
            lock = root / "runs" / cell["cell_id"] / ".lock"
            reference = last.stat().st_mtime if last.exists() else lock.stat().st_mtime
            limit = STALL_SECONDS["pair" if is_pair_cell(root, cell) else "nonpair"]
            if cell.get("input_contract") == "full_resolution":
                limit *= 2
            if now - reference > limit:
                append_jsonl(events, {"event": "possible_stall", "cell": cell["cell_id"],
                                      "seconds_since_checkpoint": round(now - reference), "time": now})
        try:
            from ecg_public.devsnapshot import refresh_on_milestones
            for name in refresh_on_milestones(root, log=lambda m: None):
                append_jsonl(events, {"event": "development_snapshot", "milestone": name, "time": now})
        except Exception as exc:
            append_jsonl(events, {"event": "development_snapshot_failed", "error": repr(exc), "time": now})
        summary = root / "verify" / "completeness_summary.json"
        ready = summary.exists() and read_json(summary).get("state") in ("EXECUTION_READY_FOR_CODEX", "UNRESOLVED_HARD_BLOCK")
        fin_log = root / "queue" / "finalize_events.jsonl"
        last = {}
        if fin_log.exists():
            import json
            lines = fin_log.read_text().splitlines()
            last = json.loads(lines[-1]) if lines else {}
        failed = bool(last.get("failed_step") or last.get("recovery_required")
                      or last.get("final_state") not in (None, "EXECUTION_READY_FOR_CODEX"))
        if not ready and not pids("public_omi_finalize.py") and failed:
            append_jsonl(events, {"event": "finalizer_needs_attention", "last": last, "time": now})
        elif not ready and not pids("public_omi_finalize.py"):
            history = [t for t in restarts.get("finalizer", []) if now - t < 3600]
            if len(history) < MAX_RESTARTS_PER_HOUR:
                cmd = [str(PROJECT / ".venv/bin/python"), "scripts/public_omi_finalize.py", "--device", "mps",
                       "--poll", "600"]
                pid = launch(cmd, root / "logs" / "finalize.log")
                restarts["finalizer"] = history + [now]
                append_jsonl(events, {"event": "finalizer_relaunched", "pid": pid, "time": now})
        if not remaining and ready:
            append_jsonl(events, {"event": "supervisor_exit_complete", "time": now})
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
