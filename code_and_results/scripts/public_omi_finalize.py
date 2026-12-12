






import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_public.common import DEFAULT_ROOT, append_jsonl, read_json, write_json  # noqa: E402
from ecg_public.queue import cell_state  # noqa: E402

DONE = {"ARTIFACTS_WRITTEN", "VERIFIED_ALIAS"}


def wait_for_fits(root, poll, log):
    while True:
        inventory = read_json(root / "queue" / "inventory.json")
        by_id = {c["cell_id"]: c for c in inventory["cells"]}
        states = {c["cell_id"]: cell_state(root, c, by_id) for c in inventory["cells"]}
        stuck = [k for k, v in states.items() if v == "RECOVERY_REQUIRED"]
        pending = [k for k, v in states.items() if v not in DONE]
        append_jsonl(log, {"time": time.time(), "pending": len(pending), "recovery_required": stuck})
        if stuck:
            return stuck
        if not pending:
            return []
        time.sleep(poll)


def finalize(root, device="mps", poll=300, registry=None, bstar_provider=None, wait=True):
    from ecg_public.export import export_all, freeze
    from ecg_public.registry import DEFAULT_REGISTRY, generate
    from ecg_public.verify import package_labels, verify, write_artifact_index, write_environment
    root = Path(root)
    registry = Path(registry or DEFAULT_REGISTRY)
    log = root / "queue" / "finalize_events.jsonl"
    if wait:
        stuck = wait_for_fits(root, poll, log)
        if stuck:
            print("RECOVERY_REQUIRED:", stuck, flush=True)
            return 3

    write_json(root / "verify" / "completeness_summary.json",
               {"state": "INCOMPLETE", "reason": "finalization in progress", "checked_unix": time.time()})
    step = "start"
    try:
        step = "freeze"
        if not (root / "freeze" / "analysis_freeze.json").exists():
            print("freeze:", freeze(root, bstar_provider=bstar_provider)["summary"], flush=True)
        step = "export"
        export_all(root, device=device, log=lambda m: print(m, flush=True))
        step = "labels"
        print("labels:", package_labels(root), flush=True)
        step = "environment"
        write_environment(root)
        step = "registry"
        print("registry:", generate(root, registry), flush=True)
        step = "index"
        write_artifact_index(root, registry)
        step = "verify"
        summary = verify(root, registry)["summary"]
    except Exception as exc:
        append_jsonl(log, {"time": time.time(), "failed_step": step, "error": repr(exc)})
        write_json(root / "verify" / "completeness_summary.json",
                   {"state": "INCOMPLETE", "reason": f"finalization failed at {step}: {exc!r}",
                    "checked_unix": time.time()})
        print(f"FINALIZE_FAILED at {step}: {exc!r}", flush=True)
        return 4
    print("verify:", summary, flush=True)
    append_jsonl(log, {"time": time.time(), "final_state": summary["state"]})
    return 0 if summary["state"] == "EXECUTION_READY_FOR_CODEX" else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--poll", type=int, default=300)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--registry", type=Path, default=None)
    args = parser.parse_args()
    return finalize(args.root, device=args.device, poll=args.poll, registry=args.registry)


if __name__ == "__main__":
    raise SystemExit(main())
