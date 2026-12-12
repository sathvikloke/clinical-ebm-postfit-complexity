
from __future__ import annotations

import argparse
import json
import sys

from .core import ROOT, load_config, read_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="smart_interactions", description=__doc__)
    ap.add_argument("command", choices=["intake", "run", "status", "verify"])
    ap.add_argument("--stage", default="dev", choices=["dev", "analyze", "final", "export", "all"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="dev stage: only the first N cell tasks (profiling)")
    a = ap.parse_args(argv)
    if a.command == "intake":
        from .intake import run_intake
        r = run_intake()
        print(json.dumps({"head": r["head"], "runtime_key": r["runtime_key"], "support": r["support"]}))
        return 0
    if a.command == "status":
        p = ROOT / "state" / "state.json"
        if not p.exists():
            print("{}")
            return 0
        st = read_json(p)
        counts = {}
        for tid, rec in st["tasks"].items():
            k = tid.split("|")[0] + ("|" + tid.split("|")[1] if tid.startswith("C|") else "")
            counts.setdefault(k, {}).setdefault(rec.get("state"), 0)
            counts[k][rec.get("state")] += 1
        print(json.dumps({"active_hours": round(st["active_seconds"] / 3600, 3), "counts": counts}, indent=1))
        return 0
    if a.command == "verify":
        from .verify import verify_all
        r = verify_all()
        print(json.dumps({"n_checks": r["n_checks"], "n_failed": r["n_failed"], "failed": r["failed"][:20]}))
        return 0 if not r["failed"] else 2
    from .coordinator import Coordinator, development_graph, final_graph
    cfg = load_config()
    if not (ROOT / "intake" / "pre_execution_receipt.json").exists():
        raise SystemExit("run intake first")
    co = Coordinator(a.workers)
    co.lock()
    stages = ["dev", "analyze", "final", "export"] if a.stage == "all" else [a.stage]
    for s in stages:
        if s == "dev":
            order, deps = development_graph(cfg)
            if a.limit:
                keep, n = [], 0
                for t in order:
                    if t["kind"] == "cell":
                        n += 1
                        if n > a.limit:
                            break
                    keep.append(t)
                order = keep
            counts = co.run_graph(order, deps, "dev")
            print(json.dumps({"stage": "dev", "counts": counts}))
            if a.limit or counts.get("completed", 0) != len(order):
                return 0 if a.limit else 3
        elif s == "analyze":
            from .analysis import run_analysis
            print(json.dumps(run_analysis(co)))
        elif s == "final":
            from .analysis import development_complete
            if not development_complete():
                raise SystemExit("development package incomplete: final stage refused")
            order, deps = final_graph(cfg)
            counts = co.run_graph(order, deps, "final")
            print(json.dumps({"stage": "final", "counts": counts}))
            if counts.get("completed", 0) != len(order):
                return 3
        elif s == "export":
            from .export import freeze_and_export
            print(json.dumps(freeze_and_export(co)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
