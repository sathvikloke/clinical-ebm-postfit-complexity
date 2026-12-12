from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_termwise_v11 import verify as V

V.install_guards()


def main(argv=None):
    ap = argparse.ArgumentParser(description="v11 no-fit independent verifier (saved arrays only)")
    ap.add_argument("command", choices=["freeze", "training", "export"])
    ap.add_argument("--contexts", default=None, help="comma-separated context ids (default: all eligible)")
    ap.add_argument("--workers", type=int, default=1, help="processes, at most 3")
    a = ap.parse_args(argv)
    root = V.REPO / V.ROOT_REL
    if a.command == "freeze":
        p = V.write_freeze(V.REPO, root)
        print(json.dumps({"freeze": str(p.relative_to(V.REPO)), "sha256": V.sha256_file(p)}))
        return 0
    fr = V.require_freeze(V.REPO, root)
    timing, reload_ = V.config_lists(V.REPO)
    ctxs = [c.strip() for c in a.contexts.split(",") if c.strip()] if a.contexts else None
    rec, path = V.run(a.command, V.REPO, root, ctxs, max(1, min(3, a.workers)), timing, reload_,
                      command=[sys.executable] + sys.argv, freeze=fr)
    print(json.dumps({"receipt": str(path.relative_to(V.REPO)), "sha256": V.sha256_file(path),
                      "contexts_examined": len(rec["contexts_examined"]), "contexts_passed": len(rec["contexts_passed"]),
                      "contexts_failed": rec["contexts_failed"], "n_findings": rec["n_findings"],
                      "verification_complete": rec["verification_complete"], "all_passed": rec["all_passed"],
                      "forbidden_calls_total": rec["forbidden_calls_total"]}))
    return rec["exit_status"]


if __name__ == "__main__":
    sys.exit(main())
