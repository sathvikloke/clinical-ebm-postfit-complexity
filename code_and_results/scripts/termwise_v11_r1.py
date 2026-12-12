from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")


def cmd_diagnose(a):
    from ecg_termwise_v11_r1 import diagnose
    s, h = diagnose.run()
    print(json.dumps(s, indent=1), h)


def cmd_synthetic(a):
    from ecg_termwise_v11_r1 import synthetic
    r = synthetic.run(only=a.only.split(",") if a.only else None, run_no=a.run_no)
    print(json.dumps({k: v for k, v in r.items() if k != "cases"}, indent=1))
    for c in r["cases"]:
        print(c["case"], c["status"], c.get("error", ""))


def cmd_freeze_f0(a):
    from ecg_termwise_v11_r1 import freeze
    print(freeze.make_f0())


def cmd_freeze_f1(a):
    from ecg_termwise_v11_r1 import freeze
    print(freeze.make_f1())


def cmd_ref_child(a):
    from ecg_termwise_v11_r1 import refs
    print(json.dumps(refs.run_context(a.context), default=str))


def cmd_refs(a):
    from ecg_termwise_v11_r1 import base as B
    if not (B.FREEZE / "F0_R1.json").exists():
        raise SystemExit("F0_R1 missing")
    order = a.order.split(",") if a.order else B.config()["timing_contexts"]
    logs = B.RECEIPTS / "child_logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    todo, running = list(order), {}
    B.event("refs_start", order=order, workers=a.workers)
    while todo or running:
        for c, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                B.event("ref_child_exit", context=c, returncode=p.returncode)
                del running[c]
        while todo and len(running) < a.workers and time.time() < B.scientific_deadline():
            c = todo.pop(0)
            fh = open(logs / f"{B.slug(c)}__refs.log", "a")
            running[c] = (subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "ref-child", "--context", c],
                                           env=env, stdout=fh, stderr=subprocess.STDOUT), fh)
        if time.time() >= B.scientific_deadline() and todo:
            B.event("refs_deadline_stop", remaining=todo)
            todo = []
        time.sleep(0.5)
    B.event("refs_end")


def cmd_export(a):
    from ecg_termwise_v11_r1 import export
    export.run(a.workers)


def cmd_export_child(a):
    from ecg_termwise_v11_r1 import export
    export.child(a.context, a.purpose)


def cmd_check(a):
    from ecg_termwise_v11_r1 import check
    check.main(a.rest)


def cmd_seal(a):
    from ecg_termwise_v11_r1 import seal
    print(json.dumps(seal.seal(), indent=1))


def cmd_status(a):
    from ecg_termwise_v11_r1 import base as B
    out = {"counters": B.counters(), "synthetic_starts": B.synthetic_starts(), "refs": {}}
    for c in B.config()["timing_contexts"]:
        for s in B.config()["slots"]:
            p = B.ref_dir(c, s) / "reference.json"
            out["refs"][f"{c}::{s}"] = (B.read(p)["passes"], B.read(p).get("failure_category")) if p.exists() else None
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("diagnose").set_defaults(f=cmd_diagnose)
    p = sp.add_parser("synthetic")
    p.add_argument("--only", default="")
    p.add_argument("--run-no", type=int, default=1)
    p.set_defaults(f=cmd_synthetic)
    sp.add_parser("freeze-f0").set_defaults(f=cmd_freeze_f0)
    sp.add_parser("freeze-f1").set_defaults(f=cmd_freeze_f1)
    p = sp.add_parser("refs")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--order", default="")
    p.set_defaults(f=cmd_refs)
    p = sp.add_parser("ref-child")
    p.add_argument("--context", required=True)
    p.set_defaults(f=cmd_ref_child)
    p = sp.add_parser("export")
    p.add_argument("--workers", type=int, default=3)
    p.set_defaults(f=cmd_export)
    p = sp.add_parser("export-child")
    p.add_argument("--context", required=True)
    p.add_argument("--purpose", choices=("evaluation", "reload"), required=True)
    p.set_defaults(f=cmd_export_child)
    p = sp.add_parser("check")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(f=cmd_check)
    sp.add_parser("seal").set_defaults(f=cmd_seal)
    sp.add_parser("status").set_defaults(f=cmd_status)
    a = ap.parse_args()
    if a.workers if hasattr(a, "workers") else False:
        if a.workers > 3:
            raise SystemExit("at most 3 children plus coordinator")
    a.f(a)


if __name__ == "__main__":
    main()
