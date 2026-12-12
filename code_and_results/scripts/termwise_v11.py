from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_termwise_v11 import common as C


def cmd_plan(_):
    from ecg_termwise_v11 import sources as SRC
    t0 = time.perf_counter()
    plan = SRC.build_plan()
    d = C.INTAKE / "context_sources"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in plan["contexts"]:
        C.write_json(d / f"{C.slug(e['context_id'])}.json", e)
        rows.append({k: e[k] for k in ("context_id", "block", "lane", "n_train", "n_eval", "blocked")})
    summary = {"utc": C.utc(), "seconds": time.perf_counter() - t0, "v9": plan["v9"],
               "v8_closures": plan["v8_closures"], "n_contexts": len(rows),
               "n_blocked": sum(bool(r["blocked"]) for r in rows), "contexts": rows,
               "model_loads": 0, "labels_read": False}
    C.write_json(C.INTAKE / "plan.json", summary)
    print(json.dumps({k: summary[k] for k in ("n_contexts", "n_blocked", "seconds")}))
    for r in rows:
        if r["blocked"]:
            print(r["context_id"], r["blocked"])


def frozen_order():
    cfg = C.config()
    plan = C.read(C.INTAKE / "plan.json")
    ctxs = sorted(r["context_id"] for r in plan["contexts"])
    timing = list(cfg["timing_contexts"])
    rest = [c for c in ctxs if c not in timing]
    by = {s: [] for s in cfg["settings_round_robin"]}
    for c in rest:
        p = c.split("/")
        by[f"{p[0]}/{p[1]}"].append(c)
    order = []
    while any(by.values()):
        for s in cfg["settings_round_robin"]:
            if by[s]:
                order.append(by[s].pop(0))
    return timing, order


def cmd_synthetic(a):
    from ecg_termwise_v11 import synthetic
    res = synthetic.run_all(a.only.split(",") if a.only else None)
    print(json.dumps({"passed": res["passed"], "failed": res["failed"], "starts": res["synthetic_starts"]}))
    sys.exit(0 if res["failed"] == 0 else 1)


def cmd_f0(_):
    from ecg_termwise_v11 import freeze
    print(json.dumps(freeze.make_f0(), indent=1)[:1500])


def cmd_train_child(a):
    from ecg_termwise_v11 import driver
    if not (C.FREEZE / "F0.json").exists():
        sys.exit("F0 missing")
    from ecg_termwise_v11 import freeze
    freeze.require_f0()
    r = driver.run_context(a.context)
    print(json.dumps({k: r.get(k) for k in ("context_id", "status", "selected_k", "final_kind")}))


def cmd_queue(a):
    from ecg_termwise_v11 import freeze
    freeze.require_f0()
    timing, rest = frozen_order()
    ctxs = timing if a.batch == "timing" else rest if a.batch == "rest" else timing + rest
    todo = [c for c in ctxs if not (C.ctx_dir(c) / "context_result.json").exists()
            or C.read(C.ctx_dir(c) / "context_result.json")["status"] in ("INCOMPLETE_RETRYABLE",)]
    C.event("queue_start", batch=a.batch, n=len(todo), workers=a.workers)
    running = {}
    logs = C.RECEIPTS / "child_logs"
    logs.mkdir(parents=True, exist_ok=True)
    while todo or running:
        for c, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                C.event("child_exit", context=c, returncode=p.returncode)
                del running[c]
        while todo and len(running) < a.workers and C.seconds_to_cutoff() > 0:
            c = todo.pop(0)
            fh = open(logs / f"{C.slug(c)}.log", "a")
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "train-child", "--context", c],
                                 env=C.single_thread_env(), stdout=fh, stderr=subprocess.STDOUT)
            running[c] = (p, fh)
            C.event("child_start", context=c, pid=p.pid)
        if C.seconds_to_cutoff() <= 0 and todo:
            C.event("queue_cutoff", remaining=todo)
            todo = []
        time.sleep(0.5)
    C.event("queue_end", batch=a.batch)


def cmd_status(_):
    plan = C.read(C.INTAKE / "plan.json")
    st = {}
    for r in plan["contexts"]:
        p = C.ctx_dir(r["context_id"]) / "context_result.json"
        s = C.read(p)["status"] if p.exists() else "PENDING"
        st[s] = st.get(s, 0) + 1
    print(json.dumps({"counters": C.counters(), "status": st, "to_cutoff_s": round(C.seconds_to_cutoff()),
                      "utc": C.utc()}))


def cmd_f1(a):
    from ecg_termwise_v11 import freeze
    print(json.dumps(freeze.make_f1(a.verification), indent=1)[:2000])


def cmd_export(a):
    from ecg_termwise_v11 import export
    export.run(a.workers)


def cmd_export_child(a):
    from ecg_termwise_v11 import export
    export.child(a.context, a.purpose)


def cmd_seal(_):
    from ecg_termwise_v11 import seal
    print(json.dumps(seal.seal(), indent=1)[:2000])


def main():
    ap = argparse.ArgumentParser(prog="termwise_v11", description="v11 TERMWISE_NNL1_LOCAL coordinator")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("plan", help="read-only metadata/source authentication and identity planning")
    sy = sp.add_parser("synthetic", help="synthetic implementation tests (synthetic start ledger, max 100)")
    sy.add_argument("--only", default=None, help="comma-separated case names to rerun; others carried forward")
    sp.add_parser("f0", help="create freeze F0 (before any real extraction/optimization)")
    q = sp.add_parser("train", help="authorized real training queue (frozen order, <=4 child workers)")
    q.add_argument("--batch", choices=("timing", "rest", "all"), default="all")
    q.add_argument("--workers", type=int, default=4)
    c = sp.add_parser("train-child", help="internal: one context in a single-thread child")
    c.add_argument("--context", required=True)
    sp.add_parser("status", help="coverage and counters")
    f1p = sp.add_parser("f1", help="create freeze F1 (before any evaluation extraction)")
    f1p.add_argument("--verification", required=True, help="repo-relative independent training verification receipt")
    x = sp.add_parser("export", help="post-F1 evaluation extraction, export and fixed reloads")
    x.add_argument("--workers", type=int, default=4)
    xc = sp.add_parser("export-child", help="internal: one evaluation or reload bundle in a fresh process")
    xc.add_argument("--context", required=True)
    xc.add_argument("--purpose", choices=("evaluation", "reload"), required=True)
    sp.add_parser("seal", help="seal immutable generation after verification")
    a = ap.parse_args()
    {"plan": cmd_plan, "synthetic": cmd_synthetic, "f0": cmd_f0, "train": cmd_queue, "train-child": cmd_train_child,
     "status": cmd_status, "f1": cmd_f1, "export": cmd_export, "export-child": cmd_export_child,
     "seal": cmd_seal}[a.cmd](a)


if __name__ == "__main__":
    main()
