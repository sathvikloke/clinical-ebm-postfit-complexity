#!/usr/bin/env python










from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_public_selection_v8 import common as C  # noqa: E402
from ecg_public_selection_v8_diabetes_a2 import inputs as I  # noqa: E402
from ecg_public_selection_v8_diabetes_a2 import runner as RN  # noqa: E402

PY = sys.executable


def log(msg):
    (RN.ROOT / "logs").mkdir(parents=True, exist_ok=True)
    line = f"{C.utc()} {msg}"
    with open(RN.ROOT / "logs/coordinator.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def cmd_freeze(_):
    RN.check_clock()
    t = time.time()
    p = subprocess.run([PY, "-m", "pytest", "-q", "tests/test_public_selection_v8_diabetes_a2.py"], cwd=REPO,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    out = p.stdout + p.stderr
    (RN.ROOT / "freeze").mkdir(parents=True, exist_ok=True)
    (RN.ROOT / "freeze/synthetic_tests.log").write_text(out)
    rec = {"command": "pytest -q tests/test_public_selection_v8_diabetes_a2.py", "exit_code": p.returncode,
           "summary": out.strip().splitlines()[-1] if out.strip() else "", "seconds": time.time() - t,
           "log_sha256": hashlib.sha256(out.encode()).hexdigest(),
           "test_file_sha256": C.filehash(REPO / "tests/test_public_selection_v8_diabetes_a2.py")}
    log(f"synthetic tests exit={p.returncode} {rec['summary']}")
    if p.returncode != 0:
        print(out[-4000:])
        return 1
    body = RN.freeze(rec)
    log(f"implementation freeze written: {body['inventory']}")
    return 0


def _init():
    for k in RN.THREAD_ENV:
        os.environ[k] = "1"


def cmd_run(_):
    lock = RN.OwnerLock(RN.ROOT / "owner.lock").acquire({"pid": os.getpid(), "utc": C.utc()})
    try:
        fz = RN.load_freeze()
        intake = I.Intake(RN.ORIG, {"cohort": fz["intake"]["cohort_sha256"], "memberships": fz["intake"]["memberships_sha256"]})
        ctxs = intake.contexts()
        log(f"run start: {len(ctxs)} contexts, {RN.WORKERS} workers")
        results = []
        with ProcessPoolExecutor(RN.WORKERS, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
            futs = {ex.submit(RN.optimize_context, c): c for c in ctxs}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    results.append(r)
                    log(f"optimized {r['ctx']} {r['terminations']}")
                except Exception as exc:
                    log(f"FAILED {futs[f]}: {type(exc).__name__}: {exc}")
                    results.append({"ctx": futs[f], "error": f"{type(exc).__name__}: {exc}"})
        RN.jwrite(RN.ROOT / "optim/run_summary.json", {"results": results, "utc": C.utc()})
        if any("error" in r for r in results):
            log("optimization errors present; training freeze not written")
            return 2
        RN.check_clock()
        tfz = RN.training_freeze(intake)
        bad = {c: t["status"] for c, t in tfz["content"]["contexts"].items() if t["status"] != "complete"}
        log(f"training freeze sha={tfz['sha256'][:12]} non-complete contexts={bad}")
        if any(v == "reconstruction_failed" for v in bad.values()):
            log("reconstruction check failed; exports not written")
            return 3
        summ = RN.export_all(tfz)
        log(f"exports: {summ}")
        return 0
    finally:
        lock.release()


def cmd_status(_):
    R = RN.ROOT
    rec = list((R / "optim").glob("*/*.json"))
    n = sum(1 for p in rec if p.name != "context_optimization.json")
    print(json.dumps({"optimizer_receipts": n, "training_freeze": (R / "training_freeze.json").exists(),
                      "exports": len(list((R / "exports").glob("*/*.parquet"))) if (R / "exports").exists() else 0,
                      "ack": RN.ack()["ack_utc"], "deadline": RN.ack()["deadline_utc"]}, indent=1))
    return 0


def cmd_verify(a):
    args = [PY, str(REPO / "scripts/check_public_selection_v8_diabetes_a2.py")] + (["--corruption"] if a.corruption else [])
    return subprocess.run(args, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO / "src")}).returncode


def cmd_package(_):
    from ecg_public_selection_v8_diabetes_a2 import package as PK
    return PK.package()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("freeze"); sp.add_parser("run"); sp.add_parser("status"); sp.add_parser("package")
    v = sp.add_parser("verify"); v.add_argument("--corruption", action="store_true")
    a = ap.parse_args()
    return {"freeze": cmd_freeze, "run": cmd_run, "status": cmd_status, "verify": cmd_verify,
            "package": cmd_package}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
