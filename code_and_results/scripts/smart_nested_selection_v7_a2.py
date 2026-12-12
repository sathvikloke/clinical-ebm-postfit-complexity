#!/usr/bin/env python




from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import calendar  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ecg_smart_attenuation_v5 import core as C5  # noqa: E402
from ecg_smart_attenuation_v5.fitting import Ledger  # noqa: E402
from ecg_smart_nested_v7 import common as C  # noqa: E402
from ecg_smart_nested_v7_a2 import work as A  # noqa: E402

ROOT = A.A2
ACK_UTC = "2026-12-03T01:23:57Z"
DEADLINE = calendar.timegm(time.strptime(ACK_UTC, "%Y-%m-%dT%H:%M:%SZ")) + 90 * 60
SOURCES = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_nested_v7_a2").glob("*.py")] +
                 ["scripts/smart_nested_selection_v7_a2.py", "tests/test_smart_nested_selection_v7_a2.py"])
REUSED = sorted([str(p.relative_to(REPO)) for p in (REPO / "src/ecg_smart_nested_v7").glob("*.py")] +
                ["src/ecg_smart_attenuation_v5/fitting.py", "src/ecg_smart_attenuation_v5/core.py",
                 "src/ecg_smart_capacity_v3/science.py", "src/ecg_smart_validation_v4/final.py",
                 "src/ecg_smart_interactions/estimators.py", "src/ecg_smart_interactions/data.py",
                 "src/ecg_smart_recipe_v6/pipeline.py", "src/ecg_smart_reciprocal/metrics.py",
                 "scripts/smart_repair_dev_v2.py"])


def log(m):
    line = f"[{C.utc()}] {m}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "logs/a2.log").open("a") as f:
        f.write(line + "\n")


def cmd_compat():
    idx = A.V7Index()
    t = time.time()
    rep = A.compatibility(C.make_intake(), idx)
    (ROOT / "intake").mkdir(parents=True, exist_ok=True)
    C.write(ROOT / "intake/bag_compatibility.json", {**rep, "seconds": time.time() - t, "utc": C.utc()})
    b = rep["blocked_identity"]
    log(f"compat identities={rep['identities']} reuse={rep['accepted_reuse']} all_compatible="
        f"{rep['accepted_reuse_all_compatible']} hard_blocks={len(rep['hard_blocks'])} blocked={b['identity']} "
        f"chosen={b['chosen']}")
    ok = rep["identities"] == 405 and rep["accepted_reuse"] == 404 and rep["accepted_reuse_all_compatible"] \
        and not rep["hard_blocks"] and b["identity"] == A.EBM_ID
    return 0 if ok else 2


def cmd_tests():
    out = ROOT / "verification"
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_smart_nested_selection_v7_a2.py"], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    n = len(list(out.glob("tests_run*.json"))) + 1
    (out / f"tests_run{n}.txt").write_text(r.stdout + r.stderr)
    C.write(out / f"tests_run{n}.json", {"exit": r.returncode, "tail": (r.stdout + r.stderr).strip().splitlines()[-1:],
                                         "sources": {p: C.filehash(REPO / p) for p in SOURCES}, "utc": C.utc()})
    log(f"tests run{n} exit={r.returncode} {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    return r.returncode


def identity():
    tests = sorted((ROOT / "verification").glob("tests_run*.json"))
    return {"spec_sha256": C.filehash(A.SPEC), "v7_F2": A.V7_F2_SHA256, "v7_index": A.V7_INDEX_SHA256,
            "sources": {p: C.filehash(REPO / p) for p in SOURCES},
            "reused_sources": {p: C.filehash(REPO / p) for p in REUSED},
            "config": C.filehash(C.CONFIG), "runtime": C5.runtime_identity(), "library_sources": C5.library_sources(),
            "bag_rule": A.BAG_RULE, "compatibility_sha256": C.filehash(ROOT / "intake/bag_compatibility.json"),
            "blocked_identity_bags": {k: C.read(ROOT / "intake/bag_compatibility.json")["blocked_identity"][k]
                                      for k in ("identity", "bag_seeds", "chosen", "amended_bags_digest")},
            "new_identities": {"ebm": [A.EBM_ID], "sigmoid": A.SIG_IDS}, "workers": 1, "threads": 1,
            "attempts_per_identity": 2, "ack_utc": ACK_UTC, "deadline_epoch": DEADLINE,
            "tests": C.read(tests[-1]) if tests else None}


def cmd_freeze():
    ident = identity()
    if not ident["tests"] or ident["tests"]["exit"] != 0 or ident["tests"]["sources"] != ident["sources"]:
        raise C.IntegrityError("freeze refused: no passing test receipt for the current sources")
    p = ROOT / "freezes/F0.json"
    if p.exists():
        log(f"A2 F0 exists {C.filehash(p)[:12]}")
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    C.write(p, {"kind": "v7_A2_F0", "identity": ident, "identity_digest": C.digest(ident), "created_utc": C.utc()})
    os.chmod(p, 0o444)
    log(f"A2 F0 sha256={C.filehash(p)}")
    return 0


def load_f0():
    p = ROOT / "freezes/F0.json"
    old = C.read(p)["identity"]
    cur = identity()
    bad = [k for k in ("spec_sha256", "sources", "reused_sources", "config", "bag_rule", "compatibility_sha256",
                       "blocked_identity_bags") if old[k] != cur[k]]
    if bad:
        raise C.IntegrityError(f"A2 identity differs from F0: {bad}")
    return C.filehash(p)


def cmd_run():
    f0 = load_f0()
    idx = A.V7Index()
    led = Ledger(ROOT, {"ebm": {A.EBM_ID}, "sigmoid": set(A.SIG_IDS)}, {"ebm": 2, "sigmoid": 10}, 2,
                 f"A2-{uuid.uuid4()}", DEADLINE)
    intake = C.make_intake()
    r1 = A.run_inner(led, intake, f0)
    log(f"inner {A.EBM_ID}: {r1}")
    r2 = A.complete_context(led, intake, f0, idx)
    log(f"context {A.CONTEXT}: {r2}")
    return 0


def cmd_export():
    v7r = C.read(A.V7_PORT / "package_receipt.json")
    out = A.combined_exports(v7r)
    C.write(ROOT / "export_receipt.json", {**out, "utc": C.utc()})
    log(f"export {out}")
    return 0


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    log(f"invoke {cmd} pid={os.getpid()}")
    rc = {"compat": cmd_compat, "tests": cmd_tests, "freeze": cmd_freeze, "run": cmd_run, "export": cmd_export}[cmd]()
    log(f"exit {cmd} rc={rc}")
    sys.exit(rc)
