from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from ecg_termwise_v11 import common as V

REPO = V.REPO
CONFIG_PATH = REPO / "configs/termwise_v11_r1.json"
ROOT = REPO / "artifacts/termwise_comparison/v11_r1"
V11 = REPO / "artifacts/termwise_comparison/v11"
PRIVATE = ROOT / "private"
RECEIPTS = ROOT / "receipts"
FREEZE = ROOT / "freeze"
SEAL = ROOT / "seal"
VERIFY = ROOT / "verify"
TRACKED = REPO / "docs/results/termwise_comparison_v11_r1"
LOCK = RECEIPTS / "coordinator.lock"
LEDGER = RECEIPTS / "attempt_ledger.jsonl"
EVENTS = RECEIPTS / "events.jsonl"
COUNTERS = RECEIPTS / "counters.json"
SYN_LEDGER = RECEIPTS / "synthetic_start_ledger.jsonl"
RECORD_VERSION = "termwise_v11_r1/1"
NAMESPACE = "V11_R1_TNC"
SLOTS = ("c0_k16", "c0_k32", "final")
IntegrityError = V.IntegrityError
BudgetError = V.BudgetError
TimeBound = V.TimeBound

filehash = V.filehash
digest = V.digest
keys_digest = V.keys_digest
float_digest = V.float_digest
read = V.read
write_json = V.write_json
write_npy = V.write_npy
load_npy = V.load_npy
utc = V.utc
parse_utc = V.parse_utc
slug = V.slug


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def scientific_deadline() -> float:
    return parse_utc(config()["clock"]["scientific_deadline_utc"])


def closure_deadline() -> float:
    return parse_utc(config()["clock"]["closure_deadline_utc"])


def v11_ctx_dir(ctx) -> Path:
    return V11 / "private" / "contexts" / slug(ctx)


def ctx_dir(ctx) -> Path:
    return PRIVATE / "contexts" / slug(ctx)


def ref_dir(ctx, slot) -> Path:
    return PRIVATE / "refs" / slug(ctx) / slot


@contextmanager
def locked():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True, default=V._default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def event(kind, **kw):
    with locked():
        _append(EVENTS, {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "kind": kind, **kw})


def _write_counters(path, c):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(json.dumps(c, sort_keys=True))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def counters() -> dict:
    with locked():
        return read(COUNTERS) if COUNTERS.exists() else {"optimizer_start": 0, "bundle_attempt": 0}


def reserve(kind, identity, attempt_dir, max_attempts=2, **kw) -> int:
    cfg = config()
    if time.time() >= scientific_deadline():
        raise TimeBound("amendment scientific deadline reached before reservation")
    with locked():
        c = read(COUNTERS) if COUNTERS.exists() else {"optimizer_start": 0, "bundle_attempt": 0}
        if c[kind] + 1 > cfg["counts"]["ceilings"][kind]:
            raise BudgetError(f"global ceiling reached for {kind}")
        attempt_dir.mkdir(parents=True, exist_ok=True)
        prev = sorted(int(p.name.split("_")[1]) for p in attempt_dir.glob("attempt_*") if p.is_dir())
        n = (prev[-1] + 1) if prev else 1
        if n > max_attempts:
            raise BudgetError(f"attempt ceiling reached for {identity}")
        (attempt_dir / f"attempt_{n}").mkdir()
        c[kind] += 1
        _write_counters(COUNTERS, c)
        _append(LEDGER, {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "action": "reserve",
                         "kind": kind, "identity": identity, "attempt": n, "global_count": c[kind], **kw})
    return n


def finish(kind, identity, attempt, status, **kw):
    with locked():
        _append(LEDGER, {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "action": "finish",
                         "kind": kind, "identity": identity, "attempt": attempt, "status": status, **kw})


def synthetic_starts() -> int:
    if not SYN_LEDGER.exists():
        return 0
    return sum(1 for x in SYN_LEDGER.read_text().splitlines() if x.strip())


def reserve_synthetic(case, method):
    with locked():
        if synthetic_starts() + 1 > config()["counts"]["max_synthetic_optimizer_starts"]:
            raise BudgetError("synthetic start ceiling reached")
        _append(SYN_LEDGER, {"utc": utc(), "pid": os.getpid(), "case": case, "method": method})


OWN_CODE = ("src/ecg_termwise_v11_r1/__init__.py", "src/ecg_termwise_v11_r1/base.py",
            "src/ecg_termwise_v11_r1/inputs.py", "src/ecg_termwise_v11_r1/tnc.py",
            "src/ecg_termwise_v11_r1/diagnose.py", "src/ecg_termwise_v11_r1/refs.py",
            "src/ecg_termwise_v11_r1/freeze.py", "src/ecg_termwise_v11_r1/export.py",
            "src/ecg_termwise_v11_r1/synthetic.py", "scripts/termwise_v11_r1.py",
            "configs/termwise_v11_r1.json", "tests/test_termwise_v11_r1_tnc.py")
CHECK_CODE = ("src/ecg_termwise_v11_r1/check.py", "tests/test_termwise_v11_r1_check.py")
CLOSURE_CODE = ("src/ecg_termwise_v11_r1/seal.py",)


def code_hashes() -> dict:
    return {p: filehash(REPO / p) for p in OWN_CODE + V.OWN_CODE + V.SHARED_CODE if (REPO / p).exists()}


def envelope(identity, kind, attempt, started, status, failure=None, f0=None, outputs=None, **kw) -> dict:
    return {"record_version": RECORD_VERSION, "namespace": NAMESPACE, "identity_id": identity, "kind": kind,
            "attempt": attempt, "started_utc": started, "finished_utc": utc(), "status": status,
            "failure_category": failure, "f0_r1_sha256": f0, "code_sha256": digest(code_hashes()),
            "config_sha256": filehash(CONFIG_PATH), "outputs": outputs or {}, **kw}
