from __future__ import annotations

import calendar
import datetime
import fcntl
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "configs/termwise_v11.json"
ROOT = REPO / "artifacts/termwise_comparison/v11"
INTAKE = ROOT / "intake"
PRIVATE = ROOT / "private"
RECEIPTS = ROOT / "receipts"
FREEZE = ROOT / "freeze"
SEAL = ROOT / "seal"
TRACKED = REPO / "docs/results/termwise_comparison_v11"
LOCK = RECEIPTS / "coordinator.lock"
LEDGER = RECEIPTS / "attempt_ledger.jsonl"
EVENTS = RECEIPTS / "events.jsonl"
COUNTERS = RECEIPTS / "counters.json"
SYN_LEDGER = RECEIPTS / "synthetic_start_ledger.jsonl"
RECORD_VERSION = "termwise_v11/1"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class IntegrityError(RuntimeError):
    pass


class BudgetError(RuntimeError):
    pass


class TimeBound(RuntimeError):
    pass


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(s: str) -> float:
    return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))


def seconds_to_cutoff() -> float:
    return parse_utc(config()["clock"]["scientific_cutoff_utc"]) - time.time()


def seconds_to_deadline() -> float:
    return parse_utc(config()["clock"]["hard_deadline_utc"]) - time.time()


def filehash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default, allow_nan=False).encode()


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def keys_digest(keys) -> str:
    return digest([str(k) for k in keys])


def float_digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise IntegrityError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_default, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if exclusive:
        os.link(tmp, path)
        os.unlink(tmp)
    else:
        os.replace(tmp, path)
    return filehash(path)


def write_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise IntegrityError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npy")
    np.save(tmp, arr, allow_pickle=False)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.link(tmp, path)
    os.unlink(tmp)
    return filehash(path)


def load_npy(path, expected_sha=None):
    if expected_sha is not None and filehash(path) != expected_sha:
        raise IntegrityError(f"hash mismatch {path}")
    return np.load(path, allow_pickle=False)


def rel(p) -> str:
    q = Path(p).resolve()
    return str(q.relative_to(REPO)) if q.is_relative_to(REPO) else str(q)


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def ctx_dir(ctx: str) -> Path:
    return PRIVATE / "contexts" / slug(ctx)


def runtime() -> dict:
    import sys

    import interpret
    import joblib
    import pandas as pd
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "interpret": interpret.__version__,
            "joblib": joblib.__version__, "executable": sys.executable}


def single_thread_env() -> dict:
    env = dict(os.environ)
    for k in THREAD_VARS:
        env[k] = "1"
    env["PYTHONPATH"] = str(REPO / "src")
    return env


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
        f.write(json.dumps(rec, sort_keys=True, default=_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def event(kind, **kw):
    rec = {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "kind": kind, **kw}
    with locked():
        _append(EVENTS, rec)


CEILINGS = {"optimizer_start": "max_real_and_reference_optimizer_starts", "bundle_attempt": "max_bundle_attempts"}


def _counters():
    return read(COUNTERS) if COUNTERS.exists() else {"optimizer_start": 0, "bundle_attempt": 0}


def counters() -> dict:
    with locked():
        return _counters()


def reserve(kind: str, identity: str, attempt_dir: Path, max_attempts: int = 2, **kw) -> int:
    cfg = config()
    if seconds_to_cutoff() <= 0:
        raise TimeBound("scientific cutoff reached before reservation")
    with locked():
        c = _counters()
        if c[kind] + 1 > cfg["counts"][CEILINGS[kind]]:
            raise BudgetError(f"global ceiling reached for {kind}")
        attempt_dir.mkdir(parents=True, exist_ok=True)
        prev = sorted(int(p.name.split("_")[1]) for p in attempt_dir.glob("attempt_*") if p.is_dir())
        n = (prev[-1] + 1) if prev else 1
        if n > max_attempts:
            raise BudgetError(f"attempt ceiling reached for {identity}")
        (attempt_dir / f"attempt_{n}").mkdir()
        c[kind] += 1
        tmp = COUNTERS.with_name("counters.json.tmp")
        with open(tmp, "w") as fh:
            fh.write(json.dumps(c, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, COUNTERS)
        _append(LEDGER, {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "action": "reserve",
                         "kind": kind, "identity": identity, "attempt": n, "global_count": c[kind], **kw})
    return n


def finish(kind: str, identity: str, attempt: int, status: str, **kw):
    with locked():
        _append(LEDGER, {"utc": utc(), "mono": time.monotonic(), "pid": os.getpid(), "action": "finish",
                         "kind": kind, "identity": identity, "attempt": attempt, "status": status, **kw})


def envelope(identity, kind, attempt, started, status, failure=None, f0=None, outputs=None, counters_=None,
             bindings=None, **kw) -> dict:
    return {"record_version": RECORD_VERSION, "run_id": "termwise_v11", "identity_id": identity, "kind": kind,
            "attempt": attempt, "started_utc": started, "finished_utc": utc(), "status": status,
            "failure_category": failure, "f0_sha256": f0, "code_sha256": code_digest(),
            "config_sha256": filehash(CONFIG_PATH), "source_bindings": bindings or {}, "outputs": outputs or {},
            "counters": counters_ or {}, **kw}


OWN_CODE = ("src/ecg_termwise_v11/__init__.py", "src/ecg_termwise_v11/common.py", "src/ecg_termwise_v11/sources.py",
            "src/ecg_termwise_v11/extract.py", "src/ecg_termwise_v11/objective.py", "src/ecg_termwise_v11/fit.py",
            "src/ecg_termwise_v11/select.py", "src/ecg_termwise_v11/driver.py", "src/ecg_termwise_v11/export.py",
            "src/ecg_termwise_v11/synthetic.py", "src/ecg_termwise_v11/freeze.py",
            "scripts/termwise_v11.py")
SHARED_CODE = ("src/ecg_v10_termwise/__init__.py", "src/ecg_v10_termwise/common.py",
               "src/ecg_v10_termwise/inventory.py", "src/ecg_v10_termwise/extract.py",
               "src/ecg_public_selection_v8/data.py", "src/ecg_public_selection_v8/common.py",
               "src/ecg_smart_reciprocal/data.py", "src/ecg_smart_reciprocal/common.py",
               "src/ecg_smart_validation_v4/external.py")
CLOSURE_CODE = ("src/ecg_termwise_v11/seal.py", "tests/test_termwise_v11_synthetic.py")


def code_hashes() -> dict:
    return {p: filehash(REPO / p) for p in OWN_CODE + SHARED_CODE if (REPO / p).exists()}


_CODE_DIGEST = None


def code_digest() -> str:
    global _CODE_DIGEST
    if _CODE_DIGEST is None:
        _CODE_DIGEST = digest(code_hashes())
    return _CODE_DIGEST
