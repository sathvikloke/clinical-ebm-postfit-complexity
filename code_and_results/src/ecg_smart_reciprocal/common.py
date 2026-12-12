
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STUDY_ID = "smart_reciprocal_v1"
SEED_MODULUS = 2**31 - 1



SCIENTIFIC_MODULES = ("common.py", "data.py", "features.py", "models.py", "metrics.py", "splits.py", "cell.py")
ALL_MODULES = SCIENTIFIC_MODULES + ("__init__.py", "aggregate.py", "coordinator.py", "final.py", "verify.py",
                                    "cli.py", "protect.py")
WRAPPER = REPO / "scripts" / "smart_reciprocal.py"


class SmartError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _json_default(obj):
    try:
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False)


def digest_json(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode())


def derive_seed(*parts) -> int:

    text = "|".join([STUDY_ID] + [str(p) for p in parts])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % SEED_MODULUS


def _atomic_write(path, writer, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, mode) as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path, obj) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, default=_json_default, allow_nan=False) + "\n"
    _atomic_write(path, lambda fh: fh.write(text))


def write_text(path, text: str) -> None:
    _atomic_write(path, lambda fh: fh.write(text))


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def write_parquet(path, frame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        frame.to_parquet(tmp, index=False)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_csv(path, frame) -> None:

    text = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    write_text(path, text)


def write_joblib(path, obj) -> str:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump(obj, tmp, compress=3)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return sha256_file(path)


def append_jsonl(path, record) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=_json_default) + "\n"
    with open(path, "a") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def module_digests(names=ALL_MODULES) -> dict:
    base = Path(__file__).resolve().parent
    return {name: sha256_file(base / name) for name in names if (base / name).exists()}


def scientific_source_digest() -> str:
    return digest_json(module_digests(SCIENTIFIC_MODULES))


def full_source_identity() -> dict:
    digests = {f"src/ecg_smart_reciprocal/{k}": v for k, v in module_digests().items()}
    if WRAPPER.exists():
        digests[rel(WRAPPER)] = sha256_file(WRAPPER)
    return {"files": digests, "digest": digest_json(digests), "scientific_digest": scientific_source_digest()}


def runtime_versions() -> dict:
    import joblib
    import numpy
    import pandas
    import pyarrow
    import scipy
    import sklearn
    import threadpoolctl
    return {
        "python": sys.version.split()[0], "implementation": platform.python_implementation(),
        "platform": platform.platform(), "machine": platform.machine(),
        "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__, "pyarrow": pyarrow.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }


def thread_environment() -> dict:
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS")
    return {k: os.environ.get(k) for k in keys}


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
