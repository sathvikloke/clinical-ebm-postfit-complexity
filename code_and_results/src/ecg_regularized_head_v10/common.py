from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/regularized_head_v10.json"
CONFIG_SHA256 = "fcc93e389aaa9092dcb91556775a1283a1c6b3557f34779b403cc1f3cf8c4644"
BUNDLE = REPO / "docs/CLAUDE_REGULARIZED_HEAD_V10_MASTER_BUNDLE_2026-12-06.md"
BUNDLE_SHA256 = "389824759e84e8d9a675c5abf7ffbca04b3a89e79250af88f44bd2f628349ae9"
MANIFEST = REPO / "docs/V10_HANDOFF_MANIFEST_2026-12-06.json"
MANIFEST_SHA256 = "71ed5bebb47fb4defae68405647f9f1d2fdd02d07e94ad236ef813ebe38d52ff"
ASSIGNMENT = "regularized_head_v10_2026_12_06"
ROOT = REPO / "artifacts/regularized_head/v10"
TRACKED = REPO / "docs/results/regularized_head_v10"

LAMBDAS = (0.0, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
LAMBDA_TAG = {lam: f"L{i}" for i, lam in enumerate(LAMBDAS)}
BLOCK_ORDER = ["smart_transport", "ctg", "arrhythmia", "diabetes", "smart_development"]
MAX_ATTEMPTS = 2
PROFILE = "RIDGE_MI_NESTED"
PREDICTION_COLUMNS = ["row_key", "logit", "probability", "policy_positive"]
TIE_ATOL = 1e-12
BCE_EPS = 1e-15


class IntegrityError(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_default).encode()


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def filehash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def float_digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def keys_digest(keys) -> str:
    return digest([str(k) for k in keys])


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=1, allow_nan=False, default=_default) + "\n")
    os.replace(tmp, path)
    return filehash(path)


def write_new(path, obj):
    if Path(path).exists():
        raise IntegrityError(f"refusing to overwrite immutable record {path}")
    return write(path, obj)


def write_parquet(df: pd.DataFrame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return filehash(path)


def write_csv(df: pd.DataFrame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return filehash(path)


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, sort_keys=True, allow_nan=False, default=_default)
    with open(path, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def load_config(path=CONFIG) -> dict:
    if filehash(path) != CONFIG_SHA256:
        raise IntegrityError("v10 configuration bytes differ from the handoff hash")
    if filehash(BUNDLE) != BUNDLE_SHA256 or filehash(MANIFEST) != MANIFEST_SHA256:
        raise IntegrityError("v10 bundle or manifest differs from the handoff hash")
    cfg = read(path)
    man = read(MANIFEST)
    for p, rec in man["files"].items():
        if filehash(REPO / p) != rec["sha256"]:
            raise IntegrityError(f"handoff document changed: {p}")
    if cfg["assignment"] != ASSIGNMENT or tuple(float(x) for x in cfg["penalties"]) != LAMBDAS:
        raise IntegrityError("v10 configuration identity or penalty grid differs from the implementation")
    s = cfg["solver"]
    if (s["gradient_inf_sum_max"], s["newton_decrement_squared_mean_max"], s["max_accepted_iterations"],
            s["max_backtracking_trials"], s["armijo_c1"], s["step_factor"], s["roundoff_eps_multiplier"],
            s["rank_relative_threshold_lambda_zero"], s["intercept_objective_mean_slack"],
            s["raw_standardized_logit_atol"], s["raw_standardized_logit_rtol"], s["jitter"], s["pseudoinverse"]) != \
            (1e-8, 1e-12, 100, 32, 1e-4, 0.5, 16, 1e-12, 1e-10, 1e-10, 1e-12, False, False):
        raise IntegrityError("solver constants in the configuration differ from the implementation")
    sel = cfg["selection"]
    if (sel["folds"], sel["tie_atol"], sel["tie_choice"]) != (3, TIE_ATOL, "largest lambda"):
        raise IntegrityError("selection constants differ from the implementation")
    lim = cfg["limits"]
    if (lim["contexts"], lim["inner_fit_identities"], lim["final_fit_identities_max"],
            lim["attempts_per_identity_max"], lim["scientific_attempts_max"]) != (183, 4392, 183, 2, 9150):
        raise IntegrityError("matrix size differs")
    for p, h in cfg["source_sha256"].items():
        if filehash(REPO / p) != h:
            raise IntegrityError(f"configured source anchor changed: {p}")
    return cfg


def thread_env():
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                            "VECLIB_MAXIMUM_THREADS")}


def versions() -> dict:
    import platform

    import pyarrow
    import scipy
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__}
