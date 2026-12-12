from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/two_component_calibration_v9.json"
CONFIG_SHA256 = "d00acd1d02f0454f6b9707ffc54ed9c9052e24c9b10411419bee4e3b651f5bd3"
MASTER_SHA256 = "44adc6a9298958822b06b3295ea2622f6d158f8bf4676e29cda660c3494def7a"
APPENDIX_SHA256 = "ca6f98e566c5a929dd925fc1fe40f2a6a4ee922849d767c523335298a43af371"
ASSIGNMENT = "two_component_calibration_v9_2026_12_05"
ROOT = REPO / "artifacts/two_component_calibration/v9"
TRACKED = REPO / "docs/results/two_component_calibration_v9"

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TAG = {0.0: "A000", 0.25: "A025", 0.5: "A050", 0.75: "A075", 1.0: "A100"}
PROFILES = [("FREE_MI", "free", None)] + [(f"EXACT_{ALPHA_TAG[a]}", "exact", a) for a in ALPHAS] + \
           [(f"CLIPPED_{ALPHA_TAG[a]}", "clipped", a) for a in ALPHAS]
PROFILE_NAMES = [p[0] for p in PROFILES]
PROFILE_OF = {p[0]: {"family": p[1], "alpha": p[2]} for p in PROFILES}
BLOCK_ORDER = ["smart_transport", "ctg", "arrhythmia", "diabetes", "smart_development"]
MAX_ATTEMPTS = 2
PREDICTION_COLUMNS = ["row_key", "logit", "probability", "policy_positive"]


class IntegrityError(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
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


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, sort_keys=True, allow_nan=False, default=_default)
    with open(path, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def load_config(path=CONFIG, master=None, appendix=None) -> dict:
    if filehash(path) != CONFIG_SHA256:
        raise IntegrityError("v9 configuration bytes differ from the handoff hash")
    cfg = read(path)
    if filehash(REPO / cfg["master"]) != MASTER_SHA256 or filehash(REPO / cfg["appendix"]) != APPENDIX_SHA256:
        raise IntegrityError("v9 master or appendix bytes differ from the handoff hash")
    if cfg["assignment"] != ASSIGNMENT or [p["name"] for p in cfg["profiles"]] != PROFILE_NAMES:
        raise IntegrityError("v9 configuration identity or profile list differs from the implementation")
    for p in cfg["profiles"]:
        if p["family"] != PROFILE_OF[p["name"]]["family"] or (
                p["alpha"] is not None and float(p["alpha"]) != PROFILE_OF[p["name"]]["alpha"]):
            raise IntegrityError(f"profile definition differs: {p['name']}")
    s = cfg["solver"]
    if (s["gradient_inf_sum_max"], s["newton_decrement_squared_mean_max"], s["max_accepted_iterations"],
            s["max_backtracking_trials"], s["armijo_c1"], s["step_factor"], s["roundoff_eps_multiplier"],
            s["rank_relative_threshold"], s["objective_nesting_mean_slack"], s["raw_standardized_logit_atol"],
            s["raw_standardized_logit_rtol"]) != (1e-8, 1e-12, 100, 32, 1e-4, 0.5, 16, 1e-12, 1e-10, 1e-10, 1e-12):
        raise IntegrityError("solver constants in the configuration differ from the implementation")
    if cfg["limits"]["calibration_identities"] != 2013 or cfg["limits"]["contexts"] != 183:
        raise IntegrityError("matrix size differs")
    return cfg


def thread_env():
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                            "VECLIB_MAXIMUM_THREADS")}


def versions() -> dict:
    import platform

    import joblib
    import pyarrow
    import scipy
    import sklearn
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "joblib": joblib.__version__,
           "sklearn": sklearn.__version__}
    try:
        import interpret
        out["interpret"] = interpret.__version__
    except Exception as exc:
        out["interpret"] = f"unavailable: {type(exc).__name__}"
    return out
