



from __future__ import annotations

import calendar
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/public_selection_v8.json"
CONFIG_SHA256 = "a175067b5ae9497e2ad3dbb7a8edc075785d2802fe73cea17c1b7c4e6b813edd"
MASTER = REPO / "docs/superpowers/plans/2026-12-02-claude-public-selection-transport-replication-v8.md"
MASTER_SHA256 = "1eebf2d20849ddb930745297cc21ddb6a89a8790028eb32e13af9e8dcacba711"
ROOT = REPO / "artifacts/public_selection/v8"
TRACKED = REPO / "docs/results/public_selection_v8"
STUDY = "public_selection_v8"
ACK_UTC = "2026-12-03T02:41:50Z"
ACK_EPOCH = calendar.timegm(time.strptime(ACK_UTC, "%Y-%m-%dT%H:%M:%SZ"))
DEADLINE_EPOCH = ACK_EPOCH + 9 * 3600
FIT_CUTOFF_EPOCH = DEADLINE_EPOCH - 30 * 60

PUBLIC = ("ctg", "diabetes", "arrhythmia")
LANES = ("smart_transport", "ctg", "diabetes", "arrhythmia")
REPEATS = (2027, 2028, 2029)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROFILE_KEYS = ("alpha_0p0", "alpha_0p25", "alpha_0p5", "alpha_0p75", "alpha_1p0")
KEY_OF_ALPHA = dict(zip(ALPHAS, PROFILE_KEYS))
ALPHA_OF = dict(zip(PROFILE_KEYS, ALPHAS))
GRIDS = ("RAW_BCE", "LEGACY_CAL", "NEST_CAL")
SELECTORS = ("RAW_BCE_MIN", "LEGACY_CAL_MIN", "LEGACY_CAL_ABS1SE", "LEGACY_CAL_PAIRED", "NEST_CAL_MIN",
             "NEST_CAL_PAIRED")
SELECTOR_GRID = {"RAW_BCE_MIN": "RAW_BCE", "LEGACY_CAL_MIN": "LEGACY_CAL", "LEGACY_CAL_ABS1SE": "LEGACY_CAL",
                 "LEGACY_CAL_PAIRED": "LEGACY_CAL", "NEST_CAL_MIN": "NEST_CAL", "NEST_CAL_PAIRED": "NEST_CAL"}
SELECTOR_RULE = {"RAW_BCE_MIN": "minimum", "LEGACY_CAL_MIN": "minimum", "LEGACY_CAL_ABS1SE": "absolute_1se",
                 "LEGACY_CAL_PAIRED": "paired_allowance", "NEST_CAL_MIN": "minimum",
                 "NEST_CAL_PAIRED": "paired_allowance"}
PUBLIC_ARMS = SELECTORS + ("GLOBAL", "ADD_FIXED", "HGB4", "HGB4_BCE")
SMART_ARMS = SELECTORS + ("GLOBAL", "ADD_F", "HGB4_F")
HGB_GRID = ({"max_leaf_nodes": 7, "l2_regularization": 1.0}, {"max_leaf_nodes": 7, "l2_regularization": 10.0},
            {"max_leaf_nodes": 15, "l2_regularization": 1.0}, {"max_leaf_nodes": 15, "l2_regularization": 10.0})
SEED_PURPOSES = ("outer", "half", "hgb_tuning", "calibration", "nested", "ebm_learner", "ebm_bag", "hgb_learner")
CLIP = 1e-15
TIE = 1e-12
TOL = {"component_score_reconstruction_atol": 1e-9, "alpha1_probability_atol": 1e-12,
       "calibrator_application_atol": 1e-12, "sigmoid_gradient_infinity_norm_max": 1e-5,
       "training_grid_loss_recomputation_atol": 1e-14}
MAX_WORKERS = 4
MAX_ATTEMPTS = 2
CAPS = {"ebm": 4668, "hgb": 5400, "sigmoid": 10470}


class IntegrityError(RuntimeError):
    pass


class BlockedIdentity(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serializable: {type(x)}")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
                      default=_default).encode("utf-8")


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def filehash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj, mode=None):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_default, allow_nan=True) + "\n")
    os.replace(tmp, path)
    if mode is not None:
        os.chmod(path, mode)
    return path


def atomic_parquet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def rel(p) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def load_config() -> dict:
    if filehash(CONFIG) != CONFIG_SHA256:
        raise IntegrityError("v8 configuration bytes differ from the handoff hash")
    if filehash(MASTER) != MASTER_SHA256:
        raise IntegrityError("v8 master bytes differ from the handoff hash")
    cfg = read(CONFIG)
    if cfg["study_id"] != STUDY or tuple(cfg["alphas"]) != ALPHAS or cfg["operations"]["max_workers"] != 4:
        raise IntegrityError("unexpected v8 configuration identity")
    if [dict(g) for g in cfg["hgb"]["grid_order"]] != [dict(g) for g in HGB_GRID]:
        raise IntegrityError("HGB grid differs from implementation constant")
    if cfg["arms"]["public"] != list(PUBLIC_ARMS) or cfg["arms"]["smart_transport"] != list(SMART_ARMS):
        raise IntegrityError("arm lists differ from implementation constants")
    return cfg



def seed_payload(dataset, source_sha256, repeat, purpose, slot, row_keys) -> dict:
    if purpose not in SEED_PURPOSES:
        raise ValueError(f"unknown v8 seed purpose {purpose!r}")
    return {"study": STUDY, "dataset": str(dataset), "source_sha256": str(source_sha256), "repeat": int(repeat),
            "purpose": purpose, "slot": int(slot), "row_keys": sorted(str(k) for k in row_keys)}


def public_seed(dataset, source_sha256, repeat, purpose, slot, row_keys) -> tuple[int, str]:

    b = canonical(seed_payload(dataset, source_sha256, repeat, purpose, slot, row_keys))
    h = hashlib.sha256(b)
    return int.from_bytes(h.digest()[:8], "big") % 2147483646 + 1, h.hexdigest()



def typed_token(v, kind: str):


    if kind == "continuous":
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ["m"]
        f = float(v)
        if math.isinf(f):
            raise IntegrityError("infinite continuous value")
        if f == 0.0:
            f = 0.0
        return ["n", f.hex()]
    if kind == "nominal":
        if v is None:
            return ["m"]
        if not isinstance(v, str):
            raise IntegrityError(f"nominal value must be str or None, got {type(v).__name__}")
        return ["s", len(v.encode("utf-8")), v]
    raise ValueError(kind)


def row_digest(values, kinds, schema_id: str) -> str:
    return digest({"schema": schema_id, "v": [typed_token(v, k) for v, k in zip(values, kinds)]})


def ids_digest(a) -> str:

    a = np.asarray(a)
    if a.dtype.kind in "iu":
        return digest({"int": [int(x) for x in a]})
    if a.dtype.kind in "OU":
        return digest({"str": [str(x) for x in a]})
    raise IntegrityError(f"ids_digest unsupported dtype {a.dtype}")


def float_digest(a) -> str:

    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a[np.isnan(a)] = np.float64("nan")
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def matrix_digest(X, nominal_mask, features, encoder_digest) -> str:
    return digest({"matrix": float_digest(X), "nominal_mask": [bool(b) for b in nominal_mask],
                   "features": list(features), "encoder": encoder_digest})


def maxrss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def time_left() -> float:
    return FIT_CUTOFF_EPOCH - time.time()
