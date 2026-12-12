from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PRIVATE = REPO / "artifacts/manuscript_strengthening/v10/termwise"
TRACKED = REPO / "docs/results/manuscript_strengthening_v10/termwise"
REGISTRY = REPO / "artifacts/two_component_calibration/v9/intake/context_registry.jsonl"
REGISTRY_SHA256 = "003793a61745d0e930564cc59d9a61e3b1bf77f34b7a519218c8ca937989df7e"
V6_ROOT = REPO / "artifacts/smart_recipe_shrinkage/v6"
V5_ROOT = REPO / "artifacts/smart_interaction_attenuation/v5"
V6_MANIFEST = V6_ROOT / "intake/source_manifest.jsonl"
V6_MANIFEST_SHA256 = "3cb97d388de3026c0f198c35e2fffbfee976aba53026b3d241ea05ddca93336f"
V8_ROOT = REPO / "artifacts/public_selection/v8"
SMART_DERIVATION = REPO / "artifacts/public_readiness/acs/SMART_Derivation_dataset.csv"
SMART_DERIVATION_SHA256 = "f0f0ee9906af1c5c70ef2195d1ff5f68f26ff7e302aad28a3251ef66efba0e91"
PROFILE_CONTEXTS = ("arrhythmia/full/r2027/f0", "ctg/full/r2027/f0", "diabetes/full/r2027/f0",
                    "smart_development/full/r2027/f0", "smart_transport/full/r2027")
CHUNK_ROWS = 2048
PROFILE_WALL_SECONDS = 300
MAX_PROFILE_STARTS = 5
MAX_SYNTHETIC_STARTS = 100
RECON_TOL = 1e-9
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class IntegrityError(RuntimeError):
    pass


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def filehash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode()


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")
    os.replace(tmp, path)


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def registry() -> list:
    if filehash(REGISTRY) != REGISTRY_SHA256:
        raise IntegrityError("v9 registry hash differs")
    return [json.loads(x) for x in REGISTRY.read_text().splitlines() if x.strip()]


def v6_manifest() -> dict:
    if filehash(V6_MANIFEST) != V6_MANIFEST_SHA256:
        raise IntegrityError("v6 source manifest hash differs")
    return {json.loads(x)["parent_id"]: json.loads(x) for x in V6_MANIFEST.read_text().splitlines() if x.strip()}


def single_thread_env() -> dict:
    env = dict(os.environ)
    for k in THREAD_VARS:
        env[k] = "1"
    return env
