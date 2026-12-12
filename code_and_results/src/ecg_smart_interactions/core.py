
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

from ecg_smart_reciprocal.common import (append_jsonl, digest_json, now, read_json, sha256_file, write_csv,
                                         write_joblib, write_json, write_parquet, write_text)

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "configs" / "smart_interactions_v1.json"
ANALYSIS_PATH = REPO / "configs" / "smart_interactions_analysis_v1.json"
MASTER_PATH = REPO / "docs" / "superpowers" / "plans" / "2026-11-26-claude-sparse-interaction-campaign.md"
MASTER_SHA256 = "b151bfc2b8ace449cc0d70e885220e5a2bfcfc04f9594795566a6811506f2e8b"
CAMPAIGN_ID = "smart_interactions_v1"
ROOT = REPO / "artifacts" / "smart_interactions" / "v1"
SCIENTIFIC_MODULES = ("core", "data", "selectors", "screening", "estimators", "cells")
SEED_SCHEMA = "sha256(canonical json {campaign_id, purpose, repeat, rows, subsample_index})[:8 hex] -> int"

PURPOSES = ("full_reference", "subsample_selection", "subsample_reference", "final_learner", "half_assignment",
            "half_calibration", "final_inner_assignment", "final_calibration_assignment")

ARMS = {
    "C_EBM0": {"family": "ebm", "input": "compact", "selector": "none", "k": 0},
    "C_FAST5": {"family": "ebm", "input": "compact", "selector": "fast", "k": 5},
    "C_FAST10": {"family": "ebm", "input": "compact", "selector": "fast", "k": 10},
    "C_FAST20": {"family": "ebm", "input": "compact", "selector": "fast", "k": 20},
    "C_FREQ5": {"family": "ebm", "input": "compact", "selector": "freq", "k": 5},
    "C_FREQ10": {"family": "ebm", "input": "compact", "selector": "freq", "k": 10},
    "C_FREQ20": {"family": "ebm", "input": "compact", "selector": "freq", "k": 20},
    "C_MEAN10": {"family": "ebm", "input": "compact", "selector": "mean", "k": 10},
    "C_RAND10_A": {"family": "ebm", "input": "compact", "selector": "random", "k": 10, "random_seed": 1101},
    "C_RAND10_B": {"family": "ebm", "input": "compact", "selector": "random", "k": 10, "random_seed": 1102},
    "C_RAND10_C": {"family": "ebm", "input": "compact", "selector": "random", "k": 10, "random_seed": 1103},
    "C_HGB_NATIVE": {"family": "hgb", "input": "compact", "selector": "none", "k": 0},
    "F_HGB_NATIVE": {"family": "hgb", "input": "full", "selector": "none", "k": 0},
}
SUPERVISED_SELECTORS = ("fast", "freq", "mean")


def load_config() -> dict:
    cfg = read_json(CONFIG_PATH)
    if cfg.get("study_id") != CAMPAIGN_ID:
        raise ValueError("unexpected study id")
    for a in cfg["primary_arms"] + cfg["curve_arms"]:
        if a not in ARMS:
            raise ValueError(f"arm {a} not in registry")
    m = cfg["matrix"]
    n = (len(cfg["primary_arms"]) * 15, len(cfg["curve_arms"]) * 15, len(cfg["half_sample_arms"]) * 2 * 15,
         len(cfg["adequacy_arms"]) * 3)
    if n != (m["primary_outer_cells"], m["complexity_curve_outer_cells"], m["half_sample_cells"],
             m["adequacy_cells"]) or sum(n) != m["total_development_cells"]:
        raise ValueError(f"matrix mismatch {n}")
    return cfg


def derive_seed(repeat, rows, purpose: str, subsample_index: int = 0) -> int:

    if purpose not in PURPOSES:
        raise ValueError(f"unknown seed purpose {purpose}")
    payload = {"campaign_id": CAMPAIGN_ID, "purpose": purpose, "repeat": int(repeat),
               "rows": sorted(int(r) for r in rows), "subsample_index": int(subsample_index)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def array_digest(values) -> str:
    import numpy as np
    a = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def module_digests() -> dict:
    base = Path(__file__).resolve().parent
    return {p.name: sha256_file(p) for p in sorted(base.glob("*.py"))}


def scientific_code_digest() -> str:
    base = Path(__file__).resolve().parent
    return digest_json({m: sha256_file(base / f"{m}.py") for m in SCIENTIFIC_MODULES if (base / f"{m}.py").exists()})


def runtime_identity() -> dict:
    import interpret
    import numpy
    import pandas
    import scipy
    import sklearn
    import sklearn.calibration as skcal
    import joblib
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
            "sklearn": sklearn.__version__, "interpret": interpret.__version__, "joblib": joblib.__version__,
            "interpret_location": str(Path(interpret.__file__).parent),
            "sklearn_calibration_py_sha256": sha256_file(skcal.__file__),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                         "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}


def runtime_key(rt: dict) -> str:
    return digest_json({k: rt[k] for k in ("python", "numpy", "scipy", "pandas", "sklearn", "interpret", "joblib",
                                           "sklearn_calibration_py_sha256", "machine")})


__all__ = ["REPO", "ROOT", "CONFIG_PATH", "ANALYSIS_PATH", "ARMS", "load_config", "derive_seed", "array_digest",
           "runtime_identity", "runtime_key", "module_digests", "scientific_code_digest", "write_json", "read_json",
           "write_parquet", "write_csv", "write_joblib", "write_text", "append_jsonl", "sha256_file", "digest_json",
           "now"]
