



from __future__ import annotations

import os
import time
from pathlib import Path

from ecg_smart_attenuation_v5 import core as C5
from ecg_smart_interactions.core import REPO, array_digest

CONFIG = REPO / "configs/smart_nested_selection_v7.json"
CONFIG_SHA256 = "a4029ddf697054703c0b035929b98b8652139e51cd3eb4f222c3f37005339f4a"
MASTER = REPO / "docs/superpowers/plans/2026-12-02-claude-smart-nested-selection-v7.md"
MASTER_SHA256 = "b07534633ece261764640eb3ea390f120879ce6e46325f75be2adce93c96cee9"
ROOT = REPO / "artifacts/smart_nested_selection/v7"
TRACKED = REPO / "docs/results/smart_nested_selection_v7"
V6_ROOT = REPO / "artifacts/smart_recipe_shrinkage/v6"
V5_ROOT = REPO / "artifacts/smart_interaction_attenuation/v5"
V6_F2_SHA256 = "37ae657661dafefd4e25aa90c4994612dc77e5db55f8f844b21d779df40f1469"
V6_CONFIG_SHA256 = "571784e17b68e5de3de19e459be9ca9d99a27de59a00c47e331c5d35c8cc3a70"
V6_MASTER_SHA256 = "55cdc1ee1ae3e851fd56e16b9487d58f77fc8fdacb8659012b4ef1be7c69ffb9"
GROUPS_SHA256 = "415e51ec9362dbcae7227ad4c6415428c1eaa5927db18bd4bd094e700ce1fd74"
SPLITS_SHA256 = "6956f2c5fea1ac878f682a6d3858576c6eeea9bfb08049176842e30f3ea39edc"

FIXED_RECIPE = {"kind": "ebm", "k": 50, "bins": 16, "max_bins": 128, "reg_lambda": 1.0}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROFILE_KEYS = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
ALPHA_OF = dict(zip(PROFILE_KEYS, ALPHAS))
KEY_OF_ALPHA = dict(zip(ALPHAS, PROFILE_KEYS))
GRIDS = ("RAW_BCE", "LEGACY_CAL", "NEST_CAL")
SELECTORS = ("RAW_BCE_MIN", "LEGACY_CAL_MIN", "LEGACY_CAL_ABS1SE", "LEGACY_CAL_PAIRED", "NEST_CAL_MIN",
             "NEST_CAL_PAIRED")
NEW_SELECTORS = ("RAW_BCE_MIN", "LEGACY_CAL_PAIRED", "NEST_CAL_MIN", "NEST_CAL_PAIRED")
REUSED_SELECTORS = {"LEGACY_CAL_MIN": "RAW_ADAPT", "LEGACY_CAL_ABS1SE": "RAW_1SE_BASELINE"}
SELECTOR_GRID = {"RAW_BCE_MIN": "RAW_BCE", "LEGACY_CAL_MIN": "LEGACY_CAL", "LEGACY_CAL_ABS1SE": "LEGACY_CAL",
                 "LEGACY_CAL_PAIRED": "LEGACY_CAL", "NEST_CAL_MIN": "NEST_CAL", "NEST_CAL_PAIRED": "NEST_CAL"}
ARMS = SELECTORS + ("GLOBAL", "ADD_F", "HGB4_F")
CONTROL_ARMS = ("ADD_F", "HGB4_F")
SPLIT_SEED_PURPOSE = "final_calibration_assignment"
MODEL_SEED_SCHEME = "v2 seed(repeat, sorted fit rows, 'learner'); grouped_bags purpose 'bag' 0-3; salt smart_repair_dev_v2"
CLIP = 1e-15
TIE = 1e-12
TOL = {"score_reconstruction_abs": 1e-9, "alpha_one_probability_abs": 1e-12}
EXPECTED = {"contexts": 45, "full": 15, "half": 30, "ebm": 405, "sigmoid": 675, "loss_entries": 2025,
            "selector_records": 270, "new_selector_records": 180, "reused_selector_records": 90, "profiles": 225,
            "arm_cells": 405, "arm_view_cells": 810, "profile_view_cells": 450, "control_cells": 90}

digest = C5.digest
filehash = C5.filehash
read = C5.read
write = C5.write
IntegrityError = C5.IntegrityError
BlockedIdentity = C5.BlockedIdentity
utc = C5.utc
S3 = C5.S3


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def load_config() -> dict:
    if filehash(CONFIG) != CONFIG_SHA256:
        raise IntegrityError("v7 configuration bytes differ from the handoff hash")
    if filehash(MASTER) != MASTER_SHA256:
        raise IntegrityError("v7 master bytes differ from the handoff hash")
    cfg = read(CONFIG)
    if cfg["study_id"] != "smart_nested_selection_v7" or cfg["data"]["external_scoring"] is not False:
        raise IntegrityError("unexpected v7 configuration identity")
    if tuple(cfg["alphas"]) != ALPHAS or cfg["operations"]["max_workers"] != 4:
        raise IntegrityError("v7 configuration grid/operations differ from the implementation constants")
    return cfg


def intake_adapter(cfg: dict) -> dict:

    d = cfg["data"]
    return {"data": {"derivation": d["derivation"], "derivation_sha256": d["sha256"],
                     "feature_manifest": d["feature_manifest"],
                     "feature_manifest_sha256": d["feature_manifest_sha256"], "rows": d["rows"],
                     "events": d["events"], "features": 74}}


def make_intake(cfg=None):
    cfg = cfg or load_config()
    return C5.DevIntake(intake_adapter(cfg))


def thread_env() -> dict:
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                            "VECLIB_MAXIMUM_THREADS")}


def ebm_key(pid: str, j: int, k: int) -> str:
    return f"{pid}/nest/c{j}/w{k}"


def sigmoid_key(pid: str, j: int, pk: str) -> str:
    return f"{pid}/nest/c{j}/{pk}"


def parent_ids() -> list:
    return C5.parent_ids()


def identity_universe() -> dict:
    pids = parent_ids()
    ebm = [ebm_key(p, j, k) for p in pids for j in range(3) for k in range(3)]
    sig = [sigmoid_key(p, j, pk) for p in pids for j in range(3) for pk in PROFILE_KEYS]
    out = {"contexts": pids, "ebm": ebm, "sigmoid": sig,
           "counts": {"contexts": len(pids), "full": sum(p.startswith("full") for p in pids),
                      "half": sum(p.startswith("half") for p in pids), "ebm": len(ebm), "sigmoid": len(sig)}}
    for k in ("contexts", "full", "half", "ebm", "sigmoid"):
        if out["counts"][k] != EXPECTED[k]:
            raise IntegrityError(f"identity universe {k}={out['counts'][k]} != {EXPECTED[k]}")
    if len(set(ebm)) != len(ebm) or len(set(sig)) != len(sig):
        raise IntegrityError("duplicate identity in universe")
    return out


def now() -> float:
    return time.time()


__all__ = ["array_digest", "REPO"]
