






from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_smart_capacity_v3 import science as S3
from ecg_smart_interactions.core import REPO, array_digest
from ecg_smart_interactions.data import load_dataset, load_splits, outer_partition, validate_folds

CONFIG = REPO / "configs/smart_interaction_attenuation_v5.json"
CONFIG_SHA256 = "8498b59f88fed0c0d4080033a30a0e2afae14bd402a4febe997e84928d6fd110"
MASTER = REPO / "docs/superpowers/plans/2026-11-29-claude-smart-attenuation-v5.md"
MASTER_SHA256 = "cb7cdca7a6d5b9afd859b4f78bedb7d988f9945fa5d969c2dde32e1b5020cb4e"
ROOT = REPO / "artifacts/smart_interaction_attenuation/v5"
TRACKED = REPO / "docs/results/smart_interaction_attenuation_v5"
V1_CONFIG = REPO / "configs/smart_interactions_v1.json"
V1_ROOT = REPO / "artifacts/smart_interactions/v1"
V3_ROOT = REPO / "artifacts/smart_capacity_alignment/v3"
V4_ROOT = REPO / "artifacts/smart_validation/v4"
HALF_ASSIGNMENTS = V1_ROOT / "intake/private/half_assignments.parquet"
HALF_ASSIGNMENTS_SHA256 = "29f7c95e86332bc08ab4b7671bd5d848a304be80cc9a603902ac1aa8d803dcbd"

REPEATS = (2027, 2028, 2029)
FOLDS = (0, 1, 2, 3, 4)
HALVES = (0, 1)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BASES = ("RAW", "PURE")
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
VIEWS = ("raw", "calibrated")
FULL_ARMS = ("GLOBAL", "RAW_ZERO", "PURE_ZERO", "RAW_ADAPT", "PURE_ADAPT", "ADD_F", "HGB24_F", "HGB4_F")
HALF_ARMS = ("GLOBAL", "RAW_ZERO", "PURE_ZERO", "RAW_ADAPT", "PURE_ADAPT", "ADD_F", "HGB4_F")
NATIVE_ARMS = ("GLOBAL", "RAW_ZERO", "PURE_ZERO", "RAW_ADAPT", "PURE_ADAPT")
CONTROL_ARMS = ("ADD_F", "HGB24_F", "HGB4_F")
CLIP = 1e-15


TOL = {"raw_oof_bridge_abs": 1e-10, "score_reconstruction_abs": 1e-9, "alpha_one_probability_abs": 1e-12,
       "tensor_relative": 1e-10, "sigmoid_application_abs": 1e-12, "sigmoid_gradient_inf": 1e-5,
       "selection_tie_abs": 1e-12, "purify_tolerance": 1e-12}

digest = S3.digest
filehash = S3.filehash
read = S3.read
write = S3.write
IntegrityError = S3.IntegrityError
BudgetExceeded = S3.BudgetExceeded


class BlockedIdentity(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def alpha_key(alpha: float) -> str:

    a = float(alpha)
    if a not in ALPHAS:
        raise ValueError(f"alpha {alpha!r} is not on the frozen grid")
    return "alpha_" + repr(a).replace(".", "p")


def profile_key(basis: str, alpha: float) -> str:

    if float(alpha) == 1.0:
        return "COMMON/alpha_1p0"
    if basis not in BASES:
        raise ValueError(basis)
    return f"{basis}/{alpha_key(alpha)}"


def profile_keys() -> list:
    out = []
    for b in BASES:
        for a in ALPHAS[:-1]:
            out.append(profile_key(b, a))
    out.append(profile_key("RAW", 1.0))
    return out


def parent_id(family: str, repeat: int, fold: int, half=None) -> str:
    if family == "full":
        return f"full/r{repeat}/f{fold}"
    return f"half/r{repeat}/f{fold}/h{half}"


def parent_ids() -> list:
    return ([parent_id("full", r, f) for r in REPEATS for f in FOLDS] +
            [parent_id("half", r, f, h) for r in REPEATS for f in FOLDS for h in HALVES])


def parse_parent(pid: str) -> dict:
    parts = pid.split("/")
    out = {"family": parts[0], "repeat": int(parts[1][1:]), "fold": int(parts[2][1:]), "half": None}
    if parts[0] == "half":
        out["half"] = int(parts[3][1:])
    return out


def json_safe(obj):
    return json.loads(json.dumps(obj, default=S3._json_default, allow_nan=False))


def finite_or_none(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def load_config() -> dict:
    if filehash(CONFIG) != CONFIG_SHA256:
        raise IntegrityError("v5 configuration bytes differ from the handoff hash")
    cfg = read(CONFIG)
    if cfg["study_id"] != "smart_interaction_attenuation_v5" or cfg["operations"]["output_root"] != \
            "artifacts/smart_interaction_attenuation/v5":
        raise IntegrityError("unexpected v5 configuration identity")
    if cfg["data"]["external_read_or_scoring_allowed"] is not False:
        raise IntegrityError("external access must remain closed")
    return cfg


def thread_env() -> dict:
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                            "VECLIB_MAXIMUM_THREADS")}



@dataclass
class HalfContext:
    rows: np.ndarray
    cal: list
    other: np.ndarray


class DevIntake:





    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        d = self.cfg["data"]
        if filehash(REPO / d["derivation"]) != d["derivation_sha256"]:
            raise IntegrityError("derivation CSV hash differs from the v5 contract")
        if filehash(REPO / d["feature_manifest"]) != d["feature_manifest_sha256"]:
            raise IntegrityError("feature manifest hash differs from the v5 contract")
        pre = read(V1_ROOT / "intake/pre_execution_receipt.json")
        hh = filehash(HALF_ASSIGNMENTS)
        if hh != HALF_ASSIGNMENTS_SHA256 or hh != pre["half_assignments_sha256"]:
            raise IntegrityError("half assignments differ from the v1 pre-execution receipt / prepared hash")
        self.v1cfg = read(V1_CONFIG)
        v3 = read(V3_ROOT / "freeze.json")["identity"]["hashes"]
        for key in ("split_source", "group_source"):
            p = self.v1cfg["inputs"][key]
            if filehash(REPO / p) != v3[p]:
                raise IntegrityError(f"{p} differs from the v3 freeze record")
        self.ds = load_dataset(self.v1cfg)
        self.splits = load_splits(self.v1cfg, self.ds)
        if len(self.ds.row_index) != d["rows"] or int(self.ds.y.sum()) != d["events"]:
            raise IntegrityError("derivation support differs from the v5 contract")
        man = read(REPO / d["feature_manifest"])
        if list(man["full_predictors"]) != list(self.ds.full) or len(self.ds.full) != d["features"]:
            raise IntegrityError("ordered full predictor list differs from the original manifest")
        self.half_table = pd.read_parquet(HALF_ASSIGNMENTS)
        self._ops = {}

    @property
    def fs(self):
        return S3.feature_set(self.ds, "F")

    def outer(self, repeat, fold):
        if (repeat, fold) not in self._ops:
            self._ops[(repeat, fold)] = outer_partition(self.splits, repeat, fold)
        return self._ops[(repeat, fold)]

    def _half_rows(self, repeat, fold, half):
        sub = self.half_table[(self.half_table.repeat == repeat) & (self.half_table.fold == fold) &
                              (self.half_table.half == half)]
        rows = np.sort(sub.row_index.to_numpy().astype(np.int64))
        cal = []
        for k in range(3):
            va = np.sort(sub.loc[sub.cal_fold == k, "row_index"].to_numpy().astype(np.int64))
            tr = np.sort(sub.loc[sub.cal_fold != k, "row_index"].to_numpy().astype(np.int64))
            cal.append((tr, va))
        validate_folds(self.ds, rows, cal)
        return rows, cal

    def half(self, repeat, fold, half) -> HalfContext:
        rows, cal = self._half_rows(repeat, fold, half)
        other, _ = self._half_rows(repeat, fold, 1 - half)
        op = self.outer(repeat, fold)
        a, b, t = set(rows.tolist()), set(other.tolist()), set(op.train.tolist())
        if a & b or (a | b) != t:
            raise IntegrityError("halves are not complementary within the outer training partition")
        if set(self.ds.groups_of(rows)) & set(self.ds.groups_of(other)):
            raise IntegrityError("exact-vector group crosses halves")
        if a & set(op.eval.tolist()) or set(self.ds.groups_of(rows)) & set(self.ds.groups_of(op.eval)):
            raise IntegrityError("half overlaps the excluded outer evaluation rows or groups")
        return HalfContext(rows, cal, other)

    def parent_sets(self, pid: str) -> dict:

        p = parse_parent(pid)
        op = self.outer(p["repeat"], p["fold"])
        if p["family"] == "full":
            rows, cal = op.train, op.cal
        else:
            h = self.half(p["repeat"], p["fold"], p["half"])
            rows, cal = h.rows, h.cal
        rows = np.sort(np.asarray(rows, dtype=np.int64))
        validate_folds(self.ds, rows, cal)
        ev = np.sort(np.asarray(op.eval, dtype=np.int64))
        if set(rows.tolist()) & set(ev.tolist()):
            raise IntegrityError(f"{pid}: training rows overlap outer evaluation rows")
        if set(self.ds.groups_of(rows)) & set(self.ds.groups_of(ev)):
            raise IntegrityError(f"{pid}: exact-vector group crosses training/evaluation boundary")
        return {"rows": rows, "cal": [(np.sort(tr), np.sort(va)) for tr, va in cal], "eval": ev}

    def membership_receipt(self, pid: str) -> dict:

        s = self.parent_sets(pid)
        held = np.concatenate([va for _, va in s["cal"]])
        if not np.array_equal(np.sort(held), s["rows"]) or len(np.unique(held)) != len(held):
            raise IntegrityError(f"{pid}: calibration held folds do not cover the parent exactly once")
        fs = self.fs
        return {"parent_id": pid, "n_train": int(len(s["rows"])), "train_events": int(self.ds.labels(s["rows"]).sum()),
                "train_rows_digest": array_digest(s["rows"]),
                "train_groups_digest": array_digest(self.ds.groups_of(s["rows"])),
                "train_labels_digest": array_digest(self.ds.labels(s["rows"]).astype(np.int8)),
                "train_matrix_digest": array_digest(S3.matrix(self.ds, fs, s["rows"])),
                "eval_rows_digest": array_digest(s["eval"]), "n_eval": int(len(s["eval"])),
                "eval_events": int(self.ds.labels(s["eval"]).sum()),
                "cal": [{"fold": j, "fit_rows_digest": array_digest(tr), "held_rows_digest": array_digest(va),
                         "n_fit": int(len(tr)), "n_held": int(len(va)), "held_events": int(self.ds.labels(va).sum())}
                        for j, (tr, va) in enumerate(s["cal"])],
                "group_disjoint_train_eval": True, "oof_exact_cover": True, "feature_digest": fs.digest}


def runtime_identity() -> dict:
    import platform
    import sys

    import interpret
    import joblib
    import scipy
    import sklearn
    import sklearn.calibration as skcal
    from interpret.utils import _purify
    return {"python": sys.version.split()[0], "machine": platform.machine(), "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "interpret": interpret.__version__, "joblib": joblib.__version__,
            "sklearn_calibration_py_sha256": filehash(skcal.__file__),
            "interpret_purify_py_sha256": filehash(_purify.__file__), "threads": thread_env()}


def library_sources() -> dict:

    import interpret
    import sklearn
    base = Path(interpret.__file__).parent
    out = {}
    for rel in ("glassbox/_ebm/_ebm.py", "glassbox/_ebm/_boost.py", "glassbox/_ebm/_bin.py", "utils/_purify.py",
                "utils/_native.py", "utils/_clean_x.py", "utils/_preprocessor.py", "utils/_link.py"):
        p = base / rel
        if p.exists():
            out[f"interpret/{rel}"] = filehash(p)
    for so in sorted((base / "root" / "bld" / "lib").glob("*")) if (base / "root" / "bld" / "lib").exists() else []:
        out[f"interpret/root/bld/lib/{so.name}"] = filehash(so)
    sk = Path(sklearn.__file__).parent
    for rel in ("calibration.py", "metrics/_ranking.py", "model_selection/_split.py"):
        out[f"sklearn/{rel}"] = filehash(sk / rel)
    return out


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


__all__ = ["S3", "REPO", "ROOT", "array_digest", "digest", "filehash", "read", "write", "DevIntake", "np", "pd"]
