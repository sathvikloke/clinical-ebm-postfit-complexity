




from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_smart_capacity_v3 import science as S3
from ecg_smart_interactions.core import REPO, array_digest
from ecg_smart_interactions.data import load_dataset, load_splits, validate_folds
from ecg_smart_interactions.plan import Manifests

CONFIG = REPO / "configs/smart_validation_v4.json"
ANALYSIS = REPO / "configs/smart_validation_analysis_v4.json"
ROOT = REPO / "artifacts/smart_validation/v4"
V1_ROOT = REPO / "artifacts/smart_interactions/v1"
V3_ROOT = REPO / "artifacts/smart_capacity_alignment/v3"
REPEATS = (2027, 2028, 2029)
FOLDS = (0, 1, 2, 3, 4)
HALVES = (0, 1)
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
FINAL_ARMS = ("NAT_F_ADAPT", "NAT_C_ADAPT", "NAT_F_K10_B16", "ADD_F", "HGB24_F", "HGB24_C", "HGB4_F", "HGB4_C")
STAB_ARMS = ("STAB_NATIVE10_F", "STAB_NATIVE50_F", "STAB_ADD_F", "STAB_HGB4_F")
HGB4_SOURCE = {"HGB4_F": "F_HGB_NATIVE", "HGB4_C": "C_HGB_NATIVE"}
OUTCOME = "Outcome_Occlusion_MI"




NUMERIC_POLICY = {"prediction_reproduction": "exact (max abs diff == 0.0)",
                  "policy_decisions": "exact boolean equality", "cutoff": "exact float equality",
                  "calibrator_refit_abs": 1e-12, "metric_recompute_abs": 1e-12,
                  "nan": "no NaN permitted in probabilities; undefined descriptive values carry explicit reasons",
                  "aggregation_abs": 1e-12}

digest = S3.digest
filehash = S3.filehash
read = S3.read
write = S3.write
IntegrityError = S3.IntegrityError
BudgetExceeded = S3.BudgetExceeded


def load_config():
    cfg = read(CONFIG)
    if cfg["output_root"] != "artifacts/smart_validation/v4" or cfg["study_id"] != "smart_validation_v4":
        raise IntegrityError("unexpected v4 config identity")
    return cfg


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Intake:


    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.v1cfg = read(REPO / self.cfg["source_configs"]["hgb4"])
        d = self.cfg["data"]
        for key, path in (("derivation_sha256", d["derivation"]), ("feature_manifest_sha256", d["feature_manifest"])):
            if filehash(REPO / path) != d[key]:
                raise IntegrityError(f"{path} hash differs from v4 contract")
        pre = read(V1_ROOT / "intake/pre_execution_receipt.json")
        for name, key in (("final_assignments", "final_assignments_sha256"), ("half_assignments", "half_assignments_sha256")):
            if filehash(REPO / d[name]) != pre[key]:
                raise IntegrityError(f"{name} differs from its historical v1 receipt")
        self.ds = load_dataset(self.v1cfg)
        self.splits = load_splits(self.v1cfg, self.ds)
        self.M = Manifests(self.ds, self.splits)
        if len(self.ds.row_index) != d["derivation_rows"] or int(self.ds.y.sum()) != d["derivation_events"]:
            raise IntegrityError("derivation support differs")
        man = read(REPO / d["feature_manifest"])
        if list(man[d["feature_keys"]["C"]]) != list(self.ds.compact) or list(man[d["feature_keys"]["F"]]) != list(self.ds.full):
            raise IntegrityError("ordered feature lists differ from the original manifest")

    def fs(self, input_id):
        return S3.feature_set(self.ds, input_id)

    def final_sets(self, repeat):
        fs = self.M.final_sets(repeat)
        check_final_sets(self.ds, fs)
        return fs

    def half(self, repeat, fold, half):
        rows, cal = self.M.half_rows(repeat, fold, half)
        op = self.M.outer(repeat, fold)
        other, _ = self.M.half_rows(repeat, fold, 1 - half)
        check_half(self.ds, op, rows, other, cal)
        return rows, cal, op


def check_final_sets(ds, fs):
    rows = fs["rows"]
    if not np.array_equal(np.sort(rows), np.sort(ds.row_index)) or len(np.unique(rows)) != len(rows):
        raise IntegrityError("final parent must contain every derivation row exactly once")
    for name in ("inner", "cal"):
        if len(fs[name]) != 3:
            raise IntegrityError(f"final {name} needs 3 folds")
        validate_folds(ds, rows, fs[name])


def check_half(ds, op, rows, other, cal):
    a, b, t = set(rows.tolist()), set(other.tolist()), set(op.train.tolist())
    if a & b or (a | b) != t:
        raise IntegrityError("halves are not complementary within the outer training partition")
    if set(ds.groups_of(np.sort(rows))) & set(ds.groups_of(np.sort(other))):
        raise IntegrityError("exact-vector group crosses halves")
    if a & set(op.eval.tolist()):
        raise IntegrityError("half overlaps the excluded outer evaluation rows")
    validate_folds(ds, rows, cal)


def finite_or_reason(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def json_safe(obj):
    return json.loads(json.dumps(obj, default=S3._json_default))


def ledger_events(root=ROOT):
    p = Path(root) / "fit_events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


__all__ = ["S3", "REPO", "ROOT", "array_digest", "digest", "filehash", "read", "write", "Intake", "pd", "np"]
