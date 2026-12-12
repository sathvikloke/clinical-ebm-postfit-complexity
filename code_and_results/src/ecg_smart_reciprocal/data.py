
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import REPO, SmartError, digest_json, read_json, sha256_bytes, sha256_file

OUTCOME = "Outcome_Occlusion_MI"
MISSING_TOKENS = frozenset({""})




FULL_PREDICTORS = (
    "Age", "HR", "PR", "QRSd", "mfpQRSaxis", "fpTaxis", "txzQRSaxis", "QRSTangle", "mQRSTangle", "TCRTangle",
    "TCRT", "TampInfl1", "Tamp", "TrelAmp", "fpTinfl1Axis", "fpTinfl1Mag", "PCA1", "PCA2", "PCA3",
    "spatialTaxisDev", "TMD", "TMDpre", "TMDpost", "JTc", "TpTe", "pctRNDPV", "pctJNDPV", "pctSTNDPV",
    "pctTNDPV", "QRS_PCAratio", "J_PCAratio", "STT_PCAratio", "T_PCAratio", "RNDPV", "JNDPV", "STNDPV",
    "TNDPV", "pcaTamp", "Tasym", "rmsMin", "rmsVar", "MIsz", "latConcaveAmp", "antConcaveAmp", "qdur_aVF",
    "ramp_III", "ramp_aVL", "ramp_V4", "vat_II", "vat_III", "vat_V2", "vat_V4",
    "st80_I", "st80_III", "st80_aVL", "st80_aVF", "st80_V1", "st80_V2", "st80_V3", "st80_V4", "st80_V5",
    "st80_V6", "tamp_I", "tamp_II", "tamp_III", "tamp_aVR", "tamp_aVL", "tamp_aVF", "tamp_V1", "tamp_V2",
    "tamp_V3", "tamp_V4", "tamp_V5", "tamp_V6",
)
DEFAULT_CONFIG = REPO / "configs" / "smart_reciprocal_v1.json"
DEFAULT_ANALYSIS_CONFIG = REPO / "configs" / "smart_reciprocal_analysis_v1.json"
REAL_DERIVATION_SHA256 = "f0f0ee9906af1c5c70ef2195d1ff5f68f26ff7e302aad28a3251ef66efba0e91"
REAL_EXTERNAL_SHA256 = "dc35bc719624b16487e9a0863eaf13e162f3e2eceeae1640c2999b46b516071d"


def load_config(path=DEFAULT_CONFIG) -> dict:
    path = Path(path)
    cfg = read_json(path)
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256_file(path)
    if cfg.get("study_id") != "smart_reciprocal_v1":
        raise SmartError(f"unexpected study_id in {path}: {cfg.get('study_id')!r}")
    compact = cfg["features"]["compact"]
    if len(compact) != cfg["features"]["compact_count"] or len(set(compact)) != len(compact):
        raise SmartError("compact feature list is not the declared unique 25-name list")
    missing = [c for c in compact if c not in FULL_PREDICTORS]
    if missing:
        raise SmartError(f"compact features absent from frozen predictor list: {missing}")
    if cfg["inputs"]["full_predictor_count"] != len(FULL_PREDICTORS):
        raise SmartError("full_predictor_count disagrees with the frozen predictor list")
    return cfg


def scientific_config(cfg) -> dict:

    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def input_paths(cfg, input_root=None) -> dict:
    root = Path(input_root) if input_root else REPO / cfg["inputs"]["root"]
    return {"derivation": root / cfg["inputs"]["derivation"]["file"],
            "external": root / cfg["inputs"]["external"]["file"]}


def read_header(path) -> list:

    with open(path, newline="") as fh:
        return next(csv.reader(fh))


def _parse_numeric(frame: pd.DataFrame, columns) -> tuple[np.ndarray, dict]:

    out = np.empty((len(frame), len(columns)), dtype=np.float64)
    missing_counts = {}
    for j, col in enumerate(columns):
        raw = frame[col]
        is_missing = raw.isin(MISSING_TOKENS)
        parsed = pd.to_numeric(raw.where(~is_missing), errors="coerce")
        bad = (~is_missing) & parsed.isna()
        if bad.any():
            tokens = sorted(set(raw[bad].tolist()))[:5]
            raise SmartError(f"column {col!r} has non-numeric tokens {tokens}")
        values = parsed.to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise SmartError(f"column {col!r} has infinite values")
        out[:, j] = values
        missing_counts[col] = int(is_missing.sum())
    return out, missing_counts


def load_derivation(cfg, input_root=None) -> dict:

    path = input_paths(cfg, input_root)["derivation"]
    spec = cfg["inputs"]["derivation"]
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise SmartError(f"derivation sha256 {digest} != expected {spec['sha256']}")
    header = read_header(path)
    if len(set(header)) != len(header):
        raise SmartError("duplicate derivation column names")
    expected = [cfg["inputs"]["outcome"]] + list(FULL_PREDICTORS)
    if header != expected:
        extra = [c for c in header if c not in expected]
        absent = [c for c in expected if c not in header]
        raise SmartError(f"derivation schema mismatch: unexpected={extra} missing={absent} (order checked too)")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    if len(frame) != spec["rows"]:
        raise SmartError(f"derivation rows {len(frame)} != expected {spec['rows']}")
    y_raw = frame[cfg["inputs"]["outcome"]]
    values = sorted(set(y_raw.tolist()))
    if values != ["0", "1"]:
        raise SmartError(f"outcome tokens {values} are not exactly the binary strings '0'/'1'")
    y = (y_raw == "1").to_numpy(dtype=np.int8)
    if int(y.sum()) != spec["events"]:
        raise SmartError(f"derivation events {int(y.sum())} != expected {spec['events']}")
    X, missing = _parse_numeric(frame, FULL_PREDICTORS)
    return {"X": X, "y": y, "columns": list(FULL_PREDICTORS), "sha256": digest, "path": path,
            "missing_by_column": missing, "row_index": np.arange(len(frame), dtype=np.int64)}


def canonical_value(v: float) -> str:

    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NA"
    v = float(v)
    if math.isnan(v):
        return "NA"
    return repr(v + 0.0)


def row_vector_hashes(X: np.ndarray) -> list:
    return [sha256_bytes("|".join(canonical_value(v) for v in row).encode()) for row in X]


def duplicate_groups(X: np.ndarray, y=None) -> tuple[np.ndarray, pd.DataFrame]:

    hashes = row_vector_hashes(X)
    first = {}
    groups = np.empty(len(hashes), dtype=np.int64)
    for i, h in enumerate(hashes):
        groups[i] = first.setdefault(h, len(first))
    table = pd.DataFrame({"row_index": np.arange(len(hashes)), "vector_hash": hashes, "group": groups})
    sizes = table.groupby("group")["row_index"].transform("size")
    table["group_size"] = sizes.to_numpy()
    multi = table[table.group_size > 1]
    summary = []
    for g, sub in multi.groupby("group"):
        rec = {"group": int(g), "size": int(len(sub)), "rows": sub.row_index.astype(int).tolist()}
        if y is not None:
            labs = sorted(set(int(v) for v in np.asarray(y)[sub.row_index.to_numpy()]))
            rec["label_values"] = labs
            rec["conflicting_labels"] = len(labs) > 1
        summary.append(rec)
    table.attrs["multi_groups"] = summary
    return groups, table


def load_external_predictors(cfg, predictors, input_root=None) -> dict:

    predictors = list(predictors)
    outcome = cfg["inputs"]["outcome"]
    if outcome in predictors or len(predictors) != len(FULL_PREDICTORS) or predictors != list(FULL_PREDICTORS):
        raise SmartError("external allowlist must be exactly the frozen 74 predictors, outcome excluded")
    path = input_paths(cfg, input_root)["external"]
    digest = sha256_file(path)
    if digest != cfg["inputs"]["external"]["sha256"]:
        raise SmartError(f"external sha256 {digest} != expected")
    header = read_header(path)
    if header != [outcome] + predictors:
        raise SmartError("external header differs from derivation schema")
    frame = pd.read_csv(path, usecols=predictors, dtype=str, keep_default_na=False, na_filter=False)
    if outcome in frame.columns:
        raise SmartError("outcome column materialized by external reader")
    frame = frame[predictors]
    X, missing = _parse_numeric(frame, predictors)
    if len(frame) != cfg["inputs"]["external"]["published_rows"]:
        raise SmartError(f"external rows {len(frame)} != published {cfg['inputs']['external']['published_rows']}")
    return {"X": X, "columns": predictors, "sha256": digest, "missing_by_column": missing,
            "row_index": np.arange(len(frame), dtype=np.int64), "loaded_columns": list(frame.columns)}


def feature_manifest(cfg) -> dict:
    compact = list(cfg["features"]["compact"])
    manifest = {
        "outcome": cfg["inputs"]["outcome"], "full_predictors": list(FULL_PREDICTORS),
        "compact_predictors": compact, "prefixes": list(cfg["features"]["prefixes"]),
        "geometries": cfg["features"]["geometries"], "formula": cfg["features"]["formula"],
        "derived_term_order": ["st80_forward", "st80_reverse", "tamp_forward", "tamp_reverse"],
        "amplitude_units": cfg["features"]["amplitude_units"],
    }
    manifest["digest"] = digest_json(manifest)
    return manifest
