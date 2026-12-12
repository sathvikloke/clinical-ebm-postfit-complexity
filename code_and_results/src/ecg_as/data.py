
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
import copy
import json

import numpy as np


def _keys(*columns: np.ndarray) -> np.ndarray:

    return np.asarray([json.dumps(list(row), separators=(",", ":"), ensure_ascii=False)
                       for row in zip(*(np.asarray(c, dtype=str) for c in columns))])


@dataclass
class FeatureBundle:
    features: np.ndarray
    dataset_id: np.ndarray
    subject_id: np.ndarray
    record_id: np.ndarray
    split: np.ndarray
    y: np.ndarray
    severe: np.ndarray
    ef: np.ndarray
    ivs: np.ndarray
    lvpw: np.ndarray
    metadata: dict[str, Any]
    site: np.ndarray | None = None

    @property
    def wall(self) -> np.ndarray:
        return np.where(np.isfinite(self.ivs) & np.isfinite(self.lvpw),
                        np.maximum(self.ivs, self.lvpw), np.nan)

    @property
    def complete(self) -> np.ndarray:
        return np.isfinite(self.y) & np.isfinite(self.ef) & np.isfinite(self.wall)

    @property
    def ids(self) -> np.ndarray:
        return _keys(self.dataset_id, self.subject_id, self.record_id)

    @property
    def patients(self) -> np.ndarray:
        return _keys(self.dataset_id, self.subject_id)

    @property
    def lvef_pct(self) -> np.ndarray:
        return self.ef

    @property
    def ivs_mm(self) -> np.ndarray:
        return self.ivs

    @property
    def lvpw_mm(self) -> np.ndarray:
        return self.lvpw

    def take(self, indices: np.ndarray) -> "FeatureBundle":
        index = np.asarray(indices)
        if index.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        return FeatureBundle(**{
            f.name: (copy.deepcopy(self.metadata) if f.name == "metadata" else
                     None if getattr(self, f.name) is None else
                     np.asarray(getattr(self, f.name))[index].copy())
            for f in fields(self)
        })


def validate_bundle(bundle: FeatureBundle, require_splits: bool = True) -> FeatureBundle:
    x = np.asarray(bundle.features)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("features must be a nonempty [record, feature] matrix")
    if (not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x)
            or not np.isfinite(x).all()):
        raise ValueError("features must contain only finite real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = x.astype(np.float32, copy=False)
    if not np.isfinite(converted).all():
        raise ValueError("features must remain finite when converted to float32")
    bundle.features = converted
    n = len(x)
    for name in ("dataset_id", "subject_id", "record_id", "split"):

        raw = np.asarray(getattr(bundle, name), dtype=object)
        if raw.shape != (n,) or any(not isinstance(v, str) or not v.strip() for v in raw):
            raise ValueError(f"{name} must contain one nonempty string per record")
        setattr(bundle, name, np.asarray(raw, dtype=str))
    for name in ("y", "severe", "ef", "ivs", "lvpw"):
        value = np.asarray(getattr(bundle, name))
        numeric = np.issubdtype(value.dtype, np.number)
        binary_boolean = name in ("y", "severe") and np.issubdtype(value.dtype, np.bool_)
        if (value.shape != (n,) or not (numeric or binary_boolean)
                or np.iscomplexobj(value) or np.isinf(value).any()):
            raise ValueError(f"{name} must contain one finite real numeric value or NaN per record")
        observed = np.isfinite(value)
        if name in ("y", "severe") and not np.isin(value[observed], [0, 1]).all():
            raise ValueError(f"{name} must contain binary labels or NaN")
        if name == "ef" and np.any(observed & ((value < 0) | (value > 100))):
            raise ValueError("EF must be percent in [0, 100] or NaN")
        if name in ("ivs", "lvpw") and np.any(observed & (value <= 0)):
            raise ValueError("wall measurements must be positive millimeters or NaN")
        with np.errstate(over="ignore", invalid="ignore"):
            converted = value.astype(np.float32, copy=False)
        if not np.array_equal(observed, np.isfinite(converted)):
            raise ValueError(f"{name} observed values must remain finite in float32")
        setattr(bundle, name, converted)
    if np.any((bundle.severe == 1) & (bundle.y == 0)):
        raise ValueError("severe AS positive conflicts with AS negative")
    if np.any(np.isfinite(bundle.ef) & ((bundle.ef < 0) | (bundle.ef > 100))):
        raise ValueError("EF must be percent in [0, 100] or NaN")
    if any(np.any(np.isfinite(v) & (v <= 0)) for v in (bundle.ivs, bundle.lvpw)):
        raise ValueError("wall measurements must be positive millimeters or NaN")
    if not isinstance(bundle.metadata, dict):
        raise ValueError("metadata must be a JSON object")
    if type(bundle.metadata.get("synthetic")) is not bool:
        raise ValueError("metadata.synthetic must be an explicit JSON boolean")
    json.dumps(bundle.metadata, allow_nan=False)
    if bundle.site is not None:
        bundle.site = np.asarray(bundle.site, dtype=str)
        if bundle.site.shape != (n,):
            raise ValueError("site must contain one string per record")
    keys = _keys(bundle.dataset_id, bundle.record_id)
    if len(np.unique(keys)) != n:
        raise ValueError("duplicate dataset/record key")
    assignments: dict[str, str] = {}
    for patient, split in zip(bundle.patients, bundle.split):
        if patient in assignments and assignments[patient] != split:
            raise ValueError("patient leakage across splits")
        assignments[patient] = split
    allowed = {"train", "val", "test"}
    if not require_splits:
        allowed |= {"no_split", "external_unassigned", "external_calibration",
                    "external_test", "engineering_only"}
    if not set(bundle.split).issubset(allowed):
        raise ValueError("unknown/unassigned split; explicit split assignment required")
    return bundle


def load_bundle(path: str | Path, require_splits: bool = True) -> FeatureBundle:

    with np.load(path, allow_pickle=False) as raw:
        required = {"features", "dataset_id", "subject_id", "record_id", "split", "y",
                    "severe", "lvef_pct", "ivs_mm", "lvpw_mm", "metadata_json"}
        missing = required.difference(raw.files)
        if missing:
            raise ValueError("bundle missing fields: " + ", ".join(sorted(missing)))
        metadata_array = raw["metadata_json"]
        if metadata_array.ndim != 0:
            raise ValueError("metadata_json must be a scalar JSON string")
        bundle = FeatureBundle(
            **{k: raw[k] for k in ("features", "dataset_id", "subject_id", "record_id",
                                  "split", "y", "severe")},
            ef=raw["lvef_pct"], ivs=raw["ivs_mm"], lvpw=raw["lvpw_mm"],
            metadata=json.loads(str(metadata_array.item())),
            site=raw["site"] if "site" in raw.files else None,
        )
    return validate_bundle(bundle, require_splits=require_splits)


def save_bundle(bundle: FeatureBundle, path: str | Path) -> Path:
    validate_bundle(bundle, require_splits=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(bundle, k) for k in ("features", "dataset_id", "subject_id",
                                            "record_id", "split", "y", "severe")}
    arrays.update(lvef_pct=bundle.ef, ivs_mm=bundle.ivs, lvpw_mm=bundle.lvpw,
                  metadata_json=np.asarray(json.dumps(bundle.metadata, allow_nan=False,
                                                       sort_keys=True)))
    if bundle.site is not None:
        arrays["site"] = bundle.site
    with target.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    return target


def make_synthetic_bundle(seed: int = 2027, n_train: int = 128, n_val: int = 64,
                          n_test: int = 64, d: int = 16) -> FeatureBundle:

    if min(n_train, n_val, n_test) < 0 or d < 1 or n_train+n_val+n_test < 1:
        raise ValueError("invalid synthetic dimensions")
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    x = rng.normal(size=(n, d)).astype(np.float32)
    latent = x[:, 0] + 0.5 * rng.normal(size=n)
    y = (latent > 0).astype(np.float32)
    severe = np.where(y == 0, 0, (latent > 1).astype(float)).astype(np.float32)
    ef = np.clip(58 - 7*y + 8*rng.normal(size=n), 15, 85).astype(np.float32)
    ivs = np.clip(10 + 2*y + 1.5*rng.normal(size=n), 4, 25).astype(np.float32)
    lvpw = np.clip(10 + 1.5*y + 1.5*rng.normal(size=n), 4, 25).astype(np.float32)
    for values, p in ((y, .04), (severe, .1), (ef, .1), (ivs, .08), (lvpw, .08)):
        values[rng.random(n) < p] = np.nan
    bundle = FeatureBundle(
        features=x, dataset_id=np.full(n, "synthetic_engineering"),
        subject_id=np.asarray([f"synthetic-person-{i:06d}" for i in range(n)]),
        record_id=np.asarray([f"synthetic-record-{i:06d}" for i in range(n)]),
        split=np.repeat(["train", "val", "test"], [n_train, n_val, n_test]),
        y=y, severe=severe, ef=ef, ivs=ivs, lvpw=lvpw,
        metadata={"synthetic": True, "seed": seed, "scientific_evidence": False},
    )
    return validate_bundle(bundle)
