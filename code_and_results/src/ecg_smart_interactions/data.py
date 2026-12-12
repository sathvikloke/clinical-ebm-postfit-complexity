



from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ecg_smart_reciprocal import data as sdata

from .core import REPO, array_digest, derive_seed, digest_json, read_json, sha256_file

FEATURE_MANIFEST = REPO / "artifacts" / "smart_reciprocal" / "v1" / "intake" / "feature_manifest.json"
RECIPROCAL_CONFIG = REPO / "configs" / "smart_reciprocal_v1.json"


class IntakeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray
    row_index: np.ndarray
    group: np.ndarray
    full: tuple
    compact: tuple
    source_sha256: str
    feature_manifest_sha256: str

    def positions(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        pos = np.searchsorted(self.row_index, rows)
        if pos.size and (pos.max() >= self.row_index.size or not np.array_equal(self.row_index[pos], rows)):
            raise IntakeError("row ids not covered by the dataset mapping")
        return pos

    def matrix(self, rows, input_set: str) -> np.ndarray:
        cols = self.full if input_set == "full" else self.compact
        idx = [self.full.index(c) for c in cols]
        return np.ascontiguousarray(self.X[self.positions(rows)][:, idx])

    def labels(self, rows) -> np.ndarray:
        return self.y[self.positions(rows)].astype(np.int64)

    def groups_of(self, rows) -> np.ndarray:
        return self.group[self.positions(rows)]


def load_dataset(cfg) -> Dataset:
    inp = cfg["inputs"]
    path = REPO / inp["derivation"]
    if sha256_file(path) != inp["derivation_sha256"]:
        raise IntakeError("derivation sha256 mismatch")
    fm_sha = sha256_file(FEATURE_MANIFEST)
    if fm_sha != inp["feature_manifest_sha256"]:
        raise IntakeError("feature manifest sha256 mismatch")
    fm = read_json(FEATURE_MANIFEST)
    full, compact = list(fm["full_predictors"]), list(fm["compact_predictors"])
    if len(full) != 74 or len(set(full)) != 74 or len(compact) != 25 or len(set(compact)) != 25:
        raise IntakeError("feature list sizes")
    if compact != list(read_json(RECIPROCAL_CONFIG)["features"]["compact"]):
        raise IntakeError("compact list differs from reciprocal config features.compact")
    if not set(compact) <= set(full):
        raise IntakeError("compact not subset of full")
    rcfg = sdata.load_config(RECIPROCAL_CONFIG)
    d = sdata.load_derivation(rcfg)
    if d["sha256"] != inp["derivation_sha256"] or list(d["columns"]) != full:
        raise IntakeError("loader identity mismatch")
    y = d["y"].astype(np.int8)
    if len(y) != inp["derivation_rows"] or int(y.sum()) != inp["derivation_events"]:
        raise IntakeError("derivation support mismatch")
    g = pd.read_parquet(REPO / inp["group_source"]).sort_values("row_index")
    if not np.array_equal(g["row_index"].to_numpy(), d["row_index"]):
        raise IntakeError("group table row ids differ")
    return Dataset(X=d["X"], y=y, row_index=d["row_index"].astype(np.int64), group=g["group"].to_numpy(np.int64),
                   full=tuple(full), compact=tuple(compact), source_sha256=d["sha256"], feature_manifest_sha256=fm_sha)



def load_splits(cfg, ds: Dataset) -> pd.DataFrame:
    s = pd.read_parquet(REPO / cfg["inputs"]["split_source"])
    problems = []
    for (r, f), sub in s.groupby(["repeat", "fold"]):
        tr = sub.loc[sub.outer_role == "train", "row_index"].to_numpy()
        ev = sub.loc[sub.outer_role == "outer_eval", "row_index"].to_numpy()
        if set(tr) & set(ev) or len(set(tr) | set(ev)) != len(ds.row_index):
            problems.append(f"r{r}f{f} partition")
        if set(ds.groups_of(np.sort(tr))) & set(ds.groups_of(np.sort(ev))):
            problems.append(f"r{r}f{f} group overlap")
        trs = sub[sub.outer_role == "train"]
        for col in ("inner_fold", "cal_research_fold"):
            vals = trs[col].to_numpy()
            if set(vals) != {0, 1, 2}:
                problems.append(f"r{r}f{f} {col} values")
            for k in range(3):
                a = trs.loc[trs[col] == k, "row_index"].to_numpy()
                b = trs.loc[trs[col] != k, "row_index"].to_numpy()
                if set(ds.groups_of(np.sort(a))) & set(ds.groups_of(np.sort(b))):
                    problems.append(f"r{r}f{f} {col}{k} group overlap")
                ya = ds.labels(np.sort(a))
                if ya.min() == ya.max():
                    problems.append(f"r{r}f{f} {col}{k} single class")
    if problems:
        raise IntakeError(f"split validation failed: {problems[:5]}")
    return s


@dataclass
class OuterPartition:
    repeat: int
    fold: int
    train: np.ndarray
    eval: np.ndarray
    inner: list = field(default_factory=list)
    cal: list = field(default_factory=list)


def outer_partition(splits: pd.DataFrame, repeat: int, fold: int) -> OuterPartition:
    sub = splits[(splits.repeat == repeat) & (splits.fold == fold)]
    trs = sub[sub.outer_role == "train"]
    train = np.sort(trs.row_index.to_numpy())
    ev = np.sort(sub.loc[sub.outer_role == "outer_eval", "row_index"].to_numpy())
    op = OuterPartition(repeat, fold, train, ev)
    for col, dest in (("inner_fold", op.inner), ("cal_research_fold", op.cal)):
        for k in range(3):
            va = np.sort(trs.loc[trs[col] == k, "row_index"].to_numpy())
            tr = np.sort(trs.loc[trs[col] != k, "row_index"].to_numpy())
            dest.append((tr, va))
    return op


def grouped_folds(ds: Dataset, rows, n_splits: int, seed: int) -> list:

    rows = np.sort(np.asarray(rows, dtype=np.int64))
    y = ds.labels(rows)
    g = ds.groups_of(rows)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    out = []
    for tr, va in sgkf.split(np.zeros(len(rows)), y, g):
        out.append((rows[np.sort(tr)], rows[np.sort(va)]))
    validate_folds(ds, rows, out)
    return out


def validate_folds(ds: Dataset, parent, folds) -> None:
    parent = set(np.asarray(parent).tolist())
    seen = []
    for tr, va in folds:
        if set(tr) & set(va) or set(tr) | set(va) != parent:
            raise IntakeError("fold does not partition parent")
        if set(ds.groups_of(tr)) & set(ds.groups_of(va)):
            raise IntakeError("fold group overlap")
        yv, yt = ds.labels(va), ds.labels(tr)
        if yv.min() == yv.max() or yt.min() == yt.max():
            raise IntakeError("single-class fold")
        seen.extend(va.tolist())
    if sorted(seen) != sorted(parent):
        raise IntakeError("validation folds do not cover parent exactly once")


def half_partitions(ds: Dataset, op: OuterPartition) -> dict:
    seed = derive_seed(op.repeat, op.train, "half_assignment")
    halves = grouped_folds(ds, op.train, 2, seed)
    out = {"seed": seed, "halves": []}
    for h, (_, half_rows) in enumerate(halves):
        cseed = derive_seed(op.repeat, half_rows, "half_calibration")
        out["halves"].append({"half": h, "rows": half_rows, "cal": grouped_folds(ds, half_rows, 3, cseed),
                              "cal_seed": cseed})
    a, b = out["halves"][0]["rows"], out["halves"][1]["rows"]
    if set(a) & set(b) or set(a) | set(b) != set(op.train.tolist()) or set(ds.groups_of(a)) & set(ds.groups_of(b)):
        raise IntakeError("halves not complementary and group-disjoint")
    return out


def final_partitions(ds: Dataset, repeat: int) -> dict:
    rows = ds.row_index
    iseed = derive_seed(repeat, rows, "final_inner_assignment")
    cseed = derive_seed(repeat, rows, "final_calibration_assignment")
    return {"rows": rows, "inner": grouped_folds(ds, rows, 3, iseed), "cal": grouped_folds(ds, rows, 3, cseed),
            "inner_seed": iseed, "cal_seed": cseed}


def context_payload(ds: Dataset, repeat: int, rows, role: str) -> dict:
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    return {"repeat": int(repeat), "role": role, "n_rows": int(rows.size), "rows_digest": array_digest(rows),
            "labels_digest": array_digest(ds.labels(rows).astype(np.int8)),
            "groups_digest": array_digest(ds.groups_of(rows)), "compact_order": digest_json(list(ds.compact)),
            "source_sha256": ds.source_sha256}
