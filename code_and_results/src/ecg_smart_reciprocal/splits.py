
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .common import SmartError, derive_seed, digest_json


def seed_for(purpose: str, repeat: int, fold=None) -> int:
    if purpose == "outer":
        return int(repeat)
    parts = [purpose, int(repeat)] + ([] if fold is None else [int(fold)])
    return derive_seed(*parts)


def group_kfold(indices, y, groups, n_splits: int, seed: int) -> list:

    indices = np.asarray(indices, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    out = []
    for tr, te in sgkf.split(np.zeros(indices.size), np.asarray(y)[indices], np.asarray(groups)[indices]):
        out.append((np.sort(indices[tr]), np.sort(indices[te])))
    validate_partition(indices, out, y, groups)
    return out


def validate_partition(indices, splits, y, groups) -> None:
    indices = np.asarray(indices, dtype=np.int64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    tests = np.concatenate([te for _, te in splits])
    if tests.size != indices.size or not np.array_equal(np.sort(tests), np.sort(indices)):
        raise SmartError("test folds do not partition the indices exactly once")
    for tr, te in splits:
        if np.intersect1d(tr, te).size:
            raise SmartError("train/test overlap")
        if not np.array_equal(np.sort(np.concatenate([tr, te])), np.sort(indices)):
            raise SmartError("train+test do not cover the indices")
        if np.intersect1d(groups[tr], groups[te]).size:
            raise SmartError("a duplicate group crosses a train/test boundary")
        for part, name in ((tr, "train"), (te, "test")):
            if np.unique(y[part]).size != 2:
                raise SmartError(f"{name} fold lacks one outcome class")


def to_relative(base_indices, splits) -> list:

    base = np.asarray(base_indices, dtype=np.int64)
    pos = {int(v): i for i, v in enumerate(base)}
    return [(np.array([pos[int(v)] for v in tr], dtype=np.int64), np.array([pos[int(v)] for v in te], dtype=np.int64))
            for tr, te in splits]


def build_split_manifest(cfg, y, groups) -> dict:

    ev = cfg["evaluation"]
    n = len(y)
    all_idx = np.arange(n, dtype=np.int64)
    rows, seeds = [], {}
    for repeat in cfg["repeats"]:
        outer = group_kfold(all_idx, y, groups, ev["outer_folds"], seed_for("outer", repeat))
        seeds[f"outer|{repeat}"] = seed_for("outer", repeat)
        for fold, (tr, te) in enumerate(outer):
            s_in = seed_for("inner", repeat, fold)
            s_rc = seed_for("calibration_research", repeat, fold)
            s_pc = seed_for("calibration_published", repeat, fold)
            s_est = seed_for("estimator", repeat, fold)
            seeds.update({f"inner|{repeat}|{fold}": s_in, f"calibration_research|{repeat}|{fold}": s_rc,
                          f"calibration_published|{repeat}|{fold}": s_pc, f"estimator|{repeat}|{fold}": s_est})
            inner = group_kfold(tr, y, groups, ev["inner_folds"], s_in)
            cal_r = group_kfold(tr, y, groups, ev["research_calibration"]["folds"], s_rc)
            cal_p = group_kfold(tr, y, groups, ev["published_calibration"]["folds"], s_pc)
            label = np.full(n, "train", dtype=object)
            label[te] = "outer_eval"
            frame = {"repeat": repeat, "fold": fold, "row_index": all_idx, "outer_role": label}
            for name, sp in (("inner", inner), ("cal_research", cal_r), ("cal_published", cal_p)):
                col = np.full(n, -1, dtype=np.int64)
                for k, (_, t) in enumerate(sp):
                    col[t] = k
                frame[f"{name}_fold"] = col
            rows.append(pd.DataFrame(frame))
    table = pd.concat(rows, ignore_index=True)
    return {"table": table, "seeds": seeds, "digest": split_table_digest(table)}


def split_table_digest(table: pd.DataFrame) -> str:
    cols = ["repeat", "fold", "row_index", "outer_role", "inner_fold", "cal_research_fold", "cal_published_fold"]
    t = table[cols].sort_values(["repeat", "fold", "row_index"]).reset_index(drop=True)
    return digest_json({c: t[c].astype(str).tolist() for c in cols})


def cell_splits(table: pd.DataFrame, repeat: int, fold: int) -> dict:

    t = table[(table["repeat"] == repeat) & (table["fold"] == fold)].sort_values("row_index")
    train = t.loc[t.outer_role == "train", "row_index"].to_numpy(np.int64)
    test = t.loc[t.outer_role == "outer_eval", "row_index"].to_numpy(np.int64)
    out = {"train": train, "test": test}
    tt = t[t.outer_role == "train"]
    for name in ("inner", "cal_research", "cal_published"):
        col = tt[f"{name}_fold"].to_numpy()
        ids = tt["row_index"].to_numpy(np.int64)
        k_max = int(col.max()) + 1
        out[name] = [(np.sort(ids[col != k]), np.sort(ids[col == k])) for k in range(k_max)]
    out["digest"] = digest_json({k: (v.tolist() if isinstance(v, np.ndarray) else
                                     [(a.tolist(), b.tolist()) for a, b in v]) for k, v in out.items()})
    return out
