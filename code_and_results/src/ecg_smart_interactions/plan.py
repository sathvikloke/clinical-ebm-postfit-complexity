




from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ARMS, ROOT
from .data import Dataset, OuterPartition, outer_partition, validate_folds

PRIV = ROOT / "intake" / "private"
REPEATS = (2027, 2028, 2029)
FOLDS = (0, 1, 2, 3, 4)


class Manifests:
    def __init__(self, ds: Dataset, splits: pd.DataFrame):
        self.ds, self.splits = ds, splits
        self.half = pd.read_parquet(PRIV / "half_assignments.parquet")
        self.final = pd.read_parquet(PRIV / "final_assignments.parquet")
        self._ops = {}

    def outer(self, r, f) -> OuterPartition:
        if (r, f) not in self._ops:
            self._ops[(r, f)] = outer_partition(self.splits, r, f)
        return self._ops[(r, f)]

    def half_rows(self, r, f, h) -> tuple[np.ndarray, list]:
        sub = self.half[(self.half.repeat == r) & (self.half.fold == f) & (self.half.half == h)]
        rows = np.sort(sub.row_index.to_numpy())
        cal = []
        for k in range(3):
            va = np.sort(sub.loc[sub.cal_fold == k, "row_index"].to_numpy())
            tr = np.sort(sub.loc[sub.cal_fold != k, "row_index"].to_numpy())
            cal.append((tr, va))
        validate_folds(self.ds, rows, cal)
        return rows, cal

    def final_sets(self, r) -> dict:
        sub = self.final[self.final.repeat == r]
        rows = np.sort(sub.row_index.to_numpy())
        out = {"rows": rows}
        for col, name in (("inner_fold", "inner"), ("cal_fold", "cal")):
            folds = []
            for k in range(3):
                va = np.sort(sub.loc[sub[col] == k, "row_index"].to_numpy())
                tr = np.sort(sub.loc[sub[col] != k, "row_index"].to_numpy())
                folds.append((tr, va))
            validate_folds(self.ds, rows, folds)
            out[name] = folds
        return out

    def rows(self, spec: tuple) -> np.ndarray:

        kind = spec[0]
        if kind == "outer":
            _, r, f, part = spec
            op = self.outer(r, f)
            if part == "train":
                return op.train
            which, k = part.split("_")
            return (op.inner if which == "inner" else op.cal)[int(k)][0]
        if kind == "half":
            _, r, f, h, part = spec
            rows, cal = self.half_rows(r, f, h)
            return rows if part == "rows" else cal[int(part.split("_")[1])][0]
        if kind == "final":
            _, r, part = spec
            fs = self.final_sets(r)
            if part == "all":
                return fs["rows"]
            which, k = part.split("_")
            return fs[which][int(k)][0]
        raise ValueError(spec)


def screening_specs() -> list:
    specs = []
    for r in REPEATS:
        for f in FOLDS:
            specs += [("outer", r, f, "train")] + [("outer", r, f, f"inner_{k}") for k in range(3)] + \
                     [("outer", r, f, f"cal_{k}") for k in range(3)]
        for f in FOLDS:
            for h in (0, 1):
                specs += [("half", r, f, h, "rows")] + [("half", r, f, h, f"cal_{k}") for k in range(3)]
    for r in REPEATS:
        specs += [("final", r, "all")] + [("final", r, f"inner_{k}") for k in range(3)] + \
                 [("final", r, f"cal_{k}") for k in range(3)]
    return specs


def cell_specs(cfg) -> list:

    cells = []
    for r in REPEATS:
        for f in FOLDS:
            for a in cfg["primary_arms"]:
                cells.append({"experiment": "E1", "repeat": r, "fold": f, "arm": a, "half": None})
    for r in REPEATS:
        for f in FOLDS:
            for a in cfg["curve_arms"]:
                cells.append({"experiment": "E2", "repeat": r, "fold": f, "arm": a, "half": None})
    for r in REPEATS:
        for f in FOLDS:
            for a in cfg["half_sample_arms"]:
                for h in (0, 1):
                    cells.append({"experiment": "E3", "repeat": r, "fold": f, "arm": a, "half": h})
    for r in REPEATS:
        for a in cfg["adequacy_arms"]:
            cells.append({"experiment": "E4", "repeat": r, "fold": 0, "arm": a, "half": None})
    for c in cells:
        c["task_id"] = cell_task_id(c)
    return cells


def cell_task_id(c) -> str:
    h = "" if c.get("half") is None else f"|h{c['half']}"
    return f"C|{c['experiment']}|r{c['repeat']}|f{c['fold']}|{c['arm']}{h}"


def final_specs(cfg) -> list:
    return [{"experiment": "E7", "repeat": r, "fold": None, "arm": a, "half": None, "task_id": f"F|r{r}|{a}"}
            for r in REPEATS for a in cfg["primary_arms"]]


def needs_screening(arm: str) -> bool:
    return ARMS[arm]["selector"] in ("fast", "freq", "mean")


def cell_screening_specs(c) -> list:
    if not needs_screening(c["arm"]):
        return []
    r, f = c["repeat"], c["fold"]
    if c["experiment"] in ("E1", "E2"):
        return [("outer", r, f, "train")] + [("outer", r, f, f"inner_{k}") for k in range(3)] + \
               [("outer", r, f, f"cal_{k}") for k in range(3)]
    if c["experiment"] == "E4":
        return [("outer", r, f, "train")] + [("outer", r, f, f"cal_{k}") for k in range(3)]
    if c["experiment"] == "E3":
        h = c["half"]
        return [("half", r, f, h, "rows")] + [("half", r, f, h, f"cal_{k}") for k in range(3)]
    if c["experiment"] == "E7":
        return [("final", r, "all")] + [("final", r, f"inner_{k}") for k in range(3)] + \
               [("final", r, f"cal_{k}") for k in range(3)]
    raise ValueError(c)


def spec_id(spec: tuple) -> str:
    return "S|" + "|".join(str(s) for s in spec)
