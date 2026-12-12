







from __future__ import annotations

import numpy as np

from ecg_smart_interactions.core import derive_seed
from ecg_smart_interactions.data import grouped_folds

from .common import SPLIT_SEED_PURPOSE, IntegrityError, array_digest


def inner_folds(ds, repeat: int, D) -> tuple[int, list]:
    D = np.sort(np.asarray(D, dtype=np.int64))
    seed = derive_seed(repeat, D, SPLIT_SEED_PURPOSE, subsample_index=0)
    folds = grouped_folds(ds, D, n_splits=3, seed=seed)
    return int(seed), [(np.sort(a), np.sort(w)) for a, w in folds]


def context_memberships(ds, repeat: int, T, cal) -> dict:

    T = np.sort(np.asarray(T, dtype=np.int64))
    out = {"T": T, "folds": []}
    for j, (D, V) in enumerate(cal):
        seed, folds = inner_folds(ds, repeat, D)
        out["folds"].append({"j": j, "D": np.sort(D), "V": np.sort(V), "seed": seed,
                             "inner": [{"k": k, "A": a, "W": w} for k, (a, w) in enumerate(folds)]})
    return out


def membership_table(mem: dict):

    import pandas as pd
    T = mem["T"]
    pos = {int(r): i for i, r in enumerate(T)}
    cal = np.full(len(T), -1, dtype=np.int8)
    inner = {j: np.full(len(T), -1, dtype=np.int8) for j in range(3)}
    for f in mem["folds"]:
        for r in f["V"]:
            cal[pos[int(r)]] = f["j"]
        for i in f["inner"]:
            for r in i["W"]:
                inner[f["j"]][pos[int(r)]] = i["k"]
    return pd.DataFrame({"row_index": T, "cal_fold": cal, "inner_j0": inner[0], "inner_j1": inner[1],
                         "inner_j2": inner[2]})


def memberships_from_table(df, seeds) -> dict:

    T = np.sort(df.row_index.to_numpy().astype(np.int64))
    df = df.sort_values("row_index", kind="mergesort")
    out = {"T": T, "folds": []}
    for j in range(3):
        V = df.row_index.to_numpy()[df.cal_fold.to_numpy() == j]
        D = df.row_index.to_numpy()[df.cal_fold.to_numpy() != j]
        col = df[f"inner_j{j}"].to_numpy()
        inner = []
        for k in range(3):
            W = df.row_index.to_numpy()[col == k]
            A = np.setdiff1d(D, W)
            inner.append({"k": k, "A": np.sort(A), "W": np.sort(W)})
        out["folds"].append({"j": j, "D": np.sort(D), "V": np.sort(V), "seed": int(seeds[j]), "inner": inner})
    return out


def membership_digests(mem: dict) -> dict:
    return {"T": array_digest(mem["T"]),
            "folds": [{"j": f["j"], "D": array_digest(f["D"]), "V": array_digest(f["V"]), "seed": f["seed"],
                       "inner": [{"k": i["k"], "A": array_digest(i["A"]), "W": array_digest(i["W"]),
                                  "n_A": int(len(i["A"])), "n_W": int(len(i["W"]))} for i in f["inner"]]}
                      for f in mem["folds"]]}


def ancestry_violations(held, sigmoid_fit_rows, producers, forbidden=(), parent=None, groups_of=None) -> list:




    v = []
    held = set(np.asarray(held).tolist())
    forb = set(np.asarray(forbidden).tolist())
    fit = np.asarray(sigmoid_fit_rows)
    fitset = set(fit.tolist())
    if len(fitset) != len(fit):
        v.append("calibrator fit rows contain duplicates")
    if fitset & held:
        v.append("calibrator fits on its own held rows")
    if fitset & forb:
        v.append("calibrator fits on forbidden (outer/opposite-half) rows")
    if parent is not None and not fitset <= set(np.asarray(parent).tolist()):
        v.append("calibrator fit rows outside the context training rows")
    scored = np.concatenate([np.asarray(p["scored_rows"]) for p in producers]) if producers else np.array([], int)
    if len(scored) != len(set(scored.tolist())):
        v.append("an input row is scored by more than one producer")
    if set(scored.tolist()) != fitset:
        v.append("producer scored rows do not cover the calibrator fit rows exactly")
    for i, p in enumerate(producers):
        f = set(np.asarray(p["fit_rows"]).tolist())
        s = set(np.asarray(p["scored_rows"]).tolist())
        if f & s:
            v.append(f"producer {i} scores rows it was fitted on")
        if f & held:
            v.append(f"producer {i} was fitted using the calibrator's held rows (indirect label path)")
        if f & forb:
            v.append(f"producer {i} was fitted using forbidden rows")
        if parent is not None and not f <= set(np.asarray(parent).tolist()):
            v.append(f"producer {i} fit rows outside the context training rows")
        if groups_of is not None:
            gf = set(groups_of(np.asarray(sorted(f))).tolist())
            if gf & set(groups_of(np.asarray(sorted(s))).tolist()):
                v.append(f"producer {i} shares an exact-vector group with its scored rows")
            if held and gf & set(groups_of(np.asarray(sorted(held))).tolist()):
                v.append(f"producer {i} shares an exact-vector group with the held rows")
            if forb and gf & set(groups_of(np.asarray(sorted(forb))).tolist()):
                v.append(f"producer {i} shares an exact-vector group with forbidden rows")
    return v


def validate_context(mem: dict, E, other=(), groups_of=None) -> dict:

    T = mem["T"]
    if set(T.tolist()) & set(np.asarray(E).tolist()) or set(T.tolist()) & set(np.asarray(other).tolist()):
        raise IntegrityError("context training rows overlap outer evaluation or opposite half")
    seenV = []
    report = []
    for f in mem["folds"]:
        if set(f["D"].tolist()) | set(f["V"].tolist()) != set(T.tolist()) or set(f["D"].tolist()) & set(f["V"].tolist()):
            raise IntegrityError(f"fold {f['j']}: D/V do not partition T")
        seenV.extend(f["V"].tolist())
        producers = [{"fit_rows": i["A"], "scored_rows": i["W"]} for i in f["inner"]]
        for i in f["inner"]:
            if set(i["A"].tolist()) | set(i["W"].tolist()) != set(f["D"].tolist()):
                raise IntegrityError(f"fold {f['j']} inner {i['k']}: A/W do not partition D")
        viol = ancestry_violations(f["V"], f["D"], producers, forbidden=np.concatenate(
            [np.asarray(E), np.asarray(other, dtype=np.int64)]), parent=T, groups_of=groups_of)
        if viol:
            raise IntegrityError(f"fold {f['j']} nested ancestry violations: {viol}")
        report.append({"j": f["j"], "violations": 0, "n_D": int(len(f["D"])), "n_V": int(len(f["V"])),
                       "inner_sizes": [int(len(i["A"])) for i in f["inner"]]})
    if sorted(seenV) != sorted(T.tolist()):
        raise IntegrityError("original held folds do not cover T exactly once")
    return {"ok": True, "folds": report}


def legacy_producers(cal) -> list:

    return [{"fit_rows": D, "scored_rows": V} for D, V in cal]
