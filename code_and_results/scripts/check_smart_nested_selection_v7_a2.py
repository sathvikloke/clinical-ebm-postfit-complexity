#!/usr/bin/env python






from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
V7 = REPO / "artifacts/smart_nested_selection/v7"
A2 = REPO / "artifacts/smart_nested_selection/v7_bag_support_a2"
V7P = REPO / "docs/results/smart_nested_selection_v7"
CFG = json.loads((REPO / "configs/smart_nested_selection_v7.json").read_text())
CTX = "half/r2029/f0/h0"
J, K = 2, 1
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PK = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
TIE = 1e-12
EPS = 1e-15


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def adig(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


class Fail(Exception):
    pass


def need(c, m):
    if not c:
        raise Fail(m)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def loss(y, p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p))))


def calib(a, b, p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    z = np.log(p) - np.log1p(-p)
    return expit(-(a * z + b)), z


def prof(z, I, a):
    return expit(np.asarray(z) + (a - 1.0) * np.asarray(I)) if a != 1.0 else expit(np.asarray(z))


def own_bags(y, g, seeds):
    bags = np.ones((len(y), 4), dtype=np.int8)
    chosen = []
    for b, s in enumerate(seeds):
        pick = None
        for i, (tr, va) in enumerate(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=int(s))
                                     .split(np.zeros(len(y)), y, g)):
            if len(set(y[tr])) == 2 and len(set(y[va])) == 2 and not set(g[tr]) & set(g[va]):
                pick = (i, va)
                break
        need(pick is not None, f"bag {b}: no qualifying fold")
        chosen.append(pick[0])
        bags[pick[1], b] = -1
    return bags, chosen


def mem(pid):
    t = pd.read_parquet(V7 / "private/contexts" / pid / "nested_memberships.parquet").sort_values("row_index")
    r = t.row_index.to_numpy()
    out = {}
    for j in range(3):
        V = r[t.cal_fold.to_numpy() == j]
        D = r[t.cal_fold.to_numpy() != j]
        for k in range(3):
            W = r[t[f"inner_j{j}"].to_numpy() == k]
            out[(j, k)] = (np.setdiff1d(D, W), W, V, D)
    return out


def data():
    from ecg_smart_attenuation_v5.core import DevIntake
    d = CFG["data"]
    return DevIntake({"data": {"derivation": d["derivation"], "derivation_sha256": d["sha256"],
                               "feature_manifest": d["feature_manifest"],
                               "feature_manifest_sha256": d["feature_manifest_sha256"], "rows": d["rows"],
                               "events": d["events"], "features": 74}})


def bag_seed(repeat, rows, b):
    from ecg_smart_capacity_v3 import science as S3
    return S3.seed(repeat, rows, "bag", b)


def check_all(it, a2=A2, bag_override=None):
    ds = it.ds
    res = {}
    need(sha(REPO / "docs/CLAUDE_SMART_V7_BAG_SUPPORT_A2_2026-12-02.md") ==
         "0684e89053381e57d40e40d35a58228993bd5a58b7f165b569230b9c375f5b23", "spec hash")
    need(sha(V7 / "freezes/F2.json") == "3a485a1e176817dbf7373d114dc159de95bcb7bffd2a70270664d6764c57b3e8", "v7 F2")
    need(sha(V7 / "ARTIFACT_INDEX.json") == "458d5f151dce6667b6aade8c040d5328da7784354d74dc16e0efbb28941d3fbc",
         "v7 index")
    reg = {json.loads(x)["context"]: json.loads(x) for x in (V7 / "intake/registry.jsonl").read_text().splitlines()}

    n_ok, n_first = 0, 0
    for pid, ctx in reg.items():
        m = mem(pid)
        for (j, k), (A, W, V, D) in m.items():
            y, g = ds.labels(A), ds.groups_of(A)
            seeds = [bag_seed(ctx["repeat"], A, b) for b in range(4)]
            if pid == CTX and (j, k) == (J, K):
                path = a2 / "private/inner" / pid / f"c{j}/w{k}"
            else:
                path = V7 / "private/inner" / pid / f"c{j}/w{k}"
            comp = rd(path / "completion.json")
            for fn, h in comp["files"].items():
                need(sha(path / comp["attempt"] / fn) == h, f"{pid} c{j} w{k}: payload {fn}")
            tr = rd(path / comp["attempt"] / "fit_trace.json")
            bags, chosen = own_bags(y, g, seeds)
            if bag_override is not None and pid == CTX and (j, k) == (J, K):
                bags = bag_override
            need(adig(bags) == tr["bags_digest"], f"{pid} c{j} w{k}: bag tensor differs from trace")
            need(tr["bag_seeds"] == seeds and tr["rows_digest"] == adig(A), f"{pid} c{j} w{k}: seeds/rows")
            for b in range(4):
                st = bags[:, b] == -1
                need(len(set(y[st])) == 2 and len(set(y[~st])) == 2 and not set(g[st]) & set(g[~st]),
                     f"{pid} c{j} w{k} bag {b}: class support/group separation")
            n_ok += 1
            n_first += all(c == 0 for c in chosen)
            if pid == CTX and (j, k) == (J, K):
                res["amended_chosen"] = chosen
    need(n_ok == 405 and n_first == 404, f"bag checks {n_ok} / first-fold {n_first}")
    res["bag_identities_checked"] = n_ok
    res["first_fold_identities"] = n_first

    sets = it.parent_sets(CTX)
    other = it.half(2029, 0, 0).other
    m = mem(CTX)
    Ws = []
    for k in range(3):
        A, W, V, D = m[(J, k)]
        forb = set(W) | set(V) | set(sets["eval"]) | set(other)
        need(not set(A) & forb, f"w{k}: fit rows include forbidden rows")
        gA = set(ds.groups_of(A))
        need(not gA & set(ds.groups_of(W)) and not gA & set(ds.groups_of(V)) and
             not gA & set(ds.groups_of(sets["eval"])) and not gA & set(ds.groups_of(other)), f"w{k}: group crossing")
        Ws.append(W)
    A, W, V, D = m[(J, K)]
    need(np.array_equal(np.sort(np.concatenate(Ws)), np.sort(D)), "D_j coverage")
    cdir = a2 / "private/contexts" / CTX
    oof = pd.read_parquet(cdir / f"nested_oof_c{J}.parquet")
    need(np.array_equal(oof.row_index.to_numpy(), np.sort(D)), "nested OOF rows")
    fz = rd(cdir / "selector_freeze.json")
    for kk, ref in fz["c2_inner_completions"].items():
        need(sha(REPO / ref["completion_path"]) == ref["completion_sha256"], f"{kk} completion")

    yD, yV = ds.labels(np.sort(D)), ds.labels(np.sort(V))
    orig = pd.read_parquet(REPO / reg[CTX]["component_path"])
    held = orig[orig.cal_fold == J].sort_values("row_index")
    maxg = 0.0
    nest = {}
    for pk, a in zip(PK, ALPHAS):
        sr = rd(cdir / "nested_sigmoids" / (f"{CTX}/nest/c{J}/{pk}".replace("/", "__") + ".json"))
        rawD = prof(oof.z_base.to_numpy(), oof.I_raw.to_numpy(), a)
        need(sr["identity"]["input_digest"] == adig(rawD), f"{pk}: sigmoid input")
        ca, cb = sr["calibrator"]["a_"], sr["calibrator"]["b_"]
        n1 = yD.sum()
        tgt = np.where(yD > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (len(yD) - n1 + 2.0))
        pD, zD = calib(ca, cb, rawD)
        maxg = max(maxg, float(np.max(np.abs([np.mean((tgt - pD) * zD), np.mean(tgt - pD)]))))
        pV, _ = calib(ca, cb, prof(held.z_base.to_numpy(), held.I_raw.to_numpy(), a))
        nest[a] = loss(yV, pV)
        need(abs(fz["grids"]["NEST_CAL"][repr(a)][J] - nest[a]) <= 1e-15, f"{pk}: NEST loss")
    need(maxg < 1e-6, f"Platt gradient {maxg}")
    res["max_platt_gradient"] = maxg
    pfz = rd(V7 / "private/contexts" / CTX / "selector_freeze.json")
    for g in ("RAW_BCE", "LEGACY_CAL"):
        need(fz["grids"][g] == pfz["grids"][g], f"{g} grid changed")
    for a in ALPHAS:
        for j in (0, 1):
            need(fz["grids"]["NEST_CAL"][repr(a)][j] == pfz["grids"]["NEST_CAL"][repr(a)][j], "c0/c1 NEST changed")

    L = {a: fz["grids"]["NEST_CAL"][repr(a)] for a in ALPHAS}
    mns = {a: float(np.mean(L[a])) for a in ALPHAS}
    mn = min(mns.values())
    amin = min(a for a in ALPHAS if mns[a] <= mn + TIE)
    el = [a for a in ALPHAS if (np.array(L[a]) - np.array(L[amin])).mean() <=
          (np.array(L[a]) - np.array(L[amin])).std(ddof=1) / math.sqrt(3) + TIE]
    need(fz["selectors"]["NEST_CAL_MIN"]["selected_alpha"] == amin, "NEST_CAL_MIN arithmetic")
    need(fz["selectors"]["NEST_CAL_PAIRED"]["selected_alpha"] == max(el), "NEST_CAL_PAIRED arithmetic")
    res["selected"] = {"NEST_CAL_MIN": amin, "NEST_CAL_PAIRED": max(el)}

    v6 = rd(REPO / reg[CTX]["scoring_freeze_path"])
    pp = pd.read_parquet(REPO / reg[CTX]["profile_predictions_path"])
    need(sha(REPO / reg[CTX]["profile_predictions_path"]) == reg[CTX]["profile_predictions_sha256"], "v6 payload")
    fz_sha = sha(cdir / "selector_freeze.json")
    new = list(csv.DictReader(open(a2 / "arm_references.csv")))
    old = list(csv.DictReader(open(V7P / "arm_references.csv")))
    need(len(new) == 405 == len(old), "arm row count")
    need(open(a2 / "arm_references.csv").readline() == open(V7P / "arm_references.csv").readline(), "arm schema")
    changed = 0
    for o, n in zip(old, new):
        if o["context"] == CTX and o["arm"] in ("NEST_CAL_MIN", "NEST_CAL_PAIRED"):
            a = res["selected"][o["arm"]]
            pk = PK[ALPHAS.index(a)]
            s = pp[pp.profile_key == pk]
            need(n["profile_key"] == pk and n["kind"] == "alias_of_existing_profile", f"{o['arm']}: profile")
            need(n["raw_digest"] == adig(s.raw.to_numpy()) and n["calibrated_digest"] == adig(s.calibrated.to_numpy())
                 and n["row_order_digest"] == adig(s.row_index.to_numpy()) == reg[CTX]["eval_rows_digest"],
                 f"{o['arm']}: alias digests")
            need(n["cutoff"] == v6["profiles"][pk]["cutoff_repr"] and n["source_sha256"] == reg[CTX]["profile_predictions_sha256"],
                 f"{o['arm']}: cutoff/source")
            need(n["selector_freeze_sha256"] == fz_sha, f"{o['arm']}: freeze binding")
            changed += 1
        else:
            need(o == n, f"unaffected arm row changed: {o['context']} {o['arm']}")
    need(changed == 2, "replaced arm rows")
    lo = list(csv.DictReader(open(V7P / "training_control_losses.csv")))
    ln = list(csv.DictReader(open(a2 / "training_control_losses.csv")))
    nch = 0
    for o, n in zip(lo, ln):
        if o["status"] == "BLOCKED":
            need(n["status"] == "ok" and float(n["loss"]) == nest[float(o["alpha"])], "new loss value")
            nch += 1
        else:
            need(o == n, "unaffected loss row changed")
    need(len(ln) == 2025 and nch == 5 and all(math.isfinite(float(r["loss"])) for r in ln), "loss table")
    so = list(csv.DictReader(open(V7P / "selectors.csv")))
    sn = list(csv.DictReader(open(a2 / "selectors.csv")))
    sch = 0
    for o, n in zip(so, sn):
        if o["status"] == "BLOCKED":
            need(float(n["selected_alpha"]) == res["selected"][o["selector"]] and n["status"] == "new", "selector row")
            sch += 1
        else:
            need(o == n, "unaffected selector row changed")
    need(len(sn) == 270 and sch == 2, "selector table")
    need(sha(a2 / "profile_references.csv") == sha(V7P / "profile_references.csv"), "profile references")
    res["unaffected_rows_identical"] = {"arm": 403, "loss": 2020, "selector": 268, "profile": 225}
    return res


def cmd_full():
    t = time.time()
    it = data()
    try:
        res = check_all(it)
        out = {"pass": True, **res}
    except Fail as exc:
        out = {"pass": False, "failure": str(exc)}
    out.update(seconds=time.time() - t, checker_sha256=sha(__file__), outer_labels_read=False, models_refit=0)
    (A2 / "independent_check").mkdir(exist_ok=True)
    (A2 / "independent_check/full_check.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))
    return 0 if out["pass"] else 1


def cmd_corruption():

    it = data()
    ds = it.ds
    A = mem(CTX)[(J, K)][0]
    y, g = ds.labels(A), ds.groups_of(A)
    seeds = [bag_seed(2029, A, b) for b in range(4)]
    bags, _ = own_bags(y, g, seeds)
    bad = bags.copy()
    bad[:, 0] = 1
    _, va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=int(seeds[0])).split(np.zeros(len(y)), y, g))
    bad[va, 0] = -1
    out = {"fixture": "bag0_swapped_to_invalid_first_fold", "stop_events_in_swapped_bag": int(y[va].sum())}
    try:
        check_all(it, bag_override=bad)
        out.update(rejected=False, reason=None)
    except Fail as exc:
        out.update(rejected=True, reason=str(exc))
    out.update(checker_sha256=sha(__file__), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (A2 / "independent_check").mkdir(exist_ok=True)
    (A2 / "independent_check/corruption.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0 if out["rejected"] else 1


if __name__ == "__main__":
    sys.exit({"full": cmd_full, "corruption": cmd_corruption}[sys.argv[1]]())
