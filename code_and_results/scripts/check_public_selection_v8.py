#!/usr/bin/env python







from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "artifacts/public_selection/v8"
CONFIG = REPO / "configs/public_selection_v8.json"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PKS = ("alpha_0p0", "alpha_0p25", "alpha_0p5", "alpha_0p75", "alpha_1p0")
SELECTORS = {"RAW_BCE_MIN": ("RAW_BCE", "min"), "LEGACY_CAL_MIN": ("LEGACY_CAL", "min"),
             "LEGACY_CAL_ABS1SE": ("LEGACY_CAL", "abs"), "LEGACY_CAL_PAIRED": ("LEGACY_CAL", "paired"),
             "NEST_CAL_MIN": ("NEST_CAL", "min"), "NEST_CAL_PAIRED": ("NEST_CAL", "paired")}
PUBLIC_ARMS = list(SELECTORS) + ["GLOBAL", "ADD_FIXED", "HGB4", "HGB4_BCE"]
SMART_ARMS = list(SELECTORS) + ["GLOBAL", "ADD_F", "HGB4_F"]
TIE, CLIP = 1e-12, 1e-15
TARGET_LIKE = {"NSP", "CLASS", "readmitted", "y", "Outcome_Occlusion_MI", "encounter_id", "patient_nbr"}


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(f"[{code}] {msg}")
        self.code = code



def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def dig(o):
    return hashlib.sha256(canon(o)).hexdigest()


def fhash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rd(p):
    return json.loads(Path(p).read_text())


def ids_digest(a):
    a = np.asarray(a)
    if a.dtype.kind in "iu":
        return dig({"int": [int(x) for x in a]})
    return dig({"str": [str(x) for x in a]})


def float_digest(a):
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a[np.isnan(a)] = np.float64("nan")
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def pub_seed(ds, src, repeat, purpose, slot, keys):
    b = canon({"study": "public_selection_v8", "dataset": ds, "source_sha256": src, "repeat": int(repeat),
               "purpose": purpose, "slot": int(slot), "row_keys": sorted(str(k) for k in keys)})
    return int.from_bytes(hashlib.sha256(b).digest()[:8], "big") % 2147483646 + 1


def v2_seed(repeat, rows, purpose, index=0):
    t = json.dumps(dict(campaign="smart_repair_dev_v2", repeat=int(repeat), rows=sorted(map(int, rows)),
                        purpose=purpose, subsample_index=int(index)), sort_keys=True, separators=(",", ":"))
    return int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)


def derive_seed_v1(repeat, rows, purpose="final_calibration_assignment", idx=0):
    t = json.dumps({"campaign_id": "smart_interactions_v1", "purpose": purpose, "repeat": int(repeat),
                    "rows": sorted(int(r) for r in rows), "subsample_index": int(idx)}, sort_keys=True,
                   separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)


def sgkf_val(y, g, n, seed):
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=int(seed))
    return [np.sort(va) for _, va in cv.split(np.zeros(len(y)), y, g)]


def a2(y, g, seeds):
    y, g = np.asarray(y), np.asarray(g)
    bags = np.ones((len(y), 4), np.int8)
    chosen = []
    for b, s in enumerate(seeds):
        cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=int(s))
        pick = None
        for i, (tr, va) in enumerate(cv.split(np.zeros(len(y)), y, g)):
            if len(set(y[tr])) == 2 and len(set(y[va])) == 2 and not (set(g[tr].tolist()) & set(g[va].tolist())):
                pick = (i, va)
                break
        if pick is None:
            return None, None
        chosen.append(pick[0])
        bags[pick[1], b] = -1
    return bags, chosen


def bce(y, p):
    p = np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP)
    y = np.asarray(y, np.float64)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p))))


def apply_sig(c, p):
    z = logit(np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP))
    return expit(-(c["a_"] * z + c["b_"]))


def platt_grad(p, y, a, b):
    F = logit(np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP))
    m = float(np.max(np.abs(F)))
    s = m if m >= 30 else 1.0
    Fs, A = F / s, a * s
    n1 = float(np.sum(y > 0)); n0 = float(len(y) - n1)
    T = np.where(y > 0, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    r = -(A * Fs + b)
    g = np.where(r >= 0, 1.0 / (1.0 + np.exp(-r)), np.exp(r) / (1.0 + np.exp(r))) - T
    return float(np.max(np.abs([-g @ Fs, -g.sum()])))


def design_cut(y, p, target=0.9):
    y = np.asarray(y).astype(int); p = np.asarray(p, np.float64)
    cuts = np.unique(p)
    cuts = np.append(cuts, np.nextafter(cuts[-1], np.inf))
    neg = np.sort(p[y == 0])
    spec = np.searchsorted(neg, cuts, side="left") / neg.size
    return float(cuts[int(np.flatnonzero(spec >= target)[0])])


def prof(z, I, a):
    return expit(np.array(z, np.float64, copy=True)) if a == 1.0 else expit(z + (a - 1.0) * I)


def sel_rule(L, rule):
    m = {a: float(np.mean(L[a])) for a in ALPHAS}
    mn = min(m.values())
    best = sorted(a for a in ALPHAS if m[a] <= mn + TIE)[0]
    if rule == "min":
        return best
    if rule == "abs":
        s = float(np.std(L[best], ddof=1) / math.sqrt(3))
        return max(a for a in ALPHAS if m[a] <= m[best] + s + TIE)
    el = []
    for a in ALPHAS:
        d = [L[a][j] - L[best][j] for j in range(3)]
        if float(np.mean(d)) <= float(np.std(d, ddof=1) / math.sqrt(3)) + TIE:
            el.append(a)
    if best not in el:
        raise Fail("selector", "paired invariant broken")
    return max(el)


def hgb_rule(means, rule):
    st = ([("pauc", 1), ("ap", 1), ("bce", -1)] if rule == "HGB4" else [("bce", -1), ("ap", 1), ("pauc", 1)])
    alive = list(means)
    for m, sgn in st:
        best = max(r[m] * sgn for r in alive)
        alive = [r for r in alive if r[m] * sgn >= best - TIE]
    return min(r["cand"] for r in alive)


def vocab(tokens):
    counts = {}
    for v in tokens:
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    el = sorted((t for t, c in counts.items() if c >= 5), key=lambda t: (-counts[t], t.encode("utf-8")))[:252]
    rare = sorted((t for t in counts if t not in set(el)), key=lambda s: s.encode("utf-8"))
    return el, rare



class Env:


    def __init__(self, lane, root=ROOT):
        self.lane, self.root = lane, root
        self.cfg = rd(CONFIG)
        self.store = root / "private" / lane / "contexts"
        if lane == "smart_transport":
            d = self.cfg["datasets"]["smart_transport"]
            y = pd.read_csv(REPO / d["derivation_path"], usecols=[d["target"]])[d["target"]].to_numpy()
            self.y = y.astype(np.int64)
            g = pd.read_parquet(REPO / "artifacts/smart_reciprocal/v1/intake/private/groups.parquet").sort_values("row_index")
            if not np.array_equal(g.row_index.to_numpy(), np.arange(len(y))):
                raise Fail("source", "SMART group table row ids")
            self.groups = g.group.to_numpy(np.int64)
            self.fa = pd.read_parquet(REPO / d["final_assignments"])
            self.receipt = rd(root / "intake/smart_transport/intake_receipt.json")
        else:
            self.receipt = rd(root / "intake" / lane / "intake_receipt.json")
            priv = root / "intake" / lane / "private"
            if fhash(priv / "cohort.parquet") != self.receipt["cohort_parquet_sha256"] or \
                    fhash(priv / "memberships.parquet") != self.receipt["memberships_sha256"]:
                raise Fail("artifact_hash", "cohort/memberships differ from intake receipt")
            self.co = pd.read_parquet(priv / "cohort.parquet")
            self.tab = pd.read_parquet(priv / "memberships.parquet")
            self.y = self.co.y.to_numpy(np.int64)
            self.groups = self.co.group.to_numpy(np.int64)
            self.keys = self.co.row_key.to_numpy(dtype=object)
            self.src = self.receipt["source_sha256"]
            dc = self.cfg["datasets"][lane]
            feats = self.receipt["features"]
            if feats != dc["ordered_features"]:
                raise Fail("schema", "feature order differs from the configured passport")
            if set(feats) & TARGET_LIKE:
                raise Fail("schema", "target/identifier column in predictor manifest")
            exp_types = (["continuous"] * len(feats) if dc.get("all_continuous") else
                         ["continuous" if f in dc["continuous_features"] else "nominal" for f in feats])
            if self.receipt["types"] != exp_types:
                raise Fail("schema", "feature types differ from the passport")

            mem = self.receipt["source"]["members"][self.receipt["primary_member"]]["sha256"]
            if mem != self.src:
                raise Fail("seed", "receipt source_sha256 differs from the consumed primary member hash")
        self.registry = rd(root / "intake" / lane / "registry.json")


def ctx_store(env, ctx):
    return env.store / ctx.split("/", 1)[1]


def memb(env, ctx):

    t = env.tab[env.tab.ctx == ctx]
    rows, role = t.row.to_numpy(np.int64), t.role.to_numpy()
    P, E, O = np.sort(rows[role == "train"]), np.sort(rows[role == "eval"]), np.sort(rows[role == "opposite_half"])
    hf, cf = t.hgb_fold.to_numpy(), t.cal_fold.to_numpy()
    m = {"P": P, "E": E, "O": O, "hgb": [], "cal": []}
    for k in range(3):
        m["hgb"].append((np.sort(rows[(role == "train") & (hf != k)]), np.sort(rows[hf == k])))
        V = np.sort(rows[cf == k]); D = np.sort(rows[(role == "train") & (cf != k)])
        ij = t[f"inner_j{k}"].to_numpy()
        inner = [{"W": np.sort(rows[ij == q])} for q in range(3)]
        for i in inner:
            i["A"] = np.setdiff1d(D, i["W"])
        m["cal"].append({"V": V, "D": D, "inner": inner, "inner_raw": [np.sort(rows[ij == q]) for q in range(3)]})
    return m


def smart_memb(env, ctx):
    r = int(ctx.split("/r")[1])
    st = ctx_store(env, ctx)
    rec = rd(st / "memberships.json")
    sub = env.fa[env.fa.repeat == r]
    P = np.sort(sub.row_index.to_numpy(np.int64))
    if rec["T"] != P.tolist() or len(P) != len(env.y):
        raise Fail("membership", "SMART T differs from the historical full-derivation assignment")
    m = {"P": P, "E": np.array([], np.int64), "O": np.array([], np.int64), "cal": []}
    for j in range(3):
        V = np.sort(sub.loc[sub.cal_fold == j, "row_index"].to_numpy(np.int64))
        if rec["cal"][j]["V"] != V.tolist():
            raise Fail("membership", f"SMART V{j} differs from the historical assignment")
        D = np.setdiff1d(P, V)
        s = derive_seed_v1(r, D)
        if s != rec["cal"][j]["nested_seed"]:
            raise Fail("seed", "SMART nested seed differs")
        vals = sgkf_val(env.y[D], env.groups[D], 3, s)
        W = [D[v] for v in vals]
        if [w.tolist() for w in W] != rec["cal"][j]["inner_W"]:
            raise Fail("membership", f"SMART nested W for c{j} differs from the recomputed helper split")
        m["cal"].append({"V": V, "D": D, "inner": [{"W": w, "A": np.setdiff1d(D, w)} for w in W], "inner_raw": W})
    return m



def check_partitions(env, ctxs, R):

    allr = np.arange(len(env.y))
    for rep in (2027, 2028, 2029):
        s = pub_seed(env.lane, env.src, rep, "outer", 0, env.keys[allr])
        outer = sgkf_val(env.y, env.groups, 5, s)
        for f, E in enumerate(outer):
            T = np.setdiff1d(allr, E)
            hs = pub_seed(env.lane, env.src, rep, "half", 0, env.keys[T])
            H = [T[v] for v in sgkf_val(env.y[T], env.groups[T], 2, hs)]
            for ctx, P, O in ((f"{env.lane}/full/r{rep}/f{f}", T, np.array([], int)),
                              (f"{env.lane}/half/r{rep}/f{f}/h0", H[0], H[1]),
                              (f"{env.lane}/half/r{rep}/f{f}/h1", H[1], H[0])):
                if ctx not in ctxs:
                    continue
                m = memb(env, ctx)
                if m["E"].tolist() != E.tolist() or m["P"].tolist() != np.sort(P).tolist() or \
                        m["O"].tolist() != np.sort(O).tolist():
                    raise Fail("membership", f"{ctx}: outer/half membership differs from recomputed split")
                for purpose, key in (("hgb_tuning", "hgb"), ("calibration", "cal")):
                    sp = pub_seed(env.lane, env.src, rep, purpose, 0, env.keys[m["P"]])
                    vals = [m["P"][v] for v in sgkf_val(env.y[m["P"]], env.groups[m["P"]], 3, sp)]
                    got = [h[1] for h in m["hgb"]] if key == "hgb" else [c["V"] for c in m["cal"]]
                    if [v.tolist() for v in vals] != [g.tolist() for g in got]:
                        raise Fail("membership", f"{ctx}: {purpose} differs from recomputed split")
                for j, c in enumerate(m["cal"]):
                    sn = pub_seed(env.lane, env.src, rep, "nested", 0, env.keys[c["D"]])
                    W = [c["D"][v] for v in sgkf_val(env.y[c["D"]], env.groups[c["D"]], 3, sn)]
                    if [w.tolist() for w in W] != [w.tolist() for w in c["inner_raw"]]:
                        raise Fail("membership", f"{ctx}: nested c{j} differs from recomputed split")
    R["partitions_recomputed"] = True


def check_ancestry(env, ctx, m):
    g = env.groups
    P, forb = set(m["P"].tolist()), set(np.concatenate([m["E"], m["O"]]).tolist())
    if P & forb:
        raise Fail("ancestry", f"{ctx}: training rows overlap evaluation/opposite half")
    if set(g[m["P"]].tolist()) & set(g[np.concatenate([m["E"], m["O"]]).astype(int)].tolist()):
        raise Fail("ancestry", f"{ctx}: group crosses training/forbidden boundary")
    seenV = []
    for j, c in enumerate(m["cal"]):
        seenV += c["V"].tolist()
        for k, i in enumerate(c["inner"]):
            A, W = set(i["A"].tolist()), set(i["W"].tolist())
            if not W <= set(c["D"].tolist()):
                raise Fail("ancestry", f"{ctx}: nested W c{j}w{k} contains rows outside D_j (held-row ancestor)")
            if A & set(c["V"].tolist()) or A & forb or A & W:
                raise Fail("ancestry", f"{ctx}: nested producer c{j}w{k} fitted on held/forbidden rows")
            if set(g[i["A"]].tolist()) & set(g[np.concatenate([i["W"], c["V"]])].tolist()):
                raise Fail("ancestry", f"{ctx}: nested producer c{j}w{k} shares a group with scored/held rows")
        if sorted(np.concatenate(c["inner_raw"]).tolist()) != c["D"].tolist():
            raise Fail("ancestry", f"{ctx}: nested W folds do not cover D_{j} exactly once")
    if sorted(seenV) != sorted(P):
        raise Fail("ancestry", f"{ctx}: calibration folds do not cover T")


def load_fit(st, role):
    path = st / "fits" / role.replace("/", "__")
    comp = rd(path / "completion.json")
    for n, h in comp["files"].items():
        if fhash(path / comp["attempt"] / n) != h:
            raise Fail("artifact_hash", f"{path.name}/{n} changed after acceptance")
    a = path / comp["attempt"]
    return {"comp": comp, "trace": rd(a / "trace.json"), "held": pd.read_parquet(a / "held.parquet"),
            "enc": rd(a / "encoder.json") if (a / "encoder.json").exists() else None, "dir": a}


def check_fit(env, ctx, st, role, fit_rows, held_rows, kind, R, bags=True):
    f = load_fit(st, role)
    ident = f["comp"]["identity"]
    if ident["fit_rows"] != ids_digest(np.sort(fit_rows)) or ident["held_rows"] != ids_digest(np.sort(held_rows)):
        raise Fail("ancestry", f"{ctx}/{role}: fitted/held rows differ from the frozen membership")
    if f["held"].row.tolist() != np.sort(held_rows).tolist():
        raise Fail("ancestry", f"{ctx}/{role}: held output rows differ")
    if env.lane != "smart_transport":
        if ident["fit_keys"] != dig(sorted(env.keys[fit_rows].astype(str).tolist())):
            raise Fail("ancestry", f"{ctx}/{role}: fit key digest")

        for js, s in f["enc"]["nominal"].items():
            j = int(js)
            col = env.co[f"x{j}"].to_numpy(dtype=object)[np.sort(fit_rows)]
            toks = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v) for v in col]
            el, rare = vocab(toks)
            if s["retained"] != el or s["rare"] != rare or s["other_code"] != (len(el) if rare else None):
                raise Fail("encoder", f"{ctx}/{role}: vocabulary {js} differs from its own fitting rows")
    if kind == "ebm" and bags:
        tr = f["trace"]
        rows = np.sort(fit_rows)
        if env.lane == "smart_transport":
            seeds = [v2_seed(int(ctx.split("/r")[1]), rows, "bag", b) for b in range(4)]
        else:
            seeds = [pub_seed(env.lane, env.src, int(ctx.split("/r")[1].split("/")[0]), "ebm_bag", b, env.keys[rows])
                     for b in range(4)]
        key = (ids_digest(rows), tuple(seeds))
        if key not in R["_bagcache"]:
            bg, ch = a2(env.y[rows], env.groups[rows], seeds)
            R["_bagcache"][key] = (float_digest(bg) if bg is not None else None, ch)
        bd, ch = R["_bagcache"][key]
        if tr["bag_seeds"] != seeds or tr["bag_chosen"] != ch or tr["bags_digest"] != bd:
            raise Fail("bags", f"{ctx}/{role}: stopping bags differ from the A2 first-supported-fold rule")
        R["bags_checked"] += 1
        R["non_first_fold_bags"] += sum(1 for c in ch if c != 0)
    R["fits_checked"] += 1
    return f


def sig_rec(st, key):
    return rd(st / "sigmoids" / (key.replace("/", "__") + ".json"))


def check_sig(st, key, raw, y, R):
    s = sig_rec(st, key)
    if s["identity"]["raw"] != float_digest(raw) or s["identity"]["y"] != dig([int(v) for v in y]):
        raise Fail("sigmoid_inputs", f"{key}: sigmoid inputs differ from recomputed training inputs")
    c = s["calibrator"]
    g = platt_grad(raw, y, c["a_"], c["b_"])
    R["max_platt_gradient"] = max(R["max_platt_gradient"], g)
    if g > 1e-5:
        raise Fail("sigmoid", f"{key}: Platt gradient {g}")
    R["sigmoids_checked"] += 1
    return c


def check_context(env, ctx, R, bags=True):
    st = ctx_store(env, ctx)
    fz_p = st / "context_freeze.json"
    if not fz_p.exists():
        raise Fail("missing_context", f"{ctx}: no context freeze")
    fz = rd(fz_p)
    m = smart_memb(env, ctx) if env.lane == "smart_transport" else memb(env, ctx)
    check_ancestry(env, ctx, m)
    P = m["P"]
    pos = {int(r): i for i, r in enumerate(P)}
    yP = env.y[P]
    clones = [check_fit(env, ctx, st, f"ebm/main/clone/c{j}", c["D"], c["V"], "ebm", R, bags) for j, c in enumerate(m["cal"])]
    nested = {j: [check_fit(env, ctx, st, f"ebm/main/nest/c{j}/w{k}", i["A"], i["W"], "ebm", R, bags)
                  for k, i in enumerate(c["inner"])] for j, c in enumerate(m["cal"])}
    parent = check_fit(env, ctx, st, "ebm/main/parent", P, np.array([], int), "ebm", R, bags)
    if parent["comp"]["files"]["model.joblib"] != fz["models"]["main_parent"]:
        raise Fail("artifact_hash", f"{ctx}: parent model differs from the freeze")
    oof = pd.concat([c["held"] for c in clones]).set_index("row").loc[P]
    z, I = oof.z_base.to_numpy(), oof.I_raw.to_numpy()
    grids = {g: {a: [None] * 3 for a in ALPHAS} for g in ("RAW_BCE", "LEGACY_CAL", "NEST_CAL")}
    for j, c in enumerate(m["cal"]):
        iv = np.array([pos[int(r)] for r in c["V"]]); idd = np.array([pos[int(r)] for r in c["D"]])
        nest = pd.concat([n["held"] for n in nested[j]]).set_index("row").loc[c["D"]]
        for a, pk in zip(ALPHAS, PKS):
            pV = prof(z[iv], I[iv], a)
            grids["RAW_BCE"][a][j] = bce(yP[iv], pV)
            c1 = check_sig(st, f"{ctx}/sig/legacy/c{j}/{pk}", prof(z[idd], I[idd], a), yP[idd], R)
            grids["LEGACY_CAL"][a][j] = bce(yP[iv], apply_sig(c1, pV))
            c2 = check_sig(st, f"{ctx}/sig/nest/c{j}/{pk}", prof(nest.z_base.to_numpy(), nest.I_raw.to_numpy(), a),
                           env.y[c["D"]], R)
            grids["NEST_CAL"][a][j] = bce(yP[iv], apply_sig(c2, pV))
    for g in grids:
        for a, pk in zip(ALPHAS, PKS):
            fv = fz["grids"].get(g, {}).get(pk)
            if fv is None or len(fv) != 3 or any(v is None for v in fv):
                raise Fail("grid", f"{ctx}: {g}/{pk} incomplete in the freeze")
            d = max(abs(fv[j] - grids[g][a][j]) for j in range(3))
            R["max_grid_abs_diff"] = max(R["max_grid_abs_diff"], d)
            if d > 1e-14:
                raise Fail("grid", f"{ctx}: {g}/{pk} loss differs by {d}")
    for s, (g, rule) in SELECTORS.items():
        f = fz["selectors"][s]
        if f["grid"] != g:
            raise Fail("selector", f"{ctx}: {s} recorded on grid {f['grid']}")
        a = sel_rule(grids[g], rule)
        if f["selected_alpha"] != a or f["selected_profile"] != PKS[ALPHAS.index(a)]:
            raise Fail("selector", f"{ctx}: {s} selected {f['selected_alpha']} but rule gives {a}")
    R["selectors_checked"] += 6
    for a, pk in zip(ALPHAS, PKS):
        pT = prof(z, I, a)
        c = check_sig(st, f"{ctx}/sig/final/{pk}", pT, yP, R)
        if c != fz["finals"][pk]:
            raise Fail("calibrator", f"{ctx}: final calibrator {pk} differs from the freeze")
        cut = design_cut(yP, apply_sig(c, pT))
        if repr(cut) != fz["thresholds"][pk]["cutoff_repr"] or cut != fz["thresholds"][pk]["cutoff"]:
            raise Fail("threshold", f"{ctx}: {pk} cutoff differs from the training design")
    if env.lane != "smart_transport":
        check_add_hgb(env, ctx, st, fz, m, yP, pos, R, bags)
        check_predictions_public(env, ctx, st, fz, m, R)
    R["contexts_checked"] += 1
    return fz


def check_add_hgb(env, ctx, st, fz, m, yP, pos, R, bags):
    P = m["P"]
    ac = [check_fit(env, ctx, st, f"ebm/add/clone/c{j}", c["D"], c["V"], "ebm", R, bags) for j, c in enumerate(m["cal"])]
    ap = check_fit(env, ctx, st, "ebm/add/parent", P, np.array([], int), "ebm", R, bags)
    for f in ac + [ap]:
        if f["trace"]["struct"]["n_pairs"] != 0:
            raise Fail("structure", f"{ctx}: additive model has pairs")
    raw = expit(pd.concat([c["held"] for c in ac]).set_index("row").loc[P].z_base.to_numpy())
    c = check_sig(st, f"{ctx}/sig/add/final", raw, yP, R)
    if c != fz["additive"]["final"] or repr(design_cut(yP, apply_sig(c, raw))) != fz["additive"]["threshold"]["cutoff_repr"]:
        raise Fail("threshold", f"{ctx}: additive calibrator/cutoff differs")
    rows = []
    for cand in range(4):
        for t, (tr, va) in enumerate(m["hgb"]):
            f = check_fit(env, ctx, st, f"hgb/tune/cand{cand}/t{t}", tr, va, "hgb", R)
            yv = env.y[f["held"].row.to_numpy()]
            p = f["held"].p.to_numpy()
            rows.append({"cand": cand, "pauc": float(roc_auc_score(yv, p, max_fpr=0.1)),
                         "ap": float(average_precision_score(yv, p)), "bce": bce(yv, p)})
    tab = pd.DataFrame(rows)
    means = [{"cand": int(k), "pauc": float(g.pauc.mean()), "ap": float(g.ap.mean()), "bce": float(g.bce.mean())}
             for k, g in tab.groupby("cand")]
    h4, hb = hgb_rule(means, "HGB4"), hgb_rule(means, "HGB4_BCE")
    if h4 != fz["hgb"]["HGB4"]["selected_candidate"] or hb != fz["hgb"]["HGB4_BCE"]["selected_candidate"]:
        raise Fail("selector", f"{ctx}: HGB selections differ from recomputed training-inner rules")
    distinct = sorted({h4, hb})
    if fz["hgb"]["distinct"] != distinct:
        raise Fail("selector", f"{ctx}: HGB distinct recipe set")
    for cand in distinct:
        hc = [check_fit(env, ctx, st, f"hgb/cand{cand}/clone/c{j}", c["D"], c["V"], "hgb", R) for j, c in enumerate(m["cal"])]
        check_fit(env, ctx, st, f"hgb/cand{cand}/parent", P, np.array([], int), "hgb", R)
        raw = pd.concat([c["held"] for c in hc]).set_index("row").loc[P].p.to_numpy()
        c = check_sig(st, f"{ctx}/sig/hgb/cand{cand}/final", raw, yP, R)
        f = fz["hgb"]["finals"][str(cand)]
        if c != f["final"] or repr(design_cut(yP, apply_sig(c, raw))) != f["threshold"]["cutoff_repr"]:
            raise Fail("threshold", f"{ctx}: HGB cand{cand} calibrator/cutoff differs")
    for cand in range(4):
        if cand not in distinct and (st / "fits" / f"hgb__cand{cand}__parent").exists():
            raise Fail("alias", f"{ctx}: an HGB recipe outside the selected set was fitted")
    R["hgb_same"] += int(len(distinct) == 1)


def check_pred_file(path, meta_p, keys, cal_params, cutoff, R):
    df = pd.read_parquet(path)
    if set(df.columns) & TARGET_LIKE or list(df.columns) != ["row_key", "raw", "calibrated", "policy_positive"]:
        raise Fail("schema", f"{path.name}: unexpected prediction columns")
    if df.row_key.tolist() != list(keys):
        raise Fail("row_order", f"{path.name}: prediction row order differs from the evaluation membership")
    raw, cal = df.raw.to_numpy(), df.calibrated.to_numpy()
    if not (np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all()):
        raise Fail("prediction", f"{path.name}: probabilities out of range")
    d = float(np.max(np.abs(apply_sig(cal_params, raw) - cal))) if len(raw) else 0.0
    R["max_calibrator_application_diff"] = max(R["max_calibrator_application_diff"], d)
    if d > 1e-12:
        raise Fail("prediction", f"{path.name}: calibrated values differ from frozen calibrator ({d})")
    if not np.array_equal(df.policy_positive.to_numpy(), cal >= cutoff):
        raise Fail("threshold", f"{path.name}: policy bits differ from the frozen cutoff")
    meta = rd(meta_p)
    if meta["sha256"] != fhash(path) or meta["raw_digest"] != float_digest(raw) or \
            meta["calibrated_digest"] != float_digest(cal) or meta["row_order_digest"] != ids_digest(np.array(list(keys), dtype=object)):
        raise Fail("prediction", f"{path.name}: metadata digests differ")
    R["prediction_files_checked"] += 1
    return df, meta


def check_profiles_algebra(dfs, name, R):

    p1, p0 = dfs["alpha_1p0"].raw.to_numpy(), dfs["alpha_0p0"].raw.to_numpy()
    z = logit(np.clip(p1, 1e-300, 1 - 1e-16)); I = z - logit(np.clip(p0, 1e-300, 1 - 1e-16))
    for a, pk in zip(ALPHAS[1:4], PKS[1:4]):
        d = float(np.max(np.abs(expit(z + (a - 1) * I) - dfs[pk].raw.to_numpy())))
        R["max_profile_algebra_diff"] = max(R["max_profile_algebra_diff"], d)
        if d > 1e-9:
            raise Fail("prediction", f"{name}: {pk} inconsistent with alpha 0/1 profiles ({d})")


def check_predictions_public(env, ctx, st, fz, m, R):
    keys = env.keys[m["E"]].astype(str).tolist()
    dfs, metas = {}, {}
    for pk in PKS:
        dfs[pk], metas[pk] = check_pred_file(st / "predictions" / f"{pk}.parquet", st / "predictions" / f"{pk}.json",
                                             keys, fz["finals"][pk], fz["thresholds"][pk]["cutoff"], R)
    check_profiles_algebra(dfs, ctx, R)
    _, metas["ADD_FIXED"] = check_pred_file(st / "predictions/ADD_FIXED.parquet", st / "predictions/ADD_FIXED.json", keys,
                                            fz["additive"]["final"], fz["additive"]["threshold"]["cutoff"], R)
    for c in fz["hgb"]["distinct"]:
        f = fz["hgb"]["finals"][str(c)]
        _, metas[f"HGB_cand{c}"] = check_pred_file(st / f"predictions/HGB_cand{c}.parquet",
                                                   st / f"predictions/HGB_cand{c}.json", keys, f["final"],
                                                   f["threshold"]["cutoff"], R)
    expect = {s: fz["selectors"][s]["selected_profile"] for s in SELECTORS}
    expect.update(GLOBAL="alpha_1p0", ADD_FIXED="ADD_FIXED", HGB4=f"HGB_cand{fz['hgb']['HGB4']['selected_candidate']}",
                  HGB4_BCE=f"HGB_cand{fz['hgb']['HGB4_BCE']['selected_candidate']}")
    refs = rd(st / "arm_refs.json")
    check_refs(refs, PUBLIC_ARMS, expect, metas, fhash(st / "context_freeze.json"), ctx, R)


def check_refs(refs, arms, expect, metas, fz_sha, ctx, R):
    if [r["arm"] for r in refs] != arms or len({r["arm"] for r in refs}) != len(arms):
        raise Fail("arm_ref", f"{ctx}: arm list/order differs or duplicated")
    for r in refs:
        pk = expect[r["arm"]]
        mm = metas[pk]
        if r["profile_key"] != pk or r["prediction_sha256"] != mm["sha256"] or r["raw_digest"] != mm["raw_digest"] or \
                r["calibrated_digest"] != mm["calibrated_digest"] or r["row_order_digest"] != mm["row_order_digest"] or \
                r["cutoff"] != mm["cutoff_repr"]:
            raise Fail("arm_ref", f"{ctx}: arm {r['arm']} does not reference its frozen profile {pk}")
        if r.get("selector_freeze_sha256") not in (fz_sha, None) or (r["arm"] in SELECTORS and r["selector_freeze_sha256"] != fz_sha):
            raise Fail("arm_ref", f"{ctx}: arm {r['arm']} bound to a different freeze")
        R["arm_refs_checked"] += 1


def check_smart_scoring(env, R):
    f1p = env.root / "freezes/F1_smart_transport.json"
    f1 = rd(f1p)
    refs = rd(env.root / "private/smart_transport/arm_refs.json")
    keys = [f"smart_external:{i}" for i in range(env.cfg["datasets"]["smart_transport"]["evaluation_rows"])]
    inv = rd(REPO / "docs/results/smart_validation_v4/external/export_inventory.json")
    for rep in (2027, 2028, 2029):
        ctx = f"smart_transport/full/r{rep}"
        st = ctx_store(env, ctx)
        if fhash(st / "context_freeze.json") != f1["contexts"][ctx]["freeze_sha256"]:
            raise Fail("artifact_hash", f"{ctx}: freeze changed after F1")
        fz = rd(st / "context_freeze.json")
        dfs, metas = {}, {}
        for pk in PKS:
            dfs[pk], metas[pk] = check_pred_file(st / f"predictions/{pk}.parquet", st / f"predictions/{pk}.json", keys,
                                                 fz["finals"][pk], fz["thresholds"][pk]["cutoff"], R)
        check_profiles_algebra(dfs, ctx, R)
        for arm in ("ADD_F", "HGB4_F"):
            e = next(x for x in inv["exports"] if x["arm"] == arm and x["repeat"] == rep)
            p = REPO / "artifacts/smart_validation/v4" / e["path"]
            if fhash(p) != e["sha256"]:
                raise Fail("arm_ref", f"{arm} r{rep}: reused control bytes differ from the sealed v4 inventory")
            df = pd.read_parquet(p)
            metas[f"v4:{arm}:r{rep}"] = {"sha256": e["sha256"], "raw_digest": float_digest(df.raw),
                                         "calibrated_digest": float_digest(df.calibrated),
                                         "row_order_digest": ids_digest(np.array(keys, dtype=object)),
                                         "cutoff_repr": e["cutoff_repr"]}
        expect = {s: fz["selectors"][s]["selected_profile"] for s in SELECTORS}
        expect.update(GLOBAL="alpha_1p0", ADD_F=f"v4:ADD_F:r{rep}", HGB4_F=f"v4:HGB4_F:r{rep}")
        check_refs([r for r in refs if r["context_id"] == ctx], SMART_ARMS, expect, metas,
                   fhash(st / "context_freeze.json"), ctx, R)


def check_registry(env, ctxs):
    for k in ("ebm", "hgb", "sigmoid"):
        if len(set(env.registry[k])) != len(env.registry[k]):
            raise Fail("registry", f"duplicate {k} identity in registry")
    per = {"ebm": 13 if env.lane == "smart_transport" else 17, "sigmoid": 35 if env.lane == "smart_transport" else 40,
           "hgb": 0 if env.lane == "smart_transport" else 28}
    for k, n in per.items():
        if len(env.registry[k]) != n * len(ctxs):
            raise Fail("registry", f"{k} registry size {len(env.registry[k])} != {n * len(ctxs)}")


def lane_ctxs(lane):
    if lane == "smart_transport":
        return [f"smart_transport/full/r{r}" for r in (2027, 2028, 2029)]
    return [f"{lane}/{c}" for r in (2027, 2028, 2029) for f in range(5)
            for c in (f"full/r{r}/f{f}", f"half/r{r}/f{f}/h0", f"half/r{r}/f{f}/h1")]


def new_R():
    return {"contexts_checked": 0, "fits_checked": 0, "bags_checked": 0, "non_first_fold_bags": 0,
            "sigmoids_checked": 0, "selectors_checked": 0, "arm_refs_checked": 0, "prediction_files_checked": 0,
            "hgb_same": 0, "max_platt_gradient": 0.0, "max_grid_abs_diff": 0.0,
            "max_calibrator_application_diff": 0.0, "max_profile_algebra_diff": 0.0, "_bagcache": {}}


def _ctx_job(args):
    lane, ctx = args
    env = Env(lane)
    R = new_R()
    try:
        check_context(env, ctx, R)
        R.pop("_bagcache")
        return {"ctx": ctx, "ok": True, **R}
    except Fail as e:
        return {"ctx": ctx, "ok": False, "code": e.code, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"ctx": ctx, "ok": False, "code": "checker_exception", "error": f"{type(e).__name__}: {e}"}


def full_check(lane, procs):
    t0 = time.time()
    env = Env(lane)
    ctxs = lane_ctxs(lane)
    out = {"lane": lane, "checker_sha256": fhash(Path(__file__)), "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    check_registry(env, ctxs)
    present = [c for c in ctxs if (ctx_store(env, c) / "context_freeze.json").exists()]
    out["contexts_required"], out["contexts_with_freeze"] = len(ctxs), len(present)
    if lane != "smart_transport":
        R0 = {}
        check_partitions(env, set(ctxs), R0)
        out.update(R0)
    with ProcessPoolExecutor(max_workers=procs) as ex:
        res = list(ex.map(_ctx_job, [(lane, c) for c in present]))
    agg = new_R(); agg.pop("_bagcache")
    for r in res:
        if r["ok"]:
            for k in agg:
                agg[k] = max(agg[k], r[k]) if k.startswith("max_") else agg[k] + r[k]
    out["aggregate"] = agg
    out["context_results"] = [{k: v for k, v in r.items() if k in ("ctx", "ok", "code", "error")} for r in res]
    out["failures"] = [r for r in out["context_results"] if not r["ok"]]
    if lane == "smart_transport" and (env.root / "private/smart_transport/arm_refs.json").exists():
        R = new_R()
        try:
            check_smart_scoring(env, R)
            out["smart_scoring"] = {k: v for k, v in R.items() if k != "_bagcache"}
        except Fail as e:
            out["failures"].append({"ctx": "smart_transport/scoring", "ok": False, "code": e.code, "error": str(e)})
    out["integrity_pass"] = not out["failures"]
    out["scientific_matrix_complete_contexts"] = len(present) == len(ctxs) and not out["failures"]
    out["evaluation_labels_read"] = False
    out["models_fitted"] = 0
    out["seconds"] = time.time() - t0
    return out



CORRUPTIONS = ["held_row_in_ancestor", "opposite_half_row", "swapped_category_map", "wrong_source_hash",
               "invalid_stopping_bag", "alpha1_profile_altered", "changed_row_order", "modified_cutoff",
               "missing_loss_cell", "selector_wrong_grid", "foreign_baseline_reference", "target_in_manifest",
               "duplicated_registry_key", "swapped_feature_order", "artifact_changed_after_freeze", "missing_half"]
EXPECT = {"held_row_in_ancestor": "ancestry", "opposite_half_row": "ancestry", "swapped_category_map": "encoder",


          "wrong_source_hash": "membership", "invalid_stopping_bag": "bags", "alpha1_profile_altered": "prediction",
          "changed_row_order": "row_order", "modified_cutoff": "threshold", "missing_loss_cell": "grid",
          "selector_wrong_grid": "selector", "foreign_baseline_reference": "arm_ref", "target_in_manifest": "schema",
          "duplicated_registry_key": "registry", "swapped_feature_order": "schema",
          "artifact_changed_after_freeze": "artifact_hash", "missing_half": "missing_context"}


def scratch_env(lane, ctx, tmp):

    sroot = Path(tmp) / "root"
    shutil.copytree(ROOT / "intake" / lane, sroot / "intake" / lane, ignore=shutil.ignore_patterns("bags"))
    src = ROOT / "private" / lane / "contexts" / ctx.split("/", 1)[1]
    dst = sroot / "private" / lane / "contexts" / ctx.split("/", 1)[1]
    shutil.copytree(src, dst)
    return sroot, dst


def run_one(lane, ctx, name):
    with tempfile.TemporaryDirectory() as tmp:
        sroot, st = scratch_env(lane, ctx, tmp)
        priv = sroot / "intake" / lane / "private"
        ir_p = sroot / "intake" / lane / "intake_receipt.json"
        ir = rd(ir_p)

        def rehash_memb(tab):
            tab.to_parquet(priv / "memberships.parquet", index=False)
            ir["memberships_sha256"] = fhash(priv / "memberships.parquet")
            ir_p.write_text(json.dumps(ir))

        def fzedit(fn):
            p = st / "context_freeze.json"
            os.chmod(p, 0o644)
            f = rd(p); fn(f); p.write_text(json.dumps(f))

        tab = pd.read_parquet(priv / "memberships.parquet")
        sub = tab.ctx == ctx
        if name == "held_row_in_ancestor":
            i = tab.index[sub & (tab.cal_fold == 0)][0]
            tab.loc[i, "inner_j0"] = 0
            rehash_memb(tab)
        elif name == "opposite_half_row":
            i = tab.index[sub & (tab.role == "opposite_half")][0]
            tab.loc[i, "role"] = "train"
            tab.loc[i, "cal_fold"] = 0
            rehash_memb(tab)
        elif name == "swapped_category_map":
            p = next((st / "fits/ebm__main__parent").glob("attempt_*/encoder.json"))
            e = rd(p); j = next(k for k, v in e["nominal"].items() if len(v["retained"]) >= 2) if e["nominal"] else None
            if j is None:
                return {"name": name, "applicable": False}
            r = e["nominal"][j]["retained"]; r[0], r[1] = r[1], r[0]
            p.write_text(json.dumps(e))
            comp_p = st / "fits/ebm__main__parent/completion.json"
            comp = rd(comp_p); comp["files"]["encoder.json"] = fhash(p); comp_p.write_text(json.dumps(comp))
        elif name == "wrong_source_hash":
            ir["source_sha256"] = "0" * 64
            ir["source"]["members"][ir["primary_member"]]["sha256"] = "0" * 64
            ir_p.write_text(json.dumps(ir))
        elif name == "invalid_stopping_bag":
            p = next((st / "fits/ebm__main__clone__c0").glob("attempt_*/trace.json"))
            t = rd(p); t["bag_chosen"] = [1] + t["bag_chosen"][1:]; p.write_text(json.dumps(t))
            comp_p = st / "fits/ebm__main__clone__c0/completion.json"
            comp = rd(comp_p); comp["files"]["trace.json"] = fhash(p); comp_p.write_text(json.dumps(comp))
        elif name == "alpha1_profile_altered":
            p = st / "predictions/alpha_1p0.parquet"
            df = pd.read_parquet(p); df.loc[0, "raw"] = min(1.0, df.loc[0, "raw"] + 1e-6); df.to_parquet(p, index=False)
            m = rd(st / "predictions/alpha_1p0.json"); m["sha256"] = fhash(p)
            m["raw_digest"] = float_digest(df.raw); (st / "predictions/alpha_1p0.json").write_text(json.dumps(m))
        elif name == "changed_row_order":
            p = st / "predictions/alpha_0p5.parquet"
            pd.read_parquet(p).iloc[::-1].reset_index(drop=True).to_parquet(p, index=False)
        elif name == "modified_cutoff":
            fzedit(lambda f: f["thresholds"]["alpha_0p75"].update(cutoff=f["thresholds"]["alpha_0p75"]["cutoff"] * 0.5,
                                                                  cutoff_repr=repr(f["thresholds"]["alpha_0p75"]["cutoff"] * 0.5)))
        elif name == "missing_loss_cell":
            fzedit(lambda f: f["grids"]["NEST_CAL"]["alpha_0p5"].__setitem__(1, None))
        elif name == "selector_wrong_grid":
            fzedit(lambda f: f["selectors"]["NEST_CAL_MIN"].update(grid="LEGACY_CAL"))
        elif name == "foreign_baseline_reference":
            refs = rd(st / "arm_refs.json")
            add = next(r for r in refs if r["arm"] == "ADD_FIXED")
            for r in refs:
                if r["arm"] == "HGB4":
                    for k in ("profile_key", "prediction_path", "prediction_sha256", "raw_digest", "calibrated_digest", "cutoff"):
                        r[k] = add[k]
            (st / "arm_refs.json").write_text(json.dumps(refs))
        elif name == "target_in_manifest":
            ir["features"] = ir["features"][:-1] + ["readmitted" if lane == "diabetes" else "NSP"]
            ir_p.write_text(json.dumps(ir))
        elif name == "duplicated_registry_key":
            rg_p = sroot / "intake" / lane / "registry.json"
            rg = rd(rg_p); rg["ebm"].append(rg["ebm"][0]); rg_p.write_text(json.dumps(rg))
        elif name == "swapped_feature_order":
            f = ir["features"]; f[0], f[1] = f[1], f[0]; ir_p.write_text(json.dumps(ir))
        elif name == "artifact_changed_after_freeze":
            p = next((st / "fits/ebm__main__parent").glob("attempt_*/model.joblib"))
            b = bytearray(p.read_bytes()); b[-1] ^= 1; p.write_bytes(bytes(b))
        elif name == "missing_half":
            shutil.rmtree(st)
        env = None
        try:
            env = Env(lane, sroot)
            if name in ("duplicated_registry_key",):
                check_registry(env, lane_ctxs(lane))
            if name in ("wrong_source_hash",):
                check_partitions(env, {ctx}, {})
            R = new_R()
            check_context(env, ctx, R, bags=(name == "invalid_stopping_bag"))
            return {"name": name, "rejected": False, "expected_code": EXPECT[name]}
        except Fail as e:
            return {"name": name, "rejected": True, "code": e.code, "expected_code": EXPECT[name],
                    "as_intended": e.code == EXPECT[name], "reason": str(e)[:300]}


def corruption(lane):
    ctx = next(c for c in lane_ctxs(lane) if "/half/" in c and
               (ROOT / "private" / lane / "contexts" / c.split("/", 1)[1] / "arm_refs.json").exists())
    with tempfile.TemporaryDirectory() as tmp:
        sroot, _ = scratch_env(lane, ctx, tmp)
        R = new_R()
        try:
            check_context(Env(lane, sroot), ctx, R, bags=True)
            clean = {"pass": True}
        except Fail as e:
            clean = {"pass": False, "reason": str(e)}
    res = [run_one(lane, ctx, n) for n in CORRUPTIONS] if clean["pass"] else []
    return {"lane": lane, "ctx": ctx, "clean_control_pass": clean["pass"], "clean_control": clean, "results": res,
            "all_rejected_as_intended": bool(res) and all(r.get("as_intended") for r in res if r.get("applicable", True)),
            "checker_sha256": fhash(Path(__file__)), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}



SMART_CORRUPTIONS = {"held_row_in_ancestor": "membership", "invalid_stopping_bag": "bags",
                     "alpha1_profile_altered": "prediction", "changed_row_order": "row_order",
                     "modified_cutoff": "threshold", "missing_loss_cell": "grid", "selector_wrong_grid": "selector",
                     "foreign_baseline_reference": "arm_ref", "duplicated_registry_key": "registry",
                     "artifact_changed_after_freeze": "artifact_hash", "freeze_changed_after_F1": "artifact_hash",
                     "missing_context": "missing_context"}


def smart_one(name):
    ctx = "smart_transport/full/r2028"
    with tempfile.TemporaryDirectory() as tmp:
        sroot = Path(tmp) / "root"
        shutil.copytree(ROOT / "intake/smart_transport", sroot / "intake/smart_transport", ignore=shutil.ignore_patterns("bags"))
        shutil.copytree(ROOT / "private/smart_transport", sroot / "private/smart_transport",
                        ignore=shutil.ignore_patterns("seal", "exports"))
        (sroot / "freezes").mkdir()
        shutil.copyfile(ROOT / "freezes/F1_smart_transport.json", sroot / "freezes/F1_smart_transport.json")
        st = sroot / "private/smart_transport/contexts/full/r2028"

        def fzedit(fn):
            q = st / "context_freeze.json"; os.chmod(q, 0o644); f = rd(q); fn(f); q.write_text(json.dumps(f))

        if name == "held_row_in_ancestor":
            m = rd(st / "memberships.json"); m["cal"][0]["inner_W"][0].append(m["cal"][0]["V"][0])
            (st / "memberships.json").write_text(json.dumps(m))
        elif name == "invalid_stopping_bag":
            q = next((st / "fits/ebm__main__clone__c0").glob("attempt_*/trace.json"))
            t = rd(q); t["bag_chosen"] = [1] + t["bag_chosen"][1:]; q.write_text(json.dumps(t))
            cp = st / "fits/ebm__main__clone__c0/completion.json"; c = rd(cp); c["files"]["trace.json"] = fhash(q)
            cp.write_text(json.dumps(c))
        elif name == "alpha1_profile_altered":
            q = st / "predictions/alpha_1p0.parquet"; df = pd.read_parquet(q)
            df.loc[0, "raw"] = min(1.0, df.loc[0, "raw"] + 1e-6); df.to_parquet(q, index=False)
            m = rd(st / "predictions/alpha_1p0.json"); m["sha256"] = fhash(q); m["raw_digest"] = float_digest(df.raw)
            (st / "predictions/alpha_1p0.json").write_text(json.dumps(m))
        elif name == "changed_row_order":
            q = st / "predictions/alpha_0p5.parquet"
            pd.read_parquet(q).iloc[::-1].reset_index(drop=True).to_parquet(q, index=False)
        elif name == "modified_cutoff":
            fzedit(lambda f: f["thresholds"]["alpha_0p75"].update(cutoff=f["thresholds"]["alpha_0p75"]["cutoff"] * 0.5,
                                                                  cutoff_repr=repr(f["thresholds"]["alpha_0p75"]["cutoff"] * 0.5)))
        elif name == "missing_loss_cell":
            fzedit(lambda f: f["grids"]["NEST_CAL"]["alpha_0p5"].__setitem__(1, None))
        elif name == "selector_wrong_grid":
            fzedit(lambda f: f["selectors"]["NEST_CAL_MIN"].update(grid="LEGACY_CAL"))
        elif name == "foreign_baseline_reference":
            q = sroot / "private/smart_transport/arm_refs.json"; refs = rd(q)
            h = next(r for r in refs if r["context_id"] == ctx and r["arm"] == "HGB4_F")
            for r in refs:
                if r["context_id"] == ctx and r["arm"] == "ADD_F":
                    for k in ("prediction_path", "prediction_sha256", "raw_digest", "calibrated_digest", "cutoff"):
                        r[k] = h[k]
            q.write_text(json.dumps(refs))
        elif name == "duplicated_registry_key":
            q = sroot / "intake/smart_transport/registry.json"; rg = rd(q); rg["ebm"].append(rg["ebm"][0]); q.write_text(json.dumps(rg))
        elif name == "artifact_changed_after_freeze":
            q = next((st / "fits/ebm__main__parent").glob("attempt_*/model.joblib"))
            b = bytearray(q.read_bytes()); b[-1] ^= 1; q.write_bytes(bytes(b))
        elif name == "freeze_changed_after_F1":
            fzedit(lambda f: f.update(utc="1999-01-01T00:00:00Z"))
        elif name == "missing_context":
            shutil.rmtree(st)
        try:
            env = Env("smart_transport", sroot)
            check_registry(env, lane_ctxs("smart_transport"))
            if name != "freeze_changed_after_F1":
                check_context(env, ctx, new_R(), bags=(name == "invalid_stopping_bag"))
            check_smart_scoring(env, new_R())
            return {"name": name, "rejected": False, "expected_code": SMART_CORRUPTIONS[name]}
        except Fail as e:
            return {"name": name, "rejected": True, "code": e.code, "expected_code": SMART_CORRUPTIONS[name],
                    "as_intended": e.code == SMART_CORRUPTIONS[name], "reason": str(e)[:300]}


def smart_corruption():
    env = Env("smart_transport")
    try:
        check_context(env, "smart_transport/full/r2028", new_R(), bags=True)
        check_smart_scoring(env, new_R())
        clean = {"pass": True}
    except Fail as e:
        clean = {"pass": False, "reason": str(e)}
    res = [smart_one(n) for n in SMART_CORRUPTIONS] if clean["pass"] else []
    return {"lane": "smart_transport", "ctx": "smart_transport/full/r2028", "clean_control_pass": clean["pass"],
            "clean_control": clean, "results": res,
            "all_rejected_as_intended": bool(res) and all(r.get("as_intended") for r in res),
            "checker_sha256": fhash(Path(__file__)), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--corruption", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    out_dir = ROOT / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.corruption:
        r = smart_corruption() if a.lane == "smart_transport" else corruption(a.lane)
        (out_dir / f"corruption_{a.lane}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "results"}), [(x["name"], x.get("code")) for x in r["results"]])
        sys.exit(0 if r["all_rejected_as_intended"] and r["clean_control_pass"] else 1)
    r = full_check(a.lane, a.procs)
    (out_dir / f"check_{a.lane}.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: v for k, v in r.items() if k not in ("context_results",)}, default=float)[:3000])
    sys.exit(0 if r["integrity_pass"] else 1)
