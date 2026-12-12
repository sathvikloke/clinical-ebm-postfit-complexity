







from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_public_selection_v8 import common as C

ALPHA_OF = dict(C.ALPHA_OF)


class ProvenanceError(RuntimeError):
    pass


def profile_raw(z, I, alpha):

    a = float(alpha)
    s = np.array(z, dtype=np.float64, copy=True) if a == 1.0 else z + (a - 1.0) * I
    if not np.isfinite(s).all():
        raise ProvenanceError("nonfinite attenuated score")
    return expit(s)


class Intake:


    def __init__(self, root: Path, expected: dict | None = None):
        self.root = Path(root)
        d = self.root / "intake/diabetes/private"
        cp, mp = d / "cohort.parquet", d / "memberships.parquet"
        if expected:
            for p, h in ((cp, expected.get("cohort")), (mp, expected.get("memberships"))):
                if h is not None and C.filehash(p) != h:
                    raise ProvenanceError(f"intake file changed: {p.name}")
        self.y = pd.read_parquet(cp, columns=["y"]).y.to_numpy(np.int64)
        self.mem = pd.read_parquet(mp)
        self.cohort_sha256 = C.filehash(cp)
        self.memberships_sha256 = C.filehash(mp)

    def contexts(self):
        return sorted(self.mem.ctx.unique())


def store_of(root: Path, ctx: str) -> Path:
    return Path(root) / "private/diabetes/contexts" / ctx.split("/", 1)[1]


def held(store: Path, role: str) -> tuple[pd.DataFrame, dict]:
    p = store / "fits" / role.replace("/", "__")
    comp = json.loads((p / "completion.json").read_text())
    if comp.get("identity", {}).get("role") != role:
        raise ProvenanceError(f"completion role mismatch for {role}")
    f = p / comp["attempt"] / "held.parquet"
    h = C.filehash(f)
    if h != comp["files"]["held.parquet"]:
        raise ProvenanceError(f"held.parquet hash differs from completion record: {role}")
    return pd.read_parquet(f), {"role": role, "attempt": comp["attempt"], "path": C.rel(f), "sha256": h,
                                "identity_digest": comp["identity_digest"]}


def panel(store: Path, roles, rows, cols) -> tuple[pd.DataFrame, list]:

    parts, prov = [], []
    for r in roles:
        df, pv = held(store, r)
        if df.columns[0] != "row" or not set(cols) <= set(df.columns):
            raise ProvenanceError(f"unexpected held columns {list(df.columns)} for {r}")
        pv["columns"] = list(df.columns)
        parts.append(df[["row", *cols]])
        prov.append(pv)
    df = pd.concat(parts, ignore_index=True)
    rows = np.asarray(rows, np.int64)
    if df.row.duplicated().any():
        raise ProvenanceError("duplicate rows in held panel")
    have, need = set(df.row.astype(np.int64).tolist()), set(rows.tolist())
    if have - need:
        raise ProvenanceError("foreign rows in held panel")
    if need - have:
        raise ProvenanceError("missing rows in held panel")
    out = df.set_index("row").loc[rows]
    for c in cols:
        if not np.isfinite(out[c].to_numpy(np.float64)).all():
            raise ProvenanceError(f"nonfinite held score {c}")
    return out, prov


def context_inputs(intake: Intake, root: Path, ctx: str) -> dict:

    st = store_of(root, ctx)
    m = intake.mem[intake.mem.ctx == ctx]
    rows = m.row.to_numpy(np.int64)
    role = m.role.to_numpy()
    cf = m.cal_fold.to_numpy()
    P = np.sort(rows[role == "train"])
    V = {j: np.sort(rows[cf == j]) for j in range(3)}
    D = {j: np.sort(rows[(role == "train") & (cf != j)]) for j in range(3)}
    for j in range(3):
        if not np.isin(V[j], P).all():
            raise ProvenanceError("held calibration fold contains non-training rows")
    prov = []
    main, pv = panel(st, [f"ebm/main/clone/c{j}" for j in range(3)], P, ["z_base", "I_raw"]); prov += pv
    add, pv = panel(st, [f"ebm/add/clone/c{j}" for j in range(3)], P, ["z_base"]); prov += pv
    nested = {}
    for j in range(3):
        nested[j], pv = panel(st, [f"ebm/main/nest/c{j}/w{k}" for k in range(3)], D[j], ["z_base", "I_raw"])
        prov += pv
    fz = json.loads((st / "context_freeze.json").read_text())
    hgb = {}
    for c in fz["hgb"]["distinct"]:
        hgb[int(c)], pv = panel(st, [f"hgb/cand{c}/clone/c{j}" for j in range(3)], P, ["p"]); prov += pv
    sig = {}
    for p in sorted((st / "sigmoids").glob("*.json")):
        s = json.loads(p.read_text())
        sig[s["key"]] = {"record": s, "path": C.rel(p), "sha256": C.filehash(p)}
    ids = {}

    def put(key, raw, rws, kind, meta):
        if key not in sig:
            raise ProvenanceError(f"missing saved sigmoid {key}")
        y = intake.y[rws]
        s = sig[key]["record"]
        if s["identity"]["raw"] != C.float_digest(raw):
            raise ProvenanceError(f"raw digest mismatch {key}")
        if s["identity"]["y"] != C.digest([int(v) for v in y]):
            raise ProvenanceError(f"label digest mismatch {key}")
        ids[key] = {"key": key, "ctx": ctx, "kind": kind, "raw": np.asarray(raw, np.float64), "y": y,
                    "rows_digest": C.ids_digest(rws), "raw_digest": s["identity"]["raw"],
                    "y_digest": s["identity"]["y"], "a0": float(s["calibrator"]["a_"]),
                    "b0": float(s["calibrator"]["b_"]), "sigmoid_path": sig[key]["path"],
                    "sigmoid_sha256": sig[key]["sha256"], **meta}

    zb, Ir = main.z_base.to_numpy(np.float64), main.I_raw.to_numpy(np.float64)
    pos = {int(r): i for i, r in enumerate(P)}
    for j in range(3):
        idd = np.array([pos[int(r)] for r in D[j]])
        nz, nI = nested[j].z_base.to_numpy(np.float64), nested[j].I_raw.to_numpy(np.float64)
        for pk in C.PROFILE_KEYS:
            a = ALPHA_OF[pk]
            put(f"{ctx}/sig/legacy/c{j}/{pk}", profile_raw(zb[idd], Ir[idd], a), D[j], "legacy",
                {"fold": j, "profile": pk})
            put(f"{ctx}/sig/nest/c{j}/{pk}", profile_raw(nz, nI, a), D[j], "nest", {"fold": j, "profile": pk})
    for pk in C.PROFILE_KEYS:
        put(f"{ctx}/sig/final/{pk}", profile_raw(zb, Ir, ALPHA_OF[pk]), P, "final", {"profile": pk})
    put(f"{ctx}/sig/add/final", expit(add.z_base.to_numpy(np.float64)), P, "add", {"profile": "ADD_FIXED"})
    for c, t in hgb.items():
        put(f"{ctx}/sig/hgb/cand{c}/final", t.p.to_numpy(np.float64), P, "hgb", {"profile": f"HGB_cand{c}"})
    extra = set(sig) - set(ids)
    if extra:
        raise ProvenanceError(f"unexpected saved sigmoids {sorted(extra)}")
    return {"ctx": ctx, "store": st, "P": P, "V": V, "D": D, "main": main, "add": add, "nested": nested,
            "hgb": hgb, "freeze": fz, "freeze_sha256": C.filehash(st / "context_freeze.json"),
            "ids": ids, "held_provenance": prov}
