from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C


def ids_digest_v8(a) -> str:
    return C.digest({"int": [int(x) for x in np.asarray(a)]})


def array_digest_smart(a) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


class Hasher:
    def __init__(self):
        self.cache = {}

    def __call__(self, p) -> str:
        k = str(Path(p).resolve())
        if k not in self.cache:
            self.cache[k] = C.filehash(p)
        return self.cache[k]


class StudyIndex:
    def __init__(self, root: Path, repo_relative: bool):
        self.root, self.repo_relative = root, repo_relative
        self.by = {e["path"]: e["sha256"] for e in C.read(root / "ARTIFACT_INDEX.json")["artifacts"]}

    def lookup(self, path: Path):
        p = Path(path).resolve()
        key = str(p.relative_to(C.REPO)) if self.repo_relative else str(p.relative_to(self.root.resolve()))
        return self.by.get(key)


def v8_indices() -> dict:
    out = {}
    for lane in ("arrhythmia", "ctg", "diabetes", "smart_transport"):
        act = C.read(C.V8_ROOT / f"recovery_a1/closures/{lane}/ACTIVE.json")
        gen = C.REPO / act["generation"]
        if C.filehash(gen / "F2.json") != act["F2_sha256"]:
            raise C.IntegrityError(f"{lane}: F2 differs from ACTIVE")
        f2 = C.read(gen / "F2.json")
        if C.filehash(gen / "ARTIFACT_INDEX.json") != f2["artifact_index_sha256"]:
            raise C.IntegrityError(f"{lane}: F2 does not bind its artifact index")
        idx = StudyIndex(gen, True)
        idx.receipt = {"generation": act["generation"], "status": act["status"], "F2_sha256": act["F2_sha256"],
                       "artifact_index_sha256": f2["artifact_index_sha256"]}
        out[lane] = idx
    return out


def train_rows(reg_row, hasher) -> tuple[np.ndarray, np.ndarray]:
    p = C.REPO / reg_row["train_inputs_path"]
    if hasher(p) != reg_row["train_inputs_sha256"]:
        raise C.IntegrityError(f"{reg_row['context_id']}: train_inputs hash differs from registry")
    df = pd.read_parquet(p, columns=["row", "cal_fold"])
    return df.row.to_numpy(np.int64), df.cal_fold.to_numpy(np.int64)


def _rec(ctx, block, lane, role, kind, path, recorded, actual, checks, extra=None):
    ok = recorded is not None and actual == recorded and all(v is not False for v in checks.values())
    r = {"context_id": ctx, "block": block, "lane": lane, "role": role, "file_kind": kind,
         "path": C.rel(path) if path is not None and Path(path).exists() else (str(path) if path else None),
         "bytes": int(os.path.getsize(path)) if path is not None and Path(path).exists() else None,
         "recorded_sha256": recorded, "actual_sha256": actual, "hash_match": bool(ok)}
    r.update({f"check_{k}": v for k, v in checks.items()})
    if extra:
        r.update(extra)
    return r


def v8_context(reg, idxs, hasher) -> list:
    ctx, block = reg["context_id"], reg["block"]
    store = C.REPO / reg["v8_store"]
    idx = idxs[block]
    fz = C.read(store / "context_freeze.json")
    rows, cal = train_rows(reg, hasher)
    T = np.sort(rows)
    if C.digest({"int": [int(x) for x in T]}) != reg["train_rows_digest"]:
        raise C.IntegrityError(f"{ctx}: train rows digest differs")
    out = []
    pc = store / "fits/ebm__main__parent/completion.json"
    comp = C.read(pc)
    mp = store / "fits/ebm__main__parent" / comp["attempt"] / "model.joblib"
    h = hasher(mp)
    checks = {"completion_in_sealed_index": idx.lookup(pc) == hasher(pc),
              "model_in_sealed_index": idx.lookup(mp) == h,
              "context_freeze_binds": fz["models"]["main_parent"] == h,
              "registry_binds": reg["parent_model_sha256"] == h,
              "identity_role": comp["identity"]["role"] == "ebm/main/parent" and comp["identity"]["ctx"] == ctx,
              "identity_fit_rows_equal_T": comp["identity"]["fit_rows"] == reg["train_rows_digest"]}
    out.append(_rec(ctx, block, reg["lane"], "final_parent", "model", mp, comp["files"]["model.joblib"], h, checks,
                    {"attempt": comp["attempt"]}))
    if "encoder.json" in comp["files"]:
        ep = mp.parent / "encoder.json"
        out.append(_rec(ctx, block, reg["lane"], "final_parent", "encoder", ep, comp["files"]["encoder.json"],
                        hasher(ep), {"in_sealed_index": idx.lookup(ep) == hasher(ep),
                                     "registry_binds": reg.get("encoder_sha256") == hasher(ep),
                                     "freeze_digest_binds": C.read(ep)["digest"] == fz["encoders"]["main_parent"]}))
    for j in range(3):
        cp = store / f"fits/ebm__main__clone__c{j}/completion.json"
        cc = C.read(cp)
        cm = store / f"fits/ebm__main__clone__c{j}" / cc["attempt"] / "model.joblib"
        ch = hasher(cm)
        V = np.sort(rows[cal == j])
        D = np.setdiff1d(T, V)
        idn = cc["identity"]
        checks = {"completion_in_sealed_index": idx.lookup(cp) == hasher(cp),
                  "model_in_sealed_index": idx.lookup(cm) == ch,
                  "context_freeze_binds": fz["models"]["main_clones"][j] == ch,
                  "identity_role": idn["role"] == f"ebm/main/clone/c{j}" and idn["ctx"] == ctx,
                  "held_rows_equal_Vj": idn["held_rows"] == ids_digest_v8(V) == reg["cal_fold_digests"][j],
                  "fit_rows_equal_T_minus_Vj": idn["fit_rows"] == ids_digest_v8(D)}
        out.append(_rec(ctx, block, reg["lane"], f"clone_c{j}", "model", cm, cc["files"]["model.joblib"], ch, checks,
                        {"attempt": cc["attempt"], "n_fit": int(len(D)), "n_held": int(len(V))}))
        if "encoder.json" in cc["files"]:
            ep = cm.parent / "encoder.json"
            out.append(_rec(ctx, block, reg["lane"], f"clone_c{j}", "encoder", ep, cc["files"]["encoder.json"],
                            hasher(ep), {"in_sealed_index": idx.lookup(ep) == hasher(ep)}))
    return out


def dev_context(reg, man, v6idx, v5idx, hasher) -> list:
    ctx = reg["context_id"]
    pid = ctx.split("/", 1)[1]
    m = man[pid]
    rows, cal = train_rows(reg, hasher)
    T = np.sort(rows)
    if array_digest_smart(T) != reg["train_rows_digest"]:
        raise C.IntegrityError(f"{ctx}: train rows digest differs")
    out = []
    if m["model_path"] is None:
        pc = C.V6_ROOT / "private/parents" / pid / "parent/completion.json"
        comp = C.read(pc)
        mp = pc.parent / comp["attempt"] / "model.joblib"
        recorded = comp["files"]["model.joblib"]
        h = hasher(mp)
        checks = {"completion_in_sealed_index": v6idx.lookup(pc) == hasher(pc),
                  "model_in_sealed_index": v6idx.lookup(mp) == h,
                  "identity_rows_equal_T": comp["identity"]["rows"] == reg["train_rows_digest"]}
        src = "v6_completed_parent_receipt"
    else:
        mp = C.REPO / m["model_path"]
        recorded = m["model_sha256"]
        h = hasher(mp)
        checks = {}
        if m.get("source_completion"):
            sc = C.REPO / m["source_completion"]
            checks["source_completion_hash"] = hasher(sc) == m["source_completion_sha256"]
            checks["source_completion_binds_model"] = C.read(sc).get("files", {}).get("model.joblib") == h
        checks["membership_rows_equal_T"] = m["membership"]["train_rows_digest"] == reg["train_rows_digest"]
        src = "v6_source_manifest_model_path"
    checks["registry_binds"] = reg["parent_model_sha256"] == h
    out.append(_rec(ctx, "smart_development", reg["lane"], "final_parent", "model", mp, recorded, h, checks,
                    {"resolution": src, "category": m["category"]}))
    for j in range(3):
        key = f"c{j}"
        if m["category"] == "reuse_parent_reuse_v5_clones_and_profiles":
            cp = C.V5_ROOT / m["v5_clones"][key]["completion"]
            cpre = {"completion_manifest_hash": hasher(cp) == m["v5_clones"][key]["completion_sha256"],
                    "completion_in_sealed_index": v5idx.lookup(cp) == hasher(cp)}
            index = v5idx
            res = "v5_clones_via_v6_manifest"
        else:
            cp = C.V6_ROOT / "private/clones" / pid / key / "completion.json"
            cpre = {"completion_in_sealed_index": v6idx.lookup(cp) == hasher(cp)}
            index = v6idx
            res = "v6_completed_clone_receipt"
        cc = C.read(cp)
        cm = cp.parent / cc["attempt"] / "model.joblib"
        ch = hasher(cm)
        idn = cc["identity"]
        V = np.sort(rows[cal == j])
        D = np.setdiff1d(T, V)
        checks = dict(cpre)
        checks["model_in_sealed_index"] = index.lookup(cm) == ch
        checks["identity_fold"] = int(idn.get("calibration_fold", -1)) == j
        checks["held_rows_equal_Vj"] = idn["held_rows"] == array_digest_smart(V) == reg["cal_fold_digests"][j]
        checks["fit_rows_equal_T_minus_Vj"] = idn["fit_rows"] == array_digest_smart(D)
        if "parent_model_sha256" in idn:
            checks["identity_parent_binds"] = idn["parent_model_sha256"] == h
        out.append(_rec(ctx, "smart_development", reg["lane"], f"clone_c{j}", "model", cm,
                        cc["files"]["model.joblib"], ch, checks,
                        {"resolution": res, "category": m["category"], "n_fit": int(len(D)), "n_held": int(len(V))}))
    return out


def build() -> dict:
    regs = C.registry()
    man = C.v6_manifest()
    hasher = Hasher()
    idxs = v8_indices()
    v6idx, v5idx = StudyIndex(C.V6_ROOT, False), StudyIndex(C.V5_ROOT, False)
    recs, failures = [], []
    for reg in regs:
        try:
            if reg["block"] == "smart_development":
                recs += dev_context(reg, man, v6idx, v5idx, hasher)
            else:
                recs += v8_context(reg, idxs, hasher)
        except Exception as exc:
            failures.append({"context_id": reg["context_id"], "error": f"{type(exc).__name__}: {exc}"[:500]})
    return {"records": recs, "failures": failures, "registry": regs,
            "v8_closures": {k: v.receipt for k, v in idxs.items()}}
