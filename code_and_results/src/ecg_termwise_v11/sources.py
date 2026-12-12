from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C

V9 = C.REPO / "artifacts/two_component_calibration/v9"
V8 = C.REPO / "artifacts/public_selection/v8"
PUBLIC = ("arrhythmia", "ctg", "diabetes")


def v9_index() -> dict:
    act = C.read(V9 / "seal/ACTIVE.json")
    gen = C.REPO / act["generation"]
    ip = gen / "ARTIFACT_INDEX.json"
    if C.filehash(ip) != act["index_sha256"]:
        raise C.IntegrityError("v9 ACTIVE does not bind its artifact index")
    idx = C.read(ip)
    by = {a["path"]: a["sha256"] for a in idx["artifacts"]}
    if by.get("intake/context_registry.jsonl") != C.config()["sources"]["registry_sha256"]:
        raise C.IntegrityError("v9 gen index does not bind the registry")
    return {"generation": act["generation"], "index_sha256": act["index_sha256"], "category": act["category"],
            "root": idx["root"], "by": by}


def registry() -> list:
    cfg = C.config()["sources"]
    p = C.REPO / cfg["registry"]
    if C.filehash(p) != cfg["registry_sha256"]:
        raise C.IntegrityError("registry hash")
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _trace_digest(model_path, trace_name):
    att = model_path.parent
    comp = C.read(att.parent / "completion.json")
    tp = att / trace_name
    if C.filehash(tp) != comp["files"][trace_name]:
        raise C.IntegrityError(f"trace hash {tp}")
    return C.read(tp)["matrix_digest"], C.rel(tp), C.filehash(tp)


def build_plan() -> dict:
    from ecg_v10_termwise import inventory as I
    v9 = v9_index()
    regs = registry()
    inv = I.build()
    if inv["failures"]:
        raise C.IntegrityError(f"inventory failures {inv['failures'][:3]}")
    man = {json.loads(x)["parent_id"]: json.loads(x) for x in
           (C.REPO / C.config()["sources"]["v6_manifest"]).read_text().splitlines() if x.strip()}
    if C.filehash(C.REPO / C.config()["sources"]["v6_manifest"]) != C.config()["sources"]["v6_manifest_sha256"]:
        raise C.IntegrityError("v6 manifest hash")
    idxs = I.v8_indices()
    recs = {}
    for r in inv["records"]:
        recs.setdefault(r["context_id"], []).append(r)
    mem_cache = {}
    out = []
    for reg in regs:
        ctx, blk = reg["context_id"], reg["block"]
        e = {"context_id": ctx, "block": blk, "lane": reg["lane"], "repeat": reg["repeat"], "fold": reg["fold"],
             "half": reg["half"], "n_train": reg["n_train"], "n_eval": reg["n_eval"],
             "train_label_counts": reg["train_label_counts"], "train_rows_digest": reg["train_rows_digest"],
             "cal_fold_digests": reg["cal_fold_digests"], "eval_rows_digest": reg.get("eval_rows_digest"),
             "eval_keys_digest": reg["eval_keys_digest"], "row_key_convention": reg["row_key_convention"],
             "train_inputs_path": reg["train_inputs_path"], "train_inputs_sha256": reg["train_inputs_sha256"],
             "train_inputs_v9_index_binds": v9["by"].get(reg["train_inputs_path"][len(v9["root"]) + 1:])
             == reg["train_inputs_sha256"], "models": {}, "blocked": []}
        for r in recs.get(ctx, []):
            checks = {k: v for k, v in r.items() if k.startswith("check_")}
            role = "parent" if r["role"] == "final_parent" else r["role"].replace("clone_", "")
            m = e["models"].setdefault(role, {})
            ok = bool(r["hash_match"]) and all(v is not False for v in checks.values())
            if r["file_kind"] == "model":
                m.update({"model_path": r["path"], "model_sha256": r["actual_sha256"], "model_checks": checks,
                          "model_authenticated": ok, "resolution": r.get("resolution", "v8_completion"),
                          "attempt": r.get("attempt")})
            else:
                m.update({"encoder_path": r["path"], "encoder_sha256": r["actual_sha256"],
                          "encoder_checks": checks, "encoder_authenticated": ok})
        for role in ("parent", "c0", "c1", "c2"):
            m = e["models"].get(role)
            if m is None or not m.get("model_authenticated"):
                e["blocked"].append(f"SOURCE_MISSING:{role}")
                continue
            mp = C.REPO / m["model_path"]
            if blk == "smart_development":
                if role == "parent":
                    m["expected_matrix_digest"] = man[ctx.split("/", 1)[1]]["membership"]["train_matrix_digest"]
                    m["matrix_digest_source"] = "v6 source_manifest membership.train_matrix_digest"
                else:
                    d, tp, th = _trace_digest(mp, "fit_trace.json")
                    m.update({"expected_matrix_digest": d, "matrix_digest_source": tp, "trace_sha256": th})
                m["matrix_digest_rule"] = "array_digest_smart(float64 X[fit rows sorted, full74])"
            else:
                d, tp, th = _trace_digest(mp, "trace.json")
                m.update({"expected_matrix_digest": d, "matrix_digest_source": tp, "trace_sha256": th,
                          "matrix_digest_rule": "v8 matrix_digest(X[fit rows], nominal, features, encoder digest)"})
            if blk in PUBLIC and not m.get("encoder_authenticated"):
                e["blocked"].append(f"SOURCE_MISSING:{role}_encoder")
        if blk in PUBLIC:
            mp = V8 / f"intake/{blk}/private/memberships.parquet"
            if blk not in mem_cache:
                h = C.filehash(mp)
                bound = idxs[blk].lookup(mp) == h
                mem_cache[blk] = (pd.read_parquet(mp, columns=["row", "ctx", "role"]), h, bound)
            tab, h, bound = mem_cache[blk]
            t = tab[tab.ctx == ctx]
            E = np.sort(t.row.to_numpy(np.int64)[t.role.to_numpy() == "eval"])
            other = np.sort(t.row.to_numpy(np.int64)[t.role.to_numpy() == "opposite_half"])
            P = np.sort(t.row.to_numpy(np.int64)[t.role.to_numpy() == "train"])
            e["eval"] = {"kind": "v8_public_parent", "membership_source": C.rel(mp), "membership_sha256": h,
                         "membership_bound_by_closure_index": bound, "rows": E.tolist(),
                         "rows_digest_ok": I.ids_digest_v8(E) == reg["eval_rows_digest"],
                         "train_rows_ok": I.ids_digest_v8(P) == reg["train_rows_digest"],
                         "disjoint_train": not bool(set(E.tolist()) & set(P.tolist())),
                         "disjoint_opposite": not bool(set(E.tolist()) & set(other.tolist())),
                         "n_opposite": int(len(other))}
            sp = f"private/contexts/{C.slug(ctx)}/scoring/completion.json"
            att = C.read(V9 / sp)["attempt"]
            zp = f"private/contexts/{C.slug(ctx)}/scoring/{att}/eval_components.parquet"
            e["eval"]["v9_reference"] = {"path": f"{v9['root']}/{zp}", "sha256": v9["by"].get(zp),
                                         "bound": v9["by"].get(zp) == C.filehash(V9 / zp)}
        elif blk == "smart_transport":
            n = int(reg["n_eval"])
            sp = f"private/contexts/{C.slug(ctx)}/scoring/completion.json"
            att = C.read(V9 / sp)["attempt"]
            zp = f"private/contexts/{C.slug(ctx)}/scoring/{att}/eval_components.parquet"
            e["eval"] = {"kind": "smart_external", "predictor_source": reg["evaluation_path"],
                         "predictor_source_sha256": reg["evaluation_sha256"], "rows": list(range(n)),
                         "rows_digest_ok": C.keys_digest([f"smart_external:{i}" for i in range(n)])
                         == reg["eval_keys_digest"], "train_rows_ok": True, "disjoint_train": True,
                         "disjoint_opposite": True, "n_opposite": 0,
                         "v9_reference": {"path": f"{v9['root']}/{zp}", "sha256": v9["by"].get(zp),
                                          "bound": v9["by"].get(zp) == C.filehash(V9 / zp)}}
        else:
            cp = C.REPO / reg["eval_cache_path"]
            h = C.filehash(cp)
            E = np.sort(pd.read_parquet(cp, columns=["row_index"]).row_index.to_numpy(np.int64))
            T = np.sort(pd.read_parquet(C.REPO / reg["train_inputs_path"], columns=["row"]).row.to_numpy(np.int64))
            e["eval"] = {"kind": "smart_development_rows", "membership_source": reg["eval_cache_path"],
                         "membership_sha256": h, "membership_bound": h == reg["eval_cache_sha256"],
                         "rows": E.tolist(), "rows_digest_ok": I.array_digest_smart(E) == reg["eval_rows_digest"],
                         "train_rows_ok": I.array_digest_smart(T) == reg["train_rows_digest"],
                         "disjoint_train": not bool(set(E.tolist()) & set(T.tolist())), "disjoint_opposite": None,
                         "n_opposite": reg.get("n_opposite_half", 0),
                         "v9_reference": {"path": reg["eval_cache_path"], "sha256": h,
                                          "bound": h == reg["eval_cache_sha256"]}}
        ev = e["eval"]
        for k in ("rows_digest_ok", "train_rows_ok", "disjoint_train"):
            if ev.get(k) is not True:
                e["blocked"].append(f"MEMBERSHIP_MISMATCH:eval_{k}")
        if ev.get("membership_bound_by_closure_index") is False or ev.get("membership_bound") is False:
            e["blocked"].append("HASH_MISMATCH:eval_membership_source")
        if not e["train_inputs_v9_index_binds"]:
            e["blocked"].append("HASH_MISMATCH:train_inputs")
        out.append(e)
    return {"v9": {k: v for k, v in v9.items() if k != "by"}, "v8_closures": {k: v.receipt for k, v in idxs.items()},
            "contexts": out}


def train_panel(e) -> dict:
    p = C.REPO / e["train_inputs_path"]
    if C.filehash(p) != e["train_inputs_sha256"]:
        raise C.IntegrityError("train_inputs hash")
    df = pd.read_parquet(p, columns=["row_key", "row", "cal_fold", "label"])
    df = df.sort_values("row", kind="stable").reset_index(drop=True)
    T = df.row.to_numpy(np.int64)
    if len(np.unique(T)) != len(T) or len(T) != e["n_train"]:
        raise C.IntegrityError("training rows not unique/complete")
    cal = df.cal_fold.to_numpy(np.int64)
    if set(np.unique(cal).tolist()) != {0, 1, 2}:
        raise C.IntegrityError("calibration folds")
    y = df.label.to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise C.IntegrityError("training labels not binary")
    return {"T": T, "cal": cal, "y": y.astype(np.int8), "row_key": df.row_key.astype(str).to_numpy()}


class Predictors:
    def __init__(self):
        self._pub = {}
        self._smart = None

    def public(self, name):
        if name not in self._pub:
            ii = C.read(V8 / f"intake/{name}/intake_receipt.json")
            cp = V8 / f"intake/{name}/private/cohort.parquet"
            if C.filehash(cp) != ii["cohort_parquet_sha256"]:
                raise C.IntegrityError(f"{name}: cohort hash")
            feats, types = list(ii["features"]), list(ii["types"])
            cols = ["row_key"] + [f"x{j}" for j in range(len(feats))]
            df = pd.read_parquet(cp, columns=cols)
            if list(df.columns) != cols:
                raise C.IntegrityError("projection")
            self._pub[name] = (df, feats, types, cols, C.rel(cp))
        return self._pub[name]

    def public_matrix(self, name, enc, rows):
        from ecg_public_selection_v8.data import transform
        df, feats, types, cols, src = self.public(name)
        if enc["features"] != feats or enc["types"] != types:
            raise C.IntegrityError("encoder schema differs from intake")
        sub = df.iloc[rows]
        n, p = len(sub), len(feats)
        xnum = np.full((n, p), np.nan)
        xcat = np.full((n, p), None, dtype=object)
        for j, t in enumerate(types):
            col = sub[f"x{j}"]
            if t == "continuous":
                xnum[:, j] = col.to_numpy(dtype=np.float64)
            else:
                xcat[:, j] = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in col]
        X = transform(enc, xnum, xcat)
        nominal = np.array([t == "nominal" for t in types])
        return X, feats, nominal, sub.row_key.to_numpy().astype(str), {"columns_read": cols, "file": src}

    def smart(self):
        if self._smart is None:
            from ecg_v10_termwise.extract import smart_predictors
            self._smart = smart_predictors()
        return self._smart

    def smart_external(self, path, sha):
        from ecg_smart_reciprocal.data import FULL_PREDICTORS
        from ecg_smart_validation_v4.external import read_predictors
        p = C.REPO / path
        if C.filehash(p) != sha:
            raise C.IntegrityError("SMART external hash")
        X, _, _ = read_predictors(p, list(FULL_PREDICTORS))
        return np.asarray(X, np.float64), list(FULL_PREDICTORS)
