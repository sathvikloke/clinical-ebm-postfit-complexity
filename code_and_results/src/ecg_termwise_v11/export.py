from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import common as C
from . import driver as DR
from . import sources as SRC


class SchemaMismatch(RuntimeError):
    pass


def predict_head(head, Z, schema_digest) -> np.ndarray:
    if head["schema_digest"] != schema_digest:
        raise SchemaMismatch("SCHEMA_MISMATCH: matrix schema differs from the head's own parent schema")
    beta = np.asarray(head["beta"], np.float64)
    if Z.shape[1] != beta.size:
        raise SchemaMismatch("SCHEMA_MISMATCH: column count")
    return float(head["b"]) + Z @ beta


def f1():
    p = C.FREEZE / "F1.json"
    if not p.exists():
        raise C.IntegrityError("F1 missing: evaluation extraction is not authorized")
    return C.read(p), C.filehash(p)


def _head(entry):
    h = C.load_npy(C.REPO / entry["head_path"], entry["head_sha256"])
    return {"b": float(h[0]), "beta": h[1:], "schema_digest": entry["parent_schema_digest"]}


def _write_parquet(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise C.IntegrityError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    import os
    os.link(tmp, path)
    os.unlink(tmp)
    return C.filehash(path)


def _v9_crosscheck(e, keys, logit):
    ref = e["eval"]["v9_reference"]
    p = C.REPO / ref["path"]
    if C.filehash(p) != ref["sha256"]:
        return {"status": "REFERENCE_HASH_MISMATCH"}
    if e["block"] == "smart_development":
        df = pd.read_parquet(p, columns=["row_index", "z_base"])
        k = np.array([f"smart_derivation:{r}" for r in df.row_index.to_numpy(np.int64)])
    else:
        df = pd.read_parquet(p, columns=["row_key", "z_base"])
        k = df.row_key.astype(str).to_numpy()
    s = pd.Series(df.z_base.to_numpy(np.float64), index=k)
    if set(s.index) != set(map(str, keys)):
        return {"status": "KEY_SET_DIFFERS"}
    d = float(np.max(np.abs(s.loc[list(map(str, keys))].to_numpy() - logit)))
    return {"status": "COMPARED", "native_logit_vs_historical_z_base_max_abs": d, "reference": ref["path"],
            "columns_read": ["row_key or row_index", "z_base"]}


def child(ctx, purpose):
    F1, f1h = f1()
    entry = F1["admitted"].get(ctx)
    if entry is None:
        raise C.IntegrityError(f"{ctx} not admitted by F1")
    e = DR.context_record(ctx)
    preds = SRC.Predictors()
    t0 = time.perf_counter()
    Z, keys, rec = DR.extraction(ctx, e, "parent", preds, None, purpose=purpose)
    secs = time.perf_counter() - t0
    if rec["outputs"]["schema_digest"] != entry["parent_schema_digest"]:
        raise C.IntegrityError("SCHEMA_MISMATCH: evaluation extraction schema differs from the training parent schema")
    if C.keys_digest(keys) != e["eval_keys_digest"]:
        raise C.IntegrityError("MEMBERSHIP_MISMATCH: evaluation keys digest")
    cd = C.ctx_dir(ctx)
    if purpose == "reload":
        acc = C.read(cd / "export" / "sidecar.json")
        Z0 = C.load_npy(C.REPO / acc["evaluation_matrix_path"], acc["evaluation_matrix_sha256"])
        a = cd / "evaluation" / "parent"
        comp = C.read(a / "completion.json")
        r0 = C.read(a / comp["attempt"] / "receipt.json")
        l0 = C.load_npy(a / comp["attempt"] / "native_logit.npy", r0["outputs"]["files"]["native_logit.npy"])
        k0 = C.load_npy(a / comp["attempt"] / "row_keys.npy", r0["outputs"]["files"]["row_keys.npy"])
        rc = C.ctx_dir(ctx) / "reload" / "parent"
        compr = C.read(rc / "completion.json")
        r1 = C.read(rc / compr["attempt"] / "receipt.json")
        l1 = C.load_npy(rc / compr["attempt"] / "native_logit.npy", r1["outputs"]["files"]["native_logit.npy"])
        out = {"context_id": ctx, "kind": "fixed_reload", "fresh_process": True, "seconds": secs,
               "keys_identical": bool(np.array_equal(k0, keys)), "Z_identical": bool(np.array_equal(Z0, Z)),
               "native_logit_identical": bool(np.array_equal(l0, l1)),
               "Z_max_abs_diff": float(np.max(np.abs(Z0 - Z))), "schema_identical": True, "f1_sha256": f1h,
               "evaluation_labels_read": False, "utc": C.utc()}
        out["status"] = "IDENTICAL" if out["keys_identical"] and out["Z_identical"] and out["native_logit_identical"] \
            else "MISMATCH"
        C.write_json(cd / "export" / "reload_check.json", out, exclusive=True)
        print(out["status"])
        return
    head = _head(entry)
    logit = predict_head(head, Z, rec["outputs"]["schema_digest"])
    prob = expit(logit)
    if not (np.isfinite(logit).all() and np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()):
        raise C.IntegrityError("EXPORT_MISMATCH: nonfinite or out-of-range predictions")
    a = cd / "evaluation" / "parent"
    comp = C.read(a / "completion.json")
    zpath = a / comp["attempt"] / "Z.npy"
    df = pd.DataFrame({"context_id": pd.array([ctx] * len(keys), dtype="string"),
                       "row_key": pd.array([str(k) for k in keys], dtype="string"),
                       "logit": logit.astype(np.float64), "probability": prob.astype(np.float64)})
    pp = cd / "export" / f"{C.slug(ctx)}__TERMWISE_NNL1_LOCAL.parquet"
    adopted = False
    if pp.exists() and not (cd / "export" / "sidecar.json").exists():
        old = pd.read_parquet(pp)
        if not (list(old.row_key.astype(str)) == list(df.row_key.astype(str))
                and np.array_equal(old.logit.to_numpy(np.float64), df.logit.to_numpy(np.float64))
                and np.array_equal(old.probability.to_numpy(np.float64), df.probability.to_numpy(np.float64))):
            raise C.IntegrityError("EXPORT_MISMATCH: orphan prediction file differs from recomputation")
        ph, adopted = C.filehash(pp), True
    else:
        ph = _write_parquet(df, pp)
    cross = _v9_crosscheck(e, keys, C.load_npy(a / comp["attempt"] / "native_logit.npy",
                                               rec["outputs"]["files"]["native_logit.npy"]))
    side = {"record_version": C.RECORD_VERSION, "context_id": ctx, "arm": "TERMWISE_NNL1_LOCAL",
            "prediction_path": C.rel(pp), "prediction_sha256": ph, "rows": int(len(keys)),
            "ordered_row_keys_digest": C.keys_digest(keys), "eval_keys_digest_registry": e["eval_keys_digest"],
            "logit_float_digest": C.float_digest(logit), "probability_float_digest": C.float_digest(prob),
            "dtypes": {"logit": "float64", "probability": "float64"}, "f1_sha256": f1h,
            "head_path": entry["head_path"], "head_sha256": entry["head_sha256"], "final_kind": entry["final_kind"],
            "selected_k": entry["selected_k"], "lambda": entry["lambda"], "parent_model_sha256": entry["parent_model_sha256"],
            "encoder_sha256": e["models"]["parent"].get("encoder_sha256"),
            "parent_schema_digest": entry["parent_schema_digest"], "evaluation_matrix_path": C.rel(zpath),
            "evaluation_matrix_sha256": rec["outputs"]["files"]["Z.npy"], "evaluation_receipt": rec["identity_id"],
            "saturated_probability_0": int((prob == 0.0).sum()), "saturated_probability_1": int((prob == 1.0).sum()),
            "max_abs_logit": float(np.max(np.abs(logit))), "native_reconstruction_max_abs":
                rec["outputs"]["reconstruction_max_abs"], "historical_input_crosscheck": cross,
            "evaluation_labels_read": False, "extraction_seconds": secs, "orphan_prediction_adopted": adopted,
            "utc": C.utc()}
    if entry.get("reference_final_head_sha256"):
        rh = C.load_npy(C.REPO / entry["reference_final_head_path"], entry["reference_final_head_sha256"])
        pr = expit(float(rh[0]) + Z @ rh[1:])
        dv = float(np.max(np.abs(pr - prob)))
        side["reference_final_E_prob_max_abs_diff"] = dv
        side["implementation_dependence"] = bool(dv > C.config()["reference_solver"]["probability_dependence_threshold"])
    C.write_json(cd / "export" / "sidecar.json", side, exclusive=True)
    print("EXPORTED", ctx)


def run(workers):
    F1, _ = f1()
    ctxs = sorted(F1["admitted"])
    todo = [("evaluation", c) for c in ctxs if not (C.ctx_dir(c) / "export" / "sidecar.json").exists()]
    reload_ctx = [c for c in C.config()["reload_contexts"] if c in F1["admitted"]]
    logs = C.RECEIPTS / "child_logs"
    logs.mkdir(parents=True, exist_ok=True)
    C.event("export_start", n=len(todo))
    running = {}
    stage = "evaluation"
    while True:
        for k, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                C.event("export_child_exit", key=k, returncode=p.returncode)
                del running[k]
        if not todo and not running and stage == "evaluation":
            stage = "reload"
            todo = [("reload", c) for c in reload_ctx
                    if (C.ctx_dir(c) / "export" / "sidecar.json").exists()
                    and not (C.ctx_dir(c) / "export" / "reload_check.json").exists()]
        if not todo and not running:
            break
        while todo and len(running) < workers and C.seconds_to_deadline() > 900 and C.seconds_to_cutoff() > 0:
            purpose, c = todo.pop(0)
            fh = open(logs / f"{C.slug(c)}__{purpose}.log", "a")
            p = subprocess.Popen([sys.executable, str(C.REPO / "scripts/termwise_v11.py"), "export-child",
                                  "--context", c, "--purpose", purpose], env=C.single_thread_env(), stdout=fh,
                                 stderr=subprocess.STDOUT)
            running[(purpose, c)] = (p, fh)
        if (C.seconds_to_deadline() <= 900 or C.seconds_to_cutoff() <= 0) and todo:
            C.event("export_deadline_stop", remaining=[c for _, c in todo])
            todo = []
        time.sleep(0.3)
    C.event("export_end")
