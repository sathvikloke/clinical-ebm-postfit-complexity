from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_termwise_v11 import export as OEX
from ecg_termwise_v11 import extract as X
from ecg_termwise_v11 import sources as SRC

from . import base as B
from . import inputs as I
from . import tnc as T


def f1r1():
    p = B.FREEZE / "F1_R1.json"
    if not p.exists():
        raise B.IntegrityError("F1_R1 missing: evaluation extraction not authorized")
    return B.read(p), B.filehash(p)


def _load(d):
    comp = B.read(d / "completion.json")
    a = d / comp["attempt"]
    if B.filehash(a / "receipt.json") != comp["receipt_sha256"]:
        raise B.IntegrityError(f"receipt hash {d}")
    rec = B.read(a / "receipt.json")
    f = rec["outputs"]["files"]
    return (B.load_npy(a / "Z.npy", f["Z.npy"]), B.load_npy(a / "row_keys.npy", f["row_keys.npy"]),
            B.load_npy(a / "native_logit.npy", f["native_logit.npy"]), rec, a)


def extraction(ctx, entry, purpose, stop_at):
    base = B.ctx_dir(ctx) / purpose / "parent"
    if (base / "completion.json").exists():
        return _load(base)
    e = I.context_record(ctx)
    m = e["models"]["parent"]
    ident = f"{B.NAMESPACE}::{ctx}::extract::{purpose}::parent"
    started = B.utc()
    n = B.reserve("bundle_attempt", ident, base, purpose=purpose)
    ad = base / f"attempt_{n}"
    calls0 = dict(X.CALLS)
    try:
        preds = SRC.Predictors()
        Xm, keys, encd, cols = X.eval_matrix(e, preds)
        model = X.load_model(B.REPO / m["model_path"], m["model_sha256"])
        out, Z, logit = X.extract_terms(model, m["model_sha256"], Xm, keys, encd, ad, stop_at)
        del model
        calls = {k: X.CALLS[k] - calls0[k] for k in X.CALLS}
        out.update({"predictor_read": cols, "labels_read": False, "evaluation_labels_read": False})
        if out["schema_digest"] != entry["parent_schema_digest"]:
            raise B.IntegrityError("SCHEMA_MISMATCH: evaluation schema differs from training parent schema")
        if B.keys_digest(keys) != e["eval_keys_digest"]:
            raise B.IntegrityError("MEMBERSHIP_MISMATCH: evaluation keys digest")
        rec = B.envelope(ident, f"extraction_{purpose}", n, started, "ACCEPTED", f0=B.filehash(B.FREEZE / "F0_R1.json"),
                         outputs=out, calls=calls, context_id=ctx, purpose=purpose,
                         bindings={"model_sha256": m["model_sha256"], "encoder_sha256": m.get("encoder_sha256"),
                                   "f1_r1_sha256": B.filehash(B.FREEZE / "F1_R1.json")})
        h = B.write_json(ad / "receipt.json", rec, exclusive=True)
        B.write_json(base / "completion.json", {"attempt": f"attempt_{n}", "receipt_sha256": h}, exclusive=True)
        B.finish("bundle_attempt", ident, n, "ACCEPTED", calls=calls)
        return _load(base)
    except Exception as exc:
        calls = {k: X.CALLS[k] - calls0[k] for k in X.CALLS}
        msg = f"{type(exc).__name__}: {exc}"
        B.write_json(ad / "failure.json", {"identity": ident, "attempt": n, "error": msg[:2000],
                                           "traceback": traceback.format_exc()[-4000:], "calls": calls,
                                           "utc": B.utc()}, exclusive=True)
        B.finish("bundle_attempt", ident, n, "FAILED", error=msg[:500], calls=calls)
        raise


def child(ctx, purpose):
    F1, f1h = f1r1()
    entry = F1["admitted"].get(ctx)
    if entry is None:
        raise B.IntegrityError(f"{ctx} not admitted by F1_R1")
    stop_at = B.scientific_deadline()
    cd = B.ctx_dir(ctx)
    t0 = time.perf_counter()
    Z, keys, nlogit, rec, a = extraction(ctx, entry, purpose, stop_at)
    secs = time.perf_counter() - t0
    if purpose == "reload":
        side = B.read(cd / "export" / "sidecar.json")
        Z0, k0, l0, r0, a0 = _load(cd / "evaluation" / "parent")
        out = {"context_id": ctx, "kind": "fixed_reload", "fresh_process": True, "seconds": secs,
               "keys_identical": bool(np.array_equal(k0, keys)), "Z_identical": bool(np.array_equal(Z0, Z)),
               "native_logit_identical": bool(np.array_equal(l0, nlogit)),
               "Z_max_abs_diff": float(np.max(np.abs(Z0 - Z))),
               "schema_identical": r0["outputs"]["schema_digest"] == rec["outputs"]["schema_digest"],
               "evaluation_receipt": B.rel(a0 / "receipt.json"), "reload_receipt": B.rel(a / "receipt.json"),
               "f1_r1_sha256": f1h, "sidecar_sha256": B.filehash(cd / "export" / "sidecar.json"),
               "evaluation_labels_read": False, "utc": B.utc()}
        out["status"] = "IDENTICAL" if all(out[k] for k in ("keys_identical", "Z_identical", "native_logit_identical",
                                                            "schema_identical")) else "MISMATCH"
        B.write_json(cd / "export" / "reload_check.json", out, exclusive=True)
        print(out["status"])
        return
    h = B.load_npy(B.REPO / entry["head_path"], entry["head_sha256"])
    b, beta = float(h[0]), h[1:]
    if Z.shape[1] != beta.size:
        raise B.IntegrityError("SCHEMA_MISMATCH: column count")
    logit = b + Z @ beta
    prob = expit(logit)
    if not (np.isfinite(logit).all() and np.isfinite(prob).all()):
        raise B.IntegrityError("EXPORT_MISMATCH: nonfinite predictions")
    df = pd.DataFrame({"context_id": pd.array([ctx] * len(keys), dtype="string"),
                       "row_key": pd.array([str(k) for k in keys], dtype="string"),
                       "logit": logit.astype(np.float64), "probability": prob.astype(np.float64)})
    pp = cd / "export" / f"{B.slug(ctx)}__TERMWISE_NNL1_LOCAL.parquet"
    ph = OEX._write_parquet(df, pp)
    e = I.context_record(ctx)
    cross = OEX._v9_crosscheck(e, keys, nlogit)
    rh = B.load_npy(B.REPO / entry["reference_final_head_path"], entry["reference_final_head_sha256"])
    pr = expit(float(rh[0]) + Z @ rh[1:])
    dv = float(np.max(np.abs(pr - prob)))
    side = {"record_version": B.RECORD_VERSION, "context_id": ctx, "arm": "TERMWISE_NNL1_LOCAL",
            "amendment": B.NAMESPACE, "prediction_path": B.rel(pp), "prediction_sha256": ph, "rows": int(len(keys)),
            "ordered_row_keys_digest": B.keys_digest(keys), "eval_keys_digest_registry": e["eval_keys_digest"],
            "logit_float_digest": B.float_digest(logit), "probability_float_digest": B.float_digest(prob),
            "dtypes": {"logit": "float64", "probability": "float64"}, "f1_r1_sha256": f1h,
            "head_path": entry["head_path"], "head_sha256": entry["head_sha256"], "final_kind": entry["final_kind"],
            "selected_k": entry["selected_k"], "lambda": entry["lambda"],
            "parent_model_sha256": entry["parent_model_sha256"],
            "encoder_sha256": e["models"]["parent"].get("encoder_sha256"),
            "parent_schema_digest": entry["parent_schema_digest"], "evaluation_matrix_path": B.rel(a / "Z.npy"),
            "evaluation_matrix_sha256": rec["outputs"]["files"]["Z.npy"], "evaluation_receipt": rec["identity_id"],
            "saturated_probability_0": int((prob == 0.0).sum()), "saturated_probability_1": int((prob == 1.0).sum()),
            "max_abs_logit": float(np.max(np.abs(logit))),
            "native_reconstruction_max_abs": rec["outputs"]["reconstruction_max_abs"],
            "historical_input_crosscheck": cross, "reference_final_head_sha256": entry["reference_final_head_sha256"],
            "reference_final_E_prob_max_abs_diff": dv, "implementation_dependence": bool(dv > T.PROB_DEP),
            "evaluation_labels_read": False, "extraction_seconds": secs, "utc": B.utc()}
    B.write_json(cd / "export" / "sidecar.json", side, exclusive=True)
    print("EXPORTED", ctx)


def env():
    e = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        e[k] = "1"
    e["PYTHONPATH"] = str(B.REPO / "src")
    return e


def run(workers=3):
    F1, _ = f1r1()
    ctxs = sorted(F1["admitted"])
    todo = [("evaluation", c) for c in ctxs if not (B.ctx_dir(c) / "export" / "sidecar.json").exists()]
    rel_ctx = [c for c in B.config()["reload_contexts"] if c in F1["admitted"]]
    logs = B.RECEIPTS / "child_logs"
    logs.mkdir(parents=True, exist_ok=True)
    B.event("export_start", n=len(todo))
    running, stage = {}, "evaluation"
    while True:
        for k, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                B.event("export_child_exit", key=list(k), returncode=p.returncode)
                del running[k]
                base = B.ctx_dir(k[1]) / k[0] / "parent"
                done = (B.ctx_dir(k[1]) / "export" / ("sidecar.json" if k[0] == "evaluation" else "reload_check.json")).exists()
                if p.returncode != 0 and not done and len(list(base.glob("attempt_*"))) < 2 \
                        and not (base / "completion.json").exists():
                    todo.append(k)
        if not todo and not running and stage == "evaluation":
            stage = "reload"
            todo = [("reload", c) for c in rel_ctx if (B.ctx_dir(c) / "export" / "sidecar.json").exists()
                    and not (B.ctx_dir(c) / "export" / "reload_check.json").exists()]
        if not todo and not running:
            break
        while todo and len(running) < workers and time.time() < B.scientific_deadline():
            purpose, c = todo.pop(0)
            fh = open(logs / f"{B.slug(c)}__{purpose}.log", "a")
            p = subprocess.Popen([sys.executable, str(B.REPO / "scripts/termwise_v11_r1.py"), "export-child",
                                  "--context", c, "--purpose", purpose], env=env(), stdout=fh, stderr=subprocess.STDOUT)
            running[(purpose, c)] = (p, fh)
        if time.time() >= B.scientific_deadline() and todo:
            B.event("export_deadline_stop", remaining=[c for _, c in todo])
            todo = []
        time.sleep(0.3)
    B.event("export_end")
