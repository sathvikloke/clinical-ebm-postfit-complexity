from __future__ import annotations

import platform
import sys

import numpy as np

from ecg_termwise_v11 import common as V
from ecg_termwise_v11 import sources as SRC

from . import base as B
from . import inputs as I
from . import tnc as T


def runtime():
    import numpy
    import pandas
    import scipy
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(), "executable": sys.executable,
            "blas_threads_env": {k: __import__("os").environ.get(k) for k in V.THREAD_VARS}}


def make_f0():
    p = B.FREEZE / "F0_R1.json"
    if p.exists():
        raise B.IntegrityError("F0_R1 exists")
    cfg = B.config()
    import scipy
    if scipy.__version__ != cfg["reference_solver"]["scipy_version"]:
        raise B.IntegrityError("scipy version")
    seal = I.original_seal()
    of0 = B.V11 / "freeze/F0.json"
    if B.filehash(of0) != cfg["original"]["f0_sha256"]:
        raise B.IntegrityError("original F0 hash")
    f1 = I.original_f1()
    ids = []
    for ctx in cfg["timing_contexts"]:
        panel = SRC.train_panel(I.context_record(ctx))
        blk = f1["accepted_reference_blocked"][ctx]
        for s in cfg["slots"]:
            d = I.slot_inputs(ctx, s, panel)
            const = T.const_columns(d["Z"])
            ids.append({"identity_id": f"{B.NAMESPACE}::{ctx}::ref::{s}", "context_id": ctx, "slot": s, "k": d["k"],
                        "lambda": d["lambda"], "fit_rows": d["fit_rows"], "n_fit": d["n_fit"],
                        "fit_rows_digest": d["fit_rows_digest"], "fit_matrix_path": d["matrix"]["path"],
                        "fit_matrix_sha256": d["matrix"]["sha256"],
                        "fit_matrix_receipt_sha256": d["matrix"]["receipt_sha256"],
                        "train_inputs_sha256": d["train_inputs_sha256"], "terms": int(d["Z"].shape[1]),
                        "n_free": int((~const).sum()), "constant_indices": np.flatnonzero(const).tolist(),
                        "primary_head_path": d["primary_binding"]["path"],
                        "primary_head_sha256": d["primary_binding"]["sha256"],
                        "original_selected_k": blk["selected_k"], "original_final_head_sha256": blk["head_sha256"],
                        "start": "analytic intercept, zero slopes"})
    rp = B.RECEIPTS
    f0 = {"record_version": B.RECORD_VERSION, "kind": "F0_R1", "utc": B.utc(), "namespace": B.NAMESPACE,
          "contract": cfg["contract"], "contract_sha256_actual": B.filehash(B.REPO / cfg["contract"]["path"]),
          "diagnosis_sha256": B.filehash(B.REPO / cfg["contract"]["diagnosis_path"]),
          "config_path": B.rel(B.CONFIG_PATH), "config_sha256": B.filehash(B.CONFIG_PATH),
          "code_sha256": B.code_hashes(), "closure_code_sha256_at_f0": {
              q: (B.filehash(B.REPO / q) if (B.REPO / q).exists() else None) for q in B.CLOSURE_CODE},
          "check_code_sha256_at_f0": {q: (B.filehash(B.REPO / q) if (B.REPO / q).exists() else None)
                                      for q in B.CHECK_CODE},
          "runtime": runtime(), "clock": cfg["clock"],
          "original": {"seal": {k: seal[k] for k in ("generation", "index", "F2", "completion")},
                       "F0_sha256": cfg["original"]["f0_sha256"], "F1_sha256": cfg["original"]["f1_sha256"],
                       "config_sha256": B.filehash(B.REPO / cfg["original"]["config_path"]),
                       "producer_code_sha256": V.code_hashes(),
                       "real_starts": cfg["original"]["real_starts"],
                       "synthetic_starts": cfg["original"]["synthetic_starts"]},
          "identities": ids, "reference_solver": cfg["reference_solver"], "acceptance": cfg["acceptance"],
          "counts": cfg["counts"], "counters_at_f0": B.counters(), "synthetic_starts_at_f0": B.synthetic_starts(),
          "receipts": {q: B.filehash(rp / q) for q in ("acknowledgment.json", "diagnosis_replay.json",
                                                      "pytest_receipt.json", "synthetic_results.json")},
          "reload_contexts": cfg["reload_contexts"]}
    h = B.write_json(p, f0, exclusive=True)
    return h


def make_f1():
    p = B.FREEZE / "F1_R1.json"
    if p.exists():
        raise B.IntegrityError("F1_R1 exists")
    cfg = B.config()
    of1 = I.original_f1()
    adm, nadm = {}, {}
    for ctx in cfg["timing_contexts"]:
        refs, reasons = {}, []
        for s in cfg["slots"]:
            rp = B.ref_dir(ctx, s) / "reference.json"
            if not rp.exists():
                reasons.append(f"{s}: NO_REFERENCE_RECORD")
                continue
            r = B.read(rp)
            refs[s] = {"sha256": B.filehash(rp), "passes": r["passes"],
                       "failure_category": r.get("failure_category"),
                       "primary_optimality_flag": r.get("primary_optimality_flag")}
            if not r["passes"]:
                reasons.append(f"{s}: {r.get('failure_category')}")
            elif r.get("primary_optimality_flag"):
                reasons.append(f"{s}: PRIMARY_OPTIMALITY_FLAG")
        blk = of1["accepted_reference_blocked"][ctx]
        cd = B.v11_ctx_dir(ctx)
        fin = B.read(cd / "final.json")
        ent = {"original_f1_entry": blk, "head_path": blk["head_path"], "head_sha256": blk["head_sha256"],
               "selected_k": blk["selected_k"], "lambda": fin["lambda"], "final_kind": blk["final_kind"],
               "references": refs}
        if B.filehash(B.REPO / blk["head_path"]) != blk["head_sha256"]:
            reasons.append("ORIGINAL_HEAD_HASH_MISMATCH")
        if reasons:
            nadm[ctx] = {**ent, "reasons": reasons, "status": "NOT_ADMITTED_REFERENCE_UNRESOLVED"}
            continue
        e = I.context_record(ctx)
        _, _, zb = I.extraction(ctx, "parent")
        ent.update({"parent_schema_digest": zb["schema_digest"],
                    "parent_model_sha256": e["models"]["parent"]["model_sha256"],
                    "parent_training_extraction_receipt_sha256": zb["receipt_sha256"],
                    "reference_final_head_path": B.read(B.ref_dir(ctx, "final") / "reference.json")["head_path"],
                    "reference_final_head_sha256": B.read(B.ref_dir(ctx, "final") / "reference.json")["head_sha256"],
                    "status": "ADMITTED_UNDER_V11_R1"})
        adm[ctx] = ent
    f1 = {"record_version": B.RECORD_VERSION, "kind": "F1_R1", "utc": B.utc(),
          "F0_R1_sha256": B.filehash(B.FREEZE / "F0_R1.json"), "config_sha256": B.filehash(B.CONFIG_PATH),
          "code_sha256": B.code_hashes(), "original_F1_sha256": B.config()["original"]["f1_sha256"],
          "admitted": adm, "not_admitted": nadm, "n_admitted": len(adm), "n_original_admitted": len(of1["admitted"]),
          "combined_admitted": len(of1["admitted"]) + len(adm), "expected": 183,
          "counters_at_f1": B.counters(), "reference_check": None}
    vp = B.VERIFY / "reference_check_1.json"
    if vp.exists():
        f1["reference_check"] = {"path": B.rel(vp), "sha256": B.filehash(vp)}
    return B.write_json(p, f1, exclusive=True)
