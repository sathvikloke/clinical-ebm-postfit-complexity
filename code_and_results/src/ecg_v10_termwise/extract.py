from __future__ import annotations

import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import inventory as I

HISTORICAL_MODULES = ("src/ecg_public_selection_v8/data.py", "src/ecg_public_selection_v8/common.py",
                      "src/ecg_smart_reciprocal/data.py", "src/ecg_smart_reciprocal/common.py")
OWN_MODULES = ("src/ecg_v10_termwise/__init__.py", "src/ecg_v10_termwise/common.py",
               "src/ecg_v10_termwise/inventory.py", "src/ecg_v10_termwise/extract.py",
               "scripts/v10_termwise.py")


def slug(ctx: str) -> str:
    return ctx.replace("/", "__")


def float_digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8")).copy()
    a[np.isnan(a)] = np.float64("nan")
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def v8_matrix_digest(X, nominal_mask, features, encoder_digest) -> str:
    return C.digest({"matrix": float_digest(X), "nominal_mask": [bool(b) for b in nominal_mask],
                     "features": list(features), "encoder": encoder_digest})


def code_hashes() -> dict:
    return {p: C.filehash(C.REPO / p) for p in OWN_MODULES + HISTORICAL_MODULES}


def runtime() -> dict:
    import interpret
    import joblib
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "interpret": interpret.__version__,
            "joblib": joblib.__version__, "executable": str(Path(sys.executable).relative_to(C.REPO))
            if str(sys.executable).startswith(str(C.REPO)) else sys.executable}


def smart_header_ok() -> list:
    from ecg_smart_reciprocal.data import FULL_PREDICTORS
    with open(C.SMART_DERIVATION, newline="") as f:
        header = f.readline().rstrip("\r\n").split(",")
    header = [h.strip().strip('"') for h in header]
    if header[1:] != list(FULL_PREDICTORS) or len(header) != len(FULL_PREDICTORS) + 1:
        raise C.IntegrityError("SMART derivation header differs from the predictor allowlist layout")
    return list(FULL_PREDICTORS)


def smart_predictors() -> np.ndarray:
    from ecg_smart_reciprocal.data import _parse_numeric
    if C.filehash(C.SMART_DERIVATION) != C.SMART_DERIVATION_SHA256:
        raise C.IntegrityError("SMART derivation hash differs")
    cols = smart_header_ok()
    frame = pd.read_csv(C.SMART_DERIVATION, dtype=str, keep_default_na=False, na_filter=False, usecols=cols)
    frame = frame[cols]
    if len(frame) != 4026 or list(frame.columns) != cols:
        raise C.IntegrityError("SMART projected predictor frame shape")
    X, _ = _parse_numeric(frame, cols)
    return X, cols


def public_predictors(name: str, enc: dict, T: np.ndarray):
    from ecg_public_selection_v8.data import transform
    ii = C.read(C.V8_ROOT / f"intake/{name}/intake_receipt.json")
    cp = C.V8_ROOT / f"intake/{name}/private/cohort.parquet"
    if C.filehash(cp) != ii["cohort_parquet_sha256"]:
        raise C.IntegrityError(f"{name}: cohort parquet hash differs from intake receipt")
    feats, types = list(ii["features"]), list(ii["types"])
    if enc["features"] != feats or enc["types"] != types:
        raise C.IntegrityError(f"{name}: encoder feature schema differs from intake")
    cols = ["row_key"] + [f"x{j}" for j in range(len(feats))]
    df = pd.read_parquet(cp, columns=cols)
    if list(df.columns) != cols:
        raise C.IntegrityError("projection")
    sub = df.iloc[T]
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
    return X, feats, nominal, sub.row_key.to_numpy().astype(str), {"columns_read": cols, "file": C.rel(cp)}


def spec_entry(reg: dict, man: dict) -> dict:
    ctx = reg["context_id"]
    e = {"context_id": ctx, "block": reg["block"], "n_train_registry": reg["n_train"],
         "train_rows_digest": reg["train_rows_digest"], "train_inputs_path": reg["train_inputs_path"],
         "train_inputs_sha256": reg["train_inputs_sha256"], "train_inputs_columns_read": ["row"]}
    if reg["block"] == "smart_development":
        pid = ctx.split("/", 1)[1]
        m = man[pid]
        if m["model_path"] is None:
            pc = C.V6_ROOT / "private/parents" / pid / "parent/completion.json"
            comp = C.read(pc)
            mp = pc.parent / comp["attempt"] / "model.joblib"
        else:
            mp = C.REPO / m["model_path"]
        e.update({"parent_model_path": C.rel(mp), "parent_model_sha256": reg["parent_model_sha256"],
                  "encoder_path": None, "encoder_sha256": None,
                  "expected_matrix_digest": m["membership"]["train_matrix_digest"],
                  "matrix_digest_rule": "ecg_smart_interactions.core.array_digest(float64 X[sorted T, full74])",
                  "data_source": C.rel(C.SMART_DERIVATION), "data_source_sha256": C.SMART_DERIVATION_SHA256,
                  "data_columns_read": "74 full predictors by name (outcome column excluded via usecols)"})
    else:
        store = C.REPO / reg["v8_store"]
        comp = C.read(store / "fits/ebm__main__parent/completion.json")
        att = store / "fits/ebm__main__parent" / comp["attempt"]
        tr = C.read(att / "trace.json")
        if C.filehash(att / "trace.json") != comp["files"]["trace.json"]:
            raise C.IntegrityError(f"{ctx}: parent trace hash")
        e.update({"parent_model_path": reg["parent_model_path"], "parent_model_sha256": reg["parent_model_sha256"],
                  "parent_trace_sha256": comp["files"]["trace.json"],
                  "expected_matrix_digest": tr["matrix_digest"], "expected_n_fit": tr["n_fit"],
                  "matrix_digest_rule": "ecg_public_selection_v8.common.matrix_digest(X, nominal, features, enc)"})
        if reg["block"] == "smart_transport":
            e.update({"encoder_path": None, "encoder_sha256": None,
                      "data_source": C.rel(C.SMART_DERIVATION), "data_source_sha256": C.SMART_DERIVATION_SHA256,
                      "data_columns_read": "74 full predictors by name (outcome column excluded via usecols)"})
        else:
            ii = C.read(C.V8_ROOT / f"intake/{reg['block']}/intake_receipt.json")
            e.update({"encoder_path": reg["encoder_path"], "encoder_sha256": reg["encoder_sha256"],
                      "data_source": C.rel(C.V8_ROOT / f"intake/{reg['block']}/private/cohort.parquet"),
                      "data_source_sha256": ii["cohort_parquet_sha256"],
                      "data_columns_read": "row_key and x0..x{p-1} predictor columns (y, group, patient excluded)"})
    return e


def training_matrix(e: dict):
    reg = {r["context_id"]: r for r in C.registry()}[e["context_id"]]
    p = C.REPO / e["train_inputs_path"]
    if C.filehash(p) != e["train_inputs_sha256"]:
        raise C.IntegrityError("train inputs hash")
    T = np.sort(pd.read_parquet(p, columns=["row"]).row.to_numpy(np.int64))
    if len(T) != e["n_train_registry"]:
        raise C.IntegrityError("training row count")
    if e["block"] == "smart_development":
        if I.array_digest_smart(T) != e["train_rows_digest"]:
            raise C.IntegrityError("T digest")
        Xall, feats = smart_predictors()
        X = np.ascontiguousarray(Xall[T])
        md = I.array_digest_smart(X)
        info = {"features": feats, "nominal": [False] * len(feats), "encoder_digest": None}
        keys = np.array([f"smart_derivation:{r}" for r in T])
    elif e["block"] == "smart_transport":
        if I.ids_digest_v8(T) != e["train_rows_digest"]:
            raise C.IntegrityError("T digest")
        Xall, feats = smart_predictors()
        X = np.ascontiguousarray(Xall[T])
        md = v8_matrix_digest(X, np.zeros(len(feats), bool), feats, None)
        info = {"features": feats, "nominal": [False] * len(feats), "encoder_digest": None}
        keys = np.array([f"smart_derivation:{r}" for r in T])
    else:
        if I.ids_digest_v8(T) != e["train_rows_digest"]:
            raise C.IntegrityError("T digest")
        ep = C.REPO / e["encoder_path"]
        if C.filehash(ep) != e["encoder_sha256"]:
            raise C.IntegrityError("encoder hash")
        enc = C.read(ep)
        X, feats, nominal, keys, _ = public_predictors(e["block"], enc, T)
        md = v8_matrix_digest(X, nominal, feats, enc["digest"])
        info = {"features": feats, "nominal": [bool(b) for b in nominal], "encoder_digest": enc["digest"]}
    if md != e["expected_matrix_digest"]:
        raise C.IntegrityError(f"{e['context_id']}: reconstructed training matrix digest differs from record")
    return T, X, keys, info, md


def _bins_digest(model):
    try:
        bins = []
        for b in model.bins_:
            bins.append([sorted((str(k), int(v)) for k, v in x.items()) if isinstance(x, dict)
                         else np.asarray(x, dtype=np.float64).tolist() for x in b])
        return C.digest(bins)
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}"


def model_schema(model, info, model_sha) -> dict:
    return {"model_sha256": model_sha, "encoder_digest": info["encoder_digest"],
            "feature_names_in": [str(x) for x in model.feature_names_in_],
            "feature_types_in": [str(x) for x in model.feature_types_in_],
            "term_names": [str(x) for x in model.term_names_],
            "term_features": [[int(v) for v in t] for t in model.term_features_],
            "n_main_terms": int(sum(len(t) == 1 for t in model.term_features_)),
            "n_pair_terms": int(sum(len(t) == 2 for t in model.term_features_)),
            "n_higher_terms": int(sum(len(t) > 2 for t in model.term_features_)),
            "bins_digest": _bins_digest(model),
            "term_scores_shapes": [list(np.shape(s)) for s in model.term_scores_]}


def traverse(model, X):
    intercept = np.asarray(model.intercept_, dtype=np.float64).ravel()
    if intercept.shape != (1,):
        raise C.IntegrityError("unexpected intercept shape")
    n, k = X.shape[0], len(model.term_features_)
    Z = np.empty((n, k), dtype=np.float64)
    logit = np.empty(n, dtype=np.float64)
    chunks = 0
    te = time.perf_counter()
    for s in range(0, n, C.CHUNK_ROWS):
        arr = np.asarray(model.eval_terms(X[s:s + C.CHUNK_ROWS]), dtype=np.float64)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.shape != (min(C.CHUNK_ROWS, n - s), k):
            raise C.IntegrityError(f"unexpected eval_terms shape {arr.shape}")
        Z[s:s + C.CHUNK_ROWS] = arr
        chunks += 1
    t_terms = time.perf_counter() - te
    td = time.perf_counter()
    for s in range(0, n, C.CHUNK_ROWS):
        d = np.asarray(model.decision_function(X[s:s + C.CHUNK_ROWS]), dtype=np.float64)
        if d.shape != (min(C.CHUNK_ROWS, n - s),):
            raise C.IntegrityError(f"unexpected decision_function shape {d.shape}")
        logit[s:s + C.CHUNK_ROWS] = d
    t_dec = time.perf_counter() - td
    return intercept, Z, logit, chunks, t_terms, t_dec


def profile(ctx: str, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    spec_path = C.PRIVATE / "EXTRACTION_SPEC.json"
    spec = C.read(spec_path)
    if C.filehash(spec_path) != C.read(C.PRIVATE / "EXTRACTION_SPEC.sha256.json")["sha256"]:
        raise C.IntegrityError("extraction spec changed after freeze")
    if code_hashes() != spec["code_sha256"]:
        raise C.IntegrityError("extractor source differs from frozen spec")
    e = {x["context_id"]: x for x in spec["profiles"]}[ctx]
    T, X, keys, info, md = training_matrix(e)
    t_data = time.perf_counter() - t0
    mp = C.REPO / e["parent_model_path"]
    if C.filehash(mp) != e["parent_model_sha256"]:
        raise C.IntegrityError("parent model hash")
    import joblib
    tl = time.perf_counter()
    model = joblib.load(mp)
    t_load = time.perf_counter() - tl
    if int(model.n_features_in_) != X.shape[1]:
        raise C.IntegrityError("feature count differs from model")
    try:
        schema = model_schema(model, info, e["parent_model_sha256"])
    except Exception as exc:
        schema = {"model_sha256": e["parent_model_sha256"], "error": f"{type(exc).__name__}: {exc}"[:300],
                  "term_features": [[int(v) for v in t] for t in model.term_features_],
                  "n_main_terms": int(sum(len(t) == 1 for t in model.term_features_)),
                  "n_pair_terms": int(sum(len(t) == 2 for t in model.term_features_))}
    intercept, Z, logit, chunks, t_terms, t_dec = traverse(model, X)
    n, k = Z.shape
    finite = bool(np.isfinite(Z).all() and np.isfinite(logit).all())
    recon = float(np.max(np.abs(intercept[0] + Z.sum(axis=1) - logit)))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "Z.npy", Z)
    np.save(out_dir / "row_keys.npy", keys.astype("U"))
    C.write(out_dir / "schema.json", schema)
    const_cols = int(np.sum(np.ptp(Z, axis=0) == 0.0))
    saved = sum((out_dir / f).stat().st_size for f in ("Z.npy", "row_keys.npy", "schema.json"))
    ru = resource.getrusage(resource.RUSAGE_SELF)
    status = "ACCEPTED" if finite and recon <= C.RECON_TOL and Z.shape == (n, k) else "REJECTED"
    return {"context_id": ctx, "status": status, "rows": int(n), "terms": int(k),
            "n_main_terms": schema["n_main_terms"], "n_pair_terms": schema["n_pair_terms"],
            "n_constant_term_columns_on_T": const_cols, "shape": [int(n), int(k)], "chunks": chunks,
            "chunk_rows_max": C.CHUNK_ROWS, "eval_terms_traversals": 1, "decision_function_traversals": 1,
            "row_coverage": {"rows_extracted": int(n), "registry_n_train": int(e["n_train_registry"]),
                             "train_rows_digest_match": True, "matrix_digest_match": True},
            "finite": finite, "reconstruction_max_abs": recon, "reconstruction_tolerance": C.RECON_TOL,
            "intercept": float(intercept[0]), "seconds_data": t_data, "seconds_model_load": t_load,
            "seconds_eval_terms": t_terms, "seconds_decision_function": t_dec,
            "seconds_total_in_child": time.perf_counter() - t0,
            "peak_rss_bytes_getrusage": int(ru.ru_maxrss), "peak_rss_unit_note": "macOS ru_maxrss is bytes",
            "saved_bytes": int(saved), "Z_sha256": C.filehash(out_dir / "Z.npy"), "Z_float_digest": float_digest(Z),
            "row_keys_sha256": C.filehash(out_dir / "row_keys.npy"), "schema_digest": C.digest(schema),
            "schema_sha256": C.filehash(out_dir / "schema.json"), "matrix_digest": md,
            "labels_read": False, "evaluation_rows_read": False}
