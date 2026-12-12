from __future__ import annotations

import resource
import time

import numpy as np

from . import common as C

CHUNK = 2048
RECON_TOL = 1e-9
CALLS = {"eval_terms_calls": 0, "decision_function_calls": 0, "rows_eval_terms": 0, "rows_decision_function": 0,
         "failed_calls": 0, "model_loads": 0}


def _bins_digest(model):
    bins = []
    for b in model.bins_:
        bins.append([sorted((str(k), int(v)) for k, v in x.items()) if isinstance(x, dict)
                     else np.asarray(x, dtype=np.float64).tolist() for x in b])
    return C.digest(bins)


def model_schema(model, model_sha, encoder_digest) -> dict:
    tf = [[int(v) for v in t] for t in model.term_features_]
    return {"model_sha256": model_sha, "encoder_digest": encoder_digest,
            "classes": [int(c) for c in model.classes_],
            "feature_names_in": [str(x) for x in model.feature_names_in_],
            "feature_types_in": [str(x) for x in model.feature_types_in_],
            "term_names": [str(x) for x in model.term_names_], "term_features": tf,
            "n_main_terms": int(sum(len(t) == 1 for t in tf)), "n_pair_terms": int(sum(len(t) == 2 for t in tf)),
            "n_higher_terms": int(sum(len(t) > 2 for t in tf)), "bins_digest": _bins_digest(model),
            "term_scores_shapes": [list(np.shape(s)) for s in model.term_scores_],
            "intercept": [float(v) for v in np.asarray(model.intercept_, np.float64).ravel()]}


def load_model(path, sha):
    import joblib
    if C.filehash(path) != sha:
        raise C.IntegrityError(f"model hash {path}")
    CALLS["model_loads"] += 1
    return joblib.load(path)


def validate_schema(schema):
    if schema["classes"] != [0, 1]:
        raise C.IntegrityError("SCHEMA_MISMATCH: binary target orientation")
    if schema["n_higher_terms"] != 0:
        raise C.IntegrityError("SCHEMA_MISMATCH: higher-order term")
    if len(schema["intercept"]) != 1:
        raise C.IntegrityError("SCHEMA_MISMATCH: multiclass intercept")


def traverse(model, X, stop_at):
    n, q = X.shape[0], len(model.term_features_)
    Z = np.empty((n, q), dtype=np.float64)
    logit = np.empty(n, dtype=np.float64)
    t0 = time.perf_counter()
    chunks = 0
    for s in range(0, n, CHUNK):
        if time.time() >= stop_at:
            raise C.TimeBound("cutoff during eval_terms traversal")
        try:
            arr = np.asarray(model.eval_terms(X[s:s + CHUNK]), dtype=np.float64)
        except Exception:
            CALLS["failed_calls"] += 1
            raise
        CALLS["eval_terms_calls"] += 1
        CALLS["rows_eval_terms"] += min(CHUNK, n - s)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.shape != (min(CHUNK, n - s), q):
            raise C.IntegrityError(f"SCHEMA_MISMATCH: eval_terms shape {arr.shape}")
        Z[s:s + CHUNK] = arr
        chunks += 1
    t1 = time.perf_counter()
    for s in range(0, n, CHUNK):
        if time.time() >= stop_at:
            raise C.TimeBound("cutoff during decision_function traversal")
        try:
            d = np.asarray(model.decision_function(X[s:s + CHUNK]), dtype=np.float64)
        except Exception:
            CALLS["failed_calls"] += 1
            raise
        CALLS["decision_function_calls"] += 1
        CALLS["rows_decision_function"] += min(CHUNK, n - s)
        if d.shape != (min(CHUNK, n - s),):
            raise C.IntegrityError(f"SCHEMA_MISMATCH: decision_function shape {d.shape}")
        logit[s:s + CHUNK] = d
    return Z, logit, chunks, t1 - t0, time.perf_counter() - t1


def training_matrix(e, role, preds, panel):
    from ecg_v10_termwise import inventory as I
    from ecg_v10_termwise.extract import v8_matrix_digest
    m = e["models"][role]
    T = panel["T"]
    fit = T if role == "parent" else T[panel["cal"] != int(role[1])]
    blk = e["block"]
    if blk == "smart_development" or blk == "smart_transport":
        Xall, feats = preds.smart()
        X = np.ascontiguousarray(Xall[T])
        Xf = np.ascontiguousarray(Xall[fit])
        if blk == "smart_development":
            got = I.array_digest_smart(Xf)
        else:
            got = v8_matrix_digest(Xf, np.zeros(len(feats), bool), feats, None)
        keys = np.array([f"smart_derivation:{r}" for r in T])
        enc_digest = None
        cols = {"file": "artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
                "columns_read": "74 full predictors (outcome excluded by usecols)"}
    else:
        ep = C.REPO / m["encoder_path"]
        if C.filehash(ep) != m["encoder_sha256"]:
            raise C.IntegrityError("HASH_MISMATCH: encoder")
        enc = C.read(ep)
        X, feats, nominal, keys, cols = preds.public_matrix(blk, enc, T)
        Xf, _, _, _, _ = preds.public_matrix(blk, enc, fit)
        got = v8_matrix_digest(Xf, nominal, feats, enc["digest"])
        enc_digest = enc["digest"]
    if got != m["expected_matrix_digest"]:
        raise C.IntegrityError(f"HASH_MISMATCH: reconstructed {role} fit-row matrix digest")
    return X, keys, enc_digest, cols, got


def eval_matrix(e, preds):
    blk = e["block"]
    m = e["models"]["parent"]
    E = np.asarray(e["eval"]["rows"], np.int64)
    if blk == "smart_transport":
        X, feats = preds.smart_external(e["eval"]["predictor_source"], e["eval"]["predictor_source_sha256"])
        keys = np.array([f"smart_external:{i}" for i in range(len(X))])
        return X, keys, None, {"file": e["eval"]["predictor_source"],
                               "columns_read": "74 full predictors (outcome excluded by usecols)"}
    if blk == "smart_development":
        Xall, feats = preds.smart()
        return (np.ascontiguousarray(Xall[E]), np.array([f"smart_derivation:{r}" for r in E]), None,
                {"file": "artifacts/public_readiness/acs/SMART_Derivation_dataset.csv",
                 "columns_read": "74 full predictors (outcome excluded by usecols)"})
    ep = C.REPO / m["encoder_path"]
    if C.filehash(ep) != m["encoder_sha256"]:
        raise C.IntegrityError("HASH_MISMATCH: encoder")
    enc = C.read(ep)
    X, feats, nominal, keys, cols = preds.public_matrix(blk, enc, E)
    return X, keys, enc["digest"], cols


def extract_terms(model, model_sha, X, keys, enc_digest, out_dir, stop_at) -> dict:
    t0 = time.perf_counter()
    schema = model_schema(model, model_sha, enc_digest)
    validate_schema(schema)
    if int(model.n_features_in_) != X.shape[1]:
        raise C.IntegrityError("SCHEMA_MISMATCH: feature count")
    Z, logit, chunks, t_terms, t_dec = traverse(model, X, stop_at)
    finite = bool(np.isfinite(Z).all() and np.isfinite(logit).all())
    if not finite:
        raise C.IntegrityError("NONFINITE_EXTRACTION")
    recon = float(np.max(np.abs(schema["intercept"][0] + Z.sum(axis=1) - logit)))
    if recon > RECON_TOL:
        raise C.IntegrityError(f"RECONSTRUCTION_FAILED {recon}")
    if len(np.unique(keys)) != len(keys) or Z.shape[0] != len(keys):
        raise C.IntegrityError("MEMBERSHIP_MISMATCH: keys")
    sd = C.digest(schema)
    hz = C.write_npy(out_dir / "Z.npy", Z)
    hk = C.write_npy(out_dir / "row_keys.npy", np.asarray(keys).astype("U"))
    hl = C.write_npy(out_dir / "native_logit.npy", logit)
    hs = C.write_json(out_dir / "schema.json", schema, exclusive=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"rows": int(Z.shape[0]), "terms": int(Z.shape[1]), "n_main_terms": schema["n_main_terms"],
            "n_pair_terms": schema["n_pair_terms"], "chunks": chunks, "reconstruction_max_abs": recon,
            "reconstruction_tolerance": RECON_TOL, "schema_digest": sd, "Z_float_digest": C.float_digest(Z),
            "row_keys_digest": C.keys_digest(keys), "native_logit_float_digest": C.float_digest(logit),
            "files": {"Z.npy": hz, "row_keys.npy": hk, "native_logit.npy": hl, "schema.json": hs},
            "seconds_eval_terms": t_terms, "seconds_decision_function": t_dec,
            "seconds_extract_total": time.perf_counter() - t0, "peak_rss_bytes": int(ru.ru_maxrss),
            "bytes": int(Z.nbytes + logit.nbytes), "dtype": "float64", "native_intercept": schema["intercept"][0]}, Z, logit
