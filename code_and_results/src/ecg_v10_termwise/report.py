from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import common as C
from . import extract as E
from . import inventory as I


def _public_matrix(cache, name, enc, rows):
    from ecg_public_selection_v8.data import transform
    if name not in cache:
        ii = C.read(C.V8_ROOT / f"intake/{name}/intake_receipt.json")
        cp = C.V8_ROOT / f"intake/{name}/private/cohort.parquet"
        if C.filehash(cp) != ii["cohort_parquet_sha256"]:
            raise C.IntegrityError("cohort hash")
        feats, types = list(ii["features"]), list(ii["types"])
        df = pd.read_parquet(cp, columns=["row_key"] + [f"x{j}" for j in range(len(feats))])
        n, p = len(df), len(feats)
        xnum = np.full((n, p), np.nan)
        xcat = np.full((n, p), None, dtype=object)
        for j, t in enumerate(types):
            col = df[f"x{j}"]
            if t == "continuous":
                xnum[:, j] = col.to_numpy(dtype=np.float64)
            else:
                xcat[:, j] = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in col]
        cache[name] = (xnum, xcat, feats, types)
    xnum, xcat, feats, types = cache[name]
    if enc["features"] != feats or enc["types"] != types:
        raise C.IntegrityError("encoder schema")
    X = transform(enc, xnum[rows], xcat[rows])
    return E.v8_matrix_digest(X, [t == "nominal" for t in types], feats, enc["digest"]), X.shape


def datacheck() -> dict:
    p = C.PRIVATE / "training_matrix_datacheck.json"
    if p.exists():
        return C.read(p)
    t0 = time.perf_counter()
    inv = pd.read_csv(C.TRACKED / "model_inventory.csv")
    regs = C.registry()
    man = C.v6_manifest()
    smartX, sfeats = E.smart_predictors()
    cache, out = {}, []
    for reg in regs:
        ctx, blk = reg["context_id"], reg["block"]
        df = pd.read_parquet(C.REPO / reg["train_inputs_path"], columns=["row", "cal_fold"])
        rows, cal = df.row.to_numpy(np.int64), df.cal_fold.to_numpy(np.int64)
        T = np.sort(rows)
        sets = [("final_parent", T)] + [(f"clone_c{j}", np.setdiff1d(T, np.sort(rows[cal == j]))) for j in range(3)]
        for role, R in sets:
            rec = {"context_id": ctx, "block": blk, "role": role, "n_rows": int(len(R))}
            try:
                if blk == "smart_development":
                    got = I.array_digest_smart(np.ascontiguousarray(smartX[R]))
                    if role == "final_parent":
                        want = man[ctx.split("/", 1)[1]]["membership"]["train_matrix_digest"]
                    else:
                        mp = C.REPO / inv[(inv.context_id == ctx) & (inv.role == role) & (inv.file_kind == "model")].path.iloc[0]
                        comp = C.read(mp.parent.parent / "completion.json")
                        tp = mp.parent / "fit_trace.json"
                        if C.filehash(tp) != comp["files"]["fit_trace.json"]:
                            raise C.IntegrityError("trace hash")
                        want = C.read(tp)["matrix_digest"]
                    shape = [int(len(R)), smartX.shape[1]]
                else:
                    sub = "ebm__main__parent" if role == "final_parent" else f"ebm__main__{role.replace('_', '__')}"
                    fd = C.REPO / reg["v8_store"] / "fits" / sub
                    comp = C.read(fd / "completion.json")
                    att = fd / comp["attempt"]
                    if C.filehash(att / "trace.json") != comp["files"]["trace.json"]:
                        raise C.IntegrityError("trace hash")
                    want = C.read(att / "trace.json")["matrix_digest"]
                    if blk == "smart_transport":
                        got = E.v8_matrix_digest(np.ascontiguousarray(smartX[R]), np.zeros(len(sfeats), bool), sfeats, None)
                        shape = [int(len(R)), smartX.shape[1]]
                    else:
                        enc = C.read(att / "encoder.json")
                        if C.filehash(att / "encoder.json") != comp["files"]["encoder.json"]:
                            raise C.IntegrityError("encoder hash")
                        got, shape = _public_matrix(cache, blk, enc, R)
                rec.update({"matrix_digest_match": got == want, "n_features": int(shape[1])})
            except Exception as exc:
                rec.update({"matrix_digest_match": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
            out.append(rec)
    res = {"utc": C.utc(), "seconds": time.perf_counter() - t0, "model_loads": 0, "labels_read": False,
           "records": out}
    C.write(p, res)
    return res


def timing_proxy() -> dict:
    p = C.PRIVATE / "synthetic_timing_proxy.json"
    if p.exists():
        return C.read(p)
    from . import termwise as W
    rng = np.random.default_rng(7)
    out = []
    for label, n, k in (("arrhythmia_clone_like", 229, 329), ("smart_clone_like", 2149, 124),
                        ("diabetes_clone_like", 10667, 97)):
        Z = rng.normal(0, 0.3, (n, k))
        eta = -2.0 + Z[:, :10].sum(axis=1)
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        lam = W.lambda_max(Z, y) * W.ratios()[16]
        t = time.perf_counter()
        h = W.fit(Z, y, lam, label, f"timing_proxy_{label}")
        out.append({"shape_label": label, "n": n, "terms": k, "ratio_k": 16, "seconds": time.perf_counter() - t,
                    "nit": h.optimizer.get("nit"), "kkt_max_violation": W.kkt(h.b, h.beta, Z, y, lam)["max_violation"]})
    res = {"utc": C.utc(), "synthetic_only": True, "records": out,
           "caveat": "synthetic Gaussian contributions; real term matrices have different conditioning, sparsity and constant columns"}
    C.write(p, res)
    return res


def forecast(receipts, proxy) -> dict:
    regs = C.registry()
    inv = pd.read_csv(C.TRACKED / "model_inventory.csv")
    m = inv[inv.file_kind == "model"]
    rate, terms = {}, {}
    for r in receipts:
        blk = r["context_id"].split("/")[0]
        rate[blk] = (r["seconds_eval_terms"] + r["seconds_decision_function"]) / (r["rows"] * r["terms"])
        terms[blk] = r["terms"]
    load = {r["context_id"].split("/")[0]: r["seconds_model_load"] for r in receipts}
    blocks = {}
    for reg in regs:
        b = blocks.setdefault(reg["block"], {"contexts": 0, "parents": 0, "clones": 0, "parent_rows": 0,
                                             "clone_rows_fit_plus_held": 0})
        b["contexts"] += 1
        b["parents"] += 1
        b["clones"] += 3
        b["parent_rows"] += int(reg["n_train"])
        b["clone_rows_fit_plus_held"] += 3 * int(reg["n_train"])
    total_s, total_bytes = 0.0, 0
    for blk, b in blocks.items():
        cells = (b["parent_rows"] + b["clone_rows_fit_plus_held"]) * terms[blk]
        trav = cells * rate[blk]
        loads = (b["parents"] + b["clones"]) * load[blk]
        b.update({"assumed_terms_per_model": terms[blk], "measured_traversal_seconds_per_row_term": rate[blk],
                  "term_cells": int(cells), "forecast_traversal_seconds": trav,
                  "forecast_model_load_seconds": loads, "forecast_float64_bytes": int(cells * 8)})
        total_s += trav + loads
        total_bytes += int(cells * 8)
    per_ctx_fits = 3 * 32 + 1
    return {"basis": "five accepted final-parent profiles; per-block throughput and term count assumed for unprofiled parents and clones",
            "blocks": blocks, "forecast_extraction_seconds_total": total_s,
            "forecast_data_preparation_seconds_upper": 183 * 0.6,
            "forecast_private_storage_bytes": total_bytes,
            "extraction_uncertainty": ["clone term counts can differ (arrhythmia main-term count equals feature count; pair count fixed at k=50 by recipe)",
                                       "model load time dominated by joblib deserialization; measured 0.10-0.51 s",
                                       "single measurement per block; no repeat timing; warm file cache unknown"],
            "future_optimizer_fits": {"per_context_max": per_ctx_fits, "rule": "3 clones x 32 non-alias ratios + 1 final refit; ratio k=0 is the analytic intercept-only alias",
                                      "total_max": 183 * per_ctx_fits, "measured_real_optimizer_seconds": None,
                                      "synthetic_timing_proxy": proxy["records"],
                                      "note": "no real termwise optimizer has been run; real fitting time is unmeasured"},
            "not_forecast": ["real optimizer convergence and failure rates", "held-loss computation and selection",
                             "prediction export, verification and packaging", "Codex outcome analysis"]}


def main():
    C.TRACKED.mkdir(parents=True, exist_ok=True)
    dc = datacheck()
    recs = dc["records"]
    dsum = {"parents_checked": sum(r["role"] == "final_parent" for r in recs),
            "clones_checked": sum(r["role"] != "final_parent" for r in recs),
            "matrix_digest_matches": sum(bool(r["matrix_digest_match"]) for r in recs),
            "failures": [r for r in recs if not r["matrix_digest_match"]], "seconds": dc["seconds"],
            "model_loads": 0, "labels_read": False}
    cov = C.read(C.TRACKED / "coverage.json")
    cov["training_matrix_reconstruction"] = dsum
    C.write(C.TRACKED / "coverage.json", cov)
    spec = C.read(C.PRIVATE / "EXTRACTION_SPEC.json")
    C.write(C.TRACKED / "EXTRACTION_SPEC.json", spec)
    receipts = []
    for ctx in C.PROFILE_CONTEXTS:
        r = C.read(C.PRIVATE / "profiles" / E.slug(ctx) / "receipt.json")
        receipts.append({k: v for k, v in r.items() if k not in ("traceback", "stderr_tail")})
    ledger = [json.loads(x) for x in (C.PRIVATE / "profile_start_ledger.jsonl").read_text().splitlines() if x.strip()]
    C.write(C.TRACKED / "profile_receipts.json",
            {"spec_sha256": C.filehash(C.PRIVATE / "EXTRACTION_SPEC.json"), "profile_starts": len(ledger),
             "max_profile_starts": C.MAX_PROFILE_STARTS, "retries": 0, "accepted": sum(r["status"] == "ACCEPTED" for r in receipts),
             "start_ledger": ledger, "receipts": receipts,
             "private_matrices": "artifacts/manuscript_strengthening/v10/termwise/profiles/<context>/ (untracked)"})
    proxy = timing_proxy()
    syn = C.read(C.PRIVATE / "synthetic_run.json")
    from . import termwise as W
    led = [json.loads(x) for x in W.LEDGER.read_text().splitlines() if x.strip()]
    by = {}
    for x in led:
        k = "pytest" if x["purpose"].startswith(("test_", "pytest")) else ("timing_proxy" if x["purpose"].startswith("timing_proxy") else "synthetic_suite")
        by[k] = by.get(k, 0) + 1
    syn["start_accounting"] = {"cumulative_synthetic_optimizer_starts": len(led), "ceiling": C.MAX_SYNTHETIC_STARTS,
                               "by_source": by}
    syn["timing_proxy"] = proxy
    C.write(C.TRACKED / "synthetic_results.json", syn)
    C.write(C.TRACKED / "resource_forecast.json", forecast(receipts, proxy))
    names = sorted(p.name for p in C.TRACKED.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    with open(C.TRACKED / "SHA256SUMS", "w", newline="\n") as f:
        for n in names:
            f.write(f"{C.filehash(C.TRACKED / n)}  {n}\n")
    print(json.dumps({"datacheck": {k: v for k, v in dsum.items() if k != "failures"}, "n_fail": len(dsum["failures"]),
                      "synthetic_starts": len(led), "by": by}))
