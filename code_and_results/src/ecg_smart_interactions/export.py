
from __future__ import annotations

import csv

import joblib
import numpy as np
import pandas as pd

from ecg_smart_reciprocal.data import _parse_numeric

from .core import (ANALYSIS_PATH, ARMS, CONFIG_PATH, REPO, ROOT, array_digest, digest_json, load_config, now,
                   read_json, runtime_identity, runtime_key, scientific_code_digest, sha256_file, write_json,
                   write_parquet)
from .estimators import apply_sigmoid, positive_proba
from .intake import BI1
from .plan import final_specs

EXPORT = ROOT / "external"


class ExportError(RuntimeError):
    pass


def read_external_predictors(path, allowlist: list) -> pd.DataFrame:


    with open(path, newline="") as fh:
        header = next(csv.reader(fh))
    missing = [c for c in allowlist if c not in header]
    if missing:
        raise ExportError(f"external header lacks predictors {missing}")
    outcome = load_config()["inputs"]["label"]
    if outcome in allowlist:
        raise ExportError("outcome column requested")
    frame = pd.read_csv(path, usecols=list(allowlist), dtype=str, keep_default_na=False, na_filter=False)
    if outcome in frame.columns:
        raise ExportError("outcome column present after usecols read")
    return frame[list(allowlist)]


def vector_hashes(X: np.ndarray) -> list:
    from ecg_smart_reciprocal.data import row_vector_hashes
    return list(row_vector_hashes(X))


def final_inventory() -> list:
    cfg = load_config()
    st = read_json(ROOT / "state" / "state.json")["tasks"]
    out = []
    for c in final_specs(cfg):
        rec = st.get(c["task_id"], {})
        if rec.get("state") != "completed":
            raise ExportError(f"final model incomplete: {c['task_id']}")
        d = ROOT / rec["result"]["dir"]
        res = read_json(d / "result.json")
        if sha256_file(d / "model.joblib") != res["model_sha256"]:
            raise ExportError(f"final model hash mismatch {c['task_id']}")
        out.append({"task_id": c["task_id"], "arm": c["arm"], "repeat": c["repeat"], "dir": str(d.relative_to(ROOT)),
                    "identity": res["identity"], "model_sha256": res["model_sha256"],
                    "calibrator_sha256": sha256_file(d / "calibrator.json"), "calibration": res["calibration"],
                    "cutoff": res["threshold"]["cutoff"], "selected_candidate": res["selected_candidate"],
                    "pairs": res["pairs"], "n_fit": res["n_fit"], "fit_events": res["fit_events"]})
    return out


def freeze_and_export(co=None) -> dict:
    from .analysis import development_complete
    if not development_complete():
        raise ExportError("development incomplete")
    if not (ROOT / "tables" / "analysis_summary.json").exists():
        raise ExportError("development analysis outputs missing")
    cfg = load_config()
    inv = final_inventory()
    if len(inv) != 27:
        raise ExportError("expected 27 final models")
    freeze_path = EXPORT / "freeze_receipt.json"
    rt = runtime_identity()
    freeze = {"utc": now(), "config_sha256": sha256_file(CONFIG_PATH), "analysis_sha256": sha256_file(ANALYSIS_PATH),
              "runtime_key": runtime_key(rt), "runtime": rt, "scientific_code": scientific_code_digest(),
              "derivation_sha256": cfg["inputs"]["derivation_sha256"], "final_models": inv,
              "inventory_digest": digest_json(inv), "bi1": BI1}
    if freeze_path.exists():
        prior = read_json(freeze_path)
        if prior["inventory_digest"] != freeze["inventory_digest"]:
            raise ExportError("freeze already exists with a different inventory")
        freeze = prior
    else:
        write_json(freeze_path, freeze)
    freeze_sha = sha256_file(freeze_path)
    ext_path = REPO / cfg["inputs"]["external"]
    if sha256_file(ext_path) != cfg["inputs"]["external_sha256"]:
        raise ExportError("external source hash mismatch")
    full = read_json(ROOT / "intake" / "feature_manifest.json")["full"]
    compact = read_json(ROOT / "intake" / "feature_manifest.json")["compact"]
    write_json(EXPORT / "external_opening_receipt.json", {
        "utc": now(), "freeze_receipt_sha256": freeze_sha, "analysis_sha256": freeze["analysis_sha256"],
        "external_sha256": cfg["inputs"]["external_sha256"], "allowlist": full, "allowlist_digest": digest_json(full),
        "reader": "pandas.read_csv(usecols=allowlist, dtype=str) after header-name check; outcome never parsed",
        "bi1": BI1, "claude_external_evaluation": "none: no outcome loaded, no external metrics computed"})
    frame = read_external_predictors(ext_path, full)
    X, missing = _parse_numeric(frame, full)
    n = X.shape[0]

    from .data import load_dataset
    ds = load_dataset(cfg)
    dh = set(vector_hashes(ds.X))
    eh = vector_hashes(X)
    counts = pd.Series(eh).value_counts()
    flags = pd.DataFrame({"external_row": np.arange(n), "vector_hash": eh,
                          "within_external_group_size": [int(counts[h]) for h in eh],
                          "cross_derivation_overlap": [h in dh for h in eh]})
    write_parquet(EXPORT / "private" / "overlap_flags.parquet", flags)
    exports = []
    for m in inv:
        d = ROOT / m["dir"]
        model = joblib.load(d / "model.joblib")
        cols = full if ARMS[m["arm"]]["input"] == "full" else compact
        Xm = np.ascontiguousarray(X[:, [full.index(c) for c in cols]])
        raw = positive_proba(model, Xm)
        cal, n_clip = apply_sigmoid(m["calibration"], raw)
        flag = cal >= m["cutoff"]
        out = pd.DataFrame({"external_row": np.arange(n), "arm": m["arm"], "repeat": m["repeat"], "raw": raw,
                            "calibrated": cal, "policy_positive": flag, "model_identity": m["identity"],
                            "model_sha256": m["model_sha256"], "source_sha256": cfg["inputs"]["external_sha256"],
                            "within_external_group_size": flags.within_external_group_size,
                            "cross_derivation_overlap": flags.cross_derivation_overlap})
        path = EXPORT / "private" / "predictions" / f"{m['arm']}__r{m['repeat']}.parquet"
        write_parquet(path, out)
        back = pd.read_parquet(path)
        reload_raw = positive_proba(joblib.load(d / "model.joblib"), Xm)
        ok = (len(back) == n and np.isfinite(back.raw).all() and np.isfinite(back.calibrated).all()
              and back.raw.between(0, 1).all() and back.calibrated.between(0, 1).all()
              and np.array_equal(back.raw.to_numpy(), reload_raw) and "Outcome_Occlusion_MI" not in back.columns
              and back.external_row.is_unique)
        if not ok:
            raise ExportError(f"export validation failed {m['task_id']}")
        exports.append({"arm": m["arm"], "repeat": m["repeat"], "path": str(path.relative_to(ROOT)),
                        "sha256": sha256_file(path), "rows": n, "calibrated_clipped": n_clip,
                        "model_identity": m["identity"], "flagged": int(flag.sum()), "verified": True})
    inv_out = {"utc": now(), "freeze_receipt_sha256": freeze_sha, "external_rows_parsed": n,
               "missing_by_column_total": int(sum(missing.values())),
               "within_external_duplicate_rows": int((flags.within_external_group_size > 1).sum()),
               "cross_derivation_overlap_rows": int(flags.cross_derivation_overlap.sum()), "exports": exports,
               "note": "27 predefined procedures x repeats applied to one external source; not 27 cohorts. "
                       "No outcome loaded by Claude; Codex owns outcome analysis."}
    write_json(EXPORT / "export_inventory.json", inv_out)
    return {"exports": len(exports), "rows": n, "freeze_receipt_sha256": freeze_sha}
