

from __future__ import annotations

import csv

import joblib
import numpy as np
import pandas as pd

from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba
from ecg_smart_reciprocal.data import _parse_numeric, row_vector_hashes

from .core import OUTCOME, REPO, IntegrityError, filehash, read, utc, write

READER = ("csv.reader header-name check (duplicates/missing rejected) then pandas.read_csv(usecols=exact ordered "
          "predictor allowlist, dtype=str, keep_default_na=False, na_filter=False), explicit reorder, outcome-absent "
          "assertions, inherited strict numeric parser")


class ExportError(RuntimeError):
    pass


def read_predictors(path, allowlist, outcome=OUTCOME):
    allowlist = list(allowlist)
    if outcome in allowlist or len(set(allowlist)) != len(allowlist):
        raise ExportError("allowlist must be unique and exclude the outcome")
    with open(path, newline="") as fh:
        header = next(csv.reader(fh))
    dup = sorted({h for h in header if header.count(h) > 1})
    if dup:
        raise ExportError(f"duplicate header names {dup}")
    missing = [c for c in allowlist if c not in header]
    if missing:
        raise ExportError(f"external header lacks required predictors {missing}")
    frame = pd.read_csv(path, usecols=allowlist, dtype=str, keep_default_na=False, na_filter=False)
    if outcome in frame.columns or set(frame.columns) != set(allowlist):
        raise ExportError("unauthorized column present after usecols parse")
    frame = frame[allowlist]
    X, missing_counts = _parse_numeric(frame, allowlist)
    return X, missing_counts, header


def label_blind_flags(X_ext, X_derivation):
    eh = row_vector_hashes(X_ext)
    dh = set(row_vector_hashes(X_derivation))
    counts = pd.Series(eh).value_counts()
    return pd.DataFrame({"external_row": np.arange(len(eh)), "vector_hash": eh,
                         "within_external_group_size": [int(counts[h]) for h in eh],
                         "cross_derivation_overlap": [h in dh for h in eh]})


def support_masks(X_ext, full, compact):

    age = X_ext[:, full.index("Age")]
    cidx = [full.index(c) for c in compact]
    return pd.DataFrame({"external_row": np.arange(len(X_ext)), "age_lt65": (~np.isnan(age)) & (age < 65),
                         "age_ge65": (~np.isnan(age)) & (age >= 65), "age_missing": np.isnan(age),
                         "full74_complete": ~np.isnan(X_ext).any(axis=1),
                         "compact25_complete": ~np.isnan(X_ext[:, cidx]).any(axis=1)})


def score_entry(entry, X_ext, full, compact):
    model = joblib.load(REPO / entry["model_path"])
    if filehash(REPO / entry["model_path"]) != entry["model_sha256"]:
        raise ExportError(f"model changed after F1: {entry['arm']} r{entry['repeat']}")
    cols = entry["features"]
    if cols != (full if entry["input"] == "F" else compact):
        raise ExportError("feature list mismatch")
    Xm = np.ascontiguousarray(X_ext[:, [full.index(c) for c in cols]])
    if list(model.classes_) != [0, 1] or int(model.n_features_in_) != len(cols):
        raise ExportError("model class order or dimension differs")
    raw = positive_proba(model, Xm)
    cal, n_clip = apply_sigmoid(entry["calibration"], raw)
    return raw, cal, cal >= entry["cutoff"], n_clip


def export_all(root, inventory, f1_sha, cfg, ds):

    d = cfg["data"]
    path = REPO / d["external"]
    source_sha = filehash(path)
    if source_sha != d["external_sha256"]:
        raise ExportError("external source hash differs")
    full, compact = list(ds.full), list(ds.compact)
    opening = {"utc_before_first_read": utc(), "f1_sha256": f1_sha, "source": d["external"],
               "source_sha256": source_sha, "reader": READER, "allowlist": full,
               "bi1": cfg["data"]["exposure"], "claude_outcome_access": "none: outcome values never parsed, "
               "materialized or evaluated; file hashing/CSV parsing may physically read bytes of other columns",
               "prior_access": "historical v1 predictor-only exports (2026-11-27) and BI-1 preview exist; this is a "
                               "new v4 freeze, not first-ever access"}
    write(root / "external" / "v4_predictor_opening_receipt.json", opening)
    X, missing_counts, header = read_predictors(path, full)
    n = X.shape[0]
    flags = label_blind_flags(X, ds.X)
    masks = support_masks(X, full, compact)
    priv = root / "external" / "private"
    (priv / "predictions").mkdir(parents=True, exist_ok=True)
    flags.to_parquet(priv / "overlap_flags.parquet", index=False)
    masks.to_parquet(priv / "support_masks.parquet", index=False)
    exports = []
    for e in inventory:
        raw, cal, flag, n_clip = score_entry(e, X, full, compact)
        out = pd.DataFrame({"external_row": np.arange(n), "arm": e["arm"], "repeat": e["repeat"], "raw": raw,
                            "calibrated": cal, "policy_positive": flag, "model_identity": e["model_identity"],
                            "model_sha256": e["model_sha256"], "source_sha256": source_sha,
                            "within_external_group_size": flags.within_external_group_size.to_numpy(),
                            "cross_derivation_overlap": flags.cross_derivation_overlap.to_numpy()})
        p = priv / "predictions" / f"{e['arm']}__r{e['repeat']}.parquet"
        if p.exists():
            raise ExportError(f"refusing to overwrite accepted export {p.name}")
        out.to_parquet(p, index=False)
        exports.append({"arm": e["arm"], "repeat": e["repeat"], "path": str(p.relative_to(root)),
                        "sha256": filehash(p), "rows": int(n), "columns": list(out.columns),
                        "model_identity": e["model_identity"], "model_sha256": e["model_sha256"],
                        "calibrator_sha256": e["calibrator_sha256"], "cutoff_repr": e["cutoff_repr"],
                        "calibrated_clipped": int(n_clip), "physical_owner": e["physical_owner"]})
    inv = {"utc": utc(), "f1_sha256": f1_sha, "source_sha256": source_sha, "rows_parsed": int(n),
           "missing_values_by_column_total": int(sum(missing_counts.values())),
           "rows_with_any_full_missing": int((~masks.full74_complete).sum()),
           "within_external_duplicate_rows": int((flags.within_external_group_size > 1).sum()),
           "cross_derivation_overlap_rows": int(flags.cross_derivation_overlap.sum()),
           "header_columns": len(header), "exports": exports,
           "private_alignment": {"overlap_flags": "external/private/overlap_flags.parquet",
                                 "support_masks": "external/private/support_masks.parquet",
                                 "overlap_flags_sha256": filehash(priv / "overlap_flags.parquet"),
                                 "support_masks_sha256": filehash(priv / "support_masks.parquet")},
           "note": "24 predefined logical entries applied to one external release; no outcome parsed by Claude"}
    write(root / "external" / "export_inventory.json", inv)
    return inv


def verify_exports(root, inventory, cfg, ds):

    full, compact = list(ds.full), list(ds.compact)
    X, _, _ = read_predictors(REPO / cfg["data"]["external"], full)
    inv = read(root / "external" / "export_inventory.json")
    by = {(e["arm"], e["repeat"]): e for e in inv["exports"]}
    expected_cols = cfg["exports"]["columns"]
    checks, max_diff = [], 0.0
    phys = {}
    for e in inventory:
        ex = by.get((e["arm"], e["repeat"]))
        rec = {"arm": e["arm"], "repeat": e["repeat"], "status": "PASS", "problems": []}
        if ex is None:
            rec.update(status="FAIL", problems=["missing export"])
            checks.append(rec)
            continue
        p = root / ex["path"]
        if filehash(p) != ex["sha256"]:
            rec["problems"].append("export hash changed")
        df = pd.read_parquet(p)
        if list(df.columns) != expected_cols or OUTCOME in df.columns:
            rec["problems"].append("schema")
        if len(df) != cfg["exports"]["rows_per_export_expected"] or not np.array_equal(df.external_row.to_numpy(),
                                                                                       np.arange(len(X))):
            rec["problems"].append("row coverage/order")
        raw, cal, flag, _ = score_entry(e, X, full, compact)
        d = float(max(np.max(np.abs(raw - df.raw.to_numpy())), np.max(np.abs(cal - df.calibrated.to_numpy()))))
        max_diff = max(max_diff, d)
        if d != 0.0 or not np.array_equal(flag, df.policy_positive.to_numpy()):
            rec["problems"].append(f"reproduction max diff {d}")
        if not (np.isfinite(df.raw).all() and df.raw.between(0, 1).all() and df.calibrated.between(0, 1).all()):
            rec["problems"].append("probability bounds")
        if df.policy_positive.dtype != bool:
            rec["problems"].append("policy dtype")
        if (df.arm != e["arm"]).any() or (df.repeat != e["repeat"]).any() or \
                (df.model_sha256 != e["model_sha256"]).any() or (df.source_sha256 != inv["source_sha256"]).any():
            rec["problems"].append("identity columns")
        phys.setdefault(e["physical_owner"], []).append(df[["raw", "calibrated", "policy_positive"]])
        if rec["problems"]:
            rec["status"] = "FAIL"
        checks.append(rec)
    alias_ok = all(all(x.equals(v[0]) for x in v[1:]) for v in phys.values())
    return {"checks": checks, "n_pass": sum(c["status"] == "PASS" for c in checks), "n_expected": len(inventory),
            "max_reproduction_diff": max_diff, "aliases_identical": alias_ok,
            "complete": all(c["status"] == "PASS" for c in checks) and len(checks) == len(inventory) and alias_ok}
