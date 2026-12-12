
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_smart_reciprocal import protect

from .common import OUT, PROTECTED_ROOTS, REPO, SMART, guard, now, read_json, sha256_file, write_json
from .intake import ARMS_ALL, CAL_EDGES, D2_PAIRS, D3_ARMS, D4_ARMS, FOLDS, REPEATS

DIAG = OUT / "diagnostics"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")


def _m(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": roc_auc_score(y, p, max_fpr=0.1), "ap": average_precision_score(y, p),
            "auroc": roc_auc_score(y, p), "bce": float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))),
            "brier": float(np.mean((p - y) ** 2))}


def _bins_independent(p):

    out = np.full(p.shape, -1)
    for k in range(len(CAL_EDGES) - 1):
        lo, hi = CAL_EDGES[k], CAL_EDGES[k + 1]
        m = (p >= lo) & ((p < hi) if k < len(CAL_EDGES) - 2 else (p <= hi))
        out[m] = k
    return out


def _load_oof(arm, repeat, labels):
    rec = next(o for o in read_json(OUT / "intake" / "model_oof_binding.json")["oof"]
               if o["arm"] == arm and o["repeat"] == repeat)
    f = pd.read_parquet(guard(REPO / rec["path"]))
    return f.merge(labels, on="row_index", validate="one_to_one").sort_values("row_index").reset_index(drop=True)


def verify(tol=1e-10) -> dict:
    checks, fails = [], []

    def check(name, ok, detail=None):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            fails.append(name)

    labels = pd.read_parquet(guard(SMART / "intake" / "private" / "derivation_labels.parquet"))
    fold_tab = pd.read_csv(guard(SMART / "tables" / "fold_metrics.csv"))


    fs = pd.read_csv(DIAG / "D1_feature_support.csv")
    check("D1_74_predictors", len(fs) == 74 and fs["feature"].is_unique)
    check("D1_compact_25", int(fs["compact_member"].astype(str).eq("True").sum()) == 25)
    check("D1_missing_plus_nonmissing", bool((fs["missing"] + fs["nonmissing"] == 4026).all()))
    ms = pd.read_csv(DIAG / "D1_missingness_support.csv")
    for inp in ("full_74", "compact_25"):
        b = ms[(ms["input"] == inp) & (ms["row_type"] == "missing_count_bin")]
        check(f"D1_{inp}_bins_sum_4026", int(b["rows"].sum()) == 4026 and int(b["positives"].sum()) == 210)
        check(f"D1_{inp}_bins_pos_plus_neg", bool((b["positives"] + b["negatives"] == b["rows"]).all()))
    dup = read_json(DIAG / "D1_duplicate_support.json")
    check("D1_reconciliation", dup["reconciliation"]["match"], dup["reconciliation"])
    check("D1_group_isolation", dup["all_folds_group_isolated"])


    cb = pd.read_csv(DIAG / "D2_calibration_bins.csv")
    pq = pd.read_csv(DIAG / "D2_probability_quality.csv")
    sm = pd.read_csv(DIAG / "D2_stratum_metrics.csv")
    max_err = {"bins": 0.0, "pq": 0.0, "strata": 0.0}
    for arm in ARMS_ALL:
        for r in REPEATS:
            f = _load_oof(arm, r, labels)
            y, p = f["y"].to_numpy(), f["probability"].to_numpy()
            bi = _bins_independent(p)
            sub = cb[(cb["arm"] == arm) & (cb["repeat"] == r)].sort_values("bin")
            counts = [int((bi == k).sum()) for k in range(len(CAL_EDGES) - 1)]
            events = [int(y[bi == k].sum()) for k in range(len(CAL_EDGES) - 1)]
            check(f"D2_bins_{arm}_{r}", sub["count"].tolist() == counts and sub["events"].tolist() == events
                  and sum(counts) == 4026 and (bi >= 0).all())
            wabs = sum(c * abs(p[bi == k].mean() - y[bi == k].mean()) for k, c in enumerate(counts) if c) / 4026
            row = pq[(pq["arm"] == arm) & (pq["repeat"] == r)].iloc[0]
            mm = _m(y, p)
            for a, b in ((row["weighted_abs_calibration_discrepancy"], wabs), (row["pooled_bce"], mm["bce"]),
                         (row["pooled_brier"], mm["brier"])):
                max_err["pq"] = max(max_err["pq"], abs(a - b))
    check("D2_probability_quality_recomputed", max_err["pq"] < tol, max_err["pq"])

    X = _predictors()
    full = read_json(guard(SMART / "intake" / "feature_manifest.json"))["full_predictors"]
    compact = read_json(guard(SMART / "intake" / "feature_manifest.json"))["compact_predictors"]
    age = X[:, full.index("Age")]
    anyc = np.isnan(X[:, [full.index(c) for c in compact]]).any(axis=1)
    anyf = np.isnan(X).any(axis=1)
    masks = {"age_lt_65": (age < 65), "age_ge_65": (age >= 65), "age_missing": np.isnan(age),
             "compact_complete": ~anyc, "compact_any_missing": anyc, "full_complete": ~anyf, "full_any_missing": anyf}
    n_checked = 0
    for row in sm.itertuples():
        f = _load_oof(row.arm, row.repeat, labels)
        sel = masks[row.stratum][f["row_index"].to_numpy()]
        y, p = f["y"].to_numpy()[sel], f["probability"].to_numpy()[sel]
        ok_support = int(y.sum()) == row.positives and int((1 - y).sum()) == row.negatives
        if not ok_support:
            fails.append(f"D2_strata_support_{row.arm}_{row.stratum}_{row.repeat}")
        if str(row.pooled_pauc) != "INSUFFICIENT_SUPPORT":
            mm = _m(y, p)
            for k in METRICS:
                max_err["strata"] = max(max_err["strata"], abs(float(getattr(row, f"pooled_{k}")) - mm[k]))
            n_checked += 1
        elif y.sum() >= 20 and (1 - y).sum() >= 20:
            fails.append(f"D2_strata_wrong_disposition_{row.arm}_{row.stratum}_{row.repeat}")
    check("D2_strata_pooled_recomputed", max_err["strata"] < tol, {"max_err": max_err["strata"], "rows": n_checked})
    ov = pd.read_csv(DIAG / "D2_error_overlap.csv")
    ok = True
    for row in ov.itertuples():
        ok &= row.both + row.only_first + row.only_second + row.neither == row.denominator
        ok &= row.denominator == (row.positives if row.error_type == "missed_positive" else row.negatives)
        if row.error_type == "missed_positive":
            ok &= abs((1 - (row.both + row.only_first) / row.positives) - row.first_sensitivity) < 1e-12
            ok &= abs((1 - (row.both + row.only_second) / row.positives) - row.second_sensitivity) < 1e-12
        else:
            ok &= abs((1 - (row.both + row.only_first) / row.negatives) - row.first_specificity) < 1e-12
    check("D2_overlap_reconciles", ok and len(ov) == len(D2_PAIRS) * len(REPEATS) * 2)


    fp = pd.read_csv(DIAG / "D3_fold_perturbations.csv")
    comp = fp[fp["status"] == "COMPLETE"]
    e_ref, e_pert = 0.0, 0.0
    priv = OUT / "private" / "D3_perturbed_probabilities"
    for row in comp.itertuples():
        ref = fold_tab[(fold_tab["arm"] == row.arm) & (fold_tab["repeat"] == row.repeat) & (fold_tab["fold"] == row.fold)]
        for k in METRICS:
            e_ref = max(e_ref, abs(float(ref[k].iloc[0]) - getattr(row, f"original_{k}")))
        f = _load_oof(row.arm, row.repeat, labels)
        fe = f[f["fold"] == row.fold]
        pp = np.load(priv / f"{row.arm}_r{row.repeat}_f{row.fold}_b{row.block_index}_p{int(row.permutation)}.npy")
        mm = _m(fe["y"].to_numpy(), pp)
        for k in METRICS:
            e_pert = max(e_pert, abs(mm[k] - getattr(row, f"perturbed_{k}")),
                         abs((getattr(row, f"perturbed_{k}") - getattr(row, f"original_{k}")) - getattr(row, f"diff_{k}")))
    check("D3_reference_is_matching_frozen_fold_metric", e_ref < tol, e_ref)
    check("D3_perturbed_metrics_recomputed", e_pert < tol, e_pert)
    check("D3_applicable_calls_495", len(comp) == 495, len(comp))
    rep = pd.read_csv(DIAG / "D3_repeat_effects.csv")
    ovr = pd.read_csv(DIAG / "D3_overall_effects.csv")
    e_agg = 0.0
    for (arm, block, r), g in comp.groupby(["arm", "block", "repeat"]):
        fold_means = g.groupby("fold")[[f"diff_{k}" for k in METRICS]].mean()
        x = rep[(rep["arm"] == arm) & (rep["block"] == block) & (rep["repeat"] == r)]
        for k in METRICS:
            e_agg = max(e_agg, abs(fold_means[f"diff_{k}"].mean() - float(x[f"diff_{k}"].iloc[0])))
    for (arm, block), g in rep[rep["status"] == "COMPLETE"].groupby(["arm", "block"]):
        x = ovr[(ovr["arm"] == arm) & (ovr["block"] == block)]
        for k in METRICS:
            e_agg = max(e_agg, abs(g[f"diff_{k}"].astype(float).mean() - float(x[f"diff_{k}_mean"].iloc[0])))
    check("D3_two_stage_aggregation_recomputed", e_agg < tol, e_agg)
    mut = read_json(DIAG / "D3_mutation_check.json")
    check("D3_models_unmutated", mut["file_hash_unchanged"] and mut["calls"] == mut["expected_calls"], mut["calls"])


    ts = pd.read_csv(DIAG / "D4_timing_samples.csv")
    tsum = pd.read_csv(DIAG / "D4_timing_summary.csv")
    e_t, ok_n = 0.0, True
    for row in tsum.itertuples():
        s = ts[(ts["repeat"] == row.repeat) & (ts["arm"] == row.arm) & (ts["batch_size"] == row.batch_size)]
        arr = s["latency_ns"].to_numpy(dtype=np.float64)
        ok_n &= len(arr) == 30
        e_t = max(e_t, abs(np.median(arr) - row.median_ns), abs(np.percentile(arr, 5) - row.p05_ns),
                  abs(np.percentile(arr, 95) - row.p95_ns), abs(arr.max() - row.max_ns))
    check("D4_720_timed_samples", len(ts) == 720 and ok_n and len(tsum) == 24, len(ts))
    check("D4_summary_recomputed", e_t < 1e-6, e_t)


    before = read_json(OUT / "intake" / "protected_manifest_before.json")
    after_roots = protect.snapshot(PROTECTED_ROOTS, base=REPO)
    problems = protect.compare(before["roots"], after_roots)
    check("protected_roots_unchanged", not problems, problems)
    for k, v in before["sources"].items():
        check(f"source_hash_{k}", sha256_file(REPO / v["path"]) == v["sha256"])
    out = {"utc": now(), "checks": checks, "failed": fails, "n_checks": len(checks), "n_failed": len(fails),
           "independence": ("metrics recomputed with sklearn/numpy directly; bins by explicit comparisons; "
                            "not using ecg_smart_reciprocal.metrics or the diagnostics module's helpers"),
           "protection_scope": ("protected roots: per-file size+mtime for all files and sha256 for files <= 2 MiB; "
                                "source CSVs fully byte-hashed; external CSV byte-hashed only, never parsed")}
    write_json(OUT / "verification" / "D6_verification.json", out)
    return out


def _predictors():
    from ecg_smart_reciprocal import data as sdata
    from .common import SMART_CONFIG
    cfg = sdata.load_config(guard(SMART_CONFIG))
    return sdata.load_derivation(cfg)["X"]
