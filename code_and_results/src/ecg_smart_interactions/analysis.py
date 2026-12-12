
from __future__ import annotations

import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .core import ARMS, ROOT, array_digest, load_config, read_json, sha256_file, write_csv, write_json
from .estimators import apply_sigmoid, positive_proba
from .plan import cell_specs

TABLES = ROOT / "tables"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
HIGHER = {"pauc": True, "ap": True, "auroc": True, "bce": False, "brier": False}
VERSIONS = ("raw", "calibrated")


def _state():
    return read_json(ROOT / "state" / "state.json")


def cell_results(experiments=("E1", "E2", "E3", "E4")) -> list:
    cfg = load_config()
    st = _state()["tasks"]
    out = []
    for c in cell_specs(cfg):
        if c["experiment"] not in experiments:
            continue
        rec = st.get(c["task_id"], {})
        if rec.get("state") != "completed":
            continue
        d = ROOT / rec["result"]["dir"]
        res = read_json(d / "result.json")
        out.append({"task_id": c["task_id"], "dir": d, **c, "result": res})
    return out


def development_complete() -> bool:
    cfg = load_config()
    st = _state()["tasks"]
    cells = cell_specs(cfg)
    return len(cells) == 354 and all(st.get(c["task_id"], {}).get("state") == "completed" and
                                     (ROOT / st[c["task_id"]]["result"]["dir"] / "result.json").exists()
                                     for c in cells)


def _labels():
    from .data import load_dataset
    ds = load_dataset(load_config())
    return ds


def indep_metrics(y, p) -> dict:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return {"pauc": roc_auc_score(y, p, max_fpr=0.1), "ap": average_precision_score(y, p), "auroc": roc_auc_score(y, p),
            "bce": float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))), "brier": float(np.mean((p - y) ** 2))}


def development_tables() -> dict:
    ds = _labels()
    cells = cell_results()
    long, cal_rows, thr_rows, conf_rows, pair_rows, cand_rows, recon = [], [], [], [], [], [], []
    max_disc = 0.0
    for c in cells:
        r = c["result"]
        pred = pd.read_parquet(c["dir"] / "predictions.parquet")
        y = ds.labels(pred.row_index.to_numpy())

        cal_check, _ = apply_sigmoid(r["calibration"], pred.raw.to_numpy())
        recon.append(float(np.max(np.abs(cal_check - pred.calibrated.to_numpy()))))
        flags_ok = bool(np.array_equal(pred.calibrated.to_numpy() >= r["threshold"]["cutoff"], pred.policy_positive))
        for v, col in (("raw", "raw"), ("calibrated", "calibrated")):
            im = indep_metrics(y, pred[col].to_numpy())
            for m in METRICS:
                max_disc = max(max_disc, abs(im[m] - r["eval"][v][m]))
                long.append({"experiment": c["experiment"], "cell_id": c["task_id"], "identity": r["identity"],
                             "arm": c["arm"], "repeat": c["repeat"], "fold": c["fold"], "half": c["half"],
                             "probability_version": v, "metric": m, "value": r["eval"][v][m],
                             "n_eval": r["eval"]["n"], "positives": r["eval"]["events"],
                             "negatives": r["eval"]["n"] - r["eval"]["events"], "model_sha256": r["model_sha256"],
                             "prediction_digest": r["eval"]["prediction_digest"],
                             "verification": "VERIFIED" if flags_ok else "POLICY_FLAG_MISMATCH"})
        cal_rows.append({"cell_id": c["task_id"], "arm": c["arm"], "experiment": c["experiment"], **{
            k: r["calibration"][k] for k in ("a_", "b_", "effective_slope", "oof_clipped",
                                             "formula_vs_sklearn_max_abs", "orientation_flag", "degenerate_flag")},
            "eval_clipped": r["eval"]["calibrated_clipped"]})
        thr_rows.append({"cell_id": c["task_id"], "arm": c["arm"], "cutoff": r["threshold"]["cutoff"],
                         "train_specificity": r["threshold"]["train_specificity"],
                         "train_sensitivity": r["threshold"]["train_sensitivity"],
                         "is_sentinel": r["threshold"]["is_no_positive_sentinel"],
                         **{f"train_{k}": r["threshold"]["train_policy"][k] for k in ("TP", "FP", "TN", "FN")}})
        conf_rows.append({"cell_id": c["task_id"], "experiment": c["experiment"], "arm": c["arm"],
                          "repeat": c["repeat"], "fold": c["fold"], "half": c["half"], **r["eval"]["policy"],
                          "n": r["eval"]["n"], "events": r["eval"]["events"]})
        pair_rows.append({"cell_id": c["task_id"], "experiment": c["experiment"], "arm": c["arm"],
                          "repeat": c["repeat"], "fold": c["fold"], "half": c["half"], "n_pairs": len(r["pairs"]),
                          "pairs": ";".join(f"{a}-{b}" for a, b in r["pairs"]),
                          "pair_names": ";".join(f"{ds.compact[a]}x{ds.compact[b]}" for a, b in r["pairs"]),
                          "expected_pairs": ARMS[c["arm"]]["k"], "selected_candidate": str(r["selected_candidate"]),
                          "selected_position": r["selected_position"],
                          "boundary_selected": r["selected_position"] in (0, 3) if r["selected_position"] is not None
                          else None})
        if (c["dir"] / "inner_scores.csv").exists():
            t = pd.read_csv(c["dir"] / "inner_scores.csv")
            t.insert(0, "cell_id", c["task_id"])
            cand_rows.append(t)
    dm = pd.DataFrame(long)
    write_csv(TABLES / "development_metrics.csv", dm)
    write_csv(TABLES / "calibration_parameters.csv", pd.DataFrame(cal_rows))
    write_csv(TABLES / "policy_thresholds.csv", pd.DataFrame(thr_rows))
    write_csv(TABLES / "confusion_counts.csv", pd.DataFrame(conf_rows))
    write_csv(TABLES / "pair_choices.csv", pd.DataFrame(pair_rows))
    if cand_rows:
        write_csv(TABLES / "candidate_selection.csv", pd.concat(cand_rows))
    return {"cells": len(cells), "max_metric_discrepancy": max_disc,
            "max_calibration_reconstruction": max(recon) if recon else None, "dm": dm}


def aggregate(dm: pd.DataFrame, experiments=("E1", "E2")) -> pd.DataFrame:
    d = dm[dm.experiment.isin(experiments)]
    rep = (d.groupby(["arm", "probability_version", "metric", "repeat"]).agg(value=("value", "mean"),
                                                                              n_folds=("value", "size")).reset_index())
    ov = rep.groupby(["arm", "probability_version", "metric"]).agg(value=("value", "mean"), n_repeats=("value", "size"),
                                                                   repeat_min=("value", "min"),
                                                                   repeat_max=("value", "max")).reset_index()
    rep["level"] = "repeat_mean_of_folds"
    ov["level"] = "overall_mean_of_repeat_means"
    return pd.concat([rep, ov], ignore_index=True)


def contrasts(dm: pd.DataFrame) -> pd.DataFrame:
    d = dm[dm.experiment == "E1"]
    piv = d.pivot_table(index=["repeat", "fold", "probability_version", "metric"], columns="arm", values="value")
    piv["RAND_MEAN"] = piv[["C_RAND10_A", "C_RAND10_B", "C_RAND10_C"]].mean(axis=1)
    comps = [("C_FAST10", "frequency_minus_FAST"), ("C_MEAN10", "frequency_minus_mean_rank"),
             ("RAND_MEAN", "frequency_minus_random_mean"), ("C_EBM0", "frequency_minus_additive"),
             ("C_HGB_NATIVE", "frequency_minus_compact_HGB"), ("F_HGB_NATIVE", "frequency_minus_full_HGB")]
    rows = []
    for (r, f, v, m), row in piv.iterrows():
        for comp, cid in comps:
            rows.append({"contrast": cid, "operand_a": "C_FREQ10", "operand_b": comp, "repeat": r, "fold": f,
                         "probability_version": v, "metric": m, "a": row["C_FREQ10"], "b": row[comp],
                         "difference": row["C_FREQ10"] - row[comp], "level": "fold",
                         "favours_frequency_if": "positive" if HIGHER[m] else "negative",
                         "random_mean_definition": "arithmetic mean of three separate control metrics"
                         if comp == "RAND_MEAN" else ""})
    fold = pd.DataFrame(rows)
    rep = fold.groupby(["contrast", "operand_a", "operand_b", "probability_version", "metric", "repeat",
                        "favours_frequency_if"]).agg(a=("a", "mean"), b=("b", "mean"), difference=("difference", "mean"),
                                                     n_folds=("fold", "size")).reset_index()
    rep["level"] = "repeat_mean_of_folds"
    ov = rep.groupby(["contrast", "operand_a", "operand_b", "probability_version", "metric",
                      "favours_frequency_if"]).agg(a=("a", "mean"), b=("b", "mean"), difference=("difference", "mean"),
                                                   n_repeats=("repeat", "size"),
                                                   repeats_favouring=("difference", lambda s: int(
                                                       ((s > 0) if True else s).sum()))).reset_index()

    ov["repeats_favouring"] = [
        int(((rep[(rep.contrast == c) & (rep.probability_version == v) & (rep.metric == m)].difference > 0)
             if HIGHER[m] else
             (rep[(rep.contrast == c) & (rep.probability_version == v) & (rep.metric == m)].difference < 0)).sum())
        for c, v, m in zip(ov.contrast, ov.probability_version, ov.metric)]
    ov["level"] = "overall_mean_of_repeat_means"
    return pd.concat([fold, rep, ov], ignore_index=True)


def gap_ratio(agg: pd.DataFrame) -> list:
    out = []
    for v in VERSIONS:
        sel = agg[(agg.level == "overall_mean_of_repeat_means") & (agg.metric == "pauc") & (agg.probability_version == v)]
        val = dict(zip(sel.arm, sel.value))
        den = val["C_HGB_NATIVE"] - val["C_EBM0"]
        for arm in ("C_FAST10", "C_FREQ10", "C_MEAN10", "C_FAST5", "C_FAST20", "C_FREQ5", "C_FREQ20"):
            if arm not in val:
                continue
            num = val[arm] - val["C_EBM0"]
            out.append({"probability_version": v, "arm": arm, "additive_pauc": val["C_EBM0"],
                        "hgb_pauc": val["C_HGB_NATIVE"], "arm_pauc": val[arm], "numerator": num, "denominator": den,
                        "fraction": num / den if den > 0.01 else None,
                        "status": "DEFINED" if den > 0.01 else "NOT_DEFINED_DENOMINATOR_LE_0.01"})
    return out


def complexity(dm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    arms = {"C_EBM0": ("none", 0), "C_FAST5": ("fast", 5), "C_FAST10": ("fast", 10), "C_FAST20": ("fast", 20),
            "C_FREQ5": ("freq", 5), "C_FREQ10": ("freq", 10), "C_FREQ20": ("freq", 20)}
    d = dm[dm.arm.isin(arms) & dm.experiment.isin(["E1", "E2"])].copy()
    d["selector"] = d.arm.map(lambda a: arms[a][0])
    d["interaction_budget"] = d.arm.map(lambda a: arms[a][1])
    curve = d[["arm", "selector", "interaction_budget", "repeat", "fold", "probability_version", "metric", "value",
               "cell_id", "identity", "model_sha256"]]
    agg = aggregate(d.drop(columns=["selector", "interaction_budget"]))
    return curve, agg


def half_tables(ds) -> dict:
    cells = [c for c in cell_results(("E3",))]
    by = {}
    for c in cells:
        by.setdefault((c["repeat"], c["fold"], c["arm"]), {})[c["half"]] = c
    support, perf, overlap, agree = [], [], [], []
    for c in cells:
        r = c["result"]
        support.append({"repeat": c["repeat"], "fold": c["fold"], "arm": c["arm"], "half": c["half"],
                        "n_fit": r["n_fit"], "fit_events": r["fit_events"], "identity": r["identity"],
                        "recipe": str(r["selected_candidate"])})
        for v in VERSIONS:
            for m in METRICS:
                perf.append({"repeat": c["repeat"], "fold": c["fold"], "arm": c["arm"], "half": c["half"],
                             "probability_version": v, "metric": m, "value": r["eval"][v][m],
                             "model_sha256": r["model_sha256"]})
    for (rr, f, arm), hs in sorted(by.items()):
        if set(hs) != {0, 1}:
            continue
        a, b = hs[0], hs[1]
        pa, pb = pd.read_parquet(a["dir"] / "predictions.parquet"), pd.read_parquet(b["dir"] / "predictions.parquet")
        if not np.array_equal(pa.row_index, pb.row_index):
            raise RuntimeError("half prediction alignment failed")
        if ARMS[arm]["selector"] in ("fast", "freq", "mean"):
            sa = {tuple(p) for p in a["result"]["pairs"]}
            sb = {tuple(p) for p in b["result"]["pairs"]}
            overlap.append({"repeat": rr, "fold": f, "arm": arm, "intersection": len(sa & sb), "union": len(sa | sb),
                            "jaccard": len(sa & sb) / len(sa | sb), "model_a": a["result"]["identity"],
                            "model_b": b["result"]["identity"], "status": "COMPUTED"})
        else:
            overlap.append({"repeat": rr, "fold": f, "arm": arm, "intersection": None, "union": None, "jaccard": None,
                            "model_a": a["result"]["identity"], "model_b": b["result"]["identity"],
                            "status": "NOT_APPLICABLE_NO_PAIR_LIST"})
        for v, col in (("raw", "raw"), ("calibrated", "calibrated")):
            x, y = pa[col].to_numpy(), pb[col].to_numpy()
            const = bool(np.ptp(x) == 0 or np.ptp(y) == 0)
            rho = None if const else float(spearmanr(x, y).statistic)
            agree.append({"repeat": rr, "fold": f, "arm": arm, "probability_version": v,
                          "mean_abs_disagreement": float(np.mean(np.abs(x - y))), "spearman": rho,
                          "spearman_status": "UNDEFINED_CONSTANT_VECTOR" if const else "COMPUTED",
                          "n_rows": int(x.size), "model_a": a["result"]["identity"], "model_b": b["result"]["identity"]})
    ov = pd.DataFrame(overlap)
    ov = ov[ov.status == "COMPUTED"]
    write_csv(TABLES / "half_support.csv", pd.DataFrame(support))
    write_csv(TABLES / "half_performance.csv", pd.DataFrame(perf))
    write_csv(TABLES / "half_pair_overlap.csv", pd.DataFrame(overlap))
    write_csv(TABLES / "half_prediction_agreement.csv", pd.DataFrame(agree))
    return {"half_cells": len(cells), "jaccard_records": int(len(ov)), "agreement_records": len(agree)}


def adequacy_table() -> int:
    rows = []
    e1 = {(c["repeat"], c["arm"]): c for c in cell_results(("E1",)) if c["fold"] == 0}
    for c in cell_results(("E4",)):
        p = e1[(c["repeat"], c["arm"])]
        r, pr = c["result"], p["result"]
        for v in VERSIONS:
            for m in METRICS:
                rows.append({"repeat": c["repeat"], "fold": 0, "arm": c["arm"], "parent_identity": pr["identity"],
                             "child_identity": r["identity"], "selected_leaves": pr["selected_candidate"]["max_leaves"],
                             "original_rounds": pr["selected_candidate"]["max_rounds"], "diagnostic_rounds": 16000,
                             "probability_version": v, "metric": m, "parent_value": pr["eval"][v][m],
                             "child_value": r["eval"][v][m], "difference": r["eval"][v][m] - pr["eval"][v][m],
                             "parent_fit_seconds": pr["fit_seconds_total"], "child_fit_seconds": r["fit_seconds_total"],
                             "verification": "VERIFIED" if r["parent"]["identity"] == pr["identity"] else "PARENT_MISMATCH"})
    write_csv(TABLES / "training_adequacy.csv", pd.DataFrame(rows))
    return len(rows)


MASKS = {"clean": [], "st80_missing": "st80_", "tamp_missing": "tamp_", "basic_missing": ["Age", "HR", "QRSd"]}


def robustness(ds) -> int:
    from .core import load_config
    cfg = load_config()
    rows, conf = [], []
    for c in cell_results(("E1",)):
        if c["arm"] not in cfg["robustness"]["models"]:
            continue
        r = c["result"]
        model = joblib.load(c["dir"] / "model.joblib")
        if sha256_file(c["dir"] / "model.joblib") != r["model_sha256"]:
            raise RuntimeError("model hash mismatch")
        pred = pd.read_parquet(c["dir"] / "predictions.parquet")
        rows_ix = pred.row_index.to_numpy()
        y = ds.labels(rows_ix)
        X = ds.matrix(rows_ix, ARMS[c["arm"]]["input"])
        clean = {}
        for cond, spec in MASKS.items():
            Xm = X.copy()
            if isinstance(spec, str):
                cols = [i for i, n in enumerate(ds.compact) if n.startswith(spec)]
            else:
                cols = [ds.compact.index(n) for n in spec]
            newly = int((~np.isnan(Xm[:, cols])).sum()) if cols else 0
            affected = int((~np.isnan(Xm[:, cols])).any(axis=1).sum()) if cols else 0
            Xm[:, cols] = np.nan
            raw = positive_proba(model, Xm)
            cal, _ = apply_sigmoid(r["calibration"], raw)
            if cond == "clean" and not np.allclose(raw, pred.raw.to_numpy(), rtol=0, atol=1e-12):
                raise RuntimeError("clean rescoring differs from stored predictions")
            for v, p in (("raw", raw), ("calibrated", cal)):
                im = indep_metrics(y, p)
                for m in METRICS:
                    if cond == "clean":
                        clean[(v, m)] = im[m]
                    rows.append({"arm": c["arm"], "repeat": c["repeat"], "fold": c["fold"], "condition": cond,
                                 "probability_version": v, "metric": m, "value": im[m], "clean_value": clean[(v, m)],
                                 "difference": im[m] - clean[(v, m)], "n": int(y.size), "events": int(y.sum()),
                                 "newly_masked_entries": newly, "affected_rows": affected, "mask": str(spec),
                                 "model_sha256": r["model_sha256"], "verification": "VERIFIED"})
            flag = cal >= r["threshold"]["cutoff"]
            tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
            conf.append({"arm": c["arm"], "repeat": c["repeat"], "fold": c["fold"], "condition": cond,
                         "TP": tp, "FP": fp, "TN": int((~flag & (y == 0)).sum()), "FN": int((~flag & (y == 1)).sum()),
                         "cutoff": r["threshold"]["cutoff"]})
    write_csv(TABLES / "measurement_unavailability.csv", pd.DataFrame(rows))
    write_csv(TABLES / "measurement_unavailability_confusion.csv", pd.DataFrame(conf))
    return len(conf)


def profiling(ds) -> dict:
    cfg = load_config()
    prof = cfg["profiling"]
    lat, sizes = [], []
    env = {"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "loadavg_start": os.getloadavg(), "clock": "time.perf_counter_ns", "cpu_count": os.cpu_count(),
           "boundary": "numeric predictor input -> raw probability -> clipped logit -> sigmoid calibrated risk; "
                       "excludes ECG acquisition, vendor feature extraction, chart review, patient management"}
    cells = [c for c in cell_results(("E1",)) if c["fold"] == 0 and c["arm"] in cfg["primary_arms"]]
    for c in sorted(cells, key=lambda c: (c["repeat"], cfg["primary_arms"].index(c["arm"]))):
        r = c["result"]
        model = joblib.load(c["dir"] / "model.joblib")
        pred = pd.read_parquet(c["dir"] / "predictions.parquet")
        rows = np.sort(pred.row_index.to_numpy())[:128]
        params = r["calibration"]
        sizes.append({"arm": c["arm"], "repeat": c["repeat"], "model_identity": r["identity"],
                      "model_bytes": (c["dir"] / "model.joblib").stat().st_size,
                      "calibrator_bytes": (c["dir"] / "calibrator.json").stat().st_size,
                      "total_inference_bytes": (c["dir"] / "model.joblib").stat().st_size +
                      (c["dir"] / "calibrator.json").stat().st_size, "serialization": "joblib compress=3 + json"})
        for bs in prof["batch_sizes"]:
            Xb = np.ascontiguousarray(ds.matrix(rows[:bs], ARMS[c["arm"]]["input"]))
            ref = apply_sigmoid(params, positive_proba(model, Xb))[0]
            for _ in range(prof["warmups"]):
                apply_sigmoid(params, positive_proba(model, Xb))
            for i in range(prof["timed_calls"]):
                t = time.perf_counter_ns()
                out = apply_sigmoid(params, positive_proba(model, Xb))[0]
                dt = time.perf_counter_ns() - t
                lat.append({"arm": c["arm"], "repeat": c["repeat"], "batch_size": bs, "call": i, "latency_ns": dt,
                            "per_row_ns": dt / bs, "equal_to_reference": bool(np.array_equal(out, ref)),
                            "model_identity": r["identity"]})
    env["loadavg_end"] = os.getloadavg()
    L = pd.DataFrame(lat)
    write_csv(TABLES / "latency_samples.csv", L)
    summ = L.groupby(["arm", "repeat", "batch_size"]).latency_ns.agg(
        median="median", p05=lambda s: np.percentile(s, 5), p95=lambda s: np.percentile(s, 95), n="size").reset_index()
    write_csv(TABLES / "latency.csv", summ)
    write_csv(TABLES / "model_sizes.csv", pd.DataFrame(sizes))
    write_json(TABLES / "latency_environment.json", env)
    return {"timed": int(len(L)), "warmups": len(cells) * len(prof["batch_sizes"]) * prof["warmups"],
            "models": len(cells), "all_equal": bool(L.equal_to_reference.all())}


def training_costs() -> dict:
    st = _state()["tasks"]
    rows, screen = [], []
    for tid, rec in st.items():
        if rec.get("state") != "completed":
            continue
        if tid.startswith("S|"):
            from .screening import SCREEN_DIR
            man = read_json(SCREEN_DIR / rec["result"]["key"] / "manifest.json")
            producer = man["producer"]
            screen.append({"task_id": tid, "key": rec["result"]["key"], "built_here": rec["result"]["built"],
                           "producer": producer, "n_fits": len(man["fits"]),
                           "fit_seconds": sum(f["seconds"] for f in man["fits"])})
        else:
            fits = read_json(ROOT / rec["result"]["dir"] / "fits.json")
            for f in fits:
                rows.append({"task_id": tid, "kind": f["kind"], "arm": f["arm"], "n_rows": f["n_rows"],
                             "fit_seconds": f["fit_seconds"], "select_seconds": f["select_seconds"],
                             "screening_cache_hit": f["screening_cache_hit"],
                             "screening_key": f["selection"].get("screening_key"), "warnings": len(f["warnings"])})
    F, S = pd.DataFrame(rows), pd.DataFrame(screen)
    write_csv(TABLES / "training_costs.csv", F)
    write_csv(TABLES / "screening_costs.csv", S)
    return {"base_fits_executed": int(len(F)), "screening_contexts": int(len(S)),
            "screening_fits_executed": int(S.n_fits.sum()) if len(S) else 0,
            "screening_cache_hits_in_cells": int(F.screening_cache_hit.sum()) if len(F) else 0}


def run_analysis(co=None) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    ds = _labels()
    dev = development_tables()
    dm = dev.pop("dm")
    agg = aggregate(dm)
    write_csv(TABLES / "aggregate_metrics.csv", agg)
    con = contrasts(dm)
    write_csv(TABLES / "contrasts.csv", con)
    write_json(TABLES / "gap_ratio.json", gap_ratio(agg))
    curve, cagg = complexity(dm)
    write_csv(TABLES / "complexity_curve.csv", curve)
    write_csv(TABLES / "complexity_aggregate.csv", cagg)
    out = {"development": dev, "half": half_tables(ds), "adequacy_rows": adequacy_table(),
           "robustness_cells": robustness(ds), "profiling": profiling(ds), "costs": training_costs()}
    write_json(TABLES / "analysis_summary.json", out)
    return out


def degeneracy() -> dict:


    from .screening import SCREEN_DIR
    st = _state()["tasks"]
    ctx_rows, cell_rows = [], []
    for tid, rec in st.items():
        if rec.get("state") != "completed":
            continue
        if tid.startswith("S|"):
            key = rec["result"]["key"]
            man = read_json(SCREEN_DIR / key / "manifest.json")
            z = np.load(SCREEN_DIR / key / "rankings.npz")
            sub = z["sub_strengths"]
            ctx_rows.append({"task_id": tid, "key": key, "role": tid.split("|")[1], "n_rows": man["payload"]["n_rows"],
                             "full_nonzero_pairs": int((z["full_strength"] > 0).sum()),
                             "full_all_zero": bool((z["full_strength"] == 0).all()),
                             "subsample_all_zero_rankings": int((sub == 0).all(axis=1).sum()),
                             "subsample_median_nonzero_pairs": float(np.median((sub > 0).sum(axis=1)))})
        else:
            d = ROOT / rec["result"]["dir"]
            arm = tid.split("|")[-1] if not tid.split("|")[-1].startswith("h") else tid.split("|")[-2]
            if ARMS[arm]["family"] != "ebm":
                continue
            m = joblib.load(d / "model.joblib")
            pair_max = [float(np.abs(s).max()) for t, s in zip(m.term_features_, m.term_scores_) if len(t) == 2]
            main_missing = [float(abs(s[0])) for t, s in zip(m.term_features_, m.term_scores_) if len(t) == 1]
            main_nonmissing = [float(np.abs(s[1:]).max()) for t, s in zip(m.term_features_, m.term_scores_)
                               if len(t) == 1]
            cell_rows.append({"task_id": tid, "arm": arm, "experiment": tid.split("|")[1] if tid.startswith("C|")
                              else "E7", "n_pairs": len(pair_max), "zero_score_pairs": int(sum(v == 0 for v in pair_max)),
                              "max_pair_abs_score": max(pair_max) if pair_max else None,
                              "max_missing_bin_abs_score": max(main_missing),
                              "max_nonmissing_main_abs_score": max(main_nonmissing)})
    C, M = pd.DataFrame(ctx_rows), pd.DataFrame(cell_rows)
    write_csv(TABLES / "selector_degeneracy_contexts.csv", C)
    write_csv(TABLES / "pair_term_degeneracy_models.csv", M)
    summ = {"contexts": int(len(C)), "full_ranking_all_zero": int(C.full_all_zero.sum()),
            "subsample_rankings_all_zero": int(C.subsample_all_zero_rankings.sum()),
            "subsample_rankings_total": int(len(C) * 12),
            "by_role": C.groupby("role").agg(n=("key", "size"), full_all_zero=("full_all_zero", "sum"),
                                             sub_all_zero=("subsample_all_zero_rankings", "sum")).reset_index()
            .to_dict("records"),
            "models_with_pairs": int((M.n_pairs > 0).sum()),
            "models_all_pairs_zero": int(((M.n_pairs > 0) & (M.zero_score_pairs == M.n_pairs)).sum()),
            "by_experiment_all_pairs_zero": M[M.n_pairs > 0].assign(
                allzero=lambda d: d.zero_score_pairs == d.n_pairs).groupby("experiment").allzero.agg(
                ["sum", "size"]).reset_index().to_dict("records"),
            "interpretation_boundary": "descriptive recipe diagnostic; no refit, no recipe change"}
    write_json(TABLES / "degeneracy_summary.json", summ)
    return summ
