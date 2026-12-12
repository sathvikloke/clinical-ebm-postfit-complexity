

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_smart_reciprocal import protect

from .core import ARMS, REPO, ROOT, load_config, now, read_json, sha256_file, write_json
from .estimators import apply_sigmoid
from .plan import cell_specs, final_specs, screening_specs, spec_id


def verify_all() -> dict:
    cfg = load_config()
    checks = []

    def check(name, ok, observed=None, expected=None, evidence=None):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "observed": observed, "expected": expected,
                       "evidence": evidence})
    st = read_json(ROOT / "state" / "state.json")["tasks"]
    from .data import load_dataset
    ds = load_dataset(cfg)
    cells = cell_specs(cfg)
    exp_counts = {"E1": 135, "E2": 60, "E3": 150, "E4": 9}
    obs = {}
    max_disc, max_cal, bad_struct, policy_bad, missing = 0.0, 0.0, [], [], []
    for c in cells:
        rec = st.get(c["task_id"], {})
        if rec.get("state") != "completed":
            missing.append(c["task_id"])
            continue
        d = ROOT / rec["result"]["dir"]
        try:
            r = read_json(d / "result.json")
        except FileNotFoundError:
            missing.append(c["task_id"])
            continue
        obs[c["experiment"]] = obs.get(c["experiment"], 0) + 1
        if sha256_file(d / "model.joblib") != r["model_sha256"]:
            bad_struct.append(c["task_id"] + ":model_hash")
        if ARMS[c["arm"]]["family"] == "ebm" and len(r["pairs"]) != ARMS[c["arm"]]["k"]:
            bad_struct.append(c["task_id"] + ":pairs")
        p = pd.read_parquet(d / "predictions.parquet")
        y = ds.labels(p.row_index.to_numpy()).astype(float)
        if not p.row_index.is_unique or len(p) != r["eval"]["n"]:
            bad_struct.append(c["task_id"] + ":rows")
        cal, _ = apply_sigmoid(r["calibration"], p.raw.to_numpy())
        max_cal = max(max_cal, float(np.max(np.abs(cal - p.calibrated.to_numpy()))))
        if not np.array_equal(p.calibrated.to_numpy() >= r["threshold"]["cutoff"], p.policy_positive.to_numpy()):
            policy_bad.append(c["task_id"])
        for v in ("raw", "calibrated"):
            q = p[v].to_numpy()
            qc = np.clip(q, 1e-15, 1 - 1e-15)
            vals = {"pauc": roc_auc_score(y, q, max_fpr=0.1), "ap": average_precision_score(y, q),
                    "auroc": roc_auc_score(y, q), "brier": float(np.mean((q - y) ** 2)),
                    "bce": float(np.mean(-(y * np.log(qc) + (1 - y) * np.log(1 - qc))))}
            for k, val in vals.items():
                max_disc = max(max_disc, abs(val - r["eval"][v][k]))
    check("development_cells_complete", not missing and obs == exp_counts, obs, exp_counts)

    from .core import array_digest
    from .data import load_splits
    from .plan import Manifests
    man = Manifests(ds, load_splits(cfg, ds))
    trace_bad, n_traced = [], 0
    for c in cells + final_specs(cfg):
        rec = st.get(c["task_id"], {})
        if rec.get("state") != "completed":
            continue
        fits = read_json(ROOT / rec["result"]["dir"] / "fits.json")
        r, f, e = c["repeat"], c["fold"], c["experiment"]
        if e in ("E1", "E2", "E4"):
            op = man.outer(r, f)
            fit_rows, inner, cal = op.train, op.inner, op.cal
        elif e == "E3":
            fit_rows, cal = man.half_rows(r, f, c["half"])
            inner = []
        else:
            fs = man.final_sets(r)
            fit_rows, inner, cal = fs["rows"], fs["inner"], fs["cal"]
        expect = {"final_refit": array_digest(fit_rows)}
        expect.update({f"calibration_clone_{k}": array_digest(tr) for k, (tr, _) in enumerate(cal)})
        for x in fits:
            n_traced += 1
            k = x["kind"]
            exp_d = expect.get(k) if not k.startswith("inner_") else array_digest(inner[int(k.split("_f")[1])][0])
            if exp_d is None or x["rows_digest"] != exp_d:
                trace_bad.append(f"{c['task_id']}:{k}")
    check("dependency_trace_permitted_rows", not trace_bad, {"bad": trace_bad[:10], "fits_traced": n_traced}, [])
    check("model_hashes_pairs_rows", not bad_struct, bad_struct[:10], [])
    check("calibration_formula_reproduces_exports", max_cal < 1e-12, max_cal, "<1e-12")
    check("policy_flags_match_frozen_cutoff", not policy_bad, policy_bad[:10], [])
    check("metrics_recomputed_from_predictions", max_disc < 1e-10, max_disc, "<1e-10")
    sids = {spec_id(s) for s in screening_specs()}
    scr = [st.get(s, {}) for s in sids]
    check("screening_contexts_within_cap", len(sids) <= cfg["matrix"]["screening_context_cap"], len(sids), 246)
    tables = ["development_metrics.csv", "contrasts.csv", "aggregate_metrics.csv", "complexity_curve.csv",
              "half_support.csv", "half_performance.csv", "half_pair_overlap.csv", "half_prediction_agreement.csv",
              "training_adequacy.csv", "measurement_unavailability.csv", "latency.csv", "model_sizes.csv",
              "training_costs.csv", "calibration_parameters.csv", "policy_thresholds.csv", "confusion_counts.csv",
              "pair_choices.csv", "candidate_selection.csv"]
    present = [t for t in tables if (ROOT / "tables" / t).exists()]
    check("result_tables_present", len(present) == len(tables), sorted(set(tables) - set(present)), [])
    if (ROOT / "tables" / "half_pair_overlap.csv").exists():
        ho = pd.read_csv(ROOT / "tables" / "half_pair_overlap.csv")
        ha = pd.read_csv(ROOT / "tables" / "half_prediction_agreement.csv")
        check("half_records", int((ho.status == "COMPUTED").sum()) == 45 and len(ha) == 150,
              {"jaccard": int((ho.status == "COMPUTED").sum()), "agreement": len(ha)}, {"jaccard": 45, "agreement": 150})
    if (ROOT / "tables" / "measurement_unavailability_confusion.csv").exists():
        mc = pd.read_csv(ROOT / "tables" / "measurement_unavailability_confusion.csv")
        check("robustness_scoring_cells", len(mc) == 240, len(mc), 240)
    if (ROOT / "tables" / "latency_samples.csv").exists():
        ls = pd.read_csv(ROOT / "tables" / "latency_samples.csv")
        check("latency_timed_calls", len(ls) == 2700 and bool(ls.equal_to_reference.all()), len(ls), 2700)
    tc = pd.read_csv(ROOT / "tables" / "training_costs.csv") if (ROOT / "tables" / "training_costs.csv").exists() else None
    if tc is not None:
        dev_fits = int(tc[tc.task_id.str.startswith("C|")].shape[0])
        fin_fits = int(tc[tc.task_id.str.startswith("F|")].shape[0])
        check("base_fit_requests_within_cap", dev_fits <= 3756 and fin_fits <= 432, {"dev": dev_fits, "final": fin_fits},
              {"dev_cap": 3120 + 600 + 36, "final_cap": 432})
    fin = final_specs(cfg)
    fdone = [f for f in fin if st.get(f["task_id"], {}).get("state") == "completed"]
    check("final_models_complete", len(fdone) == 27, len(fdone), 27)
    inv_p = ROOT / "external" / "export_inventory.json"
    if inv_p.exists():
        inv = read_json(inv_p)
        ok = len(inv["exports"]) == 27
        for e in inv["exports"]:
            ok &= sha256_file(ROOT / e["path"]) == e["sha256"]
            cols = pd.read_parquet(ROOT / e["path"]).columns
            ok &= cfg["inputs"]["label"] not in cols
        check("external_exports_verified_no_outcome", bool(ok), len(inv["exports"]), 27)
    else:
        check("external_exports_verified_no_outcome", False, 0, 27)
    rec = read_json(ROOT / "intake" / "pre_execution_receipt.json")
    probs = protect.compare(rec["protected_snapshot"], protect.snapshot(tuple(rec["protected_snapshot"]), base=REPO))
    check("protected_roots_unchanged", not probs, probs, [], "metadata + sha256 for files <= 2 MiB")
    for k in ("derivation_sha256",):
        check(f"source_{k}", sha256_file(REPO / cfg["inputs"]["derivation"]) == cfg["inputs"][k])
    failed = [c["check"] for c in checks if c["status"] != "PASS"]
    out = {"utc": now(), "checks": checks, "n_checks": len(checks), "n_failed": len(failed), "failed": failed,
           "missing_cells": missing}
    write_json(ROOT / "verification.json", out)
    return out
