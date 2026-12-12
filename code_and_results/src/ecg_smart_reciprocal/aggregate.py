
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .common import SmartError, read_json, sha256_file, write_csv, write_json, write_parquet
from .metrics import METRICS, POLICY_COUNTS, POLICY_METRICS, apply_policy, metric_values

AGG_METRICS = METRICS + POLICY_METRICS
PRIMARY, BASE, SHAM_A, SHAM_B, COMPACT_HGB = "R_GAM", "C_GAM", "S_A_GAM", "S_B_GAM", "C_HGB"
GATE_PASS, GATE_FAIL, GATE_INCOMPLETE = "DEV_GATE_PASS", "DEV_GATE_FAIL", "DEV_GATE_INCOMPLETE"


def load_cells(inventory: list, labels: np.ndarray) -> dict:

    fold_rows, preds = [], []
    for inv in inventory:
        if not inv["completed_dir"]:
            continue
        d = Path(inv["completed_dir"])
        res = read_json(d / "result.json")
        p = pd.read_parquet(d / "predictions.parquet")
        y = labels[p.row_index.to_numpy()]
        m = metric_values(y, p.probability.to_numpy())
        pol = apply_policy(y, p.probability.to_numpy(), res["policy"]["cutoff"])
        row = {"arm": inv["arm"], "repeat": inv["repeat"], "fold": inv["fold"], **{k: m[k] for k in METRICS},
               "bce_clipped": m["bce_clipped"], "n_eval": m["n"], "eval_events": m["events"],
               **{k: pol[k] for k in POLICY_METRICS + POLICY_COUNTS}, "cutoff": res["policy"]["cutoff"],
               "selected_candidate_position": res["selected_candidate_position"],
               "selected_candidate": str(res["selected_candidate"]), "transformed_dim": res["transformed_dim"],
               "raw_input_dim": res["raw_input_dim"], "model_sha256": res["artifacts"]["model.joblib"],
               "fit_identity": res["identity"]["digest"], "attempt_dir": str(d)}
        fold_rows.append(row)
        preds.append(p.assign(fold=inv["fold"]))
    return {"fold": pd.DataFrame(fold_rows), "predictions": pd.concat(preds, ignore_index=True) if preds else None}


def repeat_means(fold: pd.DataFrame) -> pd.DataFrame:
    g = fold.groupby(["arm", "repeat"], sort=False)
    out = g[list(AGG_METRICS)].mean().reset_index()
    counts = g[list(POLICY_COUNTS)].sum().reset_index()
    out = out.merge(counts, on=["arm", "repeat"])
    out["n_folds"] = g.size().to_numpy()
    return out


def overall_means(rep: pd.DataFrame) -> pd.DataFrame:
    g = rep.groupby("arm", sort=False)
    out = g[list(AGG_METRICS)].mean().reset_index()
    out["n_repeats"] = g.size().to_numpy()
    return out


def pooled_oof(preds: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for (arm, repeat), sub in preds.groupby(["arm", "repeat"], sort=False):
        y = labels[sub.row_index.to_numpy()]
        m = metric_values(y, sub.probability.to_numpy())
        flag = sub.policy_positive.to_numpy()
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        tn = int((~flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
        rows.append({"arm": arm, "repeat": repeat, **{k: m[k] for k in METRICS}, "n": m["n"], "events": m["events"],
                     "sensitivity": tp / (tp + fn), "observed_specificity": tn / (tn + fp),
                     "flagged_fraction": float(flag.mean()), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                     "scope": "SECONDARY pooled out-of-fold within one repeat; fold-specific cutoffs"})
    return pd.DataFrame(rows)


def paired_differences(fold: pd.DataFrame, rep: pd.DataFrame, new: str = PRIMARY) -> dict:

    fold_rows, rep_rows, mean_rows = [], [], []
    for base in M.ARM_ORDER:
        if base == new:
            continue
        a = fold[fold.arm == new].set_index(["repeat", "fold"])
        b = fold[fold.arm == base].set_index(["repeat", "fold"])
        common = a.index.intersection(b.index)
        for key in sorted(common):
            fold_rows.append({"new": new, "baseline": base, "repeat": key[0], "fold": key[1],
                              **{m: float(a.loc[key, m] - b.loc[key, m]) for m in AGG_METRICS}})
        ra = rep[rep.arm == new].set_index("repeat")
        rb = rep[rep.arm == base].set_index("repeat")
        diffs = {}
        for r in sorted(ra.index.intersection(rb.index)):
            d = {m: float(ra.loc[r, m] - rb.loc[r, m]) for m in AGG_METRICS}
            rep_rows.append({"new": new, "baseline": base, "repeat": r, **d})
            diffs[r] = d
        if diffs:
            mean_rows.append({"new": new, "baseline": base, "n_repeats": len(diffs),
                              **{m: float(np.mean([d[m] for d in diffs.values()])) for m in AGG_METRICS},
                              "pauc_positive_repeats": int(sum(d["pauc"] > 0 for d in diffs.values())),
                              "ap_positive_repeats": int(sum(d["ap"] > 0 for d in diffs.values()))})
    return {"fold": pd.DataFrame(fold_rows), "repeat": pd.DataFrame(rep_rows), "mean": pd.DataFrame(mean_rows)}


def select_full_comparator(overall: pd.DataFrame) -> dict:

    o = overall.set_index("arm")
    ranked = sorted(M.FULL_ARMS, key=lambda a: (-o.loc[a, "pauc"], -o.loc[a, "ap"], o.loc[a, "bce"],
                                                M.FULL_ARMS.index(a)))
    return {"selected": ranked[0], "ranking": ranked,
            "values": {a: {k: float(o.loc[a, k]) for k in ("pauc", "ap", "bce")} for a in M.FULL_ARMS},
            "rule": "mean fold pAUC desc, mean fold AP desc, mean fold BCE asc, declared order; unrounded"}


def evaluate_gate(overall: pd.DataFrame, rep: pd.DataFrame, complete: bool, verification_ok: bool) -> dict:
    o = overall.set_index("arm")
    needed = M.ARM_ORDER
    values_ok = complete and all(a in o.index for a in needed) and all(
        math.isfinite(float(o.loc[a, m])) for a in needed for m in ("pauc", "ap", "bce"))
    if not values_ok:
        return {"category": GATE_INCOMPLETE, "complete": complete, "verification_ok": verification_ok,
                "reason": "missing or non-finite required value or incomplete matrix"}
    comp = select_full_comparator(overall)
    best = comp["selected"]
    r = rep.set_index(["arm", "repeat"])
    repeats = sorted(rep.repeat.unique())
    rg_rep = {int(k): float(r.loc[(PRIMARY, k), "pauc"] - r.loc[(BASE, k), "pauc"]) for k in repeats}
    R = {k: float(o.loc[PRIMARY, k]) for k in ("pauc", "ap")}
    inputs = {
        "R_GAM_pauc": R["pauc"], "R_GAM_ap": R["ap"], "C_GAM_pauc": float(o.loc[BASE, "pauc"]),
        "S_A_GAM_pauc": float(o.loc[SHAM_A, "pauc"]), "S_B_GAM_pauc": float(o.loc[SHAM_B, "pauc"]),
        "C_HGB_pauc": float(o.loc[COMPACT_HGB, "pauc"]), "best_full_arm": best,
        "best_full_pauc": float(o.loc[best, "pauc"]), "best_full_ap": float(o.loc[best, "ap"]),
        "R_minus_C_GAM_pauc_by_repeat": rg_rep,
    }
    conds = [
        ("R_GAM mean pAUC minus C_GAM > 0", R["pauc"] - inputs["C_GAM_pauc"], R["pauc"] - inputs["C_GAM_pauc"] > 0),
        ("R_GAM minus C_GAM pAUC positive in >= 2 of 3 repeat means", sum(v > 0 for v in rg_rep.values()),
         sum(v > 0 for v in rg_rep.values()) >= 2),
        ("R_GAM mean pAUC minus S_A_GAM > 0", R["pauc"] - inputs["S_A_GAM_pauc"], R["pauc"] - inputs["S_A_GAM_pauc"] > 0),
        ("R_GAM mean pAUC minus S_B_GAM > 0", R["pauc"] - inputs["S_B_GAM_pauc"], R["pauc"] - inputs["S_B_GAM_pauc"] > 0),
        ("R_GAM mean pAUC >= best_full mean pAUC - 0.01", R["pauc"] - (inputs["best_full_pauc"] - 0.01),
         R["pauc"] >= inputs["best_full_pauc"] - 0.01),
        ("R_GAM mean AP >= same best_full mean AP - 0.02", R["ap"] - (inputs["best_full_ap"] - 0.02),
         R["ap"] >= inputs["best_full_ap"] - 0.02),
        ("R_GAM mean pAUC >= C_HGB mean pAUC - 0.005", R["pauc"] - (inputs["C_HGB_pauc"] - 0.005),
         R["pauc"] >= inputs["C_HGB_pauc"] - 0.005),
    ]
    conditions = [{"index": i + 1, "condition": c, "value": float(v), "passed": bool(p)}
                  for i, (c, v, p) in enumerate(conds)]
    all_pass = all(c["passed"] for c in conditions)
    category = GATE_PASS if (all_pass and verification_ok) else (GATE_INCOMPLETE if not verification_ok else GATE_FAIL)
    return {"category": category, "complete": complete, "verification_ok": verification_ok,
            "conditions": conditions, "inputs": inputs, "comparator_selection": comp,
            "n_conditions_passed": int(sum(c["passed"] for c in conditions)),
            "note": "engineering progression tolerances on unrounded development values; not clinical "
                    "noninferiority margins, significance or evidence of contribution"}


def build_tables(ctx, inventory, labels) -> dict:

    loaded = load_cells(inventory, labels)
    fold = loaded["fold"]
    tables = ctx.out / "tables"
    complete = len(fold) == len(ctx.expected_cells())
    out = {"fold": fold, "complete": complete}
    write_csv(tables / "fold_metrics.csv", fold.drop(columns=["attempt_dir"]))
    if fold.empty:
        return out
    rep = repeat_means(fold)
    ovr = overall_means(rep)
    diffs = paired_differences(fold, rep)
    pooled = pooled_oof(loaded["predictions"], labels)
    write_csv(tables / "repeat_means.csv", rep)
    write_csv(tables / "overall_means.csv", ovr)
    write_csv(tables / "paired_differences_fold.csv", diffs["fold"])
    write_csv(tables / "paired_differences_repeat.csv", diffs["repeat"])
    write_csv(tables / "paired_differences_mean.csv", diffs["mean"])
    write_csv(tables / "pooled_oof_secondary.csv", pooled)
    dims = (fold.groupby("arm", sort=False)
            .agg(raw_input_dim=("raw_input_dim", "first"), transformed_dim_min=("transformed_dim", "min"),
                 transformed_dim_max=("transformed_dim", "max")).reset_index())
    write_csv(tables / "feature_dimensions.csv", dims)
    sel = fold[["arm", "repeat", "fold", "selected_candidate_position", "selected_candidate"]]
    write_csv(tables / "selected_hyperparameters.csv", sel)

    preds = loaded["predictions"]
    oof_index = []
    for (arm, repeat), sub in preds.groupby(["arm", "repeat"], sort=False):
        sub = sub.sort_values("row_index")[["row_index", "repeat", "fold", "arm", "probability", "policy_positive",
                                            "model_sha256", "fit_identity"]]
        path = ctx.out / "private" / "oof" / f"{arm}__r{repeat}.parquet"
        write_parquet(path, sub.reset_index(drop=True))
        oof_index.append({"arm": arm, "repeat": int(repeat), "rows": int(len(sub)),
                          "unique_rows": int(sub.row_index.nunique()), "path": str(path), "sha256": sha256_file(path)})
    write_json(tables / "oof_index.json", oof_index)
    out.update({"repeat": rep, "overall": ovr, "diffs": diffs, "pooled": pooled, "oof_index": oof_index})
    return out


def resource_table(inventory) -> pd.DataFrame:
    rows = []
    for inv in inventory:
        if not inv["completed_dir"]:
            continue
        res = read_json(Path(inv["completed_dir"]) / "result.json")
        rows.append({"arm": inv["arm"], "repeat": inv["repeat"], "fold": inv["fold"],
                     "attempt": Path(inv["completed_dir"]).name, **res["resources"],
                     "inner_fits": res["inner_fits"], "calibration_fits": res["calibration"]["fits"],
                     "model_bytes": res["model_bytes"], "n_warnings": len(res["warnings"]),
                     "effective_logistic_max_iter": res["effective_logistic_max_iter"]})
    return pd.DataFrame(rows)


def write_gate(ctx, gate: dict) -> Path:
    path = ctx.out / "gate.json"
    write_json(path, gate)
    return path


__all__ = ["build_tables", "evaluate_gate", "select_full_comparator", "SmartError"]
