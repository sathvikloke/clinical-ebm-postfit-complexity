



from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ecg_smart_reciprocal.metrics import metric_values

from .core import (ALPHAS, FOLDS, FULL_ARMS, HALF_ARMS, HALVES, METRICS, NATIVE_ARMS, REPEATS, REPO, VIEWS,
                   IntegrityError, filehash, parent_id, profile_key, profile_keys, read)
from .profiles import normalized_policy
from .sources import load_control_predictions

SECONDARY = [("RAW_ADAPT", "GLOBAL"), ("PURE_ADAPT", "RAW_ADAPT"), ("PURE_ZERO", "GLOBAL"), ("RAW_ZERO", "GLOBAL"),
             ("PURE_ADAPT", "PURE_ZERO"), ("RAW_ADAPT", "RAW_ZERO"), ("PURE_ADAPT", "ADD_F"),
             ("PURE_ADAPT", "HGB24_F"), ("PURE_ADAPT", "HGB4_F")]
PRIMARY = ("PURE_ADAPT", "GLOBAL")
MIN_SUB = 20


def metrics_or_reason(y, p) -> dict:
    y = np.asarray(y)
    if len(y) == 0:
        return {m: None for m in METRICS} | {"undefined_reason": "empty_population", "n": 0, "events": 0}
    if y.min() == y.max():
        return {m: None for m in METRICS} | {"undefined_reason": "single_class_population", "n": int(len(y)),
                                             "events": int(y.sum())}
    m = metric_values(y, p)
    return {**{k: m[k] for k in METRICS}, "bce_clipped": m["bce_clipped"], "n": m["n"], "events": m["events"],
            "undefined_reason": None}


def arm_profile(arm, freeze) -> str:
    if arm == "GLOBAL":
        return "COMMON/alpha_1p0"
    if arm == "RAW_ZERO":
        return profile_key("RAW", 0.0)
    if arm == "PURE_ZERO":
        return profile_key("PURE", 0.0)
    if arm == "RAW_ADAPT":
        return freeze["selection"]["RAW"]["selected_profile"]
    if arm == "PURE_ADAPT":
        return freeze["selection"]["PURE"]["selected_profile"]
    raise ValueError(arm)


def load_parent_eval(root, pid):
    d = root / "private/parents" / pid
    rec = read(d / "evaluation_receipt.json")
    for f, k in (("profile_predictions.parquet", "profile_predictions_sha256"),
                 ("eval_labels.parquet", "eval_labels_sha256"), ("support_mask.parquet", "support_mask_sha256"),
                 ("eval_components.parquet", "eval_components_sha256")):
        if filehash(d / f) != rec[k]:
            raise IntegrityError(f"{pid}: {f} changed after receipt")
    if filehash(d / "parent_freeze.json") != rec["parent_freeze_sha256"]:
        raise IntegrityError(f"{pid}: parent freeze changed")
    return {"receipt": rec, "freeze": read(d / "parent_freeze.json"),
            "pred": pd.read_parquet(d / "profile_predictions.parquet"),
            "labels": pd.read_parquet(d / "eval_labels.parquet"), "mask": pd.read_parquet(d / "support_mask.parquet"),
            "comp": pd.read_parquet(d / "eval_components.parquet")}


def build_tables(root, parents_by_id: dict, controls: list) -> dict:


    ctl = {(c["context"], c["arm"]): c for c in controls}
    prof_rows, arm_rows, pol_rows, sub_rows, alias_rows, mag_rows, sel_rows = [], [], [], [], [], [], []
    arm_preds = {}
    for pid in parents_by_id:
        e = load_parent_eval(root, pid)
        fam = pid.split("/")[0]
        lab = e["labels"]
        y = lab.label.to_numpy().astype(np.int64)
        ev = lab.row_index.to_numpy()
        mask = e["mask"]
        if not np.array_equal(mask.row_index.to_numpy(), ev):
            raise IntegrityError("support mask rows")
        off = mask.off_support_any.to_numpy(bool)
        pops = {"all": np.ones(len(y), bool), "all_active": ~off, "off_support": off}
        meta = {"context": pid, "family": fam, "repeat": int(pid.split("/")[1][1:]),
                "fold": int(pid.split("/")[2][1:]), "half": int(pid.split("/")[3][1:]) if fam == "half" else None}
        for pk in profile_keys():
            p = e["pred"][e["pred"].profile_key == pk]
            if not np.array_equal(p.row_index.to_numpy(), ev):
                raise IntegrityError(f"{pid} {pk}: prediction rows")
            prof = e["freeze"]["profiles"][pk]
            for view in VIEWS:
                m = metrics_or_reason(y, p[view].to_numpy())
                for k in METRICS:
                    prof_rows.append({**meta, "profile_key": pk, "basis": prof["basis"], "alpha": prof["alpha"],
                                      "view": view, "population": "all", "metric": k, "value": m[k],
                                      "n": m["n"], "events": m["events"], "nonevents": m["n"] - m["events"],
                                      "undefined_reason": m["undefined_reason"]})
        comp = e["comp"]
        for basis, col in (("RAW", "I_raw"), ("PURE", "I_pure")):
            I = comp[col].to_numpy()
            for a in ALPHAS:
                x = a * I
                mag_rows.append({**meta, "component": basis, "alpha": a, "rms": float(np.sqrt(np.mean(x ** 2))),
                                 "mean_abs": float(np.mean(np.abs(x))),
                                 "role": "original" if a == 1.0 else ("removed" if a == 0.0 else "attenuated")})
        for basis in ("RAW", "PURE"):
            s = e["freeze"]["selection"][basis]
            sel_rows.append({**meta, "basis": basis, "selected_alpha": s["selected_alpha"],
                             "minimum_mean_bce": s["minimum_mean_bce"], "tie_set": s["eligible_tie_set"]})
        arms = FULL_ARMS if fam == "full" else HALF_ARMS
        for arm in arms:
            if arm in NATIVE_ARMS:
                pk = arm_profile(arm, e["freeze"])
                p = e["pred"][e["pred"].profile_key == pk].reset_index(drop=True)
                cutoff = e["freeze"]["profiles"][pk]["cutoff"]
                alias_rows.append({**meta, "arm": arm, "target_kind": "v5_profile", "target": f"{pid}::{pk}",
                                   "profile_key": pk, "new_fits": 0})
            else:
                c = ctl.get((pid, arm))
                if c is None:
                    raise IntegrityError(f"missing authenticated control {arm} for {pid}")
                p = load_control_predictions(c)
                cutoff = c["cutoff"]
                alias_rows.append({**meta, "arm": arm, "target_kind": "historical_control",
                                   "target": c["predictions_path"], "profile_key": None, "new_fits": 0,
                                   "producer": c["producer"], "producer_arm": c["producer_arm"]})
            if not np.array_equal(p.row_index.to_numpy(), ev):
                raise IntegrityError(f"{pid} {arm}: arm rows differ")
            if not np.array_equal(p.policy_positive.to_numpy(bool), p.calibrated.to_numpy() >= cutoff):
                raise IntegrityError(f"{pid} {arm}: policy decisions differ from frozen cutoff")
            arm_preds[(pid, arm)] = p
            for view in VIEWS:
                for pop, msk in pops.items():
                    yy, pp = y[msk], p[view].to_numpy()[msk]
                    ev_n, ne_n = int(yy.sum()), int(len(yy) - yy.sum())
                    if pop != "all" and (ev_n < MIN_SUB or ne_n < MIN_SUB):
                        m = {k: None for k in METRICS} | {"undefined_reason":
                                                           f"insufficient_support(<{MIN_SUB} events or nonevents)",
                                                           "n": int(len(yy)), "events": ev_n}
                    else:
                        m = metrics_or_reason(yy, pp)
                    rows = sub_rows if pop != "all" else arm_rows
                    for k in METRICS:
                        rows.append({**meta, "arm": arm, "view": view, "population": pop, "metric": k,
                                     "value": m[k], "n": m["n"], "events": m["events"],
                                     "nonevents": m["n"] - m["events"], "undefined_reason": m["undefined_reason"],
                                     "support_mask_parent": pid})
            pol = normalized_policy(y, p.calibrated.to_numpy(), cutoff)
            pol_rows.append({**meta, "arm": arm, "cutoff": cutoff, "cutoff_repr": repr(cutoff),
                             "cutoff_source": "v5 training-OOF 0.90-specificity rule" if arm in NATIVE_ARMS
                             else "historical frozen control cutoff", **pol})
        for pk in profile_keys():
            p = e["pred"][e["pred"].profile_key == pk]
            pol = normalized_policy(y, p.calibrated.to_numpy(), e["freeze"]["profiles"][pk]["cutoff"])
            pol_rows.append({**meta, "arm": f"PROFILE::{pk}", "cutoff": e["freeze"]["profiles"][pk]["cutoff"],
                             "cutoff_repr": e["freeze"]["profiles"][pk]["cutoff_repr"],
                             "cutoff_source": "v5 training-OOF 0.90-specificity rule", **pol})
    return {"profile_metrics": pd.DataFrame(prof_rows), "arm_metrics": pd.DataFrame(arm_rows),
            "subgroup_metrics": pd.DataFrame(sub_rows), "policy_counts": pd.DataFrame(pol_rows),
            "arm_alias": pd.DataFrame(alias_rows), "component_magnitudes": pd.DataFrame(mag_rows),
            "selected_alpha": pd.DataFrame(sel_rows), "_arm_preds": arm_preds}


def contrasts(arm_metrics: pd.DataFrame, family: str, pairs) -> pd.DataFrame:


    am = arm_metrics[(arm_metrics.family == family) & (arm_metrics.population == "all")]
    out = []
    keys = ["context", "view", "metric"]
    for a, b in pairs:
        A = am[am.arm == a].set_index(keys)["value"]
        B = am[am.arm == b].set_index(keys)["value"]
        if A.empty or B.empty:
            continue
        if A.index.duplicated().any() or B.index.duplicated().any():
            raise IntegrityError(f"duplicate metric keys for {a}/{b}")
        for view in VIEWS:
            for metric in METRICS:
                rows = []
                for r in REPEATS:
                    for f in FOLDS:
                        for h in ((None,) if family == "full" else HALVES):
                            ctx = parent_id(family, r, f, h)
                            k = (ctx, view, metric)
                            va, vb = A.get(k), B.get(k)
                            d = None if va is None or vb is None or pd.isna(va) or pd.isna(vb) else float(va - vb)
                            rows.append({"repeat": r, "fold": f, "half": h, "context": ctx, "a": va, "b": vb,
                                         "diff": d})
                expected = len(rows)
                valid = [x for x in rows if x["diff"] is not None]
                for x in rows:
                    out.append({"family": family, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                                "metric": metric, "level": "context", "repeat": x["repeat"], "fold": x["fold"],
                                "half": x["half"], "context": x["context"], "value_a": x["a"], "value_b": x["b"],
                                "diff": x["diff"]})
                rmeans = {}
                for r in REPEATS:
                    rr = [x for x in rows if x["repeat"] == r]
                    ok = all(x["diff"] is not None for x in rr)
                    if family == "full":
                        m = float(np.mean([x["diff"] for x in rr])) if ok else None
                    else:
                        m = float(np.mean([np.mean([x["diff"] for x in rr if x["fold"] == f]) for f in FOLDS])) \
                            if ok else None
                    rmeans[r] = m
                    ma = float(np.mean([x["a"] for x in rr])) if ok else None
                    mb = float(np.mean([x["b"] for x in rr])) if ok else None
                    out.append({"family": family, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                                "metric": metric, "level": "repeat", "repeat": r, "fold": None, "half": None,
                                "context": None, "value_a": ma, "value_b": mb, "diff": m})
                complete = len(valid) == expected
                overall = float(np.mean([rmeans[r] for r in REPEATS])) if complete else None
                ma = float(np.mean([np.mean([x["a"] for x in rows if x["repeat"] == r]) for r in REPEATS])) \
                    if complete else None
                mb = float(np.mean([np.mean([x["b"] for x in rows if x["repeat"] == r]) for r in REPEATS])) \
                    if complete else None
                out.append({"family": family, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                            "metric": metric, "level": "overall", "repeat": None, "fold": None, "half": None,
                            "context": None, "value_a": ma, "value_b": mb, "diff": overall,
                            "complete": complete, "valid_contexts": len(valid), "expected_contexts": expected})
    return pd.DataFrame(out)


def routing(con: pd.DataFrame, cfg_routing: dict, integrity_ok: bool, reasons=None) -> dict:

    sub = con[(con.family == "full") & (con.a == PRIMARY[0]) & (con.b == PRIMARY[1]) & (con.view == "calibrated")]

    def get(metric, level, r=None):
        q = sub[(sub.metric == metric) & (sub.level == level)]
        if r is not None:
            q = q[q.repeat == r]
        if len(q) != 1:
            return None
        v = q.iloc[0]
        return v

    out = {"rule": cfg_routing, "inputs": {}, "predicates": {}, "integrity_complete": bool(integrity_ok),
           "integrity_reasons": reasons or []}
    o_bce = get("bce", "overall")
    if not integrity_ok or o_bce is None or o_bce["diff"] is None or pd.isna(o_bce["diff"]):
        out["route"] = "INTEGRITY_INCOMPLETE_NO_ROUTE"
        return out
    g_bce, c_bce = float(o_bce["value_b"]), float(o_bce["value_a"])
    rel = (g_bce - c_bce) / g_bce
    pauc = float(get("pauc", "overall")["diff"])
    ap = float(get("ap", "overall")["diff"])
    rep = {r: {"bce_diff": float(get("bce", "repeat", r)["diff"]), "pauc_diff": float(get("pauc", "repeat", r)["diff"]),
               "ap_diff": float(get("ap", "repeat", r)["diff"])} for r in REPEATS}
    out["inputs"] = {"mean_GLOBAL_BCE": g_bce, "mean_PURE_ADAPT_BCE": c_bce, "relative_bce_reduction": rel,
                     "mean_bce_difference": float(o_bce["diff"]), "mean_pauc_difference": pauc,
                     "mean_ap_difference": ap, "repeat": rep,
                     "aggregation": "equal mean of 5 outer-fold differences within repeat; equal mean of 3 repeats"}
    pr, ad = cfg_routing["promising"], cfg_routing["adverse_any"]
    preds = {
        "adverse_relative_bce_increase_ge_0.01": (-rel) >= ad["relative_bce_increase_min"],
        "adverse_mean_pauc_lt_-0.005": pauc < ad["mean_pauc_difference_strictly_below"],
        "adverse_mean_ap_lt_-0.010": ap < ad["mean_ap_difference_strictly_below"],
        "promising_relative_bce_reduction_ge_0.01": rel >= pr["relative_bce_reduction_min"],
        "promising_bce_better_all_three_repeats": all(rep[r]["bce_diff"] < 0 for r in REPEATS),
        "promising_mean_pauc_ge_-0.002": pauc >= pr["mean_pauc_difference_min"],
        "promising_mean_ap_ge_-0.005": ap >= pr["mean_ap_difference_min"],
        "promising_each_repeat_pauc_ge_-0.005": all(rep[r]["pauc_diff"] >= pr["each_repeat_pauc_difference_min"]
                                                    for r in REPEATS),
        "promising_each_repeat_ap_ge_-0.010": all(rep[r]["ap_diff"] >= pr["each_repeat_ap_difference_min"]
                                                  for r in REPEATS)}
    out["predicates"] = {k: bool(v) for k, v in preds.items()}
    if any(v for k, v in preds.items() if k.startswith("adverse")):
        out["route"] = "ADVERSE_DEV_TRADEOFF"
    elif all(v for k, v in preds.items() if k.startswith("promising")):
        out["route"] = "PROMISING_DEV_SIGNAL"
    else:
        out["route"] = "WEAK_OR_MIXED_DEV_SIGNAL"
    out["status_only"] = cfg_routing["status_only"]
    return out


def spearman_or_reason(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None, "constant_prediction_vector"
    r = float(spearmanr(x, y).statistic)
    return (r, None) if math.isfinite(r) else (None, "nonfinite_spearman")


def half_agreement(arm_preds: dict, sel: pd.DataFrame, mags: pd.DataFrame, parents_by_id: dict) -> pd.DataFrame:
    rows = []
    for r in REPEATS:
        for f in FOLDS:
            c0, c1 = parent_id("half", r, f, 0), parent_id("half", r, f, 1)
            for arm in HALF_ARMS:
                pa, pb = arm_preds[(c0, arm)], arm_preds[(c1, arm)]
                if not np.array_equal(pa.row_index.to_numpy(), pb.row_index.to_numpy()):
                    raise IntegrityError("halves scored on different evaluation rows")
                row = {"repeat": r, "fold": f, "arm": arm, "context_h0": c0, "context_h1": c1, "n_eval": len(pa)}
                for view in VIEWS:
                    s, why = spearman_or_reason(pa[view], pb[view])
                    row[f"spearman_{view}"], row[f"spearman_{view}_reason"] = s, why
                    row[f"mean_abs_diff_{view}"] = float(np.mean(np.abs(pa[view].to_numpy() - pb[view].to_numpy())))
                row["policy_agreement"] = float(np.mean(pa.policy_positive.to_numpy() == pb.policy_positive.to_numpy()))
                if arm in ("RAW_ADAPT", "PURE_ADAPT"):
                    basis = arm.split("_")[0]
                    s0 = sel[(sel.context == c0) & (sel.basis == basis)].selected_alpha.iloc[0]
                    s1 = sel[(sel.context == c1) & (sel.basis == basis)].selected_alpha.iloc[0]
                    row.update(selected_alpha_h0=float(s0), selected_alpha_h1=float(s1),
                               selected_alpha_agree=bool(s0 == s1))
                if arm in NATIVE_ARMS:
                    pa_pairs = {tuple(sorted(map(int, p))) for p in parents_by_id[c0]["pairs"]}
                    pb_pairs = {tuple(sorted(map(int, p))) for p in parents_by_id[c1]["pairs"]}
                    inter, union = len(pa_pairs & pb_pairs), len(pa_pairs | pb_pairs)
                    row.update(pairs_h0=len(pa_pairs), pairs_h1=len(pb_pairs), pair_intersection=inter,
                               pair_jaccard=(inter / union) if union else None,
                               pair_jaccard_reason=None if union else "empty_both",
                               pair_note="attenuation leaves the parent's selected pair identities unchanged")
                rows.append(row)
    return pd.DataFrame(rows)


def event_cohort_summary(parents_by_id: dict, root) -> pd.DataFrame:
    rows = []
    for pid in parents_by_id:
        rec = read(root / "private/parents" / pid / "evaluation_receipt.json")
        lab = pd.read_parquet(root / "private/parents" / pid / "eval_labels.parquet")
        rows.append({"context": pid, "n_eval": int(len(lab)), "eval_events": int(lab.label.sum()),
                     "eval_nonevents": int(len(lab) - lab.label.sum()),
                     "eval_off_support_rows": rec["eval_off_support_rows"],
                     "overlap_status": "outer rows overlap across repeats; halves share their fold's outer rows; "
                                       "records are exact-vector groups, not verified patients"})
    return pd.DataFrame(rows)
