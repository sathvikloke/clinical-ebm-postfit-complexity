




from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ecg_smart_attenuation_v5.core import FOLDS, HALVES, REPEATS, REPO, IntegrityError, filehash, read
from ecg_smart_attenuation_v5.profiles import normalized_policy
from ecg_smart_attenuation_v5.sources import load_control_predictions
from ecg_smart_reciprocal.metrics import metric_values

from .sources import ALPHA_OF, RAW_KEYS, parent_ids

ARMS = ("GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE", "ADD_F", "HGB4_F")
NATIVE = ("GLOBAL", "RAW_ZERO", "RAW_ADAPT", "RAW_1SE_BASELINE")
METRICS = ("bce", "brier", "ap", "auroc", "pauc")
VIEWS = ("raw", "calibrated")
CONTRASTS = [("RAW_1SE_BASELINE", "GLOBAL"), ("RAW_ADAPT", "GLOBAL"), ("RAW_1SE_BASELINE", "RAW_ADAPT"),
             ("RAW_ZERO", "GLOBAL"), ("RAW_ADAPT", "RAW_ZERO"), ("RAW_1SE_BASELINE", "RAW_ZERO"),
             ("RAW_1SE_BASELINE", "ADD_F"), ("RAW_1SE_BASELINE", "HGB4_F"), ("RAW_ADAPT", "ADD_F"),
             ("RAW_ADAPT", "HGB4_F")]


def meta(pid):
    p = pid.split("/")
    return {"context": pid, "lane": p[0], "repeat": int(p[1][1:]), "fold": int(p[2][1:]),
            "half": int(p[3][1:]) if p[0] == "half" else None}


def metrics(y, p):
    m = metric_values(y, p)
    return {k: m[k] for k in METRICS} | {"n": m["n"], "events": m["events"]}


def load_context(root, pid):
    d = root / "private/contexts" / pid
    rec = read(d / "evaluation_receipt.json")
    for f, k in (("profile_predictions.parquet", "profile_predictions_sha256"),
                 ("eval_labels.parquet", "eval_labels_sha256")):
        if filehash(d / f) != rec[k]:
            raise IntegrityError(f"{pid}: {f} changed after receipt")
    if filehash(d / "scoring_freeze.json") != rec["scoring_freeze_sha256"]:
        raise IntegrityError(f"{pid}: scoring freeze changed")
    return {"fz": read(d / "scoring_freeze.json"), "pred": pd.read_parquet(d / "profile_predictions.parquet"),
            "lab": pd.read_parquet(d / "eval_labels.parquet"), "rec": rec}


def build(root, controls: list) -> dict:
    ctl = {(c["context"], c["arm"]): c for c in controls}
    prof, arm, pol, sel, preds = [], [], [], [], {}
    for pid in parent_ids():
        e = load_context(root, pid)
        mt = meta(pid)
        y = e["lab"].label.to_numpy().astype(np.int64)
        ev = e["lab"].row_index.to_numpy()
        fz = e["fz"]
        outer_bce = {}
        for pk in RAW_KEYS:
            p = e["pred"][e["pred"].profile_key == pk]
            if not np.array_equal(p.row_index.to_numpy(), ev):
                raise IntegrityError(f"{pid} {pk} rows")
            for view in VIEWS:
                m = metrics(y, p[view].to_numpy())
                if view == "calibrated":
                    outer_bce[ALPHA_OF[pk]] = m["bce"]
                for k in METRICS:
                    prof.append({**mt, "profile_key": pk, "alpha": ALPHA_OF[pk], "view": view, "metric": k,
                                 "value": m[k], "n": m["n"], "events": m["events"], "nonevents": m["n"] - m["events"],
                                 "undefined_reason": None, "source": e["rec"]["source"]})
            pr = fz["profiles"][pk]
            pol.append({**mt, "arm": f"PROFILE::{pk}", "cutoff": pr["cutoff"], "cutoff_repr": pr["cutoff_repr"],
                        "comparison": ">=", **normalized_policy(y, p.calibrated.to_numpy(), pr["cutoff"])})
        s = fz["selector"]
        sel.append({**mt, "source": e["rec"]["source"], "RAW_ADAPT_alpha": s["RAW_ADAPT_alpha"],
                    "RAW_1SE_BASELINE_alpha": s["RAW_1SE_BASELINE_alpha"], "m_best": s["m_best"], "s_best": s["s_best"],
                    "threshold": s["threshold"], "eligible": " ".join(repr(a) for a in s["eligible"]),
                    "changed_vs_adapt": s["changed_vs_adapt"], "one_se_selects_alpha1": s["RAW_1SE_BASELINE_alpha"] == 1.0,
                    **{f"train_mean_bce_{repr(a)}": s["means"][repr(a)] for a in ALPHA_OF.values()},
                    **{f"outer_cal_bce_{repr(a)}": outer_bce[a] for a in ALPHA_OF.values()},
                    "outer_best_alpha_descriptive": min(outer_bce, key=lambda a: (outer_bce[a], a)),
                    "training_controls_sha256": fz["training_controls_sha256"]})
        for a in ARMS:
            if a in NATIVE:
                pk = fz["arms"][a]
                p = e["pred"][e["pred"].profile_key == pk].reset_index(drop=True)
                cutoff, target, kind = fz["profiles"][pk]["cutoff"], f"{pid}::{pk}", "v6_profile_alias"
            else:
                c = ctl[(pid, a)]
                p = load_control_predictions(c)
                cutoff, target, kind = c["cutoff"], c["predictions_path"], "historical_control"
            if not np.array_equal(p.row_index.to_numpy(), ev):
                raise IntegrityError(f"{pid} {a} arm rows")
            if not np.array_equal(p.policy_positive.to_numpy(bool), p.calibrated.to_numpy() >= cutoff):
                raise IntegrityError(f"{pid} {a} policy/cutoff mismatch")
            preds[(pid, a)] = p
            for view in VIEWS:
                m = metrics(y, p[view].to_numpy())
                for k in METRICS:
                    arm.append({**mt, "arm": a, "view": view, "metric": k, "value": m[k], "n": m["n"],
                                "events": m["events"], "nonevents": m["n"] - m["events"], "undefined_reason": None,
                                "target_kind": kind, "target": target})
            pol.append({**mt, "arm": a, "cutoff": cutoff, "cutoff_repr": repr(cutoff), "comparison": ">=",
                        **normalized_policy(y, p.calibrated.to_numpy(), cutoff)})
    return {"profile_metrics": pd.DataFrame(prof), "arm_metrics": pd.DataFrame(arm), "policy_counts": pd.DataFrame(pol),
            "selected_alpha": pd.DataFrame(sel), "_preds": preds}


def fold_units(am, lane, a, view, metric):

    q = am[(am.lane == lane) & (am.arm == a) & (am.view == view) & (am.metric == metric)]
    out = {}
    for r in REPEATS:
        for f in FOLDS:
            v = q[(q.repeat == r) & (q.fold == f)].value.to_numpy(float)
            need = 1 if lane == "full" else 2
            out[(r, f)] = float(np.mean(v)) if len(v) == need and np.isfinite(v).all() else None
    return out


def aggregate_units(units: dict) -> tuple[dict, float | None]:
    reps = {}
    for r in REPEATS:
        v = [units[(r, f)] for f in FOLDS]
        reps[r] = float(np.mean(v)) if all(x is not None for x in v) else None
    ov = float(np.mean([reps[r] for r in REPEATS])) if all(reps[r] is not None for r in REPEATS) else None
    return reps, ov


def contrasts(am) -> pd.DataFrame:
    rows = []
    for lane in ("full", "half"):
        for a, b in CONTRASTS:
            for view in VIEWS:
                for m in METRICS:
                    ua, ub = fold_units(am, lane, a, view, m), fold_units(am, lane, b, view, m)
                    d = {k: (None if ua[k] is None or ub[k] is None else ua[k] - ub[k]) for k in ua}
                    for (r, f), v in d.items():
                        rows.append({"lane": lane, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                                     "metric": m, "level": "fold", "repeat": r, "fold": f, "value_a": ua[(r, f)],
                                     "value_b": ub[(r, f)], "diff": v})
                    reps, ov = aggregate_units(d)
                    ra, oa = aggregate_units(ua)
                    rb, ob = aggregate_units(ub)
                    for r in REPEATS:
                        rows.append({"lane": lane, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                                     "metric": m, "level": "repeat", "repeat": r, "fold": None, "value_a": ra[r],
                                     "value_b": rb[r], "diff": reps[r]})
                    rows.append({"lane": lane, "a": a, "b": b, "direction": f"{a} minus {b}", "view": view,
                                 "metric": m, "level": "overall", "repeat": None, "fold": None, "value_a": oa,
                                 "value_b": ob, "diff": ov, "complete": ov is not None,
                                 "relative_change_vs_b": (ov / ob) if (ov is not None and ob) else None})
    return pd.DataFrame(rows)


def repeat_metrics(am) -> pd.DataFrame:
    rows = []
    for lane in ("full", "half"):
        for a in ARMS:
            for view in VIEWS:
                for m in METRICS:
                    reps, ov = aggregate_units(fold_units(am, lane, a, view, m))
                    for r in REPEATS:
                        rows.append({"lane": lane, "arm": a, "view": view, "metric": m, "level": "repeat",
                                     "repeat": r, "value": reps[r]})
                    rows.append({"lane": lane, "arm": a, "view": view, "metric": m, "level": "overall",
                                 "repeat": None, "value": ov})
    return pd.DataFrame(rows)


def training_amount(am) -> pd.DataFrame:
    rows = []
    for a in ("RAW_ADAPT", "RAW_1SE_BASELINE"):
        for view in VIEWS:
            for m in METRICS:
                fa, fg = fold_units(am, "full", a, view, m), fold_units(am, "full", "GLOBAL", view, m)
                ha, hg = fold_units(am, "half", a, view, m), fold_units(am, "half", "GLOBAL", view, m)
                d = {k: (ha[k] - hg[k]) - (fa[k] - fg[k]) for k in fa}
                for (r, f), v in d.items():
                    rows.append({"intervention": a, "view": view, "metric": m, "level": "fold", "repeat": r,
                                 "fold": f, "half_contrast": ha[(r, f)] - hg[(r, f)],
                                 "full_contrast": fa[(r, f)] - fg[(r, f)], "half_minus_full": v})
                reps, ov = aggregate_units(d)
                for r in REPEATS:
                    rows.append({"intervention": a, "view": view, "metric": m, "level": "repeat", "repeat": r,
                                 "fold": None, "half_minus_full": reps[r]})
                rows.append({"intervention": a, "view": view, "metric": m, "level": "overall", "repeat": None,
                             "fold": None, "half_minus_full": ov})
    return pd.DataFrame(rows)


def policy_rates(pol) -> pd.DataFrame:
    rows = []
    p = pol[~pol.arm.str.startswith("PROFILE::")]
    for lane in ("full", "half"):
        for a in ARMS:
            q = p[(p.lane == lane) & (p.arm == a)]
            rec = {"lane": lane, "arm": a}
            for k in ("sensitivity", "specificity", "ppv", "npv", "flagged_fraction"):
                units = {}
                for r in REPEATS:
                    for f in FOLDS:
                        v = q[(q.repeat == r) & (q.fold == f)][k].to_numpy(float)
                        units[(r, f)] = float(np.mean(v)) if len(v) and np.isfinite(v).all() else None
                rec[f"{k}_macro"] = aggregate_units(units)[1]
            t = q[["tp", "fp", "tn", "fn"]].sum()
            rec.update({f"pooled_{k}": int(t[k]) for k in ("tp", "fp", "tn", "fn")})
            rec["pooled_note"] = "record totals over repeated appearances; not a macro rate and not patients"
            rows.append(rec)
    return pd.DataFrame(rows)


def half_stability(preds, sel) -> pd.DataFrame:
    rows = []
    for r in REPEATS:
        for f in FOLDS:
            c0, c1 = f"half/r{r}/f{f}/h0", f"half/r{r}/f{f}/h1"
            for a in ("GLOBAL", "RAW_ADAPT", "RAW_1SE_BASELINE"):
                pa, pb = preds[(c0, a)], preds[(c1, a)]
                if not np.array_equal(pa.row_index.to_numpy(), pb.row_index.to_numpy()):
                    raise IntegrityError("halves on different rows")
                row = {"repeat": r, "fold": f, "arm": a}
                for view in VIEWS:
                    x, z = pa[view].to_numpy(float), pb[view].to_numpy(float)
                    if np.all(x == x[0]) or np.all(z == z[0]):
                        row[f"spearman_{view}"], row[f"spearman_{view}_reason"] = None, "constant_vector"
                    else:
                        s = float(spearmanr(x, z).statistic)
                        row[f"spearman_{view}"], row[f"spearman_{view}_reason"] = (s, None) if math.isfinite(s) \
                            else (None, "nonfinite")
                    row[f"mean_abs_diff_{view}"] = float(np.mean(np.abs(x - z)))
                row["policy_agreement"] = float(np.mean(pa.policy_positive.to_numpy() == pb.policy_positive.to_numpy()))
                if a != "GLOBAL":
                    col = f"{a}_alpha"
                    s0 = float(sel[sel.context == c0][col].iloc[0])
                    s1 = float(sel[sel.context == c1][col].iloc[0])
                    row.update(selected_alpha_h0=s0, selected_alpha_h1=s1, selected_alpha_agree=s0 == s1)
                rows.append(row)
    return pd.DataFrame(rows)


def routing(con, cfg_routing, integrity_ok, reasons) -> dict:
    out = {"rule": cfg_routing, "integrity_complete": bool(integrity_ok), "integrity_reasons": reasons}
    o = con[(con.level == "overall") & (con.view == "calibrated")]

    def g(lane, a, b, m):
        q = o[(o.lane == lane) & (o.a == a) & (o.b == b) & (o.metric == m)]
        return None if len(q) != 1 or pd.isna(q["diff"].iloc[0]) else float(q["diff"].iloc[0])
    vals = {lane: {"bce_vs_GLOBAL": g(lane, "RAW_1SE_BASELINE", "GLOBAL", "bce"),
                   "bce_vs_RAW_ADAPT": g(lane, "RAW_1SE_BASELINE", "RAW_ADAPT", "bce"),
                   "ap_vs_GLOBAL": g(lane, "RAW_1SE_BASELINE", "GLOBAL", "ap"),
                   "pauc_vs_GLOBAL": g(lane, "RAW_1SE_BASELINE", "GLOBAL", "pauc")} for lane in ("full", "half")}
    out["inputs"] = vals
    if not integrity_ok or any(v is None for d in vals.values() for v in d.values()):
        out["route"] = "PARTIAL_RESOURCE_OR_IDENTITY_BLOCK"
        return out
    fav = all(vals[l]["bce_vs_GLOBAL"] < 0 and vals[l]["bce_vs_RAW_ADAPT"] < 0 and vals[l]["ap_vs_GLOBAL"] >= 0 and
              vals[l]["pauc_vs_GLOBAL"] >= 0 for l in ("full", "half"))
    adv = all(vals[l]["bce_vs_GLOBAL"] > 0 for l in ("full", "half"))
    out["predicates"] = {"favorable_point_pattern": bool(fav), "adverse_point_pattern": bool(adv)}
    out["route"] = ("COMPLETE_FAVORABLE_POINT_PATTERN" if fav else
                    "COMPLETE_ADVERSE_POINT_PATTERN" if adv else "COMPLETE_MIXED_OR_NULL")
    out["status_only"] = "Mechanical reporting aid; not significance, clinical threshold or authority to expand work."
    return out


def historical_context(con) -> pd.DataFrame:

    v5 = pd.read_csv(REPO / "docs/results/smart_interaction_attenuation_v5/contrasts.csv")
    rows = []
    for m in METRICS:
        for view in VIEWS:
            q5 = v5[(v5.family == "full") & (v5.a == "RAW_ADAPT") & (v5.b == "GLOBAL") & (v5.level == "overall") &
                    (v5.view == view) & (v5.metric == m)]
            q6 = con[(con.lane == "full") & (con.a == "RAW_ADAPT") & (con.b == "GLOBAL") & (con.level == "overall") &
                     (con.view == view) & (con.metric == m)]
            h5 = v5[(v5.family == "half") & (v5.a == "RAW_ADAPT") & (v5.b == "GLOBAL") & (v5.level == "overall") &
                    (v5.view == view) & (v5.metric == m)]
            h6 = con[(con.lane == "half") & (con.a == "RAW_ADAPT") & (con.b == "GLOBAL") & (con.level == "overall") &
                     (con.view == view) & (con.metric == m)]
            rows.append({"metric": m, "view": view, "contrast": "RAW_ADAPT minus GLOBAL",
                         "v5_adaptive_full": float(q5["diff"].iloc[0]), "v6_fixed_full": float(q6["diff"].iloc[0]),
                         "v5_fixed_half": float(h5["diff"].iloc[0]), "v6_fixed_half": float(h6["diff"].iloc[0]),
                         "note": "historical context only; not merged, not selected, not fresh validation"})
    return pd.DataFrame(rows)
