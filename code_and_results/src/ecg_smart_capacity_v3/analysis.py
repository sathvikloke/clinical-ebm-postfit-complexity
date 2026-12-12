




from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from ecg_smart_interactions.core import REPO, array_digest
from ecg_smart_interactions.data import outer_partition
from ecg_smart_interactions.estimators import apply_sigmoid, positive_proba
from ecg_smart_interactions import selectors as v1sel
from ecg_smart_reciprocal.metrics import apply_policy, metric_values

from . import science as S

V1_ROOT = REPO / "artifacts/smart_interactions/v1"
HIST_V1 = ("C_HGB_NATIVE", "F_HGB_NATIVE")
HIST_V2 = ("REG_FAST", "REG_FREQ", "REG_MEAN")
REPEATS = (2027, 2028, 2029)
FOLDS = (0, 1, 2, 3, 4)


def partitions(splits):
    return [outer_partition(splits, r, f) for r in REPEATS for f in FOLDS]



def v2_sources_unchanged() -> dict:
    ident = S.read(S.V2_ROOT / "freeze.json")["identity"]
    changed = [p for p, h in ident["hashes"].items() if S.filehash(REPO / p) != h]
    return {"v2_freeze_digest": S.read(S.V2_ROOT / "freeze.json")["identity_digest"],
            "n_sources": len(ident["hashes"]), "changed": changed}


def _v2_cell(op, arm):
    path = S.V2_ROOT / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm
    comp = S.read(path / "completion.json")
    v2freeze = S.read(S.V2_ROOT / "freeze.json")["identity_digest"]
    family, selector = arm.split("_")
    expected = {"freeze": v2freeze, "repeat": op.repeat, "fold": op.fold, "family": family,
                "selector": selector.lower(), "train": array_digest(op.train), "eval": array_digest(op.eval)}
    if comp["identity"] != expected:
        raise S.IntegrityError(f"v2 {arm} r{op.repeat}f{op.fold} identity differs")
    d = path / comp["attempt"]
    for f, h in comp["files"].items():
        if S.filehash(d / f) != h:
            raise S.IntegrityError(f"v2 {arm} {f} hash differs")
    return path, comp, d, S.read(d / "result.json")


def check_v2_cell(ds, op, arm) -> dict:

    path, comp, d, r = _v2_cell(op, arm)
    pred = pd.read_parquet(d / "predictions.parquet")
    if not np.array_equal(pred.row_index.to_numpy(), op.eval):
        raise S.IntegrityError("v2 evaluation rows differ")
    model = joblib.load(d / "model.joblib")
    X = ds.matrix(op.eval, "compact")
    raw = positive_proba(model, X)
    cal = apply_sigmoid(r["calibrator"], raw)[0]
    err = float(max(np.max(np.abs(raw - pred.raw)), np.max(np.abs(cal - pred.calibrated))))
    if err != 0.0 or not np.array_equal(pred.policy_positive.to_numpy(), cal >= r["cutoff"]):
        raise S.IntegrityError(f"v2 {arm} prediction/policy reproduction error {err}")
    out = {"producer": "smart_repair_dev_v2", "arm": arm, "repeat": op.repeat, "fold": op.fold,
           "cell_path": str(path.relative_to(REPO)), "completion_sha256": S.filehash(path / "completion.json"),
           "attempt": comp["attempt"], "files": comp["files"], "selected_position": r["selected_position"],
           "selected_params": r["selected_params"], "calibrator": {k: r["calibrator"][k] for k in ("a_", "b_")},
           "effective_slope": r["calibrator"]["effective_slope"], "cutoff": r["cutoff"], "n_pairs": r["n_pairs"],
           "nonzero_pairs": r["nonzero_pairs"], "pairs": r["pairs"]}
    y = ds.labels(op.eval)
    for view, p in (("raw", raw), ("calibrated", cal)):
        m = metric_values(y, p)
        if max(abs(m[k] - r[view][k]) for k in S.METRICS) > 1e-12:
            raise S.IntegrityError("v2 saved metrics differ from recomputation")
        out[view] = {k: m[k] for k in S.METRICS}
    out["policy"] = apply_policy(y, cal, r["cutoff"])
    out["train_raw"] = {k: r["train_raw"][k] for k in S.METRICS}
    return out, r, d


def bridge_additive_compact(ds, splits, settings) -> dict:

    v2 = S.v2_helpers()
    v2cfg, v1cfg = S.read(S.V2_CONFIG), S.read(S.V1_CONFIG)
    recipe_equal = []
    for cand in settings.reg_grid:
        old = v2.build_model(v1cfg, v2cfg, "REG", cand, [], 12345).get_params()
        new = S.build_ebm(settings.reg_params(25, cand, 0, 16, 12345)).get_params()
        recipe_equal.append(old == new)
    if not all(recipe_equal):
        raise S.IntegrityError("v3 compact additive recipe differs from the v2 REG_NONE recipe")
    cells, problems = [], []
    for op in partitions(splits):
        try:
            out, r, d = check_v2_cell(ds, op, "REG_NONE")
            if r["selected_params"] not in settings.reg_grid or r["n_pairs"] != 0:
                raise S.IntegrityError("v2 REG_NONE candidate/term mismatch")
            fits = S.read(d / "fits.json")
            permitted = {f"inner_{c}_{j}": tr for c in range(4) for j, (tr, _) in enumerate(op.inner)}
            permitted.update({f"cal_{j}": tr for j, (tr, _) in enumerate(op.cal)})
            permitted["final"] = op.train
            if len(fits) != 16:
                raise S.IntegrityError("v2 REG_NONE fit count")
            for tr in fits:
                kind = tr["fit_id"].split(":")[-1]
                rows = permitted[kind]
                if tr["rows_digest"] != array_digest(rows):
                    raise S.IntegrityError("v2 REG_NONE fit rows differ")
                bags = S.grouped_bags(ds.labels(rows), ds.groups_of(rows), op.repeat, rows)
                if tr["bags_digest"] != array_digest(bags):
                    raise S.IntegrityError("v2 REG_NONE bag seed bridge differs")
            out["fit_rows_and_bags_reconstructed"] = True
            cells.append(out)
        except Exception as exc:
            problems.append({"repeat": op.repeat, "fold": op.fold, "error": repr(exc)})
    return {"producer": "smart_repair_dev_v2 REG_NONE", "consumer": "smart_capacity_alignment_v3 ADD_C",
            "recipe_equal_per_candidate": recipe_equal, "sources": v2_sources_unchanged(), "cells": cells,
            "problems": problems, "complete": not problems and len(cells) == 15,
            "note": "Reused evidence; not counted as new fits. Bags and fit rows reconstructed via frozen v2 helpers."}


def historical_controls(ds, splits) -> dict:
    rows, problems = [], []
    for op in partitions(splits):
        for arm in HIST_V2:
            try:
                out, _, _ = check_v2_cell(ds, op, arm)
                out["label"] = "V2_" + arm
                rows.append(out)
            except Exception as exc:
                problems.append({"arm": arm, "repeat": op.repeat, "fold": op.fold, "error": repr(exc)})
        for arm in HIST_V1:
            try:
                base = V1_ROOT / "cells/E1" / f"r{op.repeat}" / f"f{op.fold}" / arm
                res = list(base.glob("*/attempt_*/result.json"))
                if len(res) != 1:
                    raise S.IntegrityError("ambiguous v1 baseline")
                p = res[0]
                r = S.read(p)
                pred = pd.read_parquet(p.parent / "predictions.parquet").sort_values("row_index")
                if not np.array_equal(pred.row_index.to_numpy(), op.eval):
                    raise S.IntegrityError("v1 baseline rows")
                if S.filehash(p.parent / "model.joblib") != r["model_sha256"]:
                    raise S.IntegrityError("v1 baseline model changed")
                out = {"producer": "smart_interactions_v1 E1", "label": "V1_" + arm, "arm": arm, "repeat": op.repeat,
                       "fold": op.fold, "result_path": str(p.relative_to(REPO)), "result_sha256": S.filehash(p),
                       "predictions_sha256": S.filehash(p.parent / "predictions.parquet"),
                       "selected_candidate": r["selected_candidate"], "selected_position": r["selected_position"]}
                y = ds.labels(op.eval)
                for view in ("raw", "calibrated"):
                    m = metric_values(y, pred[view].to_numpy())
                    if max(abs(m[k] - r["eval"][view][k]) for k in S.METRICS) > 1e-10:
                        raise S.IntegrityError("v1 baseline metric mismatch")
                    out[view] = {k: m[k] for k in S.METRICS}
                inner = pd.read_csv(p.parent / "inner_scores.csv")
                out["inner_scores"] = inner[["candidate_position", "inner_fold", "pauc", "ap", "bce"]].to_dict("records")
                rows.append(out)
            except Exception as exc:
                problems.append({"arm": arm, "repeat": op.repeat, "fold": op.fold, "error": repr(exc)})
    return {"controls": rows, "problems": problems, "complete": not problems and len(rows) == 75}



def _role_map(splits):
    roles = {}
    for op in partitions(splits):
        roles[(op.repeat, array_digest(op.train))] = (op.fold, "outer_train")
        for j, (tr, _) in enumerate(op.inner):
            roles[(op.repeat, array_digest(tr))] = (op.fold, f"inner_{j}")
        for j, (tr, _) in enumerate(op.cal):
            roles[(op.repeat, array_digest(tr))] = (op.fold, f"cal_{j}")
    return roles


def _jac(a, b):
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / len(a | b) if a | b else 1.0


def v2_selector_diagnostics(ds, splits) -> dict:


    roles = _role_map(splits)
    ctx_rows = []
    for mpath in sorted((S.V2_ROOT / "screening").glob("*/manifest.json")):
        m = S.read(mpath)
        z = np.load(mpath.parent / "rankings.npz")
        mem = np.load(mpath.parent / "members.npz")
        rows = mem["rows_-1"]
        fold, role = roles.get((m["identity"]["repeat"], array_digest(rows)), (None, "unmatched"))
        full, subs = z["full_strength"], z["sub_strengths"]
        sub_orders = list(z["sub_orders"])
        fast = v1sel.fast_select(z["full_order"], 10)
        freq, finfo = v1sel.frequency_select(sub_orders, 10)
        mean, _ = v1sel.mean_rank_select(sub_orders, 10)
        counts = np.zeros(300, dtype=int)
        for o in sub_orders:
            counts[o[:10]] += 1
        mean_rank = np.mean([v1sel.ordinal_ranks(o) for o in sub_orders], axis=0)
        sel = np.lexsort((np.arange(300), mean_rank, -counts))[:10]
        boundary = counts[sel[-1]]
        mean_strength = subs.mean(axis=0)
        ms_top = [v1sel.PAIRS[p] for p in v1sel.ranking_from_strength(mean_strength)[:10]]
        sub_top = [set(map(int, o[:10])) for o in sub_orders]
        pair_j = [len(a & b) / len(a | b) for a, b in itertools.combinations(sub_top, 2)]
        def rho(a, b):
            if np.all(a == a[0]) or np.all(b == b[0]):
                return None
            return float(spearmanr(a, b).statistic)
        ctx_rows.append({
            "context": mpath.parent.name[:16], "family": m["identity"]["family"], "repeat": m["identity"]["repeat"],
            "fold": fold, "role": role, "n_rows": int(len(rows)), "events": int(ds.labels(rows).sum()),
            "fast_freq_overlap": len(set(fast) & set(freq)), "fast_mean_overlap": len(set(fast) & set(mean)),
            "freq_mean_overlap": len(set(freq) & set(mean)), "fast_freq_jaccard": _jac(fast, freq),
            "freq_boundary_count": int(boundary), "pairs_at_boundary_count": int((counts == boundary).sum()),
            "selected_at_boundary_count": int((counts[sel] == boundary).sum()),
            "boundary_tie_broken_by_mean_rank": bool((counts == boundary).sum() > (counts[sel] == boundary).sum()),
            "pairs_in_all_12_top10": int((counts == 12).sum()), "pairs_with_nonzero_count": int((counts > 0).sum()),
            "distinct_count_values": int(len(np.unique(counts))),
            "meanrank_vs_meanstrength_top10_overlap": len(set(mean) & set(ms_top)),
            "spearman_meanrank_vs_meanstrength": rho(-mean_rank, mean_strength),
            "spearman_full_vs_meanstrength": rho(full, mean_strength),
            "full_zero_strengths": int((full == 0).sum()), "full_all_zero": bool(np.all(full == 0)),
            "sub_zero_strength_mean": float((subs == 0).sum(axis=1).mean()),
            "sub_all_zero_rankings": int(np.all(subs == 0, axis=1).sum()),
            "subsample_top10_pairwise_jaccard_mean": float(np.mean(pair_j)),
            "subsample_top10_pairwise_jaccard_min": float(np.min(pair_j)),
            "full_strength_tied_values": int(len(full) - len(np.unique(full)))})
    pred_rows = []
    for op in partitions(splits):
        for family in ("REG", "SHORT"):
            got = {}
            for sel in ("FAST", "FREQ", "MEAN", "NONE"):
                _, _, d, r = _v2_cell(op, f"{family}_{sel}")
                got[sel] = (r, pd.read_parquet(d / "predictions.parquet"))
            for a, b in (("FAST", "FREQ"), ("FAST", "MEAN"), ("FREQ", "MEAN"), ("FREQ", "NONE"), ("FAST", "NONE")):
                ra, pa = got[a]
                rb, pb = got[b]
                if not np.array_equal(pa.row_index.to_numpy(), pb.row_index.to_numpy()):
                    raise S.IntegrityError("v2 prediction rows differ between arms")
                dc = np.abs(pa.calibrated.to_numpy() - pb.calibrated.to_numpy())
                pred_rows.append({"family": family, "repeat": op.repeat, "fold": op.fold, "a": a, "b": b,
                                  "pair_overlap": len(set(map(tuple, ra["pairs"])) & set(map(tuple, rb["pairs"]))),
                                  "pair_jaccard": _jac(ra["pairs"], rb["pairs"]) if ra["pairs"] or rb["pairs"] else None,
                                  "identical_pair_lists": sorted(map(tuple, ra["pairs"])) == sorted(map(tuple, rb["pairs"])),
                                  "mean_abs_calibrated_diff": float(dc.mean()), "max_abs_calibrated_diff": float(dc.max()),
                                  "spearman_raw": float(spearmanr(pa.raw, pb.raw).statistic),
                                  "policy_agreement": float(np.mean(pa.policy_positive.to_numpy() == pb.policy_positive.to_numpy())),
                                  "pauc_difference_calibrated": ra["calibrated"]["pauc"] - rb["calibrated"]["pauc"]})
    cell_rows = []
    for op in partitions(splits):
        for family in ("REG", "SHORT"):
            for sel in ("NONE", "FAST", "FREQ", "MEAN"):
                _, _, d, r = _v2_cell(op, f"{family}_{sel}")
                bi = r.get("best_iteration") or []
                cell_rows.append({"arm": f"{family}_{sel}", "repeat": op.repeat, "fold": op.fold,
                                  "selected_position": r["selected_position"], "selected_params": json.dumps(r["selected_params"]),
                                  "effective_slope": r["calibrator"]["effective_slope"],
                                  "orientation_flag": r["calibrator"]["orientation_flag"],
                                  "train_pauc_raw": r["train_raw"]["pauc"], "outer_pauc_calibrated": r["calibrated"]["pauc"],
                                  "nonzero_pairs": r["nonzero_pairs"], "n_pairs": r["n_pairs"],
                                  "max_main_steps": int(max(bi[0])) if bi else None})
    return {"contexts": ctx_rows, "prediction_pairs": pred_rows, "cells": cell_rows}



def probe_summaries(root: Path, ds, splits) -> list:
    out = []
    op = outer_partition(splits, 2027, 0)
    v2_ref = {}
    for mpath in (S.V2_ROOT / "screening").glob("*/manifest.json"):
        m = S.read(mpath)
        if m["identity"]["family"] == "REG" and m["identity"]["repeat"] == 2027:
            v2_ref[m["identity"]["rows"]] = mpath.parent
    for comp in sorted((root / "probes").glob("*/completion.json")):
        m = S.read(comp)
        r = S.read(comp.parent / m["attempt"] / "result.json")
        z = np.load(comp.parent / m["attempt"] / "strengths.npz")
        s0, s1, o0, o1 = z["lambda0"], z["lambda1"], z["order0"], z["order1"]
        n = len(s0)
        rk0, rk1 = v1sel.ordinal_ranks(o0), v1sel.ordinal_ranks(o1)
        top0, top1 = set(o0[:10].tolist()), set(o1[:10].tolist())
        row = {"probe": r["probe"], "context": r["context"], "input": r["input"],
               "max_bins": r["candidate"]["max_bins"], "reg_lambda_reference": r["candidate"]["reg_lambda"],
               "n_rows": r["fit"]["n"], "events": r["fit"]["events"], "n_pairs": n,
               "spearman_strength": float(spearmanr(s0, s1).statistic),
               "kendall_strength": float(kendalltau(s0, s1).statistic),
               "top10_overlap": len(top0 & top1), "top25_overlap": len(set(o0[:25].tolist()) & set(o1[:25].tolist())),
               "top50_overlap": len(set(o0[:50].tolist()) & set(o1[:50].tolist())),
               "max_abs_rank_change_top10_lambda0": int(np.max(np.abs(rk0[o0[:10]] - rk1[o0[:10]]))),
               "identical_order": bool(np.array_equal(o0, o1)),
               "strength_ratio_median_l1_over_l0": float(np.median(s1[s0 > 0] / s0[s0 > 0])) if (s0 > 0).any() else None}
        for tag, s in (("l0", s0), ("l1", s1)):
            row.update({f"{tag}_zero": int((s == 0).sum()), f"{tag}_negative": int((s < 0).sum()),
                        f"{tag}_tied_values": int(n - len(np.unique(s))), f"{tag}_min": float(s.min()),
                        f"{tag}_median": float(np.median(s)), f"{tag}_max": float(s.max()), f"{tag}_sum": float(s.sum())})
        row["v2_reference_bridge"] = None
        if r["context"] == "outer_train" and r["input"] == "C" and r["candidate"] == {"max_bins": 128, "reg_lambda": 1.0}:
            p = v2_ref.get(array_digest(op.train))
            if p is not None:
                v2s = np.load(p / "rankings.npz")["full_strength"]
                row["v2_reference_bridge"] = {"max_abs_lambda0_vs_v2_saved": float(np.max(np.abs(v2s - s0))),
                                              "identical_order": bool(np.array_equal(v1sel.ranking_from_strength(v2s), o0))}
        out.append(row)
    return out



def cell_results(root: Path) -> list:
    out = []
    for p in sorted((root / "cells").glob("r*/f*/*/completion.json")):
        m = S.read(p)
        out.append((p.parent, m, S.read(p.parent / m["attempt"] / "result.json")))
    return out


def build_aliases(root: Path, settings, splits) -> dict:

    made, missing = [], []
    for iid in settings.cfg["native_capacity"]["inputs"]:
        for op in partitions(splits):
            caps = []
            for arm in S.capacity_arms(settings, iid):
                p = root / "cells" / f"r{op.repeat}" / f"f{op.fold}" / arm / "completion.json"
                if not p.exists():
                    caps = None
                    break
                m = S.read(p)
                r = S.read(p.parent / m["attempt"] / "result.json")
                caps.append({"arm": arm, "inner_means": r["inner_means"], "completion": p, "m": m,
                             "selected": r["selected_position"]})
            if caps is None:
                missing.append(f"{iid} r{op.repeat} f{op.fold}")
                continue
            choice = S.adaptive_choice([{"arm": c["arm"], "inner_means": c["inner_means"]} for c in caps])
            chosen = caps[choice["capacity_position"]]
            for c, w in zip(caps, choice["stage2_table"]):
                if c["selected"] != w["winner_candidate"]:
                    raise S.IntegrityError("stage-1 winner differs from the fixed cell's own selection")
            alias = {"alias": f"NAT_{iid}_ADAPT", "input": iid, "repeat": op.repeat, "fold": op.fold,
                     "chosen_arm": choice["arm"], "capacity_position": choice["capacity_position"],
                     "stage2_table": choice["stage2_table"], "stage2_ties": choice["stage2_ties"],
                     "aliased_completion": str(chosen["completion"].relative_to(root)),
                     "aliased_completion_sha256": S.filehash(chosen["completion"]),
                     "aliased_files": chosen["m"]["files"], "new_fits": 0,
                     "rule": "stage1 select_candidate within capacity; stage2 select_candidate over six winners in "
                             "capacity order (k asc, bins asc); inner scores only"}
            S.write(root / "aliases" / f"NAT_{iid}_ADAPT" / f"r{op.repeat}_f{op.fold}.json", alias)
            made.append(alias)
    return {"aliases": made, "missing": missing}


def _fold_rows(label, source, repeat, fold, rec, extra=None):
    rows = []
    for view in ("raw", "calibrated"):
        for m in S.METRICS:
            rows.append({"arm": label, "repeat": repeat, "fold": fold, "view": view, "metric": m,
                         "value": float(rec[view][m]), "source": source, **(extra or {})})
    return rows


def contrast_plan(settings) -> list:

    P = []
    caps = settings.capacities
    P.append(("NAT_C_K10_B16", "V2_REG_FAST", "primary: native compact k10/b16 vs v2 reference FAST (same input)"))
    for iid in ("C", "F"):
        P.append((f"NAT_{iid}_ADAPT", f"HGB24_{iid}", "primary: adaptive native vs matched-input expanded HGB"))
        P.append((f"NAT_{iid}_ADAPT", f"NAT_{iid}_K10_B16", "primary: adaptive vs fixed k10/b16 (same input)"))
        P.append((f"NAT_{iid}_ADAPT", f"ADD_{iid}", "adaptive native vs matched additive (same input)"))
        P.append((f"NAT_{iid}_ADAPT", f"V1_{iid}_HGB_NATIVE", "adaptive native vs historical 4-candidate HGB (same input)"))
        P.append((f"HGB24_{iid}", f"V1_{iid}_HGB_NATIVE", "expanded vs historical HGB search (same input)"))
        for k, b in caps:
            a = f"NAT_{iid}_K{k}_B{b}"
            P.append((a, f"HGB24_{iid}", "fixed native vs matched-input expanded HGB"))
            P.append((a, f"ADD_{iid}", "fixed native vs matched additive (same input)"))
    for k, b in caps:
        P.append((f"NAT_F_K{k}_B{b}", f"NAT_C_K{k}_B{b}", "cross-input: full vs compact at identical capacity"))
    P.append(("NAT_F_ADAPT", "NAT_C_ADAPT", "cross-input: adaptive full vs adaptive compact"))
    P.append(("ADD_F", "ADD_C", "cross-input: full vs compact additive"))
    P.append(("HGB24_F", "HGB24_C", "cross-input: full vs compact expanded HGB"))
    P.append(("NAT_C_ADAPT", "HGB24_F", "cross-input: adaptive compact native vs full expanded HGB (not same-input)"))
    P.append(("ALN_FREQ_C", "ALN_FAST_C", "primary: aligned Frequency10 vs aligned FAST (same input)"))
    P.append(("ALN_FAST_C", "V2_REG_FAST", "primary: aligned FAST vs v2 reference FAST"))
    P.append(("ALN_FREQ_C", "V2_REG_FREQ", "primary: aligned Frequency10 vs v2 reference Frequency10"))
    P.append(("ALN_FAST_C", "NAT_C_K10_B16", "aligned FAST vs native compact k10/b16"))
    P.append(("ALN_FREQ_C", "NAT_C_K10_B16", "aligned Frequency10 vs native compact k10/b16"))
    P.append(("ALN_FREQ_C", "ADD_C", "aligned Frequency10 vs compact additive"))
    P.append(("ALN_FAST_C", "ADD_C", "aligned FAST vs compact additive"))
    P.append(("ALN_FREQ_C", "HGB24_C", "aligned Frequency10 vs compact expanded HGB"))
    P.append(("NAT_C_K10_B16", "V2_REG_FREQ", "native compact k10/b16 vs v2 reference Frequency10"))
    return P


def aggregate(root: Path, settings, ds, splits, bridge: dict, hist: dict, aliases: dict) -> dict:
    t = root / "tables"
    t.mkdir(exist_ok=True)
    values, selection, inner_rows, calib, policy, complexity, pair_inv, stop_rows = [], [], [], [], [], [], [], []
    by_cell = {}
    for path, m, r in cell_results(root):
        arm = r["arm"]
        by_cell[(arm, r["repeat"], r["fold"])] = r
        values += _fold_rows(arm, "v3_new", r["repeat"], r["fold"], r)
        selection.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"],
                          "selected_position": r["selected_position"], "selected_params": json.dumps(r["selected_params"]),
                          **r["selection_ties"]})
        for row in pd.read_csv(path / m["attempt"] / "inner_scores.csv").to_dict("records"):
            inner_rows.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"], **row})
        c = r["calibrator"]
        calib.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"], "a_": c["a_"], "b_": c["b_"],
                      "effective_slope": c["effective_slope"], "orientation_flag": c["orientation_flag"],
                      "degenerate_flag": c["degenerate_flag"], "oof_clipped": c["oof_clipped"],
                      "eval_clipped": r["calibrated_clipped"]})
        policy.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"], "cutoff": r["cutoff"],
                       "train_specificity": r["train_policy"]["train_specificity"],
                       "train_sensitivity": r["train_policy"]["train_sensitivity"],
                       "no_positive_sentinel": r["train_policy"]["is_no_positive_sentinel"], **r["policy"]})
        st = r.get("stopping") or []
        main = next((s for s in st if s["stage"] == "main"), None)
        pst = next((s for s in st if s["stage"] == "pairs"), None)
        complexity.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"], "input": r["input"],
                           "n_features": r["n_features"], "k_requested": r["spec"]["k"],
                           "interaction_bins": r["spec"]["interaction_bins"], "n_pairs": r["n_pairs"],
                           "nonzero_pairs": r["nonzero_pairs"], "model_bytes": r["model_bytes"],
                           "train_pauc_raw": r["train_raw"]["pauc"], "outer_pauc_raw": r["raw"]["pauc"],
                           "train_outer_pauc_gap": r["train_raw"]["pauc"] - r["raw"]["pauc"],
                           "train_bce_calibrated": r["train_calibrated"]["bce"],
                           "outer_bce_calibrated": r["calibrated"]["bce"],
                           "train_extreme_low_fraction": r["train_extreme_low_fraction"],
                           "main_equiv_rounds_median": float(np.median(main["equivalent_rounds"])) if main else None,
                           "main_equiv_rounds_max": float(np.max(main["equivalent_rounds"])) if main else None,
                           "pair_equiv_rounds_median": float(np.median(pst["equivalent_rounds"])) if pst and pst["terms"] else None,
                           "any_stage_hit_cap": bool(any(any(s["hit_step_cap"]) for s in st)) if st else None,
                           "reconstruction_error": r["reconstruction_error"], "fit_seconds": r["fit_seconds"],
                           "screen_seconds": r["screen_seconds"], "cell_wall_seconds": r["timing"]["cell_wall"]})
        for p, names in zip(r["pairs"], r["pair_names"]):
            pair_inv.append({"arm": arm, "repeat": r["repeat"], "fold": r["fold"], "i": p[0], "j": p[1],
                             "feature_i": names[0], "feature_j": names[1]})
        fits = S.read(path / m["attempt"] / "fits.json")
        for f in fits:
            for s in f.get("stopping") or []:
                for b, (steps, eq, hit) in enumerate(zip(s["steps"], s["equivalent_rounds"], s["hit_step_cap"])):
                    stop_rows.append({"arm": arm, "kind": f["kind"], "stage": s["stage"], "bag": b, "steps": steps,
                                      "terms": s["terms"], "equivalent_rounds": eq, "hit_step_cap": hit})
    for c in bridge["cells"]:
        values += _fold_rows("ADD_C", "v2_reused_bridge", c["repeat"], c["fold"], c)
    for c in hist["controls"]:
        values += _fold_rows(c["label"], "historical_control", c["repeat"], c["fold"], c)
    alias_rows = []
    for a in aliases["aliases"]:
        r = by_cell[(a["chosen_arm"], a["repeat"], a["fold"])]
        values += _fold_rows(a["alias"], "v3_alias_no_fit", a["repeat"], a["fold"], r)
        k, b = a["chosen_arm"].split("_K")[1].split("_B")
        alias_rows.append({"alias": a["alias"], "repeat": a["repeat"], "fold": a["fold"], "chosen_arm": a["chosen_arm"],
                           "k": int(k), "interaction_bins": int(b), "capacity_position": a["capacity_position"],
                           "winner_candidate": a["stage2_table"][a["capacity_position"]]["winner_candidate"],
                           **{f"stage2_{x}": v for x, v in a["stage2_ties"].items()}})
    frame = pd.DataFrame(values)
    frame.to_csv(t / "fold_metrics.csv", index=False)
    reps = frame.groupby(["arm", "view", "metric", "repeat"]).agg(value=("value", "mean"), n_folds=("value", "size")).reset_index()
    reps.to_csv(t / "repeat_metrics.csv", index=False)
    overall = reps.groupby(["arm", "view", "metric"]).agg(value=("value", "mean"), n_repeats=("value", "size"),
                                                          repeat_min=("value", "min"), repeat_max=("value", "max")).reset_index()
    overall.to_csv(t / "overall_metrics.csv", index=False)
    contrasts, incomplete = [], []
    for a, b, kind in contrast_plan(settings):
        L, R = reps[reps.arm == a], reps[reps.arm == b]
        fa, fb = frame[frame.arm == a], frame[frame.arm == b]
        if fa.empty or fb.empty or len(fa) != len(fb) or (L.n_folds != 5).any() or (R.n_folds != 5).any():
            incomplete.append({"a": a, "b": b, "kind": kind, "a_rows": len(fa), "b_rows": len(fb)})
            continue
        z = L.merge(R, on=["view", "metric", "repeat"], suffixes=("_a", "_b"))
        for q in z.itertuples():
            contrasts.append({"a": a, "b": b, "comparison": kind, "view": q.view, "metric": q.metric,
                              "repeat": q.repeat, "difference": q.value_a - q.value_b,
                              "better_direction": "lower" if q.metric in ("bce", "brier") else "higher"})
    cframe = pd.DataFrame(contrasts)
    cframe.to_csv(t / "repeat_contrasts.csv", index=False)
    if len(cframe):
        oc = cframe.groupby(["a", "b", "comparison", "view", "metric", "better_direction"]).agg(
            difference=("difference", "mean"), n_repeats=("difference", "size"),
            repeat_min=("difference", "min"), repeat_max=("difference", "max")).reset_index()
        oc["repeats_favoring_a"] = cframe.assign(f=lambda d: np.where(d.better_direction == "lower", d.difference < 0, d.difference > 0)) \
            .groupby(["a", "b", "comparison", "view", "metric", "better_direction"]).f.sum().values
        oc.to_csv(t / "overall_contrasts.csv", index=False)
    fold_c = []
    for a, b, kind in contrast_plan(settings):
        fa = frame[(frame.arm == a)].set_index(["view", "metric", "repeat", "fold"]).value
        fb = frame[(frame.arm == b)].set_index(["view", "metric", "repeat", "fold"]).value
        j = (fa - fb).dropna()
        for (v, mm, rr, ff), d in j.items():
            fold_c.append({"a": a, "b": b, "view": v, "metric": mm, "repeat": rr, "fold": ff, "difference": d})
    pd.DataFrame(fold_c).to_csv(t / "fold_contrasts.csv", index=False)
    pd.DataFrame(selection).to_csv(t / "candidate_selection.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(t / "inner_candidate_scores.csv", index=False)
    pd.DataFrame(calib).to_csv(t / "calibration.csv", index=False)
    pd.DataFrame(policy).to_csv(t / "policy.csv", index=False)
    cx = pd.DataFrame(complexity)
    cx.to_csv(t / "complexity.csv", index=False)
    pd.DataFrame(alias_rows).to_csv(t / "adaptive_choices.csv", index=False)
    if alias_rows:
        pd.DataFrame(alias_rows).groupby(["alias", "k", "interaction_bins"]).size().rename("cells").reset_index() \
            .to_csv(t / "adaptive_capacity_counts.csv", index=False)
    if selection:
        sel = pd.DataFrame(selection)
        sel.groupby(["arm", "selected_position", "selected_params"]).size().rename("cells").reset_index() \
            .to_csv(t / "candidate_selection_counts.csv", index=False)
    pi = pd.DataFrame(pair_inv)
    pi.to_csv(t / "pair_inventory_by_cell.csv", index=False)
    if len(pi):
        pi.groupby(["arm", "feature_i", "feature_j"]).size().rename("final_models").reset_index() \
            .sort_values(["arm", "final_models"], ascending=[True, False]).to_csv(t / "pair_inventory_counts.csv", index=False)
    sr = pd.DataFrame(stop_rows)
    if len(sr):
        sr.groupby(["arm", "stage"]).agg(bag_stages=("steps", "size"), hit_cap=("hit_step_cap", "sum"),
                                         eq_rounds_median=("equivalent_rounds", "median"),
                                         eq_rounds_max=("equivalent_rounds", "max"),
                                         eq_rounds_min=("equivalent_rounds", "min")).reset_index() \
            .to_csv(t / "stopping_summary.csv", index=False)
    if len(cx):
        cx.groupby("arm").agg(cells=("fold", "size"), mean_nonzero_pairs=("nonzero_pairs", "mean"),
                              zero_pair_models=("nonzero_pairs", lambda s: int(((s == 0) & (cx.loc[s.index, "n_pairs"] > 0)).sum())),
                              mean_model_bytes=("model_bytes", "mean"), mean_gap=("train_outer_pauc_gap", "mean"),
                              mean_fit_seconds=("fit_seconds", "mean"), mean_screen_seconds=("screen_seconds", "mean")) \
            .reset_index().to_csv(t / "complexity_summary.csv", index=False)
        cal = pd.DataFrame(calib)
        cal.groupby("arm").agg(slope_mean=("effective_slope", "mean"), slope_min=("effective_slope", "min"),
                               slope_max=("effective_slope", "max"), orientation_flags=("orientation_flag", "sum"),
                               degenerate_flags=("degenerate_flag", "sum")).reset_index() \
            .to_csv(t / "calibration_summary.csv", index=False)
    S.write(t / "contrast_incomplete.json", incomplete)
    return {"fold_rows": len(frame), "contrast_rows": len(cframe), "incomplete_contrasts": incomplete}



def fit_ledger(root: Path) -> dict:
    p = root / "fit_events.jsonl"
    events = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    starts = {e["fit_id"]: e for e in events if e["event"] == "start"}
    done = {e["fit_id"]: e for e in events if e["event"] == "complete"}
    failed = {e["fit_id"]: e for e in events if e["event"] == "failed"}
    interrupted = [f for f in starts if f not in done and f not in failed]
    published = set()
    for path, m, _ in cell_results(root):
        for f in S.read(path / m["attempt"] / "fits.json"):
            published.add(f["fit_id"])
    screen_fits = 0
    for mp in (root / "screening").glob("*/manifest.json"):
        for f in S.read(mp)["fits"]:
            published.add(f["fit_id"])
            screen_fits += 1
    for cp in (root / "probes").glob("*/completion.json"):
        m = S.read(cp)
        published.add(S.read(cp.parent / m["attempt"] / "result.json")["fit"]["fit_id"])
    abandoned = [f for f in done if f not in published]
    by_kind = {}
    for kind in ("base", "screen", "probe"):
        by_kind[kind] = {"started": sum(e["kind"] == kind for e in starts.values()),
                         "completed": sum(e["kind"] == kind for e in done.values()),
                         "failed": sum(e["kind"] == kind for e in failed.values()),
                         "interrupted": sum(starts[f]["kind"] == kind for f in interrupted),
                         "completed_unpublished": sum(done[f]["kind"] == kind for f in abandoned),
                         "fit_seconds_completed": float(sum(e["seconds"] for e in done.values() if e["kind"] == kind))}
    return {"start_events": sum(e["event"] == "start" for e in events),
            "unique_fit_ids_started": len(starts), "completed": len(done), "failed": len(failed),
            "interrupted": len(interrupted), "completed_unpublished": len(abandoned), "published": len(published),
            "native_bag_instances_completed": int(sum(e.get("native_bags", 0) for e in done.values())),
            "by_kind": by_kind, "published_screen_fits": screen_fits,
            "attempt_dirs": {"cells": len(list((root / "cells").glob("r*/f*/*/attempt_*"))),
                             "cell_failures": len(list((root / "cells").glob("r*/f*/*/attempt_*/failure.json"))),
                             "screening": len(list((root / "screening").glob("*/attempt_*"))),
                             "screening_failures": len(list((root / "screening").glob("*/attempt_*/failure.json")))}}


def screening_summary(root: Path) -> pd.DataFrame:
    rows = []
    for mp in sorted((root / "screening").glob("*/manifest.json")):
        m = S.read(mp)
        z = np.load(mp.parent / "rankings.npz")
        rows.append({"context": mp.parent.name[:16], "repeat": m["identity"]["repeat"],
                     "candidate": json.dumps(m["identity"]["candidate"]), "n_rows": m["fits"][0]["n"],
                     "fits": len(m["fits"]), "seconds": m["seconds"],
                     "full_all_zero": bool(np.all(z["full_strength"] == 0)),
                     "full_zero_strengths": int((z["full_strength"] == 0).sum()),
                     "sub_all_zero": int(np.all(z["sub_strengths"] == 0, axis=1).sum()),
                     "measure_seconds": float(sum(f["measure_seconds"] for f in m["fits"]))})
    return pd.DataFrame(rows)



def profile_models(root: Path, ds, splits, settings, bridge: dict, warmup=5, measured=20) -> pd.DataFrame:

    targets = []
    for path, m, r in cell_results(root):
        targets.append((r["arm"], r["repeat"], r["fold"], path / m["attempt"], r["input"], r["calibrator"]))
    for c in bridge["cells"]:
        targets.append(("ADD_C", c["repeat"], c["fold"], REPO / c["cell_path"] / c["attempt"], "C", c["calibrator"]))
    rows = []
    load = os.getloadavg()
    for arm, repeat, fold, d, iid, calp in targets:
        op = outer_partition(splits, repeat, fold)
        fs = S.feature_set(ds, iid)
        model = joblib.load(d / "model.joblib")
        model_bytes = (d / "model.joblib").stat().st_size
        cal_bytes = len(json.dumps({k: calp[k] for k in ("a_", "b_")}).encode())
        for batch in (1, 128):
            ids = np.sort(op.eval)[:batch]
            X = S.matrix(ds, fs, ids)
            for path_name in ("raw_model", "model_plus_calibrator"):
                def call():
                    p = positive_proba(model, X)
                    return apply_sigmoid(calp, p)[0] if path_name == "model_plus_calibrator" else p
                for _ in range(warmup):
                    call()
                ts = []
                for _ in range(measured):
                    t0 = time.perf_counter_ns()
                    call()
                    ts.append((time.perf_counter_ns() - t0) / 1e3)
                ts = np.asarray(ts)
                rows.append({"arm": arm, "repeat": repeat, "fold": fold, "batch": batch, "path": path_name,
                             "membership_digest": array_digest(ids), "warmup_calls": warmup, "measured_calls": measured,
                             "median_us": float(np.median(ts)), "min_us": float(ts.min()), "max_us": float(ts.max()),
                             "iqr_us": float(np.percentile(ts, 75) - np.percentile(ts, 25)),
                             "model_bytes": model_bytes, "calibrator_bytes": cal_bytes})
    df = pd.DataFrame(rows)
    df.attrs["loadavg_start"] = load
    return df
