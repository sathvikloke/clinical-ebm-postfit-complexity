
from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecg_smart_reciprocal import data as sdata
from ecg_smart_reciprocal import metrics as smetrics
from ecg_smart_reciprocal import models as smodels
from ecg_smart_reciprocal.common import runtime_versions, thread_environment
from ecg_smart_reciprocal.features import reciprocal_terms, TERM_NAMES

from .common import (DERIVATION, OUT, REPO, SMART, SMART_CONFIG, AuditError, event, guard, log_access, now,
                     read_json, rel, sha256_file, write_csv_rows, write_json, write_text)
from .intake import ARMS_ALL, CAL_EDGES, D2_PAIRS, D3_ARMS, D4_ARMS, FOLDS, REPEATS

DIAG = OUT / "diagnostics"
PRIV = OUT / "private"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")



class Inputs:


    def __init__(self, spec: dict, binding: dict):
        self.spec, self.binding = spec, binding
        self.cfg = sdata.load_config(guard(SMART_CONFIG))
        log_access(DERIVATION, "derivation predictors (development)", sha256_file(DERIVATION))
        d = sdata.load_derivation(self.cfg)
        self.X, self.columns, self.row_index = d["X"], d["columns"], d["row_index"]
        self.y_source = d["y"].astype(np.int64)
        lab = self._parquet(SMART / "intake" / "private" / "derivation_labels.parquet", "development labels")
        self._unique(lab, "labels")
        lab = lab.sort_values("row_index")
        if not np.array_equal(lab["row_index"].to_numpy(), self.row_index):
            raise AuditError("label row_index set differs from derivation rows")
        if not np.array_equal(lab["y"].to_numpy().astype(np.int64), self.y_source):
            raise AuditError("label table disagrees with derivation outcome column")
        self.y = self.y_source
        self.groups = self._parquet(SMART / "intake" / "private" / "groups.parquet", "duplicate groups")
        self._unique(self.groups, "groups")
        self.groups = self.groups.sort_values("row_index").reset_index(drop=True)
        self.splits = self._parquet(SMART / "intake" / "private" / "splits.parquet", "outer splits")
        manifest = read_json(guard(SMART / "intake" / "feature_manifest.json"))
        self.full = list(manifest["full_predictors"])
        self.compact = list(manifest["compact_predictors"])
        if self.full != list(self.columns):
            raise AuditError("feature manifest order differs from loaded predictor order")
        self._oof = {}

    @staticmethod
    def _unique(frame, name):
        if frame["row_index"].duplicated().any():
            raise AuditError(f"{name}: duplicated row_index")

    @staticmethod
    def _parquet(path, purpose):
        p = guard(path)
        log_access(p, purpose, sha256_file(p))
        return pd.read_parquet(p)

    def oof(self, arm, repeat) -> pd.DataFrame:
        key = (arm, repeat)
        if key not in self._oof:
            rec = next(o for o in self.binding["oof"] if o["arm"] == arm and o["repeat"] == repeat)
            p = guard(REPO / rec["path"])
            digest = sha256_file(p)
            if digest != rec["sha256"]:
                raise AuditError(f"OOF digest mismatch {arm} r{repeat}")
            log_access(p, f"frozen OOF {arm} r{repeat}", digest)
            f = pd.read_parquet(p)
            self._unique(f, f"oof {arm} {repeat}")
            if set(f["row_index"]) != set(self.row_index.tolist()):
                raise AuditError(f"OOF {arm} r{repeat} row set mismatch")
            if (f["arm"] != arm).any() or (f["repeat"] != repeat).any():
                raise AuditError(f"OOF {arm} r{repeat} metadata mismatch")
            f = f.merge(pd.DataFrame({"row_index": self.row_index, "y": self.y}), on="row_index", how="inner",
                        validate="one_to_one")
            self._oof[key] = f.sort_values("row_index").reset_index(drop=True)
        return self._oof[key]

    def arm_cols(self, arm):
        return self.full if arm.startswith("F_") else self.compact

    def eval_rows(self, repeat, fold) -> np.ndarray:
        s = self.splits[(self.splits["repeat"] == repeat) & (self.splits["fold"] == fold)]
        return np.sort(s.loc[s["outer_role"] == "outer_eval", "row_index"].to_numpy())

    def train_rows(self, repeat, fold) -> np.ndarray:
        s = self.splits[(self.splits["repeat"] == repeat) & (self.splits["fold"] == fold)]
        return np.sort(s.loc[s["outer_role"] == "train", "row_index"].to_numpy())

    def model_record(self, arm, repeat, fold):
        return next(m for m in self.binding["models"]
                    if m["arm"] == arm and m["repeat"] == repeat and m["fold"] == fold)

    def load_model(self, arm, repeat, fold):
        rec = self.model_record(arm, repeat, fold)
        p = guard(REPO / rec["dir"] / "model.joblib")
        digest = sha256_file(p)
        if digest != rec["model_sha256"]:
            raise AuditError(f"model digest mismatch {arm} r{repeat} f{fold}")
        log_access(p, f"saved outer model {arm} r{repeat} f{fold}", digest)
        return joblib.load(p), digest


def metric_row(y, p) -> dict:
    m = smetrics.metric_values(np.asarray(y), np.asarray(p))
    return {k: float(m[k]) for k in METRICS} | {"bce_clipped": int(m["bce_clipped"])}


def column_indices(full: list, cols: list) -> list:

    if len(set(cols)) != len(cols):
        raise AuditError("duplicated column names in arm input list")
    missing = [c for c in cols if c not in full]
    if missing:
        raise AuditError(f"arm columns absent from predictor table: {missing}")
    return [full.index(c) for c in cols]


def stratum_metrics(ys, ps, fs, min_pos=20, min_neg=20) -> dict:

    ys, ps, fs = np.asarray(ys), np.asarray(ps), np.asarray(fs)
    npos, nneg = int(ys.sum()), int((1 - ys).sum())
    row = {}
    if npos < min_pos or nneg < min_neg:
        for m in METRICS:
            row[f"fold_mean_{m}"] = "INSUFFICIENT_SUPPORT"
            row[f"pooled_{m}"] = "INSUFFICIENT_SUPPORT"
        row["fold_mean_status"] = "INSUFFICIENT_SUPPORT"
        return row
    pooled_s = metric_row(ys, ps)
    folds = sorted(set(fs.tolist()))
    fold_ok = all(0 < ys[fs == k].sum() < (fs == k).sum() for k in folds)
    fm = [metric_row(ys[fs == k], ps[fs == k]) for k in folds] if fold_ok else None
    for m in METRICS:
        row[f"fold_mean_{m}"] = float(np.mean([x[m] for x in fm])) if fm else "FOLD_SINGLE_CLASS"
        row[f"pooled_{m}"] = pooled_s[m]
    row["fold_mean_status"] = "COMPUTED" if fm else "FOLD_SINGLE_CLASS"
    return row



def d1(inp: Inputs, semantics: dict | None = None) -> dict:
    spec = inp.spec["D1"]
    X, y, n = inp.X, inp.y, len(inp.y)
    groups = inp.groups
    exp = spec["expected"]
    recon = {"rows": n, "events": int(y.sum()), "groups": int(groups["group"].nunique())}
    blocks = inp.spec["feature_groups"]["membership"]["full"]
    block_of = {c: b for b, cs in blocks.items() for c in cs}
    caps = spec["clip_caps"]
    semantics = semantics or {}
    feat_rows = []
    for j, c in enumerate(inp.full):
        x = X[:, j]
        obs = x[~np.isnan(x)]
        cap = next((caps[p] for p in ("st80_", "tamp_") if c.startswith(p)), None)
        q = np.quantile(obs, [0, .25, .5, .75, 1]) if obs.size else [np.nan] * 5
        sem = semantics.get(c, {})
        feat_rows.append({
            "feature": c, "position_in_release": j, "full_member": True, "compact_member": c in inp.compact,
            "d3_block": block_of[c], "source_meaning": sem.get("meaning", "UNVERIFIED"),
            "meaning_source_pointer": sem.get("pointer", ""), "unit_status": sem.get("unit_status", (
                "released signed amplitude units; absolute physical conversion unverified"
                if c.startswith(("st80_", "tamp_", "ramp_")) else "UNVERIFIED")),
            "denominator_rows": n, "nonmissing": int(obs.size), "missing": int(n - obs.size),
            "missing_fraction": float((n - obs.size) / n), "distinct_observed": int(np.unique(obs).size),
            "min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]), "max": float(q[4]),
            "cap_low": None if cap is None else cap[0], "cap_high": None if cap is None else cap[1],
            "n_at_cap_low": None if cap is None else int((obs == cap[0]).sum()),
            "n_at_cap_high": None if cap is None else int((obs == cap[1]).sum()),
            "cap_status": caps["cap_status"] if cap is not None else caps["other_columns"]})
    write_csv_rows(DIAG / "D1_feature_support.csv", feat_rows, list(feat_rows[0]))

    miss_rows, pattern_tables = [], {}
    for input_name, cols in (("full_74", inp.full), ("compact_25", inp.compact)):
        idx = [inp.full.index(c) for c in cols]
        M = np.isnan(X[:, idx])
        k = M.sum(axis=1)
        bins = {"0": k == 0, "1": k == 1, "2-4": (k >= 2) & (k <= 4), ">=5": k >= 5}
        for b, mask in bins.items():
            miss_rows.append({"input": input_name, "n_columns": len(cols), "row_type": "missing_count_bin",
                              "key": b, "rows": int(mask.sum()), "positives": int(y[mask].sum()),
                              "negatives": int((1 - y[mask]).sum()), "denominator_rows": n, "rank": None,
                              "pattern_missing_columns": None})
        pats = ["".join("1" if v else "0" for v in row) for row in M]
        pt = pd.DataFrame({"pattern": pats, "y": y}).groupby("pattern").agg(rows=("y", "size"),
                                                                              positives=("y", "sum")).reset_index()
        pt = pt.sort_values(["rows", "pattern"], ascending=[False, True]).reset_index(drop=True)
        pt["negatives"] = pt["rows"] - pt["positives"]
        pt["missing_columns"] = [";".join(c for c, v in zip(cols, p) if v == "1") for p in pt["pattern"]]
        pattern_tables[input_name] = pt
        top = pt.head(spec["top_patterns"])
        for r, row in top.iterrows():
            miss_rows.append({"input": input_name, "n_columns": len(cols), "row_type": "top_pattern",
                              "key": f"pattern_rank_{r + 1}", "rows": int(row["rows"]),
                              "positives": int(row["positives"]), "negatives": int(row["negatives"]),
                              "denominator_rows": n, "rank": r + 1,
                              "pattern_missing_columns": row["missing_columns"] or "(none missing)"})
        miss_rows.append({"input": input_name, "n_columns": len(cols), "row_type": "top_pattern_coverage",
                          "key": f"top_{len(top)}_of_{len(pt)}_patterns", "rows": int(top["rows"].sum()),
                          "positives": int(top["positives"].sum()), "negatives": int(top["negatives"].sum()),
                          "denominator_rows": n, "rank": None, "pattern_missing_columns": None})
        PRIV.mkdir(parents=True, exist_ok=True)
        pt.to_csv(PRIV / f"D1_all_missingness_patterns_{input_name}.csv", index=False)
    write_csv_rows(DIAG / "D1_missingness_support.csv", miss_rows, list(miss_rows[0]))


    sizes = groups.groupby("group")["row_index"].size()
    dup_groups = sizes[sizes > 1]
    crossing = []
    for r in REPEATS:
        for f in FOLDS:
            ev = set(inp.eval_rows(r, f).tolist())
            tr = set(inp.train_rows(r, f).tolist())
            g_ev = set(groups.loc[groups["row_index"].isin(ev), "group"])
            g_tr = set(groups.loc[groups["row_index"].isin(tr), "group"])
            crossing.append({"repeat": r, "fold": f, "eval_rows": len(ev), "train_rows": len(tr),
                             "rows_partitioned": len(ev) + len(tr) == n and not (ev & tr),
                             "groups_crossing_boundary": len(g_ev & g_tr)})
    dup_rows = groups.loc[groups["group"].isin(dup_groups.index), "row_index"].to_numpy()
    kfull = np.isnan(X).sum(axis=1)
    kcomp = np.isnan(X[:, [inp.full.index(c) for c in inp.compact]]).sum(axis=1)
    dup = {
        "population": "all 4,026 derivation rows; groups = exact canonical 74-predictor vector hashes",
        "reconciliation": {"observed": recon, "expected": exp, "match": recon == exp},
        "group_size_distribution": {str(int(s)): int((sizes == s).sum()) for s in sorted(sizes.unique())},
        "duplicate_groups": int(len(dup_groups)), "rows_in_duplicate_groups": int(dup_rows.size),
        "events_in_duplicate_groups": int(y[dup_rows].sum()),
        "duplicate_rows_missing_counts": {"full_74": sorted(int(v) for v in kfull[dup_rows]),
                                          "compact_25": sorted(int(v) for v in kcomp[dup_rows])},
        "duplicate_missing_pattern_distinct_full": int(len({tuple(np.isnan(X[i])) for i in dup_rows})),
        "cohort_missing_count_median_full": float(np.median(kfull)),
        "split_boundary_check": crossing,
        "all_folds_group_isolated": all(c["groups_crossing_boundary"] == 0 and c["rows_partitioned"] for c in crossing),
        "reused_evidence": {"path": "artifacts/smart_reciprocal/v1/intake/split_summary.json",
                            "sha256": sha256_file(guard(SMART / "intake" / "split_summary.json")),
                            "note": "prior per-cell group_overlap=0 receipts; recomputed here from splits.parquet"},
        "identity_limit": ("rows are source-reported patients; no patient or site identifier exists in the release, "
                           "so patient independence beyond exact-vector grouping cannot be verified"),
        "missingness_note": "missingness is a property of this release, not evidence of a prospective acquisition process",
    }
    write_json(DIAG / "D1_duplicate_support.json", dup)
    event("D1_complete", features=len(feat_rows), recon_match=recon == exp)
    return {"features": len(feat_rows), "compact": int(sum(r["compact_member"] for r in feat_rows)),
            "reconciliation_match": recon == exp, "group_isolated": dup["all_folds_group_isolated"]}



def bin_index(p: np.ndarray, edges=CAL_EDGES) -> np.ndarray:

    p = np.asarray(p, dtype=np.float64)
    if np.any((p < edges[0]) | (p > edges[-1])) or np.any(np.isnan(p)):
        raise AuditError("probability outside [0, 1]")
    idx = np.searchsorted(np.asarray(edges), p, side="right") - 1
    return np.minimum(idx, len(edges) - 2)


def calibration_bins(y, p, edges=CAL_EDGES) -> list:
    b = bin_index(p, edges)
    out = []
    for k in range(len(edges) - 1):
        m = b == k
        c = int(m.sum())
        if c:
            mp, of = float(p[m].mean()), float(y[m].mean())
            out.append({"bin": k, "lower": edges[k], "upper": edges[k + 1], "count": c, "events": int(y[m].sum()),
                        "mean_predicted": mp, "observed_fraction": of, "abs_difference": abs(mp - of)})
        else:
            out.append({"bin": k, "lower": edges[k], "upper": edges[k + 1], "count": 0, "events": 0,
                        "mean_predicted": None, "observed_fraction": None, "abs_difference": None})
    return out


def weighted_abs_calibration(bins: list) -> float:
    n = sum(b["count"] for b in bins)
    return float(sum(b["count"] * b["abs_difference"] for b in bins if b["count"]) / n)


def strata_masks(inp: Inputs) -> dict:
    age = inp.X[:, inp.full.index("Age")]
    any_c = np.isnan(inp.X[:, [inp.full.index(c) for c in inp.compact]]).any(axis=1)
    any_f = np.isnan(inp.X).any(axis=1)
    return {"age": {"age_lt_65": (~np.isnan(age)) & (age < 65), "age_ge_65": (~np.isnan(age)) & (age >= 65),
                    "age_missing": np.isnan(age)},
            "compact_missing": {"compact_complete": ~any_c, "compact_any_missing": any_c},
            "full_missing": {"full_complete": ~any_f, "full_any_missing": any_f}}


def d2(inp: Inputs) -> dict:
    spec = inp.spec["D2"]
    bins_rows, pq_rows, sup_rows, met_rows, ov_rows = [], [], [], [], []
    masks = strata_masks(inp)
    for arm in ARMS_ALL:
        for r in REPEATS:
            f = inp.oof(arm, r)
            y, p = f["y"].to_numpy(), f["probability"].to_numpy()
            bins = calibration_bins(y, p)
            for b in bins:
                bins_rows.append({"arm": arm, "repeat": r, "population": "pooled OOF rows within repeat (n=4026)",
                                  **b})
            pooled = metric_row(y, p)
            folds = [metric_row(f.loc[f["fold"] == k, "y"], f.loc[f["fold"] == k, "probability"]) for k in FOLDS]
            pq_rows.append({"arm": arm, "repeat": r, "n": len(y), "events": int(y.sum()),
                            "weighted_abs_calibration_discrepancy": weighted_abs_calibration(bins),
                            "nonempty_bins": sum(b["count"] > 0 for b in bins),
                            "pooled_bce": pooled["bce"], "pooled_brier": pooled["brier"],
                            "pooled_bce_clipped": pooled["bce_clipped"],
                            "fold_mean_bce": float(np.mean([x["bce"] for x in folds])),
                            "fold_mean_brier": float(np.mean([x["brier"] for x in folds])),
                            "fold_bce_clipped_total": int(sum(x["bce_clipped"] for x in folds)),
                            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean())})
            for fam, strata in masks.items():
                for sname, mask in strata.items():
                    sel = mask[f["row_index"].to_numpy()]
                    ys, ps, fs = y[sel], p[sel], f["fold"].to_numpy()[sel]
                    npos, nneg = int(ys.sum()), int((1 - ys).sum())
                    ok = npos >= spec["stratum_min_support"]["positives"] and nneg >= spec["stratum_min_support"]["negatives"]
                    if arm == ARMS_ALL[0]:
                        sup_rows.append({"family": fam, "stratum": sname, "repeat": r, "rows": int(sel.sum()),
                                         "positives": npos, "negatives": nneg,
                                         "fold_positives": [int(ys[fs == k].sum()) for k in FOLDS],
                                         "fold_negatives": [int((1 - ys[fs == k]).sum()) for k in FOLDS],
                                         "support_status": "SUPPORTED" if ok else "INSUFFICIENT_SUPPORT"})
                    row = {"arm": arm, "family": fam, "stratum": sname, "repeat": r, "rows": int(sel.sum()),
                           "positives": npos, "negatives": nneg}
                    row.update(stratum_metrics(ys, ps, fs, spec["stratum_min_support"]["positives"],
                                               spec["stratum_min_support"]["negatives"]))
                    met_rows.append(row)
    for a, b in D2_PAIRS:
        for r in REPEATS:
            fa, fb = inp.oof(a, r), inp.oof(b, r)
            if not np.array_equal(fa["row_index"], fb["row_index"]):
                raise AuditError("pair row alignment failed")
            y = fa["y"].to_numpy()
            pa, pb = fa["policy_positive"].to_numpy(bool), fb["policy_positive"].to_numpy(bool)
            pos, neg = y == 1, y == 0
            ma, mb = pos & ~pa, pos & ~pb
            fa_, fb_ = neg & pa, neg & pb
            base = {"first": a, "second": b, "repeat": r, "positives": int(pos.sum()), "negatives": int(neg.sum()),
                    "first_sensitivity": float((pos & pa).sum() / pos.sum()),
                    "second_sensitivity": float((pos & pb).sum() / pos.sum()),
                    "first_specificity": float((neg & ~pa).sum() / neg.sum()),
                    "second_specificity": float((neg & ~pb).sum() / neg.sum()),
                    "first_flagged": int(pa.sum()), "second_flagged": int(pb.sum())}
            for kind, e1, e2, denom in (("missed_positive", ma, mb, pos), ("false_positive", fa_, fb_, neg)):
                union = int((e1 | e2).sum())
                ov_rows.append({**base, "error_type": kind, "denominator": int(denom.sum()),
                                "both": int((e1 & e2).sum()), "only_first": int((e1 & ~e2).sum()),
                                "only_second": int((~e1 & e2).sum()), "neither": int((denom & ~e1 & ~e2).sum()),
                                "union": union, "jaccard": (float((e1 & e2).sum() / union) if union else None)})
    write_csv_rows(DIAG / "D2_calibration_bins.csv", bins_rows, list(bins_rows[0]))
    write_csv_rows(DIAG / "D2_probability_quality.csv", pq_rows, list(pq_rows[0]))
    write_csv_rows(DIAG / "D2_stratum_support.csv", sup_rows, list(sup_rows[0]))
    write_csv_rows(DIAG / "D2_stratum_metrics.csv", met_rows, list(met_rows[0]))
    write_csv_rows(DIAG / "D2_error_overlap.csv", ov_rows, list(ov_rows[0]))
    event("D2_complete", bins=len(bins_rows), strata_rows=len(met_rows), overlap_rows=len(ov_rows))
    return {"bins": len(bins_rows), "probability_quality": len(pq_rows), "stratum_support": len(sup_rows),
            "stratum_metrics": len(met_rows), "overlap": len(ov_rows)}



def donor_assignment(group_ids: np.ndarray, group_sizes: np.ndarray, seed_parts: list) -> dict:

    rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
    order = np.argsort(group_ids, kind="stable")
    gids, gsz = group_ids[order], group_sizes[order]
    mapping, eligible, changed, singleton_strata = {}, 0, 0, []
    for s in sorted(set(gsz.tolist())):
        members = gids[gsz == s]
        perm = rng.permutation(members.size)
        for i, g in enumerate(members):
            mapping[int(g)] = int(members[perm[i]])
        if members.size >= 2:
            eligible += int(members.size)
        else:
            singleton_strata.append(int(s))
        changed += int((perm != np.arange(members.size)).sum())
    return {"map": mapping, "eligible_groups": eligible, "changed_groups": changed,
            "unchanged_assignments": int(len(mapping) - changed), "singleton_size_strata": singleton_strata}


def permute_block(Xe: np.ndarray, rows: np.ndarray, groups_of_row: np.ndarray, block_cols: list, mapping: dict):

    Xp = Xe.copy()
    first = {}
    for i, g in enumerate(groups_of_row):
        if g not in first or rows[i] < rows[first[g]]:
            first[g] = i
    changed_rows = 0
    for i, g in enumerate(groups_of_row):
        donor = mapping[int(g)]
        src = first[donor]
        if donor != g:
            Xp[i, block_cols] = Xe[src, block_cols]
            changed_rows += 1
    return Xp, changed_rows


def d3(inp: Inputs, profile_only: bool = False) -> dict:
    spec = inp.spec["D3"]
    fg = inp.spec["feature_groups"]
    order = fg["order"]
    call_rows, pert_rows = [], []
    gmap = {"order": order, "blocks": {}, "manifest_digest": inp.spec["feature_manifest_digest"]}
    for input_name in ("full", "compact"):
        gmap["blocks"][input_name] = {b: fg["membership"][input_name][b] for b in order}
    gmap["sizes"] = fg["sizes"]
    gmap["sizes_match_master"] = fg["sizes_match_master"]
    gmap["semantic_note"] = ("remaining_released_features is a heterogeneous remainder, not one physiological "
                             "mechanism; member semantics are in D1_feature_support.csv (source_meaning)")
    write_json(DIAG / "D3_group_map.json", gmap)
    grp = inp.groups.set_index("row_index")
    calls = {"baseline": 0, "perturbed": 0}
    hashes_before, hashes_after, profile = {}, {}, {}
    priv_dir = PRIV / "D3_perturbed_probabilities"
    priv_dir.mkdir(parents=True, exist_ok=True)
    for r in REPEATS:
        for k in FOLDS:
            rows = inp.eval_rows(r, k)
            for arm in D3_ARMS:
                t0 = time.perf_counter()
                f = inp.oof(arm, r)
                fe = f[f["fold"] == k]
                if not np.array_equal(np.sort(fe["row_index"].to_numpy()), rows):
                    raise AuditError(f"OOF fold rows differ from split eval rows {arm} r{r} f{k}")
                rec = inp.model_record(arm, r, k)
                if (fe["model_sha256"] != rec["model_sha256"]).any():
                    raise AuditError(f"OOF model digest differs from receipt {arm} r{r} f{k}")
                model, digest = inp.load_model(arm, r, k)
                state_before = joblib.hash(model)
                hashes_before[f"{arm}|{r}|{k}"] = digest
                erows = fe["row_index"].to_numpy()
                cols = inp.arm_cols(arm)
                cidx = column_indices(inp.full, cols)
                Xe = inp.X[erows][:, cidx]
                y = fe["y"].to_numpy()
                p_frozen = fe["probability"].to_numpy()
                p0 = smodels.predict_positive(model, Xe)
                calls["baseline"] += 1
                maxdiff = float(np.max(np.abs(p0 - p_frozen)))
                ok = maxdiff <= spec["baseline_tolerance"]
                base_m = metric_row(y, p_frozen)
                call_rows.append({"arm": arm, "repeat": r, "fold": k, "call": "baseline", "block": None,
                                  "permutation": None, "rows": len(erows), "max_abs_diff_vs_frozen": maxdiff,
                                  "status": "REPRODUCED" if ok else "TECHNICAL_BLOCK_MISMATCH",
                                  "model_sha256": digest, "seconds": time.perf_counter() - t0})
                if not ok:
                    for bi, b in enumerate(order):
                        call_rows.append({"arm": arm, "repeat": r, "fold": k, "call": "perturbed", "block": b,
                                          "permutation": None, "rows": len(erows), "max_abs_diff_vs_frozen": None,
                                          "status": "TECHNICAL_BLOCK_BASELINE_MISMATCH", "model_sha256": digest,
                                          "seconds": None})
                    continue
                g_of_row = grp.loc[erows, "group"].to_numpy()
                gsz_of_row = grp.loc[erows, "group_size"].to_numpy()
                ug, ui = np.unique(g_of_row, return_index=True)
                for bi, b in enumerate(order):
                    bcols = fg["membership"]["full" if arm.startswith("F_") else "compact"][b]
                    if not bcols:
                        for pi in spec["permutations"]:
                            call_rows.append({"arm": arm, "repeat": r, "fold": k, "call": "perturbed", "block": b,
                                              "permutation": pi, "rows": len(erows), "max_abs_diff_vs_frozen": None,
                                              "status": "NOT_APPLICABLE_NO_INPUTS", "model_sha256": digest,
                                              "seconds": None})
                            pert_rows.append({"arm": arm, "repeat": r, "fold": k, "block": b, "block_index": bi,
                                              "permutation": pi, "status": "NOT_APPLICABLE_NO_INPUTS"})
                        continue
                    local = [cols.index(c) for c in bcols]
                    for pi in spec["permutations"]:
                        t1 = time.perf_counter()
                        seed = [20261126, r, k, bi, pi]
                        da = donor_assignment(ug, gsz_of_row[ui], seed)
                        Xp, changed_rows = permute_block(Xe, erows, g_of_row, local, da["map"])
                        pp = smodels.predict_positive(model, Xp)
                        calls["perturbed"] += 1
                        pm = metric_row(y, pp)
                        np.save(priv_dir / f"{arm}_r{r}_f{k}_b{bi}_p{pi}.npy", pp)
                        call_rows.append({"arm": arm, "repeat": r, "fold": k, "call": "perturbed", "block": b,
                                          "permutation": pi, "rows": len(erows), "max_abs_diff_vs_frozen": None,
                                          "status": "COMPLETE", "model_sha256": digest,
                                          "seconds": time.perf_counter() - t1})
                        pert_rows.append({"arm": arm, "repeat": r, "fold": k, "block": b, "block_index": bi,
                                          "permutation": pi, "status": "COMPLETE", "seed": seed,
                                          "n_block_columns": len(local), "eval_rows": len(erows),
                                          "eligible_groups": da["eligible_groups"],
                                          "changed_groups": da["changed_groups"], "changed_rows": changed_rows,
                                          "unchanged_assignments": da["unchanged_assignments"],
                                          "singleton_size_strata": da["singleton_size_strata"],
                                          **{f"original_{m}": base_m[m] for m in METRICS},
                                          **{f"perturbed_{m}": pm[m] for m in METRICS},
                                          **{f"diff_{m}": pm[m] - base_m[m] for m in METRICS},
                                          "perturbed_bce_clipped": pm["bce_clipped"]})
                if joblib.hash(model) != state_before:
                    raise AuditError(f"fitted object mutated during perturbation {arm} r{r} f{k}")
                hashes_after[f"{arm}|{r}|{k}"] = sha256_file(REPO / rec["dir"] / "model.joblib")
                if profile_only:
                    profile = {"arm": arm, "repeat": r, "fold": k, "seconds": time.perf_counter() - t0,
                               "calls": dict(calls)}
                    write_json(DIAG / "D3_profile.json", profile)
                    return profile
    write_csv_rows(DIAG / "D3_call_inventory.csv", call_rows, list(call_rows[0]))
    cols_fold = sorted({c for row in pert_rows for c in row}, key=lambda c: list(pert_rows[0]).index(c)
                       if c in pert_rows[0] else 999)
    complete = [p for p in pert_rows if p["status"] == "COMPLETE"]
    allcols = list(complete[0])
    write_csv_rows(DIAG / "D3_fold_perturbations.csv", pert_rows, allcols)
    df = pd.DataFrame(complete)
    fold_mean = df.groupby(["arm", "block", "block_index", "repeat", "fold"])[[f"diff_{m}" for m in METRICS]].mean()
    rep = fold_mean.groupby(["arm", "block", "block_index", "repeat"]).mean().reset_index()
    rep_rows = rep.to_dict("records")
    na = [{"arm": a, "block": b, "block_index": order.index(b), "repeat": r, "status": "NOT_APPLICABLE_NO_INPUTS"}
          for a in D3_ARMS for b in order for r in REPEATS
          if not fg["membership"]["full" if a.startswith("F_") else "compact"][b]]
    for x in rep_rows:
        x["status"] = "COMPLETE"
        x["aggregation"] = "mean over 3 permutations within fold, then mean of 5 folds"
    write_csv_rows(DIAG / "D3_repeat_effects.csv", rep_rows + na,
                   ["arm", "block", "block_index", "repeat", "status", "aggregation"] + [f"diff_{m}" for m in METRICS])
    ov = rep.groupby(["arm", "block", "block_index"])[[f"diff_{m}" for m in METRICS]].agg(["mean", "min", "max"])
    ov_rows = []
    for (a, b, bi), row in ov.iterrows():
        d = {"arm": a, "block": b, "block_index": bi, "status": "COMPLETE",
             "aggregation": "mean of 3 repeat means; min/max across repeat means (descriptive range)"}
        for m in METRICS:
            d[f"diff_{m}_mean"] = float(row[(f"diff_{m}", "mean")])
            d[f"diff_{m}_repeat_min"] = float(row[(f"diff_{m}", "min")])
            d[f"diff_{m}_repeat_max"] = float(row[(f"diff_{m}", "max")])
        ov_rows.append(d)
    for x in na:
        if x["repeat"] == REPEATS[0]:
            ov_rows.append({"arm": x["arm"], "block": x["block"], "block_index": x["block_index"],
                            "status": "NOT_APPLICABLE_NO_INPUTS", "aggregation": ""})
    ov_cols = ["arm", "block", "block_index", "status", "aggregation"] + [
        f"diff_{m}_{s}" for m in METRICS for s in ("mean", "repeat_min", "repeat_max")]
    ov_rows.sort(key=lambda d: (D3_ARMS.index(d["arm"]), d["block_index"]))
    write_csv_rows(DIAG / "D3_overall_effects.csv", ov_rows, ov_cols)
    mutation = {"models": len(hashes_before),
                "file_hash_unchanged": all(hashes_before[k] == hashes_after.get(k) for k in hashes_before),
                "in_memory_joblib_hash_unchanged": True, "calls": calls,
                "expected_calls": {"baseline": spec["calls"]["baseline"],
                                   "perturbed": spec["calls"]["perturbed_applicable"]}}
    write_json(DIAG / "D3_mutation_check.json", mutation)
    event("D3_complete", **calls)
    return mutation



def d4(inp: Inputs, block_label: str = "primary") -> dict:
    spec = inp.spec["D4"]
    samples, summary, stability = [], [], []
    env = {"utc_start": now(), "thread_environment": thread_environment(), "runtime": runtime_versions(),
           "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(), "loadavg_start": os.getloadavg(), "block_label": block_label,
           "measure": spec["measure"], "clock": "time.perf_counter_ns",
           "excluded_from_timing": ["model loading", "CSV/parquet reading", "column selection", "array construction",
                                    "batch allocation", "ECG acquisition", "waveform-to-feature extraction"],
           "contention_note": ("literature readers (network-bound subagents) may run concurrently; no other local "
                               "model-inference diagnostic runs during this benchmark"), "per_block_load": []}
    for ri, r in enumerate(REPEATS):
        rows = inp.eval_rows(r, spec["fold"])[:128]
        order = list(D4_ARMS[ri % len(D4_ARMS):] + D4_ARMS[:ri % len(D4_ARMS)])
        for arm in order:
            model, digest = inp.load_model(arm, r, spec["fold"])
            rec = inp.model_record(arm, r, spec["fold"])
            cidx = column_indices(inp.full, inp.arm_cols(arm))
            for bs in spec["batch_sizes"]:
                Xb = np.ascontiguousarray(inp.X[rows[:bs]][:, cidx])
                ref = smodels.predict_positive(model, Xb)
                load0 = os.getloadavg()
                for _ in range(spec["warmup"]):
                    model.predict_proba(Xb)
                times = []
                for t in range(spec["timed"]):
                    a = time.perf_counter_ns()
                    model.predict_proba(Xb)
                    times.append(time.perf_counter_ns() - a)
                after = smodels.predict_positive(model, Xb)
                env["per_block_load"].append({"repeat": r, "arm": arm, "batch": bs, "loadavg_before": load0,
                                              "loadavg_after": os.getloadavg()})
                stability.append({"repeat": r, "arm": arm, "batch": bs, "finite": bool(np.isfinite(ref).all()),
                                  "stable": bool(np.array_equal(ref, after))})
                for t, ns in enumerate(times):
                    samples.append({"block_label": block_label, "repeat": r, "fold": spec["fold"], "arm": arm,
                                    "batch_size": bs, "rotation_position": order.index(arm), "sample": t,
                                    "latency_ns": ns, "latency_per_row_ns": ns / bs})
                arr = np.asarray(times, dtype=np.float64)
                summary.append({"block_label": block_label, "repeat": r, "arm": arm, "batch_size": bs,
                                "timed_calls": len(times), "warmup_calls": spec["warmup"],
                                "median_ns": float(np.median(arr)), "p05_ns": float(np.percentile(arr, 5)),
                                "p95_ns": float(np.percentile(arr, 95)), "min_ns": float(arr.min()),
                                "max_ns": float(arr.max()), "mean_ns": float(arr.mean()),
                                "median_per_row_ns": float(np.median(arr) / bs),
                                "serialized_model_bytes": int(Path(REPO / rec["dir"] / "model.joblib").stat().st_size),
                                "recorded_training_wall_s": rec["resources"].get("wall_s"),
                                "recorded_training_cpu_s": rec["resources"].get("cpu_s"),
                                "model_sha256": digest})
    env["utc_end"] = now()
    env["loadavg_end"] = os.getloadavg()
    env["stability"] = stability
    env["percentile_method"] = "numpy.percentile default (linear interpolation); 30 samples, descriptive only"
    sfx = "" if block_label == "primary" else f"_{block_label}"
    write_csv_rows(DIAG / f"D4_timing_samples{sfx}.csv", samples, list(samples[0]))
    write_csv_rows(DIAG / f"D4_timing_summary{sfx}.csv", summary, list(summary[0]))
    write_json(DIAG / f"D4_environment{sfx}.json", env)
    event("D4_complete", timed=len(samples), block=block_label)
    return {"timed_calls": len(samples), "warmup_calls": len(summary) * spec["warmup"],
            "all_finite": all(s["finite"] for s in stability), "all_stable": all(s["stable"] for s in stability)}



def d5_inspect(inp: Inputs) -> dict:

    out = {"scope": ("predictor-only transforms of saved R_GAM/S_A_GAM/S_B_GAM models on their outer-evaluation "
                     "rows; no outcome used; no fitting"), "models": []}
    geo = {"R_GAM": "anatomical", "S_A_GAM": "sham_a", "S_B_GAM": "sham_b"}
    for arm in ("R_GAM", "S_A_GAM", "S_B_GAM"):
        for r in REPEATS:
            for k in FOLDS:
                model, digest = inp.load_model(arm, r, k)
                rows = inp.eval_rows(r, k)
                cidx = column_indices(inp.full, inp.compact)
                Xe = inp.X[rows][:, cidx]
                g = inp.cfg["features"]["geometries"][geo[arm]]
                raw = reciprocal_terms(Xe, inp.compact, (tuple(g[0]), tuple(g[1])))
                for cc in model.calibrated_classifiers_:
                    pre = cc.estimator.named_steps["features"]
                    clf = cc.estimator.steps[-1][1]
                    Z = pre.transform(Xe)
                    names = pre.feature_names()
                    coef = clf.coef_.ravel()
                    zt = pre.term_scaler_.transform(raw)
                    tpos = [names.index(t) for t in TERM_NAMES]
                    if not np.allclose(Z[:, tpos], zt, atol=0, rtol=0):
                        raise AuditError("term reconstruction mismatch")
                    contrib = Z * coef[None, :]
                    other = [i for i in range(Z.shape[1]) if i not in tpos]
                    rec = {"arm": arm, "repeat": r, "fold": k, "model_sha256": digest, "rows": int(len(rows)),
                           "terms": {}}
                    corr = np.corrcoef(raw.T) if raw.std(axis=0).min() > 0 else None
                    for i, t in enumerate(TERM_NAMES):
                        z = zt[:, i]
                        active = raw[:, i] != 0
                        rec["terms"][t] = {
                            "active_fraction": float(active.mean()),
                            "z_inactive_value": float(z[~active][0]) if (~active).any() else None,
                            "z_active_median": float(np.median(z[active])) if active.any() else None,
                            "z_active_p95": float(np.percentile(z[active], 95)) if active.any() else None,
                            "z_max": float(z.max()), "coef": float(coef[tpos[i]]),
                            "mean_abs_contribution_logit": float(np.abs(contrib[:, tpos[i]]).mean()),
                            "p95_abs_contribution_logit": float(np.percentile(np.abs(contrib[:, tpos[i]]), 95))}
                    rec["mean_abs_contribution_other_columns_logit"] = float(np.abs(contrib[:, other]).mean())
                    rec["term_correlation_matrix"] = None if corr is None else corr.round(6).tolist()
                    out["models"].append(rec)
    df = pd.DataFrame([{"arm": m["arm"], "term": t, **v} for m in out["models"] for t, v in m["terms"].items()])
    summ = df.groupby(["arm", "term"]).agg(
        active_fraction_mean=("active_fraction", "mean"), coef_mean=("coef", "mean"),
        coef_min=("coef", "min"), coef_max=("coef", "max"),
        coef_sign_positive_models=("coef", lambda s: int((s > 0).sum())),
        z_inactive_mean=("z_inactive_value", "mean"), z_active_median_mean=("z_active_median", "mean"),
        z_max_mean=("z_max", "mean"), mean_abs_contribution_logit=("mean_abs_contribution_logit", "mean"),
        p95_abs_contribution_logit=("p95_abs_contribution_logit", "mean")).reset_index()
    out["summary"] = summ.to_dict("records")
    out["other_columns_mean_abs_contribution_logit"] = {
        a: float(np.mean([m["mean_abs_contribution_other_columns_logit"] for m in out["models"] if m["arm"] == a]))
        for a in ("R_GAM", "S_A_GAM", "S_B_GAM")}
    write_json(DIAG / "D5_term_inspection.json", out)
    event("D5_inspection_complete", models=len(out["models"]))
    return out
