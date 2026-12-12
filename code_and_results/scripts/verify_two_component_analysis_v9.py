from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FREEZE_SHA = "b4fb2775c7ba2048db115b66fb2df2e31cfb08c40feaef7bb117cbe6652330ef"
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
POLICIES = ("sensitivity", "specificity", "ppv", "npv", "flagged")
LATER_DRAWS = (17, 999, 9999)
TOL = 1e-10


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


class Review:
    def __init__(self, block):
        self.started = time.monotonic()
        self.block = block
        self.cfg = json.loads((ROOT / "configs/two_component_analysis_v9.json").read_text())
        self.out = ROOT / self.cfg["output_root"]
        self.dest = self.out / block
        self.record = {"block": block, "started_utc": utc(), "tolerance": TOL,
                       "script_sha256": digest(__file__), "checks": 0,
                       "max_absolute_error": {}, "table_rows": {},
                       "weighted_draw_indices_zero_based": list(LATER_DRAWS),
                       "production_code_imported": False, "fits": 0, "inference": 0}
        self.require(digest(self.out / "ANALYSIS_FREEZE.json") == FREEZE_SHA, "original freeze digest")
        self.freeze = json.loads((self.out / "ANALYSIS_FREEZE.json").read_text())
        self.require(self.cfg == self.freeze["config"], "config equality with freeze")
        self.require((self.dest / "OUTCOME_OPENING.json").is_file(), "outcome opening exists before raw reads")
        opening = json.loads((self.dest / "OUTCOME_OPENING.json").read_text())
        self.require(opening["analysis_freeze_sha256"] == FREEZE_SHA, "opening freeze linkage")
        self.require((self.dest / "execution_receipt.json").is_file(), "completed block receipt required")
        self.authenticated = {}
        self.code_hashes = {p: digest(ROOT / p) for p in self.freeze["code_sha256"]}
        self.require(self.code_hashes == self.freeze["code_sha256"], "analysis source unchanged")
        self.bc = self.cfg["blocks"][block]
        self.contexts = self.expected_contexts()

    def require(self, condition, label):
        self.record["checks"] += 1
        if not condition:
            raise AssertionError(label)

    def compare(self, actual, expected, label, category="numeric"):
        a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        self.require(a.shape == e.shape, label + ": shape")
        self.require(np.array_equal(np.isfinite(a), np.isfinite(e)), label + ": finite pattern")
        self.require(not np.isinf(a).any() and not np.isinf(e).any(), label + ": no infinity")
        mask = np.isfinite(e)
        error = float(np.max(np.abs(a[mask] - e[mask]))) if mask.any() else 0.
        self.record["max_absolute_error"][category] = max(error, self.record["max_absolute_error"].get(category, 0.))
        self.require(error <= TOL, label + f": abs error {error:g} exceeds {TOL:g}")

    def source(self, name):
        rel = str(Path(name).relative_to(ROOT)) if Path(name).is_absolute() else str(name)
        self.require(rel in self.freeze["sources"], "source missing from freeze: " + rel)
        if rel not in self.authenticated:
            self.authenticated[rel] = digest(ROOT / rel)
            self.require(self.authenticated[rel] == self.freeze["sources"][rel], "source SHA: " + rel)
        return ROOT / rel

    def js(self, name):
        return json.loads(self.source(name).read_text())

    def rows(self, name):
        with self.source(name).open(newline="") as f:
            return list(csv.DictReader(f))

    def frame(self, name):
        return pd.read_parquet(self.source(name))

    def expected_contexts(self):
        if self.block == "smart_transport":
            return {f"{self.block}/full/r{r}" for r in self.cfg["repeats"]}
        return {f"{self.block}/{family}/r{r}/f{f}" + (f"/h{h}" if h is not None else "")
                for family in self.bc["families"] for r in self.cfg["repeats"] for f in self.cfg["folds"]
                for h in ([0, 1] if family == "half" else [None])}

    @staticmethod
    def meta(context):
        p = context.split("/")
        return p[1], int(p[2][1:]), int(p[3][1:]) if len(p) > 3 else 0, int(p[4][1:]) if len(p) > 4 else None

    def mapped_sources(self):
        m = self.js(self.cfg["input_manifest"])
        refs, new = {}, {}
        def put(ctx, arm, path, sha, cutoff, profile="", is_new=False):
            key = ctx, arm
            self.require(key not in refs, "duplicate source identity: " + str(key))
            self.require(ctx in self.contexts, "source context membership")
            self.require(self.freeze["sources"].get(path) == sha, "reference SHA/freeze agreement")
            refs[key] = {"path": path, "cutoff": float(cutoff), "profile": profile, "new": is_new}
        for r in self.rows(m["new_predictions"]["references"]["path"]):
            if r["block"] == self.block:
                self.require(r["disposition"] == "ACCEPTED" and r["export_status"] == "EXPORTED", "new profile accepted/exported")
                put(r["context_id"], r["profile"], r["prediction_path"], r["prediction_sha256"], r["cutoff_repr"], is_new=True)
                new[r["context_id"], r["profile"]] = refs[r["context_id"], r["profile"]]
        aliases = [r for r in self.rows(m["aliases"]["references"]["path"]) if r["context_id"] in self.contexts]
        for r in aliases:
            ctx, arm = r["context_id"], r["arm"]
            if r["alias_kind"] == "HISTORICAL_REFERENCE":
                prefix = "A2_" if r["source_experiment"] == "v8_diabetes_a2" else "HIST_"
                put(ctx, prefix + arm, r["historical_prediction_path"], r["historical_prediction_sha256"], r["historical_cutoff"],
                    r["historical_profile_key"] if self.block == "smart_development" else "")
            else:
                self.require(r["alias_kind"] == "INHERITED_SELECTOR_CHOICE", "recognized alias type")
                n = new[ctx, r["v9_profile"]]
                self.require(n["path"] == r["v9_prediction_path"], "selector source path")
                self.require(self.freeze["sources"][n["path"]] == r["v9_prediction_sha256"], "selector source SHA")
                self.compare(float(r["historical_alpha"]), int(r["v9_profile"].split("_A")[1]) / 100., "inherited alpha")
                if r["source_experiment"] == "v8_diabetes_a2":
                    orig = [a for a in aliases if a["context_id"] == ctx and a["arm"] == arm and a["alias_kind"] == "INHERITED_SELECTOR_CHOICE"
                            and a["source_experiment"] != "v8_diabetes_a2" and a["v9_profile"].split("_")[0] == r["v9_profile"].split("_")[0]]
                    self.require(len(orig) == 1 and orig[0]["v9_profile"] == r["v9_profile"], "A2 inherited choices match original")
                else:
                    put(ctx, r["v9_profile"].split("_")[0] + "_" + arm, n["path"], r["v9_prediction_sha256"], n["cutoff"], is_new=True)
        if self.block == "smart_development":
            keys = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
            for ctx in sorted(self.contexts):
                d = "artifacts/smart_recipe_shrinkage/v6/private/contexts/" + ctx.split("/", 1)[1]
                receipt, scoring = self.js(d + "/evaluation_receipt.json"), self.js(d + "/scoring_freeze.json")
                for alpha, key in zip((0, 25, 50, 75, 100), keys):
                    put(ctx, f"HIST_A{alpha:03d}", d + "/profile_predictions.parquet", receipt["profile_predictions_sha256"], scoring["profiles"][key]["cutoff_repr"], key)
        else:
            paths = [("HIST_", f"artifacts/public_selection/v8/recovery_a1/lanes/{self.block}/exports/profile_references.csv")]
            if self.block == "diabetes":
                paths.append(("A2_", "artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2/exports/profile_references.csv"))
            for prefix, path in paths:
                for r in self.rows(path):
                    if r["profile_id"].startswith("alpha_"):
                        tag = round(float(r["profile_id"][6:].replace("p", ".")) * 100)
                        put(r["ctx"], f"{prefix}A{tag:03d}", r["path"], r["sha256"], r["cutoff_repr"])
        self.require(set(refs) == {(ctx, arm) for ctx in self.contexts for arm in self.bc["arms"]}, "entire source/cell registry")
        self.record["source_mapping_cells"] = len(refs)
        return refs, set(new)

    def join(self, frame, keys, column="row_key"):
        f = frame.copy()
        self.require(f[column].notna().all(), "nonnull join keys")
        f[column] = f[column].astype(str)
        self.require(not f[column].duplicated().any(), "unique source join keys")
        expected = pd.DataFrame({column: np.asarray(keys).astype(str), "_review_order": np.arange(len(keys))})
        self.require(not expected[column].duplicated().any(), "unique requested join keys")
        joined = expected.merge(f, how="outer", on=column, validate="one_to_one", indicator=True)
        self.require((joined["_merge"] == "both").all(), "exact key-universe equality")
        return joined.sort_values("_review_order").reset_index(drop=True)

    def outcomes(self):
        m = self.js("docs/results/public_selection_v8_recovery_a1/ANALYSIS_INPUTS.json")
        evaluation = {}
        if self.block == "smart_transport":
            meta = m[self.block]["outcome_source"]
            y = pd.read_csv(self.source(meta["path"]), usecols=[meta["target"]])[meta["target"]].to_numpy()
            old = self.js("artifacts/public_selection_analysis/v8/ANALYSIS_FREEZE.json")["config"]
            p = old["smart_groups"]
            groups = self.frame(p if isinstance(p, str) else p["path"])
            self.require(np.array_equal(groups.external_row, np.arange(len(y))), "transport group/CSV ordinal mapping")
            g = groups.vector_hash.to_numpy()
            keys = np.array([f"smart_external:{i}" for i in range(len(y))])
            evaluation = {ctx: np.arange(len(y)) for ctx in self.contexts}
        elif self.block == "smart_development":
            c = self.js("configs/smart_recipe_analysis_v6.json")
            group = self.frame(c["groups_path"]).sort_values("row_index")
            self.require(np.array_equal(group.row_index, np.arange(len(group))), "development group row universe")
            g, y = group.group.to_numpy(), np.full(len(group), -1, dtype=np.int8)
            keys = np.array([f"smart_derivation:{i}" for i in range(len(group))])
            splits = self.frame(c["splits_path"])
            for ctx in sorted(self.contexts):
                _, repeat, fold, _ = self.meta(ctx)
                split = splits.loc[(splits.repeat == repeat) & (splits.fold == fold)]
                rows = np.sort(split.loc[split.outer_role == "outer_eval", "row_index"].to_numpy(dtype=int))
                self.require(len(rows) == len(np.unique(rows)), "unique development eval membership")
                others = split.loc[split.outer_role != "outer_eval", "row_index"].to_numpy(dtype=int)
                self.require(not set(g[rows]) & set(g[others]), "development eval/training group disjointness")
                path = "artifacts/smart_recipe_shrinkage/v6/private/contexts/" + ctx.split("/", 1)[1] + "/eval_labels.parquet"
                aligned = self.join(self.frame(path), rows, "row_index")
                vals = aligned.label.to_numpy()
                self.require(((y[rows] == -1) | (y[rows] == vals)).all(), "cross-context development label consistency")
                y[rows], evaluation[ctx] = vals, rows
        else:
            info = m["public"][self.block]
            cohort = self.frame(info["cohort"]["path"])
            keys, g = cohort.row_key.astype(str).to_numpy(), cohort.group.to_numpy()
            labels = self.join(self.frame(info["labels"]["path"]), keys)
            y = labels.y.to_numpy()
            memberships = self.frame(info["memberships"]["path"])
            self.require(set(memberships.ctx) == self.contexts, "membership context coverage")
            for ctx in self.contexts:
                sub = memberships.loc[memberships.ctx == ctx]
                self.require(np.array_equal(np.sort(sub.row.to_numpy()), np.arange(len(keys))), "complete nonduplicated membership universe")
                rows = np.sort(sub.loc[sub.role == "eval", "row"].to_numpy(dtype=int))
                train = sub.loc[sub.role == "train", "row"].to_numpy(dtype=int)
                self.require(len(rows) > 0 and len(train) > 0 and not set(g[rows]) & set(g[train]), "public group split disjointness")
                evaluation[ctx] = rows
        self.require(len(keys) == len(set(keys)) and pd.notna(g).all(), "cohort/group key completeness")
        self.require(np.isin(y, (0, 1)).all(), "complete binary outcome universe")
        if self.block != "smart_transport":
            for repeat in self.cfg["repeats"]:
                folds = [evaluation[f"{self.block}/full/r{repeat}/f{f}"] for f in self.cfg["folds"]]
                self.require(np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(keys))), "outer folds partition cohort")
                for f, rows in enumerate(folds):
                    for h in (0, 1):
                        self.require(np.array_equal(rows, evaluation[f"{self.block}/half/r{repeat}/f{f}/h{h}"]), "half/full paired evaluation membership")
        self.record.update(cohort_rows=len(keys), groups=len(np.unique(g)), contexts=len(evaluation))
        return keys, y, g, evaluation

    def weights(self, groups):
        unique, inverse = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(self.cfg["bootstrap"]["seed"])
        h, retained = hashlib.sha256(), {}
        for i in range(self.cfg["bootstrap"]["draws"]):
            sampled = rng.integers(len(unique), size=len(unique))
            counts = np.zeros(len(unique), dtype="<i4")
            np.add.at(counts, sampled, 1)
            rows = counts[inverse]
            h.update(rows.tobytes(order="C"))
            if i in LATER_DRAWS:
                retained[i] = rows
        self.record["independent_weight_stream_sha256"] = h.hexdigest()
        return retained

    @staticmethod
    def direct(y, p, positive, weights=None):
        w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
        total = w.sum()
        both = (w[y == 1].sum() > 0) and (w[y == 0].sum() > 0)
        clipped = p.clip(1e-15, 1 - 1e-15)
        bce = np.where(y == 1, -np.log(clipped), -np.log1p(-clipped))
        if total:
            metric = np.array([roc_auc_score(y, p, sample_weight=w, max_fpr=.10) if both else np.nan,
                               average_precision_score(y, p, sample_weight=w) if both else np.nan,
                               roc_auc_score(y, p, sample_weight=w) if both else np.nan,
                               (w * bce).sum() / total, (w * (p-y)**2).sum() / total])
        else:
            metric = np.full(5, np.nan)
        tp, fp, tn, fn = [float(w[mask].sum()) for mask in (positive & (y == 1), positive & (y == 0), ~positive & (y == 0), ~positive & (y == 1))]
        numerators = (tp, tn, tp, tn, tp + fp)
        denominators = (tp + fn, tn + fp, tp + fp, tn + fn, total)
        policy = np.array([a/b if b else np.nan for a,b in zip(numerators,denominators)])
        return metric, policy, (tp, fp, tn, fn)

    def table(self, name, keys):
        frame = pd.read_csv(self.dest / "tables" / (name + ".csv"))
        self.record["table_rows"][name] = len(frame)
        self.require(not frame.duplicated(keys).any() if len(frame) else True, "unique table identities: " + name)
        return {tuple(row[k] for k in keys): row for row in frame.to_dict("records")}

    def cells(self, refs, new, cohort_keys, labels, evaluation, weights):
        metric_table = self.table("cell_metrics", ["context", "arm", "metric"])
        policy_table = self.table("cell_policy", ["context", "arm"])
        profile_table = self.table("profile_counts", ["context", "arm"])
        eta_table = self.table("eta_cell_sensitivity", ["context", "arm"])
        self.require(set(metric_table) == {(c,a,m) for c,a in refs for m in METRICS}, "cell metric coverage")
        self.require(set(policy_table) == set(profile_table) == set(refs), "cell policy/count coverage")
        self.require(set(eta_table) == new, "all eleven new-profile eta sensitivity coverage")
        primary_arms = {x[k] for x in self.bc["contrasts"] if x["primary"] for k in ("candidate", "comparator")}
        points, weighted, etas = {}, {}, {}
        grouped = defaultdict(list)
        for identity, ref in refs.items():
            grouped[ref["path"]].append((identity,ref))
        for path, records in sorted(grouped.items()):
            raw = self.frame(path)
            for (ctx, arm), ref in records:
                rows = evaluation[ctx]
                f = raw.loc[raw.profile_key == ref["profile"]] if ref["profile"] and "profile_key" in raw else raw
                if "row_key" not in f:
                    col, prefix = ("row_index", "smart_derivation") if "row_index" in f else ("external_row", "smart_external")
                    f = f.assign(row_key=[f"{prefix}:{i}" for i in f[col]])
                f = self.join(f, cohort_keys[rows])
                p, y = f["probability" if ref["new"] else "calibrated"].to_numpy(float), labels[rows]
                d = f.policy_positive.to_numpy()
                self.require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "valid source probabilities")
                self.require(d.dtype == bool and np.array_equal(d, p >= ref["cutoff"]), "frozen policy/cutoff equality")
                m, q, counts = self.direct(y,p,d)
                points[ctx,arm] = (m,q)
                self.compare([metric_table[ctx,arm,k]["point"] for k in METRICS],m,"raw cell metrics","cell_metrics")
                self.compare([policy_table[ctx,arm][k] for k in POLICIES],q,"raw cell policies","cell_policy")
                for table in (policy_table[ctx,arm], profile_table[ctx,arm], *[metric_table[ctx,arm,k] for k in METRICS]):
                    self.compare([table[k] for k in ("n","events","tp","fp","tn","fn")], [len(y),int(y.sum()),*counts],"cell counts","cell_counts")
                pr = profile_table[ctx,arm]
                self.compare([pr[k] for k in ("unique_probabilities","probability_zero","probability_one","below_bce_clip","above_bce_clip","flagged")],
                             [len(np.unique(p)),sum(p==0),sum(p==1),sum(p<1e-15),sum(p>1-1e-15),sum(d)],"profile counts","profile_counts")
                if (ctx,arm) in new:
                    eta = f.logit.to_numpy(float)
                    losses = np.logaddexp(0, np.where(y == 1, -eta, eta))
                    prob_loss = np.where(y == 1, -np.log(p.clip(1e-15,1-1e-15)), -np.log1p(-p.clip(1e-15,1-1e-15)))
                    delta = losses - prob_loss
                    expected = [losses.mean(), prob_loss.mean(), delta.mean(), abs(delta).max(), abs(delta).mean()]
                    self.compare([eta_table[ctx,arm][k] for k in ("eta_bce","historical_probability_bce","eta_minus_historical_bce","max_absolute_row_loss_difference","mean_absolute_row_loss_difference")],expected,"eta sensitivity","eta")
                    etas[ctx,arm] = np.array(expected[:2])
                if arm in primary_arms:
                    for idx,w in weights.items():
                        weighted[ctx,arm,idx] = self.direct(y,p,d,w[rows])[:2]
        self.record.update(raw_cells_checked=len(points), raw_metric_values_checked=len(points)*5,
                           raw_policy_values_checked=len(points)*5, eta_cells_checked=len(etas),
                           later_weighted_cells_checked=len(weighted), primary_arms_replayed=sorted(primary_arms))
        return points, weighted, etas

    def aggregate(self, values):
        grouped = defaultdict(lambda: defaultdict(list))
        for (ctx,arm), val in values.items():
            family,repeat,fold,half = self.meta(ctx)
            grouped[family,repeat,arm][fold].append(val)
        result = {}
        for key, folds in grouped.items():
            self.require(len(folds) == (1 if self.block == "smart_transport" else 5), "aggregate exact fold count")
            self.require(all(len(items) == (2 if key[0] == "half" else 1) for items in folds.values()), "aggregate exact half count")
            result[key] = np.stack([np.stack(folds[f]).mean(axis=0) for f in sorted(folds)]).mean(axis=0)
        return result

    def bands(self, row, point, draws, label, metric=None, interaction=False):
        finite = np.isfinite(draws)
        valid, n = int(finite.sum()), len(draws)
        available = np.isfinite(point) and valid >= self.cfg["bootstrap"]["minimum_valid_draws"]
        ci = np.percentile(draws[finite], [2.5,97.5], method="linear") if available else [np.nan,np.nan]
        self.compare([row["point"],row["ci_lower"],row["ci_upper"]],[point,*ci],label,"summary_bands")
        self.require((row["n_draws"],row["n_valid"],row["n_invalid"]) == (n,valid,n-valid), label+": draw counts")
        self.require(json.loads(row["invalid_draw_indices"]) == np.where(~finite)[0].tolist(), label+": exact missing draw indices")
        self.require(row["descriptive_range_available"] == bool(available), label+": range availability")
        self.require(row["minimum_valid_draws"] == 9900 and row["quantile_method"] == "linear", label+": fixed band rule")
        self.require(row["interval_label"] == self.cfg["interval_label"] and row["interval_conditional_on_defined"], label+": interval scope")
        status = "available" if available else "insufficient_defined_draws" if valid < 9900 else "undefined_point"
        self.require(row["status"] == status, label+": missingness status")
        if metric is not None:
            direction = "lower" if metric in ("bce","brier") else "descriptive" if metric == "flagged" else "higher"
            self.require(row["favorable_direction"] == direction, label+": favorable metric direction")
            def sign(v):
                if not np.isfinite(v): return "undefined"
                if direction == "descriptive": return "descriptive"
                if v == 0: return "equal_effect" if interaction else "equal"
                favorable = (v < 0) if direction == "lower" else (v > 0)
                return ("more_favorable_in_half" if favorable else "more_favorable_in_full") if interaction else ("favors_candidate" if favorable else "favors_reference")
            interval_direction = "unavailable" if not available else "descriptive" if direction == "descriptive" else "includes_zero" if ci[0] <= 0 <= ci[1] else sign(ci[0])
            self.require(row["point_direction"] == sign(point) and row["interval_direction"] == interval_direction,label+": direction annotation")

    def summaries(self, points, weighted, etas):
        keyfile = self.dest / "private/draw_keys.json"
        keys = json.loads(keyfile.read_text())
        with np.load(self.dest / "private/draws.npz") as z:
            arrays = {name:z[name] for name in z.files}
        self.require(keys["metric_names"] == list(METRICS) and keys["policy_names"] == list(POLICIES), "saved array metric ordering")
        self.require(keys["weight_sha256"] == self.record["independent_weight_stream_sha256"], "all 10000 row-weight stream digest")
        expected = {(f,r,a) for f in self.bc["families"] for r in self.cfg["repeats"] for a in self.bc["arms"]}
        saved, point_mean, draw_mean = {}, {}, {}
        for kind,names,index in (("metrics",METRICS,0),("policy",POLICIES,1)):
            aggregate = self.aggregate({k:v[index] for k,v in points.items()})
            klist = [tuple(k[:-1]) if kind == "metrics" else tuple(k) for k in keys[kind]]
            self.require(set(klist) == expected and len(klist) == len(expected), "saved key registry: " + kind)
            pkey = "metric_point" if kind == "metrics" else "policy_point"
            self.require(arrays[kind].shape == (len(expected),10000,5) and arrays[pkey].shape == (len(expected),5), "saved array dimensions: " + kind)
            self.require(not np.isinf(arrays[kind]).any(), "saved draw arrays contain no infinity")
            self.record[kind + "_saved_draw_values"] = arrays[kind].size
            self.record[kind + "_saved_nonfinite_values"] = int((~np.isfinite(arrays[kind])).sum())
            for j,key in enumerate(klist):
                self.compare(arrays[pkey][j],aggregate[key],"independent hierarchical point","hierarchical_points")
                saved[kind,key] = (arrays[pkey][j], arrays[kind][j])
            for idx in LATER_DRAWS:
                reproduced = self.aggregate({(c,a):v[index] for (c,a,i),v in weighted.items() if i == idx})
                for key,value in reproduced.items():
                    self.compare(saved[kind,key][1][idx],value,"later weighted primary draw","later_weighted")
            for family in self.bc["families"]:
                for arm in self.bc["arms"]:
                    entries = [saved[kind,(family,r,arm)] for r in self.cfg["repeats"]]
                    point_mean[kind,family,arm] = np.stack([e[0] for e in entries]).mean(axis=0)
                    draw_mean[kind,family,arm] = np.stack([e[1] for e in entries]).mean(axis=0)
        for kind,names,tablename in (("metrics",METRICS,"arm_summary"),("policy",POLICIES,"policy_summary")):
            table = self.table(tablename,["family","arm","metric"])
            self.require(set(table) == {(f,a,m) for f in self.bc["families"] for a in self.bc["arms"] for m in names},tablename+": coverage")
            for (f,a,m),row in table.items():
                i = names.index(m)
                self.bands(row,point_mean[kind,f,a][i],draw_mean[kind,f,a][:,i],tablename)
        repeat = self.table("repeat_metrics",["kind","family","repeat","arm","metric"])
        self.require(set(repeat) == {(k,f,r,a,m) for k,n in (("metric",METRICS),("policy",POLICIES)) for f,r,a in expected for m in n}, "repeat table coverage")
        for (kind,f,r,a,m),row in repeat.items():
            source = "metrics" if kind == "metric" else "policy"
            i = (METRICS if source == "metrics" else POLICIES).index(m)
            p,d = saved[source,(f,r,a)]
            self.bands(row,p[i],d[:,i],"repeat summary")
        def relative(a,b):
            with np.errstate(divide="ignore",invalid="ignore"):
                return np.where(np.isfinite(a)&np.isfinite(b)&(b>0),100*(a-b)/b,np.nan)
        effects = {}
        for kind,names,tablename in (("metrics",METRICS,"contrasts"),("policy",POLICIES,"policy_contrasts")):
            table = self.table(tablename,["family","id","metric"])
            self.require(set(table) == {(f,c["id"],m) for f in self.bc["families"] for c in self.bc["contrasts"] for m in names},tablename+": coverage")
            for f in self.bc["families"]:
                for contrast in self.bc["contrasts"]:
                    cid,a,b = contrast["id"],contrast["candidate"],contrast["comparator"]
                    p,q = point_mean[kind,f,a],point_mean[kind,f,b]
                    d,e = draw_mean[kind,f,a],draw_mean[kind,f,b]
                    diff = np.stack([saved[kind,(f,r,a)][0]-saved[kind,(f,r,b)][0] for r in self.cfg["repeats"]])
                    draw_diff = np.stack([saved[kind,(f,r,a)][1]-saved[kind,(f,r,b)][1] for r in self.cfg["repeats"]]).mean(axis=0)
                    for i,m in enumerate(names):
                        row = table[f,cid,m]
                        self.require((row["candidate"],row["comparator"],row["reference"],row["role"],row["primary"]) == (a,b,b,contrast["role"],contrast["primary"]), "contrast registry metadata")
                        self.compare([row["candidate_mean"],row["reference_mean"]],[p[i],q[i]],"contrast arm means","contrasts")
                        self.compare([row[f"diff_r{r}"] for r in self.cfg["repeats"]],diff[:,i],"repeat contrasts","contrasts")
                        if m != "flagged":
                            favorable = int(((diff[:,i]<0) if m in ("bce","brier") else (diff[:,i]>0)).sum())
                            self.require(row["favorable_repeats"] == favorable,f"favorable repeat count: {f}/{cid}/{m}")
                        self.bands(row,diff[:,i].mean(),draw_diff[:,i],tablename,m)
                        if kind == "metrics": effects[f,cid,m,"absolute"] = ((p-q)[i],(d-e)[:,i])
                    if kind == "metrics": effects[f,cid,"bce","relative_percent"] = (float(relative(p[3],q[3])),relative(d[:,3],e[:,3]))
        relative_table = self.table("relative_bce",["family","id"])
        self.require(set(relative_table) == {(f,c["id"]) for f in self.bc["families"] for c in self.bc["contrasts"]}, "relative BCE coverage")
        for key,row in relative_table.items():
            self.bands(row,*effects[*key,"bce","relative_percent"],"relative BCE mean-then-ratio","bce")
        primary = self.table("primary",["family","id","scale"])
        self.require(set(primary) == {(f,c["id"],s) for f in self.bc["families"] for c in self.bc["contrasts"] if c["primary"] for s in ("absolute","relative_percent")}, "primary both-comparisons/every-family coverage")
        for (f,c,s),row in primary.items():
            self.bands(row,*effects[f,c,"bce",s],"primary summary","bce")
        interaction = self.table("half_minus_full",["id","metric","scale"] if len(self.bc["families"]) > 1 else ["metric"])
        expected_interaction = {(c["id"],m,s) for c in self.bc["contrasts"] for m,s in [*((m,"absolute") for m in METRICS),("bce","relative_percent")]} if "half" in self.bc["families"] else set()
        self.require(set(interaction) == expected_interaction,"half-minus-full complete contrast coverage")
        for (c,m,s),row in interaction.items():
            half, full = effects["half",c,m,s],effects["full",c,m,s]
            self.compare([row["half_effect"],row["full_effect"]],[half[0],full[0]],"paired component effects","half_minus_full")
            self.bands(row,half[0]-full[0],half[1]-full[1],"half-minus-full",m,interaction=True)
        eta = self.table("eta_summary",["family","arm"])
        eagg = self.aggregate(etas)
        self.require(set(eta) == {(f,a) for f,r,a in eagg},"eta overall coverage")
        for (f,a),row in eta.items():
            means = np.stack([eagg[f,r,a] for r in self.cfg["repeats"]]).mean(axis=0)
            self.compare([row["eta_bce"],row["historical_probability_bce"],row["eta_minus_historical_bce"]],[*means,means[0]-means[1]],"overall eta sensitivity","eta")
        self.record.update(primary_rows_checked=len(primary),contrast_definitions_checked=len(self.bc["contrasts"]),families_checked=self.bc["families"],
                           saved_output_sha256={str(p.relative_to(ROOT)):digest(p) for p in [keyfile,self.dest/"private/draws.npz",*sorted((self.dest/"tables").glob("*.csv"))]})

    def run(self):
        refs,new = self.mapped_sources()
        keys,y,groups,evaluation = self.outcomes()
        weights = self.weights(groups)
        points,weighted,etas = self.cells(refs,new,keys,y,evaluation,weights)
        self.summaries(points,weighted,etas)
        self.record.update(status="CHECKS_COMPLETED_WITHOUT_DISCREPANCY",exit_code=0,authenticated_source_files=len(self.authenticated),
                           finished_utc=utc(),elapsed_seconds=time.monotonic()-self.started)
        return self.record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block",required=True,choices=("smart_transport","ctg","arrhythmia","diabetes","smart_development"))
    args = parser.parse_args()
    path = ROOT/"artifacts/two_component_analysis/v9/verification"/f"second_pass_{args.block}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    review = None
    try:
        review = Review(args.block)
        record = review.run()
    except Exception as exc:
        record = review.record if review else {"block":args.block,"script_sha256":digest(__file__)}
        record.update(status="REVIEW_FAILURE",exit_code=1,error=str(exc),traceback=traceback.format_exc(),finished_utc=utc())
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k not in ("saved_output_sha256","traceback")},indent=2),flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
