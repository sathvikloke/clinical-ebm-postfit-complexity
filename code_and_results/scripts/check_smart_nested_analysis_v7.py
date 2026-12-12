#!/usr/bin/env python3







from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/smart_nested_analysis/v7"
RECEIPT = ROOT / "docs/results/smart_nested_analysis_v7/independent_numerical_review.json"
OLD = ROOT / "docs/results/smart_recipe_analysis_v6"
OLD_RECEIPT_SHA = "0299d260fbea93dd447f88e03e8fcda2c7ea2526463525c899d849d3a00025f5"
ARMS = ("RAW_BCE_MIN", "LEGACY_CAL_MIN", "LEGACY_CAL_ABS1SE", "LEGACY_CAL_PAIRED",
        "NEST_CAL_MIN", "NEST_CAL_PAIRED", "GLOBAL", "ADD_F", "HGB4_F")
PROFILES = ("RAW/alpha_0p0", "RAW/alpha_0p25", "RAW/alpha_0p5", "RAW/alpha_0p75", "COMMON/alpha_1p0")
METRICS = ("pauc", "ap", "auroc", "bce", "brier")
RATES = ("sensitivity", "specificity", "ppv", "npv", "flagged_fraction")
REPEATS = (2027, 2028, 2029)
VIEWS = ("raw", "calibrated")
TOL = 1e-10


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def table(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    return float("nan") if value is None or value == "" else float(value)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def inside(path):
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    require(p.resolve().is_relative_to(ROOT.resolve()), "path escapes repository")
    return p


def unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        require(key not in result, "duplicate table key " + repr(key))
        result[key] = row
    return result


def context(family, repeat, fold, half=None):
    base = f"{family}/r{repeat}/f{fold}"
    return base if half is None else f"{base}/h{half}"


CONTEXTS = tuple(context(fam, r, f, h) for fam in ("full", "half") for r in REPEATS
                 for f in range(5) for h in ([None] if fam == "full" else [0, 1]))


class Review:
    def __init__(self):
        self.checks = {}
        self.max_errors = {}
        self.hashes = {}

    def checked_hash(self, path, expected=None):
        value = digest(path)
        self.hashes[str(Path(path).relative_to(ROOT))] = value
        if expected is not None:
            require(value == expected, "hash mismatch " + str(path))
        return value

    def same(self, actual, expected, name):
        actual, expected = number(actual), number(expected)
        if math.isnan(actual) or math.isnan(expected):
            require(math.isnan(actual) and math.isnan(expected), name + ": undefined mismatch")
            error = 0.0
        else:
            require(math.isfinite(actual) and math.isfinite(expected), name + ": nonfinite value")
            error = abs(actual - expected)
            require(error <= TOL, f"{name}: absolute discrepancy {error}")
        self.checks[name] = self.checks.get(name, 0) + 1
        self.max_errors[name] = max(error, self.max_errors.get(name, 0.0))

    def authenticate(self):
        self.checked_hash(OLD / "package_receipt.json", OLD_RECEIPT_SHA)
        package = read(OLD / "package_receipt.json")
        entries = {r["path"]: r for r in package["files"]}
        for name in ("ANALYSIS_FREEZE.json", "completion.json", "tables/point_metrics.csv", "tables/policy_counts.csv"):
            entry = entries[name]
            require((OLD / name).stat().st_size == entry["bytes"], "v6 reference byte size")
            self.checked_hash(OLD / name, entry["sha256"])
        self.freeze = read(OUT / "ANALYSIS_FREEZE.json")
        self.complete = read(OUT / "completion.json")
        self.c = self.freeze["config"]
        self.checked_hash(OUT / "ANALYSIS_FREEZE.json", self.complete["freeze_sha256"])
        self.checked_hash(OUT / "completion.json")
        for name, sha in {**self.freeze["sources"], **self.freeze["inputs"]}.items():
            self.checked_hash(inside(name), sha)
        require(self.complete["status"] == "NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING", "analysis not complete")
        require(self.complete["cells"] == 405 and self.complete["profiles"] == 225, "complete matrix required")
        require(self.c["full_arms"] == self.c["half_arms"] == list(ARMS), "arm registry")
        require(self.c["metrics"] == list(METRICS) and self.c["views"] == list(VIEWS), "metric/view registry")
        require(self.c["repeats"] == list(REPEATS) and self.c["folds"] == list(range(5)), "repeat/fold registry")
        require(self.c["primary"] == {"family": "full", "candidate": "NEST_CAL_MIN", "comparator": "LEGACY_CAL_MIN", "view": "calibrated", "metric": "bce"}, "primary identity")
        self.pairs = [tuple(p) for p in self.c["contrasts"]]
        require(len(self.pairs) == len(set(self.pairs)) == 15, "contrast registry")
        self.amounts = self.c["training_amount_candidates"]
        require(len(self.amounts) == len(set(self.amounts)) == 4 and set(self.amounts) <= set(ARMS), "four training-amount candidates")
        self.old_freeze = read(OLD / "ANALYSIS_FREEZE.json")
        self.old_complete = read(OLD / "completion.json")
        require(self.old_complete["freeze_sha256"] == digest(OLD / "ANALYSIS_FREEZE.json"), "historical freeze link")
        refs_path = inside(self.c["arm_references_path"])
        self.checked_hash(refs_path, self.c["arm_references_sha256"])
        require(self.c["recovery_frozen_files"][self.c["arm_references_path"]] == self.c["arm_references_sha256"], "A2 references not frozen")
        self.refs = unique(table(refs_path), ("context", "arm"))
        require(set(self.refs) == {(ct, arm) for ct in CONTEXTS for arm in ARMS}, "405 complete arm reference keys")
        for row in self.refs.values():
            require(row["kind"] in ("historical_control", "alias_of_existing_profile"), "blocked/unknown arm reference")
            if row["source_path"] not in self.hashes:
                self.checked_hash(inside(row["source_path"]), row["source_sha256"])
            require(self.hashes[row["source_path"]] == row["source_sha256"], "alias source digest conflict")

    def points(self):
        old = unique(table(OLD / "tables/point_metrics.csv"), ("context", "arm", "view", "metric"))
        current = unique(table(OUT / "tables/point_metrics.csv"), ("context", "arm", "view", "metric"))
        self.checked_hash(OUT / "tables/point_metrics.csv")
        all_arms = (*ARMS, *("PROFILE::" + p for p in PROFILES))
        expected_keys = {(ct, a, v, m) for ct in CONTEXTS for a in all_arms for v in VIEWS for m in METRICS}
        require(set(current) == expected_keys, "6300 point metric keys")
        self.cell_points = {}
        self.aliases = {}
        for ct in CONTEXTS:
            for arm in all_arms:
                if arm.startswith("PROFILE::"):
                    source_arm = arm
                else:
                    ref = self.refs[ct, arm]
                    source_arm = arm if ref["kind"] == "historical_control" else "PROFILE::" + ref["profile_key"]
                    require(source_arm in ("ADD_F", "HGB4_F") or source_arm.removeprefix("PROFILE::") in PROFILES, "unknown alias profile")
                self.aliases[ct, arm] = source_arm
                for view in VIEWS:
                    vals = []
                    for metric in METRICS:
                        row, previous = current[ct, arm, view, metric], old[ct, source_arm, view, metric]
                        for field in ("context", "family", "repeat", "fold", "half", "n", "events"):
                            self.same(row[field], previous[field], "point_support") if field in ("n", "events") else require(row[field] == previous[field], "point context metadata")
                        self.same(row["value"], previous["value"], "mapped_point_metrics")
                        vals.append(number(previous["value"]))
                    self.cell_points[ct, arm, view] = np.array(vals)
        old_policy = unique(table(OLD / "tables/policy_counts.csv"), ("context", "arm"))
        policies = unique(table(OUT / "tables/policy_counts.csv"), ("context", "arm"))
        self.checked_hash(OUT / "tables/policy_counts.csv")
        require(set(policies) == {(ct, a) for ct in CONTEXTS for a in all_arms}, "630 policy keys")
        self.cell_policy = {}
        for (ct, arm), row in policies.items():
            previous = old_policy[ct, self.aliases[ct, arm]]
            for field in ("cutoff", "tp", "fp", "tn", "fn"):
                self.same(row[field], previous[field], "mapped_policy_counts_and_cutoff")
            if arm in ARMS:
                self.same(row["cutoff"], self.refs[ct, arm]["cutoff"], "alias_cutoff")
            tp, fp, tn, fn = (number(previous[k]) for k in ("tp", "fp", "tn", "fn"))
            self.cell_policy[ct, arm] = np.array([a / b if b else np.nan for a, b in
                ((tp, tp + fn), (tn, tn + fp), (tp, tp + fp), (tn, tn + fn), (tp + fp, tp + fp + tn + fn))])
        self.repeat_metric, self.repeat_policy = {}, {}
        for fam in ("full", "half"):
            for repeat in REPEATS:
                for arm in ARMS:
                    half_ids = [None] if fam == "full" else [0, 1]
                    self.repeat_policy[fam, repeat, arm] = np.mean([
                        np.mean([self.cell_policy[context(fam, repeat, fold, h), arm] for h in half_ids], axis=0)
                        for fold in range(5)], axis=0)
                    for view in VIEWS:
                        self.repeat_metric[fam, repeat, arm, view] = np.mean([
                            np.mean([self.cell_points[context(fam, repeat, fold, h), arm, view] for h in half_ids], axis=0)
                            for fold in range(5)], axis=0)

    def draws(self):
        self.checked_hash(OUT / "private/draws.npz")
        self.checked_hash(OUT / "private/draw_keys.json")
        keys = read(OUT / "private/draw_keys.json")
        n = self.c["bootstrap"]["draws"]
        require(n == 10000 and self.complete["draws"] == n, "10000 draws required")
        self.metric_draws, self.policy_draws = {}, {}
        with np.load(OUT / "private/draws.npz", allow_pickle=False) as data:
            require(set(data.files) == {"metrics", "policy"}, "draw archive members")
            for name, target, expected in (("metrics", self.metric_draws, set(self.repeat_metric)), ("policy", self.policy_draws, set(self.repeat_policy))):
                kk = [tuple(k) for k in keys[name]]
                require(len(kk) == len(set(kk)) and set(kk) == expected, "draw key coverage " + name)
                values = data[name]
                require(values.shape == (len(expected), n, 5), "draw array shape " + name)
                require(values.dtype.kind == "f" and not np.isinf(values).any(), "draw dtype/infinity " + name)
                target.update(zip(kk, values))

        oldc = self.old_freeze["config"]
        require(self.c["bootstrap"]["seed"] == oldc["bootstrap"]["seed"] == 2026113006, "shared seed identity")
        require(oldc["bootstrap"]["draws"] == n, "historical draw count identity")
        gp = inside(oldc["groups_path"])
        self.checked_hash(gp, oldc["groups_sha256"])
        g = pd.read_parquet(gp, columns=["row_index", "group"]).sort_values("row_index")
        require(np.array_equal(g["row_index"].to_numpy(), np.arange(len(g))), "global group row order")
        groups, inverse = np.unique(g["group"].to_numpy(), return_inverse=True)
        rng, sha = np.random.default_rng(self.c["bootstrap"]["seed"]), hashlib.sha256()
        for _ in range(n):
            sampled = rng.integers(0, len(groups), size=len(groups))
            counts = np.bincount(sampled, minlength=len(groups))
            sha.update(np.asarray(counts[inverse], dtype="<i4").tobytes(order="C"))
        self.regenerated_weight_sha256 = sha.hexdigest()
        require(self.regenerated_weight_sha256 == self.complete["weight_sha256"] == self.old_complete["weight_sha256"], "shared weight-stream hash")

    def mean_metric(self, fam, arm, view):
        return (np.mean([self.repeat_metric[fam, r, arm, view] for r in REPEATS], axis=0),
                np.mean([self.metric_draws[fam, r, arm, view] for r in REPEATS], axis=0))

    def mean_policy(self, fam, arm):
        return (np.mean([self.repeat_policy[fam, r, arm] for r in REPEATS], axis=0),
                np.mean([self.policy_draws[fam, r, arm] for r in REPEATS], axis=0))

    def check_band(self, row, point, draws, label):
        self.same(row["point"], point, label + "_point")
        good = np.isfinite(draws)
        n = int(good.sum())
        b = self.c["bootstrap"]
        require(b["quantiles"] == [0.025, 0.975] and b["quantile_method"] == "linear" and b["minimum_valid_draws"] == 9900, "quantile specification")
        require(int(row["valid_draws"]) == n and int(row["invalid_draws"]) == len(draws) - n, "band draw support")
        adequate = n >= b["minimum_valid_draws"]
        require(row["band_status"] == ("available" if adequate else "insufficient_defined_draws"), "band status")

        if adequate:
            ordered = np.sort(draws[good])
            bounds = []
            for q in (0.025, 0.975):
                pos = (n - 1) * q
                lo, hi = math.floor(pos), math.ceil(pos)
                bounds.append(ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo]))
        else:
            bounds = [np.nan, np.nan]
        self.same(row["band_lower"], bounds[0], label + "_lower")
        self.same(row["band_upper"], bounds[1], label + "_upper")
        require(row["interval_label"] == self.c["interval_label"], "interval label")

    def check_table(self, name, fields, expected, callback):
        path = OUT / "tables" / (name + ".csv")
        self.checked_hash(path)
        rows = unique(table(path), fields)
        require(set(rows) == set(expected), name + " exact key coverage")
        for key, row in rows.items():
            callback(key, row)
            fam = row.get("family")
            scope = "strict_v7_full" if fam == "full" else "v7_A2_half" if fam == "half" else "v7_A2_half_minus_strict_v7_full"
            require(row["procedure_scope"] == scope, name + " procedure scope")
        return rows

    def summaries(self):
        arms = {(f, a, v, m) for f in ("full", "half") for a in ARMS for v in VIEWS for m in METRICS}
        contrasts = {(f, a, b, v, m) for f in ("full", "half") for a, b in self.pairs for v in VIEWS for m in METRICS}
        def arm_band(k, row):
            fam, arm, view, metric = k
            p, d = self.mean_metric(fam, arm, view); i = METRICS.index(metric)
            self.check_band(row, p[i], d[:, i], "arm_band")
        self.check_table("arm_bands", ("family", "arm", "view", "metric"), arms, arm_band)
        def contrast_band(k, row):
            fam, a, b, view, metric = k
            pa, da = self.mean_metric(fam, a, view); pb, db = self.mean_metric(fam, b, view); i = METRICS.index(metric)
            self.check_band(row, pa[i] - pb[i], da[:, i] - db[:, i], "contrast_band")
        contrast_rows = self.check_table("contrast_bands", ("family", "candidate", "comparator", "view", "metric"), contrasts, contrast_band)
        repeats = {(f, a, v, m, str(r)) for f, a, v, m in arms for r in REPEATS}
        def repeat_point(k, row):
            fam, a, v, m, r = k
            self.same(row["point"], self.repeat_metric[fam, int(r), a, v][METRICS.index(m)], "repeat_point")
        self.check_table("repeat_points", ("family", "arm", "view", "metric", "repeat"), repeats, repeat_point)
        relative = {(f, a, b, v, "relative_bce_difference") for f in ("full", "half") for a, b in self.pairs for v in VIEWS}
        def relative_band(k, row):
            fam, a, b, v, _ = k
            pa, da = self.mean_metric(fam, a, v); pb, db = self.mean_metric(fam, b, v)
            require(row["definition"] == "(candidate-comparator)/comparator" and row["unit"] == "fraction", "relative BCE sign/unit")
            self.same(row["comparator_bce"], pb[3], "relative_BCE_denominator")
            with np.errstate(divide="ignore", invalid="ignore"):
                point, draws = (pa[3] - pb[3]) / pb[3], (da[:, 3] - db[:, 3]) / db[:, 3]
            self.check_band(row, point, draws, "signed_relative_BCE")
        self.check_table("relative_bce_bands", ("family", "candidate", "comparator", "view", "metric"), relative, relative_band)
        amount = {(a, "GLOBAL", v, m) for a in self.amounts for v in VIEWS for m in METRICS}
        def amount_band(k, row):
            a, _, v, m = k; i = METRICS.index(m)
            hp, hd = self.mean_metric("half", a, v); hg, hgd = self.mean_metric("half", "GLOBAL", v)
            fp, fd = self.mean_metric("full", a, v); fg, fgd = self.mean_metric("full", "GLOBAL", v)
            require(row["definition"] == "(half candidate-half GLOBAL)-(full candidate-full GLOBAL)", "training amount definition")
            self.check_band(row, (hp[i] - hg[i]) - (fp[i] - fg[i]), (hd[:, i] - hgd[:, i]) - (fd[:, i] - fgd[:, i]), "training_amount")
        self.check_table("training_amount_interaction_bands", ("candidate", "comparator", "view", "metric"), amount, amount_band)
        policy_arms = {(f, a, m) for f in ("full", "half") for a in ARMS for m in RATES}
        def policy_band(k, row):
            f, a, m = k; i = RATES.index(m); p, d = self.mean_policy(f, a)
            self.check_band(row, p[i], d[:, i], "policy_band")
        self.check_table("policy_bands", ("family", "arm", "metric"), policy_arms, policy_band)
        policy_contrasts = {(f, a, b, m) for f in ("full", "half") for a, b in self.pairs for m in RATES}
        def policy_contrast(k, row):
            f, a, b, m = k; i = RATES.index(m); pa, da = self.mean_policy(f, a); pb, db = self.mean_policy(f, b)
            self.check_band(row, pa[i] - pb[i], da[:, i] - db[:, i], "policy_contrast")
        self.check_table("policy_contrast_bands", ("family", "candidate", "comparator", "metric"), policy_contrasts, policy_contrast)
        primary = read(OUT / "tables/primary.json")
        self.checked_hash(OUT / "tables/primary.json")
        key = tuple(self.c["primary"][k] for k in ("family", "candidate", "comparator", "view", "metric"))
        expected = contrast_rows[key]
        require(set(primary) == set(expected), "primary schema")
        for k, value in expected.items():
            if k in ("point", "band_lower", "band_upper", "valid_draws", "invalid_draws"):
                self.same(primary[k], value, "primary_JSON")
            else:
                require(primary[k] == value, "primary metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-analysis-authorized", action="store_true", help="Required: Codex authorized post-freeze/post-run independent review")
    args = parser.parse_args()
    if not args.after_analysis_authorized:
        parser.error("Await explicit Codex authorization after the analysis freeze and completed run.")
    require(not RECEIPT.exists(), "independent receipt already exists; do not overwrite")
    started = time.monotonic()
    review = Review()
    error = None
    try:
        review.authenticate()
        review.points()
        review.draws()
        review.summaries()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    result = {
        "kind": "independent_v7_saved_aggregate_and_draw_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if error is None else "FAIL",
        "exit_code": 0 if error is None else 1,
        "checker_sha256": digest(Path(__file__)),
        "duration_seconds": round(time.monotonic() - started, 3),
        "absolute_tolerance": TOL,
        "checks": review.checks,
        "max_abs_errors": review.max_errors,
        "authenticated_and_observed_hashes": review.hashes,
        "regenerated_weight_sha256": getattr(review, "regenerated_weight_sha256", None),
        "error": error,
        "scope": "Independent code; no producer imports. Authenticated v6 aggregate metrics mapped through all 405 A2 references plus 225 profiles; independent half/fold/repeat aggregation; all band endpoints recomputed from stored draws by explicit linear interpolation; shared random group weight checksum independently regenerated.",
        "limits": ["Saved metric draws are not recalculated from patient outcomes by this checker.", "This is numerical verification, not scientific interpretation, independent-cohort validation, or an independence claim about model-family reviewers."],
        "new_model_calls": 0,
        "outcome_arrays_read": False,
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    with RECEIPT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": result["exit_code"], "receipt": str(RECEIPT), "receipt_sha256": digest(RECEIPT), "error": error}, indent=2))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
