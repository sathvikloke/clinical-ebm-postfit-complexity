from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ecg_public_selection_analysis_v8 import statistics as v8
from ecg_smart_attenuation_analysis_v5 import statistics as v5

METRICS = ("pauc", "ap", "auroc", "bce", "brier")
POLICIES = ("sensitivity", "specificity", "ppv", "npv", "flagged")
REPEATS = (2027, 2028, 2029)
TABLES = ("cell_metrics", "arm_summary", "contrasts", "relative_bce", "primary",
          "policy_summary", "policy_contrasts", "repeat_metrics", "half_minus_full")


def _number(value):
    return float(value) if np.isfinite(value) else None


def _band(point, values, config):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("bootstrap summaries require one-dimensional draws")
    bootstrap = config["bootstrap"]
    valid = np.isfinite(values)
    n_valid = int(valid.sum())
    quantiles = bootstrap.get("quantiles", [.025, .975])
    method = bootstrap.get("quantile_method", "linear")
    minimum = int(bootstrap.get("minimum_valid_draws", 9900))
    available = bool(np.isfinite(point) and n_valid >= minimum)
    bounds = np.quantile(values[valid], quantiles, method=method) if available else [np.nan, np.nan]
    return {"point": _number(point), "ci_lower": _number(bounds[0]),
            "ci_upper": _number(bounds[1]), "n_draws": len(values), "n_valid": n_valid,
            "n_invalid": int((~valid).sum()), "minimum_valid_draws": minimum,
            "descriptive_range_available": available,
            "status": "available" if available else "insufficient_defined_draws" if n_valid < minimum else "undefined_point",
            "interval_conditional_on_defined": True, "quantile_method": method,
            "interval_label": config.get("interval_label", "descriptive fixed-prediction bootstrap range"),
            "invalid_draw_indices": json.dumps(np.flatnonzero(~valid).tolist(), separators=(",", ":"))}


def _direction(metric):
    if metric in ("bce", "brier", "relative_bce", "eta_bce"):
        return "lower"
    return "descriptive" if metric == "flagged" else "higher"


def _contrast_band(point, values, metric, config):
    band = _band(point, values, config)
    direction = _direction(metric)
    if band["point"] is None:
        result = "undefined"
    elif direction == "descriptive":
        result = "descriptive"
    elif point == 0:
        result = "equal"
    else:
        result = "favors_candidate" if ((point < 0) == (direction == "lower")) else "favors_reference"
    ci_result = "unavailable"
    if band["descriptive_range_available"]:
        low, high = band["ci_lower"], band["ci_upper"]
        if direction == "descriptive":
            ci_result = "descriptive"
        elif low <= 0 <= high:
            ci_result = "includes_zero"
        else:
            ci_result = "favors_candidate" if ((high < 0) == (direction == "lower")) else "favors_reference"
    return {"favorable_direction": direction, "point_direction": result,
            "interval_direction": ci_result, **band}


def _pairs(block):
    pairs = []
    for entry in block["contrasts"]:
        if isinstance(entry, dict):
            candidate = entry["candidate"]
            reference = entry.get("reference", entry.get("comparator"))
            if reference is None:
                raise ValueError("contrast requires reference or comparator")
            metadata = {k: v for k, v in entry.items() if k not in ("candidate", "reference", "comparator")}
        else:
            candidate, reference = entry
            metadata = {}
        pairs.append((candidate, reference, metadata))
    if len({(a, b) for a, b, _ in pairs}) != len(pairs):
        raise ValueError("duplicate contrast pair")
    return pairs


def _relative(candidate, reference):
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(candidate) & np.isfinite(reference) & (reference > 0),
                        100 * (candidate - reference) / reference, np.nan)


def _primary(block, candidate, reference, metadata, family):
    if metadata.get("primary", False):
        return family in metadata.get("primary_families", block.get("families", ["full"]))
    selected = block.get("primary", block.get("primary_contrasts", []))
    if isinstance(selected, dict):
        selected = [selected]
    for item in selected:
        if isinstance(item, dict):
            a, b = item["candidate"], item.get("reference", item.get("comparator"))
            families = item.get("families", [item.get("family", "full")])
        else:
            a, b = item
            families = ["full"]
        if (candidate, reference) == (a, b) and family in families:
            return True
    return False


def make_summaries(result, blockcfg, config):
    repeats = tuple(config.get("repeats", REPEATS))
    if repeats != REPEATS:
        raise ValueError("analysis requires ordered repeats 2027, 2028, 2029")
    families = blockcfg.get("families", sorted({k[0] for k in result["metric_point"]}))
    arms = blockcfg.get("arms", sorted({k[2] for k in result["metric_point"]}))
    base = {"dataset": blockcfg.get("dataset", blockcfg.get("name")),
            "evidence_status": blockcfg.get("evidence_status", "exploratory_post_analysis")}
    tables = {name: [] for name in TABLES if name != "cell_metrics"}
    means, draws = {}, {}
    pairs = _pairs(blockcfg)
    for family in families:
        for kind, names in (("metric", METRICS), ("policy", POLICIES)):
            points, bootstraps = {}, {}
            for arm in arms:
                keys = [(family, repeat, arm, "calibrated") if kind == "metric" else
                        (family, repeat, arm) for repeat in repeats]
                points[arm] = np.stack([result[kind + "_point"][key] for key in keys])
                bootstraps[arm] = np.stack([result[kind + "_draws"][key] for key in keys])
                means[family, arm, kind] = points[arm].mean(axis=0)
                draws[family, arm, kind] = bootstraps[arm].mean(axis=0)
                for i, metric in enumerate(names):
                    metadata = {**base, "family": family, "arm": arm, "view": "calibrated",
                                "metric": metric, "kind": kind, "favorable_direction": _direction(metric)}
                    tables["arm_summary" if kind == "metric" else "policy_summary"].append({
                        **metadata, **_band(means[family, arm, kind][i], draws[family, arm, kind][:, i], config)})
                    for j, repeat in enumerate(repeats):
                        tables["repeat_metrics"].append({**metadata, "repeat": repeat,
                            **_band(points[arm][j, i], bootstraps[arm][j, :, i], config)})
            for candidate, reference, extra in pairs:
                metadata = {**base, **extra, "family": family, "candidate": candidate,
                            "reference": reference, "comparator": reference, "view": "calibrated"}
                difference = points[candidate] - points[reference]
                difference_draws = (bootstraps[candidate] - bootstraps[reference]).mean(axis=0)
                for i, metric in enumerate(names):
                    row = {**metadata, "metric": metric, "kind": kind,
                        "candidate_mean": _number(points[candidate][:, i].mean()),
                        "reference_mean": _number(points[reference][:, i].mean()),
                        **{f"diff_r{repeat}": _number(difference[j, i]) for j, repeat in enumerate(repeats)},
                        "favorable_repeats": int(np.sum(difference[:, i] < 0 if _direction(metric) == "lower"
                                                       else difference[:, i] > 0)) if metric != "flagged" else None,
                        **_contrast_band(difference[:, i].mean(), difference_draws[:, i], metric, config)}
                    tables["contrasts" if kind == "metric" else "policy_contrasts"].append(row)
                    if kind == "metric" and metric == "bce" and _primary(blockcfg, candidate, reference, extra, family):
                        tables["primary"].append({**row, "scale": "absolute"})
                if kind == "metric":
                    a, b = means[family, candidate, kind][3], means[family, reference, kind][3]
                    da, db = draws[family, candidate, kind][:, 3], draws[family, reference, kind][:, 3]
                    row = {**metadata, "metric": "bce", "scale": "relative_percent",
                           "unit": "percent_candidate_minus_reference", "candidate_mean": _number(a),
                           "reference_mean": _number(b),
                           **_contrast_band(_relative(a, b), _relative(da, db), "relative_bce", config)}
                    tables["relative_bce"].append(row)
                    if _primary(blockcfg, candidate, reference, extra, family):
                        tables["primary"].append(row)
    if "half" in families and "full" in families:
        for candidate, reference, extra in pairs:
            metadata = {**base, **extra, "candidate": candidate, "reference": reference,
                        "comparator": reference, "view": "calibrated",
                        "estimand": "half_candidate_minus_reference_minus_full_candidate_minus_reference"}
            effect = {}
            for family in ("half", "full"):
                a, b = means[family, candidate, "metric"], means[family, reference, "metric"]
                da, db = draws[family, candidate, "metric"], draws[family, reference, "metric"]
                effect[family] = (a - b, da - db, _relative(a[3], b[3]), _relative(da[:, 3], db[:, 3]))
            for i, metric in enumerate(METRICS):
                row = {**metadata, "metric": metric, "scale": "absolute",
                       "half_effect": _number(effect["half"][0][i]), "full_effect": _number(effect["full"][0][i]),
                       **_contrast_band(effect["half"][0][i] - effect["full"][0][i],
                                        effect["half"][1][:, i] - effect["full"][1][:, i], metric, config)}
                row["point_direction"] = _interaction_direction(row["point"], metric)
                row["interval_direction"] = _interaction_interval(row)
                tables["half_minus_full"].append(row)
            row = {**metadata, "metric": "bce", "scale": "relative_percent",
                   "half_effect": _number(effect["half"][2]), "full_effect": _number(effect["full"][2]),
                   **_contrast_band(effect["half"][2] - effect["full"][2],
                                    effect["half"][3] - effect["full"][3], "relative_bce", config)}
            row["point_direction"] = _interaction_direction(row["point"], "bce")
            row["interval_direction"] = _interaction_interval(row)
            tables["half_minus_full"].append(row)
    return tables


def _interaction_direction(point, metric):
    if point is None:
        return "undefined"
    if point == 0:
        return "equal_effect"
    return "more_favorable_in_half" if ((point < 0) == (_direction(metric) == "lower")) else "more_favorable_in_full"


def _interaction_interval(row):
    if not row["descriptive_range_available"]:
        return "unavailable"
    if row["ci_lower"] <= 0 <= row["ci_upper"]:
        return "includes_zero"
    return _interaction_direction(row["ci_lower"], row["metric"])


def _reference_metrics(y, probability, weight):
    if weight.sum() == 0:
        return np.full(5, np.nan)
    both = np.dot(weight, y) > 0 and np.dot(weight, 1 - y) > 0
    return np.array([
        roc_auc_score(y, probability, sample_weight=weight, max_fpr=.1) if both else np.nan,
        average_precision_score(y, probability, sample_weight=weight) if both else np.nan,
        roc_auc_score(y, probability, sample_weight=weight) if both else np.nan,
        log_loss(y, np.clip(probability, 1e-15, 1 - 1e-15), labels=[0, 1], sample_weight=weight),
        brier_score_loss(y, probability, sample_weight=weight)])


def _counts(y, decision, weight):
    return np.array([weight[(y == 1) & decision].sum(), weight[(y == 0) & decision].sum(),
                     weight[(y == 0) & ~decision].sum(), weight[(y == 1) & ~decision].sum()])


def _reference_policy(y, decision, weight):
    tp, fp, tn, fn = _counts(y, decision, weight)
    numerator = np.array([tp, tn, tp, tn, tp + fp], dtype=float)
    denominator = np.array([tp + fn, tn + fp, tp + fp, tn + fn, tp + fp + tn + fn], dtype=float)
    return np.divide(numerator, denominator, out=np.full(5, np.nan), where=denominator > 0)


def _compare(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.array_equal(np.isfinite(actual), np.isfinite(expected)):
        raise ValueError("independent numerical reference has different undefined values or shape")
    finite = np.isfinite(actual)
    error = float(np.max(np.abs(actual[finite] - expected[finite]))) if finite.any() else 0.
    if error > 1e-10:
        raise ValueError(f"independent numerical reference discrepancy: {error}")
    return error


def independent_reference(cells, groups, result, seed):
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    errors, checks = [], 0
    n_draws = min(3, len(next(iter(result["metric_draws"].values()))))
    for draw in range(-1, n_draws):
        if draw == -1:
            weights = np.ones(len(groups), dtype=int)
        else:
            selected = rng.integers(0, len(unique), size=len(unique))
            frequencies = Counter(selected.tolist())
            weights = np.array([frequencies[int(i)] for i in inverse])
        metric, policy = {}, {}
        for cell in cells:
            key = (cell["family"], cell["repeat"], cell["arm"])
            weights_cell = weights[cell["rows"]]
            metric.setdefault((*key, "calibrated"), {}).setdefault(cell["fold"], []).append(
                _reference_metrics(cell["y"], cell["calibrated"], weights_cell))
            policy.setdefault(key, {}).setdefault(cell["fold"], []).append(
                _reference_policy(cell["y"], cell["decisions"], weights_cell))
        for kind, records in (("metric", metric), ("policy", policy)):
            for key, folds in records.items():
                expected = np.mean([np.mean(values, axis=0) for _, values in sorted(folds.items())], axis=0)
                actual = result[kind + "_point"][key] if draw == -1 else result[kind + "_draws"][key][draw]
                errors.append(_compare(actual, expected))
                checks += 5
    return {"passed": True, "checks": checks, "weighted_draws": n_draws,
            "original_points": True, "max_abs_error": max(errors, default=0.),
            "reference": "sklearn metrics; direct policy counts; independent group-frequency replay; half then fold means"}


def _descriptives(cells, block):
    metrics, policies, profiles, errors = [], [], [], []
    for cell, point in zip(cells, v8.cell_points(cells)):
        y, probability, decision = cell["y"], cell["calibrated"], cell["decisions"]
        expected = _reference_metrics(y, probability, np.ones(len(y)))
        expected_policy = _reference_policy(y, decision, np.ones(len(y)))
        errors.extend([_compare(point["metric_calibrated"], expected), _compare(point["policy"], expected_policy)])
        meta = {k: cell[k] for k in ("context", "family", "repeat", "fold", "half", "arm")}
        meta.update(dataset=block.get("dataset", block.get("name")),
                    evidence_status=block.get("evidence_status", "exploratory_post_analysis"),
                    n=len(y), events=int(y.sum()))
        tp, fp, tn, fn = _counts(y, decision, np.ones(len(y), dtype=int))
        meta.update(tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))
        for i, metric in enumerate(METRICS):
            metrics.append({**meta, "view": "calibrated", "metric": metric,
                            "point": _number(point["metric_calibrated"][i])})
        policies.append({**meta, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                         **{name: _number(value) for name, value in zip(POLICIES, point["policy"])}})
        profiles.append({**meta, "unique_probabilities": int(len(np.unique(probability))),
                         "probability_zero": int(np.sum(probability == 0)),
                         "probability_one": int(np.sum(probability == 1)),
                         "below_bce_clip": int(np.sum(probability < 1e-15)),
                         "above_bce_clip": int(np.sum(probability > 1 - 1e-15)),
                         "flagged": int(decision.sum())})
    return {"cell_metrics": metrics, "cell_policy": policies, "profile_counts": profiles}, {
        "passed": True, "cells": len(cells), "checks": len(cells) * 10,
        "max_abs_error": max(errors, default=0.)}


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _eta_sensitivity(cells, extras, block):
    logits = extras.get("logits", {})
    records, folded = [], {}
    expected = Counter((cell["family"], cell["repeat"], cell["arm"]) for cell in cells)
    for cell in cells:
        eta = logits.get((cell["context"], cell["arm"]))
        if eta is None:
            continue
        eta = np.asarray(eta, dtype=float)
        if eta.shape != cell["y"].shape or not np.isfinite(eta).all():
            raise ValueError("eta sensitivity requires finite aligned saved logits")
        y = cell["y"]
        losses = np.logaddexp(0, (1 - 2 * y.astype(float)) * eta)
        probability = np.clip(cell["calibrated"], 1e-15, 1 - 1e-15)
        historical = -(y * np.log(probability) + (1 - y) * np.log1p(-probability))
        meta = {key: cell[key] for key in ("context", "family", "repeat", "fold", "half", "arm")}
        records.append({**meta, "dataset": block["dataset"], "eta_bce": float(losses.mean()),
            "historical_probability_bce": float(historical.mean()),
            "eta_minus_historical_bce": float(np.mean(losses - historical)),
            "max_absolute_row_loss_difference": float(np.max(np.abs(losses - historical))),
            "mean_absolute_row_loss_difference": float(np.mean(np.abs(losses - historical))),
            "n": len(y), "separate_sensitivity": True})
        key = (cell["family"], cell["repeat"], cell["arm"])
        folded.setdefault(key, {}).setdefault(cell["fold"], []).append([losses.mean(), historical.mean()])
    for key, folds in folded.items():
        if sum(len(halves) for halves in folds.values()) != expected[key]:
            raise ValueError("eta sensitivity has incomplete fold/half coverage")
    repeated = {key: np.mean([np.mean(halves, axis=0) for _, halves in sorted(folds.items())], axis=0)
                for key, folds in folded.items()}
    summary = []
    for family, arm in sorted({(key[0], key[2]) for key in repeated}):
        keys = [(family, repeat, arm) for repeat in REPEATS]
        if not all(key in repeated for key in keys):
            raise ValueError("eta sensitivity has incomplete repeat coverage")
        values = np.mean([repeated[key] for key in keys], axis=0)
        summary.append({"dataset": block["dataset"], "family": family, "arm": arm,
                        "eta_bce": float(values[0]), "historical_probability_bce": float(values[1]),
                        "eta_minus_historical_bce": float(values[0] - values[1]),
                        "separate_sensitivity": True, "bootstrap_range": "not_requested"})
    return {"eta_cell_sensitivity": records, "eta_summary": summary}


def analyze(cells, groups, block, config, out_dir, extras=None):
    if isinstance(block, str):
        block = config["blocks"][block]
    cells, groups, out = list(cells), np.asarray(groups), Path(out_dir)
    if not cells:
        raise ValueError("analysis requires nonempty cells")
    if {int(cell["repeat"]) for cell in cells} != set(REPEATS):
        raise ValueError("analysis requires exactly repeats 2027, 2028, 2029")
    expected_arms = set(block["arms"])
    if {cell["arm"] for cell in cells} != expected_arms:
        raise ValueError("analysis arm registry disagrees with supplied cells")
    expected_families = set(block["families"])
    for family in expected_families:
        for repeat in REPEATS:
            if {cell["arm"] for cell in cells if cell["family"] == family and cell["repeat"] == repeat} != expected_arms:
                raise ValueError("analysis requires every arm within every family and repeat")
    if {cell["family"] for cell in cells} != expected_families:
        raise ValueError("analysis family registry disagrees with supplied cells")
    bootstrap, started = config["bootstrap"], time.monotonic()
    last = started
    def progress(done, total):
        nonlocal last
        if time.monotonic() - last > 15 or done == total:
            print(block["dataset"], "bootstrap", done, "/", total, "elapsed", round(time.monotonic() - started, 1), flush=True)
            last = time.monotonic()
    options = {"draws": bootstrap.get("draws", 10000), "seed": bootstrap.get("seed", 20261205),
               "chunk_size": bootstrap.get("chunk_size", 128), "progress": progress}
    if block["dataset"] == "smart_development":
        result = v5.compute(cells, groups, **options)
    else:
        result = v8.compute(cells, groups, lane=block["dataset"], **options)
    tables, point_verification = _descriptives(cells, block)
    tables.update(make_summaries(result, block, config))
    if extras is not None:
        tables.update(_eta_sensitivity(cells, extras, block))
    weighted_verification = independent_reference(cells, groups, result, options["seed"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dataset", "metric", "point"])
        frame.to_csv(out / "tables" / f"{name}.csv", index=False)
    (out / "private").mkdir(parents=True, exist_ok=True)
    metric_keys = sorted(k for k in result["metric_point"] if k[-1] == "calibrated")
    policy_keys = sorted(result["policy_point"])
    np.savez_compressed(out / "private" / "draws.npz",
        metrics=np.stack([result["metric_draws"][k] for k in metric_keys]),
        metric_point=np.stack([result["metric_point"][k] for k in metric_keys]),
        policy=np.stack([result["policy_draws"][k] for k in policy_keys]),
        policy_point=np.stack([result["policy_point"][k] for k in policy_keys]))
    _write_json(out / "private" / "draw_keys.json", {"metrics": metric_keys, "policy": policy_keys,
        "metric_names": METRICS, "policy_names": POLICIES, "weight_sha256": result["weight_sha256"]})
    _write_json(out / "verification" / "point_reference.json", point_verification)
    _write_json(out / "verification" / "weighted_reference.json", weighted_verification)
    return {"dataset": block["dataset"], "cells": len(cells), "counts": {name: len(rows) for name, rows in tables.items()},
            "weight_sha256": result["weight_sha256"], "reference_pass": True,
            "point_reference": point_verification, "weighted_reference": weighted_verification,
            "elapsed_seconds": time.monotonic() - started, "new_fits": 0, "new_inference": 0}
