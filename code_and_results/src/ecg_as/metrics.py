







from __future__ import annotations

import hashlib
import json
import math

import numpy as np


def _vector(values, name: str, length: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} must have length {length}")
    return array


def _labels(values, name: str, length: int | None = None) -> np.ndarray:
    array = _vector(values, name, length)
    if not np.all(np.isnan(array) | np.isin(array, [-1, 0, 1])):
        raise ValueError(f"{name} must contain only 0, 1, -1, or NaN")
    return array


def _ids(values, length: int) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"ids must be one-dimensional with length {length}")
    if not all(isinstance(value, str) and value for value in array):
        raise ValueError("ids must contain nonempty stable strings")
    if len(set(array.tolist())) != length:
        raise ValueError("ids must be unique")
    return array.astype(str)


def _selection_count(n: int, fraction: float) -> int:
    if isinstance(fraction, (bool, np.bool_)) or not np.isscalar(fraction):
        raise ValueError("fraction must be a finite number in (0, 1]")
    try:
        fraction = float(fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("fraction must be a finite number in (0, 1]") from exc
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be a finite number in (0, 1]")
    count = math.floor(fraction * n)
    if count < 1:
        raise ValueError("floor(fraction * eligible N) must be at least 1")
    return count


def _hashes(ids: np.ndarray) -> np.ndarray:
    return np.asarray([hashlib.sha256(value.encode("utf-8")).hexdigest() for value in ids])


def _select(scores: np.ndarray, ids: np.ndarray, hashes: np.ndarray, count: int) -> np.ndarray:

    order = np.lexsort((ids, hashes, -scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:count]] = True
    return selected


def select_referrals(scores, ids, fraction: float = 0.2) -> np.ndarray:






    scores = _vector(scores, "scores")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must all be finite")
    ids = _ids(ids, len(scores))
    count = _selection_count(len(scores), fraction)
    return _select(scores, ids, _hashes(ids), count)


def _probabilities(scores: np.ndarray) -> None:
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must all be finite")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be probabilities in [0, 1]")


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _capture(target: np.ndarray, selected: np.ndarray, population: np.ndarray) -> dict:
    positive = target & population
    n_positive = int(positive.sum())
    selected_positive = int((positive & selected).sum())
    sensitivity = _ratio(selected_positive, n_positive)
    return {
        "N": int(population.sum()),
        "n_positive": n_positive,
        "selected_count": int((selected & population).sum()),
        "selected_positive": selected_positive,
        "sensitivity": sensitivity,
        "capture": sensitivity,
    }


def _ranking_metrics(y: np.ndarray, scores: np.ndarray) -> tuple[float | None, float | None]:

    n_positive = int(y.sum())
    n_negative = len(y) - n_positive
    if not n_positive:
        return None, None
    order = np.argsort(-scores, kind="stable")
    sorted_y, sorted_scores = y[order], scores[order]
    endpoints = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
    tp = np.cumsum(sorted_y)[endpoints]
    fp = endpoints + 1 - tp
    recall = tp / n_positive
    precision = tp / (endpoints + 1)
    average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if not n_negative:
        return None, average_precision

    tpr, fpr = np.r_[0.0, recall], np.r_[0.0, fp / n_negative]
    auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return auroc, average_precision


def _calibration(y: np.ndarray, scores: np.ndarray) -> dict:
    bins = []
    ece = 0.0
    assignment = np.minimum((scores * 10).astype(int), 9)
    for index in range(10):
        mask = assignment == index
        count = int(mask.sum())
        mean_probability = float(scores[mask].mean()) if count else None
        observed_frequency = float(y[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(mean_probability - observed_frequency)
        bins.append({
            "lower": index / 10,
            "upper": (index + 1) / 10,
            "N": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
        })
    return {
        "status": "descriptive",
        "bin_rule": "10 equal-width bins; lower inclusive, upper exclusive except 1.0",
        "mean_probability": float(scores.mean()),
        "observed_prevalence": float(y.mean()),
        "expected_calibration_error": float(ece),
        "bins": bins,
    }


def evaluate_predictions(y, scores, ids, ef=None, severe=None, fraction: float = 0.2) -> dict:










    y = _labels(y, "y")
    scores = _vector(scores, "scores", len(y))
    _probabilities(scores)
    ids = _ids(ids, len(y))
    ef = np.full(len(y), np.nan) if ef is None else _vector(ef, "ef", len(y))
    if np.any(np.isinf(ef)) or np.any((ef < 0) | (ef > 100)):
        raise ValueError("ef must contain percentages in [0, 100] or NaN")
    severe = np.full(len(y), np.nan) if severe is None else _labels(severe, "severe", len(y))
    known = np.isin(y, [0, 1])
    n_input = len(y)
    y, scores, ids, ef, severe = (array[known] for array in (y, scores, ids, ef, severe))
    selected = select_referrals(scores, ids, fraction)
    target = y == 1
    primary = _capture(target, selected, np.ones(len(y), dtype=bool))
    known_ef = np.isfinite(ef)
    subgroups = {
        "preserved_ef": _capture(target, selected, known_ef & (ef >= 50)),
        "reduced_ef": _capture(target, selected, known_ef & (ef < 50)),
        "unknown_ef": _capture(target, selected, ~known_ef),
        "severe_as": _capture(severe == 1, selected, np.isin(severe, [0, 1])),
        "low_ef": _capture(known_ef & (ef <= 35), selected, known_ef),
    }
    auroc, auprc = _ranking_metrics(y, scores)
    clipped = np.clip(scores, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return {
        "N": len(y),
        "n_input": n_input,
        "n_unknown_as_excluded": n_input - len(y),
        "n_positive": primary["n_positive"],
        "selected_count": primary["selected_count"],
        "selected_positive": primary["selected_positive"],
        "fraction": float(fraction),
        "sensitivity_at_referral_fraction": primary["sensitivity"],
        "primary_sensitivity": primary["sensitivity"],
        "precision": _ratio(primary["selected_positive"], primary["selected_count"]),
        "auroc": auroc,
        "auprc": auprc,
        "auprc_definition": "average_precision",
        "brier": float(np.mean((scores - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
        "calibration": _calibration(y, scores),
        "subgroups": subgroups,
    }


def _seed_scores(values, name: str, n: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2 or array.shape[1] != n or array.shape[0] < 1:
        raise ValueError(f"{name} must have shape [N] or [n_seeds, N]")
    _probabilities(array)
    return array


def evaluate_site_predictions(y, scores, ids, sites, fraction: float = 0.2) -> dict:


    evaluate_predictions(y, scores, ids, fraction=fraction)
    y, scores, ids = np.asarray(y, dtype=float), np.asarray(scores, dtype=float), np.asarray(ids)
    sites = np.asarray(sites, dtype=str)
    if sites.shape != y.shape or np.any(np.char.str_len(sites) == 0):
        raise ValueError("sites must contain one nonempty site per record")
    known = np.isin(y, [0, 1])
    y, scores, ids, sites = (value[known] for value in (y, scores, ids, sites))
    selected = select_referrals(scores, ids, fraction)
    result = {}
    for site in np.unique(sites):
        mask = sites == site
        capture = _capture(y == 1, selected, mask)
        auroc, auprc = _ranking_metrics(y[mask], scores[mask])
        clipped = np.clip(scores[mask], np.finfo(float).eps, 1 - np.finfo(float).eps)
        result[str(site)] = {k: capture[k] for k in ("N", "n_positive", "selected_count", "selected_positive")}
        result[str(site)].update(
            primary_sensitivity=capture["sensitivity"], auroc=auroc, auprc=auprc,
            within_site_auroc=auroc, within_site_auprc=auprc,
            brier=float(np.mean((scores[mask] - y[mask]) ** 2)),
            log_loss=float(-np.mean(y[mask] * np.log(clipped) + (1-y[mask]) * np.log1p(-clipped))),
            selection_policy="reuse_global_top_K", global_selected_count=int(selected.sum()),
            global_eligible_N=len(y), global_referral_fraction=float(fraction))
    return result


def paired_bootstrap(y, scores_a, scores_b, ids, fraction: float = 0.2,
                     n_bootstrap: int = 2000, seed: int = 2030) -> dict:








    y = _labels(y, "y")
    ids = _ids(ids, len(y))
    scores_a = _seed_scores(scores_a, "scores_a", len(y))
    scores_b = _seed_scores(scores_b, "scores_b", len(y))
    if scores_a.shape != scores_b.shape:
        raise ValueError("scores_a and scores_b must have the same number of paired seeds")
    if isinstance(n_bootstrap, (bool, np.bool_)) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    known = np.isin(y, [0, 1])
    n_input = len(y)
    y, ids = y[known], ids[known]
    scores_a, scores_b = scores_a[:, known], scores_b[:, known]
    n, n_seeds = len(y), scores_a.shape[0]
    count = _selection_count(n, fraction)
    positives = y == 1
    n_positive = int(positives.sum())
    hashes = _hashes(ids)
    observed_a, observed_b, seed_deltas = [], [], []
    for a, b in zip(scores_a, scores_b):
        sa = _ratio(int((positives & _select(a, ids, hashes, count)).sum()), n_positive)
        sb = _ratio(int((positives & _select(b, ids, hashes, count)).sum()), n_positive)
        observed_a.append(sa)
        observed_b.append(sb)
        seed_deltas.append(None if sa is None else float(sa - sb))

    rng = np.random.default_rng(seed)
    deltas = []
    invalid = 0
    for _ in range(n_bootstrap):
        draw = rng.integers(0, n, size=n)
        sampled_positive = positives[draw]
        denominator = int(sampled_positive.sum())
        if denominator == 0:
            invalid += 1
            continue
        draw_ids = np.asarray([json.dumps([str(ids[index]), position], separators=(",", ":"))
                               for position, index in enumerate(draw)])
        draw_hashes = _hashes(draw_ids)
        draw_count = _selection_count(len(draw), fraction)
        sample_deltas = []
        for a, b in zip(scores_a, scores_b):
            selected_a = _select(a[draw], draw_ids, draw_hashes, draw_count)
            selected_b = _select(b[draw], draw_ids, draw_hashes, draw_count)
            sample_deltas.append((int((selected_a & sampled_positive).sum()) -
                                  int((selected_b & sampled_positive).sum())) / denominator)
        deltas.append(float(np.mean(sample_deltas)))

    interval = np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else [None, None]
    return {
        "N": n,
        "n_input": n_input,
        "n_unknown_as_excluded": n_input - n,
        "n_positive": n_positive,
        "selected_count": count,
        "fraction": float(fraction),
        "n_seeds": n_seeds,
        "observed_delta": float(np.mean(seed_deltas)) if n_positive else None,
        "mean_sensitivity_a": float(np.mean(observed_a)) if n_positive else None,
        "mean_sensitivity_b": float(np.mean(observed_b)) if n_positive else None,
        "seed_sensitivity_a": observed_a,
        "seed_sensitivity_b": observed_b,
        "seed_deltas": seed_deltas,
        "seed_range": [min(seed_deltas), max(seed_deltas)] if n_positive else [None, None],
        "ci95": interval,
        "ci_lower": interval[0],
        "ci_upper": interval[1],
        "n_bootstrap": int(n_bootstrap),
        "n_valid": len(deltas),
        "n_invalid_zero_positive": invalid,
        "bootstrap_seed": int(seed),
        "interval_method": "paired_patient_percentile_95",
        "uncertainty_scope": "patient_sampling_conditional_on_fitted_seeds",
    }
