






from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


METRIC_NAMES = (
    "pauc", "auroc", "ap", "brier", "bce", "ece", "sensitivity",
    "specificity", "ppv", "npv", "flag_fraction", "tp", "fp", "tn", "fn",
)
BIN_EDGES = np.arange(11, dtype=np.float64) / 10.0


def _vector(values, name: str, n: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if n is not None and len(array) != n:
        raise ValueError(f"{name} length does not match outcomes")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def _outcomes_weights(y, weights=None) -> tuple[np.ndarray, np.ndarray]:
    outcomes = _vector(y, "outcomes")
    if not np.isin(outcomes, (0, 1)).all():
        raise ValueError("outcomes must be binary 0/1")
    weight = np.ones(len(outcomes), dtype=np.float64) if weights is None else _vector(
        weights, "weights", len(outcomes)
    )
    if (weight < 0).any():
        raise ValueError("weights must be nonnegative")
    return outcomes, weight


def _probabilities(values, n: int) -> np.ndarray:
    probabilities = _vector(values, "probabilities", n)
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return probabilities


def calibration_bins(y, probabilities, weights=None) -> list[dict]:






    outcomes, weight = _outcomes_weights(y, weights)
    probability = _probabilities(probabilities, len(outcomes))
    indices = np.minimum(np.searchsorted(BIN_EDGES, probability, side="right") - 1, 9)
    result = []
    for index in range(10):
        mask = (indices == index) & (weight > 0)
        count = float(weight[mask].sum())
        events = float(np.dot(weight[mask], outcomes[mask]))
        result.append({
            "bin": index,
            "lower": float(BIN_EDGES[index]),
            "upper": float(BIN_EDGES[index + 1]),
            "upper_inclusive": index == 9,
            "count": count,
            "record_count": int(mask.sum()),
            "event_count": events,
            "mean_probability": float(np.dot(weight[mask], probability[mask]) / count) if count else None,
            "event_fraction": events / count if count else None,
        })
    return result


def metric_values(y, logits, probabilities=None, decisions=None, weights=None) -> dict[str, float | None]:







    outcomes, weight = _outcomes_weights(y, weights)
    score = _vector(logits, "logits", len(outcomes))
    probability = expit(score) if probabilities is None else _probabilities(probabilities, len(outcomes))
    decision = None
    if decisions is not None:
        raw_decision = _vector(decisions, "decisions", len(outcomes))
        if not np.isin(raw_decision, (0, 1)).all():
            raise ValueError("decisions must be boolean or binary 0/1")
        decision = raw_decision.astype(bool)

    result = dict.fromkeys(METRIC_NAMES)
    total = float(weight.sum())
    positive = float(np.dot(weight, outcomes))
    negative = float(np.dot(weight, 1.0 - outcomes))
    if total:
        if positive and negative:
            result["pauc"] = float(roc_auc_score(outcomes, score, sample_weight=weight, max_fpr=0.10))
            result["auroc"] = float(roc_auc_score(outcomes, score, sample_weight=weight))
        if positive:
            result["ap"] = float(average_precision_score(outcomes, score, sample_weight=weight))
        result["brier"] = float(np.dot(weight, np.square(probability - outcomes)) / total)

        result["bce"] = float(np.dot(weight, np.logaddexp(0.0, score) - outcomes * score) / total)
        bins = calibration_bins(outcomes, probability, weight)
        result["ece"] = float(sum(
            row["count"] / total * abs(row["mean_probability"] - row["event_fraction"])
            for row in bins if row["count"]
        ))

    if decision is not None:
        pos = outcomes == 1
        tp = float(weight[pos & decision].sum())
        fp = float(weight[~pos & decision].sum())
        tn = float(weight[~pos & ~decision].sum())
        fn = float(weight[pos & ~decision].sum())
        result.update(tp=tp, fp=fp, tn=tn, fn=fn)
        result.update(
            sensitivity=tp / positive if positive else None,
            specificity=tn / negative if negative else None,
            ppv=tp / (tp + fp) if tp + fp else None,
            npv=tn / (tn + fn) if tn + fn else None,
            flag_fraction=(tp + fp) / total if total else None,
        )
    return result


def validation_cutoff(negative_logits) -> float:

    scores = _vector(negative_logits, "validation-negative logits")
    if not len(scores):
        raise ValueError("validation cutoff requires at least one negative")

    index = (9 * len(scores) + 9) // 10 - 1
    return float(np.sort(scores)[index])


def global_capacity_decisions(logits, record_keys: Sequence[str], fraction: float) -> np.ndarray:





    scores = _vector(logits, "logits")
    keys = list(record_keys)
    if len(keys) != len(scores):
        raise ValueError("record_keys length does not match logits")
    if any(not isinstance(key, str) for key in keys):
        raise ValueError("record_keys must preserve canonical strings")
    if len(set(keys)) != len(keys):
        raise ValueError("record_keys must be unique")
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("capacity fraction must lie in [0, 1]")
    digests = [hashlib.sha256(key.encode("utf-8")).hexdigest() for key in keys]
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), digests[i], keys[i]))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:math.floor(fraction * len(scores))]] = True
    return selected


def seed_mean_contrast(per_seed_values: Mapping, coefficients: Mapping[str, float]) -> float:

    if not per_seed_values or not coefficients:
        raise ValueError("contrast requires seeds and arm coefficients")
    if any(not math.isfinite(float(value)) for value in coefficients.values()):
        raise ValueError("contrast coefficients must be finite")
    differences = []
    for seed, arm_values in per_seed_values.items():
        missing = set(coefficients) - set(arm_values)
        if missing:
            raise ValueError(f"seed {seed} lacks contrast arms: {sorted(missing)}")
        terms = []
        for arm, coefficient in coefficients.items():
            value = arm_values[arm]
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"seed {seed} arm {arm} has undefined metric")
            terms.append(float(coefficient) * float(value))
        differences.append(math.fsum(terms))
    return math.fsum(differences) / len(differences)
