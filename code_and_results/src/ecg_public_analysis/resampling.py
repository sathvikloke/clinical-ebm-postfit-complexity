







from __future__ import annotations

import numpy as np
from scipy.special import expit


def _binary_vector(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must be a one-dimensional binary vector")
    return values.astype(np.float64, copy=False)


def _replicate_count(replicates: int) -> int:
    if isinstance(replicates, bool) or int(replicates) != replicates or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    return int(replicates)


def representative_weights(y, replicates: int = 10000, seed: int = 20261118):






    y = _binary_vector(y, "y")
    if not len(y):
        raise ValueError("cannot resample an empty population")
    replicates = _replicate_count(replicates)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    result = np.empty((replicates, len(y)), dtype=np.int32)
    for i in range(replicates):
        pos = rng.choice(positive, size=len(positive), replace=True)
        neg = rng.choice(negative, size=len(negative), replace=True)
        result[i] = np.bincount(np.concatenate([pos, neg]), minlength=len(y))
    return result


def cluster_weights(patient_keys, replicates: int = 10000, seed: int = 20261118):






    keys = np.asarray(patient_keys)
    if keys.ndim != 1 or not len(keys):
        raise ValueError("patient_keys must be a nonempty one-dimensional vector")
    if not all(isinstance(x, (str, np.str_)) and x for x in keys):
        raise ValueError("patient keys must be nonempty strings")
    replicates = _replicate_count(replicates)
    unique, inverse = np.unique(keys, return_inverse=True)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1])))
    result = np.empty((replicates, len(keys)), dtype=np.int32)
    for i in range(replicates):
        draws = rng.integers(0, len(unique), size=len(unique))
        counts = np.bincount(draws, minlength=len(unique))
        result[i] = counts[inverse]
    return result


def _divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    output = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def weighted_metric_batches(
    y,
    logits,
    weights,
    decisions=None,
    probabilities=None,
    batch_size: int = 128,
):











    y = _binary_vector(y, "y")
    z = np.asarray(logits, dtype=np.float64)
    w_all = np.asarray(weights)
    if z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all():
        raise ValueError("logits must be finite and match y")
    if not len(y):
        raise ValueError("cannot calculate metrics on an empty population")
    if w_all.ndim != 2 or w_all.shape[1] != len(y):
        raise ValueError("weights must have shape (replicates, observations)")
    if not np.isfinite(w_all).all() or (w_all < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    batch_size = int(batch_size)
    p = expit(z) if probabilities is None else np.asarray(probabilities, dtype=np.float64)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite, in [0,1], and match y")
    d = None if decisions is None else _binary_vector(decisions, "decisions")
    if d is not None and d.shape != y.shape:
        raise ValueError("decisions must match y")

    names = ["pauc", "auroc", "ap", "brier", "bce"]
    if d is not None:
        names += ["sensitivity", "specificity", "ppv", "npv", "flag_fraction",
                  "tp", "fp", "tn", "fn"]
    output = {name: np.full(len(w_all), np.nan, dtype=np.float64) for name in names}
    order = np.argsort(-z, kind="stable")
    sorted_scores = z[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    sorted_y = y[order]
    brier = (p - y) ** 2
    bce = np.logaddexp(0.0, z) - y * z
    max_fpr = 0.10

    for start in range(0, len(w_all), batch_size):
        stop = min(start + batch_size, len(w_all))
        w = np.asarray(w_all[start:stop], dtype=np.float64)


        ordered_weights = np.ascontiguousarray(w[:, order])
        tp = np.ascontiguousarray(np.cumsum(ordered_weights * sorted_y, axis=1)[:, ends])
        fp = np.ascontiguousarray(np.cumsum(ordered_weights * (1.0 - sorted_y), axis=1)[:, ends])
        positives, negatives = tp[:, -1], fp[:, -1]
        totals = positives + negatives
        tpr = _divide(tp, positives[:, None])
        fpr = _divide(fp, negatives[:, None])
        previous_tpr = np.concatenate([np.zeros((len(w), 1)), tpr[:, :-1]], axis=1)
        previous_fpr = np.concatenate([np.zeros((len(w), 1)), fpr[:, :-1]], axis=1)
        width = fpr - previous_fpr
        output["auroc"][start:stop] = np.sum(width * (previous_tpr + tpr) * 0.5, axis=1)



        clipped_width = np.minimum(np.maximum(max_fpr - previous_fpr, 0.0), width)
        fraction = np.zeros_like(width)
        np.divide(clipped_width, width, out=fraction, where=width > 0)
        upper_tpr = previous_tpr + (tpr - previous_tpr) * fraction
        partial = np.sum(clipped_width * (previous_tpr + upper_tpr) * 0.5, axis=1)
        minimum_area = 0.5 * max_fpr**2
        output["pauc"][start:stop] = 0.5 * (1.0 + (partial - minimum_area) / (max_fpr - minimum_area))


        precision = np.zeros_like(tp)
        np.divide(tp, tp + fp, out=precision, where=(tp + fp) > 0)
        recall_increment = np.diff(tp, prepend=np.zeros((len(w), 1)), axis=1)
        output["ap"][start:stop] = _divide(np.sum(recall_increment * precision, axis=1), positives)
        output["brier"][start:stop] = _divide(np.einsum("ij,j->i", w, brier), totals)
        output["bce"][start:stop] = _divide(np.einsum("ij,j->i", w, bce), totals)

        if d is not None:
            true_positive = np.einsum("ij,j->i", w, y * d)
            false_positive = np.einsum("ij,j->i", w, (1.0 - y) * d)
            false_negative = positives - true_positive
            true_negative = negatives - false_positive
            selected = true_positive + false_positive
            values = {
                "tp": true_positive, "fp": false_positive,
                "tn": true_negative, "fn": false_negative,
                "sensitivity": _divide(true_positive, positives),
                "specificity": _divide(true_negative, negatives),
                "ppv": _divide(true_positive, selected),
                "npv": _divide(true_negative, totals - selected),
                "flag_fraction": _divide(selected, totals),
            }
            for name, value in values.items():
                output[name][start:stop] = value
    return output
