






from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import operator

import numpy as np


METRIC_NAMES = ("pauc", "ap", "auroc", "bce", "brier")
BCE_EPS = 1e-15
PAUC_MAX_FPR = 0.10
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2026112901


def _outcomes(y) -> np.ndarray:
    values = np.asarray(y, dtype=np.float64)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise ValueError("outcomes must be a one-dimensional binary 0/1 array")
    return values


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PreparedScores:


    order: np.ndarray
    group_starts: np.ndarray
    sorted_outcomes: np.ndarray
    losses: np.ndarray
    max_fpr: float

    @property
    def n_rows(self) -> int:
        return len(self.order)


def prepare_scores(y, scores, *, max_fpr: float = PAUC_MAX_FPR) -> PreparedScores:






    outcomes = _outcomes(y)
    probability = np.asarray(scores, dtype=np.float64)
    if probability.ndim != 1 or probability.shape != outcomes.shape:
        raise ValueError("probabilities must have the same one-dimensional shape as outcomes")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("probabilities must be finite and within [0, 1]")
    if not np.isfinite(max_fpr) or not 0 < max_fpr <= 1:
        raise ValueError("max_fpr must be in (0, 1]")
    order = np.argsort(probability, kind="mergesort")[::-1].copy()
    sorted_probability = probability[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_probability)) + 1].astype(np.intp)
    if not outcomes.size:
        starts = np.empty(0, dtype=np.intp)
    clipped = np.clip(probability, BCE_EPS, 1 - BCE_EPS)
    losses = np.column_stack((
        -(outcomes * np.log(clipped) + (1 - outcomes) * np.log1p(-clipped)),
        np.square(probability - outcomes),
    ))
    return PreparedScores(
        _readonly(order), _readonly(starts), _readonly(outcomes[order].copy()),
        _readonly(losses), float(max_fpr),
    )


def _weight_matrix(weights, n_rows: int) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != n_rows:
        raise ValueError("weights must have shape (draws, rows)")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    return values


def evaluate_many(prepared: PreparedScores, weights) -> np.ndarray:







    weight = _weight_matrix(weights, prepared.n_rows)
    result = np.full((len(weight), len(METRIC_NAMES)), np.nan, dtype=np.float64)
    if not prepared.n_rows or not len(weight):
        return result

    sorted_weight = weight[:, prepared.order]
    positives = np.add.reduceat(
        sorted_weight * prepared.sorted_outcomes, prepared.group_starts, axis=1
    )
    negatives = np.add.reduceat(
        sorted_weight * (1 - prepared.sorted_outcomes), prepared.group_starts, axis=1
    )
    tp = np.cumsum(positives, axis=1)
    fp = np.cumsum(negatives, axis=1)
    positive_total, negative_total = tp[:, -1], fp[:, -1]
    total = positive_total + negative_total
    nonempty = total > 0
    result[nonempty, 3:] = (weight[nonempty] @ prepared.losses) / total[nonempty, None]
    valid = (positive_total > 0) & (negative_total > 0)



    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    result[valid, 1] = np.sum(positives[valid] * precision[valid], axis=1) / positive_total[valid]


    area = np.cumsum(negatives * (tp - 0.5 * positives), axis=1)
    denominator = positive_total * negative_total
    result[valid, 2] = area[valid, -1] / denominator[valid]
    if prepared.max_fpr == 1:
        result[:, 0] = result[:, 2]
        return result



    rows = np.flatnonzero(valid)
    cut = prepared.max_fpr * negative_total[valid]
    crossing = np.argmax(fp[valid] > cut[:, None], axis=1)
    dx = negatives[rows, crossing]
    dy = positives[rows, crossing]
    x_before = fp[rows, crossing] - dx
    y_before = tp[rows, crossing] - dy
    area_before = area[rows, crossing] - dx * (y_before + 0.5 * dy)
    width = cut - x_before
    partial_area = (area_before + width * (y_before + 0.5 * dy * width / dx)) / denominator[valid]
    min_area = 0.5 * prepared.max_fpr**2
    result[valid, 0] = 0.5 * (1 + (partial_area - min_area) / (prepared.max_fpr - min_area))
    return result


def evaluate_prepared(prepared: PreparedScores, weights=None) -> dict[str, float | None]:

    weight = np.ones(prepared.n_rows) if weights is None else np.asarray(weights, dtype=np.float64)
    if weight.ndim != 1 or len(weight) != prepared.n_rows:
        raise ValueError("weights must be a one-dimensional array matching the prepared rows")
    values = evaluate_many(prepared, weight[None, :])[0]
    return {name: float(value) if np.isfinite(value) else None for name, value in zip(METRIC_NAMES, values)}


def metric_values(y, scores, weights=None) -> dict[str, float | None]:

    return evaluate_prepared(prepare_scores(y, scores), weights)


def _cluster_structure(y, groups) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    outcomes = _outcomes(y)
    group_values = np.asarray(groups, dtype=object)
    if group_values.ndim != 1 or group_values.shape != outcomes.shape or not len(outcomes):
        raise ValueError("groups must be a nonempty one-dimensional array matching outcomes")
    lookup = {}
    inverse = np.empty(len(outcomes), dtype=np.intp)
    for row, value in enumerate(group_values):
        if value is None:
            raise ValueError("cluster IDs cannot be missing")
        try:
            if value != value:
                raise ValueError("cluster IDs cannot be missing")
            inverse[row] = lookup.setdefault(value, len(lookup))
        except TypeError as exc:
            raise ValueError("cluster IDs must be hashable, nonmissing scalars") from exc
    counts = np.bincount(inverse)
    positive_counts = np.bincount(inverse, weights=outcomes)


    strata = (
        np.flatnonzero(positive_counts == counts),
        np.flatnonzero(positive_counts == 0),
        np.flatnonzero((positive_counts > 0) & (positive_counts < counts)),
    )
    return inverse, strata


def iter_cluster_bootstrap_weights(
    y, groups, *, n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED, chunk_size: int = 128,
) -> Iterator[np.ndarray]:









    n_draws = _positive_integer(n_draws, "n_draws")
    chunk_size = _positive_integer(chunk_size, "chunk_size")
    inverse, strata = _cluster_structure(y, groups)
    n_clusters = sum(len(stratum) for stratum in strata)
    if n_clusters > np.iinfo(np.int32).max:
        raise ValueError("too many clusters for int32 multiplicities")
    rng = np.random.default_rng(seed)
    for start in range(0, n_draws, chunk_size):
        cluster_weights = np.zeros((min(chunk_size, n_draws - start), n_clusters), dtype=np.int32)
        for draw in range(len(cluster_weights)):
            for stratum in strata:
                count = len(stratum)
                if count:
                    choices = rng.integers(count, size=count)
                    cluster_weights[draw, stratum] = np.bincount(choices, minlength=count)
        yield cluster_weights[:, inverse]


def mean_repeat_differences(candidate, comparator, *, repeat_axis: int = 0) -> np.ndarray:





    left, right = np.asarray(candidate, dtype=np.float64), np.asarray(comparator, dtype=np.float64)
    if left.shape != right.shape or left.ndim == 0:
        raise ValueError("candidate/comparator metrics must have matching non-scalar shapes")
    try:
        repeat_count = left.shape[repeat_axis]
    except IndexError as exc:
        raise ValueError("repeat_axis is outside the metric array") from exc
    if repeat_count != 3:
        raise ValueError("the frozen estimand requires exactly three matched repeats")
    with np.errstate(invalid="ignore"):
        difference = left - right
    difference = np.where(np.isfinite(left) & np.isfinite(right), difference, np.nan)
    return np.mean(difference, axis=repeat_axis)


def summarize_bootstrap(
    draw_values, observed: float | None, *, minimum_valid: int = 9900,
    invalid_reasons: Sequence[str | None] | None = None,
) -> dict:








    values = np.asarray(draw_values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("draw_values must be one-dimensional")
    minimum_valid = _positive_integer(minimum_valid, "minimum_valid")
    if invalid_reasons is not None and len(invalid_reasons) != len(values):
        raise ValueError("invalid_reasons must match every draw")
    defined = np.isfinite(values)
    valid_count = int(defined.sum())
    point = None if observed is None or not np.isfinite(observed) else float(observed)
    bounds = np.quantile(values[defined], [0.025, 0.975], method="linear") if valid_count else [None, None]
    invalid = []
    for index in np.flatnonzero(~defined):
        reason = invalid_reasons[index] if invalid_reasons is not None else None
        invalid.append({"draw": int(index), "reason": reason or "nonfinite_metric_or_paired_repeat"})
    return {
        "observed": point,
        "ci_lower": None if bounds[0] is None else float(bounds[0]),
        "ci_upper": None if bounds[1] is None else float(bounds[1]),
        "n_draws": len(values), "n_valid": valid_count, "n_invalid": len(invalid),
        "minimum_valid": minimum_valid,
        "inferential_decision_eligible": point is not None and valid_count >= minimum_valid,
        "interval_conditional_on_defined": True, "quantile_method": "linear",
        "invalid_draws": invalid,
    }
