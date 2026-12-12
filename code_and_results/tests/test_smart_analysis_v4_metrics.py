

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ecg_smart_analysis_v4.metrics import (
    BCE_EPS, BOOTSTRAP_SEED, METRIC_NAMES, evaluate_many, evaluate_prepared,
    iter_cluster_bootstrap_weights, mean_repeat_differences, metric_values,
    prepare_scores, summarize_bootstrap,
)


def sklearn_reference(y, p, w):
    clipped = np.clip(p, BCE_EPS, 1 - BCE_EPS)
    return np.array([
        roc_auc_score(y, p, sample_weight=w, max_fpr=0.10),
        average_precision_score(y, p, sample_weight=w),
        roc_auc_score(y, p, sample_weight=w),
        log_loss(y, clipped, sample_weight=w, labels=[0, 1]),
        brier_score_loss(y, p, sample_weight=w),
    ])


@pytest.mark.parametrize("kind", ["continuous", "tied", "constant", "binary", "perfect", "reversed"])
def test_all_metrics_match_sklearn_across_frequency_draws(kind):
    rng = np.random.default_rng(812)
    y = rng.integers(2, size=101)
    p = rng.random(len(y))
    if kind == "tied":
        p = np.round(p, 1)
    elif kind == "constant":
        p[:] = 0.37
    elif kind == "binary":
        p = (p > 0.6).astype(float)
    elif kind == "perfect":
        p = y.astype(float)
    elif kind == "reversed":
        p = 1.0 - y
    weights = rng.integers(0, 6, size=(31, len(y)))
    prepared = prepare_scores(y, p)
    actual = evaluate_many(prepared, weights)
    reference = np.array([sklearn_reference(y, p, w) for w in weights])
    np.testing.assert_allclose(actual, reference, atol=3e-14, rtol=3e-14)
    np.testing.assert_allclose(list(evaluate_prepared(prepared).values()), sklearn_reference(y, p, np.ones(len(y))), atol=3e-14)


def test_explicit_row_replication_matches_frequency_weights():
    y = np.array([0, 1, 1, 0, 1, 0, 0])
    p = np.array([0.2, 0.2, 0.9, 0.2, 0.8, 1.0, 0.0])
    weights = np.array([2, 3, 0, 1, 4, 1, 2])
    repeated = np.repeat(np.arange(len(y)), weights)
    np.testing.assert_allclose(
        list(metric_values(y, p, weights).values()),
        sklearn_reference(y[repeated], p[repeated], np.ones(len(repeated))),
        atol=3e-14,
    )


def test_sparse_small_samples_match_sklearn_including_empty_tie_groups():
    rng = np.random.default_rng(4903)
    checked = 0
    for _ in range(400):
        n = int(rng.integers(2, 12))
        y = rng.integers(2, size=n)
        p = rng.integers(5, size=n) / 4
        weights = rng.integers(4, size=n)
        if not (np.dot(weights, y) and np.dot(weights, 1 - y)):
            continue
        actual = list(metric_values(y, p, weights).values())
        np.testing.assert_allclose(actual, sklearn_reference(y, p, weights), atol=3e-14, rtol=3e-14)
        checked += 1
    assert checked > 200


def test_fractional_weights_and_roc_boundary_vertical_sections():

    y = np.r_[0, 0, 1, 1, np.zeros(18), 1, 0]
    p = np.r_[0.99, 0.98, 0.97, 0.96, np.linspace(0.2, 0.8, 18), 0.0, 1.0]
    w = np.r_[np.ones(24)]
    w[-1] = 0
    for weights in [w, w * 0.125, np.arange(len(y)) * 0.125]:
        np.testing.assert_allclose(list(metric_values(y, p, weights).values()), sklearn_reference(y, p, weights), atol=3e-14)
    full = evaluate_prepared(prepare_scores(y, p, max_fpr=1), w)
    assert full["pauc"] == pytest.approx(full["auroc"])


@pytest.mark.parametrize("y", [np.zeros(4), np.ones(4)])
def test_class_absence_is_explicit_and_proper_scores_remain_defined(y):
    result = metric_values(y, np.linspace(0.1, 0.9, len(y)))
    assert all(result[name] is None for name in ("pauc", "ap", "auroc"))
    assert all(np.isfinite(result[name]) for name in ("bce", "brier"))


def test_zero_weight_class_empty_draw_and_empty_input():
    prepared = prepare_scores([0, 1], [0.1, 0.9])
    values = evaluate_many(prepared, [[0, 2], [3, 0], [0, 0]])
    assert np.isnan(values[:, :3]).all()
    assert np.isfinite(values[:2, 3:]).all()
    assert np.isnan(values[2]).all()
    assert set(evaluate_prepared(prepare_scores([], [])).values()) == {None}
    assert evaluate_many(prepared, np.empty((0, 2))).shape == (0, 5)


def test_bce_clips_only_probability_loss_brier_uses_original_probability():
    result = metric_values([0, 1], [1, 0])
    expected = -0.5 * (np.log1p(-(1 - BCE_EPS)) + np.log(BCE_EPS))
    assert result["bce"] == pytest.approx(expected, abs=1e-14)
    assert result["brier"] == 1
    assert result["auroc"] == 0
    assert tuple(result) == METRIC_NAMES


@pytest.mark.parametrize("y,p", [([0, 2], [0, 1]), ([0, np.nan], [0, 1]), ([0, 1], [-0.1, 1]), ([0, 1], [0, np.inf]), ([0, 1], [0]), ([[0, 1]], [[0, 1]])])
def test_bad_inputs_raise(y, p):
    with pytest.raises(ValueError):
        prepare_scores(y, p)


@pytest.mark.parametrize("weights", [[-1, 2], [np.nan, 1], [np.inf, 1], [1], [[1, 2]]])
def test_bad_single_draw_weights_raise(weights):
    with pytest.raises(ValueError):
        evaluate_prepared(prepare_scores([0, 1], [0.2, 0.8]), weights)


def test_preparation_is_immutable_and_copied_from_caller():
    y, p = np.array([0, 1]), np.array([0.1, 0.9])
    prepared = prepare_scores(y, p)
    baseline = evaluate_prepared(prepared)
    y[:] = 0
    p[:] = 0
    assert evaluate_prepared(prepared) == baseline
    with pytest.raises(ValueError):
        prepared.losses[0] = 0


def synthetic_clusters():

    groups = np.array(["p1", "p1", "p2", "n1", "n2", "n2", "n2", "m1", "m1", "m2", "m2", "m2"])
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1])
    return y, groups


def test_bootstrap_preserves_whole_clusters_and_stratum_cluster_counts():
    y, groups = synthetic_clusters()
    draws = np.concatenate(list(iter_cluster_bootstrap_weights(y, groups, n_draws=113, chunk_size=17)))
    assert draws.shape == (113, len(y))
    assert draws.dtype == np.int32
    assert (draws >= 0).all()
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        assert (draws[:, rows] == draws[:, rows[:1]]).all()
    for representatives in [[0, 2], [3, 4], [7, 9]]:
        assert (draws[:, representatives].sum(axis=1) == 2).all()
    assert np.unique(draws.sum(axis=1)).size > 1
    assert ((draws * y).sum(axis=1) > 0).all()
    assert ((draws * (1 - y)).sum(axis=1) > 0).all()


def test_bootstrap_is_reproducible_chunk_independent_and_uses_frozen_seed():
    y, groups = synthetic_clusters()
    def materialize(**kw):
        return np.concatenate(list(iter_cluster_bootstrap_weights(y, groups, n_draws=51, **kw)))
    baseline = materialize(chunk_size=1)
    np.testing.assert_array_equal(baseline, materialize(chunk_size=9))
    np.testing.assert_array_equal(baseline, materialize(chunk_size=100, seed=BOOTSTRAP_SEED))
    assert not np.array_equal(baseline, materialize(seed=BOOTSTRAP_SEED + 1))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    reference = []
    for _ in range(51):
        counts = np.concatenate([np.bincount(rng.integers(2, size=2), minlength=2) for _ in range(3)])
        reference.append(counts[[0, 0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5]])
    np.testing.assert_array_equal(baseline, reference)


@pytest.mark.parametrize("y,groups", [([1, 1], ["a", "b"]), ([0, 0], ["a", "a"]), ([0, 1], ["mixed", "mixed"])])
def test_empty_bootstrap_strata_are_valid(y, groups):
    draws = np.concatenate(list(iter_cluster_bootstrap_weights(y, groups, n_draws=3)))
    assert draws.shape == (3, 2)
    assert (draws.sum(axis=1) == 2).all()


@pytest.mark.parametrize("y,groups", [([], []), ([0, 1], ["a"]), ([0, 1], ["a", None]), ([0, 1], ["a", float("nan")])])
def test_invalid_cluster_identifiers_raise(y, groups):
    with pytest.raises(ValueError):
        list(iter_cluster_bootstrap_weights(y, groups, n_draws=1))


def test_repeat_contrast_uses_mean_of_three_metrics_and_propagates_undefined():
    candidate = np.array([[0.9, 0.1], [0.6, np.nan], [0.3, 0.5]])
    comparator = np.array([[0.4, 0.3], [0.5, 0.5], [0.9, 0.7]])
    result = mean_repeat_differences(candidate, comparator)
    assert result[0] == pytest.approx(0)
    assert np.isnan(result[1])
    np.testing.assert_allclose(result, mean_repeat_differences(candidate.T, comparator.T, repeat_axis=1))
    with pytest.raises(ValueError, match="exactly three"):
        mean_repeat_differences(candidate[:2], comparator[:2])


def test_mean_repeat_auc_is_not_auc_of_ensemble_predictions():
    y = np.array([0, 0, 1, 1])
    candidate_predictions = np.array([[0.7, 0.1, 0.8, 0.2], [0.1, 0.7, 0.2, 0.8], [0.5, 0.5, 0.5, 0.5]])
    comparator_predictions = np.full((3, 4), 0.5)
    candidate = [metric_values(y, p)["auroc"] for p in candidate_predictions]
    comparator = [metric_values(y, p)["auroc"] for p in comparator_predictions]
    mean_difference = mean_repeat_differences(candidate, comparator)
    ensemble_difference = roc_auc_score(y, candidate_predictions.mean(axis=0)) - 0.5
    assert mean_difference == pytest.approx(1 / 6)
    assert ensemble_difference != pytest.approx(mean_difference)


def test_percentile_summary_keeps_original_point_counts_reasons_and_linear_quantiles():
    draws = np.array([-4.0, -1.0, np.nan, 2.0, 9.0, np.inf])
    summary = summarize_bootstrap(draws, observed=0.123, minimum_valid=4, invalid_reasons=[None, None, "positive_class_absent", None, None, "nonfinite_repeat"])
    assert summary["observed"] == 0.123
    assert summary["n_draws"] == 6 and summary["n_valid"] == 4 and summary["n_invalid"] == 2
    expected = np.quantile([-4, -1, 2, 9], [0.025, 0.975], method="linear")
    np.testing.assert_array_equal([summary["ci_lower"], summary["ci_upper"]], expected)
    assert summary["inferential_decision_eligible"] is True
    assert summary["invalid_draws"] == [{"draw": 2, "reason": "positive_class_absent"}, {"draw": 5, "reason": "nonfinite_repeat"}]


def test_exact_9900_draw_gate_and_no_missing_repeat_omission():
    draws = np.r_[np.ones(9900), np.full(100, np.nan)]
    assert summarize_bootstrap(draws, 1)["inferential_decision_eligible"] is True
    draws[0] = np.nan
    summary = summarize_bootstrap(draws, 1)
    assert summary["n_valid"] == 9899
    assert summary["inferential_decision_eligible"] is False
    assert len(summary["invalid_draws"]) == 101
    assert summarize_bootstrap(np.ones(10_000), None)["inferential_decision_eligible"] is False
    empty = summarize_bootstrap([np.nan, np.nan], None)
    assert empty["ci_lower"] is None and empty["ci_upper"] is None
