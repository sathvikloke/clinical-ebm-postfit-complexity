

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_public_analysis.resampling import (
    cluster_weights,
    representative_weights,
    weighted_metric_batches,
)


def test_stratified_weights_are_exact_reproducible_and_keep_class_counts():
    y = np.array([1, 0, 0, 1, 0, 1, 0])
    w = representative_weights(y, replicates=20)
    assert w.dtype == np.int32
    np.testing.assert_array_equal(w, representative_weights(y, replicates=20))
    np.testing.assert_array_equal(w[:, y == 1].sum(axis=1), np.full(20, 3))
    np.testing.assert_array_equal(w[:, y == 0].sum(axis=1), np.full(20, 4))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(20261118)))
    draws = np.r_[rng.choice(np.flatnonzero(y), 3), rng.choice(np.flatnonzero(1-y), 4)]
    np.testing.assert_array_equal(w[0], np.bincount(draws, minlength=len(y)))


def test_cluster_weights_carry_records_and_use_separate_stream():
    keys = np.array(["p03", "p01", "p03", "p02", "p03"])
    w = cluster_weights(keys, replicates=30)
    np.testing.assert_array_equal(w[:, 0], w[:, 2])
    np.testing.assert_array_equal(w[:, 0], w[:, 4])
    np.testing.assert_array_equal(w[:, [1, 3, 0]].sum(axis=1), np.full(30, 3))
    np.testing.assert_array_equal(w, cluster_weights(keys, replicates=30))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261118, 1])))
    first = np.bincount(rng.integers(0, 3, 3), minlength=3)
    np.testing.assert_array_equal(w[0], first[[2, 0, 2, 1, 2]])


@pytest.mark.parametrize("seed", range(8))
def test_weighted_metrics_match_sklearn_with_ties_and_zero_weights(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=43)
    z = rng.integers(-3, 4, size=len(y)).astype(float)
    weights = rng.integers(0, 5, size=(27, len(y)))
    decisions = z > 0
    got = weighted_metric_batches(y, z, weights, decisions=decisions, batch_size=7)
    for i, w in enumerate(weights):
        for name, max_fpr in [("auroc", None), ("pauc", 0.10)]:
            expected = roc_auc_score(y, z, sample_weight=w, max_fpr=max_fpr)
            assert got[name][i] == pytest.approx(expected, abs=3e-15)
        expected = average_precision_score(y, z, sample_weight=w)
        assert got["ap"][i] == pytest.approx(expected, abs=3e-15)
        assert got["brier"][i] == pytest.approx(np.average((expit(z)-y)**2, weights=w))
        assert got["bce"][i] == pytest.approx(np.average(np.logaddexp(0, z)-y*z, weights=w))
        assert got["tp"][i] == np.sum(w * (y == 1) * decisions)
        assert got["fp"][i] == np.sum(w * (y == 0) * decisions)


@pytest.mark.parametrize("z", [
    np.array([0, 0, 0, 0, 0, 0]),
    np.array([-4, -2, -1, 0, 1, 3]),
    np.array([3, 1, 0, -1, -2, -4]),
    np.array([2, 2, 1, 1, 0, -1]),
])
def test_cutoff_interpolation_and_weighted_replication(z):
    y = np.array([0, 0, 1, 0, 1, 1])
    weights = np.array([[0, 9, 2, 3, 1, 0], [1, 1, 1, 1, 1, 1]])
    got = weighted_metric_batches(y, z, weights)
    for i, w in enumerate(weights):
        indices = np.repeat(np.arange(len(y)), w)
        assert got["pauc"][i] == pytest.approx(roc_auc_score(y[indices], z[indices], max_fpr=.1), abs=3e-15)
        assert got["auroc"][i] == pytest.approx(roc_auc_score(y[indices], z[indices]), abs=3e-15)
        assert got["ap"][i] == pytest.approx(average_precision_score(y[indices], z[indices]), abs=3e-15)


def test_undefined_denominators_and_single_class_loss():
    y = np.array([0, 0, 1, 1])
    z = np.array([-1000., 0., 0., 1000.])
    weights = np.array([[0, 0, 0, 0], [1, 2, 0, 0], [0, 0, 1, 2]])
    got = weighted_metric_batches(y, z, weights, decisions=[0, 0, 0, 0])
    for name in ("pauc", "auroc"):
        assert np.isnan(got[name]).all()
    assert np.isnan(got["ap"][0:2]).all()
    assert got["ap"][2] == 1
    assert np.isnan(got["bce"][0])
    assert np.isfinite(got["bce"][1:]).all()
    assert np.isnan(got["ppv"]).all()
    assert np.isnan(got["sensitivity"][1])
    assert got["sensitivity"][2] == 0
    assert got["specificity"][1] == 1


def test_batch_size_does_not_change_values():
    rng = np.random.default_rng(128)
    y = rng.integers(0, 2, 100)
    z = rng.normal(size=100)
    weights = representative_weights(y, replicates=23)
    one = weighted_metric_batches(y, z, weights, decisions=z > 0, batch_size=1)
    many = weighted_metric_batches(y, z, weights, decisions=z > 0, batch_size=128)
    for key in one:
        np.testing.assert_array_equal(one[key], many[key])


def test_fractional_weights_match_reference():
    y = np.array([0, 1, 0, 1, 1, 0])
    z = np.array([0, 1, 1, 2, 3, 3])
    weights = np.array([[.5, 0, 1.25, 3.1, .2, 1], [1, 2, 0, .1, .4, 3]])
    got = weighted_metric_batches(y, z, weights)
    for i, w in enumerate(weights):
        assert got["pauc"][i] == pytest.approx(roc_auc_score(y, z, sample_weight=w, max_fpr=.1), abs=3e-15)
        assert got["ap"][i] == pytest.approx(average_precision_score(y, z, sample_weight=w), abs=3e-15)


@pytest.mark.parametrize("bad", [
    dict(y=[0, 2], logits=[0, 1], weights=[[1, 1]]),
    dict(y=[0, 1], logits=[0, np.nan], weights=[[1, 1]]),
    dict(y=[0, 1], logits=[0, 1], weights=[[1, -1]]),
    dict(y=[0, 1], logits=[0, 1], weights=[[1, np.inf]]),
    dict(y=[0, 1], logits=[0, 1], weights=[[1, 1]], probabilities=[0, 2]),
    dict(y=[0, 1], logits=[0, 1], weights=[[1, 1]], batch_size=0),
])
def test_invalid_input_raises_instead_of_rejecting_a_bootstrap_draw(bad):
    with pytest.raises(ValueError):
        weighted_metric_batches(**bad)


def test_zero_replicates_and_invalid_key_types_rejected():
    with pytest.raises(ValueError):
        representative_weights([0, 1], replicates=0)
    with pytest.raises(ValueError):
        cluster_weights([1, 2])
    with pytest.raises(ValueError):
        cluster_weights(["", "a"])
