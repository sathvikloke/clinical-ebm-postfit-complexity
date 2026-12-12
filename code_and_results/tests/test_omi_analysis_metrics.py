

import hashlib

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_public_analysis.metrics import (
    calibration_bins, global_capacity_decisions, metric_values,
    seed_mean_contrast, validation_cutoff,
)


@pytest.mark.parametrize("scores, expected", [([0, 1, 2, 3], 1.0), ([0, 0, 0, 0], 0.5)])
def test_standardized_pauc_reference(scores, expected):
    assert metric_values([0, 0, 1, 1], scores)["pauc"] == expected


def test_cutoff_interpolation_and_ties_match_sklearn():
    y = np.array([0, 0, 0, 0, 0, 1, 1])
    score = np.array([3, 3, 1, 0, -1, 3, 2])
    got = metric_values(y, score)
    assert got["pauc"] == roc_auc_score(y, score, max_fpr=0.1)
    assert got["auroc"] == roc_auc_score(y, score)
    assert got["ap"] == average_precision_score(y, score)


def test_weighted_values_equal_explicit_record_replication():
    y = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([-2, 0.4, 0.4, 0.4, -0.8, 1.2])
    weights = np.array([2, 3, 0, 1, 4, 1])
    decisions = scores > 0.4
    observed = metric_values(y, scores, decisions=decisions, weights=weights)
    indices = np.repeat(np.arange(len(y)), weights)
    expected = metric_values(y[indices], scores[indices], decisions=decisions[indices])
    assert observed == pytest.approx(expected, abs=2e-15)


def test_weighted_single_class_ignores_zero_weight_other_class():
    scores = metric_values([0, 1], [2, -3], decisions=[1, 0], weights=[0, 2])
    assert scores["pauc"] is None and scores["auroc"] is None
    assert scores["ap"] == 1.0
    assert scores["sensitivity"] == 0.0
    assert scores["specificity"] is None
    assert scores["fn"] == 2.0


def test_extreme_logits_keep_true_bce_cost():
    good = metric_values([0, 1], [-1000.0, 1000.0])
    bad = metric_values([0, 1], [1000.0, -1000.0])
    assert good["bce"] == 0.0
    assert bad["bce"] == 1000.0
    assert bad["brier"] == 1.0


def test_threshold_reconstruction_and_strict_decision_ties():
    assert validation_cutoff(np.arange(10)) == 8
    assert validation_cutoff([2]) == 2
    assert validation_cutoff([2, 2, 2]) == 2
    scores = np.array([7, 8, 8, 9])
    decisions = scores > validation_cutoff(np.arange(10))
    assert decisions.tolist() == [False, False, False, True]
    got = metric_values([0, 0, 1, 1], scores, decisions=decisions)
    assert got["sensitivity"] == 0.5 and got["specificity"] == 1.0
    with pytest.raises(ValueError):
        validation_cutoff([])


@pytest.mark.parametrize("n", [1, 2, 3, 9, 10, 11, 19, 20, 99, 100])
def test_threshold_flags_at_most_floor_tenth_validation_negatives(n):
    scores = np.arange(n)
    assert (scores > validation_cutoff(scores)).sum() <= n // 10


def test_capacity_exact_quota_hash_ties_and_input_order_invariance():
    keys = ["001", "010", "00x", "04", "05", "06", "07", "08", "09", "10"]
    scores = np.zeros(10)
    selected = global_capacity_decisions(scores, keys, 0.2)
    expected = sorted(keys, key=lambda x: (hashlib.sha256(x.encode()).hexdigest(), x))[:2]
    assert set(np.array(keys)[selected]) == set(expected)
    permutation = np.arange(10)[::-1]
    reversed_selection = global_capacity_decisions(scores[permutation], np.array(keys)[permutation], 0.2)
    assert np.array_equal(reversed_selection, selected[permutation])
    assert global_capacity_decisions(scores[:3], keys[:3], 0.1).sum() == 0
    assert global_capacity_decisions(scores, keys, 1).all()


def test_capacity_prefers_score_before_hash_and_reuses_global_decisions():
    scores = np.arange(10, dtype=float)
    keys = [f"a{i}" for i in range(10)]
    policy = global_capacity_decisions(scores, keys, 0.2)
    assert np.flatnonzero(policy).tolist() == [8, 9]
    subgroup = np.arange(10) < 5
    assert policy[subgroup].sum() == 0
    assert global_capacity_decisions(scores[subgroup], np.array(keys)[subgroup], 0.2).sum() == 1


def test_calibration_bin_edges_and_weighted_event_accounting():
    probabilities = np.arange(11) / 10
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1])
    rows = calibration_bins(y, probabilities)
    assert [row["count"] for row in rows] == [1] * 9 + [2]
    assert rows[-1]["mean_probability"] == pytest.approx(0.95)
    assert sum(row["event_count"] for row in rows) == y.sum()
    w = np.array([0, 2, 1, 3, 0, 1, 1, 4, 1, 2, 1])
    weighted = calibration_bins(y, probabilities, w)
    assert sum(row["count"] for row in weighted) == w.sum()
    assert weighted[0]["mean_probability"] is None
    assert weighted[0]["event_fraction"] is None


def test_ece_is_exact_fixed_bin_absolute_error():
    got = metric_values([0, 1, 1, 0], [0, 0, 0, 0], probabilities=[0.0, 0.1, 0.9, 1.0])
    expected = 0.25 * 0 + 0.25 * 0.9 + 0.50 * abs(0.95 - 0.5)
    assert got["ece"] == pytest.approx(expected)


def test_empty_and_zero_total_weight_have_explicit_undefined_values():
    empty = metric_values([], [], decisions=[])
    assert all(empty[name] is None for name in ["pauc", "ap", "brier", "bce", "ece", "sensitivity", "specificity", "ppv", "npv", "flag_fraction"])
    assert all(empty[name] == 0 for name in ["tp", "fp", "tn", "fn"])
    assert all(value is None for value in metric_values([], []).values())
    zero = metric_values([0, 1], [1, 2], decisions=[1, 1], weights=[0, 0])
    assert zero == empty


def test_single_class_or_empty_policy_denominators_are_not_zero_filled():
    neg = metric_values([0, 0], [1, 2], decisions=[0, 0])
    assert neg["pauc"] is None and neg["ap"] is None
    assert neg["sensitivity"] is None and neg["ppv"] is None
    assert neg["specificity"] == 1.0 and neg["npv"] == 1.0
    assert neg["brier"] is not None
    no_policy = metric_values([0, 1], [-1, 1])
    assert no_policy["tp"] is None and no_policy["sensitivity"] is None


def test_mean_metric_contrast_is_not_metric_of_ensemble():
    y = np.array([0, 0, 1, 1])
    logits = [np.array([-2, -1, 1, 2]), np.array([0.2, 0.1, -0.1, -0.2]), np.array([0, 0, 0, 0])]
    values = {seed: {"M": roc_auc_score(y, z), "B": 0.5} for seed, z in zip([2027, 2028, 2029], logits)}
    contrast = seed_mean_contrast(values, {"M": 1, "B": -1})
    assert contrast == 0.0
    assert roc_auc_score(y, np.mean(logits, axis=0)) - 0.5 == 0.5
    assert seed_mean_contrast({1: {"F00": 1, "F01": 2, "F10": 3, "F11": 6}}, {"F11": 1, "F10": -1, "F01": -1, "F00": 1}) == 2


@pytest.mark.parametrize("values, coefficients", [({}, {"M": 1}), ({1: {"M": 1}}, {}), ({1: {"M": 1}}, {"B": -1}), ({1: {"M": None}}, {"M": 1}), ({1: {"M": np.nan}}, {"M": 1})])
def test_contrast_refuses_missing_or_undefined_arm(values, coefficients):
    with pytest.raises(ValueError):
        seed_mean_contrast(values, coefficients)


@pytest.mark.parametrize("kwargs", [
    {"y": [2], "logits": [0]},
    {"y": [0], "logits": [np.nan]},
    {"y": [0], "logits": [0, 1]},
    {"y": [0], "logits": [0], "weights": [-1]},
    {"y": [0], "logits": [0], "decisions": [2]},
    {"y": [0], "logits": [0], "probabilities": [1.1]},
])
def test_bad_metric_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        metric_values(**kwargs)


@pytest.mark.parametrize("keys, fraction", [([1, 2], .1), (["a", "a"], .1), (["a", "b"], -1), (["a", "b"], float("nan"))])
def test_bad_capacity_inputs_raise(keys, fraction):
    with pytest.raises(ValueError):
        global_capacity_decisions([0, 0], keys, fraction)
