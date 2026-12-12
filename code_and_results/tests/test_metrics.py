

import hashlib
import json

import numpy as np
import pytest

from ecg_as.metrics import evaluate_predictions, paired_bootstrap, select_referrals


def identities(n):
    return np.asarray([json.dumps(["synthetic", f"p{i}", f"r{i}"]) for i in range(n)])


def test_hand_calculated_metrics():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    scores = np.arange(0.95, 0, -0.1)
    result = evaluate_predictions(y, scores, identities(10))
    assert result["N"] == 10
    assert result["n_positive"] == 5
    assert result["selected_count"] == 2
    assert result["selected_positive"] == 1
    assert result["primary_sensitivity"] == pytest.approx(1 / 5)
    assert result["sensitivity_at_referral_fraction"] == pytest.approx(1 / 5)
    assert result["precision"] == pytest.approx(1 / 2)
    assert result["auroc"] == pytest.approx(15 / 25)
    assert result["auprc"] == pytest.approx((1 + 2 / 3 + 3 / 5 + 4 / 7 + 5 / 9) / 5)
    assert result["brier"] == pytest.approx(sum((p - label) ** 2 for p, label in zip(scores, y)) / 10)
    expected_loss = -sum(np.log(p if label else 1 - p) for p, label in zip(scores, y)) / 10
    assert result["log_loss"] == pytest.approx(expected_loss)
    assert sum(row["N"] for row in result["calibration"]["bins"]) == 10
    json.dumps(result, allow_nan=False)


def test_subgroups_reuse_global_selection_and_known_denominators():
    y = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    scores = np.arange(0.95, 0, -0.1)
    ef = [35, 60, 50, 49, 55, np.nan, 30, np.nan, 65, 70]
    severe = [1, -1, 0, 0, 1, 0, np.nan, 0, 0, 0]
    groups = evaluate_predictions(y, scores, identities(10), ef, severe)["subgroups"]
    assert groups["preserved_ef"]["N"] == 5
    assert groups["preserved_ef"]["n_positive"] == 3
    assert groups["preserved_ef"]["sensitivity"] == 0
    assert groups["reduced_ef"]["sensitivity"] == 0.5
    assert groups["unknown_ef"]["N"] == 2
    assert groups["unknown_ef"]["sensitivity"] is None
    assert groups["severe_as"]["N"] == 8
    assert groups["severe_as"]["n_positive"] == 2
    assert groups["severe_as"]["capture"] == 0.5
    assert groups["low_ef"]["N"] == 8
    assert groups["low_ef"]["n_positive"] == 2
    assert groups["low_ef"]["capture"] == 0.5


def test_low_ef_capture_includes_primary_as_negatives():
    result = evaluate_predictions([0, 1, 0, 1, 0], [1, .8, .6, .4, .2], identities(5),
                                  ef=[35, 50, 20, 40, np.nan])
    assert result["primary_sensitivity"] == 0
    assert result["subgroups"]["low_ef"]["capture"] == 0.5


def test_ties_use_stable_hash_and_survive_permutation():
    ids = identities(11)
    scores = np.full(11, 0.5)
    selected = select_referrals(scores, ids)
    expected_ids = sorted(ids, key=lambda value: hashlib.sha256(value.encode()).hexdigest())[:2]
    assert set(ids[selected]) == set(expected_ids)
    permutation = np.array([9, 3, 1, 10, 5, 6, 0, 8, 2, 7, 4])
    permuted = select_referrals(scores[permutation], ids[permutation])
    assert set(ids[permutation][permuted]) == set(expected_ids)
    assert selected.dtype == bool


def test_tied_auroc_and_average_precision_are_tie_aware():
    result = evaluate_predictions([1, 0, 1, 0, 0], np.full(5, .5), identities(5))
    assert result["auroc"] == .5
    assert result["auprc"] == .4


def test_unknown_as_rows_excluded_before_ranking():
    y = [1, 0, 1, 0, 0, -1, np.nan]
    scores = [.8, .7, .6, .5, .4, 1, .99]
    ids = identities(7)
    result = evaluate_predictions(y, scores, ids)
    assert result["N"] == 5
    assert result["n_unknown_as_excluded"] == 2
    assert result["selected_count"] == 1
    assert result["primary_sensitivity"] == .5
    expected = evaluate_predictions(y[:5], scores[:5], ids[:5])
    for key in ["primary_sensitivity", "auroc", "auprc", "brier", "log_loss"]:
        assert result[key] == expected[key]


@pytest.mark.parametrize("labels,expected_sensitivity,expected_ap", [
    ([0] * 5, None, None),
    ([1] * 5, .2, 1.0),
])
def test_single_class_cohort_is_json_safe(labels, expected_sensitivity, expected_ap):
    result = evaluate_predictions(labels, [0, .25, .5, .75, 1], identities(5))
    assert result["primary_sensitivity"] == expected_sensitivity
    assert result["auroc"] is None
    assert result["auprc"] == expected_ap
    assert np.isfinite(result["log_loss"])
    assert result["calibration"]["bins"][0]["N"] == 1
    assert result["calibration"]["bins"][-1]["N"] == 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("n,fraction", [(0, .2), (4, .2), (10, 0), (10, 1.1), (10, np.nan)])
def test_invalid_selection_capacity_rejected(n, fraction):
    with pytest.raises(ValueError):
        select_referrals(np.ones(n), identities(n), fraction=fraction)


def test_unknown_labels_cannot_supply_minimum_capacity():
    with pytest.raises(ValueError, match="eligible N"):
        evaluate_predictions([1, 0, 0, 0, -1], np.full(5, .5), identities(5))


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_rejected(bad_score):
    with pytest.raises(ValueError, match="finite"):
        select_referrals([.1, .2, .3, .4, bad_score], identities(5))


def test_unique_string_ids_and_probability_contract_enforced():
    with pytest.raises(ValueError, match="unique"):
        select_referrals(np.ones(5), ["same"] * 5)
    with pytest.raises(ValueError, match="strings"):
        select_referrals(np.ones(5), np.arange(5))
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_predictions([1, 0, 0, 0, 0], [2, .2, .3, .4, .5], identities(5))
    with pytest.raises(ValueError, match="y must contain"):
        evaluate_predictions([2, 0, 0, 0, 0], np.full(5, .5), identities(5))
    with pytest.raises(ValueError, match="ef must contain"):
        evaluate_predictions([1, 0, 0, 0, 0], np.full(5, .5), identities(5), ef=[-1] * 5)


def seed_fixture():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores_a = np.array([[.99, .98, .01, .01, .01, .01, .01, .01, .01, .01],
                         [.01, .02, .90, .80, .01, .01, .01, .01, .01, .01]])
    scores_b = np.array([[.9, .01, .8, .02, .02, .02, .02, .02, .02, .02]] * 2)
    return y, scores_a, scores_b, identities(10)


def bootstrap_reference(y, scores_a, scores_b, ids, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    deltas = []
    invalid = 0
    for _ in range(n_bootstrap):
        draw = rng.integers(0, len(y), size=len(y))
        labels = y[draw]
        if not labels.sum():
            invalid += 1
            continue
        draw_ids = [json.dumps([str(ids[index]), position], separators=(",", ":"))
                    for position, index in enumerate(draw)]
        seed_delta = []
        for a, b in zip(scores_a, scores_b):
            ma = select_referrals(a[draw], draw_ids)
            mb = select_referrals(b[draw], draw_ids)
            seed_delta.append((labels[ma].sum() - labels[mb].sum()) / labels.sum())
        deltas.append(np.mean(seed_delta))
    return np.quantile(deltas, [.025, .975]).tolist(), invalid


def test_bootstrap_is_reproducible_paired_and_averages_seed_metrics():
    y, a, b, ids = seed_fixture()
    result = paired_bootstrap(y, a, b, ids, n_bootstrap=80, seed=2030)
    repeated = paired_bootstrap(y, a, b, ids, n_bootstrap=80, seed=2030)
    assert result == repeated
    assert result["observed_delta"] == 0
    assert result["mean_sensitivity_a"] == .5
    assert result["seed_deltas"] == [.5, -.5]
    assert result["seed_range"] == [-.5, .5]

    mean_score_delta = (evaluate_predictions(y, a.mean(axis=0), ids)["primary_sensitivity"] -
                        evaluate_predictions(y, b.mean(axis=0), ids)["primary_sensitivity"])
    assert mean_score_delta == .5
    expected_ci, expected_invalid = bootstrap_reference(y, a, b, ids, 80, 2030)
    assert result["ci95"] == pytest.approx(expected_ci)
    assert result["n_invalid_zero_positive"] == expected_invalid
    assert result["n_valid"] + result["n_invalid_zero_positive"] == 80
    json.dumps(result, allow_nan=False)


def test_identical_models_with_ties_have_zero_bootstrap_difference():
    y = [1, 0, 0, 0, 0]
    scores = [.5] * 5
    result = paired_bootstrap(y, scores, scores, identities(5), n_bootstrap=100)
    assert result["observed_delta"] == 0
    assert result["ci95"] == [0, 0]
    assert result["n_invalid_zero_positive"] > 0
    assert result["n_seeds"] == 1


def test_bootstrap_excludes_unknown_labels_before_sampling():
    y, a, b, ids = seed_fixture()
    expected = paired_bootstrap(y, a, b, ids, n_bootstrap=50)
    result = paired_bootstrap(np.r_[y, -1, np.nan],
                              np.c_[a, np.ones((2, 2))], np.c_[b, np.zeros((2, 2))],
                              identities(12), n_bootstrap=50)
    for key in ["N", "observed_delta", "ci95", "seed_deltas", "n_valid", "n_invalid_zero_positive"]:
        assert result[key] == expected[key]
    assert result["n_unknown_as_excluded"] == 2


def test_bootstrap_zero_events_has_no_interval_and_counts_all_invalid():
    result = paired_bootstrap([0] * 5, [.5] * 5, [.4] * 5, identities(5), n_bootstrap=20)
    assert result["observed_delta"] is None
    assert result["ci95"] == [None, None]
    assert result["seed_deltas"] == [None]
    assert result["seed_range"] == [None, None]
    assert result["n_valid"] == 0
    assert result["n_invalid_zero_positive"] == 20
    json.dumps(result, allow_nan=False)


def test_bootstrap_rejects_unpaired_seeds_and_bad_replicate_count():
    y, a, b, ids = seed_fixture()
    with pytest.raises(ValueError, match="paired seeds"):
        paired_bootstrap(y, a, b[0], ids)
    with pytest.raises(ValueError, match="positive integer"):
        paired_bootstrap(y, a, b, ids, n_bootstrap=0)
