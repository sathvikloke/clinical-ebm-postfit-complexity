import hashlib

import numpy as np
import pytest

from ecg_as.pairing import PairSampler


def fixture_sampler():
    return PairSampler(
        [1, 1, 1, 0, 0, 0, 1], [55, 45, 65, 54, 90, 55, np.nan],
        [10, 11, 10, 11, 30, 10, 10], ["a", "b", "a", "c", "d", "a", "e"],
        [True] * 7, record_ids=[f"r{i}" for i in range(7)],
    )


def test_conditional_positive_preference_calipers_same_patient_and_padding():
    sampler = fixture_sampler()
    pairs = sampler.sample([0, 1, 6], np.random.default_rng(5))
    assert np.array_equal(pairs["anchor"], [0, 1])
    assert pairs["positive"][0] == 1
    assert set(pairs["negative"][0][pairs["negative_mask"][0]]) == {3}
    assert set(pairs["negative"][1][pairs["negative_mask"][1]]) == {3, 5}
    assert np.all(pairs["negative"][~pairs["negative_mask"]] == -1)
    assert pairs["negative_mask"].sum() == 3
    for row, anchor in enumerate(pairs["anchor"]):
        others = np.r_[pairs["positive"][row], pairs["negative"][row][pairs["negative_mask"][row]]]
        assert np.all(sampler.patient_ids[others] != sampler.patient_ids[anchor])
    assert pairs["stats"]["incomplete_anchors"] == 1
    assert pairs["stats"]["coverage"] == pytest.approx(2 / 3)


def test_random_variants_and_fallback_are_distinct():
    sampler = fixture_sampler()
    random = sampler.sample([0], np.random.default_rng(2), mode="random")
    assert set(random["negative"][0][random["negative_mask"][0]]) == {3, 4}
    ablation = sampler.sample([0], np.random.default_rng(2), mode="random_positive")
    assert set(ablation["negative"][0][ablation["negative_mask"][0]]) == {3}
    fallback = PairSampler([1, 1, 0], [60, 60, 60], [10]*3, [0, 1, 2], [True]*3)
    result = fallback.sample([0], np.random.default_rng(1))
    assert result["positive"][0] == 1
    assert result["stats"]["positive_fallback"] == 1


def test_empty_pairs_unknown_labels_and_missing_positive_are_omitted():
    sampler = PairSampler([1, 0, np.nan], [60]*3, [10]*3, [0, 1, 2], [True]*3)
    result = sampler.sample([0, 2], np.random.default_rng(1))
    assert result["anchor"].shape == (0,)
    assert result["negative"].shape == (0, 4)
    assert result["negative_mask"].shape == (0, 4)
    assert result["stats"]["missing_positive"] == 1
    assert result["stats"]["incomplete_anchors"] == 1


def test_candidate_pool_matches_bruteforce_rectangular_filter_and_hash_ties():
    rng = np.random.default_rng(10)
    n = 250
    y = np.r_[1, np.zeros(n)]

    ef = np.r_[50, np.full(80, 61), rng.uniform(40, 60, n - 80)]
    wall = np.r_[10, np.full(80, 10), rng.uniform(7, 13, n - 80)]
    ef[100:160], wall[100:160] = 50, 10
    records = np.array([f"record-{i}" for i in range(n + 1)])
    patients = np.arange(n + 1)
    sampler = PairSampler(y, ef, wall, patients, np.ones(n+1, bool), records)
    candidates = np.flatnonzero((y == 0) & (abs(ef - 50) <= 10) & (abs(wall - 10) <= 3))
    d2 = ((ef[candidates] - 50) / 10)**2 + ((wall[candidates] - 10) / 3)**2
    hashes = [hashlib.sha256(r.encode()).hexdigest() for r in records[candidates]]
    expected = candidates[np.lexsort((candidates, hashes, d2))][:32]
    assert np.array_equal(sampler.negative_candidates(0), expected)
    order = rng.permutation(n + 1)
    reordered = PairSampler(y[order], ef[order], wall[order], patients[order], np.ones(n+1, bool), records[order])
    anchor = np.flatnonzero(order == 0)[0]
    assert np.array_equal(order[reordered.negative_candidates(anchor)], expected)


def test_tree_expands_past_nearer_candidates_outside_rectangular_caliper():
    y = np.r_[1, np.zeros(100)]
    ef = np.r_[50, np.full(90, 61), np.full(10, 59)]
    wall = np.r_[10, np.full(90, 10), np.full(10, 12.7)]
    sampler = PairSampler(y, ef, wall, np.arange(101), np.ones(101, bool))
    assert set(sampler.negative_candidates(0)) == set(range(91, 101))


def test_b3_keeps_uniform_prefix_matches_positives_and_has_no_duplicate_patients():
    sampler = PairSampler([1, 1, 0, 0, 0, 0], [60]*6, [10]*6, np.arange(6), [True]*6)
    rows = sampler.matched_batch([0, 1, 2, 3], np.random.default_rng(4), matched_fraction=.5)
    assert np.array_equal(rows[:2], [0, 1])
    assert np.all(sampler.y[rows[2:]] == 0)
    assert len(set(sampler.patient_ids[rows])) == 4
    assert sampler.last_matched_stats["successful_matches"] == 2


def test_b3_absent_matches_backfill_uniformly_and_preserve_size():
    sampler = PairSampler([1]*6, [60]*6, [10]*6, np.arange(6), [True]*6)
    rows = sampler.matched_batch([0, 1, 2, 3], np.random.default_rng(4), matched_fraction=.5)
    assert len(rows) == len(set(rows)) == 4
    assert sampler.last_matched_stats["uniform_backfills"] == 2


def test_seed_reproducibility():
    sampler = fixture_sampler()
    left = sampler.sample([0, 1, 3, 4], np.random.default_rng(77), mode="random")
    right = sampler.sample([0, 1, 3, 4], np.random.default_rng(77), mode="random")
    for key in ("anchor", "positive", "negative", "negative_mask"):
        assert np.array_equal(left[key], right[key])
