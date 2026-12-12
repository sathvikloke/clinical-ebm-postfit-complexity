



import numpy as np
import pytest

from ecg_contribution_audit import diagnostics as D
from ecg_contribution_audit.common import AuditError, guard, REPO
from ecg_contribution_audit.intake import CAL_EDGES, feature_groups
from ecg_contribution_audit.verify import _bins_independent


def test_bin_boundaries_left_closed_final_includes_one():
    p = np.array([0.0, 0.0099999, 0.01, 0.025, 0.05, 0.0999, 0.1, 0.4, 0.8, 0.9999, 1.0])
    b = D.bin_index(p)
    assert b.tolist() == [0, 0, 1, 2, 3, 3, 4, 6, 8, 8, 8]
    assert np.array_equal(b, _bins_independent(p))


def test_bin_rejects_out_of_range():
    with pytest.raises(AuditError):
        D.bin_index(np.array([0.5, 1.0000001]))
    with pytest.raises(AuditError):
        D.bin_index(np.array([np.nan]))


def test_empty_bins_retained_with_undefined_means():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.001, 0.002, 0.9, 0.95])
    bins = D.calibration_bins(y, p)
    assert len(bins) == len(CAL_EDGES) - 1
    assert sum(b["count"] for b in bins) == 4
    empty = [b for b in bins if b["count"] == 0]
    assert empty and all(b["mean_predicted"] is None and b["abs_difference"] is None for b in empty)
    assert D.weighted_abs_calibration(bins) == pytest.approx((2 * abs(0.0015 - 0.5) + 2 * abs(0.925 - 0.5)) / 4)


def test_single_class_and_insufficient_strata():
    rng = np.random.default_rng(0)
    ys = np.r_[np.ones(25), np.zeros(200)].astype(int)
    ps = rng.random(225)
    fs = np.r_[np.zeros(25), np.arange(200) % 5].astype(int)
    row = D.stratum_metrics(ys, ps, fs)
    assert row["fold_mean_status"] == "FOLD_SINGLE_CLASS" and isinstance(row["pooled_pauc"], float)
    row2 = D.stratum_metrics(ys[:10].tolist() + [0] * 50, rng.random(60), [0] * 60)
    assert row2["fold_mean_status"] == "INSUFFICIENT_SUPPORT" and row2["pooled_ap"] == "INSUFFICIENT_SUPPORT"


def test_column_order_and_mismatch_refused():
    full = ["a", "b", "c"]
    assert D.column_indices(full, ["c", "a"]) == [2, 0]
    with pytest.raises(AuditError):
        D.column_indices(full, ["a", "z"])
    with pytest.raises(AuditError):
        D.column_indices(full, ["a", "a"])


def test_donor_assignment_respects_size_strata_and_is_deterministic():
    gids = np.array([10, 3, 7, 8, 1, 99])
    sizes = np.array([1, 1, 1, 1, 1, 4])
    a = D.donor_assignment(gids, sizes, [20261126, 2027, 0, 1, 0])
    b = D.donor_assignment(gids[::-1].copy(), sizes[::-1].copy(), [20261126, 2027, 0, 1, 0])
    assert a["map"] == b["map"]
    assert a["map"][99] == 99 and 4 in a["singleton_size_strata"]
    singles = {g for g, s in zip(gids, sizes) if s == 1}
    assert {a["map"][g] for g in singles} == singles
    assert a["eligible_groups"] == 5
    assert a["changed_groups"] + a["unchanged_assignments"] == 6


def test_permute_block_copies_donor_to_every_member_and_keeps_nans():
    rows = np.array([5, 6, 7, 8])
    groups = np.array([1, 2, 2, 3])
    X = np.array([[1.0, 10.0], [2.0, np.nan], [2.0, np.nan], [3.0, 30.0]])
    Xp, changed = D.permute_block(X, rows, groups, [1], {1: 2, 2: 3, 3: 1})
    assert np.isnan(Xp[0, 1]) and Xp[1, 1] == 30.0 and Xp[2, 1] == 30.0 and Xp[3, 1] == 10.0
    assert (Xp[:, 0] == X[:, 0]).all() and changed == 4
    assert np.isnan(X[1, 1])


def test_metric_directions_are_opposite_for_losses():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(50), np.zeros(450)].astype(int)
    good = np.clip(0.05 + 0.8 * y + 0.05 * rng.random(500), 0, 1)
    bad = rng.permutation(good)
    g, b = D.metric_row(y, good), D.metric_row(y, bad)
    assert b["pauc"] - g["pauc"] < 0 and b["ap"] - g["ap"] < 0
    assert b["bce"] - g["bce"] > 0 and b["brier"] - g["brier"] > 0


def test_feature_groups_match_master_sizes():
    import json
    m = json.loads((REPO / "artifacts/smart_reciprocal/v1/intake/feature_manifest.json").read_text())
    fg = feature_groups(m)
    assert fg["sizes"] == {"full": [4, 10, 12, 8, 40], "compact": [3, 10, 12, 0, 0]}
    allc = [c for b in fg["order"] for c in fg["membership"]["full"][b]]
    assert sorted(allc) == sorted(m["full_predictors"]) and len(allc) == 74


def test_guard_refuses_external_and_unlisted_paths():
    with pytest.raises(AuditError):
        guard(REPO / "artifacts/public_readiness/acs/SMART_External_validation_dataset.csv")
    with pytest.raises(AuditError):
        guard(REPO / "artifacts/public_omi_analysis/v1/private/labels.parquet")
    with pytest.raises(AuditError):
        guard(REPO / "docs/anything.csv")
    assert guard(REPO / "artifacts/public_readiness/acs/SMART_Derivation_dataset.csv")
