import copy
import json

import numpy as np
import pandas as pd
import pytest

from ecg_public_selection_analysis_v8.statistics import compute
from ecg_two_component_analysis_v9.analysis import _eta_sensitivity, analyze, independent_reference, make_summaries
from test_public_selection_analysis_v8_statistics import public_fixture, smart_fixture


def settings(families=("full", "half"), dataset="ctg"):
    return {"dataset": dataset, "families": list(families), "arms": ["A", "alias", "B"],
            "evidence_status": "synthetic", "contrasts": [
                {"candidate": "A", "comparator": "B", "primary": True},
                {"candidate": "A", "comparator": "alias", "primary": False}]}, {
            "repeats": [2027, 2028, 2029], "bootstrap": {"draws": 13, "seed": 7,
            "chunk_size": 5, "quantiles": [.025, .975], "quantile_method": "linear",
            "minimum_valid_draws": 1}}


def test_every_requested_metric_policy_contrast_and_primary_retained():
    cells, groups = public_fixture()
    block, config = settings()
    result = compute(cells, groups, lane="ctg", draws=13, seed=7, chunk_size=5)
    summaries = make_summaries(result, block, config)
    assert len(summaries["arm_summary"]) == 30
    assert len(summaries["contrasts"]) == 20
    assert len(summaries["relative_bce"]) == 4
    assert len(summaries["policy_summary"]) == 30
    assert len(summaries["policy_contrasts"]) == 20
    assert len(summaries["repeat_metrics"]) == 180
    assert len(summaries["half_minus_full"]) == 12
    assert len(summaries["primary"]) == 4
    for table in summaries.values():
        for row in table:
            assert row.get("view", "calibrated") == "calibrated"
    for row in summaries["contrasts"]:
        if row["reference"] == "alias":
            assert row["point"] == row["ci_lower"] == row["ci_upper"] == 0
            assert row["point_direction"] == "equal"


def test_relative_bce_is_ratio_of_means_and_paired_half_minus_full():
    cells, groups = public_fixture()
    block, config = settings()
    result = compute(cells, groups, lane="ctg", draws=13, seed=7, chunk_size=5)
    for family in ("full", "half"):
        for repeat, multiplier in zip((2027, 2028, 2029), (1, 3, 5)):
            result["metric_point"][family, repeat, "A", "calibrated"][3] *= multiplier
            result["metric_draws"][family, repeat, "A", "calibrated"][:, 3] *= multiplier
            result["metric_point"][family, repeat, "B", "calibrated"][3] *= multiplier + 1
            result["metric_draws"][family, repeat, "B", "calibrated"][:, 3] *= multiplier + 1
    tables = make_summaries(result, block, config)
    effects = {}
    for family in ("full", "half"):
        point = [np.mean([result["metric_point"][family, r, a, "calibrated"][3]
                         for r in (2027, 2028, 2029)]) for a in ("A", "B")]
        draws = [np.mean([result["metric_draws"][family, r, a, "calibrated"][:, 3]
                         for r in (2027, 2028, 2029)], axis=0) for a in ("A", "B")]
        relative = 100 * (point[0] - point[1]) / point[1]
        relative_draws = 100 * (draws[0] - draws[1]) / draws[1]
        effects[family] = (point[0] - point[1], draws[0] - draws[1], relative, relative_draws)
        row = next(r for r in tables["relative_bce"] if r["family"] == family and r["reference"] == "B")
        np.testing.assert_allclose(row["point"], relative, atol=1e-12, rtol=0)
    for scale, pindex, dindex in (("absolute", 0, 1), ("relative_percent", 2, 3)):
        row = next(r for r in tables["half_minus_full"] if r["metric"] == "bce" and
                   r["scale"] == scale and r["reference"] == "B")
        expected_point = effects["half"][pindex] - effects["full"][pindex]
        expected_draws = effects["half"][dindex] - effects["full"][dindex]
        np.testing.assert_allclose(row["point"], expected_point, atol=1e-12, rtol=0)
        np.testing.assert_allclose([row["ci_lower"], row["ci_upper"]],
                                   np.quantile(expected_draws, [.025, .975]), atol=1e-12, rtol=0)


def test_missing_repeat_draw_propagates_and_9900_gate_is_exact():
    cells, groups = smart_fixture()
    block, config = settings(("full",), "smart_transport")
    result = compute(cells, groups, lane="smart_transport", draws=1, seed=7)
    config["bootstrap"]["minimum_valid_draws"] = 9900
    for name in ("metric_draws", "policy_draws"):
        result[name] = {key: np.repeat(value, 10000, axis=0) for key, value in result[name].items()}
    key = ("full", 2027, "A", "calibrated")
    result["metric_draws"][key][:100, 3] = np.nan
    tables = make_summaries(result, block, config)
    row = next(r for r in tables["contrasts"] if r["metric"] == "bce" and r["reference"] == "B")
    assert row["n_valid"] == 9900 and row["descriptive_range_available"]
    assert json.loads(row["invalid_draw_indices"]) == list(range(100))
    result["metric_draws"][key][100, 3] = np.nan
    row = next(r for r in make_summaries(result, block, config)["contrasts"]
               if r["metric"] == "bce" and r["reference"] == "B")
    assert row["n_valid"] == 9899 and not row["descriptive_range_available"]
    assert row["interval_direction"] == "unavailable"
    assert row["ci_lower"] is None and row["ci_upper"] is None
    assert row["status"] == "insufficient_defined_draws"


def test_independent_references_validate_all_three_first_weighted_draws():
    cells, groups = public_fixture()
    result = compute(cells, groups, lane="ctg", draws=3, seed=20261205)
    report = independent_reference(cells, groups, result, 20261205)
    assert report["passed"] and report["weighted_draws"] == 3
    result["metric_draws"]["half", 2029, "B", "calibrated"][2, 3] += .01
    with pytest.raises(ValueError, match="discrepancy"):
        independent_reference(cells, groups, result, 20261205)


@pytest.mark.parametrize("dataset", ["smart_transport", "smart_development"])
def test_analyze_writes_reloadable_private_arrays_and_complete_tables(tmp_path, dataset):
    cells, groups = smart_fixture() if dataset == "smart_transport" else public_fixture()
    block, config = settings(("full",) if dataset == "smart_transport" else ("full", "half"), dataset)
    config["blocks"] = {dataset: block}
    receipt = analyze(cells, groups, dataset, config, tmp_path)
    assert receipt["reference_pass"] and receipt["cells"] == len(cells)
    keys = json.loads((tmp_path / "private/draw_keys.json").read_text())
    with np.load(tmp_path / "private/draws.npz", allow_pickle=False) as arrays:
        assert arrays["metrics"].shape == (len(keys["metrics"]), 13, 5)
        assert arrays["metric_point"].shape == (len(keys["metrics"]), 5)
        assert all(key[-1] == "calibrated" for key in keys["metrics"])
    assert len(pd.read_csv(tmp_path / "tables/cell_metrics.csv")) == len(cells) * 5
    assert len(pd.read_csv(tmp_path / "tables/cell_policy.csv")) == len(cells)
    assert len(pd.read_csv(tmp_path / "tables/profile_counts.csv")) == len(cells)
    assert (tmp_path / "verification/weighted_reference.json").is_file()


def test_empty_or_incomplete_registry_rejected_before_summary(tmp_path):
    cells, groups = smart_fixture()
    block, config = settings(("full",), "smart_transport")
    for bad in ([], cells[:-1]):
        with pytest.raises(ValueError):
            analyze(bad, groups, block, config, tmp_path)
    damaged = copy.deepcopy(cells)
    damaged[0]["decisions"] = damaged[0]["decisions"].astype(int)
    with pytest.raises(ValueError):
        analyze(damaged, groups, block, config, tmp_path)


def test_eta_extremes_remain_separate_and_use_stable_loss():
    cells, _ = smart_fixture()
    block, _ = settings(("full",), "smart_transport")
    logits = {}
    for cell in cells:
        eta = np.array([-1000., 1000., -1000., 1000., 0., 0., 2., -2.])
        cell["calibrated"] = np.where(eta < -100, 0., np.where(eta > 100, 1., .5))
        logits[cell["context"], cell["arm"]] = eta
    tables = _eta_sensitivity(cells, {"logits": logits}, block)
    assert len(tables["eta_cell_sensitivity"]) == len(cells)
    assert len(tables["eta_summary"]) == 3
    for row in tables["eta_cell_sensitivity"]:
        assert np.isfinite(row["eta_bce"])
        assert row["eta_bce"] > row["historical_probability_bce"]
        assert row["max_absolute_row_loss_difference"] > 900
        assert row["separate_sensitivity"]


def test_eta_partial_contexts_rejected():
    cells, _ = public_fixture()
    block, _ = settings()
    one = cells[0]
    with pytest.raises(ValueError, match="incomplete"):
        _eta_sensitivity(cells, {"logits": {(one["context"], one["arm"]): np.ones(8)}}, block)


def test_zero_reference_bce_is_undefined_and_directions_are_metric_specific():
    cells, groups = smart_fixture()
    block, config = settings(("full",), "smart_transport")
    result = compute(cells, groups, lane="smart_transport", draws=13, seed=7)
    for repeat in (2027, 2028, 2029):
        result["metric_point"]["full", repeat, "B", "calibrated"][3] = 0
        result["metric_draws"]["full", repeat, "B", "calibrated"][:, 3] = 0
    tables = make_summaries(result, block, config)
    relative = next(row for row in tables["relative_bce"] if row["reference"] == "B")
    assert relative["point"] is None and relative["n_valid"] == 0
    assert relative["ci_lower"] is None and relative["ci_upper"] is None
    loss = next(row for row in tables["contrasts"] if row["reference"] == "B" and row["metric"] == "bce")
    assert loss["favorable_direction"] == "lower" and loss["point_direction"] == "favors_reference"
    rank = next(row for row in tables["contrasts"] if row["reference"] == "B" and row["metric"] == "auroc")
    assert rank["favorable_direction"] == "higher"
