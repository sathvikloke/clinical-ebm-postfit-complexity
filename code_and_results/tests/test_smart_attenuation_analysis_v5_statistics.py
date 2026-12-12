

import copy
import hashlib

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ecg_smart_attenuation_analysis_v5.statistics import compute


def fixture_cells(*, families=("full", "half"), repeats=(2027, 2028), arms=("A", "B")):


    groups = np.array([g for f in range(5) for g in
                       [f"z{f}"] * 4 + [f"a{f}", f"m{f}", f"c{f}", f"b{f}"]])
    base_y = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int8)
    base_p = np.array([.2, .2, .7, .9, .6, .1, .8, .4])
    cells = []
    for family in families:
        for repeat in repeats:
            for fold in range(5):
                for half in ([None] if family == "full" else [0, 1]):
                    for arm in arms:
                        raw = np.roll(base_p, fold + (half or 0) + (arm == "B"))

                        calibrated = .9 - .8 * raw
                        cells.append({
                            "context": f"{family}/{repeat}/{fold}/{half}", "family": family,
                            "repeat": repeat, "fold": fold, "half": half, "arm": arm,
                            "rows": np.arange(8 * fold, 8 * fold + 8, dtype=np.int64),
                            "y": base_y.copy(), "raw": raw, "calibrated": calibrated,
                            "decisions": calibrated >= .5,
                        })
    return cells, groups


def independent_weights(groups, draws, seed):


    labels = sorted(set(groups.tolist()))
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(draws):
        sampled = [labels[i] for i in rng.integers(0, len(labels), size=len(labels))]
        result.append([sampled.count(g) for g in groups])
    return np.array(result, dtype="<i4")


def independent_metrics(y, p, w):
    if w.sum() == 0:
        return np.full(5, np.nan)
    two_classes = np.dot(y, w) > 0 and np.dot(1 - y, w) > 0
    return np.array([
        roc_auc_score(y, p, sample_weight=w, max_fpr=.1) if two_classes else np.nan,
        average_precision_score(y, p, sample_weight=w) if two_classes else np.nan,
        roc_auc_score(y, p, sample_weight=w) if two_classes else np.nan,
        log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), sample_weight=w, labels=[0, 1]),
        brier_score_loss(y, p, sample_weight=w),
    ])


def independent_policy(y, decisions, w):
    tp = sum(w[(y == 1) & decisions])
    fp = sum(w[(y == 0) & decisions])
    tn = sum(w[(y == 0) & ~decisions])
    fn = sum(w[(y == 1) & ~decisions])
    return np.array([numerator / denominator if denominator else np.nan for numerator, denominator in
                     [(tp, tp + fn), (tn, tn + fp), (tp, tp + fp), (tn, tn + fn),
                      (tp + fp, tp + fp + tn + fn)]])


def independent_context_mean(cells, values):
    by_fold = []
    for fold in range(5):
        by_fold.append(np.mean([value for cell, value in zip(cells, values) if cell["fold"] == fold], axis=0))
    return np.mean(by_fold, axis=0)


def test_point_and_shared_draw_metrics_match_direct_sklearn_and_policy_arithmetic():
    cells, groups = fixture_cells()
    seed, count = 6123, 13
    result = compute(cells, groups, draws=count, seed=seed, chunk_size=5)
    weights = independent_weights(groups, count, seed)
    assert result["weight_sha256"] == hashlib.sha256(weights.tobytes()).hexdigest()
    assert np.all(weights[:, :4] == weights[:, :1])
    assert set(result) == {"metric_point", "metric_draws", "policy_point", "policy_draws", "weight_sha256"}
    for family in ("full", "half"):
        for repeat in (2027, 2028):
            for arm in ("A", "B"):
                selected = [c for c in cells if (c["family"], c["repeat"], c["arm"]) == (family, repeat, arm)]
                policy_key = (family, repeat, arm)
                expected_policy_point = independent_context_mean(selected, [
                    independent_policy(c["y"], c["decisions"], np.ones(len(c["rows"]))) for c in selected])
                expected_policy_draws = np.array([independent_context_mean(selected, [
                    independent_policy(c["y"], c["decisions"], w[c["rows"]]) for c in selected]) for w in weights])
                np.testing.assert_allclose(result["policy_point"][policy_key], expected_policy_point, atol=2e-14)
                np.testing.assert_allclose(result["policy_draws"][policy_key], expected_policy_draws, atol=2e-14, equal_nan=True)
                for view in ("raw", "calibrated"):
                    key = (*policy_key, view)
                    expected_point = independent_context_mean(selected, [
                        independent_metrics(c["y"], c[view], np.ones(len(c["rows"]))) for c in selected])
                    expected_draws = np.array([independent_context_mean(selected, [
                        independent_metrics(c["y"], c[view], w[c["rows"]]) for c in selected]) for w in weights])
                    np.testing.assert_allclose(result["metric_point"][key], expected_point, atol=3e-14)
                    np.testing.assert_allclose(result["metric_draws"][key], expected_draws, atol=3e-14, equal_nan=True)

    for family in ("full", "half"):
        np.testing.assert_array_equal(result["metric_draws"][family, 2027, "A", "raw"],
                                      result["metric_draws"][family, 2028, "A", "raw"])


def test_chunk_size_input_order_and_aliases_do_not_change_draws_or_pairing():
    cells, groups = fixture_cells()

    for c in cells:
        reference = next(x for x in cells if x["family"] == "full" and x["fold"] == c["fold"] and x["arm"] == "A")
        for name in ("raw", "calibrated", "decisions"):
            c[name] = reference[name].copy()
    progress = []
    a = compute(cells, groups, draws=19, seed=3, chunk_size=1)
    b = compute(cells[::-1], groups, draws=19, seed=3, chunk_size=7,
                progress=lambda completed, total: progress.append((completed, total)))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert a["weight_sha256"] == b["weight_sha256"]
    for output in ("metric_point", "metric_draws", "policy_point", "policy_draws"):
        assert a[output].keys() == b[output].keys()
        for key in a[output]:
            if output.startswith("metric"):
                np.testing.assert_array_equal(a[output][key][..., :3], b[output][key][..., :3])
                np.testing.assert_allclose(
                    a[output][key][..., 3:], b[output][key][..., 3:],
                    rtol=0, atol=1e-14, equal_nan=True,
                    err_msg="BLAS loss reductions may round differently across batch sizes",
                )
            else:
                np.testing.assert_array_equal(a[output][key], b[output][key])
    np.testing.assert_allclose(a["metric_draws"]["full", 2027, "A", "raw"],
                               a["metric_draws"]["half", 2028, "B", "raw"], atol=0, rtol=0, equal_nan=True)


def test_missing_class_in_one_fold_propagates_without_nanmean():
    cells, groups = fixture_cells(families=("full",), repeats=(2027,), arms=("A",))
    cells[0]["y"][:] = 0
    cells[0]["decisions"][:] = False
    result = compute(cells, groups, draws=5, seed=9)
    point = result["metric_point"]["full", 2027, "A", "raw"]
    assert np.isnan(point[:3]).all()
    assert np.isfinite(point[3:]).all()
    assert np.isnan(result["metric_draws"]["full", 2027, "A", "raw"][:, :3]).all()
    assert np.isnan(result["policy_point"]["full", 2027, "A"][[0, 2]]).all()


def test_undefined_policy_in_one_half_is_not_omitted():
    cells, groups = fixture_cells(families=("half",), repeats=(2027,), arms=("A",))
    cells[0]["decisions"][:] = False
    assert cells[1]["decisions"].any()
    result = compute(cells, groups, draws=7, seed=17)
    assert np.isnan(result["policy_point"]["half", 2027, "A"][2])
    assert np.isnan(result["policy_draws"]["half", 2027, "A"][:, 2]).all()
    assert np.isfinite(result["policy_point"]["half", 2027, "A"][[0, 1, 3, 4]]).all()


@pytest.mark.parametrize("missing", ["full_fold", "half_fold", "one_half", "repeat_arm"])
def test_missing_contexts_are_rejected(missing):
    cells, groups = fixture_cells()
    if missing == "repeat_arm":
        cells = [c for c in cells if not (c["family"] == "full" and c["repeat"] == 2028 and c["arm"] == "B")]
    else:
        family = "full" if missing == "full_fold" else "half"
        cells = [c for c in cells if not (c["family"] == family and c["repeat"] == 2027 and
                  c["arm"] == "A" and c["fold"] == 3 and (missing != "one_half" or c["half"] == 1))]
    with pytest.raises(ValueError, match="complete|missing"):
        compute(cells, groups, draws=1)


@pytest.mark.parametrize("damage", ["duplicate", "foreign", "row_order", "label", "repeated_row", "bad_probability", "decision_dtype"])
def test_malformed_or_unmatched_cells_are_rejected(damage):
    cells, groups = fixture_cells()
    cells = copy.deepcopy(cells)
    if damage == "duplicate":
        cells.append(copy.deepcopy(cells[0]))
    elif damage == "foreign":
        cells[0]["rows"][0] = len(groups)
    elif damage == "row_order":
        cells[1]["rows"] = cells[1]["rows"][::-1]
    elif damage == "label":
        cells[1]["y"][0] = 1
    elif damage == "repeated_row":
        cells[0]["rows"][0] = cells[0]["rows"][1]
    elif damage == "bad_probability":
        cells[0]["raw"][0] = np.inf
    else:
        cells[0]["decisions"] = np.ones(8, dtype=int)
    with pytest.raises(ValueError):
        compute(cells, groups, draws=1)


@pytest.mark.parametrize("kwargs", [{"draws": 0}, {"chunk_size": 0}, {"draws": True}, {"seed": -1}])
def test_invalid_sampling_parameters_are_rejected(kwargs):
    cells, groups = fixture_cells(families=("full",), repeats=(2027,), arms=("A",))
    with pytest.raises(ValueError):
        compute(cells, groups, **kwargs)
