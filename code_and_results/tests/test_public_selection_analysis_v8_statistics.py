
import copy
import hashlib

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ecg_public_selection_analysis_v8.statistics import cell_points, compute
from ecg_smart_analysis_v4.metrics import evaluate_many, prepare_scores
from ecg_smart_attenuation_analysis_v5.statistics import compute as old_compute


def reference_metrics(y, p, w):
    if w.sum() == 0:
        return np.full(5, np.nan)
    both = np.dot(w, y) > 0 and np.dot(w, 1 - y) > 0
    return np.array([
        roc_auc_score(y, p, sample_weight=w, max_fpr=.1) if both else np.nan,
        average_precision_score(y, p, sample_weight=w) if both else np.nan,
        roc_auc_score(y, p, sample_weight=w) if both else np.nan,
        log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), sample_weight=w, labels=[0, 1]),
        brier_score_loss(y, p, sample_weight=w),
    ])


def reference_policy(y, decisions, weights):
    tp = weights[(y == 1) & decisions].sum()
    fp = weights[(y == 0) & decisions].sum()
    tn = weights[(y == 0) & ~decisions].sum()
    fn = weights[(y == 1) & ~decisions].sum()
    pairs = [(tp, tp + fn), (tn, tn + fp), (tp, tp + fp), (tn, tn + fn),
             (tp + fp, tp + fp + tn + fn)]
    return np.array([a / b if b else np.nan for a, b in pairs])


def independent_weights(groups, n, seed):
    labels = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        sample = [labels[i] for i in rng.integers(0, len(labels), size=len(labels))]
        rows.append([sample.count(g) for g in groups])
    return np.asarray(rows, dtype="<i4")


def smart_fixture():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.int8)
    groups = np.array(["z", "z", "a", "b", "c", "d", "e", "f"])
    cells = []
    for repeat in (2027, 2028, 2029):
        for arm in ("A", "alias", "B"):
            p = np.array([.2, .2, .8, .5, .9, .1, .5, .8])
            if arm == "B":
                p = 1 - p
            cells.append({"context": f"smart_transport/full/r{repeat}", "family": "full",
                          "repeat": repeat, "fold": 0, "half": None, "arm": arm,
                          "rows": np.arange(len(y)), "y": y.copy(), "raw": p,
                          "calibrated": .9 - .8 * p, "decisions": (.9 - .8 * p) >= .5})
    return cells, groups


def public_fixture():
    smart, _ = smart_fixture()
    cells = []
    groups = np.array([f"group{g}" for g in range(40)])
    for family in ("full", "half"):
        for source in smart:
            for fold in range(5):
                for half in ([None] if family == "full" else [0, 1]):
                    cell = copy.deepcopy(source)
                    cell.update(context=f"{family}/r{source['repeat']}/f{fold}/h{half}", family=family,
                                fold=fold, half=half, rows=np.arange(fold * 8, fold * 8 + 8))
                    if half == 1:
                        cell["raw"] = .1 + .8 * cell["raw"]
                        cell["calibrated"] = .2 + .5 * cell["raw"]
                        cell["decisions"] = cell["calibrated"] >= .5
                    cells.append(cell)
    return cells, groups


@pytest.mark.parametrize("p", [
    [.2, .2, .8, .5, .9, .1, .5, .8],
    [.5] * 8,
    [0, 1, 1, 0, 0, 1, 0, 1],
])
def test_metric_primitives_match_weighted_sklearn_with_ties_constant_and_extreme_scores(p):
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    p = np.asarray(p)
    weights = np.array([[1] * 8, [2, 2, 0, 1, 0, 3, 1, 0], [0, 1, 1, 0, 1, 0, 0, 1], [0] * 8])
    got = evaluate_many(prepare_scores(y, p), weights)
    expected = np.array([reference_metrics(y, p, w) for w in weights])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14, equal_nan=True)


def test_smart_shared_group_draws_and_every_metric_match_independent_reference():
    cells, groups = smart_fixture()
    n, seed = 13, 20261204
    got = compute(cells, groups, lane="smart_transport", draws=n, seed=seed, chunk_size=5)
    weights = independent_weights(groups, n, seed)
    assert got["weight_sha256"] == hashlib.sha256(weights.tobytes()).hexdigest()
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    for cell in cells:
        policy_key = ("full", cell["repeat"], cell["arm"])
        np.testing.assert_allclose(got["policy_point"][policy_key],
                                   reference_policy(cell["y"], cell["decisions"], np.ones(8)), rtol=0, atol=1e-14)
        expected_policy = np.array([reference_policy(cell["y"], cell["decisions"], w) for w in weights])
        np.testing.assert_allclose(got["policy_draws"][policy_key], expected_policy, rtol=0, atol=1e-14, equal_nan=True)
        for view in ("raw", "calibrated"):
            key = (*policy_key, view)
            expected = np.array([reference_metrics(cell["y"], cell[view], w) for w in weights])
            np.testing.assert_allclose(got["metric_draws"][key], expected, rtol=0, atol=1e-14, equal_nan=True)
            np.testing.assert_allclose(got["metric_point"][key], reference_metrics(cell["y"], cell[view], np.ones(8)),
                                       rtol=0, atol=1e-14)


def test_smart_chunk_order_aliases_and_repeats_share_draws():
    cells, groups = smart_fixture()
    a = compute(cells, groups, lane="smart_transport", draws=19, seed=1, chunk_size=1)
    progress = []
    b = compute(cells[::-1], groups, lane="smart_transport", draws=19, seed=1, chunk_size=7,
                progress=lambda x, n: progress.append((x, n)))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert a["weight_sha256"] == b["weight_sha256"]
    for field in ("metric_point", "metric_draws", "policy_point", "policy_draws"):
        assert a[field].keys() == b[field].keys()
        for key in a[field]:
            np.testing.assert_allclose(a[field][key], b[field][key], rtol=0, atol=1e-14, equal_nan=True)
    for view in ("raw", "calibrated"):
        np.testing.assert_array_equal(a["metric_draws"]["full", 2027, "A", view],
                                      a["metric_draws"]["full", 2029, "alias", view])


@pytest.mark.parametrize("lane", ["ctg", "diabetes", "arrhythmia"])
def test_public_delegate_retains_full_half_estimator_and_draws(lane):
    cells, groups = public_fixture()
    a = compute(cells, groups, lane=lane, draws=3, seed=19, chunk_size=2)
    b = old_compute(cells, groups, draws=3, seed=19, chunk_size=2)
    assert a["weight_sha256"] == b["weight_sha256"]
    for field in ("metric_point", "metric_draws", "policy_point", "policy_draws"):
        for key in a[field]:
            np.testing.assert_array_equal(a[field][key], b[field][key])
    selected = [c for c in cells if c["family"] == "half" and c["repeat"] == 2027 and c["arm"] == "A"]
    values = [reference_metrics(c["y"], c["calibrated"], np.ones(8)) for c in selected]
    np.testing.assert_allclose(a["metric_point"]["half", 2027, "A", "calibrated"], np.mean(values, axis=0),
                               rtol=0, atol=1e-14)

    p_ensemble = np.mean([c["calibrated"] for c in selected[:2]], axis=0)
    ensemble = reference_metrics(selected[0]["y"], p_ensemble, np.ones(8))
    assert not np.isclose(a["metric_point"]["half", 2027, "A", "calibrated"][3], ensemble[3])


def test_cell_points_are_unaggregated():
    cells, _ = smart_fixture()
    result = cell_points(cells)
    assert len(result) == len(cells)
    for record, cell in zip(result, cells):
        assert record["context"] == cell["context"]
        for view in ("raw", "calibrated"):
            np.testing.assert_allclose(record[f"metric_{view}"], reference_metrics(cell["y"], cell[view], np.ones(8)),
                                       rtol=0, atol=1e-14)
        np.testing.assert_allclose(record["policy"], reference_policy(cell["y"], cell["decisions"], np.ones(8)),
                                   rtol=0, atol=1e-14)


@pytest.mark.parametrize("damage", ["missing_repeat", "missing_arm", "duplicate", "wrong_fold", "row_order",
                                    "labels", "calibrated_nan", "decision_dtype", "foreign_row"])
def test_smart_rejects_incomplete_or_misaligned_cells(damage):
    cells, groups = smart_fixture()
    if damage == "missing_repeat":
        cells = [c for c in cells if c["repeat"] != 2029]
    elif damage == "missing_arm":
        cells.pop()
    elif damage == "duplicate":
        cells.append(copy.deepcopy(cells[0]))
    elif damage == "wrong_fold":
        cells[0]["fold"] = 1
    elif damage == "row_order":
        cells[0]["rows"] = cells[0]["rows"][::-1]
    elif damage == "labels":
        cells[0]["y"][0] = 1
    elif damage == "calibrated_nan":
        cells[0]["calibrated"][0] = np.nan
    elif damage == "decision_dtype":
        cells[0]["decisions"] = cells[0]["decisions"].astype(int)
    else:
        cells[0]["rows"][0] = len(groups)
    with pytest.raises(ValueError):
        compute(cells, groups, lane="smart_transport", draws=2)


def test_public_rejects_absent_family_or_repeat_and_unknown_lane():
    cells, groups = public_fixture()
    for bad in ([c for c in cells if c["family"] == "full"],
                [c for c in cells if c["repeat"] != 2029]):
        with pytest.raises(ValueError):
            compute(bad, groups, lane="ctg", draws=1)
    with pytest.raises(ValueError, match="unknown"):
        compute(cells, groups, lane="not-a-lane", draws=1)
