import copy
import hashlib
import importlib

import numpy as np
import pytest

from ecg_public_selection_analysis_v8.statistics import compute as v8_compute
from ecg_smart_analysis_v4.metrics import evaluate_many, prepare_scores
from ecg_smart_attenuation_analysis_v5.statistics import compute as v5_compute


def compute(*args, **kwargs):
    module = importlib.import_module('ecg_termwise_analysis_v11.statistics')
    return module.compute(*args, **kwargs)


def fixture(lane):
    if lane == 'smart_transport':
        y = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.int8)
        groups = np.array(['z', 'z', 'a', 'b', 'c', 'd', 'e', 'f'])
        folds = [np.arange(8)]
        families = ('full',)
    else:
        y = np.arange(30) % 2
        groups = np.array([f'g{(i * 7) % 23}' for i in range(30)])
        folds = np.split(np.arange(30), [4, 10, 18, 22])
        families = ('full', 'half')
    cells = []
    for family in families:
        for repeat in (2027, 2028, 2029):
            for fold, rows in enumerate(folds):
                for half in ([None] if family == 'full' else [0, 1]):
                    for arm in ('A', 'alias', 'B'):
                        p = .05 + .9 * ((rows * 3 + repeat) % 7) / 6
                        if half == 1:
                            p = .13 + .6 * p
                        if arm == 'B':
                            p = 1 - p
                        cells.append(dict(context=f'{lane}/{family}/r{repeat}/f{fold}/h{half}',
                                          family=family, repeat=repeat, fold=fold, half=half,
                                          arm=arm, rows=rows.copy(), y=y[rows].copy(),
                                          calibrated=p.copy()))
    return cells, groups


def legacy_cells(cells):
    return [{**c, 'raw': c['calibrated'].copy(), 'decisions': c['calibrated'] >= .5}
            for c in cells]


def independent_weights(groups, draws, seed):
    values = sorted(set(groups))
    rng = np.random.default_rng(seed)
    output = []
    for _ in range(draws):
        selected = [values[i] for i in rng.integers(0, len(values), size=len(values))]
        output.append([selected.count(group) for group in groups])
    return np.asarray(output, dtype='<i4')


@pytest.mark.parametrize('lane', ['ctg', 'diabetes', 'arrhythmia', 'smart_development', 'smart_transport'])
def test_metrics_only_results_match_legacy_full_engine(lane):
    cells, groups = fixture(lane)
    options = dict(draws=23, seed=20261205, chunk_size=7)
    got = compute(cells, groups, lane=lane, **options)
    if lane == 'smart_development':
        expected = v5_compute(legacy_cells(cells), groups, **options)
    else:
        expected = v8_compute(legacy_cells(cells), groups, lane=lane, **options)
    assert set(got) == {'metric_point', 'metric_draws', 'weight_sha256'}
    assert got['weight_sha256'] == expected['weight_sha256']
    for field in ('metric_point', 'metric_draws'):
        calibrated = {key: value for key, value in expected[field].items() if key[-1] == 'calibrated'}
        assert got[field].keys() == calibrated.keys()
        for key in calibrated:
            np.testing.assert_array_equal(got[field][key], calibrated[key])


@pytest.mark.parametrize('lane', ['ctg', 'smart_transport'])
def test_chunk_order_aliases_and_shared_duplicate_group_weights(lane):
    cells, groups = fixture(lane)
    first = compute(cells, groups, lane=lane, draws=19, chunk_size=1)
    progress = []
    second = compute(cells[::-1], groups, lane=lane, draws=19, chunk_size=7,
                     progress=lambda current, total: progress.append((current, total)))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    weights = independent_weights(groups, 19, 20261205)
    assert first['weight_sha256'] == second['weight_sha256'] == hashlib.sha256(weights.tobytes()).hexdigest()
    duplicated = np.flatnonzero(groups == groups[0])
    np.testing.assert_array_equal(weights[:, duplicated[0]], weights[:, duplicated[1]])
    for field in ('metric_point', 'metric_draws'):
        for key, values in first[field].items():
            np.testing.assert_allclose(values, second[field][key], rtol=0, atol=1e-14, equal_nan=True)
            if key[2] == 'A':
                alias = (*key[:2], 'alias', key[3])
                np.testing.assert_array_equal(values, first[field][alias])


def test_half_then_equal_fold_aggregation_is_not_record_pooled():
    cells, groups = fixture('ctg')
    got = compute(cells, groups, lane='ctg', draws=3)
    chosen = [c for c in cells if c['family'] == 'half' and c['repeat'] == 2027 and c['arm'] == 'A']
    fold_values = []
    for fold in range(5):
        halves = [c for c in chosen if c['fold'] == fold]
        fold_values.append(np.mean([evaluate_many(prepare_scores(c['y'], c['calibrated']),
                                    np.ones((1, len(c['y']))))[0] for c in halves], axis=0))
    expected = np.mean(fold_values, axis=0)
    np.testing.assert_array_equal(got['metric_point']['half', 2027, 'A', 'calibrated'], expected)
    record_bce = np.mean(np.concatenate([prepare_scores(c['y'], c['calibrated']).losses[:, 0] for c in chosen]))
    assert abs(expected[3] - record_bce) > 1e-4


@pytest.mark.parametrize('lane', ['ctg', 'smart_transport'])
def test_undefined_draws_propagate_without_replacement(lane):
    cells, groups = fixture(lane)
    groups = np.asarray(['positive' if i % 2 else 'negative' for i in range(len(groups))])
    for cell in cells:
        cell['y'] = cell['rows'] % 2
    got = compute(cells, groups, lane=lane, draws=31, seed=4, chunk_size=6)
    weights = independent_weights(groups, 31, 4)
    undefined = (weights[:, 0] == 0) | (weights[:, 1] == 0)
    assert undefined.any() and (~undefined).any()
    for values in got['metric_draws'].values():
        assert np.isnan(values[undefined, :3]).all()
        assert np.isfinite(values[~undefined]).all()
        assert np.isfinite(values[:, 3:]).all()


def test_zero_weight_fold_propagates_to_all_aggregated_metrics():
    cells, groups = fixture('ctg')
    groups = np.asarray(['early' if i < 4 else 'later' for i in range(len(groups))])
    got = compute(cells, groups, lane='ctg', draws=31, seed=4, chunk_size=6)
    weights = independent_weights(groups, 31, 4)
    missing_fold = (weights[:, 0] == 0) | (weights[:, 4] == 0)
    assert missing_fold.any() and (~missing_fold).any()
    for values in got['metric_draws'].values():
        assert np.isnan(values[missing_fold]).all()
        assert np.isfinite(values[~missing_fold]).all()


def test_default_ten_thousand_draw_stream_matches_legacy():
    cells, groups = fixture('smart_transport')
    got = compute(cells, groups, lane='smart_transport')
    expected = v8_compute(legacy_cells(cells), groups, lane='smart_transport',
                          draws=10000, seed=20261205, chunk_size=128)
    assert got['weight_sha256'] == expected['weight_sha256']
    for key, values in got['metric_draws'].items():
        assert values.shape == (10000, 5)
        np.testing.assert_array_equal(values, expected['metric_draws'][key])


@pytest.mark.parametrize('lane', ['ctg', 'smart_transport'])
@pytest.mark.parametrize('missing', ['cell', 'repeat', 'arm_repeat', 'duplicate'])
def test_rejects_incomplete_or_duplicate_context_matrix(lane, missing):
    cells, groups = fixture(lane)
    if missing == 'cell':
        cells.pop()
    elif missing == 'repeat':
        cells = [c for c in cells if c['repeat'] != 2028]
    elif missing == 'arm_repeat':
        cells = [c for c in cells if not (c['repeat'] == 2028 and c['arm'] == 'B')]
    else:
        cells.append(copy.deepcopy(cells[0]))
    with pytest.raises(ValueError):
        compute(cells, groups, lane=lane, draws=2)


@pytest.mark.parametrize('kind', ['foreign', 'repeated', 'float_rows', 'binary', 'label_conflict',
                                 'row_order', 'probability', 'probability_shape', 'missing_field',
                                 'bad_half', 'bad_fold', 'empty_context', 'family_missing'])
def test_rejects_invalid_metric_inputs(kind):
    cells, groups = fixture('ctg')
    cell = cells[0]
    if kind == 'foreign':
        cell['rows'][0] = len(groups)
    elif kind == 'repeated':
        cell['rows'][0] = cell['rows'][1]
    elif kind == 'float_rows':
        cell['rows'] = cell['rows'].astype(float)
    elif kind == 'binary':
        cell['y'] = cell['y'].astype(float)
        cell['y'][0] = .5
    elif kind == 'label_conflict':
        cell['y'][0] = 1 - cell['y'][0]
    elif kind == 'row_order':
        for name in ('rows', 'y', 'calibrated'):
            cell[name] = cell[name][::-1]
    elif kind == 'probability':
        cell['calibrated'][0] = np.nan
    elif kind == 'probability_shape':
        cell['calibrated'] = cell['calibrated'][:, None]
    elif kind == 'missing_field':
        del cell['y']
    elif kind == 'bad_half':
        cell['half'] = 0
    elif kind == 'bad_fold':
        cell['fold'] = 5
    elif kind == 'empty_context':
        cell['context'] = ''
    else:
        cells = [c for c in cells if c['family'] != 'half']
    with pytest.raises(ValueError):
        compute(cells, groups, lane='ctg', draws=2)


def test_rejects_smart_noncohort_rows_and_nonfull_cells():
    cells, groups = fixture('smart_transport')
    for cell in cells:
        for name in ('rows', 'y', 'calibrated'):
            cell[name] = cell[name][:-1]
    with pytest.raises(ValueError):
        compute(cells, groups, lane='smart_transport', draws=2)
    cells, groups = fixture('smart_transport')
    cells[0]['family'], cells[0]['half'] = 'half', 0
    with pytest.raises(ValueError):
        compute(cells, groups, lane='smart_transport', draws=2)


@pytest.mark.parametrize('option,value', [('draws', 0), ('draws', True), ('seed', -1),
                                        ('chunk_size', 0), ('progress', 1), ('lane', 'unknown')])
def test_rejects_invalid_controls(option, value):
    cells, groups = fixture('smart_transport')
    options = dict(lane='smart_transport', draws=2)
    options[option] = value
    with pytest.raises(ValueError):
        compute(cells, groups, **options)


def test_rejects_missing_groups_and_empty_cells():
    cells, groups = fixture('smart_transport')
    groups = groups.astype(object)
    groups[0] = None
    with pytest.raises(ValueError):
        compute(cells, groups, lane='smart_transport', draws=2)
    with pytest.raises(ValueError):
        compute([], ['a'], lane='smart_transport', draws=2)
