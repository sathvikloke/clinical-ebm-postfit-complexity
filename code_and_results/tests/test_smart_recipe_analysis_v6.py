
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ecg_smart_recipe_analysis_v6 import pipeline as p


def profiles(means=(.2, .1, .11, .105, .3), spread=.01):
    return {key: {'alpha': a, 'meta_fold_bce': [m - spread, m, m + spread],
                  'mean_meta_bce': float(np.mean([m - spread, m, m + spread])),
                  'cutoff': .5, 'cutoff_repr': '0.5'}
            for (a, key), m in zip(p.KEYS.items(), means)}


def freeze_fixture(prof=None):
    prof = profiles() if prof is None else prof
    sel = p.selector_from_losses(prof)
    return {'profiles': prof, 'selector': sel, 'arms': {'GLOBAL': p.KEYS[1.], 'RAW_ZERO': p.KEYS[0.],
            **{a: p.KEYS[sel[a + '_alpha']] for a in p.CANDIDATES}}}


def test_independent_selector_nonmonotonic_eligible_set():
    s = p.selector_from_losses(profiles())
    assert s['RAW_ADAPT_alpha'] == .25
    assert s['eligible'] == [.25, .75]
    assert s['RAW_1SE_BASELINE_alpha'] == .75
    assert s['s_best'] == pytest.approx(.01 / np.sqrt(3))


def test_selector_exact_tie_and_alpha1_alias():
    f = freeze_fixture(profiles([.1] * 5, spread=0))
    mapping, s = p.check_aliases(f)
    assert s['RAW_ADAPT_alpha'] == 0
    assert s['RAW_1SE_BASELINE_alpha'] == 1
    assert mapping['GLOBAL'] == mapping['RAW_1SE_BASELINE']


@pytest.mark.parametrize('mutation', [
    lambda f: f['profiles'].pop(p.KEYS[1.]),
    lambda f: f['profiles'][p.KEYS[0.]].update(meta_fold_bce=[.1, .2]),
    lambda f: f['profiles'][p.KEYS[0.]].update(meta_fold_bce=[.1, np.nan, .2]),
    lambda f: f['profiles'][p.KEYS[0.]].update(mean_meta_bce=.9),
    lambda f: f['profiles'][p.KEYS[0.]].update(alpha=.25),
    lambda f: f['profiles'][p.KEYS[0.]].update(cutoff_repr='.50'),
    lambda f: f['selector'].update(RAW_ADAPT_alpha=1.),
    lambda f: f['arms'].update(RAW_ADAPT=p.KEYS[1.]),
])
def test_selector_and_alias_schema_rejection(mutation):
    f = freeze_fixture()
    mutation(f)
    with pytest.raises(ValueError):
        p.check_aliases(f)


def prediction_fixture():
    q = pd.DataFrame({'row_index': [0, 1, 2], 'raw': [.1, .5, .8],
                      'calibrated': [.2, .5, .8], 'policy_positive': [False, True, True]})
    return q, {'rows': np.arange(3), 'y': np.array([0, 1, 1])}


def test_prediction_adapter_preserves_cutoff_tie_and_sorting():
    q, base = prediction_fixture()
    x = p.prediction_item(q.iloc[::-1], base, 'GLOBAL', .5)
    np.testing.assert_array_equal(x['decisions'], [False, True, True])
    np.testing.assert_array_equal(x['rows'], [0, 1, 2])


@pytest.mark.parametrize('mutation', [
    lambda q: q.assign(policy_positive=[0, 1, 1]),
    lambda q: q.assign(policy_positive=[False, False, True]),
    lambda q: q.assign(row_index=[0, 1, 1]),
    lambda q: q.assign(raw=[.2, np.inf, .9]),
    lambda q: q.assign(raw=[.2, 1.1, .9]),
    lambda q: q.assign(row_index=[0., 1., 2.]),
])
def test_prediction_schema_rejection(mutation):
    q, base = prediction_fixture()
    with pytest.raises(ValueError):
        p.prediction_item(mutation(q), base, 'GLOBAL', .5)


def summary_fixture():
    config = {'repeats': [2027, 2028, 2029], 'full_arms': list(p.ARMS), 'half_arms': list(p.ARMS),
              'views': ['raw', 'calibrated'], 'contrasts': [('RAW_1SE_BASELINE', 'GLOBAL'), ('RAW_ADAPT', 'GLOBAL'),
              ('RAW_1SE_BASELINE', 'RAW_ADAPT'), ('RAW_ZERO', 'GLOBAL'), ('RAW_ADAPT', 'RAW_ZERO'),
              ('RAW_1SE_BASELINE', 'RAW_ZERO'), ('RAW_1SE_BASELINE', 'ADD_F'), ('RAW_1SE_BASELINE', 'HGB4_F'),
              ('RAW_ADAPT', 'ADD_F'), ('RAW_ADAPT', 'HGB4_F')],
              'bootstrap': {'quantiles': [.025, .975], 'quantile_method': 'linear', 'minimum_valid_draws': 4}}
    result = {key: {} for key in ('metric_point', 'metric_draws', 'policy_point', 'policy_draws')}
    common = np.array([1., 4., 2., 8.])[:, None]
    for family in ('full', 'half'):
        for r in config['repeats']:
            for i, arm in enumerate(p.ARMS):
                effect = i * (.2 if family == 'half' else .1)
                for view in config['views']:
                    key = (family, r, arm, view)
                    result['metric_point'][key] = np.full(5, 1. + effect)
                    result['metric_draws'][key] = np.repeat(common + effect, 5, axis=1)
                key = (family, r, arm)
                result['policy_point'][key] = np.full(5, effect)
                result['policy_draws'][key] = np.repeat(common + effect, 5, axis=1)
    return result, config


def test_paired_interaction_cancels_common_draw_variation():
    result, config = summary_fixture()
    point, draws = p.interaction(result, config, 'RAW_ADAPT', 'calibrated')
    np.testing.assert_allclose(point, .2, atol=1e-14)
    np.testing.assert_allclose(draws, .2, atol=1e-14)
    result['metric_draws']['half', 2027, 'RAW_ADAPT', 'calibrated'][1, 0] = np.nan
    assert np.isnan(p.interaction(result, config, 'RAW_ADAPT', 'calibrated')[1][1, 0])


def test_generalized_summary_counts_and_relative_direction():
    result, config = summary_fixture()
    rows = p.summary_rows(result, config)
    assert {k: len(v) for k, v in rows.items()} == {'arm_bands': 120, 'contrast_bands': 200,
           'policy_contrast_bands': 100, 'repeat_points': 360, 'relative_bce_bands': 8,
           'training_amount_interaction_bands': 20}
    row = next(x for x in rows['relative_bce_bands'] if x['family'] == 'full' and x['candidate'] == 'RAW_ADAPT')
    assert row['point'] == pytest.approx(-.2)
    assert all(x['point'] == pytest.approx(.2 if x['candidate'] == 'RAW_ADAPT' else .3)
               for x in rows['training_amount_interaction_bands'])


def test_graph_rejects_duplicate_and_foreign_context():
    c = {'repeats': [2027, 2028, 2029], 'folds': list(range(5))}
    contexts = p.expected_contexts(c)
    manifest = [{'parent_id': x} for x in contexts]
    graph = {'cells': [x + '::' + a for x in contexts for a in p.ARMS],
             'profiles': [x + '::' + k for x in contexts for k in p.KEYS.values()]}
    controls = [{'context': x, 'arm': a} for x in contexts for a in ('ADD_F', 'HGB4_F')]
    assert p.check_graph(c, graph, manifest, controls) == contexts
    malformed = deepcopy(graph)
    malformed['cells'][-1] = malformed['cells'][0]
    with pytest.raises(ValueError, match='graph'):
        p.check_graph(c, malformed, manifest, controls)
    controls[-1]['context'] = 'foreign'
    with pytest.raises(ValueError, match='control'):
        p.check_graph(c, graph, manifest, controls)


def test_compute_import_is_the_unchanged_shared_engine():
    from ecg_smart_attenuation_analysis_v5.statistics import compute
    assert p.compute is compute


def test_stability_uses_source_agree_schema_and_saved_arrays(tmp_path):
    config = {'repeats': [2027, 2028, 2029], 'folds': list(range(5)), 'views': ['raw', 'calibrated']}
    source, output = tmp_path / 'source', tmp_path / 'output'
    (source / 'tables').mkdir(parents=True)
    (output / 'tables').mkdir(parents=True)
    cells, rows, selected = [], [], []
    for r in config['repeats']:
        for fold in config['folds']:
            for half in (0, 1):
                selected.append({'context': f'half/r{r}/f{fold}/h{half}',
                                 'RAW_ADAPT_alpha': .25, 'RAW_1SE_BASELINE_alpha': 1.})
                for arm in p.STABILITY_ARMS:
                    cells.append({'family': 'half', 'repeat': r, 'fold': fold, 'half': half, 'arm': arm,
                                  'rows': np.arange(4), 'raw': np.array([.1, .2, .6, .9]),
                                  'calibrated': np.array([.1, .2, .6, .9]), 'decisions': np.array([False, False, True, True])})
            for arm in p.STABILITY_ARMS:
                row = {'repeat': r, 'fold': fold, 'arm': arm, 'policy_agreement': 1.,
                       'spearman_raw': 1., 'spearman_calibrated': 1., 'spearman_raw_reason': None,
                       'spearman_calibrated_reason': None, 'mean_abs_diff_raw': 0., 'mean_abs_diff_calibrated': 0.}
                if arm != 'GLOBAL':
                    a = .25 if arm == 'RAW_ADAPT' else 1.
                    row.update(selected_alpha_h0=a, selected_alpha_h1=a, selected_alpha_agree=True)
                rows.append(row)
    pd.DataFrame(rows).to_csv(source / 'tables/half_stability.csv', index=False)
    pd.DataFrame(selected).to_csv(output / 'tables/selected_alpha.csv', index=False)
    p.stability(cells, config, source, output)
    receipt = p.read(output / 'verification/stability.json')
    assert receipt['passed'] and receipt['checks'] == 315
    result = pd.read_csv(output / 'tables/half_stability.csv')
    assert result[result.arm != 'GLOBAL'].selected_alpha_agreement.all()
