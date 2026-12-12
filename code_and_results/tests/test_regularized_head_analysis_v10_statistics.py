import json

import numpy as np
import pytest

from ecg_regularized_head_analysis_v10.analysis import merge_saved
from ecg_two_component_analysis_v9.analysis import METRICS, POLICIES, make_summaries


def fixture(tmp_path):
    mk = [('full', r, 'FREE_MI', 'calibrated') for r in (2027, 2028, 2029)]
    pk = [k[:3] for k in mk]
    points = np.arange(15).reshape(3, 5) / 20 + .1
    draws = np.repeat(points[:, None, :], 10, axis=1) + np.arange(10)[None, :, None] / 100
    np.savez(tmp_path / 'draws.npz', metrics=draws, metric_point=points,
             policy=draws, policy_point=points)
    keys = dict(metrics=mk, policy=pk, metric_names=list(METRICS),
                policy_names=list(POLICIES), weight_sha256='weights')
    (tmp_path / 'draw_keys.json').write_text(json.dumps(keys))
    ridge = {'weight_sha256': 'weights'}
    for kind, records in [('metric', mk), ('policy', pk)]:
        ridge[kind + '_point'] = {(*k[:2], 'RIDGE_MI_NESTED', *k[3:]): points[i].copy() for i, k in enumerate(records)}
        ridge[kind + '_draws'] = {(*k[:2], 'RIDGE_MI_NESTED', *k[3:]): draws[i].copy() for i, k in enumerate(records)}
    return ridge, points, draws


def test_saved_alias_has_exact_zero_paired_contrasts(tmp_path):
    ridge, points, draws = fixture(tmp_path)
    arms = ['RIDGE_MI_NESTED', 'FREE_MI']
    result = merge_saved(ridge, tmp_path, arms)
    for i, repeat in enumerate((2027, 2028, 2029)):
        np.testing.assert_array_equal(result['metric_point']['full', repeat, 'FREE_MI', 'calibrated'], points[i])
        np.testing.assert_array_equal(result['metric_draws']['full', repeat, 'FREE_MI', 'calibrated'], draws[i])
    tables = make_summaries(result, {'dataset': 'synthetic', 'families': ['full'], 'arms': arms,
        'contrasts': [{'candidate': arms[0], 'reference': arms[1], 'primary': True}]},
        {'bootstrap': {'minimum_valid_draws': 10}})
    assert len(tables['primary']) == 2
    for row in tables['contrasts'] + tables['relative_bce'] + tables['policy_contrasts']:
        assert row['point'] == row['ci_lower'] == row['ci_upper'] == 0


def test_mismatched_random_stream_rejected(tmp_path):
    ridge, _, _ = fixture(tmp_path)
    ridge['weight_sha256'] = 'other'
    with pytest.raises(ValueError, match='multiplicities'):
        merge_saved(ridge, tmp_path, ['RIDGE_MI_NESTED', 'FREE_MI'])


def test_missing_arm_and_collision_rejected(tmp_path):
    ridge, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='Incomplete arm'):
        merge_saved(ridge, tmp_path, ['RIDGE_MI_NESTED', 'FREE_MI', 'absent'])
    for kind in ('metric', 'policy'):
        for suffix in ('_point', '_draws'):
            values = ridge[kind + suffix]
            key = next(iter(values))
            values[(*key[:2], 'FREE_MI', *key[3:])] = values[key]
    with pytest.raises(ValueError, match='collide'):
        merge_saved(ridge, tmp_path, ['RIDGE_MI_NESTED', 'FREE_MI'])


def test_wrong_draw_count_rejected(tmp_path):
    ridge, _, _ = fixture(tmp_path)
    ridge['metric_draws'] = {k: v[:5] for k, v in ridge['metric_draws'].items()}
    with pytest.raises(ValueError, match='dimensions'):
        merge_saved(ridge, tmp_path, ['RIDGE_MI_NESTED', 'FREE_MI'])


def test_relative_contrast_uses_paired_draws_and_ratio_of_repeat_means(tmp_path):
    ridge, points, draws = fixture(tmp_path)
    for index, key in enumerate(sorted(ridge['metric_point'])):
        ridge['metric_point'][key][3] += .02 * (index + 1)
        ridge['metric_draws'][key][:, 3] += .02 * (index + 1) + np.arange(10) / 1000
    arms = ['RIDGE_MI_NESTED', 'FREE_MI']
    result = merge_saved(ridge, tmp_path, arms)
    tables = make_summaries(result, {'dataset': 'synthetic', 'families': ['full'], 'arms': arms,
        'contrasts': [{'candidate': arms[0], 'reference': arms[1], 'primary': True}]},
        {'bootstrap': {'minimum_valid_draws': 10}})
    row = tables['relative_bce'][0]
    expected_point = 100 * .04 / points[:, 3].mean()
    expected_draws = 100 * (.04 + np.arange(10) / 1000) / draws[:, :, 3].mean(axis=0)
    assert row['point'] == pytest.approx(expected_point)
    assert row['ci_lower'] == pytest.approx(np.quantile(expected_draws, .025))
    assert row['ci_upper'] == pytest.approx(np.quantile(expected_draws, .975))
