import json

import numpy as np
import pytest

from ecg_termwise_analysis_v11 import analysis as new
from ecg_two_component_analysis_v9 import analysis as old


def fixture():
    cfg = {'repeats': [2027, 2028, 2029], 'bootstrap': {
        'minimum_valid_draws': 8, 'quantiles': [.025, .975], 'quantile_method': 'linear'}}
    block = {'dataset': 'synthetic', 'families': ['full', 'half'], 'arms': ['A', 'B'],
        'contrasts': [{'candidate': 'A', 'reference': 'B', 'primary': True}]}
    result = {k: {} for k in ('metric_point', 'metric_draws', 'policy_point', 'policy_draws')}
    for family in block['families']:
        for r in cfg['repeats']:
            for a in block['arms']:
                p = np.array([.7, .5, .8, .25, .1]) + (.01 if a == 'A' else 0)
                if family == 'half':
                    p += .01 if a == 'A' else .02
                d = p + np.arange(10)[:, None] * .001
                result['metric_point'][family, r, a, 'calibrated'] = p
                result['metric_draws'][family, r, a, 'calibrated'] = d
                result['policy_point'][family, r, a] = p
                result['policy_draws'][family, r, a] = d
    result['weight_sha256'] = 'fixed'
    return cfg, block, result


def test_metrics_only_summary_parity_and_relative_denominator():
    cfg, block, result = fixture()
    expected = old.make_summaries(result, block, cfg)
    actual = new.make_summaries({k: v for k, v in result.items() if not k.startswith('policy')}, block, cfg)
    for key in actual:
        ref = expected[key]
        if key == 'repeat_metrics':
            ref = [row for row in ref if row['kind'] == 'metric']
        assert actual[key] == ref
    row = actual['relative_bce'][0]
    assert row['point'] == pytest.approx(100 * (.26 - .25) / .25)
    assert len(actual['primary']) == 4
    assert not any('policy' in name for name in actual)


def test_defined_draw_rule_and_invalid_indices():
    cfg, block, result = fixture()
    for key in result['metric_draws']:
        if key[2] == 'A':
            result['metric_draws'][key][:3, 3] = np.nan
    result = new.make_summaries(result, block, cfg)
    row = result['primary'][0]
    assert row['n_valid'] == 7
    assert not row['descriptive_range_available']
    assert json.loads(row['invalid_draw_indices']) == [0, 1, 2]
    assert row['ci_lower'] is None


def test_historical_merge_checksum_and_shapes(tmp_path):
    _, _, result = fixture()
    keys = [k for k in result['metric_point'] if k[2] == 'B']
    (tmp_path / 'draw_keys.json').write_text(json.dumps({'metrics': keys, 'metric_names': new.METRICS,
        'weight_sha256': 'fixed'}))
    np.savez(tmp_path / 'draws.npz', metric_point=np.stack([result['metric_point'][k] for k in keys]),
        metrics=np.stack([result['metric_draws'][k] for k in keys]))
    candidate = {kind: {k: v for k, v in result[kind].items() if k[2] == 'A'}
                 for kind in ('metric_point', 'metric_draws')}
    candidate['weight_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='multiplicities'):
        new.merge_saved(candidate, tmp_path, {'A', 'B'})
    candidate['weight_sha256'] = 'fixed'
    merged = new.merge_saved(candidate, tmp_path, {'A', 'B'})
    assert set(merged['metric_point']) == set(result['metric_point'])
    for k in result['metric_draws']:
        np.testing.assert_array_equal(merged['metric_draws'][k], result['metric_draws'][k])
    with pytest.raises(ValueError, match='collide'):
        new.merge_saved(merged, tmp_path, {'A', 'B'})
