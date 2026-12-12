import copy
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ecg_termwise_analysis_v11 import inputs

CTX = 'ctg/full/r2027/f0'


def frame():
    eta = np.array([-2., .2, 3.])
    return pd.DataFrame({'context_id': [CTX] * 3, 'row_key': ['a', 'b', 'c'],
                         'logit': eta, 'probability': expit(eta)})


def test_alignment_uses_key_not_position_and_verifies_original_order_digest():
    f = frame().iloc[[2, 0, 1]].reset_index(drop=True)
    p, eta = inputs.validate_prediction(f, ['a', 'b', 'c'], CTX, expected_n=3,
                                        ordered_keys_digest=inputs.keys_digest(f.row_key))
    np.testing.assert_array_equal(eta, [-2, .2, 3])
    np.testing.assert_array_equal(p, expit(eta))
    with pytest.raises(ValueError, match='ordered row key digest'):
        inputs.validate_prediction(f, ['a', 'b', 'c'], CTX, ordered_keys_digest=inputs.keys_digest(['a', 'b', 'c']))


@pytest.mark.parametrize('defect', ['duplicate', 'missing', 'wrong_key', 'nan_key', 'nan_logit', 'nan_probability',
                                    'wrong_probability', 'wrong_context', 'nan_context', 'extra_column', 'float32'])
def test_rejects_bad_export(defect):
    f = frame()
    if defect == 'duplicate':
        f.loc[1, 'row_key'] = 'a'
    elif defect == 'missing':
        f = f.iloc[:2]
    elif defect == 'wrong_key':
        f.loc[0, 'row_key'] = 'x'
    elif defect == 'nan_key':
        f.loc[0, 'row_key'] = None
    elif defect == 'nan_logit':
        f.loc[0, 'logit'] = np.nan
    elif defect == 'nan_probability':
        f.loc[0, 'probability'] = np.nan
    elif defect == 'wrong_probability':
        f.loc[0, 'probability'] = .2
    elif defect == 'wrong_context':
        f.loc[0, 'context_id'] = 'ctg/full/r2027/f1'
    elif defect == 'nan_context':
        f.loc[0, 'context_id'] = None
    elif defect == 'extra_column':
        f['y'] = [0, 1, 1]
    else:
        f['logit'] = f.logit.astype('float32')
    with pytest.raises(ValueError):
        inputs.validate_prediction(f, ['a', 'b', 'c'], CTX)


def test_rejects_wrong_row_count():
    with pytest.raises(ValueError, match='row count'):
        inputs.validate_prediction(frame(), ['a', 'b', 'c'], CTX, expected_n=4)


def test_saturation_retains_finite_native_logits():
    f = pd.DataFrame({'context_id': [CTX, CTX], 'row_key': ['a', 'b'],
                      'logit': [-1000., 1000.], 'probability': [0., 1.]})
    p, eta = inputs.validate_prediction(f, ['a', 'b'], CTX)
    np.testing.assert_array_equal(p, [0., 1.])
    np.testing.assert_array_equal(eta, [-1000., 1000.])


def test_missing_freeze_prevents_outcome_access(tmp_path, monkeypatch):
    config = {'repo_root': str(tmp_path), 'output_root': 'outputs',
              'blocks': {'ctg': {'arms': ['FREE_MI', inputs.ARM]}}}
    monkeypatch.setattr(inputs.pd, 'read_parquet', lambda *args, **kwargs: pytest.fail('opened outcomes before freeze'))
    with pytest.raises(ValueError, match='freeze required'):
        inputs.load_block('ctg', config)


def test_mutated_config_prevents_outcome_access(tmp_path, monkeypatch):
    config = {'repo_root': str(tmp_path), 'output_root': 'outputs',
              'blocks': {'ctg': {'arms': ['FREE_MI', inputs.ARM]}}}
    (tmp_path / 'outputs').mkdir()
    frozen = copy.deepcopy(config)
    frozen['blocks']['ctg']['arms'].append('UNFROZEN_ARM')
    (tmp_path / 'outputs/ANALYSIS_FREEZE.json').write_text(json.dumps({'config': frozen, 'sources': {'a': 'b'}}))
    monkeypatch.setattr(inputs.pd, 'read_parquet', lambda *args, **kwargs: pytest.fail('opened outcomes with changed config'))
    with pytest.raises(ValueError, match='freeze/config mismatch'):
        inputs.load_block('ctg', config)


def test_changed_source_hash_rejected(tmp_path):
    path = tmp_path / 'source.txt'
    path.write_text('original')
    frozen = {'source.txt': inputs.sha(path)}
    path.write_text('changed')
    collector = inputs.old._Collector({'repo_root': str(tmp_path)}, frozen)
    with pytest.raises(ValueError, match='changed since analysis freeze'):
        collector.add('source.txt')


def test_restore_native_logits_preserves_selected_scalar_alias(monkeypatch):
    p = np.array([.2, .8])
    eta = np.log(p / (1 - p))
    cells = [{'context': CTX, 'arm': a, 'calibrated': p.copy()}
             for a in ['FREE_MI', 'EXACT_NEST_CAL_PAIRED', 'HIST_GLOBAL']]
    records = [{'context': CTX, 'arm': 'FREE_MI', 'kind': 'v9'},
               {'context': CTX, 'arm': 'EXACT_NEST_CAL_PAIRED', 'kind': 'v9_alias'},
               {'context': CTX, 'arm': 'HIST_GLOBAL', 'kind': 'historical'}]
    calls = []
    def prediction(ref, keys, collector, cache):
        calls.append(ref['arm'])
        np.testing.assert_array_equal(keys, ['a', 'b'])
        return p.copy(), np.array([False, True]), eta.copy()
    monkeypatch.setattr(inputs.old, '_prediction', prediction)
    extras = {'logits': {(CTX, 'FREE_MI'): eta.copy()}}
    inputs.restore_native_logits(cells, extras, records, np.array(['a', 'b']), {CTX: np.array([0, 1])}, None)
    assert calls == ['FREE_MI', 'EXACT_NEST_CAL_PAIRED']
    np.testing.assert_array_equal(extras['logits'][(CTX, 'EXACT_NEST_CAL_PAIRED')], eta)
    assert (CTX, 'HIST_GLOBAL') not in extras['logits']


def test_restore_native_logits_rejects_different_source_probabilities(monkeypatch):
    cells = [{'context': CTX, 'arm': 'EXACT_NEST_CAL_PAIRED', 'calibrated': np.array([.2, .8])}]
    records = [{'context': CTX, 'arm': 'EXACT_NEST_CAL_PAIRED', 'kind': 'v9_alias'}]
    monkeypatch.setattr(inputs.old, '_prediction', lambda *args: (np.array([.3, .8]), None, np.zeros(2)))
    with pytest.raises(ValueError, match='source probability mismatch'):
        inputs.restore_native_logits(cells, {'logits': {}}, records, np.array(['a', 'b']), {CTX: np.array([0, 1])}, None)


def test_sealed_index_preserves_repository_relative_entries(tmp_path):
    index = {'artifacts': [
        {'path': 'private/prediction.parquet', 'sha256': 'a'},
        {'path': 'docs/result.csv', 'repo_relative': True, 'sha256': 'b'},
    ]}
    p = tmp_path / 'index.json'
    p.write_text(json.dumps(index))
    collector = inputs.old._Collector({'repo_root': str(tmp_path)})
    result = inputs._sealed_index(collector, 'index.json', inputs.sha(p), 'artifacts/package')
    assert result == {'artifacts/package/private/prediction.parquet': 'a', 'docs/result.csv': 'b'}


@pytest.mark.parametrize('entry', [
    {'path': '../escape', 'sha256': 'x'},
    {'path': '/absolute', 'sha256': 'x'},
    {'path': 'x', 'sha256': 'x', 'repo_relative': 'false'},
])
def test_sealed_index_rejects_ambiguous_paths(tmp_path, entry):
    p = tmp_path / 'index.json'
    p.write_text(json.dumps({'artifacts': [entry]}))
    collector = inputs.old._Collector({'repo_root': str(tmp_path)})
    with pytest.raises(ValueError):
        inputs._sealed_index(collector, 'index.json', inputs.sha(p), 'artifacts/package')


def test_sealed_index_rejects_duplicate_normalized_paths(tmp_path):
    p = tmp_path / 'index.json'
    p.write_text(json.dumps({'artifacts': [
        {'path': 'private/data', 'sha256': 'a'},
        {'path': 'artifacts/package/private/data', 'sha256': 'a', 'repo_relative': True},
    ]}))
    collector = inputs.old._Collector({'repo_root': str(tmp_path)})
    with pytest.raises(ValueError, match='duplicate indexed source'):
        inputs._sealed_index(collector, 'index.json', inputs.sha(p), 'artifacts/package')
