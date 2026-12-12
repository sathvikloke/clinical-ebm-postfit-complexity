import copy
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ecg_regularized_head_analysis_v10 import inputs


def frame():
    eta = np.array([-2., .2, 3.])
    return pd.DataFrame({'row_key': ['a', 'b', 'c'], 'logit': eta,
                         'probability': expit(eta), 'policy_positive': expit(eta) >= .5})


def test_alignment_is_by_key_not_order():
    f = frame().iloc[[2, 0, 1]].reset_index(drop=True)
    p, decisions, eta = inputs.validate_prediction(f, ['a', 'b', 'c'], .5, expected_n=3, expected_positive=2)
    np.testing.assert_array_equal(eta, [-2, .2, 3])
    np.testing.assert_array_equal(decisions, [False, True, True])
    np.testing.assert_array_equal(p, expit(eta))


@pytest.mark.parametrize('defect', ['duplicate', 'missing', 'wrong_key', 'nan_logit', 'nan_probability',
                                    'wrong_probability', 'integer_policy', 'wrong_policy', 'extra_column'])
def test_rejects_bad_export(defect):
    f = frame()
    if defect == 'duplicate':
        f.loc[1, 'row_key'] = 'a'
    elif defect == 'missing':
        f = f.iloc[:2]
    elif defect == 'wrong_key':
        f.loc[0, 'row_key'] = 'x'
    elif defect == 'nan_logit':
        f.loc[0, 'logit'] = np.nan
    elif defect == 'nan_probability':
        f.loc[0, 'probability'] = np.nan
    elif defect == 'wrong_probability':
        f.loc[0, 'probability'] = .2
    elif defect == 'integer_policy':
        f['policy_positive'] = f.policy_positive.astype(int)
    elif defect == 'wrong_policy':
        f.loc[0, 'policy_positive'] = True
    else:
        f['y'] = [0, 1, 1]
    with pytest.raises(ValueError):
        inputs.validate_prediction(f, ['a', 'b', 'c'], .5)


@pytest.mark.parametrize('kwargs', [{'expected_n': 4}, {'expected_positive': 3}])
def test_rejects_wrong_counts(kwargs):
    with pytest.raises(ValueError):
        inputs.validate_prediction(frame(), ['a', 'b', 'c'], .5, **kwargs)


def alias_fixture():
    p, d, eta = inputs.validate_prediction(frame(), ['a', 'b', 'c'], .5)
    ref = {'file_kind': 'ALIAS', 'selected_lambda': '0', 'prediction_path': 'free.parquet',
           'prediction_sha256': 'abc', 'sidecar': {'cutoff_repr': '0.5'}}
    cell = {'calibrated': p.copy(), 'decisions': d.copy()}
    provenance = {'path': 'free.parquet', 'sha256': 'abc', 'cutoff': .5}
    return ref, cell, p, d, eta, provenance, eta.copy()


def test_alias_requires_exact_values_and_identity():
    inputs.validate_alias(*alias_fixture())
    for field in ['path', 'hash', 'probability', 'policy', 'logit', 'cutoff', 'lambda']:
        ref, cell, p, d, eta, provenance, free_eta = alias_fixture()
        if field == 'path':
            ref['prediction_path'] = 'different.parquet'
        elif field == 'hash':
            ref['prediction_sha256'] = 'xyz'
        elif field == 'probability':
            p[0] += 1e-15
        elif field == 'policy':
            d[0] = ~d[0]
        elif field == 'logit':
            eta[0] += 1e-15
        elif field == 'cutoff':
            ref['sidecar']['cutoff_repr'] = '0.49'
        else:
            ref['selected_lambda'] = '.01'
        with pytest.raises(ValueError):
            inputs.validate_alias(ref, cell, p, d, eta, provenance, free_eta)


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


def test_changed_source_hash_rejected_before_read(tmp_path):
    path = tmp_path / 'source.txt'
    path.write_text('original')
    frozen = {'source.txt': inputs.sha(path)}
    path.write_text('changed')
    collector = inputs.old._Collector({'repo_root': str(tmp_path)}, frozen)
    with pytest.raises(ValueError, match='changed since analysis freeze'):
        collector.add('source.txt')
