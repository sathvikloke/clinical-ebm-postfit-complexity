import json

import numpy as np
import pandas as pd
import pytest

from ecg_two_component_analysis_v9 import inputs as m


def test_alignment_reorders_exact_universe():
    f = pd.DataFrame({'row_key': ['b', 'a'], 'value': [20, 10]})
    out = m.align_frame(f, ['a', 'b'])
    assert out.value.tolist() == [10, 20]
    assert out.row_key.tolist() == ['a', 'b']


@pytest.mark.parametrize('keys', [['a', 'a'], ['a', 'z'], ['a', None]])
def test_wrong_duplicate_or_missing_keys_rejected(keys):
    with pytest.raises(ValueError):
        m.align_frame(pd.DataFrame({'row_key': keys}), ['a', 'b'])


def test_missing_analysis_freeze_blocks_before_any_payload(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('array read occurred before analysis freeze')
    monkeypatch.setattr(pd, 'read_parquet', fail)
    with pytest.raises(ValueError, match='analysis freeze required'):
        m.load_block('ctg', {'repo_root': str(tmp_path), 'output_root': 'new'})


def test_collector_hashes_bytes_without_parsing(tmp_path, monkeypatch):
    (tmp_path / 'labels.parquet').write_bytes(b'opaque synthetic payload')
    monkeypatch.setattr(pd, 'read_parquet', lambda *a, **k: pytest.fail('parsed outcomes'))
    collector = m._Collector({'repo_root': str(tmp_path)})
    digest = m.sha(tmp_path / 'labels.parquet')
    collector.add('labels.parquet', digest)
    assert collector.files == {'labels.parquet': digest}
    with pytest.raises(ValueError, match='source hash mismatch'):
        collector.add('labels.parquet', '0' * 64)


def test_prediction_reorders_and_checks_cutoff(tmp_path):
    p = tmp_path / 'prediction.parquet'
    pd.DataFrame({'row_key': ['x:2', 'x:1'], 'probability': [.8, .2],
                  'logit': [1.4, -1.4], 'policy_positive': [True, False]}).to_parquet(p)
    rec = m._record('ctg/full/r2027/f0', 'FREE_MI', p.name, m.sha(p), .5, kind='v9')
    collector = m._Collector({'repo_root': str(tmp_path)})
    values, decisions, eta = m._prediction(rec, ['x:1', 'x:2'], collector, {})
    np.testing.assert_array_equal(values, [.2, .8])
    np.testing.assert_array_equal(decisions, [False, True])
    np.testing.assert_array_equal(eta, [-1.4, 1.4])
    with pytest.raises(ValueError, match='saved policy'):
        m._prediction({**rec, 'cutoff': .9}, ['x:1', 'x:2'], collector, {})


def test_historical_profile_filter_and_derivation_keys(tmp_path):
    p = tmp_path / 'historical.parquet'
    pd.DataFrame({'row_index': [3, 1, 3, 1], 'profile_key': ['RAW/alpha_0p0'] * 2 + ['COMMON/alpha_1p0'] * 2,
                  'calibrated': [.4, .2, .8, .1], 'policy_positive': [False, False, True, False]}).to_parquet(p)
    rec = m._record('smart_development/full/r2027/f0', 'HIST_A100', p.name, m.sha(p), .5,
                    profile_key='COMMON/alpha_1p0')
    values, decisions, eta = m._prediction(rec, ['smart_derivation:1', 'smart_derivation:3'],
                                          m._Collector({'repo_root': str(tmp_path)}), {})
    np.testing.assert_array_equal(values, [.1, .8])
    assert eta is None


def test_frozen_inventory_rejects_unbound_source(tmp_path):
    (tmp_path / 'x').write_bytes(b'x')
    collector = m._Collector({'repo_root': str(tmp_path)}, {})
    with pytest.raises(ValueError, match='absent or changed'):
        collector.add('x')


def test_context_registry_has_expected_full_half_cardinality():
    assert len(m.expected_contexts('smart_transport')) == 3
    assert len(m.expected_contexts('smart_development')) == 45
    assert m._cell_meta('smart_development/half/r2029/f4/h1') == {
        'context': 'smart_development/half/r2029/f4/h1', 'family': 'half', 'repeat': 2029, 'fold': 4, 'half': 1}


def _public_fixture():
    keys = [f'row:{i}' for i in range(10)]
    rows = []
    for context in m.expected_contexts('ctg'):
        fold = m._cell_meta(context)['fold']
        for i in range(10):
            rows.append({'ctx': context, 'row': i, 'role': 'eval' if i // 2 == fold else 'train'})
    return {
        'cohort': pd.DataFrame({'row_key': keys, 'group': keys}),
        'labels': pd.DataFrame({'row_key': keys[::-1], 'y': [i % 2 for i in range(9, -1, -1)]}),
        'memberships': pd.DataFrame(rows),
    }


def test_public_label_join_and_half_evaluation_partitions(monkeypatch):
    fixture = _public_fixture()
    monkeypatch.setattr(pd, 'read_parquet', lambda path, columns=None: fixture[path][columns].copy())
    class Collector:
        def add(self, path):
            return path
    keys, y, groups, evaluation = m._labels_and_groups('ctg', {k: k for k in fixture}, Collector())
    np.testing.assert_array_equal(y, np.arange(10) % 2)
    assert len(evaluation) == 45
    np.testing.assert_array_equal(evaluation['ctg/full/r2027/f0'], evaluation['ctg/half/r2027/f0/h1'])


def test_half_membership_mismatch_rejected(monkeypatch):
    fixture = _public_fixture()
    memberships = fixture['memberships']
    chosen = memberships.ctx == 'ctg/half/r2027/f0/h1'
    memberships.loc[chosen & memberships.row.eq(0), 'role'] = 'train'
    memberships.loc[chosen & memberships.row.eq(2), 'role'] = 'eval'
    monkeypatch.setattr(pd, 'read_parquet', lambda path, columns=None: fixture[path][columns].copy())
    class Collector:
        def add(self, path):
            return path
    with pytest.raises(ValueError, match='full/half evaluation mismatch'):
        m._labels_and_groups('ctg', {k: k for k in fixture}, Collector())
