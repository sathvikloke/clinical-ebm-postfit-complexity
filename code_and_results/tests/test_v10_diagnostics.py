import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from ecg_v10_diagnostics import check, distributions as dist, inputs, losses, package, reporting
from ecg_v10_diagnostics.cli import main as cli_main

REPEATS = [2027, 2028, 2029]


def block_cfg(folds, families):
    return {'reference': 'EXACT_REF', 'families': families, 'folds': folds,
            'halves': {f: (2 if f == 'half' else 1) for f in families}, 'contexts': 0}


def synth_cfg(tmp_path):
    cfg = {'candidate': 'FREE_MI', 'repeats': REPEATS, 'definition_version': 'test',
           'blocks': {'smart_transport': {**block_cfg(1, ['full']), 'contexts': 3},
                      'ctg': {**block_cfg(2, ['full', 'half']), 'contexts': 18}},
           'expected_contexts': 21, 'interval_label': 'test-range',
           'definitions': {'concentration_q': [0.01, 0.05, 0.10, 0.20], 'confidence_tau': [0.9, 0.99],
                           'reconciliation_tolerance': 1e-10},
           'forbidden_prefixes': ['artifacts/regularized_head', 'docs/results/regularized_head_v10'],
           'repo_root': str(tmp_path)}
    return cfg


def make_pairs(block, bc, seed):
    rng = np.random.default_rng(seed)
    pairs = []
    if block == 'smart_transport':
        n = 37
        y = (rng.random(n) < 0.3).astype(np.int8)
        keys = np.array([f'smart_external:{i}' for i in range(n)])
        for r in REPEATS:
            pairs.append({'block': block, 'context': f'{block}/full/r{r}', 'family': 'full', 'repeat': r, 'fold': 0,
                          'half': None, 'keys': keys, 'y': y, 'p_candidate': rng.random(n), 'p_reference': rng.random(n)})
        return pairs
    n = 41
    y = (rng.random(n) < 0.4).astype(np.int8)
    keys = np.array([f'ctg:{i}' for i in range(n)])
    for r in REPEATS:
        perm = rng.permutation(n)
        folds = [np.sort(perm[:13]), np.sort(perm[13:])]
        for f, rows in enumerate(folds):
            for family, halves in (('full', [None]), ('half', [0, 1])):
                for h in halves:
                    ctx = f'{block}/{family}/r{r}/f{f}' + ('' if h is None else f'/h{h}')
                    pairs.append({'block': block, 'context': ctx, 'family': family, 'repeat': r, 'fold': f, 'half': h,
                                  'keys': keys[rows], 'y': y[rows], 'p_candidate': rng.random(len(rows)),
                                  'p_reference': rng.random(len(rows))})
    return pairs


def comp_loader(block, pair):
    rng = np.random.default_rng(len(pair['keys']) + pair['repeat'])
    n = 50
    z = rng.normal(size=n)
    I = rng.normal(size=n) * 0.3
    return ({'z': z, 'I': I, 'y': (rng.random(n) < 0.4).astype(np.int8)},
            {'z': rng.normal(size=len(pair['keys'])) + 0.5, 'I': rng.normal(size=len(pair['keys']))})


def synth_v9_tables(cfg, all_pairs):
    cells, reps, prim, hmf = [], [], [], []
    for block, bc in cfg['blocks'].items():
        cv = check.context_values(all_pairs[block])
        for ctx, v in cv.items():
            for arm, key in (('FREE_MI', 'candidate'), (bc['reference'], 'reference')):
                cells.append({'context': ctx, 'arm': arm, 'metric': 'bce', 'point': v[key], 'n': v['n'], 'events': int(v['y'].sum())})
        fams = {}
        for family in bc['families']:
            fv = check.family_values(cv, family)
            fams[family] = fv
            for arm, key in (('FREE_MI', 'candidate'), (bc['reference'], 'reference')):
                for year, val in fv[key][0].items():
                    reps.append({'dataset': block, 'family': family, 'arm': arm, 'repeat': year, 'metric': 'bce', 'kind': 'metric', 'point': val})
            base = {'dataset': block, 'family': family, 'id': 'C01', 'candidate': 'FREE_MI', 'reference': bc['reference']}
            prim.append({**base, 'scale': 'absolute', 'point': fv['d'][1], 'candidate_mean': fv['candidate'][1],
                         'reference_mean': fv['reference'][1], 'ci_lower': -1.0, 'ci_upper': 1.0,
                         **{f'diff_r{y}': fv['d'][0][y] for y in REPEATS}})
            prim.append({**base, 'scale': 'relative_percent', 'point': 100 * fv['d'][1] / fv['reference'][1],
                         'candidate_mean': fv['candidate'][1], 'reference_mean': fv['reference'][1], 'ci_lower': -2.0, 'ci_upper': 2.0,
                         **{f'diff_r{y}': None for y in REPEATS}})
        if 'half' in fams:
            a, b = fams['half'], fams['full']
            hmf.append({'dataset': block, 'id': 'C01', 'metric': 'bce', 'scale': 'absolute', 'half_effect': a['d'][1],
                        'full_effect': b['d'][1], 'point': a['d'][1] - b['d'][1]})
            ra = 100 * a['d'][1] / a['reference'][1]
            rb = 100 * b['d'][1] / b['reference'][1]
            hmf.append({'dataset': block, 'id': 'C01', 'metric': 'bce', 'scale': 'relative_percent', 'half_effect': ra,
                        'full_effect': rb, 'point': ra - rb})
    return {'cell_metrics.csv': pd.DataFrame(cells), 'repeat_metrics.csv': pd.DataFrame(reps),
            'primary.csv': pd.DataFrame(prim), 'half_minus_full.csv': pd.DataFrame(hmf)}


@pytest.fixture
def synth(tmp_path):
    cfg = synth_cfg(tmp_path)
    all_pairs = {b: make_pairs(b, bc, i) for i, (b, bc) in enumerate(cfg['blocks'].items())}
    v9 = synth_v9_tables(cfg, all_pairs)
    return cfg, all_pairs, v9


def test_cancellation_fixture_and_top_share():
    rows = losses.concentration(['a', 'b'], [1.0, 0.0], [0.0, 0.5], qs=(0.5,))
    r = rows[0]
    assert r['P'] == 1.0 and r['N'] == 0.5 and r['D'] == 0.5
    assert r['k'] == 1 and r['concentration_share'] == 1.0
    assert r['concentration_share'] != r['top_P'] / r['D']
    pair = {'block': 'x', 'context': 'x/full/r1', 'family': 'full', 'repeat': 1, 'fold': 0, 'half': None,
            'keys': np.array(['a', 'b']), 'y': np.array([0, 1]),
            'p_candidate': np.array([1 - math.exp(-2.0), 1.0]),
            'p_reference': np.array([0.0, math.exp(-1.0)])}
    triples = losses.context_records([pair])
    d = triples[0][2]
    np.testing.assert_allclose(d, [2.0, -1.0], atol=1e-12)
    P = np.maximum(d, 0).sum() / 2
    N = np.maximum(-d, 0).sum() / 2
    assert abs(P - 1.0) < 1e-12 and abs(N - 0.5) < 1e-12 and abs((P - N) - 0.5) < 1e-12


def test_equal_fold_weight_not_pooled_mean():
    bc = block_cfg(2, ['full'])
    p0 = {'block': 'b', 'context': 'b/full/r1/f0', 'family': 'full', 'repeat': 1, 'fold': 0, 'half': None,
          'keys': np.array(['k0']), 'y': np.array([1]), 'p_candidate': np.array([math.exp(-2.0)]), 'p_reference': np.array([1.0])}
    p1 = {'block': 'b', 'context': 'b/full/r1/f1', 'family': 'full', 'repeat': 1, 'fold': 1, 'half': None,
          'keys': np.array(['k1', 'k2', 'k3']), 'y': np.array([0, 1, 0]),
          'p_candidate': np.array([0.3, 0.6, 0.2]), 'p_reference': np.array([0.3, 0.6, 0.2])}
    recs = [t[0] for t in losses.context_records([p0, p1])]
    rep, fam, cls, _ = losses.summaries(recs, 'b', bc, [1], 'c')
    D = fam[0]['contrast_D']
    assert abs(D - 1.0) < 1e-12
    pooled = (2.0 + 0 + 0 + 0) / 4
    assert abs(pooled - 0.5) < 1e-12 and abs(D - pooled) > 0.4


def test_half_probability_averaging_differs_from_metric_averaging():
    y = np.array([1, 0, 1, 0, 0])
    pa = np.array([0.9, 0.8, 0.2, 0.1, 0.4])
    pb = np.array([0.1, 0.05, 0.95, 0.6, 0.1])
    metric_avg = 0.5 * (losses.bce_terms(y, pa).mean() + losses.bce_terms(y, pb).mean())
    prob_avg = losses.bce_terms(y, 0.5 * (pa + pb)).mean()
    assert abs(metric_avg - prob_avg) > 1e-3
    bc = block_cfg(1, ['half'])
    pairs = [{'block': 'b', 'context': f'b/half/r1/f0/h{h}', 'family': 'half', 'repeat': 1, 'fold': 0, 'half': h,
              'keys': np.array(list('abcde')), 'y': y, 'p_candidate': p, 'p_reference': np.full(5, 0.5)} for h, p in ((0, pa), (1, pb))]
    recs = [t[0] for t in losses.context_records(pairs)]
    _, fam, _, _ = losses.summaries(recs, 'b', bc, [1], 'c')
    assert abs(fam[0]['candidate_bce'] - metric_avg) < 1e-12


def test_zero_positive_mass_and_ties():
    r = losses.concentration(['a', 'b', 'c'], [0.0, 0.0, 0.0], [0.1, 0.0, 0.2], qs=(0.2,))[0]
    assert r['concentration_share'] is None and r['share_status'] == 'zero_positive_mass'
    r = losses.concentration(['z', 'b', 'a', 'c'], [0.5, 0.5, 0.5, 0.1], [0.0, 0.3, 0.0, 0.0], qs=(0.5,))[0]
    assert r['k'] == 2
    assert abs(r['top_signed_D'] - ((0.5 - 0.0) + (0.5 - 0.3))) < 1e-12
    for row in losses.concentration(list('abcdefghij'), np.linspace(0, 1, 10), np.zeros(10)):
        assert 0 <= row['concentration_share'] <= 1


def test_class_decomposition_sums_and_empty_class():
    bc = block_cfg(1, ['full'])
    pair = {'block': 'b', 'context': 'b/full/r1/f0', 'family': 'full', 'repeat': 1, 'fold': 0, 'half': None,
            'keys': np.array(['a', 'b', 'c']), 'y': np.array([0, 0, 0]),
            'p_candidate': np.array([0.2, 0.4, 0.9]), 'p_reference': np.array([0.3, 0.1, 0.5])}
    recs = [t[0] for t in losses.context_records([pair])]
    _, fam, cls, _ = losses.summaries(recs, 'b', bc, [1], 'c')
    pooled = [c for c in cls if c['scope'] == 'pooled_repeats']
    assert abs(sum(c['E_y'] for c in pooled) - fam[0]['contrast_D']) < 1e-14
    assert abs(sum(c['W_y'] for c in pooled) - 1.0) < 1e-14
    empty = [c for c in pooled if c['class'] == 1][0]
    assert empty['conditional_contrast'] is None and empty['conditional_status'] == 'empty_class'


def test_clipping_boundaries():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.0, 1.0, 1e-15, 1 - 1e-15])
    t = losses.bce_terms(y, p)
    assert np.isfinite(t).all()
    assert abs(t[0] - (-math.log(1e-15))) < 1e-9 and abs(t[0] - t[2]) < 1e-12
    rows = dist.probability_rows({}, 'A', y, p)
    allrow = rows[0]
    assert allrow['exact_zero'] == 1 and allrow['exact_one'] == 1 and allrow['below_clip'] == 1 and allrow['above_clip'] == 1
    with pytest.raises(ValueError):
        losses.bce_terms(y, np.array([0.1, 1.2, 0.3, 0.4]))


def test_shuffled_and_duplicate_keys():
    frame = pd.DataFrame({'row_key': ['c', 'a', 'b'], 'v': [3, 1, 2]})
    aligned = inputs.align(frame, ['a', 'b', 'c'], 'row_key')
    assert aligned.v.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        inputs.align(pd.DataFrame({'row_key': ['a', 'a', 'b'], 'v': [1, 1, 2]}), ['a', 'b'], 'row_key')
    with pytest.raises(ValueError):
        inputs.align(frame, ['a', 'b', 'd'], 'row_key')
    pair = {'block': 'b', 'context': 'b/full/r1/f0', 'family': 'full', 'repeat': 1, 'fold': 0, 'half': None,
            'keys': np.array(['a', 'a']), 'y': np.array([0, 1]), 'p_candidate': np.array([.2, .3]), 'p_reference': np.array([.2, .3])}
    with pytest.raises(ValueError):
        losses.context_records([pair])
    with pytest.raises(ValueError):
        losses.context_records([{**pair, 'keys': np.array(['a', 'b'])}, {**pair, 'keys': np.array(['a', 'b'])}])


def test_constant_components_and_train_only_standardization():
    meta = {'context': 'x'}
    rows = dist.component_rows(meta, 'train_oof', np.ones(5), np.ones(5), np.array([0, 1, 0, 1, 0]))
    assert all(r['pearson_status'] == 'constant_component' and r['pearson_M_I'] is None for r in rows)
    train = dist.components(np.array([0., 1, 2, 3, 4]), np.zeros(5))
    ev = dist.components(np.array([10., 11, 12]), np.zeros(3))
    tr = {r['component']: r for r in dist.transfer_rows(meta, train, ev)}
    assert abs(tr['z']['train_mean'] - 2.0) < 1e-12 and abs(tr['z']['train_sd'] - math.sqrt(2.0)) < 1e-12
    assert abs(tr['z']['mean_shift_train_sd'] - 9.0 / math.sqrt(2.0)) < 1e-12
    assert tr['I']['standardized_status'] == 'zero_train_scale' and tr['I']['mean_shift_train_sd'] is None
    assert tr['z']['bin7_count'] == 3
    assert dist.bin_counts([-4.0, -2.0, 0.0, 4.0, np.inf, -np.inf]) == [1, 1, 1, 0, 1, 0, 0, 2]


def test_missing_arm_fails_coverage_and_transport_without_half(synth):
    cfg, all_pairs, v9 = synth
    bc = cfg['blocks']['ctg']
    recs = [t[0] for t in losses.context_records(all_pairs['ctg'])]
    losses.check_coverage(recs, 'ctg', bc, REPEATS)
    with pytest.raises(ValueError):
        losses.check_coverage(recs[:-1], 'ctg', bc, REPEATS)
    trecs = [t[0] for t in losses.context_records(all_pairs['smart_transport'])]
    losses.check_coverage(trecs, 'smart_transport', cfg['blocks']['smart_transport'], REPEATS)
    assert losses.context_weight(cfg['blocks']['smart_transport'], 'full', 3) == pytest.approx(1 / 3)
    assert losses.context_weight(bc, 'half', 3) == pytest.approx(1 / 12)


def _forbid(monkeypatch):
    import types
    def boom(*a, **k):
        raise AssertionError('model loading, prediction or real-source loading is forbidden here')
    stub = types.ModuleType('joblib')
    stub.load = boom
    monkeypatch.setitem(sys.modules, 'joblib', stub)
    monkeypatch.setattr(inputs, 'load_block_pairs', boom)
    monkeypatch.setattr(inputs, 'load_training', boom)
    monkeypatch.setattr(inputs, 'load_evaluation_components', boom)
    from ecg_two_component_analysis_v9 import inputs as v9i
    monkeypatch.setattr(v9i, '_prediction', boom)
    monkeypatch.setattr(v9i, '_labels_and_groups', boom)
    monkeypatch.setattr(v9i, 'load_block', boom)


def test_full_synthetic_export_reconcile_and_checker(synth, monkeypatch):
    _forbid(monkeypatch)
    cfg, all_pairs, v9 = synth
    tables, contexts = reporting.build_d1(cfg, 'f0hash', lambda b: all_pairs[b], comp_loader, v9)
    assert len(contexts) == 21
    rec = reporting.reconcile(cfg, tables, v9)
    assert rec['passed'], rec
    cls = tables['loss_by_class']
    assert cls.E_sum_minus_D.abs().max() < 1e-14
    conc = tables['loss_concentration']
    assert ((conc.concentration_share >= 0) & (conc.concentration_share <= 1)).all()
    assert check.synthetic_selfcheck()
    tmp = Path(cfg['repo_root'])
    for name, frame in tables.items():
        reporting.write_csv(frame, tmp / (name + '.csv'))
    tables = {name: pd.read_csv(tmp / (name + '.csv')) for name in tables}
    for block in cfg['blocks']:
        res = check.check_block(cfg, block, all_pairs[block], tables, 1e-10)
        assert res['passed'], res
        assert check.check_v9_cells(cfg, block, all_pairs[block], v9['cell_metrics.csv'], 1e-10)['passed']
        assert check.check_components(block, all_pairs[block], comp_loader, tables, 1e-10)['passed']
    bad = {k: v.copy() for k, v in v9.items()}
    bad['primary.csv'].loc[0, 'point'] += 1e-8
    assert not reporting.reconcile(cfg, tables, bad)['passed']
    tampered = {k: v.copy() for k, v in tables.items()}
    tampered['loss_family'].loc[0, 'contrast_D'] += 1e-6
    assert not check.check_block(cfg, tampered['loss_family'].block.iloc[0], all_pairs[tampered['loss_family'].block.iloc[0]], tampered, 1e-10)['passed']


def test_new_ridge_access_and_hash_rejection(tmp_path):
    cfg = synth_cfg(tmp_path)
    target = tmp_path / 'artifacts/regularized_head/v10/exports/x.parquet'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'x')
    with pytest.raises(inputs.AccessViolation):
        inputs.read_bytes(cfg, 'artifacts/regularized_head/v10/exports/x.parquet')
    with pytest.raises(inputs.AccessViolation):
        inputs.hash_file(cfg, str(target))
    ok = tmp_path / 'docs/a.json'
    ok.parent.mkdir(parents=True)
    ok.write_text('{}')
    assert inputs.read_json(cfg, 'docs/a.json') == {}
    with pytest.raises(ValueError):
        inputs.read_bytes(cfg, 'docs/a.json', expected='0' * 64)
    with pytest.raises(ValueError):
        inputs.read_bytes(cfg, '../outside.json')


def test_privacy_scan(tmp_path):
    good = tmp_path / 'good.csv'
    good.write_text('block,value\nctg/full/r2027/f0,1.0\n')
    assert package.privacy_scan([good])['passed']
    bad = tmp_path / 'bad.csv'
    bad.write_text('row_key,value\nctg:12,1\n')
    res = package.privacy_scan([bad])
    assert not res['passed'] and {f['pattern'] for f in res['findings']} >= {'row_key'}
    crlf = tmp_path / 'crlf.csv'
    crlf.write_bytes(b'a,b\r\n1,2\r\n')
    with pytest.raises(ValueError):
        package.privacy_scan([crlf])


def test_lf_csv_writer(tmp_path):
    p = reporting.write_csv(pd.DataFrame({'a': [1.5, 2.25]}), tmp_path / 'x.csv')
    assert b'\r' not in p.read_bytes()


def test_arm_roles():
    assert reporting.arm_role('HIST_HGB4_BCE')[0] == 'hgb_selected_by_raw_bce_before_calibration'
    assert reporting.arm_role('EXACT_NEST_CAL_PAIRED')[0] == 'v9_exact_recalibrated_inherited_selector_choice'
    assert reporting.arm_role('EXACT_A100')[0] == 'v9_exact_scalar_alpha_grid'
    assert reporting.arm_role('A2_ADD_FIXED') == ('additive_ebm_control', 'diabetes_a2_calibration_sensitivity')
    assert dict(reporting.comparator_slots('smart_transport'))['hgb_raw_bce_selected'] is None


def test_cli_help_and_unknown_verb(capsys):
    with pytest.raises(SystemExit) as e:
        cli_main(['--help'])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        cli_main(['nonsense', '--config', 'does/not/exist.json'])
    assert e.value.code == 2
