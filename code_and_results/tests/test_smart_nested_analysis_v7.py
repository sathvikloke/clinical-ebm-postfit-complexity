
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from ecg_smart_nested_analysis_v7 import pipeline as p


def config():
    return {'repeats': [2027, 2028, 2029], 'folds': list(range(5)),
            'full_arms': list(p.ARMS), 'half_arms': list(p.ARMS),
            'views': ['raw', 'calibrated'],
            'contrasts': [('NEST_CAL_MIN', 'LEGACY_CAL_MIN'), ('NEST_CAL_MIN', 'GLOBAL'),
                ('NEST_CAL_PAIRED', 'GLOBAL'), ('NEST_CAL_PAIRED', 'LEGACY_CAL_PAIRED'),
                ('NEST_CAL_PAIRED', 'NEST_CAL_MIN'), ('LEGACY_CAL_PAIRED', 'LEGACY_CAL_MIN'),
                ('RAW_BCE_MIN', 'LEGACY_CAL_MIN'), ('NEST_CAL_MIN', 'HGB4_F'),
                ('NEST_CAL_MIN', 'ADD_F'), ('NEST_CAL_PAIRED', 'HGB4_F'),
                ('NEST_CAL_PAIRED', 'ADD_F'), ('LEGACY_CAL_ABS1SE', 'GLOBAL'),
                ('LEGACY_CAL_MIN', 'GLOBAL'), ('LEGACY_CAL_PAIRED', 'GLOBAL'),
                ('RAW_BCE_MIN', 'GLOBAL')],
            'training_amount_candidates': ['NEST_CAL_MIN', 'NEST_CAL_PAIRED',
                                          'LEGACY_CAL_PAIRED', 'RAW_BCE_MIN'],
            'bootstrap': {'quantiles': [.025, .975], 'quantile_method': 'linear',
                          'minimum_valid_draws': 4}}


def fixture():
    c = config()
    refs, old, profiles, controls = [], [], [], {}
    for pid in p.legacy.expected_contexts(c):
        fam, rr, ff, *hh = pid.split('/')
        base = {'context': pid, 'family': fam, 'repeat': int(rr[1:]),
                'fold': int(ff[1:]), 'half': int(hh[0][1:]) if hh else None,
                'rows': np.arange(4), 'y': np.array([0, 1, 0, 1], dtype=np.int8),
                'cutoff': .5}
        prof = {}
        for a, pk in p.legacy.KEYS.items():
            raw = np.array([.1, .4, .55, .85]) + a * .01
            calibrated = np.array([.2, .5, .45, .8]) + a * .02
            prof[pk] = {**base, 'arm': 'PROFILE::' + pk, 'raw': raw,
                        'calibrated': calibrated, 'decisions': calibrated >= .5}
            profiles.append(prof[pk])
        for arm, a in [('GLOBAL', 1.), ('RAW_ZERO', 0.), ('RAW_ADAPT', .75),
                       ('RAW_1SE_BASELINE', 1.), ('ADD_F', .5), ('HGB4_F', .25)]:
            old.append({**prof[p.legacy.KEYS[a]], 'arm': arm})
        for arm in p.ARMS:
            a = 1. if arm in ('GLOBAL', 'LEGACY_CAL_ABS1SE') else .75
            row = {'context': pid, 'lane': fam, 'repeat': rr[1:], 'fold': ff[1:],
                   'half': hh[0][1:] if hh else '', 'arm': arm,
                   'kind': 'alias_of_existing_profile', 'profile_key': p.legacy.KEYS[a],
                   'alpha': repr(a), 'source_path': 'artifacts/smart_recipe_shrinkage/v6/private/contexts/' + pid + '/profile_predictions.parquet',
                   'source_sha256': 'a' * 64, 'cutoff': '0.5',
                   'selector_freeze_sha256': 'b' * 64, 'views': 'raw;calibrated'}
            x = prof[row['profile_key']]
            row.update(row_order_digest=p.array_digest(x['rows']), raw_digest=p.array_digest(x['raw']),
                       calibrated_digest=p.array_digest(x['calibrated']))
            if arm in ('ADD_F', 'HGB4_F'):
                row.update(kind='historical_control', profile_key='', alpha='',
                           source_path='synthetic/' + pid + '/' + arm, raw_digest='',
                           calibrated_digest='', row_order_digest='')
                controls[pid, arm] = {'predictions_path': row['source_path'],
                                     'predictions_sha256': row['source_sha256']}
            refs.append(row)
    return refs, old, profiles, c, controls


def partial(refs):
    old = deepcopy(refs)
    for row in old:
        if (row['context'], row['arm']) in p.BLOCKED_KEYS:
            row.update(kind='BLOCKED', profile_key='', alpha='', source_path='',
                       source_sha256='', row_order_digest='', raw_digest='',
                       calibrated_digest='', cutoff='')
    return old


def test_complete_mapping_preserves_probabilities_policies_and_alias_objects():
    refs, old, profiles, c, controls = fixture()
    out = p.remap_cells(refs, old, profiles, c, controls, check_files=False)
    assert len(out) == 405
    got = {(x['context'], x['arm']): x for x in out}
    for pid in p.legacy.expected_contexts(c):
        a, b = got[pid, 'NEST_CAL_MIN'], got[pid, 'LEGACY_CAL_MIN']
        assert a['raw'] is b['raw']
        assert a['calibrated'] is b['calibrated']
        assert a['decisions'] is b['decisions']
        np.testing.assert_array_equal(a['decisions'], a['calibrated'] >= a['cutoff'])


@pytest.mark.parametrize('mutation', [
    lambda profiles: profiles.append(deepcopy(profiles[0])),
    lambda profiles: profiles[0].update(arm='PROFILE::foreign'),
])
def test_remap_rejects_duplicate_or_foreign_profiles(mutation):
    refs, old, profiles, c, controls = fixture()
    mutation(profiles)
    with pytest.raises(ValueError, match='profile coverage'):
        p.remap_cells(refs, old, profiles, c, controls, check_files=False)


@pytest.mark.parametrize('mutation', [
    lambda rows: rows.pop(),
    lambda rows: rows.append(deepcopy(rows[0])),
    lambda rows: rows[0].update(kind='BLOCKED'),
    lambda rows: rows[0].update(half='0'),
    lambda rows: rows[0].update(views='calibrated'),
    lambda rows: rows[0].update(cutoff='nan'),
    lambda rows: rows[0].update(context='full/r999/f0'),
])
def test_registry_rejects_missing_duplicate_blocked_and_malformed(mutation):
    refs, _, _, c, _ = fixture()
    mutation(refs)
    with pytest.raises(ValueError):
        p.reference_registry(refs, c)


@pytest.mark.parametrize('mutation', [
    lambda rows: rows[0].update(cutoff='0.6'),
    lambda rows: rows[0].update(raw_digest='wrong'),
    lambda rows: rows[0].update(row_order_digest='wrong'),
    lambda rows: rows[0].update(source_path='wrong/context.parquet'),
    lambda rows: rows[0].update(alpha='0.5'),
    lambda rows: rows[0].update(profile_key='foreign'),
    lambda rows: next(r for r in rows if r['arm'] == 'ADD_F').update(source_sha256='wrong'),
])
def test_remap_rejects_changed_sources_cutoffs_or_arrays(mutation):
    refs, old, profiles, c, controls = fixture()
    mutation(refs)
    with pytest.raises(ValueError):
        p.remap_cells(refs, old, profiles, c, controls, check_files=False)


def test_recovery_may_change_only_the_two_original_blocked_records():
    refs, _, _, c, _ = fixture()
    original = partial(refs)
    assert len(p.verify_replacement(original, refs, c)) == 405
    changed = deepcopy(refs)
    changed[0]['selector_freeze_sha256'] = 'changed'
    with pytest.raises(ValueError, match='originally valid'):
        p.verify_replacement(original, changed, c)
    with pytest.raises(ValueError, match='BLOCKED'):
        p.verify_replacement(original, original, c)


def test_recovery_rejects_an_unexpected_original_block():
    refs, _, _, c, _ = fixture()
    original = partial(refs)
    original[0]['kind'] = 'BLOCKED'
    with pytest.raises(ValueError, match='blocked registry'):
        p.verify_replacement(original, refs, c)


def test_selector_freeze_checks_original_and_explicit_A2_schemas(monkeypatch):
    refs, _, _, c, _ = fixture()
    original_root = p.REPO / 'artifacts/synthetic_original'
    recovery = 'artifacts/synthetic_recovery/selector_freeze.json'
    c['selector_freeze_overrides'] = {'::'.join(k): recovery for k in p.BLOCKED_KEYS}
    one = {repr(a): [m - .02, m, m + .02] for a, m in
           zip(p.legacy.ALPHAS, [.2, .2, .2, .1, .105])}
    grids = {g: deepcopy(one) for g in ('RAW_BCE', 'LEGACY_CAL', 'NEST_CAL')}
    payloads = {}
    for pid in p.legacy.expected_contexts(c):
        selectors = {}
        arms = {'GLOBAL': p.legacy.KEYS[1.], 'ADD_F': 'CONTROL/ADD_F', 'HGB4_F': 'CONTROL/HGB4_F'}
        for sid in p.SELECTOR_RULES:
            a = p.selector_alpha(grids, sid)
            selectors[sid] = {'status': 'new', 'selected_alpha': a, 'selected_profile': p.legacy.KEYS[a]}
            arms[sid] = p.legacy.KEYS[a]
        payloads[str(original_root / 'private/contexts' / pid / 'selector_freeze.json')] = {
            'context': pid, 'grids': deepcopy(grids), 'selectors': selectors, 'arms': arms}
    amended = deepcopy(payloads[str(original_root / 'private/contexts/half/r2029/f0/h0/selector_freeze.json')])
    amended.update(kind='v7_a2_context_selector_freeze', amendment='A2',
                   new_arms={sid: amended['arms'][sid] for sid in ('NEST_CAL_MIN', 'NEST_CAL_PAIRED')})
    amended.pop('arms')
    payloads[str(p.REPO / recovery)] = amended
    monkeypatch.setattr(p, 'sha', lambda path: 'b' * 64)
    monkeypatch.setattr(p, 'read', lambda path: payloads[str(path)])
    assert len(p.verify_selector_freezes(refs, c, original_root)) == 270
    amended['new_arms']['NEST_CAL_MIN'] = p.legacy.KEYS[1.]
    with pytest.raises(ValueError, match='frozen arm mismatch'):
        p.verify_selector_freezes(refs, c, original_root)


def grid_fixture():
    one = {repr(a): [v - .01, v, v + .01]
           for a, v in zip(p.legacy.ALPHAS, [.2, .1, .11, .105, .3])}
    return {name: deepcopy(one) for name in ('RAW_BCE', 'LEGACY_CAL', 'NEST_CAL')}


def test_selector_arithmetic_distinguishes_paired_and_absolute_allowances():
    grids = grid_fixture()
    assert p.selector_alpha(grids, 'NEST_CAL_MIN') == .25
    assert p.selector_alpha(grids, 'LEGACY_CAL_ABS1SE') == .75
    assert p.selector_alpha(grids, 'NEST_CAL_PAIRED') == .25
    shifted = deepcopy(grids)
    for grid in shifted.values():
        for a in grid:
            grid[a] = (np.asarray(grid[a]) + [0., 2., 4.]).tolist()
    assert p.selector_alpha(shifted, 'NEST_CAL_PAIRED') == .25
    assert p.selector_alpha(shifted, 'LEGACY_CAL_ABS1SE') == 1.


def test_selector_all_ties_choose_opposite_endpoints_by_rule():
    one = {repr(a): [.1, .1, .1] for a in p.legacy.ALPHAS}
    grids = {name: deepcopy(one) for name in ('RAW_BCE', 'LEGACY_CAL', 'NEST_CAL')}
    assert p.selector_alpha(grids, 'RAW_BCE_MIN') == 0.
    assert p.selector_alpha(grids, 'NEST_CAL_PAIRED') == 1.
    assert p.selector_alpha(grids, 'LEGACY_CAL_ABS1SE') == 1.


@pytest.mark.parametrize('value', [[.1, .2], [.1, None, .2], [.1, np.inf, .2], [-.1, .1, .1]])
def test_incomplete_or_invalid_selector_grid_is_never_averaged(value):
    grids = grid_fixture()
    grids['NEST_CAL']['0.0'] = value
    with pytest.raises(ValueError):
        p.selector_alpha(grids, 'NEST_CAL_MIN')


def summary_fixture():
    c = config()
    result = {k: {} for k in ('metric_point', 'metric_draws', 'policy_point', 'policy_draws')}
    common = np.array([1., 4., 2., 8.])[:, None]
    for fam in ('full', 'half'):
        for r in c['repeats']:
            for i, a in enumerate(p.ARMS):
                offset = i * (.2 if fam == 'half' else .1)
                for view in c['views']:
                    result['metric_point'][fam, r, a, view] = np.full(5, 1. + offset)
                    result['metric_draws'][fam, r, a, view] = np.repeat(common + offset, 5, axis=1)
                result['policy_point'][fam, r, a] = np.full(5, offset)
                result['policy_draws'][fam, r, a] = np.repeat(common + offset, 5, axis=1)
    return result, c


def test_complete_summaries_and_paired_cancellation():
    result, c = summary_fixture()
    rows = p.summary_rows(result, c)
    assert {k: len(v) for k, v in rows.items()} == {
        'arm_bands': 180, 'contrast_bands': 300, 'policy_bands': 90,
        'policy_contrast_bands': 150, 'repeat_points': 540,
        'relative_bce_bands': 60, 'training_amount_interaction_bands': 40}
    primary = next(r for r in rows['contrast_bands'] if r['family'] == 'full'
                   and r['candidate'] == 'NEST_CAL_MIN' and r['comparator'] == 'LEGACY_CAL_MIN')
    assert primary['point'] == pytest.approx(.3)
    assert primary['band_lower'] == pytest.approx(.3)
    assert primary['band_upper'] == pytest.approx(.3)
    relative = next(r for r in rows['relative_bce_bands'] if r['family'] == 'full'
                    and r['candidate'] == 'NEST_CAL_MIN' and r['comparator'] == 'LEGACY_CAL_MIN')
    assert relative['point'] == pytest.approx(.3 / 1.1)
    assert relative['definition'] == '(candidate-comparator)/comparator'
    interaction = next(r for r in rows['training_amount_interaction_bands']
                       if r['candidate'] == 'NEST_CAL_MIN')
    assert interaction['point'] == pytest.approx(-.2)


def test_undefined_draws_propagate_instead_of_dropping_a_repeat():
    result, c = summary_fixture()
    result['metric_draws']['half', 2027, 'NEST_CAL_MIN', 'calibrated'][0, 3] = np.nan
    rows = p.summary_rows(result, c)
    row = next(r for r in rows['contrast_bands'] if r['family'] == 'half'
               and r['candidate'] == 'NEST_CAL_MIN' and r['comparator'] == 'GLOBAL'
               and r['view'] == 'calibrated' and r['metric'] == 'bce')
    assert row['valid_draws'] == 3 and row['invalid_draws'] == 1
    assert row['band_status'] == 'insufficient_defined_draws'
    assert np.isnan(row['band_lower'])


def test_compute_is_unchanged_shared_engine():
    from ecg_smart_attenuation_analysis_v5.statistics import compute
    assert p.compute is compute


def integrity_fixture():
    return {'status': 'PASS_INTEGRITY_OF_DECLARED_PARTIAL_PACKAGE', 'verification_process_exit_status': 0,
            'partial_scope': {'disposition': 'EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES'},
            'cross_manifest_checks': {'source': True},
            'summaries': {k: {'missing': [], 'mismatches': [], 'count': n, 'present': n, 'matched': n}
                          for k, n in [('closure_chain', 6), ('portable', 14),
                                       ('private_indexed', 3160), ('protected_originals', 280)]}}


def test_exact_partial_integrity_schema_is_accepted():
    assert p.verify_integrity_receipt(integrity_fixture())


@pytest.mark.parametrize('mutation', [
    lambda r: r.update(status='PASS'),
    lambda r: r.update(verification_process_exit_status=1),
    lambda r: r['partial_scope'].update(disposition='EXECUTION_READY_FOR_CODEX'),
    lambda r: r['cross_manifest_checks'].update(source=False),
    lambda r: r['summaries']['private_indexed']['missing'].append('file'),
    lambda r: r['summaries']['portable'].update(matched=13),
])
def test_integrity_receipt_failure_or_incomplete_scope_is_rejected(mutation):
    receipt = integrity_fixture()
    mutation(receipt)
    with pytest.raises(ValueError):
        p.verify_integrity_receipt(receipt)


def recovery_fixture(tmp_path, monkeypatch, mutation=None):

    monkeypatch.setattr(p, 'REPO', tmp_path)
    def within(path, root=tmp_path):
        q = Path(path)
        q = q if q.is_absolute() else root / q
        p.require(q.resolve().is_relative_to(root.resolve()), 'synthetic path escape')
        return q
    monkeypatch.setattr(p, 'inside', within)
    root, original, portable = tmp_path / 'a2', tmp_path / 'original', tmp_path / 'portable'
    for directory in (root / 'freezes', original, portable):
        directory.mkdir(parents=True, exist_ok=True)
    def put(path, obj):
        path.write_text(json.dumps(obj, sort_keys=True))
    def item(path, base):
        return {'path': str(path.relative_to(base)), 'bytes': path.stat().st_size, 'sha256': p.sha(path)}
    put(original / 'ARTIFACT_INDEX.json', {'synthetic': True})
    put(root / 'freezes/F0.json', {'kind': 'synthetic'})
    put(root / 'selector_freeze.json', {'synthetic': True})
    exports = ('arm_references.csv', 'profile_references.csv', 'selectors.csv', 'training_control_losses.csv')
    for name in exports:
        (root / name).write_text('synthetic,header\n')
    payloads = [root / 'freezes/F0.json', root / 'selector_freeze.json', *[root / n for n in exports]]
    put(root / 'ARTIFACT_INDEX.json', {'kind': 'v7_A2_artifact_index', 'n': len(payloads),
                                     'artifacts': [item(q, root) for q in payloads]})
    c = {'recovery_root': 'a2', 'source_v7_F2_sha256': 'a' * 64,
         'selector_freeze_overrides': {'::'.join(k): 'a2/selector_freeze.json' for k in p.BLOCKED_KEYS},
         'arm_references_path': 'a2/arm_references.csv',
         'recovery_package_receipt_path': 'portable/package_receipt.json'}
    f2 = {'kind': 'v7_A2_F2', 'status': 'A2_EXECUTION_READY_FOR_CODEX',
          'original_strict_v7_incomplete': True, 'independent_check_pass': True,
          'corruption_rejected': True, 'external_access': False, 'outer_labels_read': False,
          'outer_inference': 0, 'f0_sha256': p.sha(root / 'freezes/F0.json'),
          'artifact_index_sha256': p.sha(root / 'ARTIFACT_INDEX.json'),
          'original_v7': {'F2_sha256': c['source_v7_F2_sha256'],
              'artifact_index_sha256': p.sha(original / 'ARTIFACT_INDEX.json'),
              'status': 'EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES'}}
    if mutation == 'unlinked_index':
        f2['artifact_index_sha256'] = 'wrong'
    if mutation == 'missing_disclosure':
        f2['original_strict_v7_incomplete'] = False
    if mutation == 'wrong_original':
        f2['original_v7']['F2_sha256'] = 'wrong'
    put(root / 'freezes/F2.json', f2)
    (portable / 'summary.txt').write_text('synthetic summary')
    receipt = {'kind': 'v7_A2_portable_package', 'status': f2['status'],
               'original_strict_v7_incomplete': True, 'f2_sha256': p.sha(root / 'freezes/F2.json'),
               'f0_sha256': f2['f0_sha256'], 'artifact_index_sha256': f2['artifact_index_sha256'],
               'files': [item(portable / 'summary.txt', portable)],
               'combined_exports': {name: item(root / name, tmp_path) for name in exports},
               'repaired_selector_freeze': {'path': 'a2/selector_freeze.json',
                                            'sha256': p.sha(root / 'selector_freeze.json')}}
    if mutation == 'unlinked_portable':
        receipt['f2_sha256'] = 'wrong'
    put(portable / 'package_receipt.json', receipt)
    done = {'kind': 'v7_A2_completion', 'status': f2['status'], 'original_strict_v7_incomplete': True,
            'f2_sha256': p.sha(root / 'freezes/F2.json'),
            'package_receipt_sha256': p.sha(portable / 'package_receipt.json')}
    if mutation == 'incomplete':
        done['status'] = 'RUNNING'
    put(root / 'completion.json', done)
    c['recovery_package_receipt_sha256'] = p.sha(portable / 'package_receipt.json')
    frozen = [*payloads, root / 'freezes/F2.json', root / 'ARTIFACT_INDEX.json', root / 'completion.json']
    c['recovery_frozen_files'] = {str(q.relative_to(tmp_path)): p.sha(q) for q in frozen}
    if mutation == 'unbound_closure':
        c['recovery_frozen_files'].pop('a2/completion.json')
    if mutation == 'changed_payload':
        (root / 'arm_references.csv').write_text('changed')
    if mutation == 'changed_portable':
        (portable / 'summary.txt').write_text('changed')
    return c, original


def test_complete_recovery_closure_authenticates_all_payloads(tmp_path, monkeypatch):
    c, source = recovery_fixture(tmp_path, monkeypatch)
    assert p.verify_recovery(c, source) == {'indexed_A2_payloads': 6, 'portable_A2_payloads': 1,
                                          'A2_status': 'A2_EXECUTION_READY_FOR_CODEX'}


@pytest.mark.parametrize('mutation', ['incomplete', 'missing_disclosure', 'wrong_original',
    'unlinked_index', 'unlinked_portable', 'unbound_closure', 'changed_payload', 'changed_portable'])
def test_recovery_rejects_incomplete_unlinked_or_changed_package(tmp_path, monkeypatch, mutation):
    c, source = recovery_fixture(tmp_path, monkeypatch, mutation)
    with pytest.raises(ValueError):
        p.verify_recovery(c, source)
