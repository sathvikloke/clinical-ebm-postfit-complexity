





from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_smart_attenuation_analysis_v5.statistics import compute
from ecg_smart_attenuation_analysis_v5.pipeline import (
    NAMES, RATES, band, read, reference, require, runtime, sha, utc, write,
    rate_counts,
)
from ecg_smart_recipe_analysis_v6 import pipeline as legacy

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/smart_nested_analysis_v7.json'
ARMS = ('RAW_BCE_MIN', 'LEGACY_CAL_MIN', 'LEGACY_CAL_ABS1SE',
        'LEGACY_CAL_PAIRED', 'NEST_CAL_MIN', 'NEST_CAL_PAIRED',
        'GLOBAL', 'ADD_F', 'HGB4_F')
BLOCKED_KEYS = {('half/r2029/f0/h0', 'NEST_CAL_MIN'),
                ('half/r2029/f0/h0', 'NEST_CAL_PAIRED')}
SELECTOR_RULES = {
    'RAW_BCE_MIN': ('RAW_BCE', 'minimum'),
    'LEGACY_CAL_MIN': ('LEGACY_CAL', 'minimum'),
    'LEGACY_CAL_ABS1SE': ('LEGACY_CAL', 'absolute_1se'),
    'LEGACY_CAL_PAIRED': ('LEGACY_CAL', 'paired_allowance'),
    'NEST_CAL_MIN': ('NEST_CAL', 'minimum'),
    'NEST_CAL_PAIRED': ('NEST_CAL', 'paired_allowance'),
}


def array_digest(values):

    a = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def inside(path, root=REPO):
    p = Path(path)
    p = root / p if not p.is_absolute() else p
    require(p.resolve().is_relative_to(root.resolve()), 'path escapes permitted root')
    return p


def paths(config_path=CONFIG):
    cp = inside(config_path)
    c = read(cp)
    require(c['study_id'] == 'smart_nested_analysis_v7', 'analysis study identity')
    require(c['repeats'] == [2027, 2028, 2029] and c['folds'] == list(range(5)), 'context registry')
    require(c['full_arms'] == c['half_arms'] == list(ARMS), 'arm registry')
    require(c['views'] == ['raw', 'calibrated'] and c['metrics'] == NAMES, 'metric registry')
    pairs = c['contrasts']
    require(len(pairs) == len(set(map(tuple, pairs))) == 15, 'contrast registry')
    require(all(a in ARMS and b in ARMS for a, b in pairs), 'unknown contrast arm')
    require(c['primary'] == {'candidate': 'NEST_CAL_MIN', 'comparator': 'LEGACY_CAL_MIN',
            'family': 'full', 'view': 'calibrated', 'metric': 'bce'}, 'primary contrast')
    require(c['bootstrap']['draws'] == 10000 and c['bootstrap']['seed'] == 2026113006
            and c['bootstrap']['chunk_size'] == 128, 'reweighting identity')
    require(c['bootstrap']['quantiles'] == [.025, .975]
            and c['bootstrap']['quantile_method'] == 'linear'
            and c['bootstrap']['minimum_valid_draws'] == 9900
            and c['bootstrap']['redraw_invalid'] is False, 'band conventions')
    require(c['source_v7_root'] == 'artifacts/smart_nested_selection/v7', 'original source root')
    require(c['output_root'] == 'artifacts/smart_nested_analysis/v7', 'analysis output root')
    require(c.get('verification', {}).get('weighted_reference_draws') == 3, 'reference draws')
    return c, inside(c['source_v7_root']), inside(c['output_root']), cp


def indexed_payloads(root):
    index = read(root / 'ARTIFACT_INDEX.json')
    require(index['n'] == len(index['artifacts']), 'index cardinality')
    seen = set()
    for item in index['artifacts']:
        require(item['path'] not in seen, 'duplicate indexed path')
        seen.add(item['path'])
        p = inside(item['path'], root)
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'],
                'indexed payload drift ' + item['path'])
    return len(seen)


def read_refs(path):
    return pd.read_csv(path, keep_default_na=False, dtype=str).to_dict('records')


def reference_registry(refs, c, allow_blocked=False):
    expected = {(pid, arm) for pid in legacy.expected_contexts(c) for arm in ARMS}
    table = {}
    for row in refs:
        key = row['context'], row['arm']
        require(key not in table and key in expected, 'duplicate or foreign arm reference')
        fam, rr, ff, *hh = row['context'].split('/')
        require(row['lane'] == fam and int(row['repeat']) == int(rr[1:])
                and int(row['fold']) == int(ff[1:]), 'reference context metadata')
        require(row['half'] == (hh[0][1:] if hh else ''), 'reference half identity')
        if row['kind'] == 'BLOCKED':
            require(allow_blocked, 'incomplete matrix: BLOCKED reference')
        else:
            require(row['kind'] in ('alias_of_existing_profile', 'historical_control'), 'reference kind')
            require(row['source_path'] and row['source_sha256'], 'missing reference source')
            require(row['views'] == 'raw;calibrated', 'both views required')
            require(np.isfinite(float(row['cutoff'])), 'finite cutoff required')
        table[key] = row
    require(set(table) == expected, 'incomplete arm reference registry')
    return table


def verify_replacement(original, current, c):
    old = reference_registry(original, c, allow_blocked=True)
    new = reference_registry(current, c)
    blocked = {k for k, row in old.items() if row['kind'] == 'BLOCKED'}
    require(blocked == BLOCKED_KEYS, 'unexpected original blocked registry')
    for key in old.keys() - blocked:
        require(old[key] == new[key], 'recovery altered an originally valid reference ' + str(key))
    for key in blocked:
        require(new[key]['kind'] == 'alias_of_existing_profile', 'recovery must alias fixed profile')
    return new


def selector_alpha(grids, selector):
    grid_name, rule = SELECTOR_RULES[selector]
    grid = grids[grid_name]
    require(set(grid) == {repr(a) for a in legacy.ALPHAS}, 'selector alpha grid')
    loss = {a: np.asarray(grid[repr(a)], dtype=float) for a in legacy.ALPHAS}
    require(all(v.shape == (3,) and np.isfinite(v).all() and (v >= 0).all()
                for v in loss.values()), 'selector grid incomplete or invalid')
    means = {a: float(np.mean(v)) for a, v in loss.items()}
    best = min(a for a in legacy.ALPHAS if means[a] <= min(means.values()) + 1e-12)
    if rule == 'minimum':
        return best
    if rule == 'absolute_1se':
        allowance = np.std(loss[best], ddof=1) / np.sqrt(3)
        return max(a for a in legacy.ALPHAS if means[a] <= means[best] + allowance + 1e-12)
    eligible = []
    for a in legacy.ALPHAS:
        difference = loss[a] - loss[best]
        if np.mean(difference) <= np.std(difference, ddof=1) / np.sqrt(3) + 1e-12:
            eligible.append(a)
    return max(eligible)


def verify_selector_freezes(refs, c, source):
    cache, verified = {}, []
    overrides = c.get('selector_freeze_overrides', {})
    require(set(overrides) == {'::'.join(k) for k in BLOCKED_KEYS}, 'recovery freeze override registry')
    for row in refs:
        key = row['context'] + '::' + row['arm']
        p = inside(overrides[key]) if key in overrides else source / 'private/contexts' / row['context'] / 'selector_freeze.json'
        if str(p) not in cache:
            cache[str(p)] = (sha(p), read(p))
        digest, fz = cache[str(p)]
        require(digest == row['selector_freeze_sha256'], 'selector freeze hash mismatch')
        require(fz['context'] == row['context'], 'selector freeze context mismatch')
        if row['arm'] in SELECTOR_RULES:
            a = selector_alpha(fz['grids'], row['arm'])
            pk = legacy.KEYS[a]
            require(float(row['alpha']) == a and row['profile_key'] == pk, 'selector reference differs from rule')
            selected = fz['selectors'][row['arm']]
            require(selected['status'] != 'BLOCKED' and selected['selected_alpha'] == a
                    and selected['selected_profile'] == pk, 'frozen selector mismatch')
            frozen_arms = fz['new_arms'] if key in overrides else fz['arms']
            if key in overrides:
                require(fz.get('kind') == 'v7_a2_context_selector_freeze' and fz.get('amendment') == 'A2',
                        'recovery selector freeze kind')
            require(frozen_arms[row['arm']] == pk, 'frozen arm mismatch')
            verified.append({'context': row['context'], 'selector': row['arm'], 'selected_alpha': a,
                             'selected_profile': pk, 'freeze_sha256': digest, 'recovery': key in overrides})
        elif row['arm'] == 'GLOBAL':
            require(row['profile_key'] == legacy.KEYS[1.] and float(row['alpha']) == 1., 'GLOBAL identity')
        else:
            require(fz['arms'][row['arm']] == 'CONTROL/' + row['arm'], 'control freeze identity')
    return verified


def verify_recovery(c, source):

    files = c.get('recovery_frozen_files', {})
    require(files and c.get('recovery_root'), 'complete recovery required before analysis')
    root = inside(c['recovery_root'])
    for path, digest in files.items():
        p = inside(path)
        require(p.resolve().is_relative_to(root.resolve()) and sha(p) == digest, 'recovery source hash')
    mandatory = {str((root / name).relative_to(REPO)) for name in
                 ('freezes/F0.json', 'freezes/F2.json', 'ARTIFACT_INDEX.json', 'completion.json')}
    mandatory.update(c['selector_freeze_overrides'].values())
    mandatory.add(c['arm_references_path'])
    require(mandatory <= set(files), 'unbound recovery closure input')
    f2, done = read(root / 'freezes/F2.json'), read(root / 'completion.json')
    require(f2.get('kind') == 'v7_A2_F2' and done.get('kind') == 'v7_A2_completion', 'A2 closure kind')
    require(f2.get('status') == done.get('status') == 'A2_EXECUTION_READY_FOR_CODEX', 'A2 incomplete closure')
    require(f2.get('original_strict_v7_incomplete') is True
            and done.get('original_strict_v7_incomplete') is True, 'A2 original partial disclosure')
    require(f2['original_v7'] == {
        'F2_sha256': c['source_v7_F2_sha256'],
        'artifact_index_sha256': sha(source / 'ARTIFACT_INDEX.json'),
        'status': 'EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES'}, 'A2 original linkage')
    require(f2['f0_sha256'] == sha(root / 'freezes/F0.json'), 'A2 F0 linkage')
    require(f2['artifact_index_sha256'] == sha(root / 'ARTIFACT_INDEX.json'), 'A2 index linkage')
    require(done['f2_sha256'] == sha(root / 'freezes/F2.json'), 'A2 completion linkage')
    require(f2.get('independent_check_pass') is True and f2.get('corruption_rejected') is True,
            'A2 verification incomplete')
    require(f2.get('external_access') is False and f2.get('outer_labels_read') is False
            and f2.get('outer_inference') == 0, 'A2 exposure contract')
    index = read(root / 'ARTIFACT_INDEX.json')
    require(index.get('kind') == 'v7_A2_artifact_index', 'A2 index kind')
    n = indexed_payloads(root)
    indexed = {str((root / item['path']).relative_to(REPO)) for item in index['artifacts']}
    require(set(c['selector_freeze_overrides'].values()) | {c['arm_references_path']} <= indexed,
            'A2 selector and references must be indexed')
    packet = inside(c['recovery_package_receipt_path'])
    require(sha(packet) == c['recovery_package_receipt_sha256'] == done['package_receipt_sha256'],
            'A2 portable receipt hash')
    receipt = read(packet)
    require(receipt.get('kind') == 'v7_A2_portable_package'
            and receipt.get('status') == 'A2_EXECUTION_READY_FOR_CODEX'
            and receipt.get('original_strict_v7_incomplete') is True, 'A2 portable closure')
    require(receipt['f2_sha256'] == sha(root / 'freezes/F2.json')
            and receipt['f0_sha256'] == f2['f0_sha256']
            and receipt['artifact_index_sha256'] == f2['artifact_index_sha256'], 'A2 portable linkage')
    seen = set()
    for item in receipt['files']:
        require(item['path'] not in seen, 'duplicate A2 portable member')
        seen.add(item['path'])
        p = inside(item['path'], packet.parent)
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'A2 portable payload drift')
    require(set(receipt['combined_exports']) == {'arm_references.csv', 'profile_references.csv',
            'selectors.csv', 'training_control_losses.csv'}, 'A2 combined export coverage')
    for name, item in receipt['combined_exports'].items():
        p = inside(item['path'])
        require(p == root / name and item['path'] in indexed, 'A2 combined export identity')
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'A2 combined export drift')
    repaired = receipt['repaired_selector_freeze']
    require(set(c['selector_freeze_overrides'].values()) == {repaired['path']}
            and files[repaired['path']] == repaired['sha256'], 'A2 selector receipt linkage')
    return {'indexed_A2_payloads': n, 'portable_A2_payloads': len(seen), 'A2_status': f2['status']}


def verify_source(c, source):
    require(sha(source / 'freezes/F2.json') == c['source_v7_F2_sha256'], 'v7 F2 hash')
    f2, done = read(source / 'freezes/F2.json'), read(source / 'completion.json')
    require(f2['artifact_index_sha256'] == sha(source / 'ARTIFACT_INDEX.json'), 'v7 F2 index link')
    require(done['f2_sha256'] == sha(source / 'freezes/F2.json'), 'v7 completion link')
    require(done['disposition'] == f2['disposition'] == 'EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES',
            'original v7 partial disposition must be preserved')
    packet = inside(c['source_v7_package_receipt_path'])
    require(sha(packet) == c['source_v7_package_receipt_sha256'] == done['package_receipt_sha256'], 'portable receipt hash')
    receipt = read(packet)
    require(receipt['f2_sha256'] == sha(source / 'freezes/F2.json'), 'portable F2 linkage')
    for item in receipt['files']:
        p = inside(item['path'], packet.parent)
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'portable payload drift')
    n_indexed = indexed_payloads(source)
    recovery = verify_recovery(c, source)
    refs_path = inside(c['arm_references_path'])
    require(sha(refs_path) == c['arm_references_sha256'], 'arm reference hash')
    original = read_refs(packet.parent / 'arm_references.csv')
    refs = read_refs(refs_path)
    verify_replacement(original, refs, c)
    selectors = verify_selector_freezes(refs, c, source)
    c6, s6, _ = legacy.paths()
    legacy.verify_source(c6, s6)
    return {'original_partial_package': True, 'indexed_v7_payloads': n_indexed, **recovery,
            'original_blocked_keys': sorted('::'.join(k) for k in BLOCKED_KEYS),
            'recovered_reference_count': 2, 'selectors_verified': len(selectors), 'passed': True}


def source_files(c, cp):
    c6, _, _ = legacy.paths()
    paths_ = set(legacy.source_files(c6))
    paths_.update({cp, inside(c['analysis_plan_path']),
                   REPO / 'scripts/smart_nested_analysis_v7.py',
                   REPO / 'tests/test_smart_nested_analysis_v7.py'})
    paths_.update(Path(__file__).parent.glob('*.py'))
    return sorted(paths_)


def frozen_inputs(c, source):
    names = ['ARTIFACT_INDEX.json', 'freezes/F0.json', 'freezes/F0_AMENDMENT_A1.json',
             'freezes/F2.json', 'completion.json']
    paths_ = [source / n for n in names]
    paths_.extend(inside(c[k]) for k in ('source_v7_package_receipt_path', 'recovery_package_receipt_path', 'arm_references_path',
                                       'source_integrity_path', 'synthetic_tests_path'))
    paths_.extend(inside(p) for p in c['recovery_frozen_files'])
    return {str(p.relative_to(REPO)): sha(p) for p in paths_}


def verify_integrity_receipt(receipt):
    require(receipt.get('status') == 'PASS_INTEGRITY_OF_DECLARED_PARTIAL_PACKAGE'
            and receipt.get('verification_process_exit_status') == 0, 'independent integrity receipt status')
    require(receipt['partial_scope']['disposition'] ==
            'EXECUTION_COMPLETE_EXCEPT_DETERMINISTICALLY_BLOCKED_IDENTITIES', 'integrity partial disclosure')
    require(receipt['cross_manifest_checks'] and all(v is True for v in receipt['cross_manifest_checks'].values()),
            'independent cross-manifest check')
    summaries = receipt['summaries']
    require(set(summaries) == {'closure_chain', 'portable', 'private_indexed', 'protected_originals'},
            'integrity summary coverage')
    for summary in summaries.values():
        require(summary['missing'] == [] and summary['mismatches'] == []
                and summary['count'] == summary['present'] == summary['matched'], 'independent integrity mismatch')
    require(summaries['portable']['count'] == 14 and summaries['private_indexed']['count'] == 3160
            and summaries['protected_originals']['count'] == 280, 'independent integrity counts')
    return True


def freeze(config_path=CONFIG):
    c, source, out, cp = paths(config_path)
    integrity = read(inside(c['source_integrity_path']))
    verify_integrity_receipt(integrity)
    require(read(inside(c['synthetic_tests_path']))['exit_code'] == 0, 'synthetic tests failed')
    verified = verify_source(c, source)
    write(out / 'ANALYSIS_FREEZE.json', {
        'created_utc': utc(), 'config': c, 'runtime': runtime(), 'exposure': c['exposure'],
        'sources': {str(p.relative_to(REPO)): sha(p) for p in source_files(c, cp)},
        'inputs': frozen_inputs(c, source), 'verification': verified,
    }, exclusive=True)
    print('ANALYSIS_FREEZE', sha(out / 'ANALYSIS_FREEZE.json'), flush=True)


def check_freeze(config_path=CONFIG):
    c, source, out, cp = paths(config_path)
    f = read(out / 'ANALYSIS_FREEZE.json')
    require(f['config'] == c and f['runtime'] == runtime(), 'analysis config/runtime drift')
    for path, digest in {**f['sources'], **f['inputs']}.items():
        require(sha(inside(path)) == digest, 'frozen source/input drift ' + path)
    verify_source(c, source)
    return c, source, out


def remap_cells(refs, old_cells, profiles, c, control_sources, check_files=True):
    reference_registry(refs, c)
    old = {(x['context'], x['arm']): x for x in old_cells}
    prof = {(x['context'], x['arm'].removeprefix('PROFILE::')): x for x in profiles}
    expected_profiles = {(pid, pk) for pid in legacy.expected_contexts(c) for pk in legacy.KEYS.values()}
    require(len(profiles) == len(prof) == 225 and set(prof) == expected_profiles, 'fixed profile coverage')
    cells, checked_files = [], {}
    for row in refs:
        context, arm = row['context'], row['arm']
        if arm in ('ADD_F', 'HGB4_F'):
            require(row['kind'] == 'historical_control', 'control reference type')
            src = control_sources[context, arm]
            require(row['source_path'] == src['predictions_path']
                    and row['source_sha256'] == src['predictions_sha256'], 'control source identity')
            x = old[context, arm]
        else:
            require(row['kind'] == 'alias_of_existing_profile', 'native reference type')
            require(row['profile_key'] in legacy.KEYS.values(), 'foreign alpha profile')
            require(float(row['alpha']) in legacy.ALPHAS
                    and legacy.KEYS[float(row['alpha'])] == row['profile_key'], 'alpha/profile mismatch')
            expected_path = 'artifacts/smart_recipe_shrinkage/v6/private/contexts/' + context + '/profile_predictions.parquet'
            require(row['source_path'] == expected_path, 'profile source path identity')
            x = prof[context, row['profile_key']]
            for field, source_key in [('row_order_digest', 'rows'), ('raw_digest', 'raw'),
                                       ('calibrated_digest', 'calibrated')]:
                require(array_digest(x[source_key]) == row[field], 'profile array identity ' + field)
        if check_files:
            if row['source_path'] not in checked_files:
                checked_files[row['source_path']] = sha(inside(row['source_path']))
            require(checked_files[row['source_path']] == row['source_sha256'], 'prediction payload changed')
        require(float(row['cutoff']) == x['cutoff'], 'cutoff identity')
        cell = {**x, 'arm': arm}
        legacy.validate(cell)
        if arm in ('LEGACY_CAL_MIN', 'LEGACY_CAL_ABS1SE'):
            old_arm = 'RAW_ADAPT' if arm == 'LEGACY_CAL_MIN' else 'RAW_1SE_BASELINE'
            for field in ('rows', 'raw', 'calibrated', 'decisions'):
                require(np.array_equal(cell[field], old[context, old_arm][field]), 'legacy alias drift')
        if arm == 'GLOBAL':
            for field in ('rows', 'raw', 'calibrated', 'decisions'):
                require(np.array_equal(cell[field], old[context, 'GLOBAL'][field]), 'GLOBAL alias drift')
        cells.append(cell)
    return cells


def load(c, source, out):
    c6, s6, _ = legacy.paths()
    cache = out / 'legacy_intake'
    (cache / 'tables').mkdir(parents=True, exist_ok=True)
    (cache / 'verification').mkdir(parents=True, exist_ok=True)
    old, profiles, groups, labels = legacy.load(c6, s6, cache)
    refs = read_refs(inside(c['arm_references_path']))
    controls = {(x['context'], x['arm']): x for x in legacy.jsonlines(s6 / 'intake/control_inventory.jsonl')}
    cells = remap_cells(refs, old, profiles, c, controls)
    pd.DataFrame(refs).to_csv(out / 'tables/arm_aliases.csv', index=False)
    selected = verify_selector_freezes(refs, c, source)
    pd.DataFrame(selected).to_csv(out / 'tables/selected_alpha.csv', index=False)
    prior_points = pd.read_csv(cache / 'tables/point_metrics.csv', float_precision='round_trip').set_index(
        ['context', 'arm', 'view', 'metric'])
    require(not prior_points.index.duplicated().any(), 'legacy point reference uniqueness')
    reference_alias = {(r['context'], r['arm']):
                       (r['arm'] if r['kind'] == 'historical_control' else 'PROFILE::' + r['profile_key'])
                       for r in refs}
    points, policies = [], []
    maxerr, point_checks = 0., 0
    for x in [*cells, *profiles]:
        meta = {k: x[k] for k in ('context', 'family', 'repeat', 'fold', 'half', 'arm')}
        target = x['arm'] if x['arm'].startswith('PROFILE::') else reference_alias[x['context'], x['arm']]
        for view in c['views']:
            for metric, value in zip(NAMES, reference(x['y'], x[view])):
                previous = prior_points.loc[(x['context'], target, view, metric)]
                maxerr = max(maxerr, legacy.discrepancy(value, previous['value'], 'mapped point reference mismatch'))
                require(int(previous['n']) == len(x['y']) and int(previous['events']) == int(x['y'].sum()),
                        'mapped point support mismatch')
                point_checks += 1
                points.append({**meta, 'view': view, 'metric': metric, 'value': value,
                               'n': len(x['y']), 'events': int(x['y'].sum())})
        policies.append({**meta, 'cutoff': x['cutoff'], **rate_counts(x['y'], x['decisions'])})
    pd.DataFrame(points).to_csv(out / 'tables/point_metrics.csv', index=False)
    pd.DataFrame(policies).to_csv(out / 'tables/policy_counts.csv', index=False)
    write(out / 'verification/point_reference.json', {'passed': True, 'checks': point_checks,
          'max_abs_error': maxerr, 'reference': 'Every mapped arm/profile recalculated using sklearn and compared '
          'with authenticated historical per-profile/control point metrics; no pooling of folds.'})
    write(out / 'verification/aliases.json', {'passed': True, 'cells': len(cells), 'profiles': len(profiles),
          'point_metric_count': len(points), 'all_legacy_and_GLOBAL_aliases_unchanged': True,
          'recovered_cells': sorted('::'.join(k) for k in BLOCKED_KEYS),
          'historical_partial_disposition_preserved': True})
    return cells, profiles, groups, labels


def summary_rows(result, c):
    rows = {k: [] for k in ('arm_bands', 'contrast_bands', 'policy_bands', 'policy_contrast_bands',
                            'repeat_points', 'relative_bce_bands', 'training_amount_interaction_bands')}
    for family in ('full', 'half'):
        for view in c['views']:
            means = {a: legacy.overall(result, c, family, a, view) for a in c[family + '_arms']}
            for arm, (point, draws) in means.items():
                for i, metric in enumerate(NAMES):
                    rows['arm_bands'].append({'family': family, 'arm': arm, 'view': view, 'metric': metric,
                                             **band(point[i], draws[:, i], c)})
                    for r in c['repeats']:
                        rows['repeat_points'].append({'family': family, 'arm': arm, 'view': view,
                            'metric': metric, 'repeat': r, 'point': result['metric_point'][family, r, arm, view][i]})
            for a, b in c['contrasts']:
                pa, da = means[a]; pb, db = means[b]
                meta = {'family': family, 'candidate': a, 'comparator': b, 'view': view}
                for i, metric in enumerate(NAMES):
                    rows['contrast_bands'].append({**meta, 'metric': metric, **band(pa[i] - pb[i], da[:, i] - db[:, i], c)})
                with np.errstate(divide='ignore', invalid='ignore'):
                    relative = (pa[3] - pb[3]) / pb[3]
                    relative_draws = (da[:, 3] - db[:, 3]) / db[:, 3]
                rows['relative_bce_bands'].append({**meta, 'metric': 'relative_bce_difference',
                    'definition': '(candidate-comparator)/comparator', 'unit': 'fraction',
                    'comparator_bce': pb[3], **band(relative, relative_draws, c)})
        policies = {a: (np.mean([result['policy_point'][family, r, a] for r in c['repeats']], axis=0),
                        np.mean([result['policy_draws'][family, r, a] for r in c['repeats']], axis=0))
                    for a in c[family + '_arms']}
        for a, (point, draws) in policies.items():
            for i, metric in enumerate(RATES):
                rows['policy_bands'].append({'family': family, 'arm': a, 'metric': metric,
                                            **band(point[i], draws[:, i], c)})
        for a, b in c['contrasts']:
            pa, da = policies[a]; pb, db = policies[b]
            for i, metric in enumerate(RATES):
                rows['policy_contrast_bands'].append({'family': family, 'candidate': a, 'comparator': b,
                    'metric': metric, **band(pa[i] - pb[i], da[:, i] - db[:, i], c)})
    for a in c['training_amount_candidates']:
        for view in c['views']:
            point, draws = legacy.interaction(result, c, a, view)
            for i, metric in enumerate(NAMES):
                rows['training_amount_interaction_bands'].append({'candidate': a, 'comparator': 'GLOBAL',
                    'view': view, 'metric': metric,
                    'definition': '(half candidate-half GLOBAL)-(full candidate-full GLOBAL)',
                    **band(point[i], draws[:, i], c)})
    return rows


def summaries(result, c, out):
    rows = summary_rows(result, c)
    expected = {'arm_bands': 180, 'contrast_bands': 300, 'policy_bands': 90,
                'policy_contrast_bands': 150, 'repeat_points': 540,
                'relative_bce_bands': 60, 'training_amount_interaction_bands': 40}
    for name, table in rows.items():
        require(len(table) == expected[name], 'summary completeness ' + name)
        for row in table:
            row['procedure_scope'] = ('strict_v7_full' if row.get('family') == 'full' else
                                      'v7_A2_half' if row.get('family') == 'half' else
                                      'v7_A2_half_minus_strict_v7_full')
            if 'band_status' in row:
                row['interval_label'] = c['interval_label']
        pd.DataFrame(table).to_csv(out / 'tables' / (name + '.csv'), index=False)
    primary = [x for x in rows['contrast_bands'] if all(x[k] == v for k, v in c['primary'].items())]
    require(len(primary) == 1, 'primary uniqueness')
    write(out / 'tables/primary.json', primary[0])
    write(out / 'verification/summary_coverage.json', {'passed': True, 'counts': expected,
          'half_aggregation': 'mean two half metrics, equal folds, equal repeats; no probability ensemble',
          'original_blocked_half_context': 'half/r2029/f0/h0',
          'half_results_include_declared_A2_recovery': True, 'full_lane_unaltered_by_A2': True})
    return expected


def run(config_path=CONFIG):
    c, source, out = check_freeze(config_path)
    require(not (out / 'RUN_STARTED.json').exists(), 'analysis run already started; never overwrite')
    for name in ('tables', 'verification', 'private'):
        (out / name).mkdir(parents=True, exist_ok=True)
    write(out / 'RUN_STARTED.json', {'utc': utc(), 'freeze_sha256': sha(out / 'ANALYSIS_FREEZE.json')}, exclusive=True)
    start = time.monotonic()
    cells, profiles, groups, labels = load(c, source, out)
    print('COMPLETE MATRIX LOADED:405 arms,225 fixed profiles', flush=True)
    def progress(done, total):
        if done % 8 == 0 or done == total:
            print(f'REWEIGHTING {done}/{total} elapsed={time.monotonic()-start:.1f}s', flush=True)
    result = compute(cells, groups, draws=c['bootstrap']['draws'], seed=c['bootstrap']['seed'],
                     chunk_size=c['bootstrap']['chunk_size'], progress=progress)
    counts = summaries(result, c, out)
    legacy.weighted_check(result, cells, groups, c, out)
    keys, pkeys = sorted(result['metric_draws']), sorted(result['policy_draws'])
    np.savez_compressed(out / 'private/draws.npz', metrics=np.stack([result['metric_draws'][k] for k in keys]),
                        policy=np.stack([result['policy_draws'][k] for k in pkeys]))
    write(out / 'private/draw_keys.json', {'metrics': keys, 'policy': pkeys})
    check_freeze(config_path)
    write(out / 'completion.json', {'utc': utc(), 'status': 'NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING',
          'freeze_sha256': sha(out / 'ANALYSIS_FREEZE.json'), 'draws': c['bootstrap']['draws'],
          'weight_sha256': result['weight_sha256'], 'elapsed_seconds': time.monotonic()-start,
          'record_count': len(groups), 'events': int(labels.sum()), 'groups': len(np.unique(groups)),
          'cells': len(cells), 'profiles': len(profiles), 'counts': counts,
          'new_fits': 0, 'new_inference': 0, 'external_data_read': False,
          'original_v7_partial_preserved': True, 'A2_recovery_affects_only_two_half_selector_cells': True,
          'exposure': c['exposure'], 'interval_label': c['interval_label'], 'limits': c['limits']}, exclusive=True)
    print('NUMERICAL ANALYSIS COMPLETE', flush=True)
