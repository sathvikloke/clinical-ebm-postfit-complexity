




from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ecg_smart_attenuation_analysis_v5.statistics import compute
from ecg_smart_attenuation_analysis_v5.pipeline import (
    NAMES, RATES, band, discrepancy, policy_reference, rate_counts,
    read, reference, require, runtime, sha, utc, write,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/smart_recipe_analysis_v6.json'
ALPHAS = (0., .25, .5, .75, 1.)
KEYS = dict(zip(ALPHAS, ('RAW/alpha_0p0', 'RAW/alpha_0p25', 'RAW/alpha_0p5',
                         'RAW/alpha_0p75', 'COMMON/alpha_1p0')))
ARMS = ('GLOBAL', 'RAW_ZERO', 'RAW_ADAPT', 'RAW_1SE_BASELINE', 'ADD_F', 'HGB4_F')
CANDIDATES = ('RAW_1SE_BASELINE', 'RAW_ADAPT')
STABILITY_ARMS = ('GLOBAL', 'RAW_ADAPT', 'RAW_1SE_BASELINE')


def paths():
    c = read(CONFIG)
    require(c['source_root'] == 'artifacts/smart_recipe_shrinkage/v6', 'source root')
    require(c['output_root'] == 'artifacts/smart_recipe_analysis/v6', 'exclusive output root')
    require(c['repeats'] == [2027, 2028, 2029] and c['folds'] == list(range(5)), 'fixed context matrix')
    require(c['full_arms'] == list(ARMS) and c['half_arms'] == list(ARMS), 'fixed arm matrix')
    require(c['views'] == ['raw', 'calibrated'] and c['metrics'] == NAMES, 'metric/view registry')
    require(len(c['contrasts']) == 10 and len({tuple(p) for p in c['contrasts']}) == 10, 'contrast registry')
    require(c['bootstrap']['draws'] == 10000 and c['bootstrap']['seed'] == 2026113006
            and c['bootstrap']['chunk_size'] == 128, 'frozen draw specification')
    require(c['verification']['weighted_reference_draws'] == 3, 'weighted reference specification')
    return c, REPO / c['source_root'], REPO / c['output_root']


def source_files(c):
    return [CONFIG, REPO / c['analysis_plan_path'], REPO / 'scripts/smart_recipe_analysis_v6.py',
            REPO / 'src/ecg_smart_analysis_v4/metrics.py',
            REPO / 'src/ecg_smart_attenuation_analysis_v5/pipeline.py',
            REPO / 'src/ecg_smart_attenuation_analysis_v5/statistics.py',
            *sorted((REPO / 'src/ecg_smart_recipe_analysis_v6').glob('*.py')),
            REPO / 'tests/test_smart_recipe_analysis_v6.py',
            REPO / 'tests/test_smart_attenuation_analysis_v5_statistics.py',
            REPO / 'tests/test_smart_attenuation_analysis_v5_pipeline.py']


def verify_source(c, s):
    for p, h in [(s / 'freezes/F2.json', c['source_F2_sha256']),
                 (REPO / c['source_config_path'], c['source_config_sha256']),
                 (REPO / c['source_master_path'], c['source_master_sha256']),
                 *[(REPO / c[k + '_path'], c[k + '_sha256']) for k in ('groups', 'splits')]]:
        require(sha(p) == h, 'input hash ' + str(p))
    f2, completion, index = (read(s / p) for p in ('freezes/F2.json', 'completion.json', 'ARTIFACT_INDEX.json'))
    require(completion['f2_sha256'] == sha(s / 'freezes/F2.json'), 'completion F2 linkage')
    require(f2['artifact_index_sha256'] == sha(s / 'ARTIFACT_INDEX.json'), 'F2 index linkage')
    require(completion['disposition'] == f2['disposition'] == 'EXECUTION_READY_FOR_CODEX', 'source closure')
    require(index['n'] == len(index['artifacts']) == c.get('source_index_count', 774), 'sealed index count')
    seen = set()
    for item in index['artifacts']:
        p = s / item['path']
        require(p.resolve().is_relative_to(s.resolve()) and item['path'] not in seen, 'sealed member identity')
        seen.add(item['path'])
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'sealed member drift ' + item['path'])
    for p, h in completion['post_closure_receipts'].items():
        require(sha(s / p) == h, 'postclosure receipt drift ' + p)
    require(sha(s / 'CODEX_RETURN.md') == completion['return_sha256'], 'return receipt drift')
    for item in jsonlines(s / 'intake/control_inventory.jsonl'):
        require(sha(REPO / item['predictions_path']) == item['predictions_sha256'], 'historical control drift')


def freeze():
    c, s, o = paths()
    verify_source(c, s)
    synthetic = o / 'verification/synthetic_tests.json'
    integrity = REPO / c['source_integrity_path']
    require(read(synthetic)['exit_code'] == 0, 'synthetic tests did not pass')
    receipt = read(integrity)
    require(receipt.get('command_exit_code') == 0 and receipt.get('n_failed') == 0 and receipt.get('integrity_status') == 'PASS', 'source integrity did not pass')
    package = ['ARTIFACT_INDEX.json', 'freezes/F2.json', 'completion.json', 'CODEX_RETURN.md',
               'intake/identity_graph.json', 'intake/control_inventory.jsonl', 'intake/source_manifest.jsonl',
               *read(s / 'completion.json')['post_closure_receipts']]
    f = {'created_utc': utc(), 'exposure': c['exposure'], 'config': c, 'runtime': runtime(),
         'sources': {str(p.relative_to(REPO)): sha(p) for p in source_files(c)},
         'source_package': {p: sha(s / p) for p in package},
         'synthetic_receipt_sha256': sha(synthetic), 'source_integrity_sha256': sha(integrity)}
    write(o / 'ANALYSIS_FREEZE.json', f, exclusive=True)
    print('ANALYSIS_FREEZE', sha(o / 'ANALYSIS_FREEZE.json'), flush=True)


def check_freeze():
    c, s, o = paths()
    f = read(o / 'ANALYSIS_FREEZE.json')
    require(f['config'] == c and f['runtime'] == runtime(), 'configuration/runtime drift')
    for p, h in f['sources'].items():
        require(sha(REPO / p) == h, 'source drift ' + p)
    for p, h in f['source_package'].items():
        require(sha(s / p) == h, 'package drift ' + p)
    require(sha(REPO / c['source_integrity_path']) == f['source_integrity_sha256'], 'integrity receipt drift')
    require(sha(o / 'verification/synthetic_tests.json') == f['synthetic_receipt_sha256'], 'synthetic receipt drift')
    verify_source(c, s)
    return c, s, o


def jsonlines(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line]


def expected_contexts(c):
    return ([f'full/r{r}/f{f}' for r in c['repeats'] for f in c['folds']] +
            [f'half/r{r}/f{f}/h{h}' for r in c['repeats'] for f in c['folds'] for h in (0, 1)])


def check_graph(c, graph, manifest, controls):
    contexts = expected_contexts(c)
    require(len(manifest) == 45 and {x['parent_id'] for x in manifest} == set(contexts), 'source manifest contexts')
    for name, expected in [('cells', {p + '::' + a for p in contexts for a in ARMS}),
                           ('profiles', {p + '::' + k for p in contexts for k in KEYS.values()})]:
        require(len(graph[name]) == len(expected) and set(graph[name]) == expected, 'exact ' + name + ' graph')
    expected = {(p, a) for p in contexts for a in ('ADD_F', 'HGB4_F')}
    require(len(controls) == 90 and {(x['context'], x['arm']) for x in controls} == expected, 'control identities')
    return contexts


def selector_from_losses(profiles):

    require(set(profiles) == set(KEYS.values()), 'selector profile registry')
    losses, means = {}, {}
    for alpha, pk in KEYS.items():
        p = profiles[pk]
        x = np.asarray(p['meta_fold_bce'], dtype=float)
        require(x.shape == (3,) and np.isfinite(x).all() and (x >= 0).all(), 'selector training losses')
        require(p['alpha'] == alpha, 'profile alpha identity')
        losses[str(alpha)] = x.tolist()
        means[str(alpha)] = float(np.mean(x))
        require(means[str(alpha)] == float(p['mean_meta_bce']), 'stored training mean mismatch')
    minimum = min(means.values())
    ties = [a for a in ALPHAS if means[str(a)] <= minimum + 1e-12]
    best = min(ties)
    se = float(np.std(losses[str(best)], ddof=1) / np.sqrt(3))
    threshold = means[str(best)] + se + 1e-12
    eligible = [a for a in ALPHAS if means[str(a)] <= threshold]
    conservative = max(eligible)
    return {'fold_losses': losses, 'means': means, 'minimum_mean': minimum, 'adapt_tie_set': ties,
            'RAW_ADAPT_alpha': best, 'm_best': means[str(best)], 's_best': se, 'threshold': threshold,
            'eligible': eligible, 'RAW_1SE_BASELINE_alpha': conservative,
            'changed_vs_adapt': conservative != best}


def check_aliases(fz):
    calculated = selector_from_losses(fz['profiles'])
    for key, value in calculated.items():
        require(fz['selector'][key] == value, 'selector mismatch ' + key)
    mapping = {'GLOBAL': KEYS[1.], 'RAW_ZERO': KEYS[0.],
               **{a: KEYS[calculated[a + '_alpha']] for a in CANDIDATES}}
    require(fz['arms'] == mapping, 'native alias mismatch')
    for p in fz['profiles'].values():
        require(np.isfinite(p['cutoff']) and repr(p['cutoff']) == p['cutoff_repr'], 'exact frozen cutoff')
    return mapping, calculated


def validate(x):
    rows, y = np.asarray(x['rows']), np.asarray(x['y'])
    require(rows.ndim == 1 and rows.dtype.kind in 'iu' and len(rows) > 0
            and len(np.unique(rows)) == len(rows), 'duplicate or invalid rows')
    require(y.shape == rows.shape and np.isin(y, (0, 1)).all(), 'binary outcomes')
    for view in ('raw', 'calibrated'):
        v = np.asarray(x[view])
        require(v.shape == rows.shape and np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all(), 'invalid probabilities')
    d = np.asarray(x['decisions'])
    require(d.shape == rows.shape and d.dtype == np.dtype(bool), 'Boolean policy schema')
    require(np.isfinite(x['cutoff']), 'invalid cutoff')
    require(np.array_equal(d, x['calibrated'] >= x['cutoff']), 'frozen policy mismatch')


def prediction_item(q, base, arm, cutoff):
    require({'row_index', 'raw', 'calibrated', 'policy_positive'}.issubset(q), 'prediction columns')
    q = q.sort_values('row_index')
    require(q.row_index.dtype.kind in 'iu' and np.array_equal(q.row_index, base['rows']), 'prediction row alignment')
    require(q.policy_positive.dtype == np.dtype(bool), 'Boolean policy schema')
    item = {**base, 'arm': arm, 'raw': q.raw.to_numpy(), 'calibrated': q.calibrated.to_numpy(),
            'decisions': q.policy_positive.to_numpy(), 'cutoff': float(cutoff)}
    validate(item)
    return item


def load(c, s, o):
    graph = read(s / 'intake/identity_graph.json')
    manifest, controls = jsonlines(s / 'intake/source_manifest.jsonl'), jsonlines(s / 'intake/control_inventory.jsonl')
    contexts = check_graph(c, graph, manifest, controls)
    ctl = {(v['context'], v['arm']): v for v in controls}
    sources = {v['parent_id']: v for v in manifest}
    g = pd.read_parquet(REPO / c['groups_path']).sort_values('row_index')
    require(g.row_index.dtype.kind in 'iu' and np.array_equal(g.row_index, np.arange(c['record_count'])), 'global group rows')
    groups = g.group.to_numpy()
    require(not pd.isna(groups).any() and len(np.unique(groups)) == c['vector_groups'], 'group count')
    splits = pd.read_parquet(REPO / c['splits_path'])
    labels = np.full(len(g), -1, dtype=np.int8)
    cells, profiles, selectors, aliases, input_hashes = [], [], [], [], {}
    for pid in contexts:
        family, rr, ff, *hh = pid.split('/')
        r, fold, half = int(rr[1:]), int(ff[1:]), int(hh[0][1:]) if hh else None
        d = s / 'private/contexts' / pid
        rec, fz = read(d / 'evaluation_receipt.json'), read(d / 'scoring_freeze.json')
        require(rec['parent_id'] == fz['parent_id'] == pid, 'context receipt identity')
        for name, key in [('scoring_freeze.json', 'scoring_freeze_sha256'),
                          ('profile_predictions.parquet', 'profile_predictions_sha256'),
                          ('eval_labels.parquet', 'eval_labels_sha256')]:
            digest = sha(d / name)
            require(digest == rec[key], pid + ' ' + name + ' hash')
            input_hashes[str((d / name).relative_to(REPO))] = digest
        training = d / 'training_controls.json'
        if not training.exists():
            training = REPO / 'artifacts/smart_interaction_attenuation/v5' / sources[pid]['v5_parent_dir'] / 'parent_freeze.json'
        require(sha(training) == fz['training_controls_sha256'], 'training control hash')
        training_source = read(training)
        if training.name == 'training_controls.json':
            training_profiles = {p['profile_key']: p for p in training_source['rows']}
        else:
            training_profiles = {k: training_source['profiles'][k] for k in KEYS.values()}
        for pk in KEYS.values():
            for field in ('meta_fold_bce', 'mean_meta_bce'):
                require(training_profiles[pk][field] == fz['profiles'][pk][field], 'training loss source mismatch')
        input_hashes[str(training.relative_to(REPO))] = sha(training)
        mapping, selected = check_aliases(fz)
        selectors.append({'context': pid, 'family': family, 'repeat': r, 'fold': fold, 'half': half,
                          **{k: selected[k] for k in ('RAW_ADAPT_alpha', 'RAW_1SE_BASELINE_alpha', 'm_best', 's_best', 'threshold', 'changed_vs_adapt')},
                          'eligible': ' '.join(repr(a) for a in selected['eligible']),
                          'one_se_selects_alpha1': selected['RAW_1SE_BASELINE_alpha'] == 1.,
                          **{'train_mean_bce_' + str(a): selected['means'][str(a)] for a in ALPHAS},
                          'training_controls_sha256': fz['training_controls_sha256']})
        lab = pd.read_parquet(d / 'eval_labels.parquet').sort_values('row_index')
        require(lab.row_index.dtype.kind in 'iu' and np.isin(lab.label, (0, 1)).all(), 'label schema')
        rows, y = lab.row_index.to_numpy(), lab.label.to_numpy(dtype=np.int8)
        expected = np.sort(splits[(splits['repeat'] == r) & (splits.fold == fold) & (splits.outer_role == 'outer_eval')].row_index.to_numpy())
        require(np.array_equal(rows, expected), pid + ' outer partition mismatch')
        require(((labels[rows] == -1) | (labels[rows] == y)).all(), 'inconsistent outcomes')
        labels[rows] = y
        pred = pd.read_parquet(d / 'profile_predictions.parquet')
        require(set(pred.profile_key) == set(KEYS.values()) and not pred.duplicated(['profile_key', 'row_index']).any(), 'profile schema')
        base = {'context': pid, 'family': family, 'repeat': r, 'fold': fold, 'half': half, 'rows': rows, 'y': y}
        pmap = {}
        for pk in KEYS.values():
            pmap[pk] = prediction_item(pred[pred.profile_key == pk], base, 'PROFILE::' + pk, fz['profiles'][pk]['cutoff'])
            profiles.append(pmap[pk])
        for arm in c[family + '_arms']:
            if arm in mapping:
                target, kind = pid + '::' + mapping[arm], 'v6_profile_alias'
                item = {**pmap[mapping[arm]], 'arm': arm}
            else:
                v = ctl[pid, arm]
                p = REPO / v['predictions_path']
                require(sha(p) == v['predictions_sha256'], 'control hash')
                input_hashes[str(p.relative_to(REPO))] = sha(p)
                item = prediction_item(pd.read_parquet(p), base, arm, v['cutoff'])
                target, kind = v['predictions_path'], 'historical_control'
            aliases.append({'context': pid, 'arm': arm, 'target': target, 'target_kind': kind, 'cutoff': item['cutoff']})
            cells.append(item)
    require(len(cells) == 270 and len(profiles) == 225, 'loaded matrix')
    require((labels >= 0).all() and int(labels.sum()) == c['event_count'], 'outcome coverage')
    verify_points(cells, profiles, aliases, selectors, c, s, o)
    lookup = {(x['context'], x['arm']): x for x in cells}
    identities = []
    for pid in contexts:
        a, b = lookup[pid, 'RAW_1SE_BASELINE'], lookup[pid, 'GLOBAL']
        identities.append({'context': pid, 'family': a['family'],
                           **{k + '_exactly_equal': bool(np.array_equal(a[k], b[k])) for k in ('raw', 'calibrated', 'decisions')},
                           'cutoff_exactly_equal': a['cutoff'] == b['cutoff']})
    write(o / 'verification/primary_alias_identity.json', {'passed': True, 'contexts': identities,
          'all_full_exactly_identical': all(all(v for k, v in row.items() if k.endswith('_equal')) for row in identities if row['family'] == 'full')})
    write(o / 'verification/intake.json', {'passed': True, 'logical_cells': len(cells), 'profiles': len(profiles),
          'records': len(groups), 'events': int(labels.sum()), 'groups': len(np.unique(groups)), 'input_hashes': input_hashes})
    return cells, profiles, groups, labels


def verify_points(cells, profiles, aliases, selectors, c, s, o):
    points, policies = [], []
    alias = {(x['context'], x['arm']): x for x in aliases}
    for collection, name, key in [(cells, 'arm_metrics', 'arm'), (profiles, 'profile_metrics', 'profile_key')]:
        producer = pd.read_csv(s / 'tables' / (name + '.csv')).set_index(['context', key, 'view', 'metric'])
        require(len(producer) == len(collection) * 10 and not producer.index.duplicated().any(), name + ' matrix')
        maxerr, checks = 0., 0
        for x in collection:
            meta = {k: x[k] for k in ('context', 'family', 'repeat', 'fold', 'half', 'arm')}
            identity = x['arm'].removeprefix('PROFILE::') if key == 'profile_key' else x['arm']
            for view in c['views']:
                for metric, value in zip(NAMES, reference(x['y'], x[view])):
                    old = producer.loc[(x['context'], identity, view, metric)]
                    error = discrepancy(value, old['value'], 'producer point mismatch')
                    require(int(old['n']) == len(x['y']) and int(old['events']) == int(x['y'].sum()), 'producer denominator mismatch')
                    if key == 'arm':
                        for k in ('target', 'target_kind'):
                            require(old[k] == alias[x['context'], x['arm']][k], 'producer alias mismatch')
                    checks += 1
                    maxerr = max(maxerr, error)
                    points.append({**meta, 'view': view, 'metric': metric, 'value': value, 'n': len(x['y']), 'events': int(x['y'].sum())})
            policies.append({**meta, 'cutoff': x['cutoff'], **rate_counts(x['y'], x['decisions'])})
        write(o / 'verification' / (name + '_reference.json'), {'checks': checks, 'max_abs_error': maxerr,
              'reference': 'independent sklearn saved-probability calculation', 'passed': True})
    source_policy = pd.read_csv(s / 'tables/policy_counts.csv', float_precision='round_trip').set_index(['context', 'arm'])
    require(len(source_policy) == 495 and not source_policy.index.duplicated().any(), 'policy matrix')
    for row, x in zip(policies, [*cells, *profiles]):
        old = source_policy.loc[row['context'], row['arm']]
        require(float(old['cutoff']) == row['cutoff'] and old['comparison'] == '>=', 'policy cutoff alias')
        for k in ('tp', 'fp', 'tn', 'fn'):
            require(int(old[k]) == row[k], 'policy count mismatch')
        discrepancy(old[RATES].to_numpy(float), policy_reference(x['y'], x['decisions'], np.ones(len(x['y']))), 'policy rate mismatch')
    selected = pd.read_csv(s / 'tables/selected_alpha.csv', float_precision='round_trip').set_index('context')
    require(len(selected) == 45 and not selected.index.duplicated().any(), 'selector table matrix')
    for row in selectors:
        for k in ('RAW_ADAPT_alpha', 'RAW_1SE_BASELINE_alpha', 'm_best', 's_best', 'threshold', 'changed_vs_adapt', 'eligible', 'training_controls_sha256', 'one_se_selects_alpha1', *['train_mean_bce_' + str(a) for a in ALPHAS]):
            require(selected.loc[row['context'], k] == row[k], 'selector table mismatch ' + k)
    for name, rows in [('point_metrics', points), ('policy_counts', policies), ('selected_alpha', selectors), ('arm_aliases', aliases)]:
        pd.DataFrame(rows).to_csv(o / 'tables' / (name + '.csv'), index=False)
    write(o / 'verification/policy_reference.json', {'passed': True, 'count_checks': 495 * 4, 'rate_checks': 495 * 5, 'exact_cutoff_checks': 495})
    write(o / 'verification/selectors_aliases.json', {'passed': True, 'selectors': 45, 'training_loss_values': 675,
          'native_aliases': 180, 'historical_aliases': 90, 'frozen_profile_cutoffs': 225,
          'method': 'Independently recomputed from saved training losses; exact stored selection, alias and cutoff checks'})


def overall(result, c, family, arm, view):
    point = np.mean([result['metric_point'][family, r, arm, view] for r in c['repeats']], axis=0)
    draws = np.mean([result['metric_draws'][family, r, arm, view] for r in c['repeats']], axis=0)
    return point, draws


def interaction(result, c, candidate, view):

    fp, fd = overall(result, c, 'full', candidate, view)
    fg, fgd = overall(result, c, 'full', 'GLOBAL', view)
    hp, hd = overall(result, c, 'half', candidate, view)
    hg, hgd = overall(result, c, 'half', 'GLOBAL', view)
    return (hp - hg) - (fp - fg), (hd - hgd) - (fd - fgd)


def summary_rows(result, c):
    absolute, contrasts, policies, repeats, relative, interactions = [], [], [], [], [], []
    for family in ('full', 'half'):
        arms = c[family + '_arms']
        for view in c['views']:
            means = {arm: overall(result, c, family, arm, view) for arm in arms}
            for arm, (point, draws) in means.items():
                for i, metric in enumerate(NAMES):
                    absolute.append({'family': family, 'arm': arm, 'view': view, 'metric': metric, **band(point[i], draws[:, i], c)})
                    for r in c['repeats']:
                        repeats.append({'family': family, 'arm': arm, 'view': view, 'metric': metric, 'repeat': r,
                                        'point': result['metric_point'][family, r, arm, view][i]})
            for a, b in c['contrasts']:
                pa, da = means[a]
                pb, db = means[b]
                for i, metric in enumerate(NAMES):
                    contrasts.append({'family': family, 'candidate': a, 'comparator': b, 'view': view, 'metric': metric,
                                      **band(pa[i] - pb[i], da[:, i] - db[:, i], c)})
            for a in CANDIDATES:
                pa, da = means[a]
                pg, dg = means['GLOBAL']
                with np.errstate(divide='ignore', invalid='ignore'):
                    value = (pg[3] - pa[3]) / pg[3]
                    draws = (dg[:, 3] - da[:, 3]) / dg[:, 3]
                relative.append({'family': family, 'candidate': a, 'comparator': 'GLOBAL', 'view': view,
                                 'metric': 'relative_bce_reduction', 'definition': '(GLOBAL-candidate)/GLOBAL',
                                 'unit': 'fraction', **band(value, draws, c)})
        for a, b in c['contrasts']:
            pa, pb = [np.mean([result['policy_point'][family, r, arm] for r in c['repeats']], axis=0) for arm in (a, b)]
            da, db = [np.mean([result['policy_draws'][family, r, arm] for r in c['repeats']], axis=0) for arm in (a, b)]
            for i, metric in enumerate(RATES):
                policies.append({'family': family, 'candidate': a, 'comparator': b, 'metric': metric,
                                 **band(pa[i] - pb[i], da[:, i] - db[:, i], c)})
    for a in CANDIDATES:
        for view in c['views']:
            point, draws = interaction(result, c, a, view)
            for i, metric in enumerate(NAMES):
                interactions.append({'candidate': a, 'comparator': 'GLOBAL', 'view': view, 'metric': metric,
                                     'definition': '(half candidate-half GLOBAL)-(full candidate-full GLOBAL)',
                                     **band(point[i], draws[:, i], c)})
    return {'arm_bands': absolute, 'contrast_bands': contrasts, 'policy_contrast_bands': policies,
            'repeat_points': repeats, 'relative_bce_bands': relative, 'training_amount_interaction_bands': interactions}


def summaries(result, c, s, o):
    rows = summary_rows(result, c)
    expected = {'arm_bands': 120, 'contrast_bands': 200, 'policy_contrast_bands': 100,
                'repeat_points': 360, 'relative_bce_bands': 8, 'training_amount_interaction_bands': 20}
    for name, table in rows.items():
        require(len(table) == expected[name], 'summary coverage ' + name)
        for row in table:
            if 'band_status' in row:
                row['interval_label'] = c['interval_label']
        pd.DataFrame(table).to_csv(o / 'tables' / (name + '.csv'), index=False)
    primary = [r for r in rows['relative_bce_bands'] if r['family'] == 'full' and r['candidate'] == 'RAW_1SE_BASELINE' and r['view'] == 'calibrated'][0]
    write(o / 'tables/primary_relative_bce.json', primary)
    sources = [('contrast_bands', 'contrasts.csv', 'diff', [('family', 'lane'), ('candidate', 'a'), ('comparator', 'b')]),
               ('training_amount_interaction_bands', 'training_amount_interactions.csv', 'half_minus_full', [('candidate', 'intervention')])]
    checks, maxerr = 0, 0.
    for name, filename, value_key, mapping in sources:
        source = pd.read_csv(s / 'tables' / filename)
        source = source[source.level == 'overall']
        require(len(source) == len(rows[name]), 'source overall coverage')
        for row in rows[name]:
            q = source
            for mine, theirs in [*mapping, ('view', 'view'), ('metric', 'metric')]:
                q = q[q[theirs] == row[mine]]
            require(len(q) == 1, 'source aggregate identity')
            maxerr = max(maxerr, discrepancy(row['point'], q.iloc[0][value_key], 'aggregate mismatch'))
            checks += 1
    source = pd.read_csv(s / 'tables/repeat_metrics.csv')
    for row in rows['repeat_points']:
        q = source[(source.level == 'repeat') & (source.lane == row['family']) & (source.arm == row['arm'])
                   & (source['repeat'] == row['repeat']) & (source.view == row['view']) & (source.metric == row['metric'])]
        require(len(q) == 1, 'source repeat identity')
        maxerr = max(maxerr, discrepancy(row['point'], q.iloc[0]['value'], 'repeat aggregation mismatch'))
        checks += 1
    write(o / 'verification/aggregation.json', {'passed': True, 'comparisons': checks,
          'max_abs_error': maxerr, 'counts': expected, 'half_aggregation': 'mean metrics within fold; no probability ensemble'})


def stability(cells, c, s, o):
    lookup = {(x['repeat'], x['fold'], x['half'], x['arm']): x for x in cells if x['family'] == 'half'}
    source = pd.read_csv(s / 'tables/half_stability.csv').set_index(['repeat', 'fold', 'arm'])
    require(len(source) == 45 and not source.index.duplicated().any(), 'stability source matrix')
    rows, maxerr, checks = [], 0., 0
    selected = pd.read_csv(o / 'tables/selected_alpha.csv').set_index('context')
    for r in c['repeats']:
        for f in c['folds']:
            for arm in STABILITY_ARMS:
                a, b = lookup[r, f, 0, arm], lookup[r, f, 1, arm]
                require(np.array_equal(a['rows'], b['rows']), 'half alignment')
                row = {'repeat': r, 'fold': f, 'arm': arm, 'n': len(a['rows']),
                       'policy_agreement': float(np.mean(a['decisions'] == b['decisions']))}
                for view in c['views']:
                    av, bv = a[view], b[view]
                    row['spearman_' + view] = (np.nan if np.all(av == av[0]) or np.all(bv == bv[0]) else float(spearmanr(av, bv).statistic))
                    row['spearman_' + view + '_reason'] = 'constant_vector' if np.all(av == av[0]) or np.all(bv == bv[0]) else None
                    reason = source.loc[(r, f, arm), 'spearman_' + view + '_reason']
                    require((pd.isna(reason) and row['spearman_' + view + '_reason'] is None) or reason == row['spearman_' + view + '_reason'], 'stability undefined reason')
                    row['mean_abs_diff_' + view] = float(np.mean(abs(av - bv)))
                for key in ('policy_agreement', 'spearman_raw', 'spearman_calibrated', 'mean_abs_diff_raw', 'mean_abs_diff_calibrated'):
                    maxerr = max(maxerr, discrepancy(row[key], source.loc[(r, f, arm), key], 'stability mismatch'))
                    checks += 1
                if arm != 'GLOBAL':
                    row['selected_alpha_h0'] = float(selected.loc[f'half/r{r}/f{f}/h0', arm + '_alpha'])
                    row['selected_alpha_h1'] = float(selected.loc[f'half/r{r}/f{f}/h1', arm + '_alpha'])
                    row['selected_alpha_agreement'] = row['selected_alpha_h0'] == row['selected_alpha_h1']
                    for key in ('selected_alpha_h0', 'selected_alpha_h1', 'selected_alpha_agreement'):
                        source_key = 'selected_alpha_agree' if key == 'selected_alpha_agreement' else key
                        require(row[key] == source.loc[(r, f, arm), source_key], 'stability selector mismatch')
                        checks += 1
                rows.append(row)
    pd.DataFrame(rows).to_csv(o / 'tables/half_stability.csv', index=False)
    write(o / 'verification/stability.json', {'checks': checks, 'contexts': 45, 'max_abs_error': maxerr, 'passed': True})


def weighted_check(result, cells, groups, c, o):
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(c['bootstrap']['seed'])
    maxerr, policy_maxerr, checks, policy_checks = 0., 0., 0, 0
    for draw in (-1, *range(c['verification']['weighted_reference_draws'])):
        weights = (np.ones(len(groups), dtype=int) if draw == -1 else
                   np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))[inverse])
        acc, pacc = {}, {}
        for x in cells:
            for view in c['views']:
                key = (x['family'], x['repeat'], x['arm'], view)
                acc.setdefault(key, []).append(reference(x['y'], x[view], weights[x['rows']]))
            key = (x['family'], x['repeat'], x['arm'])
            pacc.setdefault(key, []).append(policy_reference(x['y'], x['decisions'], weights[x['rows']]))
        for key, values in acc.items():
            actual = result['metric_point'][key] if draw == -1 else result['metric_draws'][key][draw]
            maxerr = max(maxerr, discrepancy(np.mean(values, axis=0), actual, 'weighted independent metric mismatch'))
            checks += 5
        for key, values in pacc.items():
            actual = result['policy_point'][key] if draw == -1 else result['policy_draws'][key][draw]
            policy_maxerr = max(policy_maxerr, discrepancy(np.mean(values, axis=0), actual, 'weighted independent policy mismatch'))
            policy_checks += 5
    write(o / 'verification/weighted_reference.json', {'metric_checks': checks, 'policy_checks': policy_checks,
          'draws': c['verification']['weighted_reference_draws'], 'original_point_also_checked': True,
          'max_metric_abs_error': maxerr, 'max_policy_abs_error': policy_maxerr, 'passed': True,
          'reference': 'Independent sklearn per-context weighted scores and direct policy arithmetic, independently replayed global RNG'})


def run():
    c, s, o = check_freeze()
    require(not (o / 'completion.json').exists(), 'analysis already completed; do not overwrite')
    for name in ('tables', 'verification', 'private'):
        (o / name).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write(o / 'RUN_STARTED.json', {'utc': utc(), 'freeze_sha256': sha(o / 'ANALYSIS_FREEZE.json')}, exclusive=True)
    cells, profiles, groups, labels = load(c, s, o)
    print('INTAKE AND 4950 POINT CHECKS COMPLETE', flush=True)
    stability(cells, c, s, o)
    def progress(done, total):
        if done % 8 == 0 or done == total:
            print(f'REWEIGHTING {done}/{total} elapsed={time.monotonic() - started:.1f}s', flush=True)
    result = compute(cells, groups, draws=c['bootstrap']['draws'], seed=c['bootstrap']['seed'],
                     chunk_size=c['bootstrap']['chunk_size'], progress=progress)
    summaries(result, c, s, o)
    weighted_check(result, cells, groups, c, o)
    keys, pkeys = sorted(result['metric_draws']), sorted(result['policy_draws'])
    np.savez_compressed(o / 'private/draws.npz', metrics=np.stack([result['metric_draws'][k] for k in keys]),
                        policy=np.stack([result['policy_draws'][k] for k in pkeys]))
    write(o / 'private/draw_keys.json', {'metrics': keys, 'policy': pkeys})
    check_freeze()
    write(o / 'completion.json', {'utc': utc(), 'status': 'NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING',
          'freeze_sha256': sha(o / 'ANALYSIS_FREEZE.json'), 'draws': c['bootstrap']['draws'],
          'weight_sha256': result['weight_sha256'], 'elapsed_seconds': time.monotonic() - started,
          'record_count': len(groups), 'events': int(labels.sum()), 'groups': len(np.unique(groups)),
          'point_metric_checks': 4950, 'overall_contrast_bands': 200, 'policy_contrast_bands': 100,
          'absolute_arm_bands': 120, 'repeat_points': 360, 'training_amount_interaction_bands': 20,
          'new_fits': 0, 'new_inference': 0, 'external_data_read': False, 'interval_label': c['interval_label']}, exclusive=True)
    print('NUMERICAL ANALYSIS COMPLETE', flush=True)
