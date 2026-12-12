from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BLOCKS = ('smart_transport', 'ctg', 'arrhythmia', 'diabetes', 'smart_development')
ALPHAS = (0., .25, .5, .75, 1.)
TAGS = ('A000', 'A025', 'A050', 'A075', 'A100')
V6_KEYS = ('RAW/alpha_0p0', 'RAW/alpha_0p25', 'RAW/alpha_0p5',
           'RAW/alpha_0p75', 'COMMON/alpha_1p0')
V9 = 'artifacts/two_component_calibration/v9'
V6 = 'artifacts/smart_recipe_shrinkage/v6'
V8 = 'artifacts/public_selection/v8'
A2 = 'artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _root(config):
    return Path(config.get('repo_root', REPO)).resolve()


def _path(root, value):
    p = Path(value)
    p = (root / p).resolve() if not p.is_absolute() else p.resolve()
    require(p.is_relative_to(root), 'input path escapes repository')
    return p


class _Collector:
    def __init__(self, config, frozen=None):
        self.root = _root(config)
        self.files = {}
        self.frozen = frozen

    def add(self, value, expected=None):
        p = _path(self.root, value)
        key = p.relative_to(self.root).as_posix()
        if key not in self.files:
            self.files[key] = sha(p)
        digest = self.files[key]
        if expected is not None:
            require(digest == expected, 'source hash mismatch: ' + key)
        if self.frozen is not None:
            require(self.frozen.get(key) == digest, 'source absent or changed since analysis freeze: ' + key)
        return p

    def json(self, value, expected=None):
        return json.loads(self.add(value, expected).read_text())

    def csv(self, value, expected=None):
        with self.add(value, expected).open(newline='') as f:
            return list(csv.DictReader(f))


def _index(collector, path, expected, base=''):
    index = collector.json(path, expected)
    entries = index['artifacts']
    require(len(entries) == index.get('n', len(entries)), 'index count mismatch')
    result = {}
    for row in entries:
        name = (Path(base) / row['path']).as_posix()
        require(name not in result, 'duplicate indexed path')
        result[name] = row['sha256']
    return result


def _indexed(collector, index, path):
    require(path in index, 'consumed source absent from authenticated index: ' + path)
    return collector.add(path, index[path])


def expected_contexts(block):
    if block == 'smart_transport':
        return {f'{block}/full/r{r}' for r in (2027, 2028, 2029)}
    return {f'{block}/{lane}/r{r}/f{f}' + (f'/h{h}' if h is not None else '')
            for lane in ('full', 'half') for r in (2027, 2028, 2029)
            for f in range(5) for h in ([None] if lane == 'full' else [0, 1])}


def _cell_meta(context):
    block, family, repeat, *rest = context.split('/')
    return {'context': context, 'family': family, 'repeat': int(repeat[1:]),
            'fold': int(rest[0][1:]) if rest else 0,
            'half': int(rest[1][1:]) if len(rest) > 1 else None}


def _record(context, arm, path, digest, cutoff, *, kind='historical',
            profile_key='', source='', status=''):
    return {'context': context, 'arm': arm, 'path': path, 'sha256': digest,
            'cutoff': float(cutoff), 'kind': kind, 'profile_key': profile_key,
            'source_experiment': source, 'source_status': status}


def _plan(config, blocks=None, frozen=None):
    selected = set(blocks or BLOCKS)
    require(selected <= set(BLOCKS), 'unknown reporting block')
    c = _Collector(config, frozen)
    manifest_path = config.get('input_manifest', 'docs/results/two_component_calibration_v9/ANALYSIS_INPUTS.json')
    manifest = c.json(manifest_path)
    active = c.json(manifest['package']['active'])
    require(sha(c.add(manifest_path)) == active['analysis_inputs_sha256'], 'v9 manifest/active linkage')
    require(active['generation'] == manifest['package']['generation'], 'v9 generation mismatch')
    ix9 = _index(c, active['generation'] + '/ARTIFACT_INDEX.json', active['index_sha256'], V9)
    for p, item in manifest['historical_bindings'].items():
        c.add(p, item['sha256'])
    for item in manifest['tables'].values():
        c.add(item['path'], item['sha256'])
    preds = c.csv(manifest['new_predictions']['references']['path'], manifest['new_predictions']['references']['sha256'])
    aliases = c.csv(manifest['aliases']['references']['path'], manifest['aliases']['references']['sha256'])
    context_rows = c.csv(manifest['tables']['context_summary.csv']['path'])
    contexts = {r['context_id']: r for r in context_rows if r['block'] in selected}
    require(len(contexts) == sum(len(expected_contexts(b)) for b in selected), 'context registry cardinality')
    for b in selected:
        require({x for x in contexts if x.startswith(b + '/')} == expected_contexts(b), 'context registry coverage')
    records = []
    new_lookup = {}
    for row in preds:
        if row['block'] not in selected:
            continue
        require(row['context_id'] in contexts, 'foreign prediction context')
        require(row['disposition'] == 'ACCEPTED' and row['export_status'] == 'EXPORTED', 'failed v9 profile requires explicit partial analysis')
        p = row['prediction_path']
        _indexed(c, ix9, p)
        c.add(p, row['prediction_sha256'])
        sidecar = str(Path(p).with_suffix('.json'))
        _indexed(c, ix9, sidecar)
        c.add(sidecar, row['sidecar_sha256'])
        item = _record(row['context_id'], row['profile'], p, row['prediction_sha256'], row['cutoff_repr'], kind='v9', source='v9', status=row['disposition'])
        key = row['context_id'], row['profile']
        require(key not in new_lookup, 'duplicate new profile identity')
        new_lookup[key] = item
        records.append(item)
    a2_choices = []
    orig_choices = {(a['context_id'], a['arm'], a['v9_profile'].split('_')[0]): a
                    for a in aliases if a['source_experiment'] == 'v8_recovery_a1/diabetes'
                    and a['alias_kind'] == 'INHERITED_SELECTOR_CHOICE'}
    for a in aliases:
        context = a['context_id']
        if context not in contexts:
            continue
        is_a2 = a['source_experiment'] == 'v8_diabetes_a2'
        if a['alias_kind'] == 'HISTORICAL_REFERENCE':
            c.add(a['historical_prediction_path'], a['historical_prediction_sha256'])
            records.append(_record(context, ('A2_' if is_a2 else 'HIST_') + a['arm'], a['historical_prediction_path'],
                                   a['historical_prediction_sha256'], a['historical_cutoff'],
                                   profile_key=a['historical_profile_key'] if context.startswith('smart_development/') else '',
                                   source=a['source_experiment'], status=a['source_status']))
        else:
            require(a['alias_kind'] == 'INHERITED_SELECTOR_CHOICE', 'unknown alias kind')
            prefix = a['v9_profile'].split('_')[0]
            require(prefix in ('EXACT', 'CLIPPED'), 'invalid inherited profile')
            if is_a2:
                orig = orig_choices[context, a['arm'], prefix]
                require(orig['v9_profile'] == a['v9_profile'] and orig['historical_alpha'] == a['historical_alpha'],
                        'A2 inherited choice differs; separate alias required')
                a2_choices.append({'context': context, 'arm': a['arm'], 'family': prefix, 'matched': True})
                continue
            src = new_lookup[context, a['v9_profile']]
            require(src['path'] == a['v9_prediction_path'] and src['sha256'] == a['v9_prediction_sha256'], 'inherited alias source drift')
            records.append({**src, 'arm': prefix + '_' + a['arm'], 'kind': 'v9_alias',
                            'source_experiment': a['source_experiment'], 'source_status': a['source_status']})
    m8 = c.json('docs/results/public_selection_v8_recovery_a1/ANALYSIS_INPUTS.json')
    frozen8 = c.json('artifacts/public_selection_analysis/v8/ANALYSIS_FREEZE.json')
    c8 = frozen8['config']
    label_meta = {}
    for block in selected - {'smart_development'}:
        ap = f'{V8}/recovery_a1/closures/{block}/ACTIVE.json'
        act = c.json(ap)
        gen = act['generation']
        f2 = c.json(gen + '/F2.json', act['F2_sha256'])
        ix = _index(c, gen + '/ARTIFACT_INDEX.json', f2['artifact_index_sha256'])
        pp = f'{V8}/recovery_a1/lanes/{block}/exports/profile_references.csv'
        _indexed(c, ix, pp)
        profiles = c.csv(pp)
        selected_profiles = [p for p in profiles if p['profile_id'].startswith('alpha_')]
        require(len(selected_profiles) == len(expected_contexts(block)) * 5, 'historical alpha grid incomplete')
        for p in selected_profiles:
            alpha = float(p['profile_id'][6:].replace('p', '.'))
            _indexed(c, ix, p['path'])
            c.add(p['path'], p['sha256'])
            records.append(_record(p['ctx'], 'HIST_' + TAGS[ALPHAS.index(alpha)], p['path'], p['sha256'], p['cutoff_repr'],
                                   source='v8_recovery_a1/' + block, status=act['status']))
        if block == 'smart_transport':
            source = m8[block]['outcome_source']
            c.add(source['path'], source['sha256'])
            gp = c8['smart_groups']
            gp = gp if isinstance(gp, str) else gp['path']
            c.add(gp, c8['source_bindings'][gp])
            label_meta[block] = {'labels': source['path'], 'target': source['target'], 'groups': gp}
        else:
            label_meta[block] = {k: m8['public'][block][k]['path'] for k in ('labels', 'cohort', 'memberships')}
            for k in label_meta[block]:
                item = m8['public'][block][k]
                c.add(item['path'], item['sha256'])
    if 'diabetes' in selected:
        a2active = c.json(A2 + '/seal/ACTIVE.json')
        ix = _index(c, a2active['generation'] + '/ARTIFACT_INDEX.json', a2active['index_sha256'])
        pp = A2 + '/exports/profile_references.csv'
        _indexed(c, ix, pp)
        grid = [p for p in c.csv(pp) if p['profile_id'].startswith('alpha_')]
        require(len(grid) == 225, 'A2 scalar grid coverage')
        for p in grid:
            _indexed(c, ix, p['path'])
            c.add(p['path'], p['sha256'])
            alpha = float(p['profile_id'][6:].replace('p', '.'))
            records.append(_record(p['ctx'], 'A2_' + TAGS[ALPHAS.index(alpha)], p['path'], p['sha256'], p['cutoff_repr'],
                                   source='v8_diabetes_a2', status=a2active.get('category', 'COMPLETE_AT_NUMERICAL_TARGET')))
    if 'smart_development' in selected:
        c6 = c.json('configs/smart_recipe_analysis_v6.json')
        f2 = c.json(V6 + '/freezes/F2.json', c6['source_F2_sha256'])
        ix = _index(c, V6 + '/ARTIFACT_INDEX.json', f2['artifact_index_sha256'], V6)
        for name in ('groups', 'splits'):
            c.add(c6[name + '_path'], c6[name + '_sha256'])
        meta = {'groups': c6['groups_path'], 'splits': c6['splits_path'], 'labels_by_context': {}}
        for context in sorted(expected_contexts('smart_development')):
            short = context.removeprefix('smart_development/')
            d = V6 + '/private/contexts/' + short
            _indexed(c, ix, d + '/evaluation_receipt.json')
            rec = c.json(d + '/evaluation_receipt.json')
            fz = c.json(d + '/scoring_freeze.json', rec['scoring_freeze_sha256'])
            c.add(d + '/eval_labels.parquet', rec['eval_labels_sha256'])
            c.add(d + '/profile_predictions.parquet', rec['profile_predictions_sha256'])
            meta['labels_by_context'][context] = d + '/eval_labels.parquet'
            for tag, pk in zip(TAGS, V6_KEYS):
                records.append(_record(context, 'HIST_' + tag, d + '/profile_predictions.parquet', rec['profile_predictions_sha256'],
                                       fz['profiles'][pk]['cutoff_repr'], profile_key=pk, source='smart_recipe_v6', status='historical'))
        label_meta['smart_development'] = meta
    seen = set()
    for item in records:
        key = item['context'], item['arm']
        require(key not in seen, 'duplicate context/arm: ' + str(key))
        seen.add(key)
    for block in selected:
        expected = config.get('blocks', {}).get(block, {}).get('arms')
        if expected is None:
            expected = config.get('blocks', {}).get(block, {}).get('expected_arms')
        if expected is not None:
            for context in expected_contexts(block):
                require({a for ctx, a in seen if ctx == context} == set(expected), 'configured arm coverage: ' + context)
    return c, contexts, records, label_meta, a2_choices


def source_inventory(config):
    return _plan(config)[0].files


def _freeze_sources(config):
    root = _root(config)
    freeze_path = _path(root, config['output_root']) / 'ANALYSIS_FREEZE.json'
    require(freeze_path.is_file(), 'analysis freeze required before opening arrays')
    freeze = json.loads(freeze_path.read_text())
    if 'config' in freeze:
        require(freeze['config'] == config, 'analysis freeze/config mismatch')
    else:
        cp = config.get('config_path', 'configs/two_component_analysis_v9.json')
        require(freeze.get('config_sha256') == sha(_path(root, cp)), 'analysis freeze/config hash mismatch')
        require(json.loads(_path(root, cp).read_text()) == config, 'in-memory configuration differs from frozen config')
    sources = freeze.get('sources', freeze.get('source_inventory'))
    require(isinstance(sources, dict) and bool(sources), 'analysis freeze missing source inventory')
    return {k: (v['sha256'] if isinstance(v, dict) else v) for k, v in sources.items()}


def align_frame(frame, keys, *, key_column='row_key'):
    require(key_column in frame, 'missing row key column')
    require(frame[key_column].notna().all(), 'missing row keys')
    actual = frame[key_column].astype(str)
    expected = np.asarray(keys, dtype=str)
    require(not actual.duplicated().any(), 'duplicate row keys')
    require(len(set(expected)) == len(expected), 'duplicate expected row keys')
    require(set(actual) == set(expected), 'row key universe mismatch')
    return frame.assign(**{key_column: actual}).set_index(key_column, drop=False).loc[expected].reset_index(drop=True)


def _labels_and_groups(block, meta, collector):
    read = lambda path, columns=None: pd.read_parquet(collector.add(path), columns=columns)
    if block == 'smart_transport':
        lab = pd.read_csv(collector.add(meta['labels']), usecols=[meta['target']])
        y = lab[meta['target']].to_numpy()
        keys = np.array([f'smart_external:{i}' for i in range(len(y))])
        g = read(meta['groups'], ['external_row', 'vector_hash'])
        require(np.array_equal(g.external_row.to_numpy(), np.arange(len(y))), 'SMART external group row order')
        groups = g.vector_hash.to_numpy()
        evaluation = {ctx: np.arange(len(y), dtype=np.int64) for ctx in expected_contexts(block)}
    elif block == 'smart_development':
        g = read(meta['groups'], ['row_index', 'group']).sort_values('row_index')
        require(g.row_index.dtype.kind in 'iu' and np.array_equal(g.row_index.to_numpy(), np.arange(len(g))), 'development group row universe')
        groups = g.group.to_numpy()
        keys = np.array([f'smart_derivation:{i}' for i in range(len(g))])
        y = np.full(len(g), -1, dtype=np.int8)
        splits = read(meta['splits'], ['repeat', 'fold', 'outer_role', 'row_index'])
        evaluation = {}
        for ctx, p in meta['labels_by_context'].items():
            cm = _cell_meta(ctx)
            labels = read(p, ['row_index', 'label'])
            require(labels.row_index.dtype.kind in 'iu' and not labels.row_index.duplicated().any(), 'development label rows')
            rows = np.sort(splits.loc[(splits['repeat'] == cm['repeat']) & (splits.fold == cm['fold']) & (splits.outer_role == 'outer_eval'), 'row_index'].to_numpy(dtype=np.int64))
            require(len(np.unique(rows)) == len(rows), 'duplicate development split rows')
            labels = align_frame(labels, rows, key_column='row_index')
            vals = labels.label.to_numpy()
            require(np.isin(vals, [0, 1]).all(), 'nonbinary development outcomes')
            require(((y[rows] == -1) | (y[rows] == vals)).all(), 'development labels disagree between contexts')
            y[rows] = vals
            evaluation[ctx] = rows
    else:
        cohort = read(meta['cohort'], ['row_key', 'group'])
        require(cohort.row_key.notna().all() and not cohort.row_key.astype(str).duplicated().any(), 'cohort keys incomplete or duplicated')
        keys = cohort.row_key.astype(str).to_numpy()
        groups = cohort.group.to_numpy()
        labels = align_frame(read(meta['labels'], ['row_key', 'y']), keys)
        y = labels.y.to_numpy()
        mem = read(meta['memberships'], ['row', 'ctx', 'role'])
        require(set(mem.ctx) == expected_contexts(block), 'membership context coverage')
        evaluation = {}
        for ctx in expected_contexts(block):
            sub = mem.loc[mem.ctx == ctx]
            require(sub.row.dtype.kind in 'iu' and np.array_equal(np.sort(sub.row.to_numpy()), np.arange(len(keys))), 'membership row universe')
            e = np.sort(sub.loc[sub.role == 'eval', 'row'].to_numpy(dtype=np.int64))
            t = np.sort(sub.loc[sub.role == 'train', 'row'].to_numpy(dtype=np.int64))
            require(len(e) and len(t) and not set(groups[e]) & set(groups[t]), 'empty evaluation or train/evaluation group overlap')
            evaluation[ctx] = e
    require(len(groups) == len(keys) == len(y) and pd.notna(groups).all(), 'group alignment/missingness')
    require(np.isin(y, [0, 1]).all(), 'nonbinary or incomplete labels')
    if block != 'smart_transport':
        for r in (2027, 2028, 2029):
            partitions = [evaluation[f'{block}/full/r{r}/f{f}'] for f in range(5)]
            require(np.array_equal(np.sort(np.concatenate(partitions)), np.arange(len(keys))), 'outer fold partition coverage')
            for f in range(5):
                for h in (0, 1):
                    require(np.array_equal(partitions[f], evaluation[f'{block}/half/r{r}/f{f}/h{h}']), 'full/half evaluation mismatch')
    return keys, y.astype(np.int8), groups, evaluation


def _prediction(record, keys, collector, cache):
    path = record['path']
    if path not in cache:
        cache[path] = pd.read_parquet(collector.add(path, record['sha256']))
    frame = cache[path]
    if record['profile_key'] and 'profile_key' in frame:
        frame = frame.loc[frame.profile_key == record['profile_key']]
    if 'row_key' not in frame:
        if 'row_index' in frame:
            require(frame.row_index.dtype.kind in 'iu', 'historical derivation row type')
            frame = frame.assign(row_key=[f'smart_derivation:{i}' for i in frame.row_index])
        elif 'external_row' in frame:
            require(frame.external_row.dtype.kind in 'iu', 'historical external row type')
            frame = frame.assign(row_key=[f'smart_external:{i}' for i in frame.external_row])
    frame = align_frame(frame, keys)
    column = 'probability' if record['kind'].startswith('v9') else 'calibrated'
    p = frame[column].to_numpy(dtype=np.float64)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'invalid calibrated probabilities')
    require(frame.policy_positive.dtype == bool, 'policy column must be Boolean')
    decisions = frame.policy_positive.to_numpy()
    require(np.isfinite(record['cutoff']), 'nonfinite cutoff')
    require(np.array_equal(decisions, p >= record['cutoff']), 'saved policy disagrees with frozen cutoff')
    eta = frame.logit.to_numpy(dtype=np.float64) if record['kind'].startswith('v9') else None
    if eta is not None:
        require(np.isfinite(eta).all(), 'invalid v9 logits')
    return p, decisions, eta


def load_block(block, config, out_dir=None):
    frozen = _freeze_sources(config)
    collector, contexts, records, metadata, a2audit = _plan(config, [block], frozen)
    keys, y, groups, evaluation = _labels_and_groups(block, metadata[block], collector)
    cells, cache = [], {}
    extras = {'logits': {}, 'provenance': {}, 'a2_inherited_choice_audit': a2audit}
    for ref in records:
        rows = evaluation[ref['context']]
        p, decisions, eta = _prediction(ref, keys[rows], collector, cache)
        cell = {**_cell_meta(ref['context']), 'arm': ref['arm'], 'rows': rows,
                'y': y[rows], 'raw': p, 'calibrated': p, 'decisions': decisions}
        cells.append(cell)
        key = ref['context'], ref['arm']
        if ref['kind'] == 'v9':
            extras['logits'][key] = eta
        extras['provenance'][key] = {k: ref[k] for k in ('path', 'sha256', 'cutoff', 'source_experiment', 'source_status', 'kind', 'profile_key')}
    inventory = {'block': block, 'rows': len(keys), 'events': int(y.sum()), 'groups': len(np.unique(groups)),
                 'contexts': len(contexts), 'arm_cells': len(cells), 'arms': sorted({c['arm'] for c in cells}),
                 'unique_prediction_files': len(cache), 'a2_inherited_choices_match': all(a['matched'] for a in a2audit),
                 'a2_inherited_choice_checks': len(a2audit), 'new_profiles': len(extras['logits'])}
    return cells, groups, inventory, extras
