




from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REPEATS = (2027, 2028, 2029)
SMART_ARMS = ('RAW_BCE_MIN', 'LEGACY_CAL_MIN', 'LEGACY_CAL_ABS1SE', 'LEGACY_CAL_PAIRED',
              'NEST_CAL_MIN', 'NEST_CAL_PAIRED', 'GLOBAL', 'ADD_F', 'HGB4_F')
PUBLIC_ARMS = SMART_ARMS[:-2] + ('ADD_FIXED', 'HGB4', 'HGB4_BCE')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def path(config, value):
    root = Path(config.get('repo_root', REPO)).resolve()
    p = Path(value)
    p = p.resolve() if p.is_absolute() else (root / p).resolve()
    require(p.is_relative_to(root), 'source path escapes repository')
    return p


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def row_digest(keys):
    return hashlib.sha256(canonical({'str': list(map(str, keys))})).hexdigest()


def float_digest(a):
    a = np.ascontiguousarray(np.asarray(a, dtype='<f8')).copy()
    a[np.isnan(a)] = np.float64('nan')
    a = np.where(a == 0.0, 0.0, a)
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def contexts(lane):
    if lane == 'smart_transport':
        return [f'{lane}/full/r{r}' for r in REPEATS]
    return [f'{lane}/{family}/r{r}/f{f}' + (f'/h{h}' if family == 'half' else '')
            for r in REPEATS for f in range(5) for family in ('full', 'half')
            for h in ([None] if family == 'full' else [0, 1])]


def references(config, lane):
    frame = pd.read_csv(path(config, config['lanes'][lane]['references']),
                        keep_default_na=False, dtype=str)
    expected = {(c, a) for c in contexts(lane)
                for a in (SMART_ARMS if lane == 'smart_transport' else PUBLIC_ARMS)}
    required = {'dataset_id', 'context_id', 'arm', 'status', 'prediction_path',
                'prediction_sha256', 'cutoff', 'row_order_digest', 'raw_digest', 'calibrated_digest'}
    require(required.issubset(frame.columns), 'arm reference schema')
    keys = list(zip(frame.context_id, frame.arm))
    require(len(keys) == len(set(keys)) and set(keys) == expected, 'complete unique arm/context registry')
    require(frame.dataset_id.eq(lane).all() and frame.status.eq('complete').all(), 'arm reference status/lane')
    require(all(np.isfinite(float(x)) for x in frame.cutoff), 'nonfinite cutoff')
    return frame.to_dict('records')


def _metadata_binding(config, item, checked):
    p = path(config, item['path'])
    require(p.is_file(), 'missing source ' + str(p))
    actual = sha(p)
    require(actual == item['sha256'], 'source hash mismatch ' + str(p))
    if 'bytes' in item:
        require(p.stat().st_size == item['bytes'], 'source byte size mismatch ' + str(p))
    checked[str(p)] = actual
    return p


def authenticate(config):






    checked = {}
    for name, digest in config['source_bindings'].items():
        _metadata_binding(config, {'path': name, 'sha256': digest}, checked)
    manifest = read(path(config, config['input_manifest']))
    lane_receipts = {}
    for lane, info in config['lanes'].items():
        active_p = path(config, info['active'])
        active = read(active_p)
        f2_p = path(config, info.get('f2', info.get('F2')))
        index_p = path(config, info['index'])
        require(path(config, active['generation']) == f2_p.parent == index_p.parent, 'active generation mismatch')
        require(active['lane'] == lane and sha(f2_p) == active['F2_sha256'], 'ACTIVE/F2 binding')
        f2 = read(f2_p)
        require(active['status'] == f2['status'], 'ACTIVE/F2 status disagreement')
        if 'checker' in info:
            require(sha(path(config, info['checker'])) == f2['check_receipt_sha256'], 'F2/checker receipt binding')
        completion_p = f2_p.parent / 'completion.json'
        post_p = f2_p.parent / 'post_publication_verification.json'
        if completion_p.exists():
            require(read(completion_p)['F2_sha256'] == sha(f2_p), 'completion/F2 binding')
        if post_p.exists():
            post = read(post_p)
            require(post['pass'] and not post['mismatches'] and all(post['chain'].values()), 'source closure check failed')
            require(active['verification_sha256'] == sha(post_p), 'ACTIVE/verification binding')
        require(f2['lane'] == lane and sha(index_p) == f2['artifact_index_sha256'], 'F2/index binding')
        require(f2['matrix_complete'] and f2['integrity_pass'], 'incomplete or invalid source matrix')
        if lane == 'diabetes':
            require(f2['status'] == 'PARTIAL_VERIFIED_FOR_CODEX' and not f2['sigmoid_gradient_gate_pass'],
                    'Diabetes numerical-failure disposition changed')
        else:
            require(f2['status'] == 'EXECUTION_READY_FOR_CODEX' and f2['sigmoid_gradient_gate_pass'],
                    'source not analysis-ready')
        index = read(index_p)
        entries = index['artifacts']
        require(index['n'] == len(entries), 'index cardinality')
        names = [str(path(config, e['path'])) for e in entries]
        require(len(set(names)) == len(names), 'duplicate index path')
        indexed = dict(zip(names, entries))
        require(str(index_p) not in indexed and str(f2_p) not in indexed, 'self-indexing source closure')
        for p in (active_p, f2_p, index_p):
            checked[str(p)] = sha(p)
        refs_p = path(config, info['references'])
        require(str(refs_p) in indexed, 'references absent from index')
        _metadata_binding(config, indexed[str(refs_p)], checked)
        refs = references(config, lane)
        for ref in refs:
            pp = path(config, ref['prediction_path'])
            if str(pp) in indexed:
                require(indexed[str(pp)]['sha256'] == ref['prediction_sha256'], 'prediction/index hash disagreement')
            else:
                require(lane == 'smart_transport' and ref['arm'] in ('ADD_F', 'HGB4_F'),
                        'new prediction absent from source index')
                repeat = int(ref['context_id'].split('/r')[1])
                expected = f'artifacts/smart_validation/v4/external/private/predictions/{ref["arm"]}__r{repeat}.parquet'
                require(pp == path(config, expected), 'foreign historical control path')
            if str(pp) not in checked:
                _metadata_binding(config, {'path': ref['prediction_path'], 'sha256': ref['prediction_sha256']}, checked)
            require(checked[str(pp)] == ref['prediction_sha256'], 'inconsistent duplicate prediction hash')
        if lane != 'smart_transport':
            for name in ('labels', 'cohort', 'memberships'):
                item = manifest['public'][lane][name]
                require(str(path(config, item['path'])) in indexed, name + ' absent from source index')
                require(indexed[str(path(config, item['path']))]['sha256'] == item['sha256'], name + '/index hash')
                _metadata_binding(config, item, checked)
        else:
            _metadata_binding(config, manifest['smart_transport']['outcome_source'], checked)
            group_item = config['smart_groups']
            if isinstance(group_item, str):
                require(group_item in config['source_bindings'], 'SMART groups not hash bound')
                group_item = {'path': group_item, 'sha256': config['source_bindings'][group_item]}
            _metadata_binding(config, group_item, checked)
        lane_receipts[lane] = {'arm_cells': len(refs), 'unique_prediction_files': len({r['prediction_path'] for r in refs}),
                               'index_entries_registered': len(entries), 'source_status': f2['status'],
                               'F2_sha256': sha(f2_p), 'index_sha256': sha(index_p)}
    return {'status': 'PASS', 'outcome_values_read': False, 'prediction_values_read': False,
            'scope': 'all analysis-consumed source files; full model-payload re-verification not repeated',
            'lanes': lane_receipts, 'checked_file_count': len(checked),
            'bound_source_files': [{'path': p, 'sha256': digest} for p, digest in sorted(checked.items())]}


def _opening_guard(config, lane):
    receipt = read(path(config, config['outcome_opening_receipt']))
    require(receipt.get('evaluation_authorized') is True, 'evaluation opening not authorized')
    require(lane in receipt['lanes'], 'lane not authorized in opening receipt')
    require(receipt['config_sha256'] == sha(path(config, config['config_path'])), 'opening/config mismatch')
    require(bool(receipt.get('analysis_freeze_sha256')), 'missing analysis freeze binding')


def _keys(frame, name):
    require('row_key' in frame and frame.row_key.notna().all(), name + ' keys missing')
    keys = frame.row_key.astype(str).to_numpy()
    require(len(np.unique(keys)) == len(keys), name + ' duplicate row keys')
    return keys


def _binary(y, name):
    y = np.asarray(y)
    require(y.ndim == 1 and np.isin(y, [0, 1]).all(), name + ' nonbinary labels')
    return y.astype(np.int8)


def _predictions(config, ref, keys):
    p = path(config, ref['prediction_path'])
    require(sha(p) == ref['prediction_sha256'], 'prediction drift after freeze')
    frame = pd.read_parquet(p)
    if 'row_key' not in frame and ref['dataset_id'] == 'smart_transport':
        require('external_row' in frame and np.array_equal(frame.external_row.to_numpy(), np.arange(len(keys))),
                'historical control row order')
        frame['row_key'] = [f'smart_external:{i}' for i in frame.external_row]
        if 'arm' in frame:
            require(frame.arm.eq(ref['arm']).all(), 'historical arm mismatch')
        if 'repeat' in frame:
            require(frame['repeat'].eq(int(ref['context_id'].split('/r')[1])).all(), 'historical repeat mismatch')
    actual_keys = _keys(frame, 'prediction')
    require(np.array_equal(actual_keys, keys), 'prediction row identity/order mismatch')
    require(row_digest(actual_keys) == ref['row_order_digest'], 'row order digest mismatch')
    arrays = {}
    for name in ('raw', 'calibrated'):
        require(name in frame, 'prediction schema missing ' + name)
        arr = frame[name].to_numpy(dtype=np.float64)
        require(arr.shape == keys.shape and np.isfinite(arr).all() and ((arr >= 0) & (arr <= 1)).all(),
                'invalid probability ' + name)
        require(float_digest(arr) == ref[name + '_digest'], name + ' content digest mismatch')
        arrays[name] = arr
    require('policy_positive' in frame and frame.policy_positive.dtype == bool, 'policy must be Boolean')
    decisions = frame.policy_positive.to_numpy()
    require(np.array_equal(decisions, arrays['calibrated'] >= float(ref['cutoff'])), 'frozen cutoff decision mismatch')
    return arrays['raw'], arrays['calibrated'], decisions


def load_lane(config, lane):

    _opening_guard(config, lane)
    for bound in (config['input_manifest'], config['lanes'][lane]['references']):
        require(bound in config['source_bindings'] and sha(path(config, bound)) == config['source_bindings'][bound],
                'analysis metadata drift after freeze')
    info = config['lanes'][lane]
    manifest = read(path(config, config['input_manifest']))
    refs = references(config, lane)
    if lane == 'smart_transport':
        source = manifest['smart_transport']['outcome_source']
        require(sha(path(config, source['path'])) == source['sha256'], 'SMART outcome source drift')
        labels = pd.read_csv(path(config, source['path']), usecols=[source['target']])
        y = _binary(labels[source['target']], 'SMART')
        keys = np.asarray([f'smart_external:{i}' for i in range(len(y))])
        gp = config['smart_groups']; gp = gp if isinstance(gp, str) else gp['path']
        require(gp in config['source_bindings'] and sha(path(config, gp)) == config['source_bindings'][gp], 'SMART group drift')
        flags = pd.read_parquet(path(config, gp), columns=['external_row', 'vector_hash'])
        require(np.array_equal(flags.external_row.to_numpy(), np.arange(len(y))), 'SMART group row order')
        groups = flags.vector_hash.to_numpy()
        eval_rows = {ctx: np.arange(len(y), dtype=np.int64) for ctx in contexts(lane)}
        unit = 'released records; exact-original-vector clusters, not verified patients'
    else:
        inputs = manifest['public'][lane]
        for key in ('labels', 'cohort', 'memberships'):
            require(sha(path(config, inputs[key]['path'])) == inputs[key]['sha256'], key + ' drift after freeze')
        cohort = pd.read_parquet(path(config, inputs['cohort']['path']), columns=['row_key', 'group'])
        keys = _keys(cohort, 'cohort')
        labels = pd.read_parquet(path(config, inputs['labels']['path']), columns=['row_key', 'y'])
        label_keys = _keys(labels, 'labels')
        require(set(label_keys) == set(keys), 'label/cohort row universe mismatch')
        y = _binary(labels.assign(row_key=label_keys).set_index('row_key').loc[keys, 'y'].to_numpy(), lane)
        groups = cohort.group.to_numpy()
        mem = pd.read_parquet(path(config, inputs['memberships']['path']), columns=['row', 'ctx', 'role'])
        require(set(mem.ctx) == set(contexts(lane)), 'membership context registry')
        eval_rows = {}
        for ctx in contexts(lane):
            sub = mem[mem.ctx == ctx]
            require(sub.row.dtype.kind in 'iu' and len(sub) == len(keys), 'membership rows/type/count')
            require(np.array_equal(np.sort(sub.row.to_numpy()), np.arange(len(keys))), 'membership row universe')
            E = np.sort(sub.loc[sub.role == 'eval', 'row'].to_numpy(dtype=np.int64))
            T = np.sort(sub.loc[sub.role == 'train', 'row'].to_numpy(dtype=np.int64))
            require(len(E) and len(T) and not set(groups[E]) & set(groups[T]), 'empty context/group overlap')
            eval_rows[ctx] = E
        for repeat in REPEATS:
            full = [eval_rows[f'{lane}/full/r{repeat}/f{fold}'] for fold in range(5)]
            require(np.array_equal(np.sort(np.concatenate(full)), np.arange(len(keys))), 'outer eval partition coverage')
            for fold in range(5):
                for half in (0, 1):
                    require(np.array_equal(full[fold], eval_rows[f'{lane}/half/r{repeat}/f{fold}/h{half}']),
                            'full/half eval membership differs')
        unit = ('one eligibility-selected encounter per patient (numeric-ID rule, not chronological)' if lane == 'diabetes'
                else 'released records; exact-original-vector clusters, not verified patients')
    require(len(groups) == len(keys) and pd.notna(groups).all(), 'group alignment/missingness')
    cells, cache = [], {}
    for ref in refs:
        ctx = ref['context_id']; fields = ctx.split('/')
        family, repeat = fields[1], int(fields[2][1:])
        fold = 0 if lane == 'smart_transport' else int(fields[3][1:])
        half = int(fields[4][1:]) if family == 'half' else None
        rows = eval_rows[ctx]
        k = ref['prediction_path'], ref['prediction_sha256']
        if k not in cache:
            cache[k] = _predictions(config, ref, keys[rows])
        else:
            require(np.array_equal(cache[k][2], cache[k][1] >= float(ref['cutoff'])), 'alias cutoff mismatch')
            require(float_digest(cache[k][0]) == ref['raw_digest'] and float_digest(cache[k][1]) == ref['calibrated_digest']
                    and row_digest(keys[rows]) == ref['row_order_digest'], 'alias identity mismatch')
        raw, cal, decisions = cache[k]
        cells.append({'context': ctx, 'family': family, 'repeat': repeat, 'fold': fold, 'half': half,
                      'arm': ref['arm'], 'rows': rows, 'y': y[rows], 'raw': raw, 'calibrated': cal,
                      'decisions': decisions})
    inventory = {'dataset': lane, 'rows': len(keys), 'events': int(y.sum()), 'groups': len(np.unique(groups)),
                 'arm_cells': len(cells), 'contexts': len(eval_rows), 'unique_prediction_files': len(cache),
                 'unit': unit, 'evidence_status': info.get('evidence_status', 'unspecified')}
    return cells, groups, inventory
