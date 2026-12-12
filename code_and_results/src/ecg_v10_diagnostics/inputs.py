from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BLOCKS = ('smart_transport', 'ctg', 'arrhythmia', 'diabetes', 'smart_development')
TRAIN_COLUMNS = ('row_key', 'row', 'cal_fold', 'z_base', 'I_raw', 'label')


def require(ok, message):
    if not ok:
        raise ValueError(message)


class AccessViolation(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_config(path):
    p = Path(path)
    p = p if p.is_absolute() else (REPO / p)
    p = p.resolve()
    cfg = json.loads(p.read_text())
    cfg.setdefault('repo_root', str(REPO))
    return p, cfg


def root(cfg):
    return Path(cfg.get('repo_root', REPO)).resolve()


def rel(cfg, path):
    r = root(cfg)
    p = Path(path)
    p = (r / p).resolve() if not p.is_absolute() else p.resolve()
    require(p.is_relative_to(r), 'path escapes repository')
    return p.relative_to(r).as_posix()


def guard(cfg, path):
    name = rel(cfg, path)
    for prefix in cfg.get('forbidden_prefixes', []):
        if name == prefix or name.startswith(prefix.rstrip('/') + '/'):
            raise AccessViolation('diagnostic lane refuses access to ' + name)
    return root(cfg) / name


def read_bytes(cfg, path, expected=None, counter=None):
    p = guard(cfg, path)
    data = p.read_bytes()
    digest = sha_bytes(data)
    if expected is not None:
        require(digest == expected, 'source hash mismatch: ' + rel(cfg, path))
    if counter is not None:
        counter[rel(cfg, path)] = digest
    return data, digest


def read_json(cfg, path, expected=None, counter=None):
    return json.loads(read_bytes(cfg, path, expected, counter)[0])


def hash_file(cfg, path, expected=None, counter=None):
    p = guard(cfg, path)
    digest = sha(p)
    if expected is not None:
        require(digest == expected, 'source hash mismatch: ' + rel(cfg, path))
    if counter is not None:
        counter[rel(cfg, path)] = digest
    return digest


def parquet_meta(cfg, path):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(guard(cfg, path))
    return {'columns': list(f.schema_arrow.names),
            'types': [str(t) for t in f.schema_arrow.types], 'rows': int(f.metadata.num_rows)}


def analysis_config(cfg, counter=None):
    src = cfg['sources']['analysis_config']
    return read_json(cfg, src['path'], src['sha256'], counter)


def authenticate_bindings(cfg, counter):
    for name, item in cfg['sources'].items():
        hash_file(cfg, item['path'], item['sha256'], counter)


def registry(cfg, counter=None):
    src = cfg['sources']['context_registry']
    data, _ = read_bytes(cfg, src['path'], src['sha256'], counter)
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    ids = [r['context_id'] for r in rows]
    require(len(rows) == cfg['expected_contexts'] and len(set(ids)) == len(ids), 'registry cardinality')
    for block, bc in cfg['blocks'].items():
        require(sum(r['block'] == block for r in rows) == bc['contexts'], 'registry block coverage: ' + block)
    return rows


def v9_index(cfg, counter=None):
    active_src = cfg['sources']['v9_active']
    active = read_json(cfg, active_src['path'], active_src['sha256'], counter)
    inputs = cfg['sources']['analysis_inputs']
    require(active['analysis_inputs_sha256'] == inputs['sha256'], 'v9 ACTIVE/analysis-input linkage')
    manifest = read_json(cfg, inputs['path'], inputs['sha256'], counter)
    require(manifest['package']['generation'] == active['generation'], 'v9 generation mismatch')
    index = read_json(cfg, active['generation'] + '/ARTIFACT_INDEX.json', active['index_sha256'], counter)
    require(len(index['artifacts']) == index['n'], 'v9 index count')
    base = cfg['v9_root']
    out = {}
    for row in index['artifacts']:
        name = base + '/' + row['path']
        require(name not in out, 'duplicate v9 index path')
        out[name] = row['sha256']
    return out, active['generation']


def indexed(index, path, digest):
    require(path in index, 'source absent from authenticated v9 index: ' + path)
    require(index[path] == digest, 'v9 index hash mismatch: ' + path)


def context_sources(cfg, rows, index, counter, schema=True):
    out = []
    for r in rows:
        ctx = r['context_id']
        tp, ts = r['train_inputs_path'], r['train_inputs_sha256']
        indexed(index, tp, ts)
        hash_file(cfg, tp, ts, counter)
        slug = ctx.replace('/', '__')
        receipt_path = f"{cfg['v9_root']}/private/contexts/{slug}/export_receipt.json"
        require(receipt_path in index, 'export receipt not indexed: ' + ctx)
        receipt = read_json(cfg, receipt_path, index[receipt_path], counter)
        require(receipt['context_id'] == ctx, 'export receipt context mismatch')
        comp = receipt['components']
        if r['block'] == 'smart_development':
            ep, es = comp['cache_path'], comp['cache_sha256']
            require(ep == r['eval_cache_path'] and es == r['eval_cache_sha256'], 'SMART development cache binding')
            key_kind = 'row_index'
        else:
            ep, es = comp['components_path'], comp['components_sha256']
            indexed(index, ep, es)
            completion_path = f"{cfg['v9_root']}/private/contexts/{slug}/scoring/completion.json"
            completion = read_json(cfg, completion_path, index[completion_path], counter)
            rp = f"{cfg['v9_root']}/private/contexts/{slug}/scoring/{completion['attempt']}/receipt.json"
            require(rp in index and index[rp] == completion['receipt_sha256'], 'scoring receipt binding')
            accepted = read_json(cfg, rp, completion['receipt_sha256'], counter)
            require(accepted['components_path'] == ep and accepted['components_sha256'] == es, 'accepted attempt components')
            key_kind = 'row_key'
        hash_file(cfg, ep, es, counter)
        item = {'context_id': ctx, 'block': r['block'], 'lane': r['lane'], 'repeat': r['repeat'],
                'fold': r['fold'], 'half': r['half'], 'n_train': r['n_train'], 'n_eval': r['n_eval'],
                'train_path': tp, 'train_sha256': ts, 'eval_path': ep, 'eval_sha256': es, 'eval_key': key_kind}
        if schema:
            tm, em = parquet_meta(cfg, tp), parquet_meta(cfg, ep)
            require(tuple(tm['columns']) == TRAIN_COLUMNS, 'training panel schema: ' + ctx)
            require(tm['rows'] == r['n_train'], 'training panel row count: ' + ctx)
            require(em['columns'][:1] == [key_kind] and {'z_base', 'I_raw'} <= set(em['columns']), 'evaluation component schema: ' + ctx)
            require(em['rows'] == r['n_eval'], 'evaluation component row count: ' + ctx)
            item.update(train_schema=tm, eval_schema=em)
        out.append(item)
    return out


def v9_analysis_inventory(cfg, counter):
    from ecg_two_component_analysis_v9 import inputs as v9i
    acfg = analysis_config(cfg)
    frozen = v9i._freeze_sources(acfg)
    files = v9i.source_inventory(acfg)
    for name, digest in files.items():
        guard(cfg, name)
        require(frozen.get(name) == digest, 'v9 analysis source changed since its freeze: ' + name)
        counter[name] = digest
    return files


def intake(cfg):
    counter = {}
    authenticate_bindings(cfg, counter)
    v9files = v9_analysis_inventory(cfg, counter)
    rows = registry(cfg, counter)
    index, generation = v9_index(cfg, counter)
    sources = context_sources(cfg, rows, index, counter)
    return {'authenticated_files': len(counter), 'inventory': dict(sorted(counter.items())),
            'v9_analysis_files': len(v9files), 'contexts': len(sources),
            'contexts_by_block': {b: sum(s['block'] == b for s in sources) for b in BLOCKS},
            'training_panels': len(sources), 'evaluation_component_files': len(sources),
            'v9_generation': generation, 'outcome_payloads_opened': 0, 'load_block_called': False,
            'context_sources': sources}


def _frame(cfg, path, expected, counter):
    data, _ = read_bytes(cfg, path, expected, counter)
    return pd.read_parquet(io.BytesIO(data))


def align(frame, keys, column):
    require(frame[column].notna().all(), 'missing keys')
    actual = frame[column].astype(str)
    require(not actual.duplicated().any(), 'duplicate keys')
    expected = np.asarray(keys).astype(str)
    require(len(set(expected)) == len(expected), 'duplicate expected keys')
    require(set(actual) == set(expected), 'key universe mismatch')
    return frame.assign(**{column: actual}).set_index(column, drop=False).loc[expected].reset_index(drop=True)


def load_training(cfg, source, counter):
    t = _frame(cfg, source['train_path'], source['train_sha256'], counter)
    require(tuple(t.columns) == TRAIN_COLUMNS, 'training schema')
    require(len(t) == source['n_train'] and not t.row_key.astype(str).duplicated().any(), 'training rows')
    require(np.isin(t.label, [0, 1]).all(), 'training labels must be binary')
    z, I = t.z_base.to_numpy(np.float64), t.I_raw.to_numpy(np.float64)
    require(np.isfinite(z).all() and np.isfinite(I).all(), 'nonfinite training components')
    return {'z': z, 'I': I, 'y': t.label.to_numpy().astype(np.int8)}


def load_evaluation_components(cfg, source, keys, counter):
    e = _frame(cfg, source['eval_path'], source['eval_sha256'], counter)
    if source['eval_key'] == 'row_index':
        require(e.row_index.dtype.kind in 'iu', 'row index type')
        e = e.assign(row_key=[f'smart_derivation:{int(i)}' for i in e.row_index])
    require(len(e) == source['n_eval'], 'evaluation component count')
    e = align(e, keys, 'row_key')
    z, I = e.z_base.to_numpy(np.float64), e.I_raw.to_numpy(np.float64)
    require(np.isfinite(z).all() and np.isfinite(I).all(), 'nonfinite evaluation components')
    return {'z': z, 'I': I}


def load_block_pairs(cfg, block, counter, opened):
    from ecg_two_component_analysis_v9 import inputs as v9i
    acfg = analysis_config(cfg)
    frozen = v9i._freeze_sources(acfg)
    collector, contexts, records, meta, a2 = v9i._plan(acfg, [block], frozen)
    for name in collector.files:
        guard(cfg, name)
    keys, y, groups, evaluation = v9i._labels_and_groups(block, meta[block], collector)
    candidate = cfg['candidate']
    reference = cfg['blocks'][block]['reference']
    chosen = {}
    for rec in records:
        if rec['arm'] in (candidate, reference):
            k = rec['context'], rec['arm']
            require(k not in chosen, 'duplicate arm record')
            chosen[k] = rec
    cache = {}
    pairs = []
    for ctx in sorted(v9i.expected_contexts(block)):
        require((ctx, candidate) in chosen and (ctx, reference) in chosen, 'missing comparison arm: ' + ctx)
        rows = evaluation[ctx]
        k = keys[rows]
        pc = v9i._prediction(chosen[ctx, candidate], k, collector, cache)[0]
        pr = v9i._prediction(chosen[ctx, reference], k, collector, cache)[0]
        m = v9i._cell_meta(ctx)
        pairs.append({'block': block, 'context': ctx, 'family': m['family'], 'repeat': m['repeat'],
                      'fold': m['fold'], 'half': m['half'], 'keys': np.asarray(k).astype(str), 'y': y[rows],
                      'p_candidate': pc, 'p_reference': pr,
                      'candidate_source': {x: chosen[ctx, candidate][x] for x in ('path', 'sha256', 'kind')},
                      'reference_source': {x: chosen[ctx, reference][x] for x in ('path', 'sha256', 'kind', 'source_experiment')}})
    for name in collector.files:
        counter[name] = collector.files[name]
    label_files = [v for kk, v in meta[block].items() if kk != 'labels_by_context' and isinstance(v, str)]
    label_files += list(meta[block].get('labels_by_context', {}).values())
    for p in label_files + list(cache):
        opened.add(p)
    return pairs, {'groups': int(len(np.unique(groups))), 'rows': int(len(keys)),
                   'prediction_files_opened': len(cache), 'a2_checks': len(a2)}
