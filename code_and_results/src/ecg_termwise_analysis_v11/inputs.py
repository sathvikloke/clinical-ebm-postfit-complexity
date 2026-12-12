from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_regularized_head_analysis_v10 import inputs as ridge
from ecg_two_component_analysis_v9 import inputs as old

REPO = old.REPO
ARM = 'TERMWISE_NNL1_LOCAL'
require = old.require
sha = old.sha


def historical_config(config):
    return ridge.historical_config(config)


def keys_digest(keys):
    value = json.dumps([str(k) for k in keys], sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(value.encode()).hexdigest()


def _historical_sources(config, collector):
    hist = collector.json(config['historical_config'])
    require(old._root(hist) == old._root(config), 'historical repository root mismatch')
    freeze = collector.json(str(Path(hist['output_root']) / 'ANALYSIS_FREEZE.json'))
    require(freeze['config'] == hist, 'historical analysis freeze/config mismatch')
    for path, digest in freeze['sources'].items():
        collector.add(path, digest['sha256'] if isinstance(digest, dict) else digest)
    for block in config['blocks']:
        for name in ('draw_keys.json', 'draws.npz'):
            collector.add(str(Path(hist['output_root']) / block / 'private' / name))
        collector.add(str(Path(hist['output_root']) / block / 'execution_receipt.json'))
    return hist


def _sealed_index(collector, path, expected, base):
    index = collector.json(path, expected)
    entries = index['artifacts']
    require(len(entries) == index.get('n', len(entries)), 'sealed index count mismatch')
    result = {}
    for entry in entries:
        repo_relative = entry.get('repo_relative', False)
        require(isinstance(repo_relative, bool), 'invalid repo_relative index flag')
        name = Path(entry['path'])
        require(not name.is_absolute() and '..' not in name.parts, 'invalid indexed relative path')
        full = name if repo_relative else Path(base) / name
        canonical = old._path(collector.root, full).relative_to(collector.root).as_posix()
        require(canonical not in result, 'duplicate indexed source path')
        result[canonical] = entry['sha256']
    return result


def _references(config, collector):
    manifest = collector.json(config['input_manifest'])
    require(manifest['status'] == 'COMPLETE_READY_FOR_CODEX', 'termwise package incomplete')
    require(manifest['arm'] == config.get('new_arm', ARM) == ARM, 'termwise arm mismatch')
    coverage = manifest['coverage']
    require(coverage['expected'] == coverage['combined_exports'] == 183 and coverage['missing'] == [],
            'combined export coverage mismatch')
    for path, digest in manifest['comparator_dependencies']['files_sha256'].items():
        collector.add(path, digest)
    original = manifest['generations']['original']
    collector.add(original['tracked_inputs'], original['tracked_inputs_sha256'])
    indices, admitted = {}, {}
    for key, suffix in (('original', ''), ('amendment', '_R1')):
        generation = manifest['generations'][key]
        gen = Path(generation['generation'])
        root = gen.parent.parent
        active = collector.json(str(root / 'seal/ACTIVE.json'))
        require(active['generation'] == str(gen), 'termwise active generation mismatch')
        for field in ('artifact_index_sha256', 'completion_sha256', f'F2{suffix}_sha256'):
            require(active[field] == generation[field], 'termwise active digest mismatch')
        idx = _sealed_index(collector, str(gen / 'ARTIFACT_INDEX.json'), generation['artifact_index_sha256'], base=str(root))
        completion = collector.json(str(gen / 'COMPLETION.json'), generation['completion_sha256'])
        require(completion['generation'] == str(gen) and completion['artifact_index_sha256'] == generation['artifact_index_sha256'],
                'completion linkage mismatch')
        f2 = collector.json(str(gen / f'F2{suffix}.json'), generation[f'F2{suffix}_sha256'])
        require(f2['artifact_index_sha256'] == generation['artifact_index_sha256'], 'F2 index linkage mismatch')
        for step in ('F0', 'F1'):
            expected = generation[f'{step}{suffix}_sha256']
            require(f2[f'{step}{suffix}_sha256'] == expected, 'F2 freeze linkage mismatch')
            content = collector.json(str(root / 'freeze' / f'{step}{suffix}.json'), expected)
            if step == 'F1':
                admitted[key] = content['admitted']
        indices[key] = idx
    require(len(admitted['original']) == 174 and len(admitted['amendment']) == 9,
            'admitted generation coverage mismatch')
    require(not set(admitted['original']) & set(admitted['amendment']), 'overlapping admitted contexts')
    spec = manifest['prediction_references']
    require(config['prediction_references'] == spec['tracked'], 'combined reference path mismatch')
    refs = collector.csv(spec['tracked'], spec['sha256'])
    expected = set().union(*(old.expected_contexts(block) for block in old.BLOCKS))
    require(len(refs) == len(expected) and {r['context_id'] for r in refs} == expected,
            'combined reference context coverage mismatch')
    for ref in refs:
        ctx = ref['context_id']
        require(ref['arm'] == ARM and ref['status'] == 'EXPORTED' and ref['missing_dependency_reason'] == '',
                'invalid combined reference status')
        meta = old._cell_meta(ctx)
        require(ref['block'] == ctx.split('/')[0] and ref['family'] == meta['family'] and int(ref['repeat']) == meta['repeat'],
                'combined reference context metadata mismatch')
        require((ref['fold'] == '' and ref['block'] == 'smart_transport') or int(ref['fold']) == meta['fold'],
                'combined reference fold mismatch')
        require((ref['half'] == '' and meta['half'] is None) or int(ref['half']) == meta['half'],
                'combined reference half mismatch')
        key = {'v11/gen_0001': 'original', 'v11_r1/gen_0001': 'amendment'}.get(ref['source_generation'])
        require(key is not None and ctx in admitted[key], 'reference generation/admission mismatch')
        entry = admitted[key][ctx]
        require(int(ref['selected_k']) == entry['selected_k'] and 0 <= entry['selected_k'] <= 32,
                'selected penalty mismatch')
        require(ref['final_kind'] == entry['final_kind'], 'final fit kind mismatch')
        for field in ('head_path', 'head_sha256'):
            require(ref[field] == entry[field], 'selected head mismatch')
        require(ref['f1_sha256'] == original['F1_sha256'], 'original F1 reference mismatch')
        if key == 'amendment':
            require(ref['amendment_f1_r1_sha256'] == manifest['generations']['amendment']['F1_R1_sha256'],
                    'amendment F1 reference mismatch')
        else:
            require(ref['amendment_f1_r1_sha256'] == '', 'unexpected amendment linkage')
        for prefix, index_key in (('prediction', key), ('head', 'original')):
            path, digest = ref[prefix + '_path'], ref[prefix + '_sha256']
            require(indices[index_key].get(path) == digest, 'consumed source absent from sealed index: ' + path)
            collector.add(path, digest)
        context_dir = Path('artifacts/termwise_comparison/v11/private/contexts') / ctx.replace('/', '__')
        selection_path = str(context_dir / 'selection.json')
        entry_for_selection = entry.get('original_f1_entry', entry)
        collector.add(selection_path, entry_for_selection['selection_sha256'])
        sidecar_path = str(Path(ref['prediction_path']).parent / 'sidecar.json')
        require(sidecar_path in indices[key], 'missing sealed export sidecar')
        sidecar = collector.json(sidecar_path, indices[key][sidecar_path])
        for field in ('context_id', 'arm', 'prediction_path', 'prediction_sha256', 'head_path', 'head_sha256',
                      'parent_model_sha256', 'ordered_row_keys_digest', 'final_kind'):
            require(sidecar[field] == ref[field], 'export sidecar mismatch: ' + field)
        require(sidecar['selected_k'] == int(ref['selected_k']) and sidecar['rows'] == int(ref['rows']),
                'sidecar selected penalty/row count mismatch')
        require(sidecar['parent_schema_digest'] == ref['schema_digest'], 'term dictionary digest mismatch')
        require(sidecar['evaluation_labels_read'] is False, 'export records evaluation label access')
        f1key = 'f1_sha256' if key == 'original' else 'f1_r1_sha256'
        expected_f1 = original['F1_sha256'] if key == 'original' else manifest['generations']['amendment']['F1_R1_sha256']
        require(sidecar[f1key] == expected_f1, 'sidecar F1 mismatch')
        ref['sidecar_path'] = sidecar_path
        ref['sidecar_sha256'] = indices[key][sidecar_path]
    for key in ('reference_check', 'export_check'):
        spec = manifest['verification'][key]
        collector.add(spec['path'], spec['sha256'])
    original_verify = manifest['verification']['original']
    for kind in ('export', 'training'):
        collector.add(original_verify[f'{kind}_receipt'], original_verify[f'{kind}_sha256'])
    return refs


def source_inventory(config):
    collector = old._Collector(config)
    _historical_sources(config, collector)
    _references(config, collector)
    return collector.files


def validate_prediction(frame, keys, context, *, expected_n=None, ordered_keys_digest=None):
    require(set(frame.columns) == {'context_id', 'row_key', 'logit', 'probability'}, 'termwise export schema mismatch')
    require(frame.context_id.notna().all() and (frame.context_id == context).all(), 'termwise export context mismatch')
    require(frame.logit.dtype == np.dtype('float64') and frame.probability.dtype == np.dtype('float64'),
            'termwise scores must be float64')
    if ordered_keys_digest is not None:
        require(keys_digest(frame.row_key) == ordered_keys_digest, 'export ordered row key digest mismatch')
    frame = old.align_frame(frame, keys)
    p = frame.probability.to_numpy()
    eta = frame.logit.to_numpy()
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'invalid termwise probabilities')
    require(np.isfinite(eta).all(), 'invalid termwise logits')
    require(np.allclose(p, expit(eta), rtol=0, atol=2e-14), 'termwise logit/probability disagreement')
    if expected_n is not None:
        require(len(frame) == int(expected_n), 'termwise row count mismatch')
    return p, eta


def restore_native_logits(cells, extras, records, keys, evaluation, collector):
    selected = {(c['context'], c['arm']): c for c in cells}
    cache = {}
    for ref in records:
        key = ref['context'], ref['arm']
        if key not in selected or not ref['kind'].startswith('v9'):
            continue
        p, _, eta = old._prediction(ref, keys[evaluation[ref['context']]], collector, cache)
        require(np.array_equal(p, selected[key]['calibrated']), 'native logit source probability mismatch')
        require(eta is not None, 'native logit missing')
        if key in extras['logits']:
            require(np.array_equal(eta, extras['logits'][key]), 'native logit source mismatch')
        extras['logits'][key] = eta


def load_block(block, config, out_dir=None):
    require(block in config['blocks'] and block in old.BLOCKS, 'unknown reporting block')
    frozen = old._freeze_sources(config)
    collector = old._Collector(config, frozen)
    hist = _historical_sources(config, collector)
    refs = _references(config, collector)
    cells, groups, inventory, extras = ridge.load_block(block, hist)
    v9config = collector.json(hist['historical_config'])
    oldcollector, _, records, metadata, _ = old._plan(v9config, [block], old._freeze_sources(v9config))
    keys, y, aligned_groups, evaluation = old._labels_and_groups(block, metadata[block], oldcollector)
    require(np.array_equal(groups, aligned_groups), 'historical group universe mismatch')
    required_arms = set(config['blocks'][block]['arms'])
    require(ARM in required_arms, 'termwise arm absent')
    selected = [c for c in cells if c['arm'] in required_arms]
    require({c['arm'] for c in selected} == required_arms - {ARM}, 'historical arm coverage mismatch')
    extras = {**extras, 'logits': {k: v for k, v in extras['logits'].items() if k[1] in required_arms},
              'provenance': {k: v for k, v in extras['provenance'].items() if k[1] in required_arms}}
    restore_native_logits(selected, extras, records, keys, evaluation, oldcollector)
    count = amended = 0
    for ref in refs:
        if ref['block'] != block:
            continue
        ctx = ref['context_id']
        rows = evaluation[ctx]
        frame = pd.read_parquet(collector.add(ref['prediction_path'], ref['prediction_sha256']))
        p, eta = validate_prediction(frame, keys[rows], ctx, expected_n=ref['rows'],
                                    ordered_keys_digest=ref['ordered_row_keys_digest'])
        selected.append({**old._cell_meta(ctx), 'arm': ARM, 'rows': rows, 'y': y[rows], 'raw': p, 'calibrated': p})
        extras['logits'][(ctx, ARM)] = eta
        extras['provenance'][(ctx, ARM)] = {'path': ref['prediction_path'], 'sha256': ref['prediction_sha256'],
            'source_experiment': 'termwise_comparison_v11', 'source_status': 'exploratory_post_analysis',
            'kind': 'v11_termwise', 'profile_key': ARM, 'selected_k': int(ref['selected_k']),
            'head_path': ref['head_path'], 'head_sha256': ref['head_sha256'], 'source_generation': ref['source_generation']}
        count += 1
        amended += ref['source_generation'] == 'v11_r1/gen_0001'
    require(count == len(old.expected_contexts(block)), 'termwise block coverage mismatch')
    require(len(selected) == count * len(required_arms), 'analysis cell coverage mismatch')
    inventory = {**inventory, 'historical_arm_cells': inventory['arm_cells'], 'arm_cells': len(selected),
                 'arms': sorted(required_arms), 'termwise_cells': count, 'termwise_amended_cells': amended,
                 'native_logit_cells': len(extras['logits'])}
    return selected, groups, inventory, extras
