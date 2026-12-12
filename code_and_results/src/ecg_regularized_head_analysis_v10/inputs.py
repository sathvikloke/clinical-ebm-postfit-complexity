from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ecg_two_component_analysis_v9 import inputs as old

REPO = old.REPO
ARM = 'RIDGE_MI_NESTED'
require = old.require
sha = old.sha


def historical_config(config):
    root = old._root(config)
    path = old._path(root, config['historical_config'])
    historical = json.loads(path.read_text())
    require(old._root(historical) == root, 'historical repository root mismatch')
    return historical


def _references(config, collector):
    manifest_path = config['input_manifest']
    manifest = collector.json(manifest_path)
    package = manifest['package']
    active = collector.json(package['active'])
    require(collector.files[manifest_path] == active['analysis_inputs_sha256'], 'ridge manifest/active mismatch')
    require(active['generation'] == package['generation'], 'ridge generation mismatch')
    require(active['index_sha256'] == package['index_sha256'], 'ridge index linkage mismatch')
    index_path = str(Path(package['generation']) / 'ARTIFACT_INDEX.json')
    index = old._index(collector, index_path, package['index_sha256'], base='artifacts/regularized_head/v10')
    for name in ('F0', 'F1', 'intake_registry', 'source_manifest', 'verification'):
        ref = package[name]
        collector.add(ref['path'], ref['sha256'])
    for entry in list(manifest['training_side'].values()) + [manifest['coverage']]:
        collector.add(entry['path'], entry['sha256'])
    refspec = manifest['new_predictions']['references']
    require(config['prediction_references'] == refspec['path'], 'prediction reference path mismatch')
    refs = collector.csv(refspec['path'], refspec['sha256'])
    expected = set().union(*(old.expected_contexts(block) for block in old.BLOCKS))
    require(len(refs) == len(expected) and {r['context_id'] for r in refs} == expected,
            'ridge context coverage mismatch')
    for ref in refs:
        require(ref['file_kind'] in ('ALIAS', 'NEW'), 'invalid ridge file kind')
        lam = float(ref['selected_lambda'])
        require(np.isfinite(lam) and lam >= 0, 'invalid selected penalty')
        require((lam == 0) == (ref['file_kind'] == 'ALIAS'), 'lambda/alias mismatch')
        for prefix in ('prediction', 'sidecar'):
            path, digest = ref[prefix + '_path'], ref[prefix + '_sha256']
            collector.add(path, digest)
            if path.startswith('artifacts/regularized_head/v10/'):
                require(index.get(path) == digest, 'ridge source missing from sealed index: ' + path)
        sidecar = collector.json(ref['sidecar_path'], ref['sidecar_sha256'])
        require(sidecar['F1_sha256'] == package['F1']['sha256'], 'sidecar F1 mismatch')
        require(sidecar['context_id'] == ref['context_id'] and sidecar['profile'] == ARM,
                'sidecar context/profile mismatch')
        require(sidecar['file_kind'] == ref['file_kind'] and sidecar['selected_lambda'] == lam,
                'sidecar selection mismatch')
        require(sidecar['prediction'] == {'path': ref['prediction_path'], 'sha256': ref['prediction_sha256']},
                'sidecar prediction mismatch')
        require(int(ref['n']) == sidecar['n'] and int(ref['policy_positive']) == sidecar['policy_positive'],
                'sidecar counts mismatch')
        require(sidecar['eval_source']['sha256'] == ref['eval_source_sha256'], 'evaluation source mismatch')
        require(sidecar['labels_in_file'] is False, 'labels recorded in ridge export')
        require(np.isfinite(float(sidecar['cutoff_repr'])), 'invalid cutoff')
        if ref['file_kind'] == 'ALIAS':
            require(sidecar.get('exact_alias_equality') is True, 'alias equality receipt absent')
            alias = sidecar['alias_of']
            require(alias['path'] == ref['prediction_path'] and alias['sha256'] == ref['prediction_sha256'],
                    'alias reference mismatch')
        ref['sidecar'] = sidecar
    return refs


def source_inventory(config):
    collector = old._Collector(config)
    hist = collector.json(config['historical_config'])
    require(old._root(hist) == old._root(config), 'historical repository root mismatch')
    freeze = collector.json(str(Path(hist['output_root']) / 'ANALYSIS_FREEZE.json'))
    require(freeze.get('config') == hist, 'historical analysis freeze/config mismatch')
    for path, digest in freeze['sources'].items():
        collector.add(path, digest['sha256'] if isinstance(digest, dict) else digest)
    for block in config['blocks']:
        for name in ('draw_keys.json', 'draws.npz'):
            collector.add(str(Path(hist['output_root']) / block / 'private' / name))
        collector.add(str(Path(hist['output_root']) / block / 'execution_receipt.json'))
    _references(config, collector)
    correction_path = config.get('correction_manifest', 'docs/results/regularized_head_v10_receipt_correction/MANIFEST.json')
    correction = collector.json(correction_path)
    for key in ('tracked', 'local_untracked'):
        for path, digest in correction[key].items():
            collector.add(path, digest)
    return collector.files


def validate_prediction(frame, keys, cutoff, *, expected_n=None, expected_positive=None):
    require(set(frame.columns) == {'row_key', 'logit', 'probability', 'policy_positive'},
            'ridge export schema mismatch')
    frame = old.align_frame(frame, keys)
    p = frame.probability.to_numpy(dtype=np.float64)
    eta = frame.logit.to_numpy(dtype=np.float64)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'invalid ridge probabilities')
    require(np.isfinite(eta).all(), 'invalid ridge logits')
    require(np.allclose(p, expit(eta), rtol=0, atol=2e-14), 'logit/probability disagreement')
    require(frame.policy_positive.dtype == np.dtype(bool), 'ridge policy must be Boolean')
    decisions = frame.policy_positive.to_numpy()
    require(np.isfinite(cutoff), 'nonfinite ridge cutoff')
    require(np.array_equal(decisions, p >= cutoff), 'ridge policy/cutoff disagreement')
    if expected_n is not None:
        require(len(frame) == int(expected_n), 'ridge row count mismatch')
    if expected_positive is not None:
        require(int(decisions.sum()) == int(expected_positive), 'ridge policy count mismatch')
    return p, decisions, eta


def validate_alias(ref, cell, p, decisions, eta, free_provenance, free_eta):
    if ref['file_kind'] != 'ALIAS':
        return
    require(float(ref['selected_lambda']) == 0, 'alias has nonzero penalty')
    require(ref['prediction_path'] == free_provenance['path'] and
            ref['prediction_sha256'] == free_provenance['sha256'], 'alias is not accepted FREE_MI export')
    require(np.array_equal(p, cell['calibrated']) and np.array_equal(decisions, cell['decisions']) and
            np.array_equal(eta, free_eta), 'alias differs from FREE_MI values')
    require(float(ref['sidecar']['cutoff_repr']) == free_provenance['cutoff'], 'alias cutoff mismatch')


def load_block(block, config, out_dir=None):
    require(block in config['blocks'] and block in old.BLOCKS, 'unknown reporting block')
    frozen = old._freeze_sources(config)
    collector = old._Collector(config, frozen)
    hist = collector.json(config['historical_config'])
    oldfreeze = collector.json(str(Path(hist['output_root']) / 'ANALYSIS_FREEZE.json'))
    require(oldfreeze['config'] == hist, 'historical analysis freeze/config mismatch')
    for path, digest in oldfreeze['sources'].items():
        collector.add(path, digest['sha256'] if isinstance(digest, dict) else digest)
    refs = _references(config, collector)
    cells, groups, inventory, extras = old.load_block(block, hist)
    oldcollector, _, _, metadata, _ = old._plan(hist, [block], old._freeze_sources(hist))
    keys, y, aligned_groups, evaluation = old._labels_and_groups(block, metadata[block], oldcollector)
    require(np.array_equal(groups, aligned_groups), 'historical group universe mismatch')
    required_arms = set(config['blocks'][block]['arms'])
    require(ARM in required_arms and 'FREE_MI' in required_arms, 'ridge analysis requires ridge and FREE_MI')
    free = {c['context']: c for c in cells if c['arm'] == 'FREE_MI'}
    selected = [c for c in cells if c['arm'] in required_arms]
    require({c['arm'] for c in selected} == required_arms - {ARM}, 'historical arm coverage mismatch')
    extras = {**extras, 'logits': {k: v for k, v in extras['logits'].items() if k[1] in required_arms},
              'provenance': {k: v for k, v in extras['provenance'].items() if k[1] in required_arms}}
    ridge_count = alias_count = 0
    for ref in refs:
        ctx = ref['context_id']
        if ctx.split('/')[0] != block:
            continue
        base = free[ctx]
        rows = evaluation[ctx]
        require(np.array_equal(base['rows'], rows) and np.array_equal(base['y'], y[rows]),
                'reference cell row/outcome mismatch')
        sidecar = ref['sidecar']
        cutoff = float(sidecar['cutoff_repr'])
        frame = pd.read_parquet(collector.add(ref['prediction_path'], ref['prediction_sha256']))
        p, decisions, eta = validate_prediction(frame, keys[rows], cutoff, expected_n=ref['n'],
                                                expected_positive=ref['policy_positive'])
        validate_alias(ref, base, p, decisions, eta, extras['provenance'][(ctx, 'FREE_MI')],
                       extras['logits'][(ctx, 'FREE_MI')])
        selected.append({**old._cell_meta(ctx), 'arm': ARM, 'rows': rows, 'y': y[rows],
                         'raw': p, 'calibrated': p, 'decisions': decisions})
        extras['logits'][(ctx, ARM)] = eta
        extras['provenance'][(ctx, ARM)] = {'path': ref['prediction_path'], 'sha256': ref['prediction_sha256'],
            'cutoff': cutoff, 'source_experiment': 'regularized_head_v10',
            'source_status': 'exploratory_post_analysis', 'kind': 'v10_ridge', 'profile_key': ARM,
            'selected_lambda': float(ref['selected_lambda']), 'file_kind': ref['file_kind']}
        ridge_count += 1
        alias_count += ref['file_kind'] == 'ALIAS'
    require(ridge_count == len(old.expected_contexts(block)), 'ridge block coverage mismatch')
    require(len(selected) == ridge_count * len(required_arms), 'analysis cell coverage mismatch')
    inventory = {**inventory, 'historical_arm_cells': inventory['arm_cells'], 'arm_cells': len(selected),
                 'arms': sorted(required_arms), 'ridge_cells': ridge_count, 'ridge_alias_cells': alias_count,
                 'ridge_new_cells': ridge_count - alias_count}
    return selected, groups, inventory, extras
