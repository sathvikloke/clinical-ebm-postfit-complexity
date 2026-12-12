from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from ecg_two_component_analysis_v9 import analysis as v9
from ecg_public_selection_analysis_v8 import statistics as v8
from ecg_smart_attenuation_analysis_v5 import statistics as v5


def merge_saved(ridge, directory, arms):
    directory = Path(directory)
    keys = json.loads((directory / 'draw_keys.json').read_text())
    if keys['weight_sha256'] != ridge['weight_sha256']:
        raise ValueError('Historical and new bootstrap multiplicities differ')
    if keys['metric_names'] != list(v9.METRICS) or keys['policy_names'] != list(v9.POLICIES):
        raise ValueError('Historical metric order differs')
    result = {'weight_sha256': ridge['weight_sha256']}
    with np.load(directory / 'draws.npz', allow_pickle=False) as saved:
        for kind, plural in (('metric', 'metrics'), ('policy', 'policy')):
            point = {k: a for k, a in ridge[kind + '_point'].items()
                     if kind == 'policy' or k[-1] == 'calibrated'}
            draws = {k: a for k, a in ridge[kind + '_draws'].items() if k in point}
            records = [tuple(k) for k in keys[plural]]
            if len(set(records)) != len(records):
                raise ValueError('Duplicate historical result identities')
            if saved[plural].shape != (len(records), len(next(iter(draws.values()))), 5):
                raise ValueError('Historical draw dimensions differ')
            if saved[kind + '_point'].shape != (len(records), 5):
                raise ValueError('Historical point dimensions differ')
            for index, key in enumerate(records):
                if key[2] not in arms:
                    continue
                if key in point:
                    raise ValueError('New and historical result identities collide')
                point[key] = saved[kind + '_point'][index].copy()
                draws[key] = saved[plural][index].copy()
            if {key[2] for key in point} != set(arms):
                raise ValueError('Incomplete arm coverage after merge')
            result[kind + '_point'] = point
            result[kind + '_draws'] = draws
    return result


def analyze(cells, groups, block, config, out_dir, extras):
    started = time.monotonic()
    out = Path(out_dir)
    arms = set(block['arms'])
    if {c['arm'] for c in cells} != arms:
        raise ValueError('Input arm coverage differs')
    for family in block['families']:
        for repeat in config['repeats']:
            if {c['arm'] for c in cells if c['family'] == family and c['repeat'] == repeat} != arms:
                raise ValueError('Incomplete family/repeat registry')
    ridge_cells = [c for c in cells if c['arm'] == config['new_arm']]
    last = started
    def progress(done, total):
        nonlocal last
        if time.monotonic() - last > 15 or done == total:
            print(block['dataset'], 'ridge bootstrap', done, '/', total,
                  'elapsed', round(time.monotonic() - started, 1), flush=True)
            last = time.monotonic()
    settings = {k: config['bootstrap'][k] for k in ('draws', 'seed', 'chunk_size')}
    if block['dataset'] == 'smart_development':
        ridge = v5.compute(ridge_cells, groups, progress=progress, **settings)
    else:
        ridge = v8.compute(ridge_cells, groups, lane=block['dataset'], progress=progress, **settings)
    historical = json.loads(Path(config['historical_config']).read_text())
    directory = Path(historical['output_root']) / block['dataset'] / 'private'
    result = merge_saved(ridge, directory, arms)
    for family in block['families']:
        for repeat in config['repeats']:
            for arm in arms:
                if (family, repeat, arm, 'calibrated') not in result['metric_point']:
                    raise ValueError('Incomplete merged metric registry')
                if (family, repeat, arm) not in result['policy_point']:
                    raise ValueError('Incomplete merged policy registry')
    tables, point_check = v9._descriptives(cells, block)
    tables.update(v9.make_summaries(result, block, config))
    tables.update(v9._eta_sensitivity(cells, extras, block))
    reference = v9.independent_reference(cells, groups, result, settings['seed'])
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['dataset', 'metric', 'point'])
        frame.to_csv(out / 'tables' / (name + '.csv'), index=False)
    (out / 'private').mkdir(parents=True, exist_ok=True)
    mk = sorted(result['metric_point'])
    pk = sorted(result['policy_point'])
    np.savez_compressed(out / 'private/draws.npz',
        metrics=np.stack([result['metric_draws'][k] for k in mk]),
        metric_point=np.stack([result['metric_point'][k] for k in mk]),
        policy=np.stack([result['policy_draws'][k] for k in pk]),
        policy_point=np.stack([result['policy_point'][k] for k in pk]))
    v9._write_json(out / 'private/draw_keys.json', {'metrics': mk, 'policy': pk,
        'metric_names': v9.METRICS, 'policy_names': v9.POLICIES,
        'weight_sha256': result['weight_sha256']})
    v9._write_json(out / 'verification/point_reference.json', point_check)
    v9._write_json(out / 'verification/weighted_reference.json', reference)
    return {'dataset': block['dataset'], 'cells': len(cells), 'ridge_cells': len(ridge_cells),
        'counts': {name: len(rows) for name, rows in tables.items()},
        'weight_sha256': result['weight_sha256'], 'historical_draws_reused': True,
        'point_reference': point_check, 'weighted_reference': reference,
        'reference_pass': True, 'elapsed_seconds': time.monotonic() - started,
        'new_fits': 0, 'new_inference': 0}
