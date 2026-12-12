import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from ecg_regularized_head_analysis_v10.inputs import source_inventory
from ecg_two_component_analysis_v9 import inputs as old
from ecg_two_component_analysis_v9.analysis import _eta_sensitivity


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    cfg = json.loads((REPO / 'configs/regularized_head_analysis_v10.json').read_text())
    out = REPO / cfg['output_root'] / 'eta_alias_supplement'
    if out.exists():
        raise RuntimeError('Preserve existing supplement; use an explicit amendment')
    freeze = json.loads((REPO / cfg['output_root'] / 'ANALYSIS_FREEZE.json').read_text())
    if cfg != freeze['config'] or source_inventory(cfg) != freeze['sources']:
        raise RuntimeError('Original freeze/source mismatch')
    for path, digest in freeze['code_sha256'].items():
        if sha(REPO / path) != digest:
            raise RuntimeError('Original frozen code changed')
    write(out / 'SUPPLEMENT_FREEZE.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': sha(__file__),
        'original_freeze_sha256': sha(REPO / cfg['output_root'] / 'ANALYSIS_FREEZE.json'),
        'source_inventory_sha256': hashlib.sha256(json.dumps(freeze['sources'], sort_keys=True).encode()).hexdigest(),
        'scope': 'Exactly 183 selected exact scalar contexts omitted by original v9_alias filtering. Stable-logit BCE and historical probability BCE only. No resampling, fitting, inference or changed primary results.',
        'outcome_exposure': 'Original v10 outcome analysis complete; this repairs a prespecified secondary coverage omission, not a new selected hypothesis.'})
    historical = json.loads((REPO / cfg['historical_config']).read_text())
    tables = {}
    checks, maximum = 0, 0.
    for block, settings in cfg['blocks'].items():
        arm = 'EXACT_NEST_CAL_MIN' if block.startswith('smart_') else 'EXACT_NEST_CAL_PAIRED'
        collector, _, refs, metadata, _ = old._plan(historical, [block], old._freeze_sources(historical))
        keys, y, groups, evaluation = old._labels_and_groups(block, metadata[block], collector)
        cells, cache, extras = [], {}, {'logits': {}}
        for ref in refs:
            if ref['arm'] != arm:
                continue
            rows = evaluation[ref['context']]
            p, decisions, eta = old._prediction(ref, keys[rows], collector, cache)
            if eta is None:
                raise ValueError('Selected exact scalar must have saved logits')
            cell = {**old._cell_meta(ref['context']), 'arm': arm, 'rows': rows,
                    'y': y[rows], 'raw': p, 'calibrated': p, 'decisions': decisions}
            cells.append(cell)
            extras['logits'][(ref['context'], arm)] = eta
            direct = np.where(y[rows] == 1, np.logaddexp(0, -eta), np.logaddexp(0, eta)).mean()
            implementation = np.logaddexp(0, (1 - 2 * y[rows].astype(float)) * eta).mean()
            maximum = max(maximum, abs(float(direct - implementation)))
            checks += 1
        if len(cells) != len(old.expected_contexts(block)):
            raise ValueError('Selected scalar supplement coverage incomplete')
        result = _eta_sensitivity(cells, extras, settings)
        for name, records in result.items():
            tables.setdefault(name, []).extend(records)
    if checks != 183 or maximum > 1e-12:
        raise ValueError('Supplement verification failed')
    for name, records in tables.items():
        extra = pd.DataFrame(records)
        extra.to_csv(out / (name + '_added.csv'), index=False)
        previous = pd.read_csv(REPO / cfg['output_root'] / 'tables' / (name + '.csv'))
        combined = pd.concat([previous, extra], ignore_index=True)
        identity = ['context', 'arm'] if name == 'eta_cell_sensitivity' else ['dataset', 'family', 'arm']
        if combined.duplicated(identity).any():
            raise ValueError('Duplicated supplement identity')
        combined.to_csv(out / (name + '_complete.csv'), index=False)
    write(out / 'COMPLETION.json', {'utc': datetime.now(timezone.utc).isoformat(),
        'added_cells': checks, 'complete_cells': 732, 'complete_family_arm_rows': 36,
        'max_reference_error': maximum, 'new_fits': 0, 'new_inference': 0,
        'new_bootstrap_draws': 0, 'original_primary_tables_changed': False,
        'files': {p.name: sha(p) for p in sorted(out.glob('*')) if p.is_file()}})
    print('Completed append-only selected-scalar eta supplement: 183 added, 732 total cells', flush=True)


if __name__ == '__main__':
    os.chdir(REPO)
    main()
