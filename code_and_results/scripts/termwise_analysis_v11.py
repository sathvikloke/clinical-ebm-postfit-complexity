import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import hashlib
import json
import importlib.metadata
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from ecg_termwise_analysis_v11.inputs import source_inventory, load_block


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def config():
    path = REPO / 'configs/termwise_analysis_v11.json'
    return path, json.loads(path.read_text())


def freeze():
    cp, cfg = config()
    out = REPO / cfg['output_root']
    destination = out / 'ANALYSIS_FREEZE.json'
    if destination.exists():
        raise RuntimeError('Analysis freeze already exists; preserve it and use an explicit amendment for a correction')
    sources = source_inventory(cfg)
    code = list((REPO / 'src/ecg_termwise_analysis_v11').glob('*.py'))
    for package in ('ecg_regularized_head_analysis_v10', 'ecg_two_component_analysis_v9', 'ecg_public_selection_analysis_v8', 'ecg_smart_attenuation_analysis_v5', 'ecg_smart_analysis_v4'):
        code += list((REPO / 'src' / package).glob('*.py'))
    code += [Path(__file__), REPO / 'docs/results/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md']
    code += list((REPO / 'tests').glob('test_termwise_analysis_v11*.py'))
    tests = out / 'verification/prefreeze_tests.txt'
    test_receipt = out / 'verification/prefreeze_tests.json'
    if not tests.is_file() or not test_receipt.is_file() or 'passed' not in tests.read_text() or 'FAILED' in tests.read_text():
        raise RuntimeError('Recorded passing prefreeze tests are required')
    tr = json.loads(test_receipt.read_text())
    if tr['exit_code'] != 0 or tr['log_sha256'] != sha(tests):
        raise RuntimeError('Prefreeze test command failed or its receipt changed')
    record = {
        'study_id': cfg['study_id'], 'utc': utc(), 'config_path': str(cp.relative_to(REPO)),
        'config_sha256': sha(cp), 'config': cfg, 'sources': sources,
        'code_sha256': {str(p.relative_to(REPO)): sha(p) for p in sorted(set(code))},
        'prefreeze_tests': {'path': str(tests.relative_to(REPO)), 'sha256': sha(tests), 'receipt_path': str(test_receipt.relative_to(REPO)), 'receipt_sha256': sha(test_receipt)},
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        'exposure': cfg['exposure'], 'model_fitting': False, 'model_inference': False,
        'environment': {'python': sys.version, 'packages': {p: importlib.metadata.version(p) for p in
            ('numpy', 'pandas', 'scipy', 'pyarrow', 'scikit-learn')}},
    }
    write(destination, record)
    print(json.dumps({'freeze': str(destination), 'sha256': sha(destination), 'source_files': len(sources)}), flush=True)


def check():
    cp, cfg = config()
    out = REPO / cfg['output_root']
    fz = json.loads((out / 'ANALYSIS_FREEZE.json').read_text())
    if sha(cp) != fz['config_sha256']:
        raise RuntimeError('Configuration changed after freeze')
    for name, expected in fz['code_sha256'].items():
        if sha(REPO / name) != expected:
            raise RuntimeError('Analysis source changed after freeze: ' + name)
    if sha(REPO / fz['prefreeze_tests']['path']) != fz['prefreeze_tests']['sha256'] or sha(REPO / fz['prefreeze_tests']['receipt_path']) != fz['prefreeze_tests']['receipt_sha256']:
        raise RuntimeError('Prefreeze test records changed')
    if source_inventory(cfg) != fz['sources']:
        raise RuntimeError('Authenticated input inventory changed after freeze')
    return cfg, out, fz


def run(block):
    cfg, out, fz = check()
    if block not in cfg['blocks']:
        raise ValueError('Unknown block')
    dest = out / block
    if (dest / 'execution_receipt.json').exists():
        raise RuntimeError('Completed block already exists; do not overwrite it')
    opening = dest / 'OUTCOME_OPENING.json'
    if opening.exists():
        raise RuntimeError('Prior attempted analysis exists; explicitly record and authorize a correction/resume')
    write(opening, {'block': block, 'utc': utc(), 'analysis_freeze_sha256': sha(out / 'ANALYSIS_FREEZE.json'),
                    'historical_outcome_exposure': True, 'new_analysis': True})
    print(block + ': joining frozen predictions and outcomes', flush=True)
    cells, groups, inventory, extras = load_block(block, cfg)
    write(dest / 'inventory.json', inventory)
    print(block + ': authenticated ' + str(len(cells)) + ' logical cells', flush=True)
    from ecg_termwise_analysis_v11.analysis import analyze
    result = analyze(cells, groups, cfg['blocks'][block], cfg, dest, extras=extras)
    write(dest / 'execution_receipt.json', {'block': block, 'utc': utc(), 'analysis_freeze_sha256': sha(out / 'ANALYSIS_FREEZE.json'),
                                         'inventory': inventory, 'analysis': result})
    print(block + ': complete', flush=True)


def collect():
    import pandas as pd
    cfg, out, fz = check()
    missing = [block for block in cfg['blocks'] if not (out / block / 'execution_receipt.json').exists()]
    if missing:
        raise RuntimeError('Missing block execution receipts: ' + ', '.join(missing))
    names = set()
    for block in cfg['blocks']:
        names.update(p.name for p in (out / block / 'tables').glob('*.csv'))
    tables = out / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        frames = []
        for block in cfg['blocks']:
            p = out / block / 'tables' / name
            if p.exists() and p.stat().st_size > 1:
                try:
                    frame = pd.read_csv(p)
                except pd.errors.EmptyDataError:
                    continue
                if 'dataset' not in frame:
                    frame.insert(0, 'dataset', block)
                frames.append(frame)
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(tables / name, index=False)
    if len(pd.read_csv(tables / 'primary.csv')) != cfg['expected_primary_rows']:
        raise RuntimeError('Primary result coverage differs')
    if sum(json.loads((out / b / 'execution_receipt.json').read_text())['analysis']['cells'] for b in cfg['blocks']) != cfg['expected_logical_cells']:
        raise RuntimeError('Logical cell coverage differs')
    if len(pd.read_csv(tables / 'contrasts.csv')) != cfg['expected_contrasts']:
        raise RuntimeError('Contrast coverage differs')
    if sum(json.loads((out / b / 'execution_receipt.json').read_text())['analysis']['termwise_cells'] for b in cfg['blocks']) != cfg['expected_new_contexts']:
        raise RuntimeError('New context coverage differs')
    write(out / 'FIRST_PASS_COMPLETE.json', {'utc': utc(), 'blocks': list(cfg['blocks']),
          'logical_cells': sum(json.loads((out / b / 'execution_receipt.json').read_text())['analysis']['cells'] for b in cfg['blocks']), 'analysis_freeze_sha256': sha(out / 'ANALYSIS_FREEZE.json'),
          'second_pass_complete': False, 'tables': sorted(names)})
    print('First-pass tables collected. Independent second pass remains required.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('verb', choices=['freeze', 'run', 'collect'])
    parser.add_argument('--block')
    args = parser.parse_args()
    if args.verb == 'freeze':
        freeze()
    elif args.verb == 'run':
        run(args.block)
    else:
        collect()
