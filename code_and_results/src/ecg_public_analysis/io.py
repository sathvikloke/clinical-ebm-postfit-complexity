
from __future__ import annotations
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy.special import expit
from ecg_public.common import digest_json, sha256_file, write_json, read_json

ROOT = Path(__file__).resolve().parents[2]

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def source_identity():
    files = {str(p.relative_to(ROOT)): sha256_file(p)
             for p in sorted((ROOT / 'src/ecg_public_analysis').glob('*.py'))}
    return {'files': files, 'digest': digest_json(files)}

def environment():
    import pyarrow
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'pyarrow': pyarrow.__version__,
            'platform': platform.platform(), 'device': 'cpu'}

def select_prediction_scope(frame, scope_name):
    if scope_name not in ('locked_representative', 'locked_all_records', 'validation_representative'):
        raise ValueError('Unknown analysis scope')
    physical = 'locked_all_records' if scope_name == 'locked_representative' else scope_name
    mask = frame['scope'].eq(physical)
    if scope_name == 'locked_representative':
        mask &= frame['is_representative'].eq(True)
    return frame.loc[mask].copy()

def align_prediction_labels(predictions, labels):
    for frame, column in ((predictions, 'patient_key'), (labels, 'patient_id')):
        if frame[column].isna().any() or not frame[column].map(lambda v: isinstance(v, str)).all():
            raise ValueError('Patient identities must be nonmissing strings')
    for frame, column in ((predictions, 'record_key'), (labels, 'record_id')):
        if frame[column].isna().any() or frame[column].duplicated().any():
            raise ValueError('Missing or duplicate record identity')
        if not frame[column].map(lambda v: isinstance(v, str)).all():
            raise ValueError('Record identities must remain strings')
    if set(predictions.record_key) != set(labels.record_id):
        raise ValueError('Prediction/label keysets differ')
    out = predictions.merge(labels, left_on='record_key', right_on='record_id',
                            validate='one_to_one', suffixes=('', '_label'))
    if not out.patient_key.eq(out.patient_id).all():
        raise ValueError('Patient identities disagree')
    if not out.is_representative.eq(out.is_representative_label).all():
        raise ValueError('Representative identities disagree')
    if 'dataset_id_label' in out and not out.dataset_id.eq(out.dataset_id_label).all():
        raise ValueError('Dataset namespaces disagree')
    return out.sort_values('record_key', kind='stable').reset_index(drop=True)

def intake(config, out):

    artifact = ROOT / config['artifact_root']
    freeze = read_json(artifact / 'freeze/analysis_freeze.json')
    raw = dict(freeze); declared = raw.pop('freeze_sha256')
    if digest_json(raw) != declared or declared != config['freeze_digest']:
        raise ValueError('Frozen content identity mismatch')
    index = read_json(artifact / 'export/ARTIFACT_INDEX.json')
    checks = []
    files = []
    for rel, expected in index['files'].items():
        if not (rel.startswith('export/') or rel in (
            'freeze/analysis_freeze.json', 'selection/bstar.json',
            'data/dataset_manifest.json', 'data/split_summary.json',
            'data/partition_records.parquet')):
            continue
        path = artifact / rel
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f'Immutable input hash mismatch: {rel}')
        files.append({'path': str(path.relative_to(ROOT)), 'sha256': actual,
                      'bytes': path.stat().st_size})
    registry = ROOT / 'experiments/REGISTRY.csv'
    if sha256_file(registry) != index['registry']['sha256']:
        raise ValueError('Registry hash mismatch')
    bstar = read_json(artifact / 'selection/bstar.json')
    if freeze['bstar'] != bstar:
        raise ValueError('Frozen B* and selection artifact differ')

    if config['bstar'] != 'C_AUX_STEMI' or freeze['bstar']['bstar'] != config['bstar']:
        raise ValueError('Configured comparator differs from frozen B*')
    if not any(c['method'] == config['bstar'] for c in freeze['cells']):
        raise ValueError('Missing frozen comparator')
    validation = pd.read_parquet(artifact / 'export/labels/validation_labels.parquet')
    if len(validation) != 1702 or validation.record_id.duplicated().any():
        raise ValueError('Validation cohort mismatch')
    family_counts = {}
    coverage = []
    for c in freeze['cells']:
        path = artifact / 'export/predictions' / (c['cell_id'] + '.parquet')
        pred = pd.read_parquet(path)
        if len(pred) != 5277 or pred.record_key.duplicated().any():
            raise ValueError('Prediction coverage mismatch')
        for col, value in [('model_id', c['cell_id']), ('artifact_cell', c['artifact_cell']),
                           ('seed', c['seed']), ('method', c['method']), ('family', c['family']),
                           ('checkpoint_sha256', c['checkpoint_sha256']),
                           ('recipe_sha256', c['recipe_hash']),
                           ('input_contract_sha256', c['input_contract_sha256']),
                           ('freeze_sha256', declared)]:
            if not pred[col].eq(value).all():
                raise ValueError(f'Export identity mismatch: {c["cell_id"]}/{col}')
        if not np.isfinite(pred.logit).all() or not np.isfinite(pred.probability).all():
            raise ValueError('Nonfinite predictions')
        if not np.allclose(expit(pred.logit.to_numpy(dtype=float)), pred.probability, rtol=1e-6, atol=1e-8):
            raise ValueError('Probability/logit disagreement')
        if not pred.validation_threshold.eq(c['validation_threshold']).all():
            raise ValueError('Threshold metadata mismatch')
        if not np.array_equal(pred.logit > c['validation_threshold'], pred.threshold_decision):
            raise ValueError('Strict cutoff decisions mismatch')
        val = align_prediction_labels(select_prediction_scope(pred, 'validation_representative'), validation)
        neg = np.sort(val.loc[val.omi.eq(0), 'logit'].to_numpy())
        threshold = float(neg[int(np.ceil(.9 * len(neg))) - 1])
        if threshold != c['validation_threshold']:
            raise ValueError('Validation-derived cutoff mismatch')
        nlocked = len(select_prediction_scope(pred, 'locked_all_records'))
        nrep = len(select_prediction_scope(pred, 'locked_representative'))
        if (nlocked, nrep) != (3575, 3404):
            raise ValueError('Locked scope counts differ')
        family_counts[c['family']] = family_counts.get(c['family'], 0) + 1
        coverage.append({**c, 'n_locked_records': nlocked, 'n_locked_representatives': nrep,
                         'n_validation_representatives': len(val), 'threshold_verified': True})
    if family_counts != {'E1': 36, 'E2': 12, 'E3': 9, 'E5': 18, 'E6': 6}:
        raise ValueError('Mandatory export matrix mismatch')
    for rel, rows in [('export/labels/locked_labels.parquet', 3575),
                      ('export/labels/analysis_masks.parquet', 17960)]:
        if pq.ParquetFile(artifact / rel).metadata.num_rows != rows:
            raise ValueError('Label/mask schema count mismatch')
    if (out / 'plan/analysis_plan.json').exists():
        prior = read_json(out / 'inputs/manifest.json')
        if prior['input_files'] != files or prior['freeze_digest'] != declared:
            raise ValueError('Input identity changed after plan freeze')
        return prior
    manifest = {'schema_version': 1, 'created_at_utc': utcnow(),
                'repository_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                'freeze_digest': declared, 'registry_digest': sha256_file(registry),
                'input_files': files, 'environment': environment(), 'family_counts': family_counts,
                'source': source_identity(), 'scope': 'hash/schema/coverage and validation threshold verification; no locked performance'}
    manifest['digest'] = digest_json(manifest)
    write_json(out / 'inputs/manifest.json', manifest)
    pd.DataFrame(coverage).to_csv(out / 'inputs/coverage.csv', index=False)
    write_json(out / 'inputs/intake_checks.json', {'status': 'passed', 'exports': len(coverage),
                'hashed_files': len(files), 'all_thresholds_verified': True})
    return manifest

def load_locked(config, out):

    plan = read_json(out / 'plan/analysis_plan.json')
    opened = out / 'plan/first_outcome_join.json'
    if not opened.exists():
        write_json(opened, {'opened_at_utc': utcnow(), 'owner': 'Codex',
            'plan_digest': plan['digest'], 'source': source_identity(),
            'meaning': 'First final locked prediction/outcome performance join in this analysis; later adaptations are exploratory.'})
    artifact = ROOT / config['artifact_root']
    freeze = read_json(artifact / 'freeze/analysis_freeze.json')
    labels = pd.read_parquet(artifact / 'export/labels/locked_labels.parquet')
    masks = pd.read_parquet(artifact / 'export/labels/analysis_masks.parquet')
    labels = labels.sort_values('record_id', kind='stable').reset_index(drop=True)
    if labels.record_id.duplicated().any() or len(labels) != 3575:
        raise ValueError('Locked labels invalid')
    for col in ('omi', 'stemi'):
        if not labels[col].isin([0, 1]).all():
            raise ValueError('Target/aux coding invalid')
    masks = masks[masks.record_id.isin(labels.record_id)].copy()
    if len(masks) != len(labels) or masks.record_id.duplicated().any():
        raise ValueError('Mask locked coverage invalid')
    masks = masks.set_index('record_id').loc[labels.record_id]
    if not np.array_equal(masks.patient_id, labels.patient_id):
        raise ValueError('Mask patient identity mismatch')
    logits, probabilities, decisions = [], [], []
    for c in freeze['cells']:
        pred = pd.read_parquet(artifact / 'export/predictions' / (c['cell_id']+'.parquet'))
        aligned = align_prediction_labels(select_prediction_scope(pred, 'locked_all_records'), labels)
        logits.append(aligned.logit.to_numpy(dtype=float))
        probabilities.append(aligned.probability.to_numpy(dtype=float))
        decisions.append(aligned.threshold_decision.to_numpy(dtype=bool))
    reps = labels.is_representative.to_numpy(dtype=bool)
    if reps.sum() != 3404 or labels.loc[reps, 'patient_id'].duplicated().any():
        raise ValueError('Primary representative population invalid')
    arrays = dict(y=labels.omi.to_numpy(dtype=int), logits=np.array(logits),
        probabilities=np.array(probabilities), decisions=np.array(decisions),
        representatives=reps, record_keys=labels.record_id.to_numpy(dtype=str),
        patient_keys=labels.patient_id.to_numpy(dtype=str),
        window_le_360min=masks.window_le_360min.to_numpy(dtype=bool),
        window_le_1440min=masks.window_le_1440min.to_numpy(dtype=bool))
    (out / 'arrays').mkdir(exist_ok=True)
    np.savez_compressed(out / 'arrays/locked.npz', **arrays)
    labels.to_parquet(out / 'arrays/labels.parquet', index=False)
    write_json(out / 'arrays/identity.json', {'sha256': sha256_file(out/'arrays/locked.npz'),
        'ordered_key_digest': digest_json(arrays['record_keys'].tolist()), 'n_records': 3575,
        'n_representatives': 3404, 'cells': freeze['cells'], 'plan_digest': plan['digest']})
    return arrays, labels, freeze['cells']
