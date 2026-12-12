import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/two_component_analysis/v9'
DEST = ROOT / 'docs/results/two_component_analysis_v9'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def main():
    config = json.loads((ROOT / 'configs/two_component_analysis_v9.json').read_text())
    freeze = json.loads((OUT / 'ANALYSIS_FREEZE.json').read_text())
    if not (OUT / 'FIRST_PASS_COMPLETE.json').is_file():
        raise RuntimeError('Complete all five blocks before packaging')
    tables = DEST / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    for p in (OUT / 'tables').glob('*.csv'):
        shutil.copyfile(p, tables / p.name)
    inventory = []
    receipts = {}
    details = {
        'smart_transport': ('Occlusion myocardial infarction', 74, 'External geographic cohort, three saved fits', 'Exact original feature-vector groups; patient identity unverified'),
        'smart_development': ('Occlusion myocardial infarction', 74, 'Three repeated five-fold evaluations; full and complementary half training', 'Exact original feature-vector groups; patient identity unverified'),
        'ctg': ('Suspect or pathological fetal state versus normal', 21, 'Three repeated five-fold evaluations; full and complementary half training', 'Exact original feature-vector groups; patient identity unverified'),
        'arrhythmia': ('Defined arrhythmia versus normal; class 16 excluded', 279, 'Three repeated five-fold evaluations; full and complementary half training', 'Exact original feature-vector groups; patient identity unverified'),
        'diabetes': ('Readmission within 30 days versus no or later readmission', 47, 'Three repeated five-fold evaluations; full and complementary half training', 'One eligibility-selected encounter per patient; numeric-ID selection, not chronological'),
    }
    for block in config['blocks']:
        item = json.loads((OUT / block / 'inventory.json').read_text())
        endpoint, features, design, units = details[block]
        inventory.append({k: item[k] for k in ('block','rows','events','groups','contexts','arm_cells','new_profiles')} |
                         {'endpoint': endpoint, 'features': features, 'design': design, 'units': units,
                          'evaluation_outcomes_previously_exposed': True})
        receipts[block] = json.loads((OUT / block / 'execution_receipt.json').read_text())
    pd.DataFrame(inventory).to_csv(tables / 'dataset_inventory.csv', index=False)
    fit_path = ROOT / 'artifacts/two_component_calibration/v9/aggregate/fit_summary.csv'
    rel_path = str(fit_path.relative_to(ROOT))
    if sha(fit_path) != freeze['sources'][rel_path]:
        raise RuntimeError('Coefficient source changed')
    fits = pd.read_csv(fit_path)
    if len(fits) != 2013 or fits.identity.duplicated().any():
        raise RuntimeError('Unexpected coefficient registry')
    coefficients = []
    for row in fits.to_dict('records'):
        free = row['profile'] == 'FREE_MI'
        terms = ['intercept', 'main', 'interaction'] if free else ['intercept', 'scalar']
        for scale, column in [('raw', 'theta_raw'), ('standardized', 'theta_std')]:
            values = json.loads(row[column])
            if len(values) != len(terms):
                raise RuntimeError('Coefficient dimension mismatch')
            for term, value in zip(terms, values):
                coefficients.append({'block': row['block'], 'training': row['lane'], 'context': row['context_id'],
                    'profile': row['profile'], 'scale': scale, 'term': term, 'coefficient': value})
    cf = pd.DataFrame(coefficients)
    cf.to_csv(tables / 'coefficients_by_context.csv', index=False)
    summary = cf.groupby(['block','training','profile','scale','term'],sort=True).coefficient.agg(
        n='size', mean='mean', median='median', minimum='min', maximum='max',
        q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75),
        negative=lambda x: int((x<0).sum()), zero=lambda x: int((x==0).sum()),
        positive=lambda x: int((x>0).sum()))
    summary.to_csv(tables / 'coefficient_summary.csv')
    numeric = ['condition','sigma_min','sigma_max','ginf_sum','decrement_sq_mean','iterations',
               'raw_vs_standardized_max_abs','train_p_eq_0','train_p_eq_1']
    fits.groupby(['block','lane','profile'])[numeric].agg(['min','median','max']).to_csv(tables / 'conditioning_summary.csv')
    restricted = fits[fits.profile.str.startswith('EXACT_')].copy()
    free_loss = fits[fits.profile=='FREE_MI'].set_index('context_id').mean_objective
    restricted['free_training_objective'] = restricted.context_id.map(free_loss)
    restricted['free_minus_restricted'] = restricted.free_training_objective-restricted.mean_objective
    if restricted.free_minus_restricted.isna().any() or (restricted.free_minus_restricted>1e-12).any():
        raise RuntimeError('Nested training-objective consistency check failed')
    restricted[['context_id','block','lane','profile','mean_objective','free_training_objective','free_minus_restricted']].to_csv(tables / 'training_objective_consistency.csv',index=False)
    current = pd.read_csv(tables / 'arm_summary.csv')
    historical = pd.concat([
        pd.read_csv(ROOT / 'docs/results/public_selection_analysis_v8/tables/arm_metrics.csv'),
        pd.read_csv(ROOT / 'docs/results/smart_nested_analysis_v7/arm_bands.csv').assign(dataset='smart_development')
    ], ignore_index=True)
    historical = historical[historical['view']=='calibrated'].copy()
    historical['arm'] = 'HIST_' + historical['arm']
    keys = ['dataset','family','arm','view','metric']
    if historical.duplicated(keys).any() or current.duplicated(keys).any():
        raise RuntimeError('Historical/current arm summary keys duplicated')
    matched = historical[keys+['point']].merge(current[keys+['point']],on=keys,how='left',validate='one_to_one',suffixes=('_historical','_current'))
    if matched.point_current.isna().any():
        raise RuntimeError('Missing historical point comparison')
    matched['absolute_error'] = np.abs(matched.point_current-matched.point_historical)
    if matched.absolute_error.max() > 1e-10:
        raise RuntimeError('Historical point mismatch')
    matched.to_csv(tables / 'historical_point_reproduction.csv',index=False)
    save_json(DEST / 'analysis_receipt.json', {
        'utc': datetime.now(timezone.utc).isoformat(),
        'analysis_freeze_sha256': sha(OUT / 'ANALYSIS_FREEZE.json'),
        'analysis_source_commit': freeze['git_commit'],
        'config': config, 'source_files': len(freeze['sources']),
        'blocks': receipts, 'logical_cells': sum(i['arm_cells'] for i in inventory),
        'new_profiles': sum(i['new_profiles'] for i in inventory),
        'historical_metric_checks': len(matched),
        'max_historical_metric_error': float(matched.absolute_error.max()),
        'coefficient_records': len(fits),
        'no_new_model_fitting_or_inference': True,
        'independent_second_pass_required': True,
    })
    print(json.dumps({'packaged': str(DEST), 'tables': len(list(tables.glob('*.csv'))),
                      'historical_checks': len(matched), 'max_historical_error': float(matched.absolute_error.max())}))


if __name__ == '__main__':
    main()
