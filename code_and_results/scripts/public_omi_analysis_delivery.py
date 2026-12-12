#!/usr/bin/env python3





from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ecg_public_analysis.contrasts import definitions

BASE = ROOT / 'artifacts/public_omi_analysis/v1'
OUT = BASE / 'delivery/2026-11-22'
COMMAND = '.venv/bin/python scripts/public_omi_analysis_delivery.py'
SEEDS = '2027;2028;2029'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def readj(rel):
    return json.loads((BASE / rel).read_text())

def csv(path):
    return pd.read_csv(path, float_precision='round_trip')

def save(frame, name, copied=None):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if copied is not None:

        restored = csv(path)[list(copied.columns)]
        pd.testing.assert_frame_equal(restored, copied.reset_index(drop=True), check_dtype=False, check_exact=True)
    return path

def writej(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original_paths = sorted((BASE/'tables').glob('*.csv')) + sorted((BASE/'cost').glob('*')) + sorted((BASE/'figures').glob('*'))
    original_hashes = {str(p.relative_to(BASE)):sha(p) for p in original_paths if p.is_file()}
    manifest, plan, identity = readj('inputs/manifest.json'), readj('plan/analysis_plan.json'), readj('arrays/identity.json')
    metrics_meta, boot = readj('metrics_complete.json'), readj('bootstrap/identity.json')
    config = plan['config']
    common = dict(schema_version=1, input_manifest_digest=manifest['digest'], plan_digest=plan['digest'],
                  analysis_version='v1', source_array_digest=identity['sha256'])
    per = csv(BASE/'tables/per_seed_metrics.csv')
    enriched = per.assign(**{k:v for k,v in common.items() if k not in per})
    enriched['prediction_unit'] = np.where(enriched.population.eq('all_records'), 'record_weighted_patient_cluster', 'fixed_patient_representative')
    enriched['undefined_reason'] = np.where(enriched.value.isna(), enriched.status, '')
    save(enriched, 'per_seed_metrics.csv', per)
    defs = {d['contrast_id']:d for d in definitions(identity['cells'])}
    con = csv(BASE/'tables/contrasts.csv')
    enriched_con = con.assign(**common, seeds=SEEDS, seed_count=3, interval_level=.95, interval_type='paired_percentile_bootstrap',
                              aggregation='mean_of_within_seed_metric_contrasts')
    enriched_con['arm_coefficients'] = con.contrast_id.map(lambda x:json.dumps(defs[x]['coefficients'], sort_keys=True))
    enriched_con['simultaneous_interval_level'] = 1 - .05/con.family_size
    enriched_con['adjustment'] = 'family-specific Bonferroni percentile; no global project error control'
    enriched_con['metric_direction'] = np.where(con.metric.isin(['bce','brier']), 'lower_is_better', 'higher_is_better')
    enriched_con['undefined_reason'] = np.where(con.estimate.isna(), con.status, '')
    enriched_con['prediction_unit'] = np.where(con.population.eq('all_records'), 'record_weighted_patient_cluster', 'fixed_patient_representative')
    save(enriched_con, 'contrasts.csv', con)


    keys = ['cell_id','population','policy']
    pvals = per[per.metric.isin(['sensitivity','specificity','ppv','npv','flag_fraction','tp','fp','tn','fn'])]
    policy = pvals.pivot(index=keys, columns='metric', values='value').reset_index()
    metadata = enriched.drop(columns=['metric','value','status','undefined_reason']).drop_duplicates(keys)
    policy = policy.merge(metadata, on=keys, validate='one_to_one')
    cutoffs = csv(BASE/'inputs/coverage.csv').set_index('cell_id').validation_threshold
    policy['fixed_cutoff'] = policy.cell_id.map(cutoffs).where(policy.policy.eq('validation_threshold'))
    policy['capacity_fraction'] = policy.policy.map({'global_cap10':.1,'global_cap20':.2})
    policy['threshold_origin'] = np.where(policy.policy.eq('validation_threshold'), config['threshold']['source'], 'fixed full-population capacity policy')
    policy['strictness_rule'] = np.where(policy.policy.eq('validation_threshold'), config['threshold']['decision'], 'exact floor(q*n) selected in original full population')
    policy['tie_rule'] = np.where(policy.policy.eq('validation_threshold'), 'equal cutoff is negative', config['capacity']['ranking'])
    policy['inherited_global_policy'] = ~policy.population.isin(['representative','all_records'])
    policy['number_eligible'] = policy.n_records
    policy['number_selected'] = policy.tp + policy.fp
    policy['undefined_reason'] = np.where(policy[['sensitivity','specificity','ppv','npv']].isna().any(axis=1), 'one or more zero rate denominators; counts retained', '')
    assert ((policy.tp+policy.fn)==policy.n_events).all() and ((policy.tn+policy.fp)==policy.n_nonevents).all()
    save(policy, 'policy_metrics.csv')

    sub = enriched[enriched.population.str.startswith('subgroup/')].copy()
    sub['subgroup_variable'] = sub.population.str.split('/').str[1]
    sub['category'] = sub.population.str.split('/').str[2]
    sub['interval_metric'] = np.where(sub.policy.eq('validation_threshold'),sub.metric,sub.policy.str.replace('global_','')+'_'+sub.metric)
    ci = csv(BASE/'tables/per_seed_intervals.csv').rename(columns={'metric':'interval_metric'})
    sub = sub.merge(ci, on=['population','cell_id','interval_metric'], how='left', validate='many_to_one')
    sub['uncertainty_status'] = np.select([sub.n_events.lt(10)|sub.n_nonevents.lt(10),sub.ci_low.notna()],
                                         ['descriptive_only_sparse','descriptive_95_percentile'], default='point_only_metric_not_in_interval_grid')
    sub['estimate'] = sub.value
    save(sub,'subgroups.csv')

    claims = csv(BASE/'tables/claims.csv')
    details = {
        'C1':('E1','C_AUX_STEMI','pauc','Contrary to superiority: primary interval is entirely negative'),
        'C2':('E1','C_BCE','pauc','Interval spans zero; cannot claim equivalence'),
        'C3':('E2','F11-F10-F01+F00','pauc','F11 mean 0.695362 is below F00 mean 0.696981; positive interaction does not establish overall superiority'),
        'C4':('E3','mean SHUF2031 and SHUF2032','pauc','No demonstrated real-assignment advantage'),
        'C5':('E5;E6','C_AUX_STEMI at matched budget/resolution','pauc','50% budget favors comparator; native-resolution interval spans zero'),
        'C6':('not_measured','not_measured','clinical patient outcomes; home screening','No outcome or device evaluation'),
        'C7':('focused_literature','Correct-N-Contrast','algorithmic novelty','Close prior art; focused literature review only'),
        'C8':('E1 exploratory','C_BCE','pauc;ap','Established baseline benefit does not show novel method contribution'),
    }
    ec = claims.assign(**common, seeds=SEEDS)
    for i,c in ec.iterrows():
        f,b,m,conflict = details[c.claim_id]
        ec.loc[i,['experiment_families','comparator','metric','conflicting_evidence']] = [f,b,m,conflict]
    ec['population'] = np.where(ec.claim_id.isin(['C6','C7']), 'not measured / literature', 'representative')
    ec.loc[ec.claim_id.isin(['C6','C7']), 'seeds'] = 'not applicable'
    ec['interpretation_source'] = 'docs/results/PUBLIC_OMI_ANALYSIS_V1.md; original Codex claim ledger'
    save(ec,'claims.csv',claims)


    coverage = []
    famcounts = manifest['family_counts']
    for family, required, available, reuse, pop, uncertainty in [
        ('E1',36,famcounts['E1'],0,'representative','primary and descriptive'),
        ('E2',12,famcounts['E2'],0,'representative','E2 Bonferroni K=5'),
        ('E3',9,famcounts['E3'],0,'representative','E3 Bonferroni K=3'),
        ('E4',9,9,9,'representative;representative_6h;representative_24h;all_records','descriptive; patient clusters for all records'),
        ('E5',27,famcounts['E5']+9,9,'representative','E5 Bonferroni K=4'),
        ('E6',12,famcounts['E6']+6,6,'representative','E6 K=1; D500 descriptive'),
        ('E7',81,sum(famcounts.values()),81,'one public source cohort','provenance, no new statistical family')]:
        cids = [k for k in defs if k.startswith(family)]
        if family=='E1': cids=[k for k in defs if k.startswith(('PRIMARY','M_MINUS'))]
        if family=='E4': cids=['PRIMARY_M_MINUS_BSTAR','M_MINUS_C_BCE']
        coverage.append(dict(family=family, required_cells=required, available_cells=available, reused_export_cells=reuse,
                            population=pop, metric='pauc;auroc;ap;brier;bce;fixed-policy rates;ECE descriptive' if family!='E7' else 'integrity and coverage',
                            contrast_ids=json.dumps(cids), uncertainty_family=uncertainty,
                            output_paths='tables/per_seed_metrics.csv;tables/contrasts.csv;tables/supplementary_contrasts.csv' if family!='E7' else 'inputs/manifest.json;inputs/coverage.csv;bootstrap/replicate_manifest.json',
                            numerical_status='completed',interpretation_status='completed', interpretation_source='docs/results/PUBLIC_OMI_ANALYSIS_V1.md',
                            scope_note='Same source cohort; E3 uses its own REAL run; E4 records are not independent patients; E5 budgets nested; E6 fixed kernels in samples'))
    assert all(r['required_cells']==r['available_cells'] for r in coverage)
    save(pd.DataFrame(coverage),'scientific_coverage.csv')

    primary = con[(con.contrast_id=='PRIMARY_M_MINUS_BSTAR')&con.population.eq('representative')&con.metric.eq('pauc')].iloc[0]
    ps = per[per.population.eq('representative')&per.metric.eq('pauc')&per.family.eq('E1')&per.method.isin(['M_FULL','C_AUX_STEMI'])].pivot(index='seed',columns='method',values='value')
    primary_plot = pd.DataFrame([dict(label=f'Seed {s}',seed=s,estimate=float(r.M_FULL-r.C_AUX_STEMI),ci_low=np.nan,ci_high=np.nan,interval='seed point only') for s,r in ps.iterrows()] +
                                [dict(label='Mean of three seeds',seed=np.nan,estimate=primary.estimate,ci_low=primary.ci_low,ci_high=primary.ci_high,interval='paired 95% percentile')])
    save(primary_plot,'figures/primary_effect.source.csv')
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.scatter(primary_plot.estimate,range(4),color=['#687b8c']*3+['#a21f32'],zorder=3)
    ax.errorbar(primary.estimate,3,xerr=[[primary.estimate-primary.ci_low],[primary.ci_high-primary.estimate]],fmt='none',capsize=5,color='#a21f32')
    ax.axvline(0,color='black',linewidth=.8); ax.set_yticks(range(4),primary_plot.label);ax.invert_yaxis()
    ax.set(xlabel='Standardized partial AUROC difference: M_FULL − C_AUX_STEMI',title='Primary comparison: individual fits and paired mean')
    fig.text(.02,.02,'3,404 representative patients; 219 OMI events. Mean CI: 10,000 paired stratified draws;\nconditional on three fixed fits and observed prevalence. Seed points are not independent cohorts.',fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'figures/primary_effect.png',dpi=180);fig.savefig(OUT/'figures/primary_effect.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    bp=[]
    for f,n,cid in [(25,2972,'E5_D25'),(50,5951,'E5_D50'),(100,11910,'PRIMARY_M_MINUS_BSTAR')]:
        r=con[(con.contrast_id==cid)&con.population.eq('representative')&con.metric.eq('pauc')].iloc[0]
        bp.append(dict(training_fraction_percent=f,training_patients=n,contrast_id=cid,estimate=r.estimate,ci_low=r.ci_low,ci_high=r.ci_high,
                       adjusted_low=r.simultaneous_low,adjusted_high=r.simultaneous_high,adjusted_family_size=r.family_size))
    bp=pd.DataFrame(bp);save(bp,'figures/training_budget_effects.source.csv')
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.errorbar(bp.training_fraction_percent,bp.estimate,yerr=[bp.estimate-bp.adjusted_low,bp.adjusted_high-bp.estimate],fmt='o',capsize=6,color='#a21f32',label='E5 family-adjusted intervals; 100% primary 95%')
    ax.errorbar(bp.training_fraction_percent,bp.estimate,yerr=[bp.estimate-bp.ci_low,bp.ci_high-bp.estimate],fmt='none',capsize=3,color='#172b4d',linewidth=2,label='Descriptive 95% intervals')
    ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(bp.training_fraction_percent,[f'{int(r.training_fraction_percent)}%\n{int(r.training_patients):,} patients' for _,r in bp.iterrows()])
    ax.set(xlabel='Nested training-patient budget',ylabel='M_FULL − C_AUX_STEMI standardized pAUC',title='Paired comparative effect across observed training budgets');ax.legend(fontsize=8)
    fig.text(.02,.02,'Evaluation: same 3,404 patients, 219 OMI events. Three frozen seeds; 10,000 paired draws.\nE5 adjustment K=4; 100% is separate primary inference. Conditional intervals; no scaling-law fit.',fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'figures/training_budget_effects.png',dpi=180);fig.savefig(OUT/'figures/training_budget_effects.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)


    events=[json.loads(x) for x in (BASE/'events.jsonl').read_text().splitlines()]
    report_source=next(e['source']['digest'] for e in reversed(events) if e['stage']=='report' and e['status']=='completed')
    entries=[]
    owned_csvs=[OUT/name for name in ['per_seed_metrics.csv','contrasts.csv','policy_metrics.csv','subgroups.csv','claims.csv','scientific_coverage.csv',
        'figures/primary_effect.source.csv','figures/training_budget_effects.source.csv']]
    paths=sorted((BASE/'tables').glob('*.csv'))+sorted((BASE/'cost').glob('*.csv'))+sorted((BASE/'figures').glob('*.csv'))+owned_csvs
    key_candidates=['claim_id','contrast_id','cell_id','arm','method','population','policy','metric','seed','omi','disagreement','bin','family','sampling_hz','fraction','training_fraction_percent','label']
    for path in paths:
        df=csv(path); rel=str(path.relative_to(BASE)); keycols=[k for k in key_candidates if k in df]; file_digest=sha(path)
        if not keycols or df.duplicated(keycols).any():
            raise ValueError(f'No unique semantic row key for {rel}')
        is_delivery=path.is_relative_to(OUT)
        stage='metrics'; source=metrics_meta['source']['digest']; command='PYTHONPATH=src .venv/bin/python -m ecg_public_analysis --config configs/public_omi_analysis_v1.json metrics'
        if path.name in ['contrasts.csv','per_seed_intervals.csv'] and not is_delivery:
            stage='bootstrap';source=boot['source']['digest'];command=command.rsplit(' ',1)[0]+' bootstrap'
        elif 'figures/' in rel or path.name=='seed_mean_metrics.csv':
            stage='report';source=report_source;command=command.rsplit(' ',1)[0]+' report'
        elif path.name=='supplementary_contrasts.csv':
            stage='supplement';source=readj('supplement_provenance.json')['script_sha256'];command='.venv/bin/python scripts/public_omi_analysis_supplement.py'
        elif rel.startswith('cost/'):
            stage='cost';source=readj('cost/summary.json')['source_train_sha256'];command=None
        elif path.name=='claims.csv':
            stage='Codex interpretation';source=sha(ROOT/'docs/results/PUBLIC_OMI_ANALYSIS_V1.md');command=None
        if is_delivery: stage='delivery';source=sha(Path(__file__));command=COMMAND
        for _,row in df.iterrows():
            selector={k:(None if pd.isna(row[k]) else row[k]) for k in keycols}
            keytext=json.dumps(selector,sort_keys=True,allow_nan=False)
            eid=f'{rel}#{hashlib.sha256(keytext.encode()).hexdigest()[:20]}'
            entries.append(dict(evidence_id=eid,input_manifest_digest=manifest['digest'],plan_digest=plan['digest'],
                                source_code_version=source,stage=stage,stage_command=command,output_path=rel,output_sha256=file_digest,
                                row_selector=selector,population=str(row.get('population','not applicable / training')),metric=str(row.get('metric','columns named in table')),
                                independent_reproduction_command='.venv/bin/python scripts/verify_public_omi_cost.py' if stage=='cost' else None,
                                provenance_note='Original generation command not retained; source receipts in cost/summary.json' if stage=='cost' else
                                'Scientific interpretation is authored by Codex, not an automatic command' if stage=='Codex interpretation' else ''))
    for pointer in ['/recorded_total_fit_wall_hours','/all_fits','/shuffle_assignment_unchanged/0','/shuffle_assignment_unchanged/1']:
        entries.append(dict(evidence_id='cost/summary.json#'+pointer,input_manifest_digest=manifest['digest'],plan_digest=plan['digest'],
                            source_code_version=readj('cost/summary.json')['source_train_sha256'],stage='cost',stage_command=None,
                            independent_reproduction_command='.venv/bin/python scripts/verify_public_omi_cost.py',
                            output_path='cost/summary.json',output_sha256=sha(BASE/'cost/summary.json'),row_selector={'json_pointer':pointer},
                            population='training',metric=pointer,provenance_note='Original generation command not retained; exact-source receipts retained'))
    assert len(entries)==len({e['evidence_id'] for e in entries})
    writej(OUT/'evidence_index.json',dict(schema_version=1,scope='aggregate tables only; row selectors exact within hashed CSV',entries=entries))
    for rel,digest in original_hashes.items(): assert sha(BASE/rel)==digest, f'Original changed: {rel}'
    owned_outputs=owned_csvs+[OUT/'figures'/f'{name}.{ext}' for name in ['primary_effect','training_budget_effects'] for ext in ['png','pdf']]+[OUT/'evidence_index.json']
    files={str(p.relative_to(OUT)):sha(p) for p in owned_outputs}
    writej(OUT/'manifest.json',dict(schema_version=1,command=COMMAND,script_sha256=sha(Path(__file__)),input_manifest_digest=manifest['digest'],plan_digest=plan['digest'],
                                  original_table_and_figure_hashes=original_hashes,outputs=files,evidence_rows=len(entries),
                                  checks=dict(original_artifacts_unchanged=True,copied_numeric_cells_exact=True,unique_row_selectors=True,coverage_complete=True),
                                  no_new_outcome_calculations_or_resampling=True))
    print(json.dumps({'status':'completed','outputs':len(files),'evidence_rows':len(entries),'originals_unchanged':True}))

if __name__=='__main__': main()
