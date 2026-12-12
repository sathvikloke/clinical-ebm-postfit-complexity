
from __future__ import annotations
import argparse
import ast
import fcntl
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from ecg_public.common import append_jsonl, digest_json, read_json, write_json, sha256_file
from .io import ROOT, utcnow, source_identity, environment, intake, load_locked
from .metrics import metric_values, global_capacity_decisions, calibration_bins
from .contrasts import arm, definitions, contrast_values

CORE = {'M_FULL','C_AUX_STEMI','C_BCE'}
SCORES = ['pauc','auroc','ap','brier','bce','sensitivity','specificity']
CAPS = ['cap10_sensitivity','cap10_ppv','cap20_sensitivity','cap20_ppv']

def freeze_plan(config, out):
    manifest = read_json(out/'inputs/manifest.json')
    frozen = out/'plan/analysis_plan.json'
    if frozen.exists():
        plan=read_json(frozen)
        if plan['config'] != config:
            raise ValueError('Different plan already frozen; version explicitly')
        return plan
    if (out/'plan/first_outcome_join.json').exists():
        raise ValueError('Cannot declare an unseen freeze after outcome opening')
    plan={'schema_version':1,'frozen_at_utc':utcnow(),'config':config,
          'input_manifest_digest':manifest['digest'],'source':source_identity(),
          'environment':environment(),'master_prompt_sha256':sha256_file(ROOT/config['prompt']),
          'outcomes_previously_viewed_by_this_execution':False,
          'status':'analysis-detail supplement; not external preregistration'}
    plan['digest']=digest_json(plan)
    write_json(frozen,plan)
    return plan

def populations(arrays, labels, config):
    reps=arrays['representatives']
    result={'representative':reps, 'representative_6h':reps & arrays['window_le_360min'],
            'representative_24h':reps & arrays['window_le_1440min'],
            'all_records':np.ones(len(reps),dtype=bool)}
    def add(name,values):
        for val in sorted(pd.unique(values)):
            result[f'subgroup/{name}/{val}']=reps & np.asarray(values==val)
    add('STEMI', labels.stemi.astype(str))
    age=pd.to_numeric(labels.age, errors='coerce')
    bins=np.select([age.ge(0)&age.lt(50),age.ge(50)&age.lt(65),
                    age.ge(65)&age.lt(80),age.ge(80)&age.le(120)],
                   ['under50','50to64','65to79','80plus'], default='unknown')
    add('age',bins)
    for col in ['gender','Paced','VF_VT','Prior_PCI']:
        if col not in labels:
            continue
        vals=labels[col].fillna('unknown').astype(str).str.strip().replace({'':'unknown','nan':'unknown','NaN':'unknown'})
        if col != 'gender':
            vals=vals.where(vals.isin(['0','1']),'unknown')
        add(col,vals)
    return result

def load_arrays(out):
    arrays=dict(np.load(out/'arrays/locked.npz',allow_pickle=False))
    labels=pd.read_parquet(out/'arrays/labels.parquet')
    identity=read_json(out/'arrays/identity.json')
    if sha256_file(out/'arrays/locked.npz') != identity['sha256']:
        raise ValueError('Derived array integrity failure')
    return arrays,labels,identity['cells']

def metrics_stage(config,out):
    plan=read_json(out/'plan/analysis_plan.json')
    if plan['config']!=config:
        raise ValueError('Config differs from frozen plan')
    if (out/'metrics_complete.json').exists():
        load_arrays(out)
        print('Reusing completed, compatible metric stage',flush=True)
        return
    arrays,labels,cells=load_locked(config,out)
    pops=populations(arrays,labels,config)
    tables=out/'tables';tables.mkdir(exist_ok=True)
    np.savez_compressed(out/'arrays/populations.npz',**pops)
    policies={}
    rows=[]; bins=[]; disagreement=[]; population_rows=[]
    for name,mask in pops.items():
        y=arrays['y'][mask]; n=len(y); pos=int(y.sum()); neg=n-pos
        population_rows.append({'population':name,'n_records':n,'n_patients':labels.loc[mask,'patient_id'].nunique(),
            'n_events':pos,'n_nonevents':neg,'sparse':n<50 or pos<10 or neg<10,
            'ci_eligible':pos>=10 and neg>=10})
        for i,c in enumerate(cells):
            if name!='representative' and not(c['family']=='E1' and c['method'] in CORE):
                continue
            common={'analysis_version':config['analysis_version'],'plan_digest':plan['digest'],
                'cell_id':c['cell_id'],'artifact_cell':c['artifact_cell'],'family':c['family'],
                'method':c['method'],'resolved_method':c['resolved_method'],'arm':arm(c),'seed':c['seed'],
                'population':name,'n_records':n,'n_patients':population_rows[-1]['n_patients'],
                'n_events':pos,'n_nonevents':neg,'sparse':population_rows[-1]['sparse']}
            vals=metric_values(y,arrays['logits'][i,mask], arrays['probabilities'][i,mask],arrays['decisions'][i,mask])
            for metric,value in vals.items():
                rows.append({**common,'policy':'validation_threshold','metric':metric,'value':value,
                    'status':'defined' if value is not None else 'undefined_denominator_or_class'})
            for b in calibration_bins(y,arrays['probabilities'][i,mask]):
                bins.append({**common,**b})
            if c['family']=='E1' and c['method'] in CORE:
                fullbase=np.ones(len(mask),bool) if name=='all_records' else arrays['representatives']
                for q in (.1,.2):
                    key=f'{c["cell_id"]}__{int(q*100)}__'+('records' if name=='all_records' else 'representatives')
                    if key not in policies:
                        d=np.zeros(len(mask),dtype=bool)
                        d[fullbase]=global_capacity_decisions(arrays['logits'][i,fullbase],arrays['record_keys'][fullbase],q)
                        policies[key]=d
                    v=metric_values(y,arrays['logits'][i,mask],arrays['probabilities'][i,mask],policies[key][mask])
                    for metric in ['sensitivity','specificity','ppv','npv','flag_fraction','tp','fp','tn','fn']:
                        rows.append({**common,'policy':f'global_cap{int(q*100)}','metric':metric,'value':v[metric],
                            'status':'defined' if v[metric] is not None else 'undefined_denominator'})
    frame=pd.DataFrame(rows)
    frame.to_csv(tables/'per_seed_metrics.csv',index=False)
    frame[frame.metric.isin(['sensitivity','specificity','ppv','npv','flag_fraction','tp','fp','tn','fn'])].to_csv(tables/'policy_metrics.csv',index=False)
    pd.DataFrame(bins).to_csv(tables/'calibration_bins.csv',index=False)
    pd.DataFrame(population_rows).to_csv(tables/'populations.csv',index=False)
    np.savez_compressed(out/'arrays/policies.npz',**policies)
    for seed in (2027,2028,2029):
        ids=[next(i for i,c in enumerate(cells) if c['family']=='E1' and c['method']==method and c['seed']==seed)
             for method in ('M_FULL','C_AUX_STEMI')]
        mask=arrays['representatives']; y=arrays['y'][mask]
        for policy in ('threshold','cap10','cap20'):
            dec=[arrays['decisions'][i,mask] if policy=='threshold' else
                 policies[f'{cells[i]["cell_id"]}__{policy[3:]}__representatives'][mask] for i in ids]
            for outcome in (0,1):
                sel=y==outcome
                for name,d in [('both',dec[0]&dec[1]),('M_only',dec[0]&~dec[1]),('B_only',~dec[0]&dec[1]),('neither',~dec[0]&~dec[1])]:
                    disagreement.append({'seed':seed,'policy':policy,'omi':outcome,'disagreement':name,'count':int((sel&d).sum())})
    pd.DataFrame(disagreement).to_csv(tables/'paired_disagreements.csv',index=False)
    point=[]
    base=frame[(frame.population=='representative')&(frame.policy=='validation_threshold')]
    for spec in definitions(cells):
        for metric in ['pauc','auroc','ap','brier','bce','sensitivity','specificity']:
            vals=base[base.metric==metric].set_index('cell_id').reindex([c['cell_id'] for c in cells]).value.to_numpy()
            point.append({'contrast_id':spec['contrast_id'],'metric':metric,'population':'representative',
                          'estimate':float(contrast_values(vals,cells,spec['coefficients']))})
    pd.DataFrame(point).to_csv(tables/'contrasts_point_estimates.csv',index=False)
    derived = {str(p.relative_to(out)):sha256_file(p) for folder in ('arrays','tables')
               for p in sorted((out/folder).glob('*')) if p.is_file()}
    write_json(out/'metrics_complete.json',{'at':utcnow(),'rows':len(frame),'cells':len(cells),'population_count':len(pops),'outputs':derived,
               'source':source_identity(),'plan_digest':plan['digest']})
    print(json.dumps([r for r in point if r['contrast_id']=='PRIMARY_M_MINUS_BSTAR']),flush=True)

def numerical_source_identity():






    excluded = {'main', 'verify_stage', 'numerical_source_identity',
                'completed_bootstrap_outputs_digest', '_reuse_completed_bootstrap'}
    tree = ast.parse((ROOT/'src/ecg_public_analysis/__main__.py').read_text())
    tree.body = [node for node in tree.body
                 if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 or node.name not in excluded]
    files = {str(p.relative_to(ROOT)):sha256_file(p)
             for p in sorted((ROOT/'src/ecg_public_analysis').glob('*.py'))
             if p.name not in ('__main__.py', 'reporting.py')}
    return digest_json({'modules':files, 'orchestration_ast':ast.dump(tree, include_attributes=False)})


def completed_bootstrap_outputs_digest(out):

    paths = {p for folder in ('arrays', 'tables', 'bootstrap')
             for p in (out/folder).rglob('*') if p.is_file()}
    paths.update(out/rel for rel in ('metrics_complete.json', 'evidence_index.json',
        'numerical_completion.json', 'inputs/manifest.json', 'plan/analysis_plan.json',
        'plan/first_outcome_join.json') if (out/rel).exists())
    return digest_json({str(p.relative_to(out)):sha256_file(p) for p in sorted(paths)})


def _reuse_completed_bootstrap(config, out):





    if not (out/'bootstrap/replicate_manifest.json').exists():
        return False
    plan = read_json(out/'plan/analysis_plan.json')
    frozen = read_json(out/'bootstrap/identity.json')
    current = source_identity()
    previous = plan['source']
    historical_source_seen = previous == frozen['source']
    authorization = None
    for path in sorted((out/'plan/code_amendments').glob('*.json')):
        change = read_json(path)
        if change['previous_source'] != previous or change['plan_digest'] != plan['digest']:
            raise ValueError('Broken analysis-code amendment chain')
        previous = change['new_source']
        historical_source_seen |= previous == frozen['source']
        if 'completed_bootstrap_reuse' in change:
            authorization = change['completed_bootstrap_reuse']
    if previous != current or not historical_source_seen:
        raise ValueError('Completed bootstrap source is outside the reviewed amendment chain')
    if authorization is None:


        if frozen['source'] == current:
            return False
        raise ValueError('Completed bootstrap reuse requires explicit numerical compatibility authorization')
    if authorization.get('bootstrap_identity_digest') != frozen['digest']:
        raise ValueError('Completed bootstrap reuse identity differs from authorization')
    if authorization.get('numerical_source_digest') != numerical_source_identity():
        raise ValueError('Numerical implementation changed; completed bootstrap reuse refused')
    if authorization.get('outputs_digest') != completed_bootstrap_outputs_digest(out):
        raise ValueError('Completed bootstrap outputs changed after reuse authorization')
    if plan['config'] != config:
        raise ValueError('Bootstrap plan/config identity mismatch')
    inputs = read_json(out/'inputs/manifest.json')
    if inputs['digest'] != plan['input_manifest_digest']:
        raise ValueError('Frozen input manifest mismatch')
    for entry in inputs['input_files']:
        if sha256_file(ROOT/entry['path']) != entry['sha256']:
            raise ValueError('Original input changed after intake')
    for rel, expected in read_json(out/'metrics_complete.json')['outputs'].items():
        if sha256_file(out/rel) != expected:
            raise ValueError('Derived metric input changed: '+rel)
    verify_stage(config, out, write_receipts=False)
    print('Reusing verified completed bootstrap; historical numerical outputs unchanged', flush=True)
    return True


def bootstrap_stage(config,out):
    if _reuse_completed_bootstrap(config, out):
        return True
    from .resampling import representative_weights,cluster_weights,weighted_metric_batches
    arrays,labels,cells=load_arrays(out)
    pops=dict(np.load(out/'arrays/populations.npz',allow_pickle=False))
    policies=dict(np.load(out/'arrays/policies.npz',allow_pickle=False))
    plan=read_json(out/'plan/analysis_plan.json')
    r=config['bootstrap']['replicates']; block=config['bootstrap']['checkpoint_replicates']
    boot=out/'bootstrap';boot.mkdir(exist_ok=True)
    identity={'plan_digest':plan['digest'],'derived_inputs':read_json(out/'metrics_complete.json')['outputs'],
              'source':source_identity(),'config_digest':digest_json(config)}
    ident=digest_json(identity)
    if (boot/'identity.json').exists() and read_json(boot/'identity.json')['digest']!=ident:
        raise ValueError('Bootstrap code/input identity changed; preserve and explicitly version affected results')
    write_json(boot/'identity.json',{**identity,'digest':ident})
    repmask=arrays['representatives']; weights_cache={}
    def weights(kind,n):
        if kind not in weights_cache or weights_cache[kind].shape[0]<n:
            weights_cache[kind]=(representative_weights(arrays['y'][repmask],n,seed=config['bootstrap']['seed']) if kind=='rep' else cluster_weights(arrays['patient_keys'],n,seed=config['bootstrap']['seed']))
        return weights_cache[kind]
    contrasts=[]; intervals=[]; replicates_manifest=[]
    points=pd.read_csv(out/'tables/per_seed_metrics.csv')
    for pop,mask in pops.items():
        y=arrays['y'][mask]
        if int(y.sum())<10 or int(len(y)-y.sum())<10:
            replicates_manifest.append({'population':pop,'status':'descriptive_only_sparse','accepted':0})
            continue
        kind='all' if pop=='all_records' else 'rep'
        within=np.ones(mask.sum(),bool) if kind=='all' else mask[repmask]
        selected=[i for i,c in enumerate(cells) if pop=='representative' or(c['family']=='E1' and c['method'] in CORE)]
        specs=definitions(cells) if pop=='representative' else [
            {**s,'multiplicity_family':'descriptive','primary':False} for s in
            [definitions(cells)[0],next(x for x in definitions(cells) if x['contrast_id']=='M_MINUS_C_BCE')]]
        slug=pop.replace('/','__'); popdir=boot/slug;popdir.mkdir(exist_ok=True)
        all_metrics={}; total=0
        for start in range(0,config['bootstrap']['max_candidate_draws'],block):
            stop=start+block
            w=weights(kind,max(r,stop))[start:stop][:,within]
            for i in selected:
                c=cells[i]; path=popdir/f'{c["cell_id"]}__{start:06d}.npz'
                check=path.with_suffix('.json')
                if path.exists() and check.exists():
                    saved=read_json(check)
                    if saved['identity']!=ident or saved['sha256']!=sha256_file(path):
                        raise ValueError('Invalid bootstrap checkpoint')
                    vals=dict(np.load(path,allow_pickle=False))
                else:
                    vals=weighted_metric_batches(y,arrays['logits'][i,mask],w,
                        decisions=arrays['decisions'][i,mask],probabilities=arrays['probabilities'][i,mask])
                    if c['family']=='E1' and c['method'] in CORE:
                        for cap in (10,20):
                            suffix='records' if kind=='all' else 'representatives'
                            d=policies[f'{c["cell_id"]}__{cap}__{suffix}'][mask]
                            tp=w[:,(y==1)&d].sum(axis=1,dtype=float); npos=w[:,y==1].sum(axis=1,dtype=float)
                            flag=w[:,d].sum(axis=1,dtype=float)
                            with np.errstate(divide='ignore',invalid='ignore'):
                                vals[f'cap{cap}_sensitivity']=tp/npos; vals[f'cap{cap}_ppv']=tp/flag
                    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**vals);os.replace(tmp,path)
                    write_json(check,{'identity':ident,'sha256':sha256_file(path),'first_candidate':start,'last_candidate_exclusive':stop})
                for metric,v in vals.items():
                    all_metrics.setdefault((i,metric),[]).append(v)
            total=stop
            write_json(out/'bootstrap_progress.json',{'at':utcnow(),'population':pop,'candidates':total,'target_valid':r})
            if stop<r: continue
            joined={k:np.concatenate(v) for k,v in all_metrics.items()}
            pending=False
            for spec in specs:
                metrics=['pauc'] if spec['multiplicity_family'] not in ('primary','descriptive') else (SCORES+CAPS if spec['contrast_id'] in ('PRIMARY_M_MINUS_BSTAR','M_MINUS_C_BCE') else ['pauc'])
                for metric in metrics:
                    termids=[i for i in selected if arm(cells[i]) in spec['coefficients']]
                    if any((i,metric) not in joined for i in termids):continue
                    matrix=np.full((total,len(cells)),np.nan)
                    for i in termids: matrix[:,i]=joined[i,metric]
                    dist=contrast_values(matrix,cells,spec['coefficients'])
                    if np.isfinite(dist).sum()<r:

                        original=points[(points.population==pop)&points.cell_id.isin([cells[i]['cell_id'] for i in termids])]
                        mname=metric.split('_',1)[1] if metric.startswith('cap') else metric
                        policy='global_'+metric.split('_',1)[0] if metric.startswith('cap') else 'validation_threshold'
                        pvals=original[(original.metric==mname)&(original.policy==policy)].value
                        if len(pvals) and pvals.notna().all():pending=True
            if not pending:break
        joined={k:np.concatenate(v) for k,v in all_metrics.items()}
        for spec in specs:
            metrics=['pauc'] if spec['multiplicity_family'] not in ('primary','descriptive') else (SCORES+CAPS if spec['contrast_id'] in ('PRIMARY_M_MINUS_BSTAR','M_MINUS_C_BCE') else ['pauc'])
            for metric in metrics:
                terms=[i for i in selected if arm(cells[i]) in spec['coefficients']]
                if any((i,metric) not in joined for i in terms):continue
                matrix=np.full((total,len(cells)),np.nan)
                for i in terms:matrix[:,i]=joined[i,metric]
                distribution=contrast_values(matrix,cells,spec['coefficients'])
                valid=np.flatnonzero(np.isfinite(distribution))[:r]
                d=distribution[valid]
                mname=metric.split('_',1)[1] if metric.startswith('cap') else metric
                policy='global_'+metric.split('_',1)[0] if metric.startswith('cap') else 'validation_threshold'
                p=points[(points.population==pop)&(points.metric==mname)&(points.policy==policy)].set_index('cell_id').value
                vec=np.array([p.get(c['cell_id'],np.nan) for c in cells])
                estimate=float(contrast_values(vec,cells,spec['coefficients']))
                k=spec['family_size']; enough=len(d)==r
                lo,hi=np.quantile(d,[.025,.975],method='linear') if enough else (np.nan,np.nan)
                slo,shi=np.quantile(d,[.025/k,1-.025/k],method='linear') if enough else (np.nan,np.nan)
                row={'contrast_id':spec['contrast_id'],'population':pop,'metric':metric,'estimate':estimate,
                    'ci_low':lo,'ci_high':hi,'simultaneous_low':slo,'simultaneous_high':shi,
                    'multiplicity_family':('descriptive' if spec['multiplicity_family']=='primary' and metric!='pauc' else spec['multiplicity_family']),'family_size':k,
                    'valid_replicates':len(d),'rejected_replicates':int((~np.isfinite(distribution[:valid[-1]+1])).sum()) if len(valid) else total,
                    'candidates_computed':total,'status':'complete' if enough else 'undefined_or_insufficient_valid_replicates',
                    'conditionality':'fixed fitted models; conditional on valid draws; representative draws fix overall OMI prevalence; fixed capacity decisions'}
                contrasts.append(row)
                np.savez_compressed(popdir/f'contrast__{spec["contrast_id"]}__{metric}.npz',candidate_ids=valid,values=d)
        for i in selected:
            for metric in SCORES+CAPS:
                if (i,metric) not in joined:continue
                vals=joined[i,metric]; valid=np.flatnonzero(np.isfinite(vals))[:r]
                if len(valid)==r:
                    lo,hi=np.quantile(vals[valid],[.025,.975])
                    intervals.append({'population':pop,'cell_id':cells[i]['cell_id'],'metric':metric,'ci_low':lo,'ci_high':hi,'valid_replicates':r})
        replicates_manifest.append({'population':pop,'status':'computed','candidates':total,'shared_stream':kind,
            'accepted_required':r,'patient_order_digest':digest_json(arrays['patient_keys'][repmask if kind=='rep' else np.ones(len(repmask),bool)].tolist())})
        pd.DataFrame(contrasts).to_csv(out/'tables/contrasts.csv',index=False)
        print(f'Completed uncertainty: {pop}; {total} candidate draws',flush=True)
    pd.DataFrame(intervals).to_csv(out/'tables/per_seed_intervals.csv',index=False)
    write_json(boot/'replicate_manifest.json',{'identity':identity,'populations':replicates_manifest,'replicates':r})
    primary=np.load(boot/'representative/contrast__PRIMARY_M_MINUS_BSTAR__pauc.npz')['values']
    write_json(boot/'monte_carlo_diagnostic.json',{'prefixes':{str(n):np.quantile(primary[:n],[.025,.975]).tolist() for n in (5000,7500,10000)},
        'batches':[np.quantile(v,[.025,.975]).tolist() for v in np.array_split(primary,5)],'interpretation':'numerical endpoint variation only; final interval uses all10000'})

def verify_stage(config,out, *, write_receipts=True):
    c=pd.read_csv(out/'tables/contrasts.csv');p=pd.read_csv(out/'tables/per_seed_metrics.csv')
    manifest=read_json(out/'bootstrap/replicate_manifest.json')
    frozen_boot=read_json(out/'bootstrap/identity.json')
    expected_identity={k:v for k,v in frozen_boot.items() if k!='digest'}
    plan=read_json(out/'plan/analysis_plan.json')
    if manifest['identity']!=expected_identity or digest_json(expected_identity)!=frozen_boot['digest']:
        raise ValueError('Final bootstrap manifest identity mismatch')
    if expected_identity['plan_digest']!=plan['digest'] or expected_identity['config_digest']!=digest_json(config):
        raise ValueError('Bootstrap plan/config identity mismatch')
    if expected_identity['derived_inputs']!=read_json(out/'metrics_complete.json')['outputs']:
        raise ValueError('Bootstrap derived-input identity mismatch')
    events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines() if line.strip()]
    complete_boot=[e for e in events if e['stage']=='bootstrap' and e['status']=='completed']
    if not complete_boot or complete_boot[-1]['source']!=expected_identity['source']:
        raise ValueError('Missing matching completed bootstrap execution')
    population_table=pd.read_csv(out/'tables/populations.csv')
    if {x['population'] for x in manifest['populations']}!=set(population_table.population):
        raise ValueError('Bootstrap population matrix incomplete')
    required_secondary={('PRIMARY_M_MINUS_BSTAR',metric) for metric in SCORES+CAPS}|{('M_MINUS_C_BCE',metric) for metric in SCORES+CAPS}
    for pop in population_table.loc[population_table.ci_eligible,'population']:
        seen=c[c.population==pop]
        if not required_secondary.issubset(set(zip(seen.contrast_id,seen.metric))):
            raise ValueError('Missing required secondary comparison: '+pop)
        if ((seen.valid_replicates!=10000)&seen.estimate.notna()).any():
            raise ValueError('Defined required comparison has incomplete uncertainty: '+pop)
    primary=c[(c.contrast_id=='PRIMARY_M_MINUS_BSTAR')&(c.population=='representative')&(c.metric=='pauc')]
    if len(primary)!=1 or primary.iloc[0].valid_replicates!=10000:raise ValueError('Incomplete primary inference')
    if p[p.population=='representative'].cell_id.nunique()!=81:raise ValueError('Incomplete point matrix')
    required={d['contrast_id'] for d in definitions(read_json(out/'arrays/identity.json')['cells'])}
    if set(c[(c.population=='representative')&(c.metric=='pauc')].contrast_id)!=required:raise ValueError('Incomplete contrast matrix')
    index=[]
    for path in sorted((out/'tables').glob('*.csv')):
        index.append({'path':str(path.relative_to(out)),'sha256':sha256_file(path),'bytes':path.stat().st_size,'stage':'metrics/bootstrap/report'})
    existing_index = out/'evidence_index.json'
    if existing_index.exists():
        historical = read_json(existing_index)
        if historical.get('plan_digest') != plan['digest']:
            raise ValueError('Historical evidence index plan mismatch')
        for entry in historical['tables']:
            path = out/entry['path']
            if not path.is_file() or sha256_file(path) != entry['sha256']:
                raise ValueError('Historical evidence table integrity mismatch: '+entry['path'])


    if write_receipts:


        if not (out/'evidence_index.json').exists():
            write_json(out/'evidence_index.json',{'plan_digest':plan['digest'],'tables':index,'source':source_identity()})
        if not (out/'numerical_completion.json').exists():
            completion = read_json(out/'completion.json') if (out/'completion.json').exists() else {}
            write_json(out/'numerical_completion.json',{'at':utcnow(),
                'status':completion.get('status','NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING'),
                'point_cells':81,'contrast_rows':len(c),'required_primary_family_contrasts':len(required),
                'primary_replicates':10000})
    print(primary.to_json(orient='records'),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/public_omi_analysis_v1.json')
    parser.add_argument('stage',choices=['intake','freeze-plan','metrics','bootstrap','report','verify'])
    args=parser.parse_args();config=read_json(ROOT/args.config);out=ROOT/config['output_root'];out.mkdir(parents=True,exist_ok=True)
    with (out/'coordinator.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another analysis stage owns the coordinator lock')
        lock.seek(0);lock.truncate();lock.write(json.dumps({'pid':os.getpid(),'started':utcnow(),'stage':args.stage}));lock.flush()
        event={'stage':args.stage,'started_at_utc':utcnow(),'source':source_identity(),'pid':os.getpid()}
        append_jsonl(out/'events.jsonl',{**event,'status':'running'})
        t=time.monotonic()
        reused=False
        try:
            if args.stage not in ('intake','freeze-plan'):
                plan=read_json(out/'plan/analysis_plan.json')
                allowed_source=plan['source']
                for amendment in sorted((out/'plan/code_amendments').glob('*.json')):
                    change=read_json(amendment)
                    if change['previous_source']!=allowed_source or change['plan_digest']!=plan['digest']:
                        raise ValueError('Broken analysis-code amendment chain')
                    allowed_source=change['new_source']
                if plan['config']!=config or allowed_source!=source_identity():
                    raise ValueError('Frozen plan/config/source mismatch; record an explicit analysis-code amendment before reuse')
                manifest=read_json(out/'inputs/manifest.json')
                if plan['input_manifest_digest']!=manifest['digest']:
                    raise ValueError('Frozen input manifest mismatch')
                for f in manifest['input_files']:
                    if sha256_file(ROOT/f['path'])!=f['sha256']:
                        raise ValueError('Original input changed after intake')
                if args.stage in ('bootstrap','report','verify') or (out/'metrics_complete.json').exists():
                    completed=read_json(out/'metrics_complete.json')
                    for rel,expected in completed['outputs'].items():
                        if sha256_file(out/rel)!=expected:
                            raise ValueError('Derived metric input changed: '+rel)
            if args.stage=='intake':intake(config,out)
            elif args.stage=='freeze-plan':freeze_plan(config,out)
            elif args.stage=='metrics':metrics_stage(config,out)
            elif args.stage=='bootstrap':reused=bool(bootstrap_stage(config,out))
            elif args.stage=='report':
                from .reporting import report
                report(config,out)
            elif args.stage=='verify':verify_stage(config,out)
        except BaseException as exc:
            append_jsonl(out/'events.jsonl',{**event,'status':'failed','error':str(exc),'elapsed_seconds':time.monotonic()-t})
            raise
        append_jsonl(out/'events.jsonl',{**event,'status':'reused' if reused else 'completed','elapsed_seconds':time.monotonic()-t,'finished_at_utc':utcnow()})

if __name__=='__main__':main()
