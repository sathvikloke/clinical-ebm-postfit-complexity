
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from ecg_smart_attenuation_analysis_v5.pipeline import (
    write, read, sha, utc, runtime, reference, policy_reference, discrepancy, band, rate_counts)
from . import intake
from .statistics import compute, cell_points

REPO=Path(__file__).resolve().parents[2]
CONFIG=REPO/'configs/public_selection_analysis_v8.json'
METRICS=['pauc','ap','auroc','bce','brier']
RATES=['sensitivity','specificity','ppv','npv','flagged']

def config():
    return read(CONFIG)

def root(c):return REPO/c['output_root']

def source_paths(c):
    paths=[CONFIG,REPO/c['analysis_plan'],REPO/'scripts/public_selection_analysis_v8.py',
           REPO/'src/ecg_smart_analysis_v4/metrics.py',
           REPO/'src/ecg_smart_attenuation_analysis_v5/statistics.py',
           REPO/'src/ecg_smart_attenuation_analysis_v5/pipeline.py']
    paths+=list((REPO/'src/ecg_public_selection_analysis_v8').glob('*.py'))
    paths+=list((REPO/'tests').glob('test_public_selection_analysis_v8*.py'))
    return sorted(paths)

def freeze():
    c=config();o=root(c)
    assert not (o/'OUTCOME_OPENING.json').exists(),'outcomes already opened'
    t=read(o/'verification/synthetic_tests.json');assert t['exit_code']==0
    auth=intake.authenticate(c);write(o/'verification/source_authentication.json',auth)
    f={'utc':utc(),'config':c,'config_sha256':sha(CONFIG),'source_commit':c['source_commit'],
       'runtime':runtime(),'sources':{str(p.relative_to(REPO)):sha(p) for p in source_paths(c)},
       'authentication_sha256':sha(o/'verification/source_authentication.json'),
       'synthetic_receipt_sha256':sha(o/'verification/synthetic_tests.json'),
       'scientific_fits':0,'inference':0,'diabetes_disposition':c['diabetes_disposition']}
    write(o/'ANALYSIS_FREEZE.json',f,exclusive=True)
    print('FROZEN',sha(o/'ANALYSIS_FREEZE.json'),flush=True)

def check_freeze():
    c=config();o=root(c);f=read(o/'ANALYSIS_FREEZE.json')
    assert f['config_sha256']==sha(CONFIG) and f['runtime']==runtime(),'analysis config/runtime drift'
    for p,h in f['sources'].items():assert sha(REPO/p)==h,'analysis source drift '+p
    for p,h in c['source_bindings'].items():assert sha(REPO/p)==h,'input drift '+p
    assert sha(o/'verification/source_authentication.json')==f['authentication_sha256']
    assert sha(o/'verification/synthetic_tests.json')==f['synthetic_receipt_sha256']
    return c,o

def csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(path,index=False)

def independent_reference(cells,groups,result,seed):
    unique,inv=np.unique(groups,return_inverse=True);rng=np.random.default_rng(seed)
    maximum=0.;checks=0
    for draw in [-1,0,1,2]:
        w=np.ones(len(groups),dtype=int) if draw==-1 else np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique))[inv]
        acc={};pol={}
        for x in cells:
            for view in ['raw','calibrated']:
                k=(x['family'],x['repeat'],x['arm'],view)
                acc.setdefault(k,[]).append(reference(x['y'],x[view],w[x['rows']]))
            k=(x['family'],x['repeat'],x['arm']);pol.setdefault(k,[]).append(policy_reference(x['y'],x['decisions'],w[x['rows']]))
        for kind,d in [('metric',acc),('policy',pol)]:
            for k,vs in d.items():
                expected=np.mean(vs,axis=0)
                actual=result[kind+'_point'][k] if draw==-1 else result[kind+'_draws'][k][draw]
                maximum=max(maximum,discrepancy(expected,actual,'independent '+kind+' draw '+str(draw)))
                checks+=5
    return {'passed':True,'checks':checks,'weighted_draws':3,'original_points':True,'max_abs_error':maximum,
            'reference':'sklearn weighted metrics; direct policy counts; independently replayed shared group RNG; equal context means'}

def summarize(result,c,lane,out):
    lc=c['lanes'][lane];base={'dataset':lane,'evidence_status':lc['evidence_status']}
    arms=[];contrasts=[];relative=[];rep=[];pol=[];pcon=[];primary=[];changes=[]
    means={};drawmeans={}
    for fam in lc['families']:
        for view in c['views']:
            P={a:np.stack([result['metric_point'][fam,r,a,view] for r in c['repeats']]) for a in lc['arms']}
            D={a:np.stack([result['metric_draws'][fam,r,a,view] for r in c['repeats']],axis=1) for a in lc['arms']}
            for a in lc['arms']:
                means[fam,a,view]=P[a].mean(axis=0);drawmeans[fam,a,view]=D[a].mean(axis=1)
                for i,m in enumerate(METRICS):
                    arms.append({**base,'family':fam,'arm':a,'view':view,'metric':m,**band(P[a][:,i].mean(),D[a][:,:,i].mean(axis=1),c)})
                    for j,r in enumerate(c['repeats']):rep.append({**base,'family':fam,'repeat':r,'arm':a,'view':view,'metric':m,'point':P[a][j,i]})
            for a,b in lc['contrasts']:
                for i,m in enumerate(METRICS):
                    dif=P[a][:,i]-P[b][:,i];d=(D[a][:,:,i]-D[b][:,:,i]).mean(axis=1)
                    row={**base,'family':fam,'candidate':a,'comparator':b,'view':view,'metric':m,
                         'candidate_mean':P[a][:,i].mean(),'comparator_mean':P[b][:,i].mean(),
                         **{f'diff_r{r}':dif[j] for j,r in enumerate(c['repeats'])},
                         'favorable_repeats':int(np.sum(dif<0 if m in ['bce','brier'] else dif>0)),
                         **band(dif.mean(),d,c)}
                    contrasts.append(row)
                    pr=lc['primary']
                    if fam=='full' and (a,b,view,m)==(pr['candidate'],pr['comparator'],pr['view'],pr['metric']):primary.append(row)
                pa=P[a][:,3].mean();pb=P[b][:,3].mean();da=D[a][:,:,3].mean(axis=1);db=D[b][:,:,3].mean(axis=1)
                relative.append({**base,'family':fam,'candidate':a,'comparator':b,'view':view,'unit':'percent_candidate_minus_comparator',**band(100*(pa-pb)/pb,100*(da-db)/db,c)})
        for a in lc['arms']:
            p=np.mean([result['policy_point'][fam,r,a] for r in c['repeats']],axis=0)
            d=np.mean([result['policy_draws'][fam,r,a] for r in c['repeats']],axis=0)
            for i,m in enumerate(RATES):pol.append({**base,'family':fam,'arm':a,'metric':m,**band(p[i],d[:,i],c)})
        for a,b in lc['contrasts']:
            p=np.mean([result['policy_point'][fam,r,a]-result['policy_point'][fam,r,b] for r in c['repeats']],axis=0)
            d=np.mean([result['policy_draws'][fam,r,a]-result['policy_draws'][fam,r,b] for r in c['repeats']],axis=0)
            for i,m in enumerate(RATES):pcon.append({**base,'family':fam,'candidate':a,'comparator':b,'metric':m,**band(p[i],d[:,i],c)})
    if 'half' in lc['families']:
        for view in c['views']:
            for a,b in lc['contrasts']:
                p=(means['half',a,view]-means['half',b,view])-(means['full',a,view]-means['full',b,view])
                d=(drawmeans['half',a,view]-drawmeans['half',b,view])-(drawmeans['full',a,view]-drawmeans['full',b,view])
                for i,m in enumerate(METRICS):changes.append({**base,'candidate':a,'comparator':b,'view':view,'metric':m,**band(p[i],d[:,i],c)})
    for n,rows in [('arm_metrics',arms),('contrasts',contrasts),('relative_bce',relative),('repeat_metrics',rep),('policy_rates',pol),('policy_contrasts',pcon),('primary',primary),('half_minus_full_contrasts',changes)]:
        if rows:csv(out/'tables'/f'{n}.csv',rows)
    return {'arm_metric_summaries':len(arms),'contrast_metric_summaries':len(contrasts),'relative_bce_summaries':len(relative)}

def descriptives(cells,c,lane,out):
    rows=[];pol=[];maxerr=0.;checks=0
    for x,z in zip(cells,cell_points(cells)):
        meta={k:x[k] for k in ['context','family','repeat','fold','half','arm']}
        meta.update(dataset=lane,evidence_status=c['lanes'][lane]['evidence_status'],n=len(x['y']),events=int(x['y'].sum()))
        for view in c['views']:
            actual=z['metric_'+view];expected=reference(x['y'],x[view])
            maxerr=max(maxerr,discrepancy(actual,expected,'per-cell point'));checks+=5
            for i,m in enumerate(METRICS):rows.append({**meta,'view':view,'metric':m,'point':actual[i]})
        pol.append({**meta,**dict(zip(RATES,z['policy'])),**rate_counts(x['y'],x['decisions'])})
    csv(out/'tables/cell_metrics.csv',rows);csv(out/'tables/cell_policy.csv',pol)
    lookup={(x['repeat'],x['fold'],x['half'],x['arm']):x for x in cells if x['family']=='half'};agreement=[]
    for (r,f,h,a),x in lookup.items():
        if h!=0:continue
        y=lookup[r,f,1,a];row={'dataset':lane,'repeat':r,'fold':f,'arm':a,'n':len(x['y']),'policy_agreement':float(np.mean(x['decisions']==y['decisions']))}
        for view in c['views']:
            row['mean_abs_'+view]=float(np.mean(np.abs(x[view]-y[view])))
            row['spearman_'+view]=float(spearmanr(x[view],y[view]).statistic)
        agreement.append(row)
    if agreement:csv(out/'tables/half_agreement.csv',agreement)
    sp=Path(c['lanes'][lane]['references']).parent/'selectors.csv';sd=pd.read_csv(REPO/sp)
    sd['family']=sd['context_id'].str.split('/').str[1]
    freq=sd.groupby(['family','rule','selected_alpha'],dropna=False).size().reset_index(name='contexts');freq.insert(0,'dataset',lane)
    freq.to_csv(out/'tables/selector_frequency.csv',index=False)
    write(out/'verification/point_reference.json',{'passed':True,'checks':checks,'max_abs_error':maxerr})
    return len(rows)

def run_lane(lane):
    c,o=check_freeze();assert lane in c['lanes'];out=o/lane
    assert not (out/'completion.json').exists(),'lane analysis already completed; preserve it'
    auth=intake.authenticate(c)
    opening=REPO/c['outcome_opening_receipt']
    if not opening.exists():write(opening,{'utc':utc(),'evaluation_authorized':True,'config_sha256':sha(CONFIG),'analysis_freeze_sha256':sha(o/'ANALYSIS_FREEZE.json'),'lanes':list(c['lanes']),'description':'First evaluation join in this v8 analysis, not first historical public exposure'},exclusive=True)
    write(out/'RUN_STARTED.json',{'utc':utc(),'freeze_sha256':sha(o/'ANALYSIS_FREEZE.json'),'lane':lane},exclusive=True)
    start=time.monotonic();cells,groups,inventory=intake.load_lane(c,lane)
    write(out/'dataset_inventory.json',inventory)
    ncell=descriptives(cells,c,lane,out);print(lane,'POINTS',len(cells),'cells verified',flush=True)
    last=time.monotonic()
    def progress(done,total):
        nonlocal last
        if time.monotonic()-last>15 or done==total:
            print(lane,'DRAWS',done,'/',total,'elapsed',round(time.monotonic()-start,1),flush=True);last=time.monotonic()
    result=compute(cells,groups,lane=lane,draws=c['bootstrap']['draws'],seed=c['lanes'][lane]['seed'],chunk_size=c['bootstrap']['chunk_size'],progress=progress)
    counts=summarize(result,c,lane,out)
    verification=independent_reference(cells,groups,result,c['lanes'][lane]['seed']);write(out/'verification/weighted_reference.json',verification)
    keys=sorted(result['metric_draws']);pkeys=sorted(result['policy_draws']);(out/'private').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'private/draws.npz',metrics=np.stack([result['metric_draws'][k] for k in keys]),policy=np.stack([result['policy_draws'][k] for k in pkeys]))
    write(out/'private/draw_keys.json',{'metrics':keys,'policy':pkeys})
    check_freeze()
    write(out/'completion.json',{'utc':utc(),'lane':lane,'status':'NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING','evidence_status':c['lanes'][lane]['evidence_status'],'cells':len(cells),'cell_metric_values':ncell,**counts,'weight_sha256':result['weight_sha256'],'elapsed_seconds':time.monotonic()-start,'new_fits':0,'new_inference':0,'reference_pass':verification['passed'],'freeze_sha256':sha(o/'ANALYSIS_FREEZE.json')},exclusive=True)
    print(lane,'COMPLETE',round(time.monotonic()-start,1),'seconds',flush=True)

def collect():
    c,o=check_freeze();receipts=[read(o/l/'completion.json') for l in c['lanes']]
    for key,n in c['expected'].items():assert sum(d[key] for d in receipts)==n,(key,n)
    tracked=REPO/c['tracked_root'];(tracked/'tables').mkdir(parents=True,exist_ok=True)
    names=sorted({p.name for l in c['lanes'] for p in (o/l/'tables').glob('*.csv')})
    for name in names:
        frames=[pd.read_csv(o/l/'tables'/name,float_precision='round_trip') for l in c['lanes'] if (o/l/'tables'/name).exists()]
        pd.concat(frames,ignore_index=True).to_csv(tracked/'tables'/name,index=False)
    write(tracked/'dataset_inventory.json',{l:read(o/l/'dataset_inventory.json') for l in c['lanes']})
    write(tracked/'numerical_verification.json',{l:{'completion':read(o/l/'completion.json'),'point':read(o/l/'verification/point_reference.json'),'weighted':read(o/l/'verification/weighted_reference.json')} for l in c['lanes']})
    auth=intake.authenticate(c);write(o/'verification/final_source_authentication.json',auth)
    write(tracked/'analysis_receipt.json',{'utc':utc(),'status':'ALL_FOUR_NUMERICAL_MATRICES_COMPLETE_INTERPRETATION_PENDING','config_sha256':sha(CONFIG),'analysis_freeze_sha256':sha(o/'ANALYSIS_FREEZE.json'),'outcome_opening':read(o/'OUTCOME_OPENING.json'),'counts':c['expected'],'diabetes_disposition':c['diabetes_disposition'],'new_fits':0,'new_inference':0})
    print('ALL REQUIRED NUMERICAL TABLES COLLECTED',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','run','collect']);p.add_argument('--lane',choices=['smart_transport','ctg','arrhythmia','diabetes']);a=p.parse_args()
    if a.command=='freeze':freeze()
    elif a.command=='collect':collect()
    else:
        if not a.lane:p.error('--lane required')
        run_lane(a.lane)
