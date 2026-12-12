#!/usr/bin/env python

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'src'))
from ecg_public_selection_analysis_v8 import intake
from ecg_public_selection_analysis_v8.statistics import cell_points
from ecg_smart_attenuation_analysis_v5.pipeline import reference

ROOT = R/'artifacts/public_selection_analysis/v8_diabetes_a2'
OUT = R/'docs/results/public_selection_v8_diabetes_a2_analysis'
A2 = R/'artifacts/public_selection/v8_diabetes_numerical_sensitivity_a2'
CONFIG = R/'configs/public_selection_analysis_v8.json'
PLAN = R/'docs/superpowers/plans/2026-12-05-codex-diabetes-a2-numerical-impact.md'
METRICS = ['pauc','ap','auroc','bce','brier']
sha = intake.sha
read = intake.read

def write(p, x, exclusive=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x' if exclusive else 'w') as f:
        json.dump(x, f, indent=2, allow_nan=False)
        f.write('\n')

def authenticate():
    manifest = read(R/'docs/results/public_selection_v8_diabetes_a2/ANALYSIS_INPUTS.json')
    for name in ['a2_arm_references','a2_profile_references','artifact_index','original_arm_references','training_freeze']:
        item=manifest[name]; assert sha(R/item['path'])==item['sha256'], name
    index=read(R/manifest['artifact_index']['path'])
    assert index['n']==len(index['artifacts'])==4149
    assert len({e['path'] for e in index['artifacts']})==4149
    for e in index['artifacts']:
        p=(R/e['path']).resolve(); assert p.is_relative_to(A2.resolve()),p
        assert sha(p)==e['sha256'] and p.stat().st_size==e['bytes'],p
    completion=read(A2/'seal/gen_1/completion.json')
    assert sha(A2/'seal/gen_1/completion.json')==manifest['completion_sha256']
    assert completion['index_sha256']==manifest['artifact_index']['sha256']
    assert sha(A2/'seal/gen_1/verification.json')==completion['verification_sha256']
    old=read(CONFIG)
    for p,h in old['source_bindings'].items(): assert sha(R/p)==h,p
    return manifest,old

def freeze():
    manifest,old=authenticate()
    originals=read(R/'artifacts/public_selection_analysis/v8/ANALYSIS_FREEZE.json')['sources']
    for p,h in originals.items():assert sha(R/p)==h,p
    bindings={**originals, str(PLAN.relative_to(R)):sha(PLAN),str(Path(__file__).resolve().relative_to(R)):sha(Path(__file__)),
              'docs/results/public_selection_v8_diabetes_a2/ANALYSIS_INPUTS.json':sha(R/'docs/results/public_selection_v8_diabetes_a2/ANALYSIS_INPUTS.json')}
    write(ROOT/'FREEZE.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sources':bindings,
          'a2_manifest':manifest,'source_commit':'8512135','new_fits':0,'new_model_inference':0,
          'scope':'all original arms, deterministic numerical sensitivity; no new resampling'},True)
    print('FROZEN',sha(ROOT/'FREEZE.json'),flush=True)

def aggregate(t):
    keys=['family','arm','view','metric']

    f=t.groupby(keys+['repeat','fold'],as_index=False)[['original','a2']].mean()
    rp=f.groupby(keys+['repeat'],as_index=False)[['original','a2']].mean()
    return rp.groupby(keys,as_index=False)[['original','a2']].mean()

def run():
    f=read(ROOT/'FREEZE.json')
    for p,h in f['sources'].items():assert sha(R/p)==h,p
    manifest,config=authenticate()
    write(ROOT/'OUTCOME_OPENING.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'freeze_sha256':sha(ROOT/'FREEZE.json'),'description':'A2 outcome join, historical outcomes already known'},True)
    cells,groups,inventory=intake.load_lane(config,'diabetes')
    refs=pd.read_csv(R/manifest['a2_arm_references']['path'],dtype=str,keep_default_na=False)
    oldrefs=pd.read_csv(R/manifest['original_arm_references']['path'],dtype=str,keep_default_na=False)
    lookup={(r['context_id'],r['arm']):r for r in refs.to_dict('records')}
    oldlookup={(r['context_id'],r['arm']):r for r in oldrefs.to_dict('records')}
    assert len(lookup)==450 and set(lookup)==set(oldlookup)
    keys=pd.read_parquet(R/'artifacts/public_selection/v8/intake/diabetes/private/cohort.parquet',columns=['row_key']).row_key.astype(str).to_numpy()
    profiles=pd.read_csv(R/manifest['a2_profile_references']['path'],dtype=str,keep_default_na=False)
    assert len(profiles)==335
    profile_changes=[]
    for r in profiles.to_dict('records'):
        npth,opth=R/r['path'],R/r['original_prediction_path']
        assert sha(npth)==r['sha256'] and sha(opth)==r['original_prediction_sha256']
        n,o=pd.read_parquet(npth),pd.read_parquet(opth)
        assert np.array_equal(n.row_key,o.row_key) and np.array_equal(n.raw,o.raw)
        assert n.policy_positive.dtype==bool and np.array_equal(n.policy_positive,n.calibrated>=float(r['cutoff_repr']))
        profile_changes.append({'context':r['ctx'],'profile':r['profile_id'],
            'max_probability_change':float(np.max(np.abs(n.calibrated-o.calibrated))),
            'policy_changes':int(np.sum(n.policy_positive!=o.policy_positive))})
    new=[]; loss_bounds=[]
    for c in cells:
        key=c['context'],c['arm'];ref=lookup[key];old=oldlookup[key]
        assert ref['original_prediction_path']==old['prediction_path'] and ref['original_prediction_sha256']==old['prediction_sha256']
        assert ref['profile_key']==old['profile_key'] and ref['status']=='complete'
        raw,cal,dec=intake._predictions(config,ref,keys[c['rows']])
        assert np.array_equal(raw,c['raw']) and np.array_equal(dec,c['decisions'])
        new.append({**c,'raw':raw,'calibrated':cal,'decisions':dec})
        for view,p in [('raw',raw),('calibrated',cal)]:
            q=np.clip(c[view],1e-15,1-1e-15);pclip=np.clip(p,1e-15,1-1e-15);y=c['y']
            lold=-(y*np.log(q)+(1-y)*np.log1p(-q));lnew=-(y*np.log(pclip)+(1-y)*np.log1p(-pclip))
            loss_bounds.append({'context':c['context'],'arm':c['arm'],'view':view,
                'bce_max_row_change':float(np.max(np.abs(lnew-lold))),
                'brier_max_row_change':float(np.max(np.abs((p-y)**2-(c[view]-y)**2)))})
    points_old=cell_points(cells);points_new=cell_points(new)
    rows=[];max_reference=0.
    for old,newp,oc,nc in zip(points_old,points_new,cells,new):
        assert np.array_equal(old['policy'],newp['policy'],equal_nan=True)
        for view in ['raw','calibrated']:
            for p,cell in [(old,oc),(newp,nc)]:
                err=float(np.max(np.abs(p['metric_'+view]-reference(cell['y'],cell[view]))))
                max_reference=max(max_reference,err);assert err<=1e-10
            for j,m in enumerate(METRICS):
                rows.append({**{k:old[k] for k in ['context','family','repeat','fold','half','arm']},
                  'view':view,'metric':m,'original':old['metric_'+view][j],'a2':newp['metric_'+view][j]})
    t=pd.DataFrame(rows);t['delta']=t.a2-t.original;assert len(t)==4500
    agg=aggregate(t);agg['delta']=agg.a2-agg.original
    previous=pd.read_csv(R/'artifacts/public_selection_analysis/v8/diabetes/tables/arm_metrics.csv',float_precision='round_trip')
    joined=agg.merge(previous,on=['family','arm','view','metric'],validate='one_to_one')
    assert len(joined)==200
    max_previous=float(np.max(np.abs(joined.original-joined.point)));assert max_previous<=1e-12
    contrast=[];relative=[]
    for fam in ['full','half']:
        for view in ['raw','calibrated']:
            for ca,co in config['lanes']['diabetes']['contrasts']:
                for m in METRICS:
                    def get(arm):return agg[(agg.family==fam)&(agg.view==view)&(agg.metric==m)&(agg.arm==arm)].iloc[0]
                    a,b=get(ca),get(co);x=a.original-b.original;z=a.a2-b.a2
                    contrast.append({'family':fam,'view':view,'candidate':ca,'comparator':co,'metric':m,'original':x,'a2':z,'delta':z-x})
                    if m=='bce':
                        relold=100*x/b.original;relnew=100*z/b.a2
                        relative.append({'family':fam,'view':view,'candidate':ca,'comparator':co,'original_relative_percent':relold,'a2_relative_percent':relnew,'delta_percentage_points':relnew-relold})
    OUT.mkdir(parents=True,exist_ok=True)
    for name,table in [('cell_metrics',t),('arm_metrics',agg),('contrasts',pd.DataFrame(contrast)),('relative_bce',pd.DataFrame(relative)),('profile_changes',pd.DataFrame(profile_changes)),('loss_change_bounds',pd.DataFrame(loss_bounds))]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    summary={'status':'DETERMINISTIC_ANALYSIS_COMPLETE','freeze_sha256':sha(ROOT/'FREEZE.json'),
       'inventory':inventory,'profile_count':335,'cells':450,'cell_metric_pairs':4500,'arm_metric_pairs':200,'contrast_pairs':360,
       'source_payload_files_authenticated':4149,'all_selected_profiles_unchanged':True,'raw_scores_identical':True,
       'policy_decision_changes':sum(x['policy_changes'] for x in profile_changes),
       'max_probability_change':max(x['max_probability_change'] for x in profile_changes),
       'max_cell_metric_change':t.groupby('metric').delta.apply(lambda x:float(np.max(np.abs(x)))).to_dict(),
       'max_arm_metric_change':agg.groupby('metric').delta.apply(lambda x:float(np.max(np.abs(x)))).to_dict(),
       'max_contrast_change':pd.DataFrame(contrast).groupby('metric').delta.apply(lambda x:float(np.max(np.abs(x)))).to_dict(),
       'max_reference_error':max_reference,'max_original_aggregate_reproduction_error':max_previous,
       'uniform_absolute_bce_arm_change_bound':max(x['bce_max_row_change'] for x in loss_bounds),
       'uniform_absolute_brier_arm_change_bound':max(x['brier_max_row_change'] for x in loss_bounds),
       'new_fits':0,'new_model_inference':0,'new_resampling':0,
       'qualification':'Original gate remains failed; A2 converged with disclosed 38 real prefreeze solves.'}
    write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','run']);args=p.parse_args()
    (freeze if args.mode=='freeze' else run)()
