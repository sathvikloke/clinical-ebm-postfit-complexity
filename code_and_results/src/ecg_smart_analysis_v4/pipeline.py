




from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss

from .metrics import METRIC_NAMES, prepare_scores, evaluate_prepared, evaluate_many, iter_cluster_bootstrap_weights

REPO = Path(__file__).resolve().parents[2]
PARENT = REPO / 'configs/smart_validation_analysis_v4.json'
EXECUTION = REPO / 'configs/smart_validation_v4.json'
DETAILS = REPO / 'configs/smart_validation_analysis_details_v4.json'
SOURCE = REPO / 'artifacts/smart_validation/v4'
OUT = REPO / 'artifacts/smart_validation_analysis/v4'
REVIEW = REPO / 'docs/results/SMART_V4_ANALYSIS_INTAKE_REVIEW_2026-11-29.md'
POLICY_NAMES = ('sensitivity', 'specificity', 'ppv', 'npv', 'flagged_fraction')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(clean(obj), indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    else:
        tmp = path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(payload)
        tmp.replace(path)


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def ordered(frame, n):
    require('external_row' in frame, 'missing external_row')
    require(np.array_equal(frame.external_row.to_numpy(), np.arange(n)), 'row universe or order differs')
    return frame


def inspect_inputs():

    cfg = read(EXECUTION)
    f0, f1, f2 = [read(SOURCE / 'freezes' / (x+'.json')) for x in ('F0','F1','F2')]
    require(sha(EXECUTION) == f1['config_sha256'], 'execution config differs from F1')
    require(sha(SOURCE/'freezes/F0.json') == f1['f0_sha256'], 'F0 mismatch')
    require(sha(SOURCE/'freezes/F1.json') == f2['f1_sha256'], 'F1 mismatch')
    require(sha(SOURCE/'ARTIFACT_INDEX.json') == f2['artifact_index_sha256'], 'index mismatch')
    idx = read(SOURCE/'ARTIFACT_INDEX.json')
    errors = []
    for e in idx['entries']:
        path = SOURCE/e['path']
        if not path.is_file() or sha(path) != e['sha256']:
            errors.append(e['path'])
    require(not errors, f'artifact hash mismatches: {errors[:8]}')
    external = REPO/cfg['data']['external']
    require(sha(external) == cfg['data']['external_sha256'], 'external source hash mismatch')
    require(sha(PARENT) == 'f1137b15014072572802cae2877cdb7e245d7cf04d75da773b216b1feff58719', 'parent analysis contract changed')
    inv = read(SOURCE/'external/export_inventory.json')
    require(inv['f1_sha256'] == sha(SOURCE/'freezes/F1.json'), 'export ancestry mismatch')
    expected = {(a['id'], r) for a in cfg['final_arms'] for r in cfg['repeats']}
    require({(e['arm'],e['repeat']) for e in inv['exports']} == expected and len(inv['exports']) == 24, 'export coverage')
    entries = {(e['arm'],e['repeat']):e for e in f1['inventory']}
    require(set(entries)==expected, 'F1 model coverage')
    n=cfg['data']['published_external_rows']
    flags=ordered(pd.read_parquet(SOURCE/inv['private_alignment']['overlap_flags']), n)
    masks=ordered(pd.read_parquet(SOURCE/inv['private_alignment']['support_masks']), n)
    require(not any('outcome' in c.lower() for c in flags.columns.union(masks.columns)), 'outcome-bearing metadata')
    for e in inv['exports']:
        p=SOURCE/e['path']
        require(sha(p)==f2['exports'][e['path']]==e['sha256'], 'export hash chain mismatch')
        frame=ordered(pd.read_parquet(p), n)
        require(list(frame.columns)==cfg['exports']['columns'], 'export schema mismatch')
        require(frame.arm.eq(e['arm']).all() and frame['repeat'].eq(e['repeat']).all(), 'arm identity mismatch')
        orig=entries[(e['arm'],e['repeat'])]
        for col in ('model_identity','model_sha256'):
            require(frame[col].eq(orig[col]).all(), f'{col} mismatch')
        require(frame.source_sha256.eq(cfg['data']['external_sha256']).all(), 'source identity')
        raw=frame.raw.to_numpy(); cal=frame.calibrated.to_numpy()
        require(np.isfinite(raw).all() and np.isfinite(cal).all(), 'nonfinite scores')
        require(((raw>=0)&(raw<=1)&(cal>=0)&(cal<=1)).all(), 'score bounds')
        reconstructed=expit(-(orig['calibration']['a_']*logit(np.clip(raw,1e-15,1-1e-15))+orig['calibration']['b_']))
        require(np.array_equal(cal,reconstructed), 'saved calibration formula mismatch')
        require(np.array_equal(frame.policy_positive.to_numpy(),cal>=orig['cutoff']), 'frozen threshold mismatch')
        for col in ('within_external_group_size','cross_derivation_overlap'):
            require(np.array_equal(frame[col].to_numpy(),flags[col].to_numpy()), 'flag alignment mismatch')
    require(np.array_equal(masks.age_lt65 | masks.age_ge65 | masks.age_missing, np.ones(n,dtype=bool)), 'age mask coverage')
    require(((masks[['age_lt65','age_ge65','age_missing']].sum(axis=1))==1).all(), 'age overlap')
    require((masks.full74_complete <= masks.compact25_complete).all(), 'missingness nesting')
    return {'utc':utc(),'outcome_values_read':False,'checked_index_entries':len(idx['entries']), 'exports':24,
            'rows':n,'F0':sha(SOURCE/'freezes/F0.json'),'F1':sha(SOURCE/'freezes/F1.json'),
            'F2':sha(SOURCE/'freezes/F2.json'),'source_sha256':sha(external),'status':'PASS'}


def runtime():
    dependency_files = sorted({inspect.getfile(inspect.unwrap(x)) for x in
        (roc_auc_score, average_precision_score, log_loss, brier_score_loss, np.quantile)})
    return {'python':platform.python_version(),'platform':platform.platform(),
            'packages':{n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','pyarrow')},
            'dependency_sources':{p:sha(p) for p in dependency_files},
            'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}


def freeze():
    require(not (OUT/'ANALYSIS_FREEZE.json').exists(), 'analysis already frozen; use run or inspect existing receipt')
    require(REVIEW.is_file(), 'intake/A1 review required before freeze')
    intake=inspect_inputs()
    write(OUT/'verification/intake.json',intake)
    paths=[PARENT,EXECUTION,DETAILS,REVIEW,*sorted((REPO/'src/ecg_smart_analysis_v4').glob('*.py')),
           REPO/'scripts/smart_validation_analysis_v4.py',*sorted((REPO/'tests').glob('test_smart_analysis_v4*.py')),
           OUT/'verification/intake.json',OUT/'verification/synthetic_tests.json']
    require(all(p.is_file() for p in paths), 'freeze source or synthetic receipt absent')
    bound={str(p.relative_to(REPO)):sha(p) for p in paths}
    write(OUT/'ANALYSIS_FREEZE.json',{'utc':utc(),'owner':'Codex','files':bound,'runtime':runtime(),
          'source_F2':intake['F2'],'analysis_contract_sha256':sha(PARENT),'outcome_values_read':False},exclusive=True)
    print(json.dumps({'phase':'ANALYSIS_FROZEN','sha256':sha(OUT/'ANALYSIS_FREEZE.json'),'outcomes_opened':False}),flush=True)


def verify_frozen():
    frozen=read(OUT/'ANALYSIS_FREEZE.json')
    for p,h in frozen['files'].items():
        require(sha(REPO/p)==h,f'analysis file changed: {p}')
    require(runtime()==frozen['runtime'],'runtime differs from analysis freeze')
    require(sha(SOURCE/'freezes/F2.json')==frozen['source_F2'],'source F2 changed')
    return frozen


def reference(y,p,w=None):
    if w is None: w=np.ones(len(y))
    present=np.dot(w,y)>0 and np.dot(w,1-y)>0
    if np.sum(w)==0: return np.full(5,np.nan)
    return np.array([roc_auc_score(y,p,max_fpr=.1,sample_weight=w) if present else np.nan,
       average_precision_score(y,p,sample_weight=w) if present else np.nan,
       roc_auc_score(y,p,sample_weight=w) if present else np.nan,
       log_loss(y,np.clip(p,1e-15,1-1e-15),sample_weight=w,labels=[0,1]),brier_score_loss(y,p,sample_weight=w)])


def policy_values(y, decisions, weights):

    w=np.atleast_2d(weights).astype(float)
    dec=np.asarray(decisions,dtype=float)
    if dec.ndim==1: dec=dec[None,:]
    tp=w@(dec*y).T; fp=w@(dec*(1-y)).T
    tn=w@((1-dec)*(1-y)).T; fn=w@((1-dec)*y).T
    with np.errstate(divide='ignore',invalid='ignore'):
        values=np.stack([tp/(tp+fn),tn/(tn+fp),tp/(tp+fp),tn/(tn+fn),(tp+fp)/(tp+fp+tn+fn)],axis=-1)
    return values,np.stack([tp,fp,tn,fn],axis=-1)


def interval_row(point, draws, key, invalid):
    valid=np.isfinite(draws)
    bad=np.flatnonzero(~valid)
    if len(bad): invalid[key]={'indices':bad.tolist(),'reason':'undefined metric denominator or missing repeat in resampled population'}
    count=int(valid.sum())
    lo,hi=np.quantile(draws[valid],[.025,.975],method='linear') if count else (np.nan,np.nan)
    return {'estimate':float(point),'ci_low':float(lo),'ci_high':float(hi),'valid_draws':count,
            'invalid_draws':int(len(draws)-count),'interval_valid':count>=9900,
            'interval_scope':'conditional_on_defined_draws; secondary intervals descriptive'}


def load_outcome_free_arrays():
    inv=read(SOURCE/'external/export_inventory.json')
    cfg=read(REPO/'configs/smart_validation_v4.json')
    arms=[e['id'] for e in cfg['final_arms']]; reps=cfg['repeats']
    order=[(a,r) for a in arms for r in reps]
    by={(e['arm'],e['repeat']):e for e in inv['exports']}
    frames=[pd.read_parquet(SOURCE/by[k]['path']) for k in order]
    p=np.stack([np.stack([f.raw.to_numpy(),f.calibrated.to_numpy()]) for f in frames])
    decisions=np.stack([f.policy_positive.to_numpy() for f in frames])
    flags=pd.read_parquet(SOURCE/inv['private_alignment']['overlap_flags'])
    m=pd.read_parquet(SOURCE/inv['private_alignment']['support_masks'])
    masks={'all':np.ones(len(m),dtype=bool),'no_derivation_overlap':~flags.cross_derivation_overlap.to_numpy(),
       'age_lt65':m.age_lt65.to_numpy(),'age_ge65':m.age_ge65.to_numpy(),'age_missing':m.age_missing.to_numpy(),
       'full_complete':m.full74_complete.to_numpy(),'full_missing':~m.full74_complete.to_numpy(),
       'compact_complete':m.compact25_complete.to_numpy(),'compact_missing':~m.compact25_complete.to_numpy()}
    return order,arms,reps,p,decisions,flags.vector_hash.to_numpy(),masks


def run():
    frozen=verify_frozen()
    require(not (OUT/'completion.json').exists(),'completed analysis exists; do not rerun to search for another outcome')
    inspect_inputs()
    cfg=read(REPO/'configs/smart_validation_v4.json'); contract=read(PARENT); detail=read(DETAILS)
    src=REPO/cfg['data']['external']; opening=OUT/'OUTCOME_OPENING.json'
    if opening.exists():
        previous=read(opening)
        require(previous['analysis_freeze_sha256']==sha(OUT/'ANALYSIS_FREEZE.json'),'resume requires identical analysis freeze')
    else:
        write(opening,{'utc_before_semantic_read':utc(),'owner':'Codex','analysis_freeze_sha256':sha(OUT/'ANALYSIS_FREEZE.json'),
          'F1_sha256':sha(SOURCE/'freezes/F1.json'),'F2_sha256':sha(SOURCE/'freezes/F2.json'),
          'source_sha256':sha(src),'analysis_contract_sha256':sha(PARENT),'analysis_details_sha256':sha(DETAILS),
          'operation':'parse only Outcome_Occlusion_MI then align by unchanged source row ordinal; no training',
          'prior_exposure':contract['exposure']},exclusive=True)
    with src.open(newline='') as f: header=next(csv.reader(f))
    require(header.count(cfg['data']['outcome'])==1,'outcome schema')
    labels=pd.read_csv(src,usecols=[cfg['data']['outcome']],dtype=str,keep_default_na=False,na_filter=False)
    yf=pd.to_numeric(labels[cfg['data']['outcome']],errors='raise').to_numpy(dtype=float)
    require(np.isfinite(yf).all() and np.isin(yf,[0,1]).all(),'invalid outcome values')
    y=yf.astype(np.int8)
    require(len(y)==3287 and int(y.sum())==209,'released population/event count mismatch; retain opening and investigate')
    order,arms,reps,pred,decisions,groups,masks=load_outcome_free_arrays()
    (OUT/'private').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'private/analysis_inputs.npz',labels=y,scores=pred,decisions=decisions,groups=groups.astype(str))
    eligible={}; aliases={}; support=[]
    for name in detail['population_order']:
        mask=np.asarray(masks[name],dtype=bool)
        n=int(mask.sum()); pos=int(y[mask].sum()); neg=n-pos
        ok=(pos>0 and neg>0) if name in ('all','no_derivation_overlap') else (pos>=20 and neg>=20)
        alias=next((k for k,v in eligible.items() if np.array_equal(mask,v)),None) if ok else None
        support.append({'population':name,'n':n,'events':pos,'nonevents':neg,'metrics_eligible':ok,'alias':alias,
                        'reason':None if ok else 'below prescribed original-population event/nonevent support'})
        if ok:
            if alias: aliases[name]=alias
            else: eligible[name]=mask
    nboot=contract['bootstrap']['draws']; points={}; policy_points={}; confusions={}; draws={}; policy_draws={}; prepared={}
    checks=[]
    for name,mask in eligible.items():
        yy=y[mask]
        prepared[name]=[[prepare_scores(yy,pred[j,v,mask]) for v in range(2)] for j in range(24)]
        points[name]=np.empty((24,2,5))
        for j in range(24):
            for v in range(2):
                val=evaluate_prepared(prepared[name][j][v])
                arr=np.array([np.nan if val[k] is None else val[k] for k in METRIC_NAMES])
                ref=reference(yy,pred[j,v,mask])
                require(np.allclose(arr,ref,atol=2e-10,rtol=1e-9,equal_nan=True),'point metric reference discrepancy')
                checks.append({'population':name,'arm':order[j][0],'repeat':order[j][1],'view':v,'max_abs_error':float(np.nanmax(np.abs(arr-ref)))})
                points[name][j,v]=arr
        po,co=policy_values(yy,decisions[:,mask],np.ones((1,len(yy))))
        policy_points[name]=po[0]; confusions[name]=co[0]
        draws[name]=np.empty((nboot,24,2,5)); policy_draws[name]=np.empty((nboot,24,5))
    wanted=set(detail['reference_draw_indices']); reference_draws={}; offset=0; drawhash=hashlib.sha256()
    for w in iter_cluster_bootstrap_weights(y,groups,n_draws=nboot,seed=contract['bootstrap']['seed'],chunk_size=detail['bootstrap_chunk_size']):
        size=len(w); drawhash.update(w.tobytes())
        for i in sorted(wanted.intersection(range(offset,offset+size))):reference_draws[i]=w[i-offset].copy()
        for name,mask in eligible.items():
            ww=w[:,mask]
            for j in range(24):
                for v in range(2):
                    draws[name][offset:offset+size,j,v]=evaluate_many(prepared[name][j][v],ww)
            policy_draws[name][offset:offset+size]=policy_values(y[mask],decisions[:,mask],ww)[0]
        offset+=size
        if offset%1024==0 or offset==nboot:
            write(OUT/'progress.json',{'utc':utc(),'phase':'bootstrap','draws_complete':offset,'draws_total':nboot})
            print(json.dumps({'phase':'bootstrap','draws':offset,'total':nboot}),flush=True)
    require(offset==nboot,'bootstrap count')
    for i,w in reference_draws.items():
        for j in range(24):
            for v in range(2):
                ref=reference(y,pred[j,v],w)
                arr=draws['all'][i,j,v]
                require(np.allclose(arr,ref,atol=2e-10,rtol=1e-9,equal_nan=True),'bootstrap reference discrepancy')
                checks.append({'population':'all','draw':i,'arm':order[j][0],'repeat':order[j][1],'view':v,'max_abs_error':float(np.nanmax(np.abs(arr-ref)))})
    for name in eligible:
        np.savez_compressed(OUT/f'private/bootstrap_{name}.npz',metrics=draws[name],policy=policy_draws[name])
    pairs=[('NAT_F_ADAPT','HGB4_F')]+[tuple(x.split(' (')[0].split(' vs ')) for x in contract['secondary']['comparisons']]
    modelrows=[]; meanrows=[]; contrastrows=[]; policyrows=[]; invalid={}
    for s in support:
        pop=s['population']
        if not s['metrics_eligible']:continue
        owner=aliases.get(pop,pop); pt=points[owner]; dr=draws[owner]; po=policy_points[owner]; pdra=policy_draws[owner]
        for j,(arm,rep) in enumerate(order):
            for v,view in enumerate(('raw','calibrated')):
                for mi,metric in enumerate(METRIC_NAMES):
                    key=f'{pop}:{arm}:{rep}:{view}:{metric}'
                    modelrows.append({'population':pop,'arm':arm,'repeat':rep,'view':view,'metric':metric,**interval_row(pt[j,v,mi],dr[:,j,v,mi],key,invalid)})
            counts=dict(zip(('tp','fp','tn','fn'),confusions[owner][j].astype(int)))
            for mi,metric in enumerate(POLICY_NAMES):
                policyrows.append({'population':pop,'arm':arm,'repeat':rep,'metric':metric,**counts,**interval_row(po[j,mi],pdra[:,j,mi],f'{pop}:{arm}:{rep}:policy:{metric}',invalid)})
        for ai,arm in enumerate(arms):
            js=np.arange(ai*3,ai*3+3)
            for v,view in enumerate(('raw','calibrated')):
                for mi,metric in enumerate(METRIC_NAMES):
                    meanrows.append({'population':pop,'arm':arm,'view':view,'metric':metric,**interval_row(pt[js,v,mi].mean(),dr[:,js,v,mi].mean(axis=1),f'{pop}:{arm}:mean:{view}:{metric}',invalid)})
            for mi,metric in enumerate(POLICY_NAMES):
                policyrows.append({'population':pop,'arm':arm,'repeat':'mean_of_three_rates','metric':metric,**interval_row(po[js,mi].mean(),pdra[:,js,mi].mean(axis=1),f'{pop}:{arm}:policymean:{metric}',invalid)})
        for a,b in pairs:
            ja=np.array([order.index((a,r)) for r in reps]); jb=np.array([order.index((b,r)) for r in reps])
            delta=pt[ja]-pt[jb]; bd=dr[:,ja]-dr[:,jb]
            for ri,rep in enumerate([*reps,'mean_of_three_differences']):
                pp=delta[ri] if ri<3 else delta.mean(axis=0)
                dd=bd[:,ri] if ri<3 else bd.mean(axis=1)
                for v,view in enumerate(('raw','calibrated')):
                    for mi,metric in enumerate(METRIC_NAMES):
                        primary=pop=='all' and a=='NAT_F_ADAPT' and b=='HGB4_F' and rep=='mean_of_three_differences' and view=='calibrated' and metric=='pauc'
                        row={'population':pop,'candidate':a,'comparator':b,'repeat':rep,'view':view,'metric':metric,'primary':primary,'direction_favors_candidate':'negative' if metric in ('bce','brier') else 'positive',**interval_row(pp[v,mi],dd[:,v,mi],f'{pop}:{a}-{b}:{rep}:{view}:{metric}',invalid)}
                        contrastrows.append(row)
    reliability=[]
    for j,(arm,rep) in enumerate(order):
        p=pred[j,1]; bins=np.minimum((p*10).astype(int),9)
        for bi in range(10):
            m=bins==bi
            reliability.append({'arm':arm,'repeat':rep,'bin':bi,'lower':bi/10,'upper':(bi+1)/10,'n':int(m.sum()),'events':int(y[m].sum()),'mean_score':float(p[m].mean()) if m.any() else None,'event_rate':float(y[m].mean()) if m.any() else None})
    tables={'support':support,'metrics_per_repeat':modelrows,'metrics_mean':meanrows,'contrasts':contrastrows,'policies':policyrows,'reliability':reliability}
    (OUT/'tables').mkdir(exist_ok=True)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(OUT/f'tables/{name}.csv',index=False)
    write(OUT/'verification/invalid_draws.json',invalid)
    write(OUT/'verification/reference_checks.json',{'status':'PASS','checks':len(checks),'max_abs_error':max(c['max_abs_error'] for c in checks),'records':checks})
    primary=next(r for r in contrastrows if r['primary'])
    decision='conditional_external_pauc_superiority_supported' if primary['interval_valid'] and primary['ci_low']>0 else ('conditional_external_pauc_inferiority' if primary['interval_valid'] and primary['ci_high']<0 else 'superiority_inconclusive')
    write(OUT/'primary_result.json',{'primary':primary,'decision':decision,'population':support[0],'limits':contract['bootstrap']['limits'],'no_equivalence_claim':True})
    index={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ('ARTIFACT_INDEX.json','completion.json','progress.json')}
    write(OUT/'ARTIFACT_INDEX.json',{'utc':utc(),'files':index})
    write(OUT/'completion.json',{'status':'ANALYSIS_COMPLETE_PENDING_INTERPRETIVE_REVIEW','utc':utc(),'rows':len(y),'events':int(y.sum()),'arms':8,'repeats':3,'exports':24,'bootstrap_draws':offset,'draw_weights_sha256':drawhash.hexdigest(),'populations':support,'table_rows':{k:len(v) for k,v in tables.items()},'primary_decision':decision,'reference_checks':len(checks),'analysis_freeze_sha256':sha(OUT/'ANALYSIS_FREEZE.json'),'artifact_index_sha256':sha(OUT/'ARTIFACT_INDEX.json'),'source_F2_sha256':frozen['source_F2'],'models_changed':False,'training_performed':False})
    print(json.dumps(clean({'phase':'COMPLETE','primary':primary,'decision':decision})),flush=True)
