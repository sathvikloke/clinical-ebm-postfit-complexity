
from __future__ import annotations
import hashlib, json, platform, time
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from .statistics import compute

REPO=Path(__file__).resolve().parents[2]
CONFIG=REPO/'configs/smart_attenuation_analysis_v5.json'
NAMES=['pauc','ap','auroc','bce','brier']
RATES=['sensitivity','specificity','ppv','npv','flagged_fraction']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def utc():return datetime.now(timezone.utc).isoformat()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write(p,x,exclusive=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w') as f:json.dump(clean(x),f,indent=2,allow_nan=False);f.write('\n')

def require(v,msg):
    if not v:raise ValueError(msg)

def runtime():
    return {'python':platform.python_version(),**{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','pyarrow']}}

def paths():
    c=read(CONFIG);return c,REPO/c['source_root'],REPO/c['output_root']

def source_files():
    return [CONFIG,REPO/'docs/superpowers/plans/2026-11-29-codex-smart-attenuation-analysis-v5.md',REPO/'scripts/smart_attenuation_analysis_v5.py',REPO/'src/ecg_smart_analysis_v4/metrics.py',*sorted((REPO/'src/ecg_smart_attenuation_analysis_v5').glob('*.py')),*sorted((REPO/'tests').glob('test_smart_attenuation_analysis_v5*.py'))]

def freeze():
    c,s,o=paths()
    for path,digest in [(s/'freezes/F2.json',c['source_F2_sha256']),(REPO/c['groups_path'],c['groups_sha256']),(REPO/c['splits_path'],c['splits_sha256']),(REPO/'configs/smart_interaction_attenuation_v5.json',c['source_config_sha256']),(REPO/'docs/superpowers/plans/2026-11-29-claude-smart-attenuation-v5.md',c['source_master_sha256'])]:require(sha(path)==digest,f'input hash {path}')
    require((o/'verification/synthetic_tests.json').exists(),'synthetic receipt missing')
    require(read(o/'verification/synthetic_tests.json')['exit_code']==0,'synthetic tests did not pass')
    f={'created_utc':utc(),'exposure':c['exposure'],'config':c,'runtime':runtime(),'sources':{str(p.relative_to(REPO)):sha(p) for p in source_files()},'source_package':{n:sha(s/n) for n in ['ARTIFACT_INDEX.json','freezes/F2.json','completion.json','intake/expected_graph.json','intake/control_inventory.jsonl']},'synthetic_receipt_sha256':sha(o/'verification/synthetic_tests.json'),'source_integrity_sha256':sha(o/'verification/source_integrity_independent.json')}
    write(o/'ANALYSIS_FREEZE.json',f,exclusive=True);print('ANALYSIS_FREEZE',sha(o/'ANALYSIS_FREEZE.json'),flush=True)

def check_freeze():
    c,s,o=paths();f=read(o/'ANALYSIS_FREEZE.json')
    require(f['runtime']==runtime(),'runtime drift')
    for p,h in f['sources'].items():require(sha(REPO/p)==h,'source drift '+p)
    for p,h in f['source_package'].items():require(sha(s/p)==h,'package drift '+p)
    for k in ['groups','splits']:require(sha(REPO/c[k+'_path'])==c[k+'_sha256'],k+' input drift')
    require(sha(o/'verification/source_integrity_independent.json')==f['source_integrity_sha256'],'independent integrity receipt drift')
    index=read(s/'ARTIFACT_INDEX.json')
    require(index['n']==3121 and len(index['artifacts'])==3121,'sealed index count')
    for item in index['artifacts']:
        p=s/item['path'];require(p.resolve().is_relative_to(s.resolve()),'index path escapes source')
        require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'sealed member drift '+item['path'])
    for line in (s/'intake/control_inventory.jsonl').read_text().splitlines():
        item=json.loads(line);require(sha(REPO/item['predictions_path'])==item['predictions_sha256'],'historical control drift')
    return c,s,o

def reference(y,p,w=None):
    if w is None:w=np.ones(len(y))
    use=np.asarray(w)>0;y=np.asarray(y)[use];p=np.asarray(p)[use];w=np.asarray(w)[use]
    if len(y)==0:return np.full(5,np.nan)
    rank=[np.nan]*3
    if len(np.unique(y))==2:rank=[roc_auc_score(y,p,sample_weight=w,max_fpr=.1),average_precision_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w)]
    return np.array(rank+[log_loss(y,np.clip(p,1e-15,1-1e-15),sample_weight=w,labels=[0,1]),brier_score_loss(y,p,sample_weight=w)])

def discrepancy(a,b,message):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    require(a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)),message+' undefined mismatch')
    good=~np.isnan(a);require(np.isfinite(a[good]).all() and np.isfinite(b[good]).all(),message+' nonfinite')
    error=float(np.max(abs(a[good]-b[good]))) if good.any() else 0.
    require(error<=1e-10,message);return error

def policy_reference(y,d,w):
    tp=float(w[(y==1)&d].sum());fp=float(w[(y==0)&d].sum());tn=float(w[(y==0)&~d].sum());fn=float(w[(y==1)&~d].sum())
    return np.array([a/b if b else np.nan for a,b in [(tp,tp+fn),(tn,tn+fp),(tp,tp+fp),(tn,tn+fn),(tp+fp,tp+fp+tn+fn)]])

def rate_counts(y,d):
    return {'tp':int(np.sum((y==1)&d)),'fp':int(np.sum((y==0)&d)),'tn':int(np.sum((y==0)&~d)),'fn':int(np.sum((y==1)&~d))}

def load(c,s,o):
    graph=read(s/'intake/expected_graph.json');controls=[json.loads(l) for l in (s/'intake/control_inventory.jsonl').read_text().splitlines()]
    expected_parents=[f'full/r{r}/f{f}' for r in c['repeats'] for f in c['folds']]+[f'half/r{r}/f{f}/h{h}' for r in c['repeats'] for f in c['folds'] for h in [0,1]]
    require(set(graph['parents'])==set(expected_parents) and len(graph['parents'])==45,'config-derived parent matrix')
    expected_arms={pid+'::'+arm for pid in expected_parents for arm in c[pid.split('/')[0]+'_arms']}
    pkeys=['COMMON/alpha_1p0']+[basis+'/alpha_'+a for basis in ['RAW','PURE'] for a in ['0p0','0p25','0p5','0p75']]
    require(set(graph['arm_cells'])==expected_arms and set(graph['profiles'])=={pid+'::'+pk for pid in expected_parents for pk in pkeys},'config-derived graph matrix')
    ctl={(v['context'],v['arm']):v for v in controls};require(len(ctl)==105,'control identities')
    g=pd.read_parquet(REPO/c['groups_path']).sort_values('row_index');require(np.array_equal(g.row_index,np.arange(c['record_count'])),'global group rows')
    groups=g.group.to_numpy();require(len(np.unique(groups))==c['vector_groups'],'group count')
    splits=pd.read_parquet(REPO/c['splits_path']);labels=np.full(len(g),-1,dtype=np.int8)
    cells=[];profiles=[];points=[];policy=[];support=[];seen=[];profiles_seen=[];input_hashes={}
    aliases=pd.read_csv(s/'tables/arm_alias.csv',keep_default_na=False).set_index(['context','arm'])
    for pid in graph['parents']:
        fam,rr,ff,*hh=pid.split('/');r=int(rr[1:]);fold=int(ff[1:]);half=int(hh[0][1:]) if hh else None
        d=s/'private/parents'/pid;rec=read(d/'evaluation_receipt.json');f=read(d/'parent_freeze.json')
        for name,key in [('parent_freeze.json','parent_freeze_sha256'),('profile_predictions.parquet','profile_predictions_sha256'),('eval_labels.parquet','eval_labels_sha256'),('support_mask.parquet','support_mask_sha256'),('eval_components.parquet','eval_components_sha256')]:
            digest=sha(d/name);require(digest==rec[key],pid+' '+name+' hash');input_hashes[str((d/name).relative_to(REPO))]=digest
        lab=pd.read_parquet(d/'eval_labels.parquet').sort_values('row_index');rows=lab.row_index.to_numpy(dtype=np.int64);require(np.isin(lab.label.to_numpy(),[0,1]).all(),pid+' malformed original labels');y=lab.label.to_numpy(dtype=np.int8)
        expected=np.sort(splits[(splits['repeat']==r)&(splits.fold==fold)&(splits.outer_role=='outer_eval')].row_index.to_numpy())
        require(np.array_equal(rows,expected),pid+' outer partition mismatch');require(np.isin(y,[0,1]).all(),pid+' labels')
        require(((labels[rows]==-1)|(labels[rows]==y)).all(),pid+' inconsistent labels');labels[rows]=y
        mask=pd.read_parquet(d/'support_mask.parquet').sort_values('row_index');require(np.array_equal(mask.row_index,rows),pid+' mask alignment')
        off=mask.off_support_any.to_numpy(dtype=bool);support.append({'context':pid,'family':fam,'repeat':r,'fold':fold,'half':half,'n':len(y),'events':int(y.sum()),'off_support':int(off.sum()),'off_events':int(y[off].sum())})
        pred=pd.read_parquet(d/'profile_predictions.parquet');require(not pred.duplicated(['profile_key','row_index']).any(),pid+' duplicate profiles')
        base={'context':pid,'family':fam,'repeat':r,'fold':fold,'half':half,'rows':rows,'y':y,'off_support':off}
        pmap={}
        for pk in f['profiles']:
            q=pred[pred.profile_key==pk].sort_values('row_index');require(np.array_equal(q.row_index,rows),pid+pk+' rows')
            require(np.array_equal(q.off_support_any.to_numpy(bool),off),pid+pk+' support flags')
            item={**base,'arm':'PROFILE::'+pk,'raw':q.raw.to_numpy(),'calibrated':q.calibrated.to_numpy(),'decisions':q.policy_positive.to_numpy(bool),'cutoff':float(f['profiles'][pk]['cutoff'])}
            validate(item);pmap[pk]=item;profiles.append(item);profiles_seen.append(pid+'::'+pk)
        require(len(pmap)==9,pid+' profile count')
        mapping={'GLOBAL':'COMMON/alpha_1p0','RAW_ZERO':'RAW/alpha_0p0','PURE_ZERO':'PURE/alpha_0p0','RAW_ADAPT':f['selection']['RAW']['selected_profile'],'PURE_ADAPT':f['selection']['PURE']['selected_profile']}
        for arm in c[fam+'_arms']:
            if arm in mapping:
                pk=mapping[arm];item={**pmap[pk],'arm':arm};require(aliases.loc[(pid,arm),'target']==pid+'::'+pk,'alias mismatch')
            else:
                v=ctl[(pid,arm)];p=REPO/v['predictions_path'];require(sha(p)==v['predictions_sha256'],'control hash');input_hashes[str(p.relative_to(REPO))]=sha(p)
                q=pd.read_parquet(p).sort_values('row_index');require(np.array_equal(q.row_index,rows),'control rows')
                require(aliases.loc[(pid,arm),'target']==v['predictions_path'],'control alias')
                item={**base,'arm':arm,'raw':q.raw.to_numpy(),'calibrated':q.calibrated.to_numpy(),'decisions':q.policy_positive.to_numpy(bool),'cutoff':float(v['cutoff'])};validate(item)
            cells.append(item);seen.append(pid+'::'+arm)
    require(set(seen)==set(graph['arm_cells']) and len(seen)==330,'exact logical matrix')
    require(set(profiles_seen)==set(graph['profiles']) and len(profiles_seen)==405,'exact profile matrix')
    require((labels>=0).all() and labels.sum()==c['event_count'],'global outcome coverage')
    for collection,table,key in [(cells,'arm_metrics','arm'),(profiles,'profile_metrics','profile_key')]:
        producer=pd.read_csv(s/'tables'/f'{table}.csv').set_index(['context',key,'view','metric'])
        require(not producer.index.duplicated().any(),'duplicate producer metrics')
        maxerr=0.;checks=0
        for x in collection:
            meta={k:x[k] for k in ['context','family','repeat','fold','half','arm']}
            for view in c['views']:
                values=reference(x['y'],x[view]);identity=x['arm'].removeprefix('PROFILE::') if key=='profile_key' else x['arm']
                for k,v in zip(NAMES,values):
                    pv=float(producer.loc[(x['context'],identity,view,k),'value']);error=abs(v-pv)
                    require(error<=c['verification']['point_vs_producer_abs'],f'point mismatch {meta} {view} {k}: {error}');maxerr=max(maxerr,error);checks+=1
                    points.append({**meta,'view':view,'metric':k,'value':v,'n':len(x['y']),'events':int(x['y'].sum())})
            policy.append({**meta,'cutoff':x['cutoff'],**rate_counts(x['y'],x['decisions'])})
        write(o/'verification'/f'{table}_reference.json',{'checks':checks,'max_abs_error':maxerr,'reference':'independent sklearn saved-probability calculation','passed':True})
    source_policy=pd.read_csv(s/'tables/policy_counts.csv').set_index(['context','arm'])
    require(len(source_policy)==735 and not source_policy.index.duplicated().any(),'policy matrix')
    policy_checks=0;policy_maxerr=0.
    for row in policy:
        old=source_policy.loc[(row['context'],row['arm'])]
        for k in ['tp','fp','tn','fn']:
            require(int(old[k])==row[k],'policy count mismatch');policy_checks+=1
        tp,fp,tn,fn=[row[k] for k in ['tp','fp','tn','fn']]
        rates=[tp/(tp+fn) if tp+fn else np.nan,tn/(tn+fp) if tn+fp else np.nan,tp/(tp+fp) if tp+fp else np.nan,tn/(tn+fn) if tn+fn else np.nan,(tp+fp)/(tp+fp+tn+fn)]
        for k,value in zip(RATES,rates):
            expected=float(old[k]);require((np.isnan(expected) and np.isnan(value)) or abs(expected-value)<=1e-10,'policy rate mismatch');policy_checks+=1
            if np.isfinite(value):policy_maxerr=max(policy_maxerr,abs(expected-value))
    write(o/'verification/policy_reference.json',{'checks':policy_checks,'max_abs_error':policy_maxerr,'passed':True})
    source_sub=pd.read_csv(s/'tables/subgroup_metrics.csv').set_index(['context','arm','population','view','metric'])
    subgroup_checks=0;subgroup_maxerr=0.
    for x in cells:
        for pop,mask in [('all_active',~x['off_support']),('off_support',x['off_support'])]:
            yy=x['y'][mask];eligible=int(yy.sum())>=20 and int((1-yy).sum())>=20
            for view in c['views']:
                vals=reference(yy,x[view][mask]) if eligible else np.full(5,np.nan)
                for metric,value in zip(NAMES,vals):
                    expected=float(source_sub.loc[(x['context'],x['arm'],pop,view,metric),'value'])
                    require((np.isnan(expected) and np.isnan(value)) or abs(expected-value)<=1e-10,'subgroup mismatch');subgroup_checks+=1
                    if np.isfinite(value):subgroup_maxerr=max(subgroup_maxerr,abs(expected-value))
    write(o/'verification/subgroup_reference.json',{'checks':subgroup_checks,'max_abs_error':subgroup_maxerr,'passed':True,'no_new_subgroups':True})
    pd.DataFrame(points).to_csv(o/'tables/point_metrics.csv',index=False)
    pd.DataFrame(policy).to_csv(o/'tables/policy_counts.csv',index=False)
    pd.DataFrame(support).to_csv(o/'tables/support.csv',index=False)
    write(o/'verification/intake.json',{'passed':True,'logical_cells':len(cells),'profiles':len(profiles),'records':len(g),'events':int(labels.sum()),'groups':len(np.unique(groups)),'input_hashes':input_hashes})
    return cells,profiles,groups,labels

def validate(x):
    require(len(np.unique(x['rows']))==len(x['rows']),'duplicate rows')
    for v in ['raw','calibrated']:require(np.isfinite(x[v]).all() and ((x[v]>=0)&(x[v]<=1)).all(),'invalid probabilities')
    require(np.isfinite(x['cutoff']),'invalid cutoff')
    require(np.array_equal(x['decisions'],x['calibrated']>=x['cutoff']),'frozen policy mismatch')

def band(point,values,c):
    a=np.asarray(values);ok=np.isfinite(a);n=int(ok.sum());q=np.quantile(a[ok],c['bootstrap']['quantiles'],method=c['bootstrap']['quantile_method']) if n>=c['bootstrap']['minimum_valid_draws'] else [np.nan,np.nan]
    return {'point':float(point),'band_lower':q[0],'band_upper':q[1],'valid_draws':n,'invalid_draws':len(a)-n,'band_status':'available' if n>=c['bootstrap']['minimum_valid_draws'] else 'insufficient_defined_draws'}

def summaries(result,c,o):
    absolute=[];contrasts=[];policies=[];repeat=[]
    for family in ['full','half']:
        arms=c[family+'_arms'];pairs=[(a,b) for a,b in c['contrasts'] if a in arms and b in arms]
        for view in c['views']:
            P={a:np.stack([result['metric_point'][(family,r,a,view)] for r in c['repeats']]) for a in arms}
            D={a:np.stack([result['metric_draws'][(family,r,a,view)] for r in c['repeats']],axis=1) for a in arms}
            for a in arms:
                for i,k in enumerate(NAMES):
                    absolute.append({'family':family,'arm':a,'view':view,'metric':k,**band(P[a][:,i].mean(),D[a][:,:,i].mean(axis=1),c)})
                    for z,r in enumerate(c['repeats']):repeat.append({'family':family,'arm':a,'view':view,'metric':k,'repeat':r,'point':P[a][z,i]})
            for a,b in pairs:
                for i,k in enumerate(NAMES):contrasts.append({'family':family,'candidate':a,'comparator':b,'view':view,'metric':k,**band((P[a][:,i]-P[b][:,i]).mean(),(D[a][:,:,i]-D[b][:,:,i]).mean(axis=1),c)})
        for a,b in pairs:
            pa=np.mean([result['policy_point'][(family,r,a)] for r in c['repeats']],axis=0);pb=np.mean([result['policy_point'][(family,r,b)] for r in c['repeats']],axis=0)
            da=np.mean([result['policy_draws'][(family,r,a)] for r in c['repeats']],axis=0);db=np.mean([result['policy_draws'][(family,r,b)] for r in c['repeats']],axis=0)
            for i,k in enumerate(RATES):policies.append({'family':family,'candidate':a,'comparator':b,'metric':k,**band(pa[i]-pb[i],da[:,i]-db[:,i],c)})
    gp=np.mean([result['metric_point'][('full',r,'GLOBAL','calibrated')][3] for r in c['repeats']]);pp=np.mean([result['metric_point'][('full',r,'PURE_ADAPT','calibrated')][3] for r in c['repeats']])
    gd=np.mean([result['metric_draws'][('full',r,'GLOBAL','calibrated')][:,3] for r in c['repeats']],axis=0);pd_=np.mean([result['metric_draws'][('full',r,'PURE_ADAPT','calibrated')][:,3] for r in c['repeats']],axis=0)
    write(o/'tables/primary_relative_bce.json',{'definition':'(GLOBAL-PURE_ADAPT)/GLOBAL','unit':'fraction',**band((gp-pp)/gp,(gd-pd_)/gd,c),'interval_label':c['interval_label']})
    for name,rows in [('arm_bands',absolute),('contrast_bands',contrasts),('policy_contrast_bands',policies),('repeat_points',repeat)]:pd.DataFrame(rows).to_csv(o/'tables'/f'{name}.csv',index=False)
    require(len(contrasts)==190 and len(policies)==95,'summary coverage')
    src=pd.read_csv(REPO/c['source_root']/'tables/contrasts.csv');src=src[src.level=='overall']
    maxerr=0
    for x in contrasts:
        q=src[(src.family==x['family'])&(src.a==x['candidate'])&(src.b==x['comparator'])&(src.view==x['view'])&(src.metric==x['metric'])]
        require(len(q)==1,'producer contrast identity');err=abs(float(q.iloc[0]['diff'])-x['point']);require(err<=1e-10,'aggregate contrast mismatch');maxerr=max(maxerr,err)
    write(o/'verification/aggregation.json',{'comparisons':190,'max_abs_error':maxerr,'passed':True})

def stability(cells,c,s,o):
    rows=[];lookup={(x['repeat'],x['fold'],x['half'],x['arm']):x for x in cells if x['family']=='half'}
    source=pd.read_csv(s/'tables/half_agreement.csv').set_index(['repeat','fold','arm']);maxerr=0;checks=0
    for r in c['repeats']:
        for f in c['folds']:
            for arm in c['half_arms']:
                a,b=lookup[(r,f,0,arm)],lookup[(r,f,1,arm)];require(np.array_equal(a['rows'],b['rows']),'half alignment')
                x={'repeat':r,'fold':f,'arm':arm,'n':len(a['rows']),'policy_agreement':float(np.mean(a['decisions']==b['decisions']))}
                for view in c['views']:
                    x['spearman_'+view]=float(spearmanr(a[view],b[view]).statistic);x['mean_abs_diff_'+view]=float(np.mean(abs(a[view]-b[view])))
                for k in ['policy_agreement','spearman_raw','spearman_calibrated','mean_abs_diff_raw','mean_abs_diff_calibrated']:
                    e=discrepancy(x[k],float(source.loc[(r,f,arm),k]),'stability mismatch');maxerr=max(maxerr,e);checks+=1
                rows.append(x)
    pd.DataFrame(rows).to_csv(o/'tables/half_stability.csv',index=False)
    write(o/'verification/stability.json',{'checks':checks,'max_abs_error':maxerr,'passed':True})

def run():
    c,s,o=check_freeze();require(not (o/'completion.json').exists(),'analysis already completed; do not overwrite')
    for d in ['tables','verification','private']: (o/d).mkdir(parents=True,exist_ok=True)
    started=time.monotonic();write(o/'RUN_STARTED.json',{'utc':utc(),'freeze_sha256':sha(o/'ANALYSIS_FREEZE.json')},exclusive=True)
    cells,profiles,groups,labels=load(c,s,o);print('INTAKE AND 7350 POINT CHECKS COMPLETE',flush=True)
    stability(cells,c,s,o)
    last=[-1]
    def progress(done,total):
        if done%8==0 or done==total:print(f'BOOTSTRAP {done}/{total} elapsed={time.monotonic()-started:.1f}s',flush=True)
    result=compute(cells,groups,draws=c['bootstrap']['draws'],seed=c['bootstrap']['seed'],chunk_size=c['bootstrap']['chunk_size'],progress=progress)
    summaries(result,c,o)

    unique,inverse=np.unique(groups,return_inverse=True);rng=np.random.default_rng(c['bootstrap']['seed']);maxerr=0.;checks=0
    policy_checks=0;policy_maxerr=0.
    for draw in [-1,*range(c['verification']['weighted_reference_draws'])]:
        weights=np.ones(len(groups),dtype=int) if draw==-1 else np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique))[inverse]
        acc={};pacc={}
        for x in cells:
            for view in c['views']:
                key=(x['family'],x['repeat'],x['arm'],view)
                v=reference(x['y'],x[view],weights[x['rows']]);acc.setdefault(key,[]).append(v)
            key=(x['family'],x['repeat'],x['arm']);pacc.setdefault(key,[]).append(policy_reference(x['y'],x['decisions'],weights[x['rows']]))
        for key,vals in acc.items():
            expected=np.mean(vals,axis=0);actual=result['metric_point'][key] if draw==-1 else result['metric_draws'][key][draw]
            err=discrepancy(expected,actual,'weighted independent metric mismatch');maxerr=max(maxerr,err);checks+=5
        for key,vals in pacc.items():
            expected=np.mean(vals,axis=0);actual=result['policy_point'][key] if draw==-1 else result['policy_draws'][key][draw]
            err=discrepancy(expected,actual,'weighted independent policy mismatch');policy_maxerr=max(policy_maxerr,err);policy_checks+=5
    write(o/'verification/weighted_reference.json',{'metric_checks':checks,'policy_checks':policy_checks,'draws':3,'original_point_also_checked':True,'max_metric_abs_error':maxerr,'max_policy_abs_error':policy_maxerr,'passed':True,'reference':'Independent sklearn per-cell weighted scores and direct weighted confusion arithmetic, equal context means, independently replayed global RNG'})
    keys=sorted(result['metric_draws']);pkeys=sorted(result['policy_draws'])
    np.savez_compressed(o/'private/draws.npz',metrics=np.stack([result['metric_draws'][k] for k in keys]),policy=np.stack([result['policy_draws'][k] for k in pkeys]))
    write(o/'private/draw_keys.json',{'metrics':keys,'policy':pkeys})
    check_freeze()
    write(o/'completion.json',{'utc':utc(),'status':'NUMERICAL_ANALYSIS_COMPLETE_INTERPRETATION_PENDING','freeze_sha256':sha(o/'ANALYSIS_FREEZE.json'),'draws':c['bootstrap']['draws'],'weight_sha256':result['weight_sha256'],'elapsed_seconds':time.monotonic()-started,'record_count':len(groups),'events':int(labels.sum()),'groups':len(unique),'point_metric_checks':7350,'overall_contrast_bands':190,'policy_contrast_bands':95,'new_fits':0,'new_inference':0,'external_data_read':False,'interval_label':c['interval_label']},exclusive=True)
    print('NUMERICAL ANALYSIS COMPLETE',flush=True)
