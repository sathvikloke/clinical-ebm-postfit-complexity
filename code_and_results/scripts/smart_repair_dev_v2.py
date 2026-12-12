#!/usr/bin/env python3





from __future__ import annotations
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import json
import multiprocessing as mp
import time
import traceback
import warnings
from pathlib import Path
import sys
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from interpret.utils import measure_interactions
from sklearn.model_selection import StratifiedGroupKFold
from ecg_smart_interactions.core import array_digest, runtime_identity
from ecg_smart_interactions.data import load_dataset, load_splits, outer_partition
from ecg_smart_interactions.estimators import (ebm_common, positive_proba, ebm_structure,
    ebm_reconstruct_check, fit_sigmoid, apply_sigmoid)
from ecg_smart_interactions.selectors import (PAIRS, normalize_fast, ranking_from_strength,
    group_subsample, fast_select, frequency_select, mean_rank_select)
from ecg_smart_interactions.cells import select_candidate
from ecg_smart_reciprocal.metrics import metric_values, design_threshold, apply_policy
CONFIG = REPO / 'configs/smart_repair_dev_v2.json'
EXPECTED_ROOT = 'artifacts/smart_interactions_diagnosis/2026-11-27/repair_dev_v2'
BASELINE_ARMS = ('C_EBM0', 'C_FAST10', 'C_FREQ10', 'C_MEAN10', 'C_HGB_NATIVE', 'F_HGB_NATIVE')
METRICS = ('pauc', 'ap', 'auroc', 'bce', 'brier')
PURPOSES = ('reference', 'subsample', 'subreference', 'learner', 'bag')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def seed(repeat, rows, purpose, index=0):
    if purpose not in PURPOSES: raise ValueError('unknown seed purpose')
    return int(digest(dict(campaign='smart_repair_dev_v2', repeat=int(repeat),
        rows=sorted(map(int, rows)), purpose=purpose, subsample_index=int(index)))[:8], 16)


def load_settings():
    cfg = read(CONFIG)
    if cfg['external_access'] is not False or cfg['output_root'] != EXPECTED_ROOT:
        raise ValueError('development-only output/access contract changed')
    if set(cfg['families']) != {'SHORT', 'REG'} or cfg['selectors'] != ['none', 'fast', 'freq', 'mean']:
        raise ValueError('unexpected experiment matrix')
    source = REPO / cfg['source_config']
    if source.resolve() != (REPO / 'configs/smart_interactions_v1.json').resolve():
        raise ValueError('unexpected source config')
    return cfg, read(source), REPO / cfg['output_root']


def identity(cfg, old):
    paths = [CONFIG, REPO / cfg['source_config'], Path(__file__),
        REPO / old['inputs']['derivation'], REPO / old['inputs']['feature_source'],
        REPO / old['inputs']['group_source'], REPO / old['inputs']['split_source']]
    paths += sorted((REPO / 'src/ecg_smart_interactions').glob('*.py'))
    paths += [REPO / 'src/ecg_smart_reciprocal' / x for x in ('data.py','metrics.py','common.py')]
    hashes = {str(p.relative_to(REPO)): filehash(p) for p in paths}
    rt = runtime_identity()
    for x in ('platform', 'interpret_location', 'threads'): rt.pop(x, None)
    if rt['interpret'] != '0.7.8' or rt['sklearn'] != '1.6.1':
        raise ValueError('pinned library versions differ')
    return {'hashes': hashes, 'runtime': rt, 'config': cfg, 'external_access': False}


def ensure_freeze(root, ident, create=False):
    p = root / 'freeze.json'
    if p.exists():
        saved = read(p)
        if saved['identity'] != ident or saved['identity_digest'] != digest(ident):
            raise ValueError('resume refused: immutable scientific identity differs')
    elif create:
        root.mkdir(parents=True, exist_ok=True)
        write(p, {'identity':ident, 'identity_digest':digest(ident),
                  'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    else: raise ValueError('no scientific freeze')
    return digest(ident)


def grouped_bags(y, groups, repeat, rows, count=4):

    y, groups, rows = np.asarray(y), np.asarray(groups), np.asarray(rows)
    if len(y) != len(groups) or len(y) != len(rows): raise ValueError('bag shape')
    bags = np.ones((len(y), count), dtype=np.int8)
    for b in range(count):
        cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed(repeat, rows, 'bag', b))
        tr, va = next(cv.split(np.zeros(len(y)), y, groups))
        if set(groups[tr]) & set(groups[va]): raise ValueError('bag group leakage')
        if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError('single-class internal bag')
        bags[va, b] = -1
    return bags


def build_model(old, cfg, family, params, pairs, model_seed, reference=False):
    common = ebm_common(old, 25)
    common.update(max_rounds=100, max_leaves=2, random_state=model_seed,
                  interactions=[tuple(p) for p in pairs] if pairs else 0)
    if family == 'REG': common.update(cfg['families'][family]['common_overrides'])
    if reference: common.update(cfg['families'][family]['reference'])
    else: common.update(params)
    return ExplainableBoostingClassifier(**common)


class BudgetExceeded(RuntimeError): pass


def event(root, payload):
    p = root / 'fit_events.jsonl'
    with p.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(payload, sort_keys=True) + '\n'); f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def fit_model(model, ds, rows, family, repeat, root, deadline, fit_id, kind):
    if time.time() >= deadline: raise BudgetExceeded('8-hour active execution cap reached')
    X, y = ds.matrix(rows, 'compact'), ds.labels(rows)
    bags = grouped_bags(y, ds.groups_of(rows), repeat, rows) if family == 'REG' else None
    t = time.perf_counter()
    event(root, {'event':'start','fit_id':fit_id,'kind':kind,'pid':os.getpid(),'utc':time.time()})
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            model.fit(X, y, **({'bags':bags} if bags is not None else {}))
        rec = {'fit_id':fit_id,'kind':kind,'rows_digest':array_digest(rows),
            'labels_digest':array_digest(y.astype(np.int8)), 'n':len(y), 'events':int(y.sum()),
            'seconds':time.perf_counter()-t, 'bags_digest':array_digest(bags) if bags is not None else None,
            'warnings':[str(w.message)[:300] for w in ws],
            'best_iteration':np.asarray(getattr(model,'best_iteration_',[])).tolist(),
            'native_bags':int(model.outer_bags),
            'bag_support':([{'bag':b,'train_rows':int((bags[:,b]==1).sum()),
                'validation_rows':int((bags[:,b]==-1).sum()),
                'train_events':int(y[bags[:,b]==1].sum()),
                'validation_events':int(y[bags[:,b]==-1].sum())} for b in range(bags.shape[1])] if bags is not None else [])}
        event(root, {'event':'complete','fit_id':fit_id,'kind':kind,'pid':os.getpid(),'seconds':rec['seconds'],'native_bags':int(model.outer_bags)})
        return rec
    except BaseException as exc:
        event(root, {'event':'failed','fit_id':fit_id,'kind':kind,'pid':os.getpid(),
                     'error':type(exc).__name__,'seconds':time.perf_counter()-t})
        raise


def context_identity(ds, rows, family, repeat, frozen):
    return dict(freeze=frozen,family=family,repeat=int(repeat),rows=array_digest(rows),
        labels=array_digest(ds.labels(rows).astype(np.int8)),groups=array_digest(ds.groups_of(rows)))


def screen(ds, old, cfg, rows, family, repeat, root, frozen, deadline):
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    ident = context_identity(ds, rows, family, repeat, frozen); key = digest(ident)
    path = root / 'screening' / key; path.mkdir(parents=True, exist_ok=True)
    with (path / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = path / 'manifest.json'
        if manifest.exists():
            m = read(manifest)
            if m['identity'] != ident: raise ValueError('screen identity mismatch')
            if any(filehash(path/f) != h for f,h in m['files'].items()): raise ValueError('screen hash mismatch')
            z = np.load(path / 'rankings.npz')
            return key, z['full_order'], list(z['sub_orders'])
        tries = sorted(path.glob('attempt_*'))
        if len(tries) >= cfg['operations']['max_attempts']: raise ValueError('screen attempt limit')
        attempt = path / f'attempt_{len(tries)+1:03d}'; attempt.mkdir()
        records=[]; strengths=[]; members={}; X=ds.matrix(rows,'compact'); y=ds.labels(rows)
        try:
            for b in range(-1,cfg['screening']['subsamples']):
                if b == -1: r=rows; purpose='reference'; si=0
                else:
                    mask=group_subsample(ds.groups_of(rows), y, seed(repeat,rows,'subsample',b), cfg['screening']['fraction'])
                    r=rows[mask];purpose='subreference';si=b
                members[f'rows_{b}']=r
                model=build_model(old,cfg,family,{},[],seed(repeat,r,purpose,si),True)
                fid=f'screen:{key}:attempt{len(tries)+1}:reference{b}'
                record=fit_model(model,ds,r,family,repeat,root,deadline,fid,'screen')
                scores=normalize_fast(measure_interactions(ds.matrix(r,'compact'),ds.labels(r),
                    interactions=list(PAIRS),init_score=model,feature_types=['continuous']*25,
                    max_interaction_bins=cfg['screening']['max_interaction_bins'],
                    min_samples_leaf=cfg['screening']['min_samples_leaf'],
                    min_hessian=cfg['screening']['min_hessian'],objective='log_loss'))
                record['nonzero_strengths']=int((scores>0).sum());records.append(record);strengths.append(scores)
                write(attempt/'fits.json',records)
            np.savez(attempt/'rankings.npz',full_strength=strengths[0],
                     full_order=ranking_from_strength(strengths[0]),
                     sub_strengths=np.vstack(strengths[1:]),
                     sub_orders=np.vstack([ranking_from_strength(s) for s in strengths[1:]]))
            np.savez(attempt/'members.npz',**members)

            for f in ('rankings.npz','members.npz'): os.replace(attempt/f,path/f)
            write(manifest, {'identity':ident,'key':key,'fits':records,'attempt':attempt.name,
                'files':{f:filehash(path/f) for f in ('rankings.npz','members.npz')}})
            z=np.load(path/'rankings.npz');return key,z['full_order'],list(z['sub_orders'])
        except BaseException as exc:
            write(attempt/'failure.json',{'error':repr(exc),'trace':traceback.format_exc()})
            raise


def selected_pairs(ds,old,cfg,rows,family,selector,repeat,root,frozen,deadline):
    if selector=='none': return [],None
    key,full,subs=screen(ds,old,cfg,rows,family,repeat,root,frozen,deadline)
    if selector=='fast': pairs=fast_select(full,cfg['k'])
    elif selector=='freq': pairs=frequency_select(subs,cfg['k'])[0]
    elif selector=='mean': pairs=mean_rank_select(subs,cfg['k'])[0]
    else: raise ValueError('unknown selector')
    return pairs,key


def fit_base(ds,old,cfg,rows,family,selector,params,repeat,root,frozen,deadline,fit_id,kind):
    rows=np.sort(np.asarray(rows,dtype=np.int64))
    pairs,key=selected_pairs(ds,old,cfg,rows,family,selector,repeat,root,frozen,deadline)
    model=build_model(old,cfg,family,params,pairs,seed(repeat,rows,'learner'))
    rec=fit_model(model,ds,rows,family,repeat,root,deadline,fit_id,'base')
    rec.update(kind=kind,pairs=[list(p) for p in pairs],screening_key=key,params=params)
    if not ebm_structure(model,25,pairs)['ok']: raise ValueError('model term structure differs')
    return model,rec


def completed_cell(path,expected):
    p=path/'completion.json'
    if not p.exists(): return None
    m=read(p)
    if m['identity'] != expected: raise ValueError('cell resume identity mismatch')
    d=path/m['attempt']
    if any(filehash(d/f)!=h for f,h in m['files'].items()): raise ValueError('cell artifact hash differs')
    return read(d/'result.json')


def run_cell(ds,splits,old,cfg,repeat,fold,family,selector,root,frozen,deadline):
    op=outer_partition(splits,repeat,fold); arm=f'{family}_{selector.upper()}'
    ident={'freeze':frozen,'repeat':repeat,'fold':fold,'family':family,'selector':selector,
           'train':array_digest(op.train),'eval':array_digest(op.eval)}
    path=root/'cells'/f'r{repeat}'/f'f{fold}'/arm;path.mkdir(parents=True,exist_ok=True)
    prior=completed_cell(path,ident)
    if prior is not None:return prior
    attempts=sorted(path.glob('attempt_*'))
    if len(attempts)>=cfg['operations']['max_attempts']:raise ValueError('cell attempt limit reached')
    attempt=path/f'attempt_{len(attempts)+1:03d}';attempt.mkdir()
    prefix=f'{repeat}:{fold}:{arm}:{attempt.name}'; traces=[]
    def dofit(rows,params,kind):
        model,rec=fit_base(ds,old,cfg,rows,family,selector,params,repeat,root,frozen,deadline,f'{prefix}:{kind}',kind)
        traces.append(rec);write(attempt/'fits.json',traces);return model
    try:
        scores=[]
        for ci,cand in enumerate(cfg['families'][family]['grid']):
            for j,(tr,va) in enumerate(op.inner):
                model=dofit(tr,cand,f'inner_{ci}_{j}')
                metrics=metric_values(ds.labels(va),positive_proba(model,ds.matrix(va,'compact')))
                scores.append(dict(candidate_position=ci,inner_fold=j,**metrics))
        inner=pd.DataFrame(scores);inner.to_csv(attempt/'inner_scores.csv',index=False)
        means=inner.groupby('candidate_position').agg(mean_pauc=('pauc','mean'),mean_ap=('ap','mean'),mean_bce=('bce','mean')).reset_index()
        position=select_candidate(means);params=cfg['families'][family]['grid'][position]
        pieces=[]
        for j,(tr,va) in enumerate(op.cal):
            model=dofit(tr,params,f'cal_{j}')
            pieces.append(pd.DataFrame({'row_index':va,'raw_oof':positive_proba(model,ds.matrix(va,'compact')),'cal_fold':j}))
        oof=pd.concat(pieces).sort_values('row_index').reset_index(drop=True)
        if not np.array_equal(oof.row_index.to_numpy(),op.train):raise ValueError('calibration row coverage')
        cal=fit_sigmoid(oof.raw_oof.to_numpy(),ds.labels(op.train))
        oof['calibrated_oof']=apply_sigmoid(cal,oof.raw_oof.to_numpy())[0]
        cutoff,_,policy=design_threshold(ds.labels(op.train),oof.calibrated_oof.to_numpy(),.9)
        oof.to_parquet(attempt/'calibration_oof.parquet',index=False)
        model=dofit(op.train,params,'final')
        raw=positive_proba(model,ds.matrix(op.eval,'compact')); calibrated=apply_sigmoid(cal,raw)[0]
        trp=positive_proba(model,ds.matrix(op.train,'compact'));trc=apply_sigmoid(cal,trp)[0]
        prediction=pd.DataFrame({'row_index':op.eval,'raw':raw,'calibrated':calibrated,'policy_positive':calibrated>=cutoff})
        prediction.to_parquet(attempt/'predictions.parquet',index=False)
        joblib.dump(model,attempt/'model.joblib')
        if not np.array_equal(positive_proba(joblib.load(attempt/'model.joblib'),ds.matrix(op.eval,'compact')),raw):
            raise ValueError('serialization mismatch')
        inter=[s for t,s in zip(model.term_features_,model.term_scores_) if len(t)==2]
        result={'arm':arm,'family':family,'selector':selector,'repeat':repeat,'fold':fold,
            'identity':ident,'selected_position':position,'selected_params':params,'pairs':traces[-1]['pairs'],
            'calibrator':cal,'cutoff':cutoff,'policy':apply_policy(ds.labels(op.eval),calibrated,cutoff),
            'train_policy':policy,'n_train':len(op.train),'train_events':int(ds.labels(op.train).sum()),
            'n_eval':len(op.eval),'eval_events':int(ds.labels(op.eval).sum()),
            'raw':metric_values(ds.labels(op.eval),raw),'calibrated':metric_values(ds.labels(op.eval),calibrated),
            'train_raw':metric_values(ds.labels(op.train),trp),'train_calibrated':metric_values(ds.labels(op.train),trc),
            'train_extreme_low_fraction':float(np.mean(trp<1e-4)),
            'nonzero_pairs':sum(bool(np.any(s!=0)) for s in inter),'n_pairs':len(inter),
            'best_iteration':np.asarray(getattr(model,'best_iteration_',[])).tolist(),
            'reconstruction_error':ebm_reconstruct_check(model,ds.matrix(op.eval,'compact')),
            'fits':len(traces),'seconds':sum(x['seconds'] for x in traces)}
        if len(traces)!=16:raise ValueError('wrong base-fit count')
        write(attempt/'result.json',result)
        fs=('result.json','fits.json','inner_scores.csv','calibration_oof.parquet','predictions.parquet','model.joblib')
        write(path/'completion.json',{'identity':ident,'attempt':attempt.name,'files':{f:filehash(attempt/f) for f in fs}})
        print(f'COMPLETE {arm} r{repeat} f{fold}',flush=True)
        return result
    except BaseException as exc:
        write(attempt/'failure.json',{'error':repr(exc),'trace':traceback.format_exc()})
        raise


def partition_worker(repeat,fold,frozen,deadline):
    cfg,old,root=load_settings()
    if ensure_freeze(root,identity(cfg,old)) != frozen: raise ValueError('worker identity differs from coordinator')
    ds=load_dataset(old);splits=load_splits(old,ds)
    errors=[]
    for family in cfg['families']:
        for selector in cfg['selectors']:
            try:run_cell(ds,splits,old,cfg,repeat,fold,family,selector,root,frozen,deadline)
            except BudgetExceeded as exc:return {'repeat':repeat,'fold':fold,'budget':str(exc),'errors':errors}
            except Exception as exc:

                try:run_cell(ds,splits,old,cfg,repeat,fold,family,selector,root,frozen,deadline)
                except Exception as retry: errors.append({'family':family,'selector':selector,'error':repr(retry)})
    return {'repeat':repeat,'fold':fold,'errors':errors}


def cell_paths(root): return sorted((root/'cells').glob('r*/f*/*/completion.json'))


def event_counts(root):
    p=root/'fit_events.jsonl';events=[]
    if p.exists():events=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    starts=[x for x in events if x['event']=='start'];done=[x for x in events if x['event']=='complete']
    return {'started':len(starts),'completed':len(done),
        'failed':sum(x['event']=='failed' for x in events),
        'base_completed':sum(x['kind']=='base' for x in done),
        'screen_completed':sum(x['kind']=='screen' for x in done),
        'native_bags_completed':sum(x.get('native_bags',0) for x in done)}


def status(root):
    completed=cell_paths(root)
    counts={f'{f}_{s.upper()}':0 for f in ('SHORT','REG') for s in ('none','fast','freq','mean')}
    for p in completed: counts[p.parent.name]+=1
    return {'completed_cells':len(completed),'expected_cells':120,'by_arm':counts,
            'screen_contexts':len(list((root/'screening').glob('*/manifest.json'))),
            'fit_events':event_counts(root),'external_access':False}


def baseline_rows(ds,op,arm):
    base=REPO/'artifacts/smart_interactions/v1/cells/E1'/f'r{op.repeat}'/f'f{op.fold}'/arm
    results=list(base.glob('*/attempt_*/result.json'))
    if len(results)!=1:raise ValueError(f'ambiguous baseline {arm} r{op.repeat}f{op.fold}')
    p=results[0];r=read(p);pred=pd.read_parquet(p.parent/'predictions.parquet').sort_values('row_index')
    if not np.array_equal(pred.row_index.to_numpy(),op.eval):raise ValueError('baseline row mismatch')
    if filehash(p.parent/'model.joblib')!=r['model_sha256']:raise ValueError('baseline model changed')
    out={'arm':'V1_'+arm,'repeat':op.repeat,'fold':op.fold,'baseline_result_sha256':filehash(p),
         'baseline_predictions_sha256':filehash(p.parent/'predictions.parquet')}
    for version in ('raw','calibrated'):
        out[version]=metric_values(ds.labels(op.eval),pred[version].to_numpy())
        if max(abs(out[version][m]-r['eval'][version][m]) for m in METRICS)>1e-10:
            raise ValueError('baseline saved metrics mismatch')
    return out


def aggregate(root,cfg,old):
    ds=load_dataset(old);splits=load_splits(old,ds);values=[];summary=[];baseline_provenance=[]
    for p in cell_paths(root):
        cm=read(p);r=read(p.parent/cm['attempt']/'result.json');summary.append(r)
        for v in ('raw','calibrated'):
            for m in METRICS:values.append({'arm':r['arm'],'repeat':r['repeat'],'fold':r['fold'],'view':v,'metric':m,'value':r[v][m],'source':'v2'})
    for repeat in cfg['repeats']:
        for fold in cfg['outer_folds']:
            op=outer_partition(splits,repeat,fold)
            for arm in BASELINE_ARMS:
                b=baseline_rows(ds,op,arm);baseline_provenance.append({k:v for k,v in b.items() if k not in ('raw','calibrated')})
                for v in ('raw','calibrated'):
                    for m in METRICS: values.append({'arm':b['arm'],'repeat':repeat,'fold':fold,'view':v,'metric':m,'value':b[v][m],'source':'frozen_v1'})
    t=root/'tables';t.mkdir(exist_ok=True)
    frame=pd.DataFrame(values);frame.to_csv(t/'fold_metrics.csv',index=False)
    reps=frame.groupby(['arm','view','metric','repeat']).agg(value=('value','mean'),n_folds=('value','size')).reset_index()
    reps.to_csv(t/'repeat_metrics.csv',index=False)
    overall=reps.groupby(['arm','view','metric']).agg(value=('value','mean'),n_repeats=('value','size'),repeat_min=('value','min'),repeat_max=('value','max')).reset_index()
    overall.to_csv(t/'overall_metrics.csv',index=False)
    pairs=[]
    for family in cfg['families']:
        for s in cfg['selectors']:
            a=f'{family}_{s.upper()}'
            for b in ('V1_C_HGB_NATIVE','V1_F_HGB_NATIVE', 'V1_C_'+({'none':'EBM0','fast':'FAST10','freq':'FREQ10','mean':'MEAN10'}[s])):
                pairs.append((a,b))
        pairs += [(f'{family}_FREQ',f'{family}_{s}') for s in ('NONE','FAST','MEAN')]
    contrasts=[]
    for a,b in pairs:
        left=reps[reps.arm==a];right=reps[reps.arm==b]
        z=left.merge(right,on=['view','metric','repeat'],suffixes=('_a','_b'))
        for q in z.itertuples():contrasts.append({'a':a,'b':b,'view':q.view,'metric':q.metric,'repeat':q.repeat,'difference':q.value_a-q.value_b})
    pd.DataFrame(contrasts).to_csv(t/'repeat_contrasts.csv',index=False)
    if contrasts:pd.DataFrame(contrasts).groupby(['a','b','view','metric']).agg(difference=('difference','mean'),n_repeats=('difference','size'),minimum=('difference','min'),maximum=('difference','max')).reset_index().to_csv(t/'overall_contrasts.csv',index=False)
    write(t/'cell_summary.json',summary);write(t/'baseline_provenance.json',baseline_provenance)


def verify(root,cfg,old,ident):
    frozen=ensure_freeze(root,ident);ds=load_dataset(old);splits=load_splits(old,ds)
    errors=[];metrics_error=0.;prediction_error=0.;fit_count=0;zero_pairs=0;expected_keys=set()
    for repeat in cfg['repeats']:
        for fold in cfg['outer_folds']:
            op=outer_partition(splits,repeat,fold)
            permitted={f'inner_{c}_{j}':tr for c in range(4) for j,(tr,_) in enumerate(op.inner)}
            permitted.update({f'cal_{j}':tr for j,(tr,_) in enumerate(op.cal)});permitted['final']=op.train
            for family in cfg['families']:
                for rows in [op.train]+[tr for tr,_ in op.inner]+[tr for tr,_ in op.cal]:
                    expected_keys.add(digest(context_identity(ds,rows,family,repeat,frozen)))
                for selector in cfg['selectors']:
                    arm=f'{family}_{selector.upper()}';path=root/'cells'/f'r{repeat}'/f'f{fold}'/arm
                    expected={'freeze':frozen,'repeat':repeat,'fold':fold,'family':family,'selector':selector,'train':array_digest(op.train),'eval':array_digest(op.eval)}
                    try:
                        r=completed_cell(path,expected)
                        if r is None:raise ValueError('missing completion')
                        d=path/read(path/'completion.json')['attempt'];pred=pd.read_parquet(d/'predictions.parquet')
                        if not np.array_equal(pred.row_index.to_numpy(),op.eval):raise ValueError('evaluation rows differ')
                        traces=read(d/'fits.json');fit_count+=len(traces)
                        if len(traces)!=16 or {x['kind'] for x in traces}!=set(permitted):raise ValueError('fit coverage')
                        for tr in traces:
                            rows=permitted[tr['kind']]
                            if tr['rows_digest']!=array_digest(rows) or tr['labels_digest']!=array_digest(ds.labels(rows).astype(np.int8)):
                                raise ValueError('fit row/label trace')
                            if tr['screening_key'] is not None:
                                key=digest(context_identity(ds,rows,family,repeat,frozen))
                                if tr['screening_key']!=key:raise ValueError('selection context mismatch')
                                z=np.load(root/'screening'/key/'rankings.npz')
                                if selector=='fast': expected_pairs=fast_select(z['full_order'],10)
                                elif selector=='freq': expected_pairs=frequency_select(list(z['sub_orders']),10)[0]
                                else: expected_pairs=mean_rank_select(list(z['sub_orders']),10)[0]
                                if [list(p) for p in expected_pairs]!=tr['pairs']:raise ValueError('selected pair list differs')
                        inner=pd.read_csv(d/'inner_scores.csv')
                        means=inner.groupby('candidate_position').agg(mean_pauc=('pauc','mean'),mean_ap=('ap','mean'),mean_bce=('bce','mean')).reset_index()
                        if select_candidate(means)!=r['selected_position']:raise ValueError('candidate selection differs')
                        oof=pd.read_parquet(d/'calibration_oof.parquet').sort_values('row_index')
                        if not np.array_equal(oof.row_index.to_numpy(),op.train):raise ValueError('calibration rows differ')
                        recal=fit_sigmoid(oof.raw_oof.to_numpy(),ds.labels(op.train))
                        if max(abs(recal[k]-r['calibrator'][k]) for k in ('a_','b_'))>1e-12:raise ValueError('calibrator refit differs')
                        model=joblib.load(d/'model.joblib');raw=positive_proba(model,ds.matrix(op.eval,'compact'));cal=apply_sigmoid(r['calibrator'],raw)[0]
                        prediction_error=max(prediction_error,float(np.max(np.abs(raw-pred.raw))),float(np.max(np.abs(cal-pred.calibrated))))
                        if not np.array_equal(pred.policy_positive.to_numpy(),cal>=r['cutoff']):raise ValueError('policy mismatch')
                        if not ebm_structure(model,25,r['pairs'])['ok']:raise ValueError('term mismatch')
                        zero_pairs+=int(r['n_pairs']>0 and r['nonzero_pairs']==0)
                        for v,p in [('raw',raw),('calibrated',cal)]:
                            m=metric_values(ds.labels(op.eval),p);metrics_error=max(metrics_error,max(abs(m[k]-r[v][k]) for k in METRICS))
                    except Exception as exc:errors.append({'cell':f'{repeat}/{fold}/{arm}','error':repr(exc)})
    present={p.parent.name for p in (root/'screening').glob('*/manifest.json')}
    if present!=expected_keys:errors.append({'screen_missing':len(expected_keys-present),'screen_extra':len(present-expected_keys)})
    screening_fits=0;zero_rank=0
    for key in expected_keys & present:
        try:
            path=root/'screening'/key;m=read(path/'manifest.json')
            if any(filehash(path/f)!=h for f,h in m['files'].items()):raise ValueError('screen payload changed')
            z=np.load(path/'rankings.npz');members=np.load(path/'members.npz');rows=members['rows_-1']
            if digest(context_identity(ds,rows,m['identity']['family'],m['identity']['repeat'],frozen))!=key:raise ValueError('screen context changed')
            screening_fits+=len(m['fits']);zero_rank+=int(np.all(z['full_strength']==0))
            if len(m['fits'])!=13:raise ValueError('screen fit count')
            for b in range(12):
                mask=group_subsample(ds.groups_of(rows),ds.labels(rows),seed(m['identity']['repeat'],rows,'subsample',b),cfg['screening']['fraction'])
                if not np.array_equal(members[f'rows_{b}'],rows[mask]):raise ValueError('subsample membership')
        except Exception as exc:errors.append({'screen':key,'error':repr(exc)})
    if prediction_error>1e-12 or metrics_error>1e-10:errors.append({'prediction_error':prediction_error,'metrics_error':metrics_error})
    counts=status(root)
    complete=not errors and counts['completed_cells']==120 and fit_count==1920 and screening_fits==2730
    receipt={'complete':complete,'errors':errors,'counts':counts,'base_fit_records':fit_count,'screen_fit_records':screening_fits,
        'max_prediction_error':prediction_error,'max_metric_error':metrics_error,'zero_pair_models':zero_pairs,'zero_full_rankings':zero_rank,
        'freeze':frozen,'external_access':False,'scope':'development-only mechanical verification; no contribution decision'}
    write(root/'verification.json',receipt);return receipt


def run(cfg,old,root,workers):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'coordinator.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('another v2 coordinator owns the lock')
        ident=identity(cfg,old);frozen=ensure_freeze(root,ident,True)
        statepath=root/'run_state.json';state=read(statepath) if statepath.exists() else {'active_seconds':0.,'sessions':[]}

        for s in state['sessions']:
            if s.get('end') is None:
                s['end']=time.time();state['active_seconds']+=s['end']-s['start'];s['interrupted']=True
        available=cfg['operations']['wall_cap_hours']*3600-state['active_seconds']
        if available<=0:raise BudgetExceeded('cumulative runtime cap already reached')
        start=time.time();deadline=start+available;state['sessions'].append({'start':start,'end':None});write(statepath,state)
        results=[]
        try:
            with cf.ProcessPoolExecutor(max_workers=min(workers,cfg['operations']['max_workers']),mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(partition_worker,r,f,frozen,deadline) for r in cfg['repeats'] for f in cfg['outer_folds']]
                pending=set(futures)
                while pending:
                    done,pending=cf.wait(pending,timeout=30,return_when=cf.FIRST_COMPLETED)
                    for f in done:
                        try:results.append(f.result())
                        except Exception as exc:results.append({'worker_error':repr(exc)})
                    print(json.dumps(status(root)),flush=True)
        finally:
            end=time.time();state['sessions'][-1]['end']=end;state['active_seconds']+=end-start
            state['worker_returns']=results;write(statepath,state)
        aggregate(root,cfg,old);receipt=verify(root,cfg,old,identity(cfg,old))
        write(root/'completion.json',{'status':'DEVELOPMENT_READY_FOR_CODEX' if receipt['complete'] else 'PARTIAL_OR_BLOCKED',
            'verification':receipt,'active_hours':state['active_seconds']/3600,'external_access':False})
        return 0 if receipt['complete'] else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','status','verify']);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();cfg,old,root=load_settings()
    if args.workers<1:raise ValueError('positive worker count required')
    if args.command=='status':print(json.dumps(status(root),indent=2));return 0
    if args.command=='verify':
        result=verify(root,cfg,old,identity(cfg,old));print(json.dumps(result,indent=2));return 0 if result['complete'] else 1
    return run(cfg,old,root,args.workers)
if __name__=='__main__':raise SystemExit(main())
