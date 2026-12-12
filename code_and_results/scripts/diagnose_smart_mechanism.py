
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
import sys,json,time,hashlib
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
import numpy as np
from interpret.utils import measure_interactions
from ecg_smart_interactions.core import load_config,derive_seed,sha256_file,runtime_identity
from ecg_smart_interactions.data import load_dataset,load_splits,outer_partition,half_partitions
from ecg_smart_interactions.estimators import build_ebm,fit_quiet,positive_proba
from ecg_smart_interactions.selectors import PAIRS,normalize_fast,ranking_from_strength
from ecg_smart_reciprocal.metrics import metric_values

OUT=REPO/'artifacts/smart_interactions_diagnosis/2026-11-27/mechanism'
SPEC=REPO/'configs/smart_diagnosis_2026_11_27.json'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads(SPEC.read_text()); cfg=load_config()
    ds=load_dataset(cfg); op=outer_partition(load_splits(cfg,ds),2027,0)
    contexts=[('full',op.train),('half0',half_partitions(ds,op)['halves'][0]['rows'])]
    receipt={'spec_sha256':sha256_file(SPEC),'script_sha256':sha256_file(__file__),
             'derivation_sha256':ds.source_sha256,'runtime':runtime_identity(),
             'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
             'outer_labels_used':False,'external_read':False}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    results=[]; fits=0
    for name,rows in contexts:
        X,y=ds.matrix(rows,'compact'),ds.labels(rows)
        seed=derive_seed(2027,rows,'full_reference')
        frozen_pairs=None
        for v in spec['mechanism']['screen_reference_variants']:
            m=build_ebm(cfg,25,[],v['max_rounds'],v['max_leaves'],seed)
            m.set_params(**{k:val for k,val in v.items() if k not in ('id','max_rounds','max_leaves')})
            start=time.perf_counter(); warnings=fit_quiet(m,X,y);fits+=1
            p=positive_proba(m,X);h=p*(1-p)
            rec={'context':name,'kind':'reference','variant':v['id'],'n':len(y),'events':int(y.sum()),
                 'metrics':metric_values(y,p),'hessian_sum':float(h.sum()),
                 'hessian_quantiles':np.quantile(h,[0,.01,.1,.5,.9,1]).tolist(),
                 'probability_quantiles':np.quantile(p,[0,.01,.1,.5,.9,.99,1]).tolist(),
                 'probability_below_1e4':int((p<1e-4).sum()),'warnings':warnings,
                 'rounds':v['max_rounds'],'max_leaves':v['max_leaves'],'seconds':time.perf_counter()-start}
            for floor in (1e-4,0):
                scores=normalize_fast(measure_interactions(X,y,interactions=list(PAIRS),init_score=m,
                    feature_types=['continuous']*25,max_interaction_bins=16,min_samples_leaf=20,
                    min_hessian=floor,objective='log_loss'))
                rec[f'fast_floor_{floor}']={'nonzero':int((scores>0).sum()),'max':float(scores.max()),'sum':float(scores.sum())}
                if v['id']=='frozen' and floor==1e-4:
                    frozen_pairs=[PAIRS[int(i)] for i in ranking_from_strength(scores)[:10]]
            results.append(rec)
            (OUT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
            print(name,v['id'],'trainBCE',round(rec['metrics']['bce'],6),'Hsum',round(rec['hessian_sum'],5),
                  'FAST',rec['fast_floor_0.0001']['nonzero'],rec['fast_floor_0']['nonzero'],flush=True)
        uninit=normalize_fast(measure_interactions(X,y,interactions=list(PAIRS),feature_types=['continuous']*25,
                    max_interaction_bins=16,min_samples_leaf=20,min_hessian=1e-4,objective='log_loss'))
        results.append({'context':name,'kind':'no_reference','nonzero':int((uninit>0).sum()),'max':float(uninit.max())})
        for rounds in (100,1000,4000):
            m=build_ebm(cfg,25,frozen_pairs,rounds,3,derive_seed(2027,rows,'final_learner'))
            fit_quiet(m,X,y);fits+=1;p=positive_proba(m,X)
            inter=[s for t,s in zip(m.term_features_,m.term_scores_) if len(t)==2]
            rec={'context':name,'kind':'fixed_pairs','rounds':rounds,'n':len(y),'events':int(y.sum()),
                 'metrics':metric_values(y,p),'nonzero_pair_terms':sum(bool(np.any(s!=0)) for s in inter),
                 'pair_max_abs':max(float(np.max(np.abs(s))) for s in inter)}
            results.append(rec);print(name,'pairs',rounds,rec['nonzero_pair_terms'],round(rec['metrics']['bce'],6),flush=True)
    assert fits==spec['mechanism']['maximum_fits'],(fits,spec['mechanism']['maximum_fits'])
    (OUT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    receipt.update(fits=fits,completed=True,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
