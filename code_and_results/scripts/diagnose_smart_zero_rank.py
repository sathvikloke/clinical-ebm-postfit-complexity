
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'
import sys,json,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
import numpy as np
import pandas as pd
from interpret.utils import measure_interactions
from ecg_smart_interactions.core import load_config,derive_seed,sha256_file
from ecg_smart_interactions.data import load_dataset
from ecg_smart_interactions.estimators import build_ebm,fit_quiet,positive_proba
from ecg_smart_interactions.selectors import PAIRS,normalize_fast,ranking_from_strength
from ecg_smart_reciprocal.metrics import metric_values

def main():
    root=REPO/'artifacts/smart_interactions/v1'
    out=REPO/'artifacts/smart_interactions_diagnosis/2026-11-27/zero_rank'
    out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(root/'tables/selector_degeneracy_contexts.csv')
    chosen=a[a.full_all_zero].sort_values('task_id').iloc[0]
    path=root/'screening'/chosen['key']; cached=np.load(path/'rankings.npz')['full_strength']
    assert np.all(cached==0)
    man=json.loads((path/'manifest.json').read_text()); repeat=man['payload']['repeat']
    rows=np.load(path/'members.npz')['context_rows']
    cfg=load_config();ds=load_dataset(cfg);X,y=ds.matrix(rows,'compact'),ds.labels(rows)
    seed=derive_seed(repeat,rows,'full_reference')
    pairs=[PAIRS[int(i)] for i in ranking_from_strength(cached)[:10]]
    spec={'selection':'lexicographically first already-recorded full_all_zero context, no new score selection',
          'task':chosen.task_id,'key':chosen['key'],'n':len(rows),'events':int(y.sum()),
          'reference_rounds':[1000,100,4000], 'ranking_probes':[[20,1e-4],[20,1e-8],[20,0],[4,1e-4]],
          'pair_stage':'4000rounds exclude=mains with each frozen reference as init_score, same originalcached10pairs',
          'maximum_fits':6,'outer_or_external_evaluation':False,'script_sha256':sha256_file(__file__),
          'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (out/'plan.json').write_text(json.dumps(spec,indent=2)+'\n')
    results=[]
    for rounds in spec['reference_rounds']:
        ref=build_ebm(cfg,25,[],rounds,3,seed);fit_quiet(ref,X,y)
        p=positive_proba(ref,X)
        row={'rounds':rounds,'train_bce':metric_values(y,p)['bce'],'hessian_sum':float((p*(1-p)).sum()),'probes':[]}
        for leaf,floor in spec['ranking_probes']:
            strengths=normalize_fast(measure_interactions(X,y,interactions=list(PAIRS),init_score=ref,
                feature_types=['continuous']*25,max_interaction_bins=16,min_samples_leaf=leaf,
                min_hessian=floor,objective='log_loss'))
            row['probes'].append({'min_leaf':leaf,'min_hessian':floor,'nonzero':int((strengths>0).sum()),'max':float(strengths.max())})
            if rounds==1000 and leaf==20 and floor==1e-4:
                row['baseline_rank_max_abs_difference']=float(np.max(np.abs(cached-strengths)))
                assert np.array_equal(cached,strengths)
        pair=build_ebm(cfg,25,pairs,4000,3,derive_seed(repeat,rows,'final_learner'))
        pair.set_params(exclude='mains')
        pair.fit(X,y,init_score=ref)
        prob=pair.predict_proba(X,init_score=ref)[:,1]
        row['separate_pair_stage']={'nonzero_terms':sum(bool(np.any(s!=0)) for s in pair.term_scores_),
              'train_bce':metric_values(y,prob)['bce'],'score_composition_max_abs':float(np.max(np.abs(pair.decision_function(X,init_score=ref)-(ref.decision_function(X)+pair.intercept_+pair.eval_terms(X).sum(axis=1)))))}
        results.append(row);print(json.dumps(row),flush=True)
        (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    spec.update(completed=True,fits=6)
    (out/'completion.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__':main()
