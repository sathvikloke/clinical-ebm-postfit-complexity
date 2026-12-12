
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/results/smart_selection_diagnostic_2026-12-01'
SOURCE = ROOT / 'docs/results/smart_recipe_shrinkage_v6/selected_alpha.csv'
GRID = np.array([0., .25, .5, .75, 1.])
TOL = 1e-12

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    for rec in freeze['inputs']:
        assert digest(ROOT/rec['path']) == rec['sha256'], rec['path']
    df = pd.read_csv(SOURCE)
    assert len(df)==45 and df.context.is_unique
    assert df.groupby('lane').size().to_dict()=={'full':15,'half':30}
    assert set(df['repeat'])=={2027,2028,2029}
    train=df[[f'train_mean_bce_{a}' for a in GRID]].to_numpy(float)
    outer=df[[f'outer_cal_bce_{a}' for a in GRID]].to_numpy(float)
    assert np.isfinite(train).all() and np.isfinite(outer).all()
    selected=df.RAW_ADAPT_alpha.to_numpy(float)
    assert np.isin(selected,GRID).all()
    train_best=GRID[(train<=train.min(1)[:,None]+TOL).argmax(1)]
    assert np.array_equal(selected,train_best)
    outer_best=GRID[(outer<=outer.min(1)[:,None]+TOL).argmax(1)]
    assert np.array_equal(outer_best,df.outer_best_alpha_descriptive.to_numpy(float))
    idx=np.searchsorted(GRID,selected)
    rr=np.arange(len(df))
    result=df[['context','lane','repeat','fold','half']].copy()
    result['selected_alpha']=selected
    result['observed_outer_best_alpha']=outer_best
    result['global_bce']=outer[:,4]
    result['selected_bce']=outer[rr,idx]
    result['observed_outer_min_bce']=outer.min(1)
    result['selected_minus_global']=outer[rr,idx]-outer[:,4]
    result['selection_regret']=outer[rr,idx]-outer.min(1)
    result['hindsight_headroom']=outer[:,4]-outer.min(1)
    result['apparent_training_gain']=train[:,4]-train[rr,idx]
    result['matches_outer_minimum']=result.selection_regret<=TOL
    result['global_at_outer_minimum']=result.hindsight_headroom<=TOL
    assert np.allclose(result.selected_minus_global,result.selection_regret-result.hindsight_headroom,rtol=0,atol=1e-14)
    assert (result.selection_regret>=-TOL).all()
    numeric=['global_bce','selected_bce','observed_outer_min_bce','selected_minus_global','selection_regret','hindsight_headroom','apparent_training_gain']
    folds=result.groupby(['lane','repeat','fold'],as_index=False)[numeric].mean()
    assert len(folds)==30 and (folds.groupby(['lane','repeat']).size()==5).all()
    repeat=folds.groupby(['lane','repeat'],as_index=False)[numeric].mean()
    summary=[]
    for lane,g in result.groupby('lane',sort=True):
        means=repeat[repeat.lane==lane][numeric].mean().to_dict()
        a=g.selected_alpha.rank(method='average').to_numpy()
        b=g.observed_outer_best_alpha.rank(method='average').to_numpy()
        rho=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
        summary.append(dict(lane=lane,n_contexts=len(g),**means,
            outer_minimum_matches=int(g.matches_outer_minimum.sum()),
            global_at_outer_minimum=int(g.global_at_outer_minimum.sum()),
            harmful_vs_global=int((g.selected_minus_global>TOL).sum()),
            tied_vs_global=int((g.selected_minus_global.abs()<=TOL).sum()),
            favorable_vs_global=int((g.selected_minus_global<-TOL).sum()),
            selected_below_observed_best=int((g.selected_alpha<g.observed_outer_best_alpha).sum()),
            selected_above_observed_best=int((g.selected_alpha>g.observed_outer_best_alpha).sum()),
            selected_observed_best_spearman=rho))
    result.to_csv(OUT/'context_diagnostic.csv',index=False)
    repeat.to_csv(OUT/'repeat_summary.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'family_summary.csv',index=False)
    dist=[]
    for lane,g in result.groupby('lane'):
        for a in GRID:
            dist.append(dict(lane=lane,alpha=float(a),selected_count=int((g.selected_alpha==a).sum()),observed_best_count=int((g.observed_outer_best_alpha==a).sum())))
    pd.DataFrame(dist).to_csv(OUT/'alpha_distribution.csv',index=False)
    expected={'full':-0.0009178607509608,'half':0.0014988363615532}
    errors={s['lane']:abs(s['selected_minus_global']-expected[s['lane']]) for s in summary}
    assert max(errors.values())<1e-12,errors
    receipt={'status':'DESCRIPTIVE_DIAGNOSTIC_COMPLETE','source_sha256':digest(SOURCE),'freeze_sha256':digest(OUT/'freeze.json'),'new_fits':0,'new_inference':0,'patient_row_reads':0,'new_resampling':0,'contexts':45,'reconstruction_error':errors,'scope':'Post-result exploratory summary; hindsight outer minimum is optimistic and not a fitted or validated method.'}
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
