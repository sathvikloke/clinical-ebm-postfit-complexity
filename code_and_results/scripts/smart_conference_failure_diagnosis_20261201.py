
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/results/smart_conference_failure_diagnosis_2026-12-01'
SRC=ROOT/'docs/results/smart_recipe_shrinkage_v6'
TOL=1e-12

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 freeze=json.loads((OUT/'freeze.json').read_text())
 for x in freeze['inputs']:assert sha(ROOT/x['path'])==x['sha256'],x['path']
 s=pd.read_csv(SRC/'selected_alpha.csv');assert len(s)==45 and s.context.is_unique
 s['global_training_gap']=s['train_mean_bce_1.0']-s.m_best
 s['allowance_minus_gap']=s.s_best-s.global_training_gap
 s['baseline_eligible_reconstructed']=s.global_training_gap<=s.s_best+TOL
 assert np.array_equal(s.baseline_eligible_reconstructed.to_numpy(),s.one_se_selects_alpha1.to_numpy())
 s['allowance_to_positive_gap']=np.where(s.global_training_gap>TOL,s.s_best/s.global_training_gap,np.nan)
 columns=['context','lane','repeat','fold','half','RAW_ADAPT_alpha','RAW_1SE_BASELINE_alpha','global_training_gap','s_best','allowance_minus_gap','baseline_eligible_reconstructed','allowance_to_positive_gap']
 s[columns].to_csv(OUT/'conservative_contexts.csv',index=False)
 cr=[]
 for lane,g in s.groupby('lane'):
  cr.append({'lane':lane,'contexts':len(g),'baseline_eligible':int(g.baseline_eligible_reconstructed.sum()),'positive_gap_contexts':int((g.global_training_gap>TOL).sum()),'median_training_gap':float(g.global_training_gap.median()),'median_allowance':float(g.s_best.median()),'median_allowance_to_positive_gap':float(g.allowance_to_positive_gap.median())})
 pd.DataFrame(cr).to_csv(OUT/'conservative_summary.csv',index=False)
 p=pd.read_csv(SRC/'profile_metrics.csv')
 keys=['context','lane','repeat','fold','view','metric']
 assert not p.duplicated(['context','alpha','view','metric']).any()
 assert len(p)==45*5*2*5 and np.isfinite(p.value).all()
 base=p[p.alpha==1][keys+['value']].rename(columns={'value':'baseline_value'})
 q=p.merge(base,on=keys,validate='many_to_one');q['delta']=q.value-q.baseline_value
 f=q.groupby(['lane','repeat','fold','alpha','view','metric'],as_index=False)[['value','baseline_value','delta']].mean()
 rep=f.groupby(['lane','repeat','alpha','view','metric'],as_index=False)[['value','baseline_value','delta']].mean()
 summ=rep.groupby(['lane','alpha','view','metric'],as_index=False)[['value','baseline_value','delta']].mean()
 rep.to_csv(OUT/'fixed_alpha_repeats.csv',index=False);summ.to_csv(OUT/'fixed_alpha_summary.csv',index=False)
 counts=[]
 for key,g in q[q.metric=='bce'].groupby(['lane','alpha','view']):
  counts.append(dict(zip(['lane','alpha','view'],key),favorable=int((g.delta<-TOL).sum()),tied=int((g.delta.abs()<=TOL).sum()),adverse=int((g.delta>TOL).sum())))
 pd.DataFrame(counts).to_csv(OUT/'fixed_alpha_bce_directions.csv',index=False)
 a=pd.read_csv(SRC/'arm_metrics.csv');a=a[(a.metric=='bce') & a.arm.isin(['GLOBAL','RAW_ADAPT'])]
 wide=a.pivot(index=['context','lane','repeat','fold','view'],columns='arm',values='value').reset_index();wide['delta']=wide.RAW_ADAPT-wide.GLOBAL
 arf=wide.groupby(['lane','repeat','fold','view'],as_index=False)[['GLOBAL','RAW_ADAPT','delta']].mean()
 arr=arf.groupby(['lane','repeat','view'],as_index=False)[['GLOBAL','RAW_ADAPT','delta']].mean()
 ars=arr.groupby(['lane','view'],as_index=False)[['GLOBAL','RAW_ADAPT','delta']].mean()
 ars.to_csv(OUT/'adaptive_raw_calibrated.csv',index=False);arr.to_csv(OUT/'adaptive_raw_calibrated_repeats.csv',index=False)
 old=pd.read_csv(ROOT/'docs/results/smart_selection_diagnostic_2026-12-01/family_summary.csv').set_index('lane')
 for _,r in ars[ars.view=='calibrated'].iterrows(): assert abs(r.delta-old.loc[r.lane,'selected_minus_global'])<1e-12
 (OUT/'verification.json').write_text(json.dumps({'status':'COMPLETE','context_count':45,'profile_metric_rows':len(p),'baseline_eligibility_matches':True,'adaptive_calibrated_matches_prior':True,'new_fits':0,'new_inference':0,'patient_rows_read':0,'new_resampling':0,'freeze_sha256':sha(OUT/'freeze.json')},indent=2)+'\n')
 print('Conservative fallback');print(pd.DataFrame(cr).to_string(index=False));print('Fixed-alpha BCE');print(summ[summ.metric=='bce'].to_string(index=False));print('Adaptive raw/calibrated');print(ars.to_string(index=False))
if __name__=='__main__':main()
