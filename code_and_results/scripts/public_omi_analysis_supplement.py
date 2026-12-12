#!/usr/bin/env python3




from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/public_omi_analysis/v1'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    points=pd.read_csv(OUT/'tables/per_seed_metrics.csv')
    points=points[(points.population=='representative')&(points.policy=='validation_threshold')]
    boot=OUT/'bootstrap/representative'; consumed={}; rows=[]
    def samples(cell,metric):
        result=[]
        for start in range(0,10000,1000):
            path=boot/f'{cell}__{start:06d}.npz'; consumed[str(path.relative_to(OUT))]=digest(path)
            result.append(np.load(path,allow_pickle=False)[metric])
        values=np.concatenate(result)
        if len(values)!=10000 or not np.isfinite(values).all():
            raise ValueError('Supplement requires the same 10,000 valid paired primary draws')
        return values
    for name, pattern_a, pattern_b, status in [
        ('E6_D500','E6__M_FULL__s{seed}','E6__BSTAR__s{seed}',
         'Within-resolution secondary comparison specified by master prompt; descriptive interval'),
        ('AUX_MINUS_BCE','E1__C_AUX_STEMI__sel__s{seed}','E1__C_BCE__sel__s{seed}',
         'Exploratory baseline comparison summarized after primary outcomes; no original-method novelty claim')]:
        for metric in ('pauc','ap'):
            contrasts=[]; perseed=[]
            for seed in (2027,2028,2029):
                a=pattern_a.format(seed=seed);b=pattern_b.format(seed=seed)
                contrasts.append(samples(a,metric)-samples(b,metric))
                pa=points[(points.cell_id==a)&(points.metric==metric)].value.item()
                pb=points[(points.cell_id==b)&(points.metric==metric)].value.item()
                perseed.append(float(pa-pb))
            d=np.mean(contrasts,axis=0);lo,hi=np.quantile(d,[.025,.975],method='linear')
            rows.append({'contrast_id':name,'population':'representative','metric':metric,
                'estimate':float(np.mean(perseed)),'ci_low':lo,'ci_high':hi,
                'seed_differences':json.dumps(perseed),'replicates':10000,'status':status})
    dest=OUT/'tables/supplementary_contrasts.csv';pd.DataFrame(rows).to_csv(dest,index=False)
    metadata={'script_sha256':digest(Path(__file__)),'source_blocks':consumed,
              'outputs':{str(dest.relative_to(OUT)):digest(dest)},
              'no_new_fits_or_resamples':True,'primary_result_unchanged':True}
    (OUT/'supplement_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(pd.DataFrame(rows)[['contrast_id','metric','estimate','ci_low','ci_high']].round(6).to_string(index=False))

if __name__=='__main__':main()
