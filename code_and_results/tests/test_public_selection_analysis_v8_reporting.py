
import numpy as np
import pandas as pd
from ecg_public_selection_analysis_v8.pipeline import summarize, independent_reference
from ecg_public_selection_analysis_v8.statistics import compute
from test_public_selection_analysis_v8_statistics import public_fixture


def test_report_relative_loss_uses_ratio_of_means_and_keeps_half_difference(tmp_path):
    cells,groups=public_fixture();result=compute(cells,groups,lane='ctg',draws=10,seed=7,chunk_size=3)
    c={'repeats':[2027,2028,2029],'views':['raw','calibrated'],
       'bootstrap':{'quantiles':[.025,.975],'quantile_method':'linear','minimum_valid_draws':1},
       'lanes':{'ctg':{'evidence_status':'synthetic','families':['full','half'],
                'arms':['A','alias','B'],'contrasts':[['A','B'],['A','alias']],
                'primary':{'candidate':'A','comparator':'B','view':'calibrated','metric':'bce'}}}}
    counts=summarize(result,c,'ctg',tmp_path)
    assert counts=={'arm_metric_summaries':60,'contrast_metric_summaries':40,'relative_bce_summaries':8}
    df=pd.read_csv(tmp_path/'tables/contrasts.csv');q=df[(df.candidate=='A')&(df.comparator=='alias')]
    np.testing.assert_array_equal(q.point.to_numpy(),0)
    rel=pd.read_csv(tmp_path/'tables/relative_bce.csv')
    row=rel[(rel.family=='half')&(rel.candidate=='A')&(rel.comparator=='B')&(rel['view']=='calibrated')].iloc[0]
    pA=np.mean([result['metric_point']['half',r,'A','calibrated'][3] for r in c['repeats']])
    pB=np.mean([result['metric_point']['half',r,'B','calibrated'][3] for r in c['repeats']])
    np.testing.assert_allclose(row.point,100*(pA-pB)/pB,atol=1e-12,rtol=0)
    assert len(pd.read_csv(tmp_path/'tables/half_minus_full_contrasts.csv'))==20
    assert len(pd.read_csv(tmp_path/'tables/primary.csv'))==1
    check=independent_reference(cells,groups,result,7)
    assert check['passed'] and check['checks']>0
