
import json
import numpy as np
import pandas as pd
import pytest
from ecg_smart_analysis_v4 import pipeline as p


@pytest.mark.parametrize('rows',[[1,0,2],[0,0,2],[0,1],[0,1,3]])
def test_ordinal_alignment_rejects_wrong_universe(rows):
    with pytest.raises(RuntimeError):p.ordered(pd.DataFrame({'external_row':rows}),3)


def test_ordinal_alignment_keeps_original_rows():
    f=pd.DataFrame({'external_row':[0,1,2],'score':[.9,.1,.5]})
    assert p.ordered(f,3) is f


def test_frozen_policy_weighted_counts_and_rates():
    y=np.array([1,1,0,0]); decisions=np.array([[1,0,1,0],[1,1,0,0]],dtype=bool)
    weights=np.array([[1,1,1,1],[2,0,3,1]])
    values,counts=p.policy_values(y,decisions,weights)
    np.testing.assert_array_equal(counts[0],[[1,1,1,1],[2,0,2,0]])
    np.testing.assert_array_equal(counts[1],[[2,3,1,0],[2,0,4,0]])
    np.testing.assert_allclose(values[1,0],[1,.25,.4,1,5/6])
    np.testing.assert_allclose(values[0,1],[1,1,1,1,.5])


def test_policy_undefined_denominators_are_not_zero():
    rates,counts=p.policy_values(np.array([1,0]),np.array([[0,0]]),np.array([[1,1],[0,0]]))
    assert np.isnan(rates[0,0,2])
    assert np.isnan(rates[1]).all()
    assert counts[0,0].tolist()==[0,0,1,1]


def test_intervals_record_invalid_indices_and_preserve_point():
    invalid={}; draws=np.arange(10000,dtype=float); draws[:101]=np.nan
    r=p.interval_row(-3,draws,'example',invalid)
    assert r['estimate']==-3 and not r['interval_valid'] and r['valid_draws']==9899
    assert invalid['example']['indices']==list(range(101))
    assert r['ci_low']==np.quantile(draws[101:],.025,method='linear')


def test_interval_minimum_is_9900():
    d=np.ones(10000);d[:100]=np.nan
    r=p.interval_row(1,d,'k',{})
    assert r['interval_valid'] and r['valid_draws']==9900


def test_opening_receipt_exclusive_and_json_null(tmp_path):
    path=tmp_path/'opening.json'; p.write(path,{'bad':np.nan,'a':np.int64(2)},exclusive=True)
    assert json.loads(path.read_text())=={'bad':None,'a':2}
    with pytest.raises(FileExistsError):p.write(path,{'overwrite':True},exclusive=True)


def test_run_cannot_read_outcomes_without_matching_freeze(monkeypatch):
    calls=[]
    def fail_freeze():raise RuntimeError('frozen source changed')
    monkeypatch.setattr(p,'verify_frozen',fail_freeze)
    monkeypatch.setattr(pd,'read_csv',lambda *a,**k:calls.append('read'))
    with pytest.raises(RuntimeError,match='frozen source changed'):p.run()
    assert calls==[]


def test_run_does_not_reopen_completed_analysis(monkeypatch,tmp_path):
    monkeypatch.setattr(p,'OUT',tmp_path)
    (tmp_path/'completion.json').write_text('{}')
    monkeypatch.setattr(p,'verify_frozen',lambda:{})
    calls=[];monkeypatch.setattr(pd,'read_csv',lambda *a,**k:calls.append('read'))
    with pytest.raises(RuntimeError,match='completed analysis exists'):p.run()
    assert calls==[]


def test_runtime_binds_actual_reference_implementations():
    runtime=p.runtime()
    names=list(runtime['dependency_sources'])
    assert any('_ranking.py' in n for n in names)
    assert any('_classification.py' in n for n in names)
    assert any('function_base' in n for n in names)
    assert all(len(h)==64 for h in runtime['dependency_sources'].values())
