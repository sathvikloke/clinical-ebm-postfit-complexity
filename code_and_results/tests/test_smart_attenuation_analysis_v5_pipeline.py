import numpy as np
import pytest
from ecg_smart_attenuation_analysis_v5.pipeline import band,reference,validate

def test_band_preserves_point_and_exact_valid_gate():
    c={'bootstrap':{'quantiles':[.025,.975],'quantile_method':'linear','minimum_valid_draws':9900}}
    x=np.linspace(-1,1,10000);x[:100]=np.nan
    a=band(5,x,c)
    assert a['point']==5 and a['valid_draws']==9900 and a['invalid_draws']==100
    assert a['band_status']=='available'
    x[100]=np.nan;b=band(5,x,c)
    assert b['band_status']=='insufficient_defined_draws' and np.isnan(b['band_lower'])

def test_weighted_reference_handles_absent_class_without_dropping_proper_scores():
    v=reference(np.array([0,0,1]),np.array([.1,.2,.9]),np.array([1,2,0]))
    assert np.isnan(v[:3]).all() and np.isfinite(v[3:]).all()
    assert v[4]==pytest.approx((.1**2+2*.2**2)/3)

def test_reference_integer_weights_equal_explicit_replicates():
    y=np.array([0,1,0,1]);p=np.array([.2,.2,.7,.8]);w=np.array([2,1,0,3])
    np.testing.assert_allclose(reference(y,p,w),reference(np.repeat(y,w),np.repeat(p,w)),atol=1e-14)

def test_frozen_policy_includes_cutoff_ties_and_rejects_replacement():
    x={'rows':np.arange(3),'raw':np.array([.1,.2,.3]),'calibrated':np.array([.2,.5,.8]),'decisions':np.array([False,True,True]),'cutoff':.5}
    validate(x);x['decisions'][1]=False
    with pytest.raises(ValueError,match='policy'):validate(x)

def test_outside_probability_and_duplicate_rows_rejected():
    x={'rows':np.arange(3),'raw':np.array([.1,.2,np.inf]),'calibrated':np.array([.2,.5,.8]),'decisions':np.array([False,True,True]),'cutoff':.5}
    with pytest.raises(ValueError,match='probabilities'):validate(x)
    x['raw'][2]=.3;x['rows'][2]=1
    with pytest.raises(ValueError,match='duplicate'):validate(x)
