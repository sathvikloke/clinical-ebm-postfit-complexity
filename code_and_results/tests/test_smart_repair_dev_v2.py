
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/smart_repair_dev_v2.py'
spec=importlib.util.spec_from_file_location('repair_v2',PATH)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def test_seed_pairing_and_context_separation():
    assert r.seed(2027,[3,1,2],'learner')==r.seed(2027,[1,2,3],'learner')
    assert r.seed(2027,[1,2,3],'learner')!=r.seed(2027,[1,2],'learner')
    assert r.seed(2027,[1,2,3],'bag',0)!=r.seed(2027,[1,2,3],'bag',1)
    with pytest.raises(ValueError):r.seed(2027,[1],'external')


def test_group_bags_duplicate_safe_and_deterministic():
    groups=np.repeat(np.arange(120),2);y=np.repeat(np.arange(120)%5==0,2).astype(int);rows=np.arange(len(y))
    a=r.grouped_bags(y,groups,2027,rows)
    assert a.shape==(240,4) and set(np.unique(a))=={-1,1}
    assert np.array_equal(a[::2],a[1::2])
    assert np.array_equal(a,r.grouped_bags(y,groups,2027,rows))
    assert not np.array_equal(a[:,0],a[:,1])
    for b in range(4):
        assert set(groups[a[:,b]==1]).isdisjoint(groups[a[:,b]==-1])
        assert set(y[a[:,b]==1])=={0,1} and set(y[a[:,b]==-1])=={0,1}


def test_screen_cache_identity_binds_labels_rows_and_family():
    ds=SimpleNamespace(labels=lambda rows:np.asarray(rows)%2,groups_of=lambda rows:np.asarray(rows)//2)
    rows=np.array([0,1,2,3]);p=r.context_identity(ds,rows,'SHORT',2027,'abc')
    assert r.digest(p)!=r.digest(r.context_identity(ds,rows,'REG',2027,'abc'))
    assert r.digest(p)!=r.digest(r.context_identity(ds,rows[:2],'SHORT',2027,'abc'))
    other=SimpleNamespace(labels=lambda rows:1-np.asarray(rows)%2,groups_of=ds.groups_of)
    assert r.digest(p)!=r.digest(r.context_identity(other,rows,'SHORT',2027,'abc'))


def test_freeze_refuses_changed_identity(tmp_path):
    key=r.ensure_freeze(tmp_path,{'source':'original'},True)
    assert key==r.ensure_freeze(tmp_path,{'source':'original'})
    with pytest.raises(ValueError,match='identity differs'):r.ensure_freeze(tmp_path,{'source':'changed'},True)


def test_prescribed_short_and_regularized_params():
    cfg,old,_=r.load_settings()
    short=r.build_model(old,cfg,'SHORT',{'max_rounds':25},[],3)
    assert short.max_rounds==25 and short.max_leaves==2 and short.validation_size==0
    ref=r.build_model(old,cfg,'SHORT',{},[],3,True)
    assert ref.max_rounds==100 and ref.max_leaves==3
    reg=r.build_model(old,cfg,'REG',{'max_bins':64,'reg_lambda':1.0},[(0,1)],3)
    assert reg.outer_bags==4 and reg.early_stopping_rounds==100 and reg.max_rounds==5000
    assert reg.max_bins==64 and reg.reg_lambda==1 and reg.smoothing_rounds==75
    assert reg.interactions==[(0,1)]


def test_selector_ties_and_frequency_not_mean():

    orders=[np.arange(300) for _ in range(12)]
    orders[0]=np.roll(orders[0],1)
    f,info=r.frequency_select(orders,10)
    m,_=r.mean_rank_select(orders,10)
    assert len(f)==len(m)==10 and len(set(f))==10
    assert f==r.frequency_select(orders,10)[0]
    assert r.fast_select(r.ranking_from_strength(np.zeros(300)),10)==r.PAIRS[:10]


def test_synthetic_group_bag_model_and_serialization(tmp_path):
    cfg,old,_=r.load_settings();rng=np.random.default_rng(7)
    X=rng.normal(size=(240,25));groups=np.repeat(np.arange(120),2)
    y=np.repeat((np.arange(120)%5==0).astype(int),2);rows=np.arange(240)
    model=r.build_model(old,cfg,'REG',{'max_bins':32,'reg_lambda':1.0},[(0,1)],7)

    model.set_params(max_rounds=3,smoothing_rounds=0,interaction_smoothing_rounds=0)
    bags=r.grouped_bags(y,groups,2027,rows)
    model.fit(X,y,bags=bags)
    assert r.ebm_structure(model,25,[(0,1)])['ok']
    assert r.ebm_reconstruct_check(model,X)<1e-10
    path=tmp_path/'model.joblib';joblib.dump(model,path)
    assert np.array_equal(r.positive_proba(model,X),r.positive_proba(joblib.load(path),X))


def test_completed_cell_rejects_changed_payload(tmp_path):
    d=tmp_path/'attempt_001';d.mkdir();r.write(d/'result.json',{'ok':True})
    identity={'freeze':'abc'}
    r.write(tmp_path/'completion.json',{'identity':identity,'attempt':d.name,'files':{'result.json':r.filehash(d/'result.json')}})
    assert r.completed_cell(tmp_path,identity)=={'ok':True}
    r.write(d/'result.json',{'ok':False})
    with pytest.raises(ValueError,match='hash differs'):r.completed_cell(tmp_path,identity)


def test_configuration_cannot_enable_external_access(tmp_path,monkeypatch):
    c=json.loads(r.CONFIG.read_text());c['external_access']=True
    p=tmp_path/'cfg.json';p.write_text(json.dumps(c));monkeypatch.setattr(r,'CONFIG',p)
    with pytest.raises(ValueError,match='development-only'):r.load_settings()


def test_synthetic_full_cell_writes_reloadable_artifacts(tmp_path):

    import copy
    from ecg_smart_interactions.data import Dataset
    rng=np.random.default_rng(19);n=240;groups=np.repeat(np.arange(n//2),2)
    y=np.repeat((np.arange(n//2)%5==0).astype(np.int8),2)
    X=rng.normal(size=(n,74));X[:,0]+=y
    ds=Dataset(X=X,y=y,row_index=np.arange(n,dtype=np.int64),group=groups,
        full=tuple(f'x{i}' for i in range(74)),compact=tuple(f'x{i}' for i in range(25)),
        source_sha256='synthetic',feature_manifest_sha256='synthetic')
    rows=np.arange(n);is_train=rows<180
    splits=r.pd.DataFrame({'repeat':2027,'fold':0,'row_index':rows,
        'outer_role':np.where(is_train,'train','outer_eval'),
        'inner_fold':np.where(is_train,groups%3,-1),
        'cal_research_fold':np.where(is_train,(groups+1)%3,-1)})
    cfg,old,_=r.load_settings();cfg=copy.deepcopy(cfg)
    cfg['families']['SHORT']['grid']=[{'max_rounds':x} for x in (2,3,4,5)]
    result=r.run_cell(ds,splits,old,cfg,2027,0,'SHORT','none',tmp_path,'synthetic-only',r.time.time()+60)
    assert result['fits']==16 and result['n_train']==180 and result['n_eval']==60
    path=tmp_path/'cells/r2027/f0/SHORT_NONE'
    completed=r.read(path/'completion.json');attempt=path/completed['attempt']
    assert r.completed_cell(path,result['identity'])['raw']==result['raw']
    assert len(r.pd.read_parquet(attempt/'predictions.parquet'))==60
    assert r.event_counts(tmp_path)['base_completed']==16
    assert r.event_counts(tmp_path)['native_bags_completed']==16
