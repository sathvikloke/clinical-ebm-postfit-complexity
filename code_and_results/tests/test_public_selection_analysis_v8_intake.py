
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_public_selection_analysis_v8 import intake as I


def put(root, name, value):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2) + '\n')


def refresh(c):

    root = Path(c['repo_root']); lane = next(iter(c['lanes'])); info = c['lanes'][lane]
    manifest = I.read(root / c['input_manifest'])
    if lane == 'smart_transport':
        item = manifest['smart_transport']['outcome_source']; item['sha256'] = I.sha(root/item['path'])
    else:
        for name in ('labels', 'cohort', 'memberships'):
            item = manifest['public'][lane][name]; item['sha256'] = I.sha(root/item['path'])
    put(root, c['input_manifest'], manifest)
    refs = pd.read_csv(root/info['references'], dtype=str, keep_default_na=False)
    files = {info['references'], *refs.prediction_path}
    if lane != 'smart_transport':
        files.update(manifest['public'][lane][k]['path'] for k in ('labels', 'cohort', 'memberships'))
    entries = [{'path': p, 'sha256': I.sha(root/p), 'bytes': (root/p).stat().st_size} for p in sorted(files)]
    put(root, info['index'], {'n': len(entries), 'artifacts': entries})
    f2 = {'lane': lane, 'artifact_index_sha256': I.sha(root/info['index']), 'matrix_complete': True,
          'integrity_pass': True, 'sigmoid_gradient_gate_pass': True, 'status': 'EXECUTION_READY_FOR_CODEX'}
    put(root, info['f2'], f2)
    put(root, info['active'], {'lane': lane, 'generation': str(Path(info['f2']).parent),
                              'F2_sha256': I.sha(root/info['f2']), 'status': f2['status']})
    bound = [c['input_manifest'], info['references'], info['active'], info['index'], info['f2']]
    if lane == 'smart_transport': bound += [c['smart_groups']]
    c['source_bindings'] = {p: I.sha(root/p) for p in bound}
    put(root, c['config_path'], c)
    put(root, c['outcome_opening_receipt'], {'evaluation_authorized': True, 'lanes': [lane],
        'config_sha256': I.sha(root/c['config_path']), 'analysis_freeze_sha256': 'synthetic-freeze'})


def fixture(tmp_path, lane='ctg'):
    c = {'repo_root': str(tmp_path), 'config_path': 'config.json', 'input_manifest': 'manifest.json',
         'outcome_opening_receipt': 'opening.json', 'source_bindings': {},
         'lanes': {lane: {'references': 'refs.csv', 'active': 'seal/ACTIVE.json', 'f2': 'seal/gen_1/F2.json',
                         'index': 'seal/gen_1/ARTIFACT_INDEX.json', 'evidence_status': 'verified'}}}
    n = 10 if lane != 'smart_transport' else 6
    keys = np.array([f'{lane if lane != "smart_transport" else "smart_external"}:{i}' for i in range(n)])
    if lane != 'smart_transport':
        pd.DataFrame({'row_key': keys, 'group': np.arange(n)}).to_parquet(tmp_path/'cohort.parquet', index=False)

        pd.DataFrame({'row_key': keys[::-1], 'y': (np.arange(n) % 2)[::-1]}).to_parquet(tmp_path/'labels.parquet', index=False)
        mem = []
        for ctx in I.contexts(lane):
            fold = int(ctx.split('/')[3][1:]); E = {2*fold, 2*fold+1}
            rest = [i for i in range(n) if i not in E]
            train = set(rest if '/half/' not in ctx else rest[:4] if ctx.endswith('h0') else rest[4:])
            mem.extend({'ctx': ctx, 'row': i, 'role': 'eval' if i in E else 'train' if i in train else 'other'} for i in range(n))
        pd.DataFrame(mem).to_parquet(tmp_path/'memberships.parquet', index=False)
        manifest = {'public': {lane: {name: {'path': f'{name}.parquet', 'sha256': ''}
                                      for name in ('labels', 'cohort', 'memberships')}}}
    else:
        pd.DataFrame({'Outcome_Occlusion_MI': np.arange(n) % 2}).to_csv(tmp_path/'smart.csv', index=False)
        pd.DataFrame({'external_row': np.arange(n), 'vector_hash': ['a','a','b','c','d','e']}).to_parquet(tmp_path/'groups.parquet', index=False)
        c['smart_groups'] = 'groups.parquet'
        manifest = {'smart_transport': {'outcome_source': {'path': 'smart.csv', 'sha256': '', 'target': 'Outcome_Occlusion_MI'}}}
    put(tmp_path, 'manifest.json', manifest)
    refs = []
    for ctx in I.contexts(lane):
        rows = np.arange(n) if lane == 'smart_transport' else np.arange(2*int(ctx.split('/')[3][1:]),2*int(ctx.split('/')[3][1:])+2)
        for arm in (I.SMART_ARMS if lane == 'smart_transport' else I.PUBLIC_ARMS):
            name = f'pred_{ctx.replace("/", "_")}_{arm}.parquet'
            raw = np.linspace(.1, .9, len(rows)); cal = raw.copy(); dec = cal >= .5
            if lane == 'smart_transport' and arm in ('ADD_F', 'HGB4_F'):
                frame = pd.DataFrame({'external_row': rows, 'raw': raw, 'calibrated': cal, 'policy_positive': dec,
                                      'arm': arm, 'repeat': int(ctx.split('/r')[1])})
            else:
                frame = pd.DataFrame({'row_key': keys[rows], 'raw': raw, 'calibrated': cal, 'policy_positive': dec})
            frame.to_parquet(tmp_path/name, index=False)
            refs.append({'dataset_id': lane, 'context_id': ctx, 'arm': arm, 'status': 'complete',
                         'prediction_path': name, 'prediction_sha256': I.sha(tmp_path/name), 'cutoff': '.5',
                         'row_order_digest': I.row_digest(keys[rows]), 'raw_digest': I.float_digest(raw),
                         'calibrated_digest': I.float_digest(cal)})
    pd.DataFrame(refs).to_csv(tmp_path/'refs.csv', index=False)
    refresh(c)
    return c


def alter_pred(c, mutation):
    root = Path(c['repo_root']); refs = pd.read_csv(root/'refs.csv', dtype=str, keep_default_na=False)
    name = refs.iloc[0].prediction_path
    df = pd.read_parquet(root/name); mutation(df); df.to_parquet(root/name,index=False)
    refs.loc[0,'prediction_sha256'] = I.sha(root/name)
    refs.loc[0,'raw_digest'] = I.float_digest(df.raw)
    refs.loc[0,'calibrated_digest'] = I.float_digest(df.calibrated)
    if 'row_key' in df: refs.loc[0,'row_order_digest'] = I.row_digest(df.row_key)
    refs.to_csv(root/'refs.csv',index=False);refresh(c)


def test_authentication_does_not_read_arrays(tmp_path, monkeypatch):
    c=fixture(tmp_path)
    monkeypatch.setattr(pd, 'read_parquet', lambda *a,**k: pytest.fail('metadata authentication read arrays'))
    got=I.authenticate(c)
    assert got['status']=='PASS' and got['lanes']['ctg']['arm_cells']==450
    assert not got['outcome_values_read'] and not got['prediction_values_read']


def test_public_key_alignment_and_full_half_memberships(tmp_path):
    c=fixture(tmp_path);cells,groups,inv=I.load_lane(c,'ctg')
    assert len(cells)==450 and inv['events']==5 and len(groups)==10
    assert all(np.array_equal(x['y'],x['rows']%2) for x in cells)
    assert {x['repeat'] for x in cells}=={2027,2028,2029}


def test_smart_historical_control_schema_and_groups(tmp_path):
    c=fixture(tmp_path,'smart_transport');I.authenticate(c)
    cells,groups,inv=I.load_lane(c,'smart_transport')
    assert len(cells)==27 and inv['groups']==5
    assert all(np.array_equal(x['rows'],np.arange(6)) for x in cells)
    assert all(x['half'] is None and x['fold']==0 for x in cells)


def test_requires_config_bound_outcome_opening(tmp_path):
    c=fixture(tmp_path);put(tmp_path,'opening.json',{'evaluation_authorized':False})
    with pytest.raises(ValueError,match='not authorized'):I.load_lane(c,'ctg')
    refresh(c);p=I.read(tmp_path/'opening.json');p['config_sha256']='wrong';put(tmp_path,'opening.json',p)
    with pytest.raises(ValueError,match='opening/config'):I.load_lane(c,'ctg')


def test_reference_registry_rejects_duplicate_or_missing_arm(tmp_path):
    c=fixture(tmp_path);r=pd.read_csv(tmp_path/'refs.csv');r.iloc[:-1].to_csv(tmp_path/'refs.csv',index=False)
    with pytest.raises(ValueError,match='arm/context registry'):I.references(c,'ctg')


def test_payload_hash_drift_rejected_before_values(tmp_path):
    c=fixture(tmp_path);r=pd.read_csv(tmp_path/'refs.csv');p=tmp_path/r.iloc[0].prediction_path
    p.write_bytes(p.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='source hash mismatch'):I.authenticate(c)


def test_duplicate_index_path_rejected(tmp_path):
    c=fixture(tmp_path);info=c['lanes']['ctg'];idx=I.read(tmp_path/info['index']);idx['artifacts'].append(idx['artifacts'][0]);idx['n']+=1
    put(tmp_path,info['index'],idx);f2=I.read(tmp_path/info['f2']);f2['artifact_index_sha256']=I.sha(tmp_path/info['index']);put(tmp_path,info['f2'],f2)
    a=I.read(tmp_path/info['active']);a['F2_sha256']=I.sha(tmp_path/info['f2']);put(tmp_path,info['active'],a)
    for p in (info['index'],info['f2'],info['active']):c['source_bindings'][p]=I.sha(tmp_path/p)
    with pytest.raises(ValueError,match='duplicate index path'):I.authenticate(c)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-0.01,1.01])
def test_rejects_nonfinite_or_out_of_range_calibrated(tmp_path,value):
    c=fixture(tmp_path);alter_pred(c,lambda df:df.__setitem__('calibrated',[value,.9]))
    with pytest.raises(ValueError,match='invalid probability calibrated'):I.load_lane(c,'ctg')


def test_exact_threshold_decision_and_order(tmp_path):
    c=fixture(tmp_path);alter_pred(c,lambda df:df.__setitem__('policy_positive',~df.policy_positive))
    with pytest.raises(ValueError,match='frozen cutoff'):I.load_lane(c,'ctg')


def test_rejects_changed_prediction_row_order(tmp_path):
    c=fixture(tmp_path);alter_pred(c,lambda df:df.__setitem__('row_key',df.row_key.to_numpy()[::-1]))
    with pytest.raises(ValueError,match='row identity/order'):I.load_lane(c,'ctg')


def test_rejects_train_eval_group_overlap(tmp_path):
    c=fixture(tmp_path);co=pd.read_parquet(tmp_path/'cohort.parquet');co.loc[2,'group']=0;co.to_parquet(tmp_path/'cohort.parquet',index=False);refresh(c)
    with pytest.raises(ValueError,match='group overlap'):I.load_lane(c,'ctg')
