import ast,csv,hashlib,json,runpy,shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from shared import q1_data_loader as q1
from shared import data_loader as q2
from integration import b2_native_gbdt as b2
from integration.community_views import render
from integration.validate import ROOT,Q1,HERE,files_and_contract
from integration.formal_replay import prepare

def test_two_official_layouts_and_precedence(tmp_path):
    src=ROOT/'shared/contract_config.py';f=tmp_path/'shared/contract_config.py';f.parent.mkdir();shutil.copyfile(src,f)
    root=tmp_path/'附件';nested=tmp_path/'2026年MathorCup大数据挑战赛-赛道A复赛/附件'
    nested.mkdir(parents=True)
    assert runpy.run_path(str(f))['DATA_DIR']==nested
    root.mkdir()
    assert runpy.run_path(str(f))['DATA_DIR']==root
    assert q1.DATA==q2.DATA_DIR

def test_original_split_order_and_release_checksums():
    receipt=files_and_contract()
    assert receipt['q1_split_ID_order_identical']==15 and receipt['q1_q2_locks_exact']
    assert set(receipt['source_hash_difference'])=={'shared/contract_config.py'}
    for s in q1.q1_splits():
        assert len(s['train'])==200 and len(s['test'])==50 and not set(s['train'])&set(s['test'])

def test_separate_loaders_do_not_parse_any_workbook_for_training():
    with patch.object(pd,'ExcelFile',side_effect=AssertionError('unexpected workbook')),patch.object(pd,'read_excel',side_effect=AssertionError('unexpected worksheet')):
        raw=q1.load_raw()
        d=q2.load_raw_dataset(verify_spearman=False)
    assert set(raw)=={'t1','t4','t7'} and d.X_raw.shape==(250,231) and raw['t1'].beer.tolist()==d.beer_ids.tolist()

def test_threshold_reader_is_explicit_and_limited():
    for n,cols in [('01_chemical_shifts.py',{'field_name_R','threshold_median','unit','origin_paper'}),('04_counterfactual_recipes.py',{'field_name_R','unit'})]:
        tree=ast.parse((ROOT/'q1'/n).read_text(encoding='utf-8-sig'))
        calls=[v for v in ast.walk(tree) if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr=='read_excel']
        assert len(calls)==1
        kw={v.arg:ast.literal_eval(v.value) for v in calls[0].keywords}
        assert kw['sheet_name']=='Sensory thresholds' and set(kw['usecols'])==cols

def test_community_views_keep_all_other_cells_and_exact_c3(tmp_path):
    m=q1.community_map();assert list(m.values()).count('isolated')==15
    assert set(m.values())=={'isolated',*(f'C{i}' for i in range(9))}
    assert render(tmp_path)==231
    for p in (HERE/'communities').glob('*.csv'):
        assert (tmp_path/p.name).read_text(encoding='utf8')==p.read_text(encoding='utf8')
    def rows(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    old=rows(Q1/'q1_chemical_shifts.csv')
    exact=[r for r in old if r['field'] in m]
    assert {k for k,v in m.items() if v=='C3'}=={r['field'] for r in exact if r['community']=='M4'}
    for src,row in zip(exact,rows(tmp_path/'q1_chemical_shifts.csv'),strict=True):
        assert row.pop('historical_community')==src['community']
        assert row.pop('community')==m[src['field']] and row=={k:v for k,v in src.items() if k!='community'}

def test_cold_replay_excludes_formal_results_and_uses_local_inputs(tmp_path):
    inputs=tmp_path/'fixture';inputs.mkdir()
    for n in ('1.csv','2.csv','4.csv','7.csv','8.xlsx','beer_data_set.csv'):(inputs/n).write_bytes(b'test input')
    dst=tmp_path/'cold'
    with patch('integration.formal_replay.DATA_DIR',inputs):a,b=prepare(dst)
    assert (dst/'附件/8.xlsx').exists() and (a/'round4/lock.json').is_file() and (b/'round4/lock.json').is_file()
    assert not (a/'round4/formal_oof.csv.gz').exists() and not (b/'round4/heldout_predictions.npz').exists()
    assert not (a/'q1_counterfactual_vectors_231.csv').exists() and not (b/'round4/cross').exists()
    assert runpy.run_path(str(dst/'shared/contract_config.py'))['DATA_DIR']==dst/'附件'

def test_reviewer_native_nan_and_training_beer_weights():
    rng=np.random.default_rng(2026);x=rng.normal(size=(60,6));x[::3,0]=np.nan
    for aug,n in [(False,60),(True,240)]:
        views,ids,w=b2.training_views(x,aug,2026)
        assert len(views)==n and np.allclose(np.bincount(ids,weights=w),1) and np.isnan(views[ids%3==0,0]).all()
    keys=np.arange(len(x));m=b2.fit(x,keys%3,rng.normal(size=(len(x),3)),keys%2,True,2026)
    a=b2.predict(m,x[:2],3);b=b2.predict(m,x[[1]],3)
    for p,q in zip(a,b):np.testing.assert_array_equal(p[1],q[0]);assert np.isfinite(q).all()
    np.testing.assert_allclose(a[0].sum(1),1)
