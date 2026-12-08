"""Read-only verification of the two Round 4 releases in one checkout."""
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from shared.contract_config import PROJECT_ROOT as ROOT, OUTPUT_Q2_DIR as Q2, DATA_DIR
from shared.q1_data_loader import q1_splits,community_map
HERE=ROOT/'integration'
Q1=ROOT/'outputs/q1'
def sha(data):return hashlib.sha256(data).hexdigest()
def load(p):return json.loads(p.read_bytes())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def read(p):return pd.read_csv(p,float_precision='round_trip')
def same(a,b):pd.testing.assert_frame_equal(read(a),read(b),check_exact=True)
def audit(out):
    from q2 import audit_q2_integrity as audit
    saved=audit.OUT;inputs=out/'machine';inputs.mkdir()
    # The unchanged checker writes to its input directory. Preserve the historical report.
    for n in audit.FILES:
        shutil.copyfile(Q2/n,inputs/n)
        assert sha((Q2/n).read_bytes())==sha((inputs/n).read_bytes())
    try:
        audit.OUT=inputs;status=audit.main(['--require-full-15-folds'])
    finally:audit.OUT=saved
    report=load(inputs/'q2_audit_report.json')
    if status or report['n_folds_detected']!=15 or len(report['checks'])!=6 or any(
        c['status']!='PASS' or c['errors'] or c['warnings'] for c in report['checks'].values()):
        raise RuntimeError(f"Strict Q2 audit failed. Inspect {inputs}")
    for n in ('q2_audit_report.json','q2_audit_summary.md'):shutil.copyfile(inputs/n,out/n)
    return dict(checks=6,status='PASS',errors=0,warnings=0,folds=15)
def files_and_contract():
    spec=load(HERE/'frozen_files.json')
    for name,d in spec['files'].items():
        b=(ROOT/name).read_bytes()
        if d['mode']=='lf':b=b.replace(b'\r\n',b'\n')
        if sha(b)!=d['sha256']:raise ValueError('Frozen object differs: '+name)
    prov=load(Q2/'round4/provenance.json')
    differences={}
    for name,h in prov['producing_and_checkout_file_hashes'].items():
        current=sha((ROOT/name).read_bytes())
        if h!=current:differences[name]=dict(round4=h,integration=current)
    name='shared/contract_config.py'
    if set(differences)!={name} or differences[name]['integration']!=spec['integration_config_bytes_sha256']:
        raise ValueError(f"Unexpected production-source fingerprint difference: {differences}")
    for path,h in ((Q1/'round4/lock.json',prov['q1_lock_sha256']),(Q2/'round4/lock.json',prov['q2_lock_sha256'])):
        assert sha(path.read_bytes())==h
    for n,h in prov['unchanged_inputs'].items():
        # Compare the original four CSV byte fingerprints without opening a workbook.
        assert sha((DATA_DIR/n).read_bytes())==h,n
    canonical=lambda obj: json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    assert sha(canonical(q1_splits()))==spec['q1_original_splits_semantic_sha256']
    m=community_map();assert m==load(ROOT/'shared/louvain_communities_q1_flat.json')
    assert set(m.values())=={'isolated',*(f'C{i}' for i in range(9))}
    assert len(m)==231 and list(m.values()).count('isolated')==15 and list(m.values()).count('C3')==25
    return dict(frozen_files=len(spec['files']),seen_by_source=spec['counts'],q1_q2_locks_exact=True,
                q1_split_ID_order_identical=15,communities=9,isolates=15,source_hash_difference=differences)
def q1_metrics(out):
    from q1 import r4_verify as v
    dst=out/'q1_recompute';dst.mkdir();od=dst/'round4';od.mkdir()
    for n in ('lock.json','formal_oof.csv.gz','dev_oof.csv.gz'):shutil.copyfile(Q1/'round4'/n,od/n)
    selected=load(od/'lock.json')['recipe']
    shutil.copytree(Q1/'round4'/selected,od/selected)
    if selected!='control':shutil.copytree(Q1/'round4/control',od/'control')
    for n in ('q1_counterfactual_consensus.csv','q1_counterfactual_vectors_231.csv','q1_counterfactual_recipes.csv','recipe_paired.csv'):
        shutil.copyfile(Q1/n,dst/n)
    restore=v.D,v.OUT,v.SAVE
    try:
        v.D,v.OUT,v.SAVE=od,dst,Q1/'round3';v.main()
    finally:v.D,v.OUT,v.SAVE=restore
    for n in ('formal_intervals.csv.gz','repeat_comparison.csv','comparison.csv','residual_strata.csv'):same(od/n,Q1/'round4'/n)
    same(dst/'q1_cv_model_comparison.csv',Q1/'q1_cv_model_comparison.csv')
    a=load(od/'acceptance.json')
    assert a==load(Q1/'round4/acceptance.json') and a['decision']=='KEEP'
    assert load(od/'recipe_training_ids.json')==load(Q1/'round4/recipe_training_ids.json')
    return dict(beer_endpoint_records=6750,max_numeric_difference=0,chemistry_guards=sum(s['passing'] for s in a['safety']),release_decision=a['decision'])
def q2_metrics():
    from shared.data_loader import load_raw_dataset
    from q2.r3_honest import FINE
    from q2.metrics_utils import evaluate_predictions,CORE_40_IDX as core
    ds=load_raw_dataset(verify_spearman=False);yt=ds.Y_sens.to_numpy()
    splits={s['split_id']:set(s['test_beers']) for s in load(ROOT/'shared/splits_3x5.json')['splits']}
    ref=read(Q2/'q2_fold_level_records.csv').set_index(['model','split_id','missing_rate','mcar_rep'])
    worst=0.
    with np.load(Q2/'round4/heldout_predictions.npz',allow_pickle=False) as arr:
        raw={k:arr[k] for k in arr.files}
    index=['model','split_id','rate','draw'];g=pd.DataFrame({k:raw[k] for k in index}).groupby(index).groups
    assert len(g)==480 and len(raw['beer'])==24000
    for k,ii in g.items():
        ii=np.asarray(ii);b=raw['beer'][ii]-1;assert set(b+1)==splits[k[1]]
        truth=np.array([FINE.index(s) for s in ds.y_fine[b]])
        d=evaluate_predictions(truth,raw['style'][ii],yt[b],raw['sens'][ii],ds.y_defect_union[b],raw['risk'][ii])
        expected=ref.loc[k,list(d)].to_numpy(float);actual=np.array(list(d.values()));np.testing.assert_array_equal(actual,expected)
    ref=read(Q2/'q2_conformal_fold_records.csv').set_index(['split_id','missing_rate','mcar_rep'])
    with np.load(Q2/'round4/heldout_intervals.npz',allow_pickle=False) as arr: iv={k:arr[k] for k in arr.files}
    idx=['split_id','rate','draw'];groups=pd.DataFrame({k:iv[k] for k in idx}).groupby(idx).groups
    assert len(groups)==240
    for k,ii in groups.items():
        ii=np.asarray(ii);beers=iv['beer'][ii]-1;assert set(beers+1)==splits[k[0]]
        y=yt[beers];lo,up,jl,ju=[iv[n][ii] for n in ('lower','upper','joint_lower','joint_upper')]
        cov=(lo<=y)&(y<=up);sets=iv['sets'][ii];yi=np.array([FINE.index(s) for s in ds.y_fine[beers]])
        d=dict(marginal_coverage_core40=cov[:,core].mean(),marginal_coverage_full50=cov.mean(),
               joint_coverage_core40=((jl<=y[:,core])&(y[:,core]<=ju)).all(1).mean(),mean_piw_core40=(up-lo)[:,core].mean(),
               mean_joint_piw_core40=np.array(ju-jl,order='F' if iv['joint_upper'].flags.f_contiguous else 'C',copy=True).mean(),
               aps_coverage=sets[np.arange(len(yi)),yi].mean(),aps_mean_set_size=sets.sum(1).mean(),triage_green_rate=iv['green'][ii].mean())
        np.testing.assert_array_equal(np.array(list(d.values())),ref.loc[k,list(d)].to_numpy(float))
    cross=read(Q2/'round4/cross/cross_2x2.csv')
    assert len(cross)==12 and not cross.duplicated(['q1_generation','q2_generation','beer']).any()
    for key,n in [('r3',Q1/'round4/control'),('r4',Q1)]:
        for name,h in load(Q2/'round4/cross/recipe_input_sha256.json')[key].items():assert sha((n/name).read_bytes())==h
    return dict(point_records=24000,point_fold_mask_groups=480,interval_set_groups=240,max_point_delta=0,max_interval_metric_delta=0,cross_2x2_rows=len(cross))
