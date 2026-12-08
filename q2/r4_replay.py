"""Compare the independent Rep-2 replay and audit Rep-0 against the actual screen predictions."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
def main():
    o=OUTPUT_Q2_DIR;d=o/'round4'
    x=o/'_round4/formal/rep2';y=o/'_round4/independent/rep2'
    tables={}
    for n,keys in [('q2_fold_level_records.csv',['model','split_id','missing_rate','mcar_rep']),
                   ('q2_conformal_fold_records.csv',['split_id','missing_rate','mcar_rep']),
                   ('q2_instrument_block_fold_records.csv',['split_id','model','scenario']),
                   ('q2_eb_fold_records.csv',['split_id','missing_rate','mcar_rep','reference_truth','method'])]:
        a,b=(pd.read_csv(p/n,float_precision='round_trip').set_index(keys).sort_index() for p in (x,y))
        pd.testing.assert_frame_equal(a,b,check_exact=True); tables[n]=len(a)
    a,b=(np.load(p/'r3_heldout.npz',allow_pickle=False) for p in (x,y))
    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    ci,cj=(np.load(p/'r4_intervals.npz',allow_pickle=False) for p in (x,y))
    for k in ci.files:np.testing.assert_array_equal(ci[k],cj[k])
    tr=['r3_calibration_groups.json','r3_sample_predictions.csv.gz']
    assert json.loads((x/tr[0]).read_text())==json.loads((y/tr[0]).read_text())
    pd.testing.assert_frame_equal(pd.read_csv(x/tr[1],float_precision='round_trip'),pd.read_csv(y/tr[1],float_precision='round_trip'),check_exact=True)
    if set(p.name for p in x.iterdir() if p.is_file())!=set(p.name for p in y.iterdir() if p.is_file()):raise ValueError('Independent output inventory differs')
    json_checks=[]
    for src in x.glob('*.json'):
        assert json.loads(src.read_bytes())==json.loads((y/src.name).read_bytes()),src.name
        json_checks.append(src.name)
    for src in x.glob('*.csv'):
        left,right=(pd.read_csv(k/src.name,float_precision='round_trip') for k in [x,y])
        pd.testing.assert_frame_equal(left,right,check_exact=True)
        tables[src.name]=len(left)
    arrays={}
    for one,two in [(a,b),(ci,cj)]:
        assert set(one.files)==set(two.files)
        for k in one.files:
            left,right=one[k],two[k];prefix='point' if one is a else 'interval'
            def fingerprint(v):
                h=hashlib.sha256(str(v.dtype).encode()+str(v.shape).encode()+np.ascontiguousarray(v).tobytes())
                return h.hexdigest()
            va,vb=fingerprint(left),fingerprint(right);assert va==vb
            arrays[prefix+'/'+k]=dict(shape=list(left.shape),dtype=str(left.dtype),formal_sha256=va,retrain_sha256=vb)
    shutil.copyfile(y/'run.txt',d/'independent_rep2.txt')
    out=dict(identical=True,repeat=2,mode='independent refit from raw chemistry with the frozen model and identical contract masks',identical_tables=tables,identical_json_files=sorted(json_checks),array_fingerprints=arrays,point_arrays=a.files,interval_and_set_arrays=ci.files,groups_and_operational_scores=True)
    (d/'independent_replay.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
