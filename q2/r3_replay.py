"""Compare the independent Rep-2 replay and audit Rep-0 against the actual screen predictions."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
def main():
    o=OUTPUT_Q2_DIR;d=o/'round3'
    x=o/'_round3/formal/rep2';y=o/'_round3/independent/rep2'
    tables={}
    for n,keys in [('q2_fold_level_records.csv',['model','split_id','missing_rate','mcar_rep']),
                   ('q2_conformal_fold_records.csv',['split_id','missing_rate','mcar_rep']),
                   ('q2_instrument_block_fold_records.csv',['split_id','model','scenario']),
                   ('q2_eb_fold_records.csv',['split_id','missing_rate','mcar_rep','reference_truth','method'])]:
        a,b=(pd.read_csv(p/n,float_precision='round_trip').set_index(keys).sort_index() for p in (x,y))
        pd.testing.assert_frame_equal(a,b,check_exact=True); tables[n]=len(a)
    a,b=(np.load(p/'r3_heldout.npz',allow_pickle=False) for p in (x,y))
    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    q=pd.read_csv(d/'spectral_screen_points.csv');z=pd.read_csv(o/'q2_fold_level_records.csv')
    q=q[q.rate!='basic'].copy();q['missing_rate']=q.rate.astype(float)
    z=z[(z.repeat==0)&(z.model=='Full')].rename(columns={'mcar_rep':'draw'})
    keys=['missing_rate','draw','fold'];errs={}
    for w,metrics in [(0.,['core40_mae','core40_r2','af30_mae','full50_r2']),(.25,['style_top1'])]:
        pair=q[q.weight==w].merge(z,on=keys,validate='one_to_one',suffixes=('_screen','_full'))
        assert len(pair)==80
        for k in metrics:errs[k]=float(abs(pair[k+'_screen']-pair[k+'_full']).max())
    # The .20 availability router is an individual-beer rule (occasional deviations
    # from nominal mask rates are expected), so do not equate a fixed-rate risk mix.
    assert max(errs.values())<1e-9
    out=dict(replay_comparison='independent full refit, same interpreter, seeds and masks',repeat=2,
             identical_tables=tables,identical_heldout_arrays=a.files,development_replay_max_errors=errs)
    (d/'reproducibility.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':main()
