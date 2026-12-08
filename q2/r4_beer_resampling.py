"""Descriptive paired resampling of 250 beer IDs from fixed confirmation OOF predictions."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR,GLOBAL_SEED
from shared.data_loader import load_raw_dataset
from q2.metrics_utils import CORE_40_IDX
from q2.r3_honest import FINE
def run(q1):
 d=OUTPUT_Q2_DIR/'round4';ds=load_raw_dataset(verify_spearman=False);y=ds.Y_sens.to_numpy();idx=np.array([FINE.index(s) for s in ds.y_fine])
 rng=np.random.default_rng(GLOBAL_SEED);boot=rng.integers(0,250,(1500,250));rows=[]
 def add(question,rate,target,ref,v):
    assert len(v)==250 and np.isfinite(v).all()
    dist=v[boot].mean(1);low,high=np.quantile(dist,[.025,.975]);rows.append(dict(task=question,missing_rate=rate,metric=target,reference=ref,mean_delta=v.mean(),lower=low,upper=high,unique_beers=250))
 arrays=[]
 for gen in ['round3','round4']:
    raw=np.load(OUTPUT_Q2_DIR/gen/'heldout_predictions.npz',allow_pickle=False)
    for model in (['Full'] if gen=='round3' else ['Full','A3']):
        ii=np.flatnonzero((raw['model']==model)&(np.char.startswith(raw['split_id'].astype(str),'r1_')|np.char.startswith(raw['split_id'].astype(str),'r2_')))
        ids=raw['beer'][ii]-1
        arr=pd.DataFrame(dict(beer=ids,rate=raw['rate'][ii],style_top1=raw['style'][ii].argmax(1)==idx[ids],core40_mae=abs(raw['sens'][ii][:,CORE_40_IDX]-y[ids][:,CORE_40_IDX]).mean(1),defect_brier=(raw['risk'][ii]-ds.y_defect_union[ids])**2))
        arrays.append((gen,model,arr.groupby(['rate','beer']).mean()))
 new=arrays[1][2]
 for label,b in [('Round3_Full',arrays[0][2]),('strict_A3',arrays[2][2])]:
    delta=new-b
    for rate in [0.,.3,.5,.7]:
        for key in delta:add('Q2',rate,key,label,delta.loc[rate,key].to_numpy())
 f=pd.read_csv(q1/'outputs/q1/round4/formal_intervals.csv.gz');f=f[f.rep>0].copy()
 f['mae_diff']=abs(f.r4-f.truth)-abs(f.r3-f.truth);f['se_diff']=(f.r3-f.truth)**2-(f.r4-f.truth)**2
 for target,g in f.groupby('target'):
    z=g.groupby('beer')[['truth','se_diff','mae_diff']].mean().sort_index();add('Q1',0.,target+'_MAE','Round3',z.mae_diff.to_numpy())
    yy=z.truth.to_numpy();num=z.se_diff.to_numpy();draw=num[boot].mean(1)/yy[boot].var(1);lo,hi=np.quantile(draw,[.025,.975])
    rows.append(dict(task='Q1',missing_rate=0.,metric=target+'_R2',reference='Round3',mean_delta=num.mean()/yy.var(),lower=lo,upper=hi,unique_beers=250))
 pd.DataFrame(rows).to_csv(d/'paired_beer_resampling.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);run(p.parse_args().q1_root)
