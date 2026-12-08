import pickle,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from q2.r4_cal import CrossSets,GuardedMondrian,C
from q2.r4_caldata import SCRATCH,RATES,FINE,DI
from shared.data_loader import load_raw_dataset
from shared.contract_config import OUTPUT_Q2_DIR
D=OUTPUT_Q2_DIR/'round4'
def run(cache):
 ds=load_raw_dataset(verify_spearman=False);y=ds.Y_sens.to_numpy();fi=np.array([FINE.index(a) for a in ds.y_fine]);union=ds.y_defect_union;rows=[]
 for i in range(5):
    with (cache/f'r0_f{i}.pkl').open('rb') as f:b=pickle.load(f)
    records=[]
    for k in range(5):
        with (SCRATCH/'caldev'/f'fold{i}_{k}.pkl').open('rb') as f:records.append(pickle.load(f))
    assert all(np.array_equal(p['te'],b['te']) for p in records)
    te=b['te'];labels=[(y[p['v']],fi[p['v']],union[p['v']]) for p in records]
    for mf,jf,hyb,alpha in [(1.02,1.,0.,.10),(1.035,1.025,.50,.10),(1.05,1.045,.8,.09),(1.05,1.075,.8,.085),(1.05,1.09,.50,.085)]:
        cfg=dict(marginal=mf,joint=jf,hybrid=hyb,set_alpha=alpha,guard=0)
        h=CrossSets().setup([p['ca'] for p in records],labels,cfg)
        for (r,draw),(x,main) in b['rec'].items():
            views=[p['ev'][r,draw] for p in records];it,ap,score,ctr,key=h.from_views(views,r,main)
            ev=h.evaluate(it,ctr,key,main,y[te]);aps=np.mean([j in v for j,v in zip(fi[te],ap['sets'])])
            for guard in (0.,.12,.25):
                tri=GuardedMondrian(guard).fit(h.tri_buckets);flags=tri.predict_triage(score,.7 if r=='basic' else r)['triage'];green=flags=='GREEN'
                rows.append(dict(fold=i,rate=r,draw=draw,**{**cfg,'guard':guard},**ev,raps=aps,size=np.mean(ap['set_sizes']),green=int(green.sum()),false_green=int((green&union[te].astype(bool)).sum()),positive=int(union[te].sum())))
    print('cal eval',i,flush=True)
 pd.DataFrame(rows).to_csv(D/'cal_screen.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);run(p.parse_args().cache)
