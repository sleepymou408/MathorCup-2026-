"""Screen the entire locked proposal on A3-spectral Rep-0 caches and the five nested calibration predictions."""
import argparse,pickle,json
from types import SimpleNamespace
from pathlib import Path
import numpy as np,pandas as pd
from q2.r4_release import Release
from q2.r4_cal import CrossSets
from q2.r4_caldata import SCRATCH,DI,FINE
from q2.metrics_utils import evaluate_predictions
from q2.round2_settings import production_risk
from shared.contract_config import OUTPUT_Q2_DIR
from shared.data_loader import load_raw_dataset,get_or_create_splits
D=OUTPUT_Q2_DIR/'round4'
def run(cache):
 cfg=json.loads((D/'proposal.json').read_text()); ds=load_raw_dataset(verify_spearman=False);y=ds.Y_sens.to_numpy()
 yi=np.array([FINE.index(i) for i in ds.y_fine]);union=ds.y_defect_union;rows=[]
 for i in range(5):
    with (cache/f'r0_f{i}.pkl').open('rb') as h:q=pickle.load(h)
    tr,te,seed=q['tr'],q['te'],q['seed'];sp=get_or_create_splits(ds.y_fine,ds.beer_ids)[i];assert sp['repeat']==0 and np.array_equal(te,sp['test_idx'])
    b=SimpleNamespace(inner_oof_by_rate=q['oof'],style_clean=SimpleNamespace(temperature_=q['temp']))
    head=production_risk(b,union[tr],ds.chem_cols,seed);rel=Release().fit_point(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols,b,head,seed,cfg)
    parts=[]
    for k in range(5):
        with (SCRATCH/'caldev'/f'fold{i}_{k}.pkl').open('rb') as h:parts.append(pickle.load(h))
    cross=CrossSets().setup([p['ca'] for p in parts],[(y[p['v']],yi[p['v']],union[p['v']]) for p in parts],cfg['cal'])
    for (r,m),(x,z) in q['rec'].items():
        out,rr,_,_=rel.point(x,z);met=evaluate_predictions(yi[te],out['p_fine'],y[te],out['y_sens'],union[te],rr)
        it,aps,sc,ctr,key=cross.from_views([p['ev'][r,m] for p in parts],r,out)
        ev=cross.evaluate(it,ctr,key,out,y[te]);gr=cross.tri.predict_triage(sc,.7 if r=='basic' else r)['triage']=='GREEN'
        rows.append(dict(fold=i,rate=r,draw=m,**met,**ev,raps=np.mean([j in v for j,v in zip(yi[te],aps['sets'])]),size=np.mean(aps['set_sizes']),green=int(gr.sum()),false_green=int((gr&union[te].astype(bool)).sum()),n_pos=int(union[te].sum())))
    print('joint dev',i,flush=True)
 pd.DataFrame(rows).to_csv(D/'combined_screen.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);run(p.parse_args().cache)
