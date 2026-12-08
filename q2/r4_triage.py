"""Compare safety scores without treating multiple MCAR views of one beer as calibration units."""
import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
from q2.r4_cal import GuardedMondrian
from q2.r4_caldata import SCRATCH,RATES,DI
from shared.data_loader import load_raw_dataset
from shared.contract_config import OUTPUT_Q2_DIR
D=OUTPUT_Q2_DIR/'round4'
def ts(z,mix):
    p=ndtr((z['ctr'][:,DI]-1)/np.maximum(.19,z['sc'][:,DI]));mech=1-np.prod(1-p,axis=1)
    return (1-mix)*z['risk']+mix*mech
def run(legacy):
 ds=load_raw_dataset(verify_spearman=False);old=pd.read_csv(legacy);assert set(old.split_id)=={'r0_f'+str(i) for i in range(5)}
 records=[]; b=ds.y_defect_union.astype(bool)
 for i in range(5):
    parts=[]
    for k in range(5):
        with (SCRATCH/'caldev'/f'fold{i}_{k}.pkl').open('rb') as h:parts.append(pickle.load(h))
    te=parts[0]['te'];tr0=old[old.split_id=='r0_f'+str(i)]
    for mix in [0.,.35,.70,1.]:
        bu={r:dict(p_oof=np.concatenate([ts(p['ca'][r],mix) for p in parts]),y_true=np.concatenate([b[p['v']] for p in parts]).astype(int)) for r in RATES if r!='basic'}
        for guard in [0.,.04,.08,.16]:
            m=GuardedMondrian(guard).fit(bu)
            for (r,draw) in parts[0]['ev']:
                if r=='basic':continue
                sc=np.mean([ts(p['ev'][r,draw],mix) for p in parts],axis=0);v=m.predict_triage(sc,r)['triage']=='GREEN'
                ov=tr0[(tr0.missing_rate==r)&(tr0.mcar_rep==draw)].set_index('beer').loc[ds.beer_ids[te],'triage'].to_numpy()=='GREEN'
                for mode,g in [('cross',v),('agreement',v&ov),('r3',ov)]:
                    records.append(dict(fold=i,rate=r,draw=draw,mix=mix,guard=guard,mode=mode,
                       green=int(g.sum()),miss=int((g&b[te]).sum()),pos=int(b[te].sum()),n=len(te)))
 pd.DataFrame(records).to_csv(D/'triage_screen.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--legacy',type=Path,required=True);run(p.parse_args().legacy)
