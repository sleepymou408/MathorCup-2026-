"""Paired Rep-0 screens from the same strict backbone, with identical mask draws."""
import json,pickle
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import PROJECT_ROOT, MISSING_RATES
from shared.data_loader import load_raw_dataset
from q2.round3_heads import *
from q2.round2_settings import regression_calibrator,style_calibrator,untempered_style_probs
from q2.union_risk import UnionRiskFusion
from q2.eb_defect_risk import GeneralizedNoisyOR
from q2.metrics_utils import CORE_40_IDX,evaluate_predictions
from q2.eval_instrument_block_missing import reg_oof
from q2.conformal_engine import MondrianRiskTriage
OUT=PROJECT_ROOT/'outputs/q2/round3'
def screen(spectral=False):
    ds=load_raw_dataset(verify_spearman=False);y=ds.Y_sens.to_numpy();recs=[];cal=[];pts=[];counts=[]
    yi=np.array([FINE.index(c) for c in ds.y_fine])
    for i in range(5):
        with (OUT.parent/('_round3/spectral' if spectral else '_round3/cache')/f'r0_f{i}.pkl').open('rb') as h:q=pickle.load(h)
        tr,te,seed=q['tr'],q['te'],q['seed'];bs=q['oof']
        aux=ChemistryKernel().fit(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols)
        split=SplitTriage().fit(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols,seed)
        sub=aux_oof(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols,seed,bs)
        head=UnionRiskFusion(seed=seed).fit(bs,ds.y_defect_union[tr],ds.chem_cols,calibrate_triage=False)
        # Legacy operational score for a matched, historical-method comparator only.
        op=GeneralizedNoisyOR(l2=.05).fit(np.vstack([bs[r]['p_def5_base'] for r in (0.,.5)]),np.tile(ds.y_defect_union[tr],2))
        oldtri=MondrianRiskTriage().fit({r:dict(y_true=ds.y_defect_union[tr],p_oof=op.predict_proba(b['p_def5_base'])) for r,b in bs.items()})
        for w in [0.,.25,.5]:
            breg={r:dict(y_true=y[tr],y_pred=(1-w)*b['y_sens_pred']+w*sub[r]['sens'],var_imp=b['var_imp'],sd_ens=b['sd_ens'],sample_id=ds.beer_ids[tr]) for r,b in bs.items()}
            baps={r:dict(y_true_idx=yi[tr],probs=(1-w)*b['p_fine_raw']+w*sub[r]['style'],sample_id=ds.beer_ids[tr]) for r,b in bs.items()}
            cp=regression_calibrator(seed).fit(breg,q['W'],core_idx=CORE_40_IDX)
            aps=style_calibrator(seed).fit(baps)
            for (r,m),(x,z) in q['rec'].items():
                rr=.7 if r=='basic' else r
                az=aux.predict(x);risk,_,_=risk_blend(head,z,az,w)
                pf=(1-w)*untempered_style_probs(z['p_fine'],q['temp'])+w*az['style']
                ys=(1-w)*z['y_sens']+w*az['sens']
                mtr=evaluate_predictions(yi[te],pf,y[te],ys,ds.y_defect_union[te],risk)
                recs.append(dict(fold=i,rate=r,draw=m,weight=w,**mtr))
                if w in (0.,.25,.5):
                    apsm=aps.evaluate(yi[te],pf,rr)
                    itv=cp.predict_intervals(ys,z['var_imp'],rr,sd_ens=z['sd_ens'])
                    for factor in [1.,1.04,1.08]:
                        c=CORE_40_IDX;h=itv['width'][:,c]/2;hj=itv['joint_width']/2
                        err=abs(y[te][:,c]-ys[:,c])
                        cal.append(dict(fold=i,rate=r,draw=m,weight=w,factor=factor,
                                marginal=(err<=h*(1+(factor-1)/2)).mean(),joint=(err<=hj*factor).all(1).mean(),
                                width=2*h.mean()*(1+(factor-1)/2),joint_width=2*hj.mean()*factor,
                                raps=apsm['coverage'],size=apsm['mean_set_size']))
                if w==0.:
                    for name,tri,score in [('old',oldtri,op.predict_proba(z['p_def5_base'])),('split',split.mondrian,split.score(x))]:
                        labels=tri.predict_triage(score,rr)['triage'];target=ds.y_defect_union[te].astype(bool)
                        counts.append(dict(fold=i,rate=r,draw=m,policy=name,n=len(te),positive=target.sum(),green=(labels=='GREEN').sum(),false_green=((labels=='GREEN')&target).sum(),**tri.evaluate(target.astype(int),score,rr)))
                if r in (0.,.7,'basic') and m==0:
                    pts.extend(dict(fold=i,beer=b,rate=r,weight=w,truth=t,score=p) for b,t,p in zip(ds.beer_ids[te],ds.y_defect_union[te],risk))
        print('screen',i,flush=True)
    OUT.mkdir(exist_ok=True)
    for name,data in [('screen_points',recs),('screen_calibration',cal),('screen_triage',counts),('screen_risk_cases',pts)]:
        pd.DataFrame(data).to_csv(OUT/(('spectral_' if spectral else '')+name+'.csv'),index=False)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--spectral',action='store_true');screen(p.parse_args().spectral)
