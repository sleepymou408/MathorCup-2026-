from pathlib import Path
import pickle
import numpy as np,pandas as pd
from shared.contract_config import PROJECT_ROOT
from shared.data_loader import load_raw_dataset
from q2.r3_honest import HonestCalibration,FINE,CORE_40_IDX
from q2.r3_policy import StylePrior
from q2.round3_heads import ChemistryKernel
from q2.round2_settings import untempered_style_probs
from q2.union_risk import UnionRiskFusion
from q2.metrics_utils import evaluate_predictions
from scipy.stats import spearmanr
OUT=PROJECT_ROOT/'outputs/q2/round3'
def main():
    ds=load_raw_dataset(verify_spearman=False);y=ds.Y_sens.to_numpy();recs=[];cal=[];counts=[]
    yi=np.array([FINE.index(c) for c in ds.y_fine])
    for i in range(5):
        with (OUT.parent/f'_round3/cache/r0_f{i}.pkl').open('rb') as h:q=pickle.load(h)
        tr,te,seed=q['tr'],q['te'],q['seed'];bs=q['oof']
        honest=HonestCalibration().fit(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols,seed,marginal=1.,joint=1.)
        aux=ChemistryKernel().fit(ds.X_raw[tr],y[tr],ds.y_fine[tr],ds.chem_cols)
        prior=StylePrior().fit(y[tr],ds.y_fine[tr])
        head=UnionRiskFusion(seed=seed).fit(bs,ds.y_defect_union[tr],ds.chem_cols,calibrate_triage=False)
        for (r,m),(x,z) in q['rec'].items():
            rr=.7 if r=='basic' else r
            az=aux.predict(x);pf=.75*untempered_style_probs(z['p_fine'],q['temp'])+.25*az['style']
            old,_,p5=head.predict(z)
            v=prior.predict(pf)
            for w in (0.,.15,.30,.50):
                pc=(1-w)*p5+w*v[:,50:55]
                p=head.models_[0].predict_proba(pc)*(1-w)+w*v[:,55]
                ys=(1-w)*z['y_sens']+w*v[:,:50]
                recs.append(dict(fold=i,rate=r,draw=m,weight=w,**evaluate_predictions(yi[te],pf,y[te],ys,ds.y_defect_union[te],p)))
            itv,sets,score,ctr,key=honest.predict(x,z,rr)
            truth=ds.y_defect_union[te].astype(bool);labels=honest.tri.predict_triage(score,rr)['triage']
            counts.append(dict(fold=i,rate=r,draw=m,green=(labels=='GREEN').sum(),false_green=((labels=='GREEN')&truth).sum(),positive=truth.sum(),**honest.tri.evaluate(truth.astype(int),score,rr)))
            e=abs(y[te]-ctr);c=CORE_40_IDX;sc,sj=(itv['scale'],None)
            # Independent calibration band's endpoints; the main point is always included.
            for fm,fj in [(1.,1.),(1.02,1.04),(1.04,1.08)]:
                # Reconstruct pre-hull widths by distance to the nearer endpoint.
                h=np.minimum(ctr-itv['lower'],itv['upper']-ctr)*fm
                hc=np.minimum(ctr[:,c]-itv['joint_lower'],itv['joint_upper']-ctr[:,c])*fj
                lo=np.minimum(ctr-h,z['y_sens']);hi=np.maximum(ctr+h,z['y_sens'])
                jl=np.minimum(ctr[:,c]-hc,z['y_sens'][:,c]);ju=np.maximum(ctr[:,c]+hc,z['y_sens'][:,c])
                cal.append(dict(fold=i,rate=r,draw=m,fm=fm,fj=fj,marginal=((lo<=y[te])&(y[te]<=hi))[:,c].mean(),
                    joint=((jl<=y[te][:,c])&(y[te][:,c]<=ju)).all(1).mean(),width=(hi-lo)[:,c].mean(),joint_width=(ju-jl).mean(),
                    raps=np.mean([a in b for a,b in zip(yi[te],sets['sets'])]),size=np.mean(sets['set_sizes'])))
        print('honest',i,flush=True)
    for n,a in [('screen_prior',recs),('screen_honest_cal',cal),('screen_honest_triage',counts)]:
        pd.DataFrame(a).to_csv(OUT/(n+'.csv'),index=False)
if __name__=='__main__':main()
