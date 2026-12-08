"""Generate nested Full predictions for held-out calibration beers. No calibration outcome enters any model fit."""
import pickle
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from q2.r3_honest import FINE,COARSE,DI,graph,joint_scale
from q2.round3_heads import ChemistryKernel,aux_oof
from q2.round3_release import Release as R3,spec
from q2.multitask_models import fit_fold_pipeline,predict_fold_bundle,_fit_temperature,_safe_log_probs
from q2.round2_settings import production_risk,regression_calibrator
from q2.eval_instrument_block_missing import BASIC,reg_oof
from q2.metrics_utils import CORE_40_IDX
from shared.contract_config import GLOBAL_SEED,MISSING_RATES,OUTPUT_Q2_DIR
from shared.data_loader import load_raw_dataset,get_or_create_splits,generate_mcar_mask,apply_mask
SCRATCH=OUTPUT_Q2_DIR/'_round4'
RATES=list(MISSING_RATES)+['basic']
def partitions(n,seed):
    folds=list(KFold(5,shuffle=True,random_state=seed+421).split(np.arange(n)))
    assert sorted(np.concatenate([v for _,v in folds]))==list(range(n))
    return folds
def masked(x,r,mask_basic,seed):
    m=~np.isfinite(x)
    return apply_mask(x,m|mask_basic if r=='basic' else generate_mcar_mask(m,r,0,extra_seed_offset=seed+109))
class Member:
    def fit(self,x,y,fine,cols,seed):
        mat,gr=graph(x,cols,seed)
        self.basic=np.array([j not in BASIC for j in cols])
        self.b=fit_fold_pipeline(x,~np.isfinite(x),y,fine,(y[:,DI]>1).astype(int),cols,FINE,COARSE,mat,gr,mode='A3',seed=seed,spectral=True)
        self.p=R3(); self.p.bundle=self.b; self.p.config=spec()
        flags=(y[:,DI]>1).any(1).astype(int)
        self.p.head=production_risk(self.b,flags,cols,seed)
        self.p.aux=ChemistryKernel().fit(x,y,fine,cols)
        b=self.b.inner_oof_by_rate[0.]
        ax=aux_oof(x,y,fine,cols,seed,{0.:b})[0.]
        w=self.p.config['style_weight']
        self.p.temperature=_fit_temperature(_safe_log_probs((1-w)*b['p_fine_raw']+w*ax['style']),np.array([FINE.index(j) for j in fine]))
        self.cp=regression_calibrator(seed).fit(reg_oof(self.b),self.b.W_sens,core_idx=CORE_40_IDX)
        return self
    def predict(self,x):
        base=predict_fold_bundle(self.b,x)
        z,risk,_,_=self.p.point(x,base)
        sc,sj=joint_scale(self.cp,base)
        return dict(ctr=z['y_sens'],style=z['p_fine'],risk=risk,sc=np.maximum(sc,1e-6),sj=np.maximum(sj,1e-6))
def dev(i):
    if i not in range(5):raise ValueError('Rep-0 development only')
    data=load_raw_dataset(verify_spearman=False);s=get_or_create_splits(data.y_fine,data.beer_ids)[i]; assert s['repeat']==0
    tr,te=(np.array(s[k]) for k in ('train_idx','test_idx'));x=data.X_raw;y=data.Y_sens.to_numpy();f=data.y_fine
    seed=GLOBAL_SEED+101*i;basic=np.array([c not in BASIC for c in data.chem_cols])
    evals={(r,m):(apply_mask(x[te],data.M_orig[te]|basic) if r=='basic' else apply_mask(x[te],generate_mcar_mask(data.M_orig,r,m)[te])) for r in RATES for m in range(1 if r in ('basic',0.) else 5)}
    for k,(it,iv) in enumerate(partitions(len(tr),seed)):
        t,v=tr[it],tr[iv]
        model=Member().fit(x[t],y[t],f[t],data.chem_cols,seed+733+29*k)
        ca={r:model.predict(masked(x[v],r,basic,seed)) for r in RATES}
        ev={key:model.predict(a) for key,a in evals.items()}
        dest=SCRATCH/'caldev'/f'fold{i}_{k}.pkl';dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('wb') as h:pickle.dump(dict(ca=ca,ev=ev,t=t,v=v,te=te),h,protocol=5)
        print(i,k,flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(dev,range(5)))
