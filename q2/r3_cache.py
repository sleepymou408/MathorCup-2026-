"""Capture training OOF and held-out predictions for paired postprocessor screens.
Dev access is restricted to repeat zero. The cache contains no fitted estimators.
"""
from pathlib import Path
import argparse, pickle, time
import numpy as np
from shared.contract_config import COARSE_MAP_Q2_22, GLOBAL_SEED, MISSING_RATES, PROJECT_ROOT
from shared.data_loader import (load_raw_dataset, get_or_create_splits, compute_fold_spearman_matrix,
    compute_louvain_from_matrix, generate_mcar_mask, apply_mask)
from q2.multitask_models import fit_fold_pipeline,predict_fold_bundle
from q2.eval_instrument_block_missing import BASIC

def strict_graph(x,columns,seed):
    r=compute_fold_spearman_matrix(x)
    return r,compute_louvain_from_matrix(r,columns,threshold=.40,seed=seed)

def capture(i,folder,spectral=False):
    if i not in range(5): raise ValueError('Development uses Rep-0 only')
    ds=load_raw_dataset(verify_spearman=False)
    sp=get_or_create_splits(ds.y_fine,ds.beer_ids)[i]
    assert sp['repeat']==0
    tr,te=(np.asarray(sp[k]) for k in ('train_idx','test_idx'))
    seed=GLOBAL_SEED+101*i
    r,g=strict_graph(ds.X_raw[tr],ds.chem_cols,seed)
    fine=sorted(COARSE_MAP_Q2_22);coarse=sorted(set(COARSE_MAP_Q2_22.values()))
    y=ds.Y_sens.to_numpy()
    start=time.monotonic()
    bundle=fit_fold_pipeline(ds.X_raw[tr],ds.M_orig[tr],y[tr],ds.y_fine[tr],ds.Y_defect_5[tr],
        ds.chem_cols,fine,coarse,r,g,mode='A3',seed=seed,build_inner_oof=True,spectral=spectral)
    rec={}
    for rate in MISSING_RATES+['basic']:
        for m in range(1 if rate in (0.,'basic') else 5):
            mask=(ds.M_orig[te]|np.array([c not in BASIC for c in ds.chem_cols]) if rate=='basic'
                  else generate_mcar_mask(ds.M_orig,rate,m)[te])
            x=apply_mask(ds.X_raw[te],mask)
            rec[rate,m]=(x,predict_fold_bundle(bundle,x))
    data=dict(tr=tr,te=te,seed=seed,oof=bundle.inner_oof_by_rate,W=bundle.W_sens,rec=rec,
              temp=bundle.style_clean.temperature_,seconds=time.monotonic()-start)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'r0_f{i}.pkl').open('wb') as h:pickle.dump(data,h,protocol=5)
    print('Captured',i,round(data['seconds'],1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folds',nargs='+',type=int)
    p.add_argument('--dir',type=Path,default=PROJECT_ROOT/'outputs/q2/_round3/cache')
    p.add_argument('--spectral',action='store_true');a=p.parse_args()
    for i in a.folds:capture(i,a.dir,a.spectral)
