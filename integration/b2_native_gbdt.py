"""Optional reviewer control. Isolated LightGBM with native NaNs. No release file is written."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from lightgbm import LGBMClassifier,LGBMRegressor
from shared.contract_config import GLOBAL_SEED,MCAR_REPEATS,MISSING_RATES,OUTPUT_DIR,SHARED_DIR,COARSE_MAP_Q2_22
from shared.data_loader import load_raw_dataset,generate_mcar_mask,apply_mask
from q2.eval_instrument_block_missing import instrument_masks
from q2.metrics_utils import evaluate_predictions

def training_views(x,aug,seed):
    idx=np.arange(len(x));views=[x]
    if aug:
        for rate in MISSING_RATES:
            if rate:
                mask=generate_mcar_mask(~np.isfinite(x),rate,0,extra_seed_offset=seed)
                views.append(apply_mask(x,mask))
    return np.vstack(views),np.tile(idx,len(views)),np.full(len(idx)*len(views),1/len(views))

def fit(x,fine,sens,risk,aug,seed):
    xx,ids,w=training_views(x,aug,seed)
    param=dict(n_estimators=65,num_leaves=7,max_depth=3,min_child_samples=10,learning_rate=.055,
               reg_lambda=2.,verbosity=-1,n_jobs=1,random_state=seed,deterministic=True,force_col_wise=True)
    def est(cls,y):
        with np.errstate(invalid='ignore'):
            return cls(**param).fit(xx,y[ids],sample_weight=w)
    return est(LGBMClassifier,fine),[est(LGBMRegressor,v) for v in sens.T],est(LGBMClassifier,risk)

def predict(model,x,nclass):
    style,ch,head=model
    # The Booster accepts the original numpy chemistry directly, including its NaNs.
    pp=style.booster_.predict(x,num_threads=1);p=np.zeros((len(x),nclass))
    if pp.ndim==1:pp=np.column_stack([1-pp,pp])
    p[:,style.classes_.astype(int)]=pp
    return p,np.column_stack([h.booster_.predict(x,num_threads=1) for h in ch]),head.booster_.predict(x,num_threads=1)

def run():
    ds=load_raw_dataset(verify_spearman=False);fine=sorted(COARSE_MAP_Q2_22)
    yi=np.array([fine.index(v) for v in ds.y_fine]);y=ds.Y_sens.to_numpy();risk=ds.y_defect_union.astype(int)
    sp=json.loads((SHARED_DIR/'splits_3x5.json').read_bytes())['splits']
    masks=instrument_masks(ds.chem_cols,json.loads((SHARED_DIR/'louvain_communities_231.json').read_bytes()))
    assert len(sp)==15 and len(masks)==4
    dest=OUTPUT_DIR/'integration/runtime';dest.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='b2_',dir=dest));rows=[];ledger=[]
    for f,s in enumerate(sp):
        tr=np.array(s['train_idx']);te=np.array(s['test_idx'])
        assert len(te)==50 and len(tr)==200 and not set(tr)&set(te)
        ledger.append(dict(split_id=s['split_id'],train=ds.beer_ids[tr].tolist(),test=ds.beer_ids[te].tolist()))
        views=[('MCAR',r,m,apply_mask(ds.X_raw[te],generate_mcar_mask(ds.M_orig,r,m)[te])) for r in MISSING_RATES for m in range(1 if r==0 else MCAR_REPEATS)]
        views += [(n,None,0,apply_mask(ds.X_raw[te],ds.M_orig[te]|d[None,:])) for n,d in masks.items()]
        for aug in (False,True):
            name='B2_NativeGBDT'+('_MaskAug' if aug else '')
            model=fit(ds.X_raw[tr],yi[tr],y[tr],risk[tr],aug,GLOBAL_SEED+101*f)
            for scenario,rate,draw,xx in views:
                ps,ys,pr=predict(model,xx,len(fine))
                stats=evaluate_predictions(yi[te],ps,y[te],ys,risk[te],pr)
                rows.append(dict(model=name,split_id=s['split_id'],repeat=s['repeat'],fold=s['fold'],scenario=scenario,
                                 missing_rate=rate,draw=draw,n_test=len(te),**stats))
    frame=pd.DataFrame(rows);mc=frame.scenario=='MCAR';assert mc.sum()==480 and (~mc).sum()==120
    frame.to_csv(out/'fold_records.csv',index=False)
    groups=['model','scenario','missing_rate'];stats=list(stats)
    (frame.groupby(groups,dropna=False)[stats].mean().reset_index()).to_csv(out/'reviewer_table.csv',index=False)
    (out/'training_ids.json').write_text(json.dumps(ledger),encoding='utf8')
    (out/'protocol.json').write_text(json.dumps(dict(candidate_selection=False,class_weighting=False,imputation=False,
        training_view_total_weight_per_beer=1,folds=15,MCAR_fold_mask_rows=480,instrument_fold_rows=120,intervals_or_triage=False)),encoding='utf8')
    print(out)
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();run()
