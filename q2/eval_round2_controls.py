"""Measure calibration and risk alternatives on the same frozen Full backbone.

This diagnostic writes supplemental evidence only. Each original outer fold,
mask and target is shared by all methods. No outer result chooses a parameter.
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from shared.contract_config import GLOBAL_SEED, MCAR_REPEATS, MISSING_RATES, OUTPUT_Q2_DIR
from shared.data_loader import (apply_mask, generate_mcar_mask, get_or_create_louvain_communities,
                                get_or_create_splits, load_raw_dataset)
from q2.conformal_engine import APSStyleConformal, MaskConditionalConformalRegressor
from q2.eb_defect_risk import GeneralizedNoisyOR
from q2.eval_instrument_block_missing import reg_oof
from q2.metrics_utils import CORE_40_IDX
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle
from q2.round2_settings import production_risk, regression_calibrator, style_calibrator, untempered_style_probs
from q2.union_risk import UnionRiskFusion


def controls(out_dir=OUTPUT_Q2_DIR):
    ds=load_raw_dataset()
    fine,coarse=sorted(set(ds.y_fine)),sorted(set(ds.y_coarse))
    labels=np.array([fine.index(t) for t in ds.y_fine])
    graph=get_or_create_louvain_communities(ds.R2_spearman,ds.chem_cols)
    rows=[]
    for i,sp in enumerate(get_or_create_splits(ds.y_fine,ds.beer_ids)):
        tr,te=np.asarray(sp["train_idx"]),np.asarray(sp["test_idx"])
        seed=GLOBAL_SEED+101*i
        model=fit_fold_pipeline(ds.X_raw[tr],ds.M_orig[tr],ds.Y_sens.to_numpy()[tr],
                ds.y_fine[tr],ds.Y_defect_5[tr],ds.chem_cols,fine,coarse,ds.R2_spearman,graph,
                mode="Full",seed=seed,build_inner_oof=True)
        bs=model.inner_oof_by_rate
        cal=reg_oof(model)
        intervals={}
        for name,penalty,mix in (("intensity_only",None,0.),("intensity_joint",None,.33),
                                 ("disagreement_only",.8,0.),("round2",.8,.33)):
            engine=(regression_calibrator(seed) if name=="round2" else
                    MaskConditionalConformalRegressor(seed=seed,use_intensity=True,sd_penalty=penalty,joint_mix=mix))
            intervals[name]=engine.fit(cal,model.W_sens,core_idx=CORE_40_IDX)
        point={r:dict(y_true_idx=labels[tr],probs=b["p_fine"]) for r,b in bs.items()}
        raw={r:dict(y_true_idx=labels[tr],probs=b["p_fine_raw"],sample_id=np.arange(len(tr))) for r,b in bs.items()}
        sets={"legacy_aps":APSStyleConformal(seed).fit(point),"round2":style_calibrator(seed).fit(raw)}
        opts=dict(raps=True,position=.5,prediction_position=.2,tune_divisor=5,tune_temperature=True)
        sets["raps_no_guard"]=APSStyleConformal(seed,**opts).fit(raw)
        sets["zero_penalty"]=APSStyleConformal(seed,grid=[(3,0.)],high_rate_position=.10,**opts).fit(raw)
        ytr=ds.y_defect_union[tr]
        old=GeneralizedNoisyOR(l2=.05).fit(np.vstack([bs[r]["p_def5"] for r in (0.,.5)]),np.tile(ytr,2))
        sparse=production_risk(model,ytr,ds.chem_cols,seed)
        direct=UnionRiskFusion("fault_fusion",seed).fit(bs,ytr,ds.chem_cols,calibrate_triage=False)
        for r in MISSING_RATES:
            for m in range(1 if r==0 else MCAR_REPEATS):
                mask=generate_mcar_mask(ds.M_orig,r,m)[te]
                z=predict_fold_bundle(model,apply_mask(ds.X_raw[te],mask))
                base=dict(split_id=sp["split_id"],repeat=sp["repeat"],fold=sp["fold"],missing_rate=r,mcar_rep=m)
                for name,engine in intervals.items():
                    metrics=engine.evaluate(ds.Y_sens.to_numpy()[te],z["y_sens"],z["var_imp"],r,
                                            CORE_40_IDX,sd_ens=z["sd_ens"])
                    rows.append(dict(**base,task="regression_interval",method=name,**metrics))
                for name,engine in sets.items():
                    p=z["p_fine"] if name=="legacy_aps" else untempered_style_probs(z["p_fine"],model.style_clean.temperature_)
                    rows.append(dict(**base,task="style_set",method=name,**engine.evaluate(labels[te],p,r),
                                     k=getattr(engine,"k_reg_",None),penalty=getattr(engine,"lambda_",None)))
                for name,p in (("recalibrated_noisy_or",old.predict_proba(z["p_def5"])),
                               ("direct_fusion",direct.predict(z)[0]),("round2",sparse.predict(z)[0])):
                    y=ds.y_defect_union[te]
                    rows.append(dict(**base,task="risk_ranking",method=name,auc=roc_auc_score(y,p),
                                     pr_auc=average_precision_score(y,p),brier=brier_score_loss(y,p)))
        print(f"Control folds {i+1}/15",flush=True)
    df=pd.DataFrame(rows)
    out_dir=Path(out_dir)
    archive=out_dir/"round2_evidence"/"full_control_fold_records.zip"
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("fold_records.csv",df.to_csv(index=False).encode("utf-8-sig"))
    cols=[k for k in df if k not in ("split_id","repeat","fold","missing_rate","mcar_rep","task","method","k","penalty")]
    summary=df.groupby(["task","method","missing_rate"])[cols].mean().reset_index()
    summary.to_csv(out_dir/"round2_matched_model_controls.csv",index=False,encoding="utf-8-sig")
    return summary


if __name__=="__main__": controls()

