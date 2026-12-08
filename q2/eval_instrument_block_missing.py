"""Held-out instrument dropout and Mondrian sensitivity summaries.

Use python -m q2.run_q2 --supplemental to capture each live outer model once.
Then python -m q2.eval_instrument_block_missing verifies and reduces the records.
No model, interval quantile or risk decision is fitted to instrument test results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from shared.contract_config import CONFORMAL_ALPHA, IDENTITY_33, MISSING_RATES, OUTPUT_Q2_DIR, PROJECT_ROOT
from shared.data_loader import apply_mask, generate_mcar_mask
from q2.conformal_engine import MaskConditionalConformalRegressor, MondrianRiskTriage, _bucket
from q2.metrics_utils import CORE_40_IDX, evaluate_predictions
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle
from shared.data_loader import compute_fold_spearman_matrix,compute_louvain_from_matrix

BASIC = ("pH","ethanol..v.v.","bitterness","color.EBC.","CO2.PSI.","glycerol","GFS",
         "unfermentables","kcalperc","protein.g.L.","betaglucan.mg.L.","iron",
         "SO2.mg.L.","lactic_acid.mg.L.","acetic_acid.g.L.")
MODES = ("B0", "A1", "Full", "A3")
ALPHAS = (.05,.10,.15,.20)
STRESS_RAW = "q2_instrument_block_fold_records.csv"
FRONT_RAW = "q2_mondrian_frontier_fold_records.csv"
MANIFEST = "q2_instrument_protocol.json"


def instrument_masks(columns, graph):
    """The supplied modality-2 taxonomy defines interventions, including for B0/A3.

    Stable chemical anchors identify communities without reference to test data.
    This taxonomy is never passed to the B0 predictor or substituted for A3's graph.
    """
    columns=list(columns)
    def community(anchor):
        matches=[g["columns"] for g in graph["communities"] if anchor in g["columns"]]
        if len(matches)!=1: raise ValueError(f"Cannot identify instrument group for {anchor}")
        return matches[0]
    defs={"Basic_Lab_Only":set(columns)-set(BASIC),
          "Drop_Esters_Community":set(community("esters_sum")),
          "Drop_Hops_Terpenes_Community":set(community("aroma_hops_sum")),
          "Drop_GCMS_Identity33":set(IDENTITY_33)}
    if len(columns)!=231 or not set(BASIC).issubset(columns):
        raise ValueError("Unexpected locked chemistry schema")
    return {name:np.array([c in drop for c in columns]) for name,drop in defs.items()}


def _baseline_oof(ds, tr, mode, seed, fine, coarse, graph):
    """Auxiliary calibration only. The outer B0/A1 point predictor stays frozen."""
    y=ds.Y_sens.to_numpy()
    buckets={r:{"y_true":y[tr],"y_pred":np.zeros_like(y[tr]),
                "var_imp":np.zeros((len(tr),len(ds.chem_cols))),"sample_id":ds.beer_ids[tr]} for r in MISSING_RATES}
    skf=StratifiedKFold(5,shuffle=True,random_state=seed+77)
    for j,(it,iv) in enumerate(skf.split(tr,ds.y_coarse[tr])):
        t,v=tr[it],tr[iv]
        rr=compute_fold_spearman_matrix(ds.X_raw[t]);gg=compute_louvain_from_matrix(rr,ds.chem_cols,threshold=.40,seed=seed+j)
        model=fit_fold_pipeline(ds.X_raw[t],ds.M_orig[t],y[t],ds.y_fine[t],ds.Y_defect_5[t],
               ds.chem_cols,fine,coarse,rr,gg,mode=mode,seed=seed+j,build_inner_oof=False)
        for r,b in buckets.items():
            mask=generate_mcar_mask(ds.M_orig[v],r,0,extra_seed_offset=seed+9000+j*13)
            pred=predict_fold_bundle(model,apply_mask(ds.X_raw[v],mask))
            b["y_pred"][iv]=pred["y_sens"]
            b["var_imp"][iv]=pred["var_imp"]
    return buckets


def reg_oof(bundle):
    return {r:dict(y_true=b["y_sens_true"],y_pred=b["y_sens_pred"],var_imp=b["var_imp"],
              sample_id=np.arange(len(b["y_sens_true"])),**({"sd_ens":b["sd_ens"]} if "sd_ens" in b else {}))
            for r,b in bundle.inner_oof_by_rate.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SupplementalEvaluation:
    def __init__(self, out_dir):
        self.path=Path(out_dir)
        self.stress,self.front,self.beers=[],[],[]
        self.definitions=None
        self.parameters=[]

    def start_frontier(self, policies,operational_guard=None):
        from q2.r4_cal import GuardedMondrian
        self.triage={(policy,a):(GuardedMondrian(operational_guard) if policy=="operational" and operational_guard is not None else MondrianRiskTriage()).fit(b,alpha_safe=a,alpha_defect=a)
                     for policy,b in policies.items() for a in ALPHAS}

    def mcar(self, sp, r, mrep, y, scores):
        # Compare the candidate and operational policies across all four rates
        # at the contracted alpha. The full frontier is needed only at .5/.7.
        for (policy,a),tri in self.triage.items():
            if r not in (.5,.7) and a!=.10: continue
            m=tri.evaluate(y,scores[policy],r)
            self.front.append(dict(split_id=sp["split_id"],repeat=sp["repeat"],fold=sp["fold"],
                       missing_rate=r,mcar_rep=mrep,policy=policy,alpha_safe=a,alpha_defect=a,**m))

    def fold(self, ds, sp, mode, bundle, seed, fine, coarse, global_graph, noisy_or, risk_head, cp, cp_options, aps=None, comparison_head=None, release=None):
        if mode not in MODES: return
        tr,te=(np.asarray(sp[k]) for k in ("train_idx","test_idx"))
        masks=instrument_masks(ds.chem_cols,global_graph)
        self.definitions={name:[c for c,m in zip(ds.chem_cols,mask) if m] for name,mask in masks.items()}
        if cp is None:
            b=reg_oof(bundle) if bundle.inner_oof_by_rate else _baseline_oof(ds,tr,mode,seed,fine,coarse,global_graph)
            opts=cp_options if "sd_ens" in next(iter(b.values())) else {"use_intensity":True}
            cp=MaskConditionalConformalRegressor(seed=seed,**opts).fit(b,bundle.W_sens,alpha=CONFORMAL_ALPHA,core_idx=CORE_40_IDX)
        self.parameters.append(dict(split_id=sp["split_id"],model=mode,n_train=len(tr),n_test=len(te),
            cp_quantile_ids_per_bucket=cp.n_cal_[0.],cp_scale_ids=len(tr)-cp.n_cal_[0.],
            cp_joint_mix=getattr(cp,"joint_mix",0),cp_disagreement_penalty=getattr(cp,"sd_penalty",None),
            raps_tuning_ids=len(aps.tune_ids_) if aps is not None and aps.raps else None,
            raps_quantile_ids=len(aps.cal_ids_) if aps is not None and aps.raps else None,
            raps_k=getattr(aps,"k_reg_",None),raps_lambda=getattr(aps,"lambda_",None),
            raps_temperature=getattr(aps,"raps_temperature_",None),
            direct_fusion_weight=comparison_head.models_[-1] if comparison_head is not None else None,
            sensory_expert_count=bundle.blend_weights.shape[-1] if bundle.blend_weights is not None else None,
            sensory_sum_error=float(np.abs(bundle.blend_weights.sum(1)-1).max()) if bundle.blend_weights is not None else None))
        if release is not None:
            self.parameters[-1].update(cp_quantile_ids_per_bucket=len(release.honest.cal_ids_),
                cp_scale_ids=len(release.honest.fit_ids_),raps_quantile_ids=len(release.honest.cal_ids_),
                proper_fit_beers=len(release.honest.fit_ids_),proper_calibration_beers=len(release.honest.cal_ids_))
        if release is not None and hasattr(release.honest,'fit_groups'):
            h=release.honest
            self.parameters[-1].update(calibration_folds=len(h.fit_groups),proper_fit_beers=min(map(len,h.fit_groups)),
                  cp_scale_ids=min(map(len,h.fit_groups)),proper_calibration_beers=min(map(len,h.cal_groups)),
                  calibration_scored_unique=len(h.cal_ids_),raps_tuning_ids=0)
        yi=np.array([fine.index(j) for j in ds.y_fine[te]])
        y=ds.Y_sens.to_numpy()[te]
        for scenario,drop in masks.items():
            mask=ds.M_orig[te].astype(bool) | drop
            z=predict_fold_bundle(bundle,apply_mask(ds.X_raw[te],mask))
            risk=(risk_head.predict(z)[0] if risk_head is not None else noisy_or.predict_proba(z["p_def5"])
                  if noisy_or is not None else 1.-np.prod(1.-z["p_def5"],axis=1))
            if release is not None:
                z,risk,_,_=release.point(apply_mask(ds.X_raw[te],mask),z)
            stats=evaluate_predictions(yi,z["p_fine"],y,z["y_sens"],ds.y_defect_union[te],risk)
            calibration_rate=_bucket(drop.mean())
            kw={"sd_ens":z["sd_ens"]} if getattr(cp,"sd_penalty",None) is not None else {}
            if release is None:
                c=cp.evaluate(y,z["y_sens"],z["var_imp"],calibration_rate,CORE_40_IDX,**kw)
            else:
                intervals,_,_,ctr,key=release.honest.predict(apply_mask(ds.X_raw[te],mask),z,calibration_rate)
                c=release.honest.evaluate(intervals,ctr,key,z,y)

            self.stress.append(dict(split_id=sp["split_id"],repeat=sp["repeat"],fold=sp["fold"],
                model=mode,scenario=scenario,n_test=len(te),dropped_columns=int(drop.sum()),
                nominal_missing_rate=drop.mean(),observed_missing_rate=mask.mean(),calibration_rate=calibration_rate,
                **{k:stats[k] for k in ("style_top1","style_top3","core40_mae","core40_r2","defect_roc_auc")},
                **{k:c[k] for k in ("marginal_coverage_core40","mean_piw_core40","joint_coverage_core40","mean_joint_piw_core40")}))
        if mode=="Full": self.beers.append(dict(split_id=sp["split_id"],test_beer_ids=ds.beer_ids[te].astype(int).tolist()))

    def save(self):
        p=self.path
        pd.DataFrame(self.stress).to_csv(p/STRESS_RAW,index=False,encoding="utf-8-sig")
        pd.DataFrame(self.front).to_csv(p/FRONT_RAW,index=False,encoding="utf-8-sig")
        root=PROJECT_ROOT
        pd.DataFrame(self.parameters).to_csv(p/"round2_fitted_parameters.csv",index=False,encoding="utf-8-sig")
        names=("panel.py","copula_imputer.py","eb_defect_risk.py","optional_residual_mae.py","metrics_utils.py","run_q2.py","multitask_models.py","sensory_specialists.py","style_specialist.py",
               "conformal_engine.py","union_risk.py","round2_settings.py","eval_instrument_block_missing.py","r3_honest.py","round3_heads.py","round3_release.py","r4_release.py","r4_caldata.py","r4_cal.py","r4_heads.py","r4_conditional.py","r4_dropout.py")
        sources=Path(__file__).resolve().parent
        from importlib.metadata import version
        versions={n:version(n) for n in ("numpy","scipy","scikit-learn","pandas","torch")}
        manifest=dict(library_versions=versions,
            shared_sha256={n:digest(root/"shared"/n) for n in ("data_loader.py","contract_config.py")},
            model_code_sha256={n:digest(sources/n) for n in names},dropped_columns=self.definitions,heldout_folds=self.beers,
            splits_sha256=digest(root/"shared/splits_3x5.json"),
            captured_sha256={n:digest(p/n) for n in [STRESS_RAW,FRONT_RAW]},
            calibration="Full uses held-out calibration beers, including an instrument-matched Basic Lab bucket. Other blocks use the nearest MCAR bucket.",
            baseline_intervals="Auxiliary inner OOF for each original B0 and A1. Outer point predictors are reused.")
        (p/MANIFEST).write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def aggregate(path, *, expected_folds=15):
    path=Path(path)
    meta=json.loads((path/MANIFEST).read_text(encoding="utf8"))
    root=PROJECT_ROOT
    if digest(root/"shared/splits_3x5.json")!=meta["splits_sha256"]:raise ValueError("Split hash mismatch")
    sources=Path(__file__).resolve().parent
    if any(digest(root/"shared"/n)!=v for n,v in meta["shared_sha256"].items()):
        raise ValueError("Shared input code differs from the producing version")
    if any(digest(sources/n)!=v for n,v in meta["model_code_sha256"].items()):
        raise ValueError("Model source differs from the producing version. Rebuild records or use its commit.")
    if any(digest(path/n)!=v for n,v in meta["captured_sha256"].items()):raise ValueError("Captured record hash mismatch")
    splits=json.loads((root/"shared/splits_3x5.json").read_text(encoding="utf-8"))
    splits=splits["splits"] if isinstance(splits,dict) else splits
    expected={s["split_id"]:s for s in splits[:expected_folds]}
    actual={b["split_id"]:b["test_beer_ids"] for b in meta["heldout_folds"]}
    if set(actual)!=set(expected) or any(actual[k]!=expected[k]["test_beers"] for k in expected):
        raise ValueError("Held-out beer identities do not match the locked splits")
    d=pd.read_csv(path/STRESS_RAW); fr=pd.read_csv(path/FRONT_RAW)
    cases=list(meta["dropped_columns"])
    keys=pd.MultiIndex.from_product([expected,MODES,cases])
    actual_keys=pd.MultiIndex.from_frame(d[["split_id","model","scenario"]])
    if len(cases)!=4 or not actual_keys.is_unique or not set(keys)==set(actual_keys):raise ValueError("Incomplete instrument sweep")
    keep=["dropped_columns","nominal_missing_rate","observed_missing_rate","calibration_rate",
          "style_top1","style_top3","core40_mae","core40_r2","defect_roc_auc",
          "marginal_coverage_core40","mean_piw_core40","joint_coverage_core40","mean_joint_piw_core40"]
    table=d.groupby(["scenario","model"],sort=False)[keep].mean().reset_index()
    table.insert(2,"n_outer_folds",expected_folds)
    table.to_csv(path/"q2_instrument_block_missing.csv",index=False,encoding="utf-8-sig")
    metric=["green_rate","yellow_rate","red_rate","green_fnr","red_precision","overall_coverage"]
    active=fr.query("policy=='operational' and missing_rate in [.5,.7]").copy()
    exp_reps=5 if expected_folds==15 else int(active.mcar_rep.max())+1
    idx=["split_id","missing_rate","mcar_rep","alpha_safe"]
    exp=set(pd.MultiIndex.from_product([expected,(.5,.7),range(exp_reps),ALPHAS]))
    if set(pd.MultiIndex.from_frame(active[idx]))!=exp or active.duplicated(idx).any():
        raise ValueError("Incomplete operational frontier")
    front=active.groupby(["missing_rate","alpha_safe","alpha_defect"])[metric].mean().reset_index()
    front["n_fold_masks"]=expected_folds*exp_reps
    cp=pd.read_csv(path/"q2_conformal_calibration.csv").set_index("missing_rate")
    for _,row in front.query("alpha_safe==.10").iterrows():
        if not np.allclose(row[metric].to_numpy(float),cp.loc[row.missing_rate,["triage_"+k for k in metric]].to_numpy(float),equal_nan=True):
            raise ValueError("Primary alpha=.10 and frontier disagree")
    front.to_csv(path/"q2_mondrian_alpha_frontier.csv",index=False,encoding="utf-8-sig")
    comparison=fr.query("alpha_safe==.10").groupby(["policy","missing_rate"])[metric].mean().reset_index()
    comparison.to_csv(path/"round2_triage_policy_comparison.csv",index=False,encoding="utf-8-sig")
    return table,front


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=OUTPUT_Q2_DIR)
    parser.add_argument("--rebuild",action="store_true",help="Rebuild all live folds into a temporary area, preserving the primary release files")
    args=parser.parse_args()
    if args.rebuild:
        from tempfile import TemporaryDirectory
        from shutil import copy2
        from q2.run_q2 import run_experiments
        args.out_dir.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix="q2-blocks-") as tmp:
            work=Path(tmp)
            run_experiments(modes=MODES,out_dir=work,supplemental=SupplementalEvaluation(work))
            table,front=aggregate(work)
            # Check consistency with the release primary table, when present.
            primary=args.out_dir/"q2_conformal_calibration.csv"
            if primary.is_file():
                a=pd.read_csv(primary); b=pd.read_csv(work/primary.name)
                if list(a)!=list(b) or not np.allclose(a,b,equal_nan=True):
                    raise ValueError("Rebuilt calibration disagrees with the current release")
            for name in (STRESS_RAW,FRONT_RAW,MANIFEST,"round2_fitted_parameters.csv",
                         "q2_instrument_block_missing.csv","q2_mondrian_alpha_frontier.csv","round2_triage_policy_comparison.csv"):
                copy2(work/name,args.out_dir/name)
    else:
        table,front=aggregate(args.out_dir)
    print(f"Verified {len(table)} instrument rows and {len(front)} frontier rows across 15 fixed folds.")


if __name__=="__main__": main()

