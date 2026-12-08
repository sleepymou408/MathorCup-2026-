"""
End-to-end reproducible runner for MathorCup 2026 Track A Semifinal Problem 2
(TriModal-BrewGuard Lite).

Executes 3x5 Stratified CV x 5 MCAR repeats x 4 missingness rates (0%, 30%, 50%, 70%)
across ablations (B0, A1, Full, A3, and optional MAE baselines) and exports all four
contract-locked deliverables to `outputs/q2/`:
  1. q2_cv_metrics_by_missing_rate.csv
  2. q2_style_eb_threshold_comparison.csv
  3. q2_conformal_calibration.csv
  4. q2_batch_demo_cases.json
plus per-fold raw records (`q2_fold_level_records.csv`) for independent auditing.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from shared.contract_config import (
    COARSE_MAP_Q2_22,
    CONFORMAL_ALPHA,
    CORE_40,
    DEFECT_5_SENSORY,
    DEFECT_MAIN_TAU,
    GLOBAL_SEED,
    MCAR_REPEATS,
    MISSING_RATES,
    OUTPUT_Q2_DIR,
    SENS_50,
)
from shared.data_loader import (
    apply_mask,
    compute_chemical_oav,
    compute_fold_spearman_matrix,
    compute_louvain_from_matrix,
    generate_mcar_mask,
    get_or_create_louvain_communities,
    get_or_create_splits,
    load_raw_dataset,
)
from q2.conformal_engine import (
    APSStyleConformal,
    MaskConditionalConformalRegressor,
    MondrianRiskTriage,
    recommend_top_retest_compounds,
)
from q2.round2_settings import (CP_OPTIONS, production_risk, regression_calibrator,
                                style_calibrator, untempered_style_probs)
from q2.union_risk import UnionRiskFusion
from q2.eb_defect_risk import GeneralizedNoisyOR, HierarchicalEBStyleThreshold
from q2.metrics_utils import (
    CORE_40_IDX,
    compute_pdr_pct,
    evaluate_predictions,
    paired_wilcoxon_p,
)
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle
from q2.optional_residual_mae import run_kaggle_external_sanity_check

DEF5_IDX = [SENS_50.index(c) for c in DEFECT_5_SENSORY]
HIGHLIGHT_SENS_DIMS = [
    "A_malt_all",
    "A_hops_all",
    "A_esters_all",
    "F_malt_all",
    "F_hops_all",
    "F_esters_all",
    "bitternes",
    "sweetness",
    "alcohol",
    "body",
]
DEMO_PRIORITY_BEERS = [2, 40, 223]


def _safe_mean(vals: Sequence[Optional[float]]) -> float:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def _safe_std(vals: Sequence[Optional[float]]) -> float:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.std(clean)) if clean else float("nan")


def _build_demo_case_record(
    beer_id: int,
    row_i: int,
    ds,
    out: Dict[str, np.ndarray],
    intervals: Dict[str, np.ndarray],
    aps_res: Dict,
    triage_res: Dict,
    p_union_noisy_or: float,
    p_union_eb: float,
    p_def5_attr: np.ndarray,
    fine_classes: List[str],
    W_sens: np.ndarray,
    w_defect: np.ndarray,
    miss_mask_row: np.ndarray,
) -> Dict:
    """Assemble contract-locked end-to-end batch warning report for a single held-out test beer."""
    beer_pos = int(np.where(ds.beer_ids == beer_id)[0][0])
    pf = out["p_fine"][row_i]
    top3_idx = np.argsort(pf)[-3:][::-1]
    style_top3 = [
        {"style": fine_classes[int(c)], "prob": round(float(pf[int(c)]), 4)}
        for c in top3_idx
    ]
    aps_set = [fine_classes[int(c)] for c in aps_res["sets"][row_i]]

    ys_true = ds.Y_sens.iloc[beer_pos].to_numpy(dtype=np.float64)
    ys_pred = out["y_sens"][row_i]
    low = intervals["lower"][row_i]
    high = intervals["upper"][row_i]
    j_low = intervals["joint_lower"][row_i]
    j_high = intervals["joint_upper"][row_i]
    core_pos_map = {SENS_50[col_i]: pos for pos, col_i in enumerate(CORE_40_IDX)}

    sensory_highlights = []
    for dim in HIGHLIGHT_SENS_DIMS:
        d_i = SENS_50.index(dim)
        c_pos = core_pos_map[dim]
        yt = float(ys_true[d_i])
        lo = float(low[d_i])
        hi = float(high[d_i])
        sensory_highlights.append(
            {
                "dim": dim,
                "true": round(yt, 4),
                "pred": round(float(ys_pred[d_i]), 4),
                "lower": round(lo, 4),
                "upper": round(hi, 4),
                "joint_lower": round(float(j_low[c_pos]), 4),
                "joint_upper": round(float(j_high[c_pos]), 4),
                "covered": bool(lo <= yt <= hi),
            }
        )

    true_def_flags = ds.Y_defect_5[beer_pos]
    true_def_names = [
        DEFECT_5_SENSORY[k] for k in range(len(DEFECT_5_SENSORY)) if int(true_def_flags[k]) == 1
    ]

    p_def5_row = out["p_def5"][row_i]
    top3_retest = recommend_top_retest_compounds(
        missing_mask_row=miss_mask_row.astype(int),
        var_imp_row=out["var_imp"][row_i],
        W_sens=W_sens[CORE_40_IDX],
        chem_cols=ds.chem_cols,
        w_defect=w_defect,
        top_k=3,
    )

    return {
        "beer_id": int(beer_id),
        "true_fine_style": str(ds.y_fine[beer_pos]),
        "true_coarse_style": str(ds.y_coarse[beer_pos]),
        "true_defect_union": int(ds.y_defect_union[beer_pos]),
        "true_defects_exceeded": true_def_names,
        "miss_rate_actual": round(float(miss_mask_row.mean()), 4),
        "style_top3": style_top3,
        "aps_style_set": aps_set,
        "aps_set_size": int(len(aps_set)),
        "defect_risk": {
            "p_union_noisy_or": round(float(p_union_noisy_or), 4),
            "p_union_eb": round(float(p_union_eb), 4),
            "triage": str(triage_res["triage"][row_i]),
            "per_defect_prob": {
                DEFECT_5_SENSORY[k]: round(float(p_def5_row[k]), 4)
                for k in range(len(DEFECT_5_SENSORY))
            },
            "per_defect_attribution": {
                DEFECT_5_SENSORY[k]: round(float(p_def5_attr[k]), 4)
                for k in range(len(DEFECT_5_SENSORY))
            },
        },
        "chemical_oav": compute_chemical_oav(ds, int(beer_id)),
        "sensory_highlights": sensory_highlights,
        "top3_retest_compounds": top3_retest,
    }


def _aggregate_cv_metrics(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold-repeat records into locked q2_cv_metrics_by_missing_rate.csv schema."""
    rows = []
    models = list(dict.fromkeys(fold_df["model"].tolist()))

    # Pre-index B0 raw series by (missing_rate, split_id, mcar_rep) for paired Wilcoxon tests
    b0_df = fold_df[fold_df["model"] == "B0"].set_index(["missing_rate", "split_id", "mcar_rep"])

    for model in models:
        mdf = fold_df[fold_df["model"] == model]
        base0 = mdf[mdf["missing_rate"] == 0.0]
        base_means = {
            "style_top1": float(base0["style_top1"].mean()),
            "style_macro_f1": float(base0["style_macro_f1"].mean()),
            "core40_mae": float(base0["core40_mae"].mean()),
            "core40_r2": float(base0["core40_r2"].mean()),
            "full50_mae": float(base0["full50_mae"].mean()),
            "defect_roc_auc": float(base0["defect_roc_auc"].mean()),
        }

        for r in MISSING_RATES:
            sub = mdf[mdf["missing_rate"] == r].set_index(["split_id", "mcar_rep"])
            if sub.empty:
                continue

            # Paired Wilcoxon vs B0 at identical (split_id, mcar_rep)
            if model == "B0" or r not in b0_df.index.get_level_values(0):
                p_mae = 1.0
                p_top1 = 1.0
                p_auc = 1.0
            else:
                b0_sub = b0_df.loc[r]
                common_idx = sub.index.intersection(b0_sub.index)
                p_mae = paired_wilcoxon_p(sub.loc[common_idx, "core40_mae"], b0_sub.loc[common_idx, "core40_mae"])
                p_top1 = paired_wilcoxon_p(sub.loc[common_idx, "style_top1"], b0_sub.loc[common_idx, "style_top1"])
                p_auc = paired_wilcoxon_p(sub.loc[common_idx, "defect_roc_auc"], b0_sub.loc[common_idx, "defect_roc_auc"])

            st1 = float(sub["style_top1"].mean())
            smf1 = float(sub["style_macro_f1"].mean())
            c40_mae = float(sub["core40_mae"].mean())
            c40_r2 = float(sub["core40_r2"].mean())
            f50_mae = float(sub["full50_mae"].mean())
            d_auc = float(sub["defect_roc_auc"].mean())

            rows.append(
                {
                    "model": model,
                    "missing_rate": r,
                    "n_evals": int(len(sub)),
                    "style_top1_mean": st1,
                    "style_top1_std": float(sub["style_top1"].std(ddof=0)),
                    "style_top3_mean": float(sub["style_top3"].mean()),
                    "style_top3_std": float(sub["style_top3"].std(ddof=0)),
                    "style_macro_f1_mean": smf1,
                    "style_macro_f1_std": float(sub["style_macro_f1"].std(ddof=0)),
                    "core40_mae_mean": c40_mae,
                    "core40_mae_std": float(sub["core40_mae"].std(ddof=0)),
                    "core40_rmse_mean": float(sub["core40_rmse"].mean()),
                    "core40_r2_mean": c40_r2,
                    "core40_r2_std": float(sub["core40_r2"].std(ddof=0)),
                    "core40_r_mean": float(sub["core40_r"].mean()),
                    "full50_mae_mean": f50_mae,
                    "full50_rmse_mean": float(sub["full50_rmse"].mean()),
                    "full50_r2_mean": float(sub["full50_r2"].mean()),
                    "full50_r_mean": float(sub["full50_r"].mean()),
                    "af30_mae_mean": float(sub["af30_mae"].mean()),
                    "af30_rmse_mean": float(sub["af30_rmse"].mean()),
                    "af30_r2_mean": float(sub["af30_r2"].mean()),
                    "af30_r_mean": float(sub["af30_r"].mean()),
                    "defect_roc_auc_mean": d_auc,
                    "defect_roc_auc_std": float(sub["defect_roc_auc"].std(ddof=0)),
                    "defect_pr_auc_mean": float(sub["defect_pr_auc"].mean()),
                    "defect_brier_mean": float(sub["defect_brier"].mean()),
                    "pdr_style_top1_pct": compute_pdr_pct(st1, base_means["style_top1"], higher_is_better=True),
                    "pdr_style_macro_f1_pct": compute_pdr_pct(smf1, base_means["style_macro_f1"], higher_is_better=True),
                    "pdr_core40_mae_pct": compute_pdr_pct(c40_mae, base_means["core40_mae"], higher_is_better=False),
                    "pdr_core40_r2_pct": compute_pdr_pct(c40_r2, base_means["core40_r2"], higher_is_better=True),
                    "pdr_full50_mae_pct": compute_pdr_pct(f50_mae, base_means["full50_mae"], higher_is_better=False),
                    "pdr_defect_auc_pct": compute_pdr_pct(d_auc, base_means["defect_roc_auc"], higher_is_better=True),
                    "wilcoxon_p_vs_b0_core40_mae": p_mae,
                    "wilcoxon_p_vs_b0_style_top1": p_top1,
                    "wilcoxon_p_vs_b0_defect_auc": p_auc,
                }
            )
    return pd.DataFrame(rows)


def run_experiments(
    modes: Sequence[str] = ("B0", "A1", "Full", "A3", "Full_ResMAE", "Tabular_MAE"),
    max_folds: Optional[int] = None,
    mcar_repeats: int = MCAR_REPEATS,
    out_dir: Path = OUTPUT_Q2_DIR,
    supplemental=None,
    fold_indices=None,
) -> None:
    if mcar_repeats<1 or (max_folds is not None and max_folds<1):
        raise ValueError("At least one outer fold and MCAR draw are required")
    t_global = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_raw_dataset()
    splits = get_or_create_splits(ds.y_fine, ds.beer_ids)
    if max_folds is not None:
        splits = splits[: int(max_folds)]
    louv_global = get_or_create_louvain_communities(ds.R2_spearman, ds.chem_cols)

    fine_classes = sorted(COARSE_MAP_Q2_22)
    coarse_classes = sorted(set(COARSE_MAP_Q2_22.values()))
    f2i = {c: i for i, c in enumerate(fine_classes)}
    y_fine_idx_all = np.array([f2i[s] for s in ds.y_fine], dtype=int)
    Y_sens_all = ds.Y_sens.to_numpy(dtype=np.float64)

    fold_records: List[Dict] = []
    conformal_records: List[Dict] = []
    eb_records: List[Dict] = []

    demo_cases_map: Dict[int, Dict] = {}
    red_candidate_case: Optional[Tuple[float, Dict]] = None
    yellow_candidate_case: Optional[Tuple[float, Dict]] = None

    print(f"[Q2 Runner] Starting sweep: modes={list(modes)}, folds={len(splits)}, MCAR_repeats={mcar_repeats}")

    from q2.r4_release import Release,spec
    sample_evidence=[]; split_evidence=[]; arrays=[]; interval_arrays=[]
    for s_idx, sp in enumerate(splits):
        if fold_indices is not None and s_idx not in fold_indices:continue
        t_fold = time.time()
        split_id = sp["split_id"]
        tr = np.asarray(sp["train_idx"], dtype=int)
        te = np.asarray(sp["test_idx"], dtype=int)
        fold_seed = GLOBAL_SEED + s_idx * 101

        # Precompute A3 fold-internal correlation graph only if A3 is requested
        R_tr = None
        louv_tr = None
        if modes:
            R_tr = compute_fold_spearman_matrix(ds.X_raw[tr])
            louv_tr = compute_louvain_from_matrix(R_tr, ds.chem_cols, threshold=0.40, seed=fold_seed)

        reused=None
        for mode in modes:
            R_use = R_tr
            louv_use = louv_tr
            need_inner_oof = mode in ("Full", "A3", "Full_ResMAE")

            use_spectral=(mode=="Full" and spec()['spectral'])
            if mode=="A3" and reused is not None:
                bundle=reused
            else:
                bundle = fit_fold_pipeline(
                ds.X_raw[tr],
                ds.M_orig[tr],
                Y_sens_all[tr],
                ds.y_fine[tr],
                ds.Y_defect_5[tr],
                ds.chem_cols,
                fine_classes,
                coarse_classes,
                R_use,
                louv_use,
                mode=mode,
                eval_rates=MISSING_RATES,
                seed=fold_seed,
                build_inner_oof=need_inner_oof,spectral=use_spectral,
                )
            if mode=="Full" and not use_spectral:reused=bundle
            release=None

            # Fit Astra Wave-1 statistical engines strictly on inner OOF for Full & A3
            eb_model: Optional[HierarchicalEBStyleThreshold] = None
            cp_reg: Optional[MaskConditionalConformalRegressor] = None
            aps_cls: Optional[APSStyleConformal] = None
            triage_cls: Optional[MondrianRiskTriage] = None

            risk_head = None
            comparison_head = None
            if need_inner_oof:
                y_oof_union = np.tile(ds.y_defect_union[tr],2)

                # 2. Hierarchical EB Style Threshold (7 coarse -> 22 fine) fitted on training 200 beers
                eb_model = HierarchicalEBStyleThreshold(match_global_rate=True).fit(
                    Y_sens_all[tr][:, DEF5_IDX],
                    ds.y_fine[tr],
                    COARSE_MAP_Q2_22,
                    fine_classes,
                    match_tau=DEFECT_MAIN_TAU,
                )

                risk_head = production_risk(bundle, ds.y_defect_union[tr], ds.chem_cols, fold_seed,
                                            triage_oof=(mode=="Full" and supplemental is not None))
                if mode=="Full" and supplemental is not None:
                    comparison_head=UnionRiskFusion("fault_fusion",fold_seed).fit(
                        bundle.inner_oof_by_rate,ds.y_defect_union[tr],ds.chem_cols)
                # 3. Mask-Conditional Locally Weighted OOF-Conformal + APS + Mondrian Triage (Full only)
                if mode == "Full":
                    release=Release().fit(ds.X_raw[tr],Y_sens_all[tr],ds.y_fine[tr],ds.chem_cols,bundle,risk_head,fold_seed)
                    honest=release.honest
                    cp_reg,aps_cls,triage_cls=honest.cp,honest.aps,honest.tri
                    oof_triage=honest.tri_buckets
                    split_evidence.append(dict(split_id=split_id,
                        point_train=ds.beer_ids[tr].tolist(),test=ds.beer_ids[te].tolist(),
                        calibration_model_train=ds.beer_ids[tr[honest.fit_ids_]].tolist(),
                        calibration=ds.beer_ids[tr[honest.cal_ids_]].tolist(),
                        protocol='five member fits with disjoint scoring sets',
                        members=[dict(train=ds.beer_ids[tr[t]].tolist(),score=ds.beer_ids[tr[v]].tolist()) for t,v in zip(honest.fit_groups,honest.cal_groups)]))
                    if supplemental is not None:
                        policies={"operational":oof_triage}
                        for name,head in (("sparse_noisy_or",risk_head),("direct_fusion",comparison_head)):
                            policies[name]={rr:dict(p_oof=v,y_true=ds.y_defect_union[tr]) for rr,v in head.oof_.items()}
                        supplemental.start_frontier(policies,operational_guard=honest.cfg['guard'])
            # Evaluate across all missingness rates and MCAR repeats
            for r in MISSING_RATES:
                n_rep_here = 1 if r == 0.0 else int(mcar_repeats)
                for mrep in range(n_rep_here):
                    m_te = generate_mcar_mask(
                        ds.M_orig, rate=r, repeat_idx=mrep
                    )[te]
                    X_te_m = apply_mask(ds.X_raw[te], m_te)
                    out = predict_fold_bundle(bundle, X_te_m)

                    demo_out=out
                    if release is not None:
                        out,p_union,p_component,p5=release.point(X_te_m,out)
                        demo_out={**out,"p_def5":p5}
                    elif risk_head is not None:
                        p_union,p_component,p5=risk_head.predict(out)
                        demo_out={**out,"p_def5":p5}
                    else:
                        p_union=p_component=1.0-np.prod(1.0-out["p_def5"],axis=1)

                    if mode in ("Full","A3"):
                        arrays.append((mode,split_id,r,mrep,ds.beer_ids[te].copy(),out["p_fine"].copy(),out["y_sens"].copy(),p_union.copy(),p5.copy()))
                    metrics = evaluate_predictions(
                        y_fine_idx_true=y_fine_idx_all[te],
                        p_fine=out["p_fine"],
                        Y_sens_true=Y_sens_all[te],
                        Y_sens_pred=out["y_sens"],
                        y_defect_union_true=ds.y_defect_union[te],
                        p_defect_union=p_union,
                    )
                    metrics.update(
                        {
                            "model": mode,
                            "split_id": split_id,
                            "repeat": int(sp["repeat"]),
                            "fold": int(sp["fold"]),
                            "missing_rate": float(r),
                            "mcar_rep": int(mrep),
                        }
                    )
                    fold_records.append(metrics)

                    # Full-model Conformal Calibration, EB Style Threshold Comparison & Demo Cases
                    if mode == "Full" and cp_reg is not None and aps_cls is not None and triage_cls is not None and eb_model is not None:
                        intervals,aps_sets,p_triage,ctr,key=honest.predict(X_te_m,out,r)
                        cp_eval=honest.evaluate(intervals,ctr,key,out,Y_sens_all[te])
                        aps_eval=dict(coverage=np.mean([a in v for a,v in zip(y_fine_idx_all[te],aps_sets['sets'])]),mean_set_size=np.mean(aps_sets['set_sizes']),singleton_rate=np.mean(aps_sets['set_sizes']==1))
                        tri_eval=triage_cls.evaluate(ds.y_defect_union[te],p_triage,r)
                        flags=triage_cls.predict_triage(p_triage,r)['triage']
                        sets=np.zeros((len(te),len(fine_classes)),dtype=bool)
                        for local,kept in enumerate(aps_sets['sets']):sets[local,kept]=True
                        interval_arrays.append(dict(split_id=np.repeat(split_id,len(te)),beer=ds.beer_ids[te].copy(),
                            rate=np.repeat(r,len(te)),draw=np.repeat(mrep,len(te)),sets=sets,green=flags=='GREEN',
                            lower=intervals['lower'],upper=intervals['upper'],joint_lower=intervals['joint_lower'],joint_upper=intervals['joint_upper']))
                        for ii,bid in enumerate(ds.beer_ids[te]):
                            sample_evidence.append(dict(split_id=split_id,missing_rate=r,mcar_rep=mrep,beer=int(bid),
                                truth=int(ds.y_defect_union[te[ii]]),risk=float(p_union[ii]),component=float(p_component[ii]),
                                triage=flags[ii],score=float(p_triage[ii]),style_true_prob=out['p_fine'][ii,y_fine_idx_all[te[ii]]],
                                style_correct=int(np.argmax(out['p_fine'][ii])==y_fine_idx_all[te[ii]]),
                                style_confidence=out['p_fine'][ii].max()))
                        if supplemental is not None:
                            supplemental.mcar(sp,r,mrep,ds.y_defect_union[te],{"operational":p_triage,
                                "sparse_noisy_or":risk_head.predict(out)[0],"direct_fusion":comparison_head.predict(out)[0]})
                        conformal_records.append(
                            {
                                "split_id": split_id,
                                "missing_rate": float(r),
                                "mcar_rep": int(mrep),
                                **cp_eval,
                                "aps_coverage": aps_eval["coverage"],
                                "aps_mean_set_size": aps_eval["mean_set_size"],
                                "aps_singleton_rate": aps_eval["singleton_rate"],
                                "triage_green_rate": tri_eval["green_rate"],
                                "triage_yellow_rate": tri_eval["yellow_rate"],
                                "triage_red_rate": tri_eval["red_rate"],
                                "triage_green_fnr": tri_eval["green_fnr"],
                                "triage_red_precision": tri_eval["red_precision"],
                                "triage_overall_coverage": tri_eval["overall_coverage"],
                            }
                        )

                        # EB Style-Adjusted Threshold vs Uniform tau=1.0 using conformal local scale s_def
                        # Intervals and variance use the proper-fit anchor above.
                        s_def = np.maximum(intervals["scale"][:, DEF5_IDX], 0.15)
                        y_def_hat = out["y_sens"][:, DEF5_IDX]
                        p_uniform_cont = np.clip(ndtr((y_def_hat - DEFECT_MAIN_TAU) / s_def), 1e-6, 1.0 - 1e-6)
                        eb_pred = eb_model.predict_exceedance(out["p_fine"], y_def_hat, s_def)
                        eb_cmp = eb_model.evaluate_false_positive_reduction(
                            Y_sens_all[te][:, DEF5_IDX],
                            ds.y_fine[te],
                            p_uniform_cont,
                            eb_pred["p_per_defect"],
                            DEFECT_5_SENSORY,
                        )
                        for ref_key, ref_label in (("uniform_reference", "uniform_tau_1.0"), ("style_reference", "style_eb_tau")):
                            block = eb_cmp[ref_key]
                            # Also compute PR-AUC cleanly under this reference truth
                            if ref_key == "uniform_reference":
                                y_ref_u = (Y_sens_all[te][:, DEF5_IDX] > DEFECT_MAIN_TAU).any(axis=1).astype(int)
                            else:
                                idx_te = [eb_model.index_[g] for g in ds.y_fine[te]]
                                y_ref_u = (Y_sens_all[te][:, DEF5_IDX] > eb_model.tau_matrix_[idx_te]).any(axis=1).astype(int)
                            u_unif = 1.0 - np.prod(1.0 - p_uniform_cont, axis=1)
                            u_eb = eb_pred["p_union"]
                            pr_unif = float(average_precision_score(y_ref_u, u_unif)) if len(np.unique(y_ref_u)) == 2 else np.nan
                            pr_eb = float(average_precision_score(y_ref_u, u_eb)) if len(np.unique(y_ref_u)) == 2 else np.nan

                            eb_records.append(
                                {
                                    "split_id": split_id,
                                    "missing_rate": float(r),
                                    "mcar_rep": int(mrep),
                                    "reference_truth": ref_label,
                                    "method": "uniform_noisy_or",
                                    "focus_n_neg": block["n_focus_negative"],
                                    "focus_x4vg_fpr": block["uniform"]["x4vg_fpr"],
                                    "x4vg_fpr_reduction": 0.0,
                                    "union_roc_auc": block["uniform"]["union_auc"],
                                    "union_pr_auc": pr_unif,
                                    "union_brier": block["uniform"]["union_brier"],
                                    "eb_z0_mean": eb_model.z0_,
                                }
                            )
                            eb_records.append(
                                {
                                    "split_id": split_id,
                                    "missing_rate": float(r),
                                    "mcar_rep": int(mrep),
                                    "reference_truth": ref_label,
                                    "method": "eb_full_prob",
                                    "focus_n_neg": block["n_focus_negative"],
                                    "focus_x4vg_fpr": block["eb"]["x4vg_fpr"],
                                    "x4vg_fpr_reduction": block["x4vg_fpr_reduction"],
                                    "union_roc_auc": block["eb"]["union_auc"],
                                    "union_pr_auc": pr_eb,
                                    "union_brier": block["eb"]["union_brier"],
                                    "eb_z0_mean": eb_model.z0_,
                                }
                            )

                        # Capture strictly out-of-sample Demo Cases in Rep-0 at missing_rate = 0.5, mrep = 0
                        if int(sp["repeat"]) == 0 and abs(r - 0.5) < 1e-9 and mrep == 0:
                            # Sets were scored by the independent calibration model.
                            tri_pred = triage_cls.predict_triage(p_triage, r)
                            attr = risk_head.models_[0].attribute_contributions(demo_out["p_def5"])
                            te_beers = ds.beer_ids[te]
                            for row_i, bid in enumerate(te_beers):
                                bid_int = int(bid)
                                if bid_int in DEMO_PRIORITY_BEERS and bid_int not in demo_cases_map:
                                    demo_cases_map[bid_int] = _build_demo_case_record(
                                        bid_int, row_i, ds, demo_out, intervals, aps_sets, tri_pred,
                                        float(p_component[row_i]), float(eb_pred["p_union"][row_i]),
                                        attr[row_i], fine_classes, bundle.W_sens, bundle.w_defect, m_te[row_i]
                                    )
                                # Track highest-confidence RED true defect beer (non-priority) for demo
                                if (
                                    bid_int not in DEMO_PRIORITY_BEERS
                                    and int(ds.y_defect_union[te[row_i]]) == 1
                                    and str(tri_pred["triage"][row_i]) == "RED"
                                ):
                                    score = float(p_union[row_i])
                                    if red_candidate_case is None or score > red_candidate_case[0]:
                                        red_candidate_case = (
                                            score,
                                            _build_demo_case_record(
                                                bid_int, row_i, ds, demo_out, intervals, aps_sets, tri_pred,
                                                float(p_component[row_i]), float(eb_pred["p_union"][row_i]),
                                                attr[row_i], fine_classes, bundle.W_sens, bundle.w_defect, m_te[row_i]
                                            ),
                                        )
                                # Also track an informative YELLOW beer (with highest top-1 retest reduction)
                                if (
                                    bid_int not in DEMO_PRIORITY_BEERS
                                    and str(tri_pred["triage"][row_i]) == "YELLOW"
                                ):
                                    rec_y = _build_demo_case_record(
                                        bid_int, row_i, ds, demo_out, intervals, aps_sets, tri_pred,
                                        float(p_component[row_i]), float(eb_pred["p_union"][row_i]),
                                        attr[row_i], fine_classes, bundle.W_sens, bundle.w_defect, m_te[row_i]
                                    )
                                    top_score = (
                                        rec_y["top3_retest_compounds"][0]["uncertainty_reduction_score"]
                                        if rec_y["top3_retest_compounds"]
                                        else 0.0
                                    )
                                    if yellow_candidate_case is None or top_score > yellow_candidate_case[0]:
                                        yellow_candidate_case = (top_score, rec_y)

            if supplemental is not None:
                supplemental.fold(ds,sp,mode,bundle,fold_seed,fine_classes,coarse_classes,louv_global,None,risk_head,cp_reg,CP_OPTIONS,aps_cls,comparison_head,release=release)
        print(f"  Completed fold {s_idx + 1}/{len(splits)} ({split_id}) in {time.time() - t_fold:.1f}s")

    if arrays:
        keys=["model","split_id","rate","draw","beer","style","sens","risk","fault"]
        arr={k:np.concatenate([np.repeat(a[j],len(a[4])) if j<4 else a[j] for a in arrays]) for j,k in enumerate(keys)}
        np.savez_compressed(out_dir/"r3_heldout.npz",**arr)
    if interval_arrays:np.savez_compressed(out_dir/'r4_intervals.npz',**{k:np.concatenate([r[k] for r in interval_arrays]) for k in interval_arrays[0]})
    if sample_evidence:
        pd.DataFrame(sample_evidence).to_csv(out_dir/"r3_sample_predictions.csv.gz",index=False)
        (out_dir/'r3_calibration_groups.json').write_text(json.dumps(split_evidence),encoding='utf8')
    # ==================== Export 1: CV Metrics & PDR Table ====================
    fold_df = pd.DataFrame(fold_records)
    fold_df.to_csv(out_dir / "q2_fold_level_records.csv", index=False, encoding="utf-8-sig")

    cv_summary = _aggregate_cv_metrics(fold_df)
    cv_summary.to_csv(out_dir / "q2_cv_metrics_by_missing_rate.csv", index=False, encoding="utf-8-sig")

    # ==================== Export 2: EB Style Threshold Comparison ====================
    if eb_records:
        eb_df_raw = pd.DataFrame(eb_records)
        eb_df_raw.to_csv(out_dir / "q2_eb_fold_records.csv",index=False,encoding="utf-8-sig")
        eb_rows = []
        for (r, ref, meth), grp in eb_df_raw.groupby(["missing_rate", "reference_truth", "method"], sort=True):
            eb_rows.append(
                {
                    "missing_rate": float(r),
                    "reference_truth": str(ref),
                    "method": str(meth),
                    "focus_n_neg": float(grp["focus_n_neg"].mean()),
                    "focus_x4vg_fpr": _safe_mean(grp["focus_x4vg_fpr"]),
                    "x4vg_fpr_reduction": _safe_mean(grp["x4vg_fpr_reduction"]),
                    "union_roc_auc": _safe_mean(grp["union_roc_auc"]),
                    "union_pr_auc": _safe_mean(grp["union_pr_auc"]),
                    "union_brier": _safe_mean(grp["union_brier"]),
                    "eb_z0_mean": _safe_mean(grp["eb_z0_mean"]),
                }
            )
        pd.DataFrame(eb_rows).to_csv(
            out_dir / "q2_style_eb_threshold_comparison.csv", index=False, encoding="utf-8-sig"
        )

    # ==================== Export 3: Conformal Calibration Table ====================
    if conformal_records:
        cp_df_raw = pd.DataFrame(conformal_records)
        cp_df_raw.to_csv(out_dir / "q2_conformal_fold_records.csv",index=False,encoding="utf-8-sig")
        cp_rows = []
        cp_cols = [
            "marginal_coverage_core40",
            "marginal_coverage_full50",
            "joint_coverage_core40",
            "mean_piw_core40",
            "mean_piw_full50",
            "mean_joint_piw_core40",
            "width_error_spearman_core40",
            "plain_cp_coverage_core40",
            "plain_cp_piw_core40",
            "aps_coverage",
            "aps_mean_set_size",
            "aps_singleton_rate",
            "triage_green_rate",
            "triage_yellow_rate",
            "triage_red_rate",
            "triage_green_fnr",
            "triage_red_precision",
            "triage_overall_coverage",
        ]
        for r, grp in cp_df_raw.groupby("missing_rate", sort=True):
            row = {"missing_rate": float(r)}
            for c in cp_cols:
                row[c] = _safe_mean(grp[c])
            cp_rows.append(row)
        pd.DataFrame(cp_rows).to_csv(
            out_dir / "q2_conformal_calibration.csv", index=False, encoding="utf-8-sig"
        )

    # ==================== Export 4: End-to-End Batch Demo Cases ====================
    ordered_cases = [demo_cases_map[b] for b in DEMO_PRIORITY_BEERS if b in demo_cases_map]
    if red_candidate_case is not None:
        ordered_cases.append(red_candidate_case[1])
    if yellow_candidate_case is not None and not any(c["defect_risk"]["triage"] == "YELLOW" for c in ordered_cases):
        ordered_cases.append(yellow_candidate_case[1])
    with open(out_dir / "q2_batch_demo_cases.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "missing_rate_demo": 0.5,
                "conformal_note": "Beer-grouped five-fold cross-calibration, nominal 90%, test case from Rep-0.",
                "cases": ordered_cases,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    if supplemental is not None:
        supplemental.save()

    # ==================== Export 5: External Kaggle Macro-Sensory Sanity Check ====================
    try:
        run_kaggle_external_sanity_check(ds, out_json_path=out_dir / "q2_kaggle_sanity_check.json")
    except Exception as exc:
        print(f"[Q2 Runner] Warning: Kaggle sanity check skipped ({exc})")

    print(f"\n[Q2 Runner] Done in {time.time() - t_global:.1f}s! Summary:")
    cols_show = [
        "model", "missing_rate", "style_top1_mean", "core40_mae_mean",
        "core40_r2_mean", "defect_roc_auc_mean", "pdr_style_top1_pct", "pdr_core40_mae_pct",
    ]
    print(cv_summary[cols_show].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MathorCup 2026 Problem 2 Experiments")
    parser.add_argument("--modes", type=str, default="B0,A1,Full,A3,Full_ResMAE,Tabular_MAE", help="Comma-separated model modes")
    parser.add_argument("--max-folds", type=int, default=None, help="Limit number of CV folds (for smoke test)")
    parser.add_argument("--mcar-repeats", type=int, default=MCAR_REPEATS, help="MCAR mask repeats per rate>0")
    parser.add_argument("--out-dir",type=Path,default=OUTPUT_Q2_DIR,help="Output directory, useful for isolated previews")
    parser.add_argument("--supplemental",action="store_true",help="Capture held-out instrument and triage evaluations with the live models")
    args = parser.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    from q2.eval_instrument_block_missing import SupplementalEvaluation
    observer=SupplementalEvaluation(args.out_dir) if args.supplemental else None
    run_experiments(modes=modes, max_folds=args.max_folds, mcar_repeats=args.mcar_repeats,out_dir=args.out_dir,supplemental=observer)


if __name__ == "__main__":
    main()
