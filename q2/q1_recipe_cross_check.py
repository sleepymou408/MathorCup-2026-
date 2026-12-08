"""
Cross-problem linkage utility (Contract Section 5, Linkage 2):
Evaluates Problem 1's counterfactual low/no-alcohol brewing recipes (`outputs/q1/q1_counterfactual_recipes.csv`
or a provided 231-dim chemical profile) using Problem 2's full TriModal-BrewGuard Lite warning system
trained on all 250 beers (or excluding the target beer for strict out-of-sample evaluation).

Verifies that proposed Q1 recipes:
  1. Do NOT elevate 5-defect risk (Noisy-OR & EB style-adjusted probability) or trigger RED triage;
  2. Shift key Core-40 sensory intervals (esters, body, mouthfeel, overall) upward cleanly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from shared.contract_config import (
    COARSE_MAP_Q2_22,
    CONFORMAL_ALPHA,
    DEFECT_5_SENSORY,
    DEFECT_MAIN_TAU,
    GLOBAL_SEED,
    MISSING_RATES,
    OUTPUT_DIR,
    OUTPUT_Q2_DIR,
    SENS_50,
)
from shared.data_loader import (
    get_or_create_louvain_communities,
    load_raw_dataset,
)
from q2.conformal_engine import (
    APSStyleConformal,
    MaskConditionalConformalRegressor,
    MondrianRiskTriage,
)
from q2.round2_settings import regression_calibrator, production_risk
from q2.eb_defect_risk import GeneralizedNoisyOR, HierarchicalEBStyleThreshold
from q2.metrics_utils import CORE_40_IDX
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle

DEF5_IDX = [SENS_50.index(c) for c in DEFECT_5_SENSORY]


def evaluate_counterfactual_profiles(
    beer_ids_target: List[int],
    X_after_raw: np.ndarray,
    out_path: Optional[Path] = None,
) -> Dict:
    """
    Compare original vs counterfactual 231-dim chemical profiles using leave-one-out
    (excluding the evaluated beer from training) Full TriModal-BrewGuard Lite models.
    """
    ds = load_raw_dataset()
    louv = get_or_create_louvain_communities(ds.R2_spearman, ds.chem_cols)
    fine_classes = sorted(set(ds.y_fine))
    coarse_classes = sorted(set(ds.y_coarse))
    f2i = {c: i for i, c in enumerate(fine_classes)}
    y_fine_idx_all = np.array([f2i[s] for s in ds.y_fine], dtype=int)
    Y_sens_all = ds.Y_sens.to_numpy(dtype=np.float64)

    results = []
    for k_i, bid in enumerate(beer_ids_target):
        pos = int(np.where(ds.beer_ids == int(bid))[0][0])
        tr = np.array([i for i in range(len(ds.beer_ids)) if i != pos], dtype=int)

        bundle = fit_fold_pipeline(
            ds.X_raw[tr],
            ds.M_orig[tr],
            Y_sens_all[tr],
            ds.y_fine[tr],
            ds.Y_defect_5[tr],
            ds.chem_cols,
            fine_classes,
            coarse_classes,
            ds.R2_spearman,
            louv,
            mode="Full",
            eval_rates=MISSING_RATES,
            seed=GLOBAL_SEED + int(bid),
            build_inner_oof=True,
        )

        y_oof_u = np.concatenate([ds.y_defect_union[tr], ds.y_defect_union[tr]])

        eb_model = HierarchicalEBStyleThreshold(match_global_rate=True).fit(
            Y_sens_all[tr][:, DEF5_IDX],
            ds.y_fine[tr],
            COARSE_MAP_Q2_22,
            fine_classes,
            match_tau=DEFECT_MAIN_TAU,
        )

        sample_ids = np.arange(len(tr), dtype=int)
        oof_reg = {
            r: {
                "y_true": bundle.inner_oof_by_rate[r]["y_sens_true"],
                "y_pred": bundle.inner_oof_by_rate[r]["y_sens_pred"],
                "var_imp": bundle.inner_oof_by_rate[r]["var_imp"],
                "sample_id": sample_ids,
                "sd_ens":bundle.inner_oof_by_rate[r]["sd_ens"],
            }
            for r in MISSING_RATES
        }
        triage_or = GeneralizedNoisyOR(l2=0.05).fit(
            np.vstack([bundle.inner_oof_by_rate[r]["p_def5_base"] for r in (0.0, 0.5)]),
            y_oof_u,
        )
        oof_tri = {
            r: {
                "y_true": ds.y_defect_union[tr],
                "p_oof": triage_or.predict_proba(bundle.inner_oof_by_rate[r]["p_def5_base"]),
            }
            for r in MISSING_RATES
        }
        cp_reg = regression_calibrator(GLOBAL_SEED + int(bid)).fit(
            oof_reg, bundle.W_sens, alpha=CONFORMAL_ALPHA, core_idx=CORE_40_IDX
        )
        triage = MondrianRiskTriage().fit(oof_tri, alpha_safe=0.10, alpha_defect=0.10)

        X_pair = np.vstack([ds.X_raw[[pos]], X_after_raw[[k_i]]])
        out = predict_fold_bundle(bundle, X_pair)
        risk=production_risk(bundle,ds.y_defect_union[tr],ds.chem_cols,GLOBAL_SEED+int(bid))
        p_u=risk.predict(out)[0]
        itv = cp_reg.predict_intervals(out["y_sens"], out["var_imp"], 0.0, sd_ens=out["sd_ens"])
        s_def = np.maximum(itv["scale"][:, DEF5_IDX], 0.15)
        eb_out = eb_model.predict_exceedance(out["p_fine"], out["y_sens"][:, DEF5_IDX], s_def)
        tri = triage.predict_triage(triage_or.predict_proba(out["p_def5_base"]), 0.0)

        key_dims = ["A_esters_all", "F_esters_all", "body", "aftertaste", "overall"]
        delta_sens = {
            d: {
                "before": round(float(out["y_sens"][0, SENS_50.index(d)]), 4),
                "after": round(float(out["y_sens"][1, SENS_50.index(d)]), 4),
                "delta": round(
                    float(out["y_sens"][1, SENS_50.index(d)] - out["y_sens"][0, SENS_50.index(d)]), 4
                ),
            }
            for d in key_dims
        }

        results.append(
            {
                "beer_id": int(bid),
                "defect_risk_before": round(float(p_u[0]), 4),
                "defect_risk_after": round(float(p_u[1]), 4),
                "eb_risk_before": round(float(eb_out["p_union"][0]), 4),
                "eb_risk_after": round(float(eb_out["p_union"][1]), 4),
                "triage_before": str(tri["triage"][0]),
                "triage_after": str(tri["triage"][1]),
                "sensory_shifts": delta_sens,
            }
        )

    payload = {"n_recipes_checked": len(results), "results": results}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate Q1 recipes through Q2 warning engine")
    parser.add_argument(
        "--q1-recipes-csv",
        type=Path,
        default=OUTPUT_DIR / "q1" / "q1_counterfactual_recipes.csv",
        help="Path to Q1 counterfactual recipe CSV containing `beer` and 231 chemical columns",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_Q2_DIR / "q2_q1_recipe_cross_check.json",
    )
    args = parser.parse_args()
    if not args.q1_recipes_csv.exists():
        print(f"[Cross-Check] Waiting for Q1 deliverable: {args.q1_recipes_csv} not found yet.")
        return

    ds = load_raw_dataset()
    df = pd.read_csv(args.q1_recipes_csv)
    if "beer" not in df.columns:
        raise ValueError("q1_counterfactual_recipes.csv must contain integer column `beer`.")
    missing_cols = [c for c in ds.chem_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing {len(missing_cols)} chemical columns in Q1 recipe CSV (first 5: {missing_cols[:5]})")

    res = evaluate_counterfactual_profiles(
        beer_ids_target=[int(b) for b in df["beer"].tolist()],
        X_after_raw=df[ds.chem_cols].to_numpy(dtype=np.float64),
        out_path=args.out,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
