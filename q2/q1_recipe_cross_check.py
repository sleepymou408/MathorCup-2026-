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
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from shared.contract_config import (
    COARSE_MAP_Q2_22,
    CONFORMAL_ALPHA,
    DEFECT_5_SENSORY,
    DEFECT_MAIN_TAU,
    GLOBAL_SEED,
    IDENTITY_33,
    LOG10_37,
    MISSING_RATES,
    OUTPUT_DIR,
    OUTPUT_Q2_DIR,
    SENS_50,
)
from shared.data_loader import (
    BeerDataset,
    get_or_create_louvain_communities,
    load_raw_dataset,
)
from q2.conformal_engine import MondrianRiskTriage
from q2.round2_settings import (
    production_risk,
    regression_calibrator,
    style_calibrator,
    untempered_style_probs,
)
from q2.eb_defect_risk import GeneralizedNoisyOR, HierarchicalEBStyleThreshold
from q2.metrics_utils import CORE_40_IDX
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle

DEF5_IDX = [SENS_50.index(c) for c in DEFECT_5_SENSORY]
KEY_CROSSCHECK_DIMS = [
    "A_esters_all",
    "F_esters_all",
    "A_hops_all",
    "F_hops_all",
    "bitternes",
    "body",
    "aftertaste",
    "overall",
]


def reconstruct_raw_profiles_from_q1(
    ds: BeerDataset,
    recipes_csv: Path,
    vectors_csv: Optional[Path] = None,
    rel_tol: float = 1e-4,
) -> Tuple[List[int], np.ndarray, Dict[int, Dict]]:
    """
    Build raw-scale (`1.csv` column convention) counterfactual profiles for Q2's
    `FoldPreprocessor.transform()`.

    Supports two input formats:
      1. Wide raw-scale CSV containing `beer` and all 231 `ds.chem_cols`.
      2. Long-format `semifinal-q1-fused` `q1_counterfactual_recipes.csv`
         (`record_type == 'compound_targets'`), optionally paired with
         `q1_counterfactual_vectors_231.csv` to propagate log-scale deltas on
         derived summary columns (e.g. `esters_sum`, `aroma_hops_sum`, `kcalperc`)
         without double-logging `IDENTITY_33` columns.
    """
    df = pd.read_csv(recipes_csv)
    if "beer" not in df.columns:
        raise ValueError(f"{recipes_csv} must contain integer column `beer`.")

    chem_to_idx = {c: i for i, c in enumerate(ds.chem_cols)}
    log37_set = set(LOG10_37)
    id33_set = set(IDENTITY_33)

    # Mode 1: wide 231-column raw-scale table
    if all(c in df.columns for c in ds.chem_cols):
        beer_ids = [int(b) for b in df["beer"].tolist()]
        X_after = df[ds.chem_cols].to_numpy(dtype=np.float64)
        meta = {
            bid: {"source_format": "wide_raw_231", "role": None}
            for bid in beer_ids
        }
        return beer_ids, X_after, meta

    # Mode 2: long-format `q1_counterfactual_recipes.csv`
    required_long = {"record_type", "beer", "field", "current", "recommended"}
    if not required_long.issubset(df.columns):
        missing_cols = [c for c in ds.chem_cols if c not in df.columns]
        raise ValueError(
            f"Unsupported recipe CSV schema: neither wide 231-col (missing {len(missing_cols)} cols) "
            f"nor long-format compound_targets (requires {sorted(required_long)})."
        )

    ct = df[df["record_type"] == "compound_targets"].copy()
    if ct.empty:
        raise ValueError(f"No `record_type == 'compound_targets'` rows found in {recipes_csv}.")

    vec_df = pd.read_csv(vectors_csv) if (vectors_csv is not None and vectors_csv.exists()) else None

    beer_ids: List[int] = []
    rows_after: List[np.ndarray] = []
    meta_map: Dict[int, Dict] = {}
    eth_idx = chem_to_idx.get("ethanol..v.v.")

    for bid_raw, grp in ct.groupby("beer", sort=False):
        bid = int(bid_raw)
        matches = np.where(ds.beer_ids == bid)[0]
        if matches.size == 0:
            raise ValueError(f"Beer #{bid} not found in 1.csv dataset.")
        pos = int(matches[0])
        x_base = ds.X_raw[pos].copy()
        x_new = x_base.copy()

        direct_levers: List[str] = []
        max_rel_err = 0.0
        for _, row in grp.iterrows():
            field = str(row["field"])
            if field not in chem_to_idx:
                raise ValueError(f"Unknown chemical field `{field}` for Beer #{bid}.")
            j = chem_to_idx[field]
            cur_val = float(row["current"])
            rec_val = float(row["recommended"])
            raw_base = float(x_base[j])

            if field in log37_set:
                if rec_val <= 0.0:
                    raise ValueError(f"Non-positive recommended value {rec_val} for LOG10_37 field `{field}`.")
                raw_phys = 10.0 ** raw_base
                rel_err = abs(raw_phys - cur_val) / max(abs(cur_val), 1e-12)
                if rel_err > rel_tol:
                    raise ValueError(
                        f"Scale mismatch on Beer #{bid} `{field}` (LOG10_37): "
                        f"10**raw={raw_phys:.6g} vs recipe current={cur_val:.6g} (rel_err={rel_err:.3e})."
                    )
                x_new[j] = np.log10(rec_val)
            elif field in id33_set:
                rel_err = abs(raw_base - cur_val) / max(abs(cur_val), 1e-12)
                if rel_err > rel_tol:
                    raise ValueError(
                        f"Scale mismatch on Beer #{bid} `{field}` (IDENTITY_33): "
                        f"raw={raw_base:.6g} vs recipe current={cur_val:.6g} (rel_err={rel_err:.3e})."
                    )
                x_new[j] = rec_val
            else:
                raise ValueError(
                    f"Recipe target `{field}` is neither in LOG10_37 nor IDENTITY_33; "
                    f"explicit scale mapping is required to prevent double transformation."
                )
            max_rel_err = max(max_rel_err, rel_err)
            direct_levers.append(field)

        propagated_derived: Dict[str, float] = {}
        if vec_df is not None:
            vb = vec_df[(vec_df["beer"] == bid) & (vec_df["vector_state"] == "before")]
            va = vec_df[(vec_df["beer"] == bid) & (vec_df["vector_state"] == "after_optimized")]
            if not vb.empty and not va.empty:
                b_row = vb.iloc[0]
                a_row = va.iloc[0]
                direct_set = set(direct_levers)
                for col in ds.chem_cols:
                    if col in direct_set or col not in vec_df.columns:
                        continue
                    bv = float(b_row[col])
                    av = float(a_row[col])
                    if np.isnan(bv) or np.isnan(av):
                        continue
                    delta = av - bv
                    if abs(delta) > 1e-10:
                        if col in id33_set:
                            raise ValueError(
                                f"Refusing to apply log-space vector delta to linear IDENTITY_33 column `{col}`."
                            )
                        j = chem_to_idx[col]
                        if np.isfinite(x_base[j]):
                            x_new[j] = x_base[j] + delta
                            propagated_derived[col] = round(float(delta), 6)

        ethanol_locked = True
        if eth_idx is not None and np.isfinite(x_base[eth_idx]):
            ethanol_locked = bool(abs(x_new[eth_idx] - x_base[eth_idx]) <= 1e-12)

        role_val = str(grp["role"].iloc[0]) if "role" in grp.columns else None
        beer_ids.append(bid)
        rows_after.append(x_new)
        meta_map[bid] = {
            "source_format": "q1_fused_long_scale_safe",
            "role": role_val,
            "n_direct_levers": len(direct_levers),
            "direct_levers": direct_levers,
            "propagated_derived_deltas": propagated_derived,
            "max_current_rel_err": float(f"{max_rel_err:.3e}"),
            "ethanol_locked": ethanol_locked,
        }

    return beer_ids, np.vstack(rows_after), meta_map


def evaluate_counterfactual_profiles(
    beer_ids_target: List[int],
    X_after_raw: np.ndarray,
    out_path: Optional[Path] = None,
    recipe_meta: Optional[Dict[int, Dict]] = None,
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
                "sd_ens": bundle.inner_oof_by_rate[r]["sd_ens"],
            }
            for r in MISSING_RATES
        }
        oof_aps = {
            r: {
                "y_true_idx": y_fine_idx_all[tr],
                "probs": bundle.inner_oof_by_rate[r]["p_fine_raw"],
                "sample_id": sample_ids,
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
        aps_cls = style_calibrator(GLOBAL_SEED + int(bid)).fit(oof_aps, alpha=CONFORMAL_ALPHA)
        triage = MondrianRiskTriage().fit(oof_tri, alpha_safe=0.10, alpha_defect=0.10)

        X_pair = np.vstack([ds.X_raw[[pos]], X_after_raw[[k_i]]])
        out = predict_fold_bundle(bundle, X_pair)
        risk = production_risk(bundle, ds.y_defect_union[tr], ds.chem_cols, GLOBAL_SEED + int(bid))
        p_u, _, p5 = risk.predict(out)
        itv = cp_reg.predict_intervals(out["y_sens"], out["var_imp"], 0.0, sd_ens=out["sd_ens"])
        s_def = np.maximum(itv["scale"][:, DEF5_IDX], 0.15)
        eb_out = eb_model.predict_exceedance(out["p_fine"], out["y_sens"][:, DEF5_IDX], s_def)
        p_tri_pair = triage_or.predict_proba(out["p_def5_base"])
        tri = triage.predict_triage(p_tri_pair, 0.0)

        set_probs = untempered_style_probs(out["p_fine"], bundle.style_clean.temperature_)
        raps_out = aps_cls.predict_sets(set_probs, 0.0, randomized=False)

        def _top3(p_row: np.ndarray) -> List[Dict[str, object]]:
            idx = np.argsort(-p_row)[:3]
            return [{"style": fine_classes[int(i)], "prob": round(float(p_row[i]), 4)} for i in idx]

        true_idx = int(y_fine_idx_all[pos])
        raps_before = [fine_classes[int(i)] for i in raps_out["sets"][0]]
        raps_after = [fine_classes[int(i)] for i in raps_out["sets"][1]]

        delta_sens = {}
        for d in KEY_CROSSCHECK_DIMS:
            j_d = SENS_50.index(d)
            b_val = float(out["y_sens"][0, j_d])
            a_val = float(out["y_sens"][1, j_d])
            delta_sens[d] = {
                "observed_true": round(float(Y_sens_all[pos, j_d]), 4),
                "before": round(b_val, 4),
                "after": round(a_val, 4),
                "delta": round(a_val - b_val, 4),
                "ci90_before": [round(float(itv["lower"][0, j_d]), 4), round(float(itv["upper"][0, j_d]), 4)],
                "ci90_after": [round(float(itv["lower"][1, j_d]), 4), round(float(itv["upper"][1, j_d]), 4)],
            }

        rec_entry: Dict[str, object] = {
            "beer_id": int(bid),
            "true_fine_style": str(ds.y_fine[pos]),
            "true_coarse_style": str(ds.y_coarse[pos]),
            "true_defect_union": int(ds.y_defect_union[pos]),
            "defect_risk_before": round(float(p_u[0]), 4),
            "defect_risk_after": round(float(p_u[1]), 4),
            "defect_risk_delta": round(float(p_u[1] - p_u[0]), 4),
            "triage_score_before": round(float(p_tri_pair[0]), 4),
            "triage_score_after": round(float(p_tri_pair[1]), 4),
            "eb_risk_before": round(float(eb_out["p_union"][0]), 4),
            "eb_risk_after": round(float(eb_out["p_union"][1]), 4),
            "eb_risk_delta": round(float(eb_out["p_union"][1] - eb_out["p_union"][0]), 4),
            "triage_before": str(tri["triage"][0]),
            "triage_after": str(tri["triage"][1]),
            "per_defect_prob_before": {
                DEFECT_5_SENSORY[m]: round(float(p5[0, m]), 4) for m in range(len(DEFECT_5_SENSORY))
            },
            "per_defect_prob_after": {
                DEFECT_5_SENSORY[m]: round(float(p5[1, m]), 4) for m in range(len(DEFECT_5_SENSORY))
            },
            "style_top3_before": _top3(out["p_fine"][0]),
            "style_top3_after": _top3(out["p_fine"][1]),
            "raps_set_size_before": int(raps_out["set_sizes"][0]),
            "raps_set_size_after": int(raps_out["set_sizes"][1]),
            "raps_set_before": raps_before,
            "raps_set_after": raps_after,
            "true_style_in_raps_before": bool(true_idx in raps_out["sets"][0]),
            "true_style_in_raps_after": bool(true_idx in raps_out["sets"][1]),
            "sensory_shifts": delta_sens,
        }
        if recipe_meta is not None and int(bid) in recipe_meta:
            rec_entry["recipe_meta"] = recipe_meta[int(bid)]
        results.append(rec_entry)

    payload = {
        "evaluation_protocol": "Leave-One-Out (n_train=249) Full TriModal-BrewGuard Lite Round-2",
        "n_recipes_checked": len(results),
        "results": results,
    }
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
        help="Path to Q1 counterfactual recipe CSV (wide raw 231-col or semifinal-q1-fused long format)",
    )
    parser.add_argument(
        "--q1-vectors-csv",
        type=Path,
        default=None,
        help="Optional path to semifinal-q1-fused q1_counterfactual_vectors_231.csv for derived-column deltas",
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

    vectors_path = args.q1_vectors_csv
    if vectors_path is None:
        sibling = args.q1_recipes_csv.parent / "q1_counterfactual_vectors_231.csv"
        if sibling.exists():
            vectors_path = sibling

    ds = load_raw_dataset()
    beer_ids, X_after_raw, recipe_meta = reconstruct_raw_profiles_from_q1(
        ds, args.q1_recipes_csv, vectors_csv=vectors_path
    )
    res = evaluate_counterfactual_profiles(
        beer_ids_target=beer_ids,
        X_after_raw=X_after_raw,
        out_path=args.out,
        recipe_meta=recipe_meta,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
