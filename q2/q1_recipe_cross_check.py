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
                        if col not in ("esters_sum","aroma_hops_sum","acids_sum","sulfur_sum","kcalperc"):
                            raise ValueError(f"Unexplained change outside derived summaries: {col}")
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


def guard_profiles(pair,columns):
    if pair.shape!=(2,len(columns)):raise ValueError("Expected one before/after pair")
    if not np.array_equal(np.isfinite(pair[0]),np.isfinite(pair[1])):
        raise ValueError("A recipe cannot fill a missing measurement")
    levers={"betaglucan.mg.L.","unfermentables","GFS","ethyl_acetate","isopentyl_acetate",
            "ethyl_hexanoate","ethyl_octanoate","ethyl_decanoate","phenethyl_acetate","isoamyl_alcohol",
            "glycerol","bitterness","geraniol","linalool"}
    derived={"esters_sum","aroma_hops_sum","acids_sum","sulfur_sum","kcalperc"}
    defects={"DMS","X2.3.butanedione","X4VG","X.E..2.nonenal","acetaldehyde"}
    other=[i for i,n in enumerate(columns) if n not in levers|derived|defects]
    if not np.allclose(pair[0,other],pair[1,other],rtol=0,atol=1e-12,equal_nan=True):
        raise ValueError("A non-lever measurement changed")
    eth=columns.index("ethanol..v.v.")
    if pair[0,eth]!=pair[1,eth]:raise ValueError("Ethanol changed")
    for c in ("DMS","X2.3.butanedione","X4VG","X.E..2.nonenal","acetaldehyde"):
        j=columns.index(c)
        if pair[1,j]>pair[0,j]+1e-12:raise ValueError(f"Defect increase: {c}")


def evaluate_counterfactual_profiles(
    beer_ids_target: List[int],
    X_after_raw: np.ndarray,
    out_path: Optional[Path] = None,
    recipe_meta: Optional[Dict[int, Dict]] = None,
    generation: str = "active",
    variants=None,
) -> Dict:
    """
    Compare original vs counterfactual 231-dim chemical profiles using leave-one-out
    (excluding the evaluated beer from training) Full TriModal-BrewGuard Lite models.
    """
    from q2.r3_honest import HonestCalibration,graph
    from q2.round3_release import Release,spec
    from q2.r4_release import Release as Round4
    if generation=='active':
        receipt=OUTPUT_Q2_DIR/'round4/acceptance.json'
        generation='r4' if receipt.exists() and json.loads(receipt.read_text(encoding='utf8'))['decision']=='KEEP' else 'r3'
    if generation not in ('strict_old','new','r3','r4'):raise ValueError("Unknown Q2 generation")
    ds=load_raw_dataset(verify_spearman=False)
    fine_classes=sorted(COARSE_MAP_Q2_22);coarse_classes=sorted(set(COARSE_MAP_Q2_22.values()))
    y_fine_idx_all=np.array([fine_classes.index(c) for c in ds.y_fine])
    Y_sens_all=ds.Y_sens.to_numpy()
    results=[];last=None
    for k_i,bid in enumerate(beer_ids_target):
        pos=int(np.flatnonzero(ds.beer_ids==bid)[0])
        seed=GLOBAL_SEED+int(bid)
        if last!=bid:
            tr=np.flatnonzero(ds.beer_ids!=bid)
            r,g=graph(ds.X_raw[tr],ds.chem_cols,seed)
            bundle=fit_fold_pipeline(ds.X_raw[tr],ds.M_orig[tr],Y_sens_all[tr],ds.y_fine[tr],ds.Y_defect_5[tr],
                ds.chem_cols,fine_classes,coarse_classes,r,g,mode="A3",seed=seed,
                spectral=generation in ('new','r3','r4') and spec()['spectral'])
            eb_model=HierarchicalEBStyleThreshold(match_global_rate=True).fit(Y_sens_all[tr][:,DEF5_IDX],ds.y_fine[tr],
                COARSE_MAP_Q2_22,fine_classes,match_tau=DEFECT_MAIN_TAU)
            head=production_risk(bundle,ds.y_defect_union[tr],ds.chem_cols,seed)
            rel=None
            if generation in ("new","r3","r4"):
                rel=(Round4() if generation=="r4" else Release()).fit(ds.X_raw[tr],Y_sens_all[tr],ds.y_fine[tr],ds.chem_cols,bundle,head,seed)
                honest=rel.honest
            else:
                # The archived graph and reused calibration beers cannot be part of
                # a zero-leakage LOO comparator. Preserve the old point heads.
                honest=HonestCalibration().fit(ds.X_raw[tr],Y_sens_all[tr],ds.y_fine[tr],ds.chem_cols,seed,marginal=1.,joint=1.)
            last=bid
        X_pair=np.vstack([ds.X_raw[pos],X_after_raw[k_i]])
        guard_profiles(X_pair,ds.chem_cols)
        out=predict_fold_bundle(bundle,X_pair)
        if rel is None:
            p_u,_,p5=head.predict(out)
        else:
            out,p_u,_,p5=rel.point(X_pair,out)
        itv,raps_out,p_tri_pair,_,_=honest.predict(X_pair,out,0.)
        s_def=np.maximum(itv["scale"][:,DEF5_IDX],.15)
        eb_out=eb_model.predict_exceedance(out["p_fine"],out["y_sens"][:,DEF5_IDX],s_def)
        tri=honest.tri.predict_triage(p_tri_pair,0.)
        def _top3(p_row: np.ndarray) -> List[Dict[str, object]]:
            idx = np.argsort(-p_row)[:3]
            return [{"style": fine_classes[int(i)], "prob": float(p_row[i])} for i in idx]

        true_idx = int(y_fine_idx_all[pos])
        raps_before = [fine_classes[int(i)] for i in raps_out["sets"][0]]
        raps_after = [fine_classes[int(i)] for i in raps_out["sets"][1]]

        delta_sens = {}
        for d in KEY_CROSSCHECK_DIMS:
            j_d = SENS_50.index(d)
            b_val = float(out["y_sens"][0, j_d])
            a_val = float(out["y_sens"][1, j_d])
            delta_sens[d] = {
                "observed_true": float(Y_sens_all[pos, j_d]),
                "before": b_val,
                "after": a_val,
                "delta": float(a_val-b_val),
                "ci90_before": [float(itv["lower"][0, j_d]), float(itv["upper"][0, j_d])],
                "ci90_after": [float(itv["lower"][1, j_d]), float(itv["upper"][1, j_d])],
            }

        rec_entry: Dict[str, object] = {
            "beer": int(ds.beer_ids[pos]),
            "beer_id": int(bid),
            "q2_generation": generation,
            "q1_generation": variants[k_i] if variants is not None else "supplied",
            "fit_beers":ds.beer_ids[tr].tolist(),
            "proper_ids":ds.beer_ids[tr[honest.fit_ids_]].tolist(),
            "calibration_ids":ds.beer_ids[tr[honest.cal_ids_]].tolist(),
            "true_fine_style": str(ds.y_fine[pos]),
            "true_coarse_style": str(ds.y_coarse[pos]),
            "true_defect_union": int(ds.y_defect_union[pos]),
            "defect_risk_before": float(p_u[0]),
            "defect_risk_after": float(p_u[1]),
            "defect_risk_delta": float(p_u[1] - p_u[0]),
            "triage_score_before": float(p_tri_pair[0]),
            "triage_score_after": float(p_tri_pair[1]),
            "eb_risk_before": float(eb_out["p_union"][0]),
            "eb_risk_after": float(eb_out["p_union"][1]),
            "eb_risk_delta": float(eb_out["p_union"][1] - eb_out["p_union"][0]),
            "triage_before": str(tri["triage"][0]),
            "triage_after": str(tri["triage"][1]),
            "per_defect_prob_before": {
                DEFECT_5_SENSORY[m]: float(p5[0, m]) for m in range(len(DEFECT_5_SENSORY))
            },
            "per_defect_prob_after": {
                DEFECT_5_SENSORY[m]: float(p5[1, m]) for m in range(len(DEFECT_5_SENSORY))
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
        if hasattr(honest,'fit_groups'):
            rec_entry['calibration_members']=[dict(train=ds.beer_ids[tr[t]].tolist(),score=ds.beer_ids[tr[v]].tolist()) for t,v in zip(honest.fit_groups,honest.cal_groups)]
        if isinstance(recipe_meta,list):rec_entry["recipe_meta"]=recipe_meta[k_i]
        elif recipe_meta is not None and int(bid) in recipe_meta:
            rec_entry["recipe_meta"] = recipe_meta[int(bid)]
        results.append(rec_entry)

    payload = {
        "evaluation_protocol": "LOO with 249 unique training beers; all graphs are refit within the training set, all calibration scores exclude the scored beer from their fitted model.",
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
