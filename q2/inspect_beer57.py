"""Read-only out-of-fold case diagnostic. Run from repo root with python -m q2.inspect_beer57."""
import json

import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from shared.contract_config import COARSE_MAP_Q2_22, CONFORMAL_ALPHA, DEFECT_MAIN_TAU, GLOBAL_SEED, MISSING_RATES
from shared.data_loader import apply_mask, generate_mcar_mask, get_or_create_louvain_communities, get_or_create_splits, load_raw_dataset
from q2.run_q2 import CORE_40_IDX, DEF5_IDX
from q2.conformal_engine import MaskConditionalConformalRegressor
from q2.eb_defect_risk import HierarchicalEBStyleThreshold
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle


def diagnose(beer_id=57):
    d = load_raw_dataset()
    row, = np.flatnonzero(d.beer_ids == beer_id)
    j, sp = next((j, sp) for j, sp in enumerate(get_or_create_splits(d.y_fine, d.beer_ids))
                 if sp["repeat"] == 0 and row in sp["test_idx"])
    tr = np.asarray(sp["train_idx"])
    g = get_or_create_louvain_communities(d.R2_spearman, d.chem_cols)
    labels = sorted(set(d.y_fine))
    y = d.Y_sens.to_numpy()
    seed = GLOBAL_SEED + j * 101
    bundle = fit_fold_pipeline(d.X_raw[tr], d.M_orig[tr], y[tr], d.y_fine[tr], d.Y_defect_5[tr],
                               d.chem_cols, labels, sorted(set(d.y_coarse)), d.R2_spearman, g, seed=seed)
    eb = HierarchicalEBStyleThreshold(match_global_rate=True).fit(y[tr][:, DEF5_IDX], d.y_fine[tr],
                                 COARSE_MAP_Q2_22, labels, match_tau=DEFECT_MAIN_TAU)
    oof = {r: dict(y_true=b["y_sens_true"], y_pred=b["y_sens_pred"], var_imp=b["var_imp"],
                   sample_id=np.arange(len(tr)), **({"sd_ens": b["sd_ens"]} if "sd_ens" in b else {}))
           for r,b in bundle.inner_oof_by_rate.items()}
    cp = MaskConditionalConformalRegressor(seed=seed, use_intensity=True).fit(oof,bundle.W_sens,alpha=CONFORMAL_ALPHA,core_idx=CORE_40_IDX)
    k = d.Y_sens.columns.get_loc("X4vg")
    dk = list(DEF5_IDX).index(k)
    case = dict(beer_id=beer_id, split=sp["split_id"], true_style=d.y_fine[row], true_4vg=float(y[row,k]),
                training_4vg_mean=float(y[tr,k].mean()), train_n=len(tr), views=[])
    for r in MISSING_RATES:
        m = generate_mcar_mask(d.M_orig,r,0)[[row]]
        out = predict_fold_bundle(bundle,apply_mask(d.X_raw[[row]],m))
        args = {"sd_ens":out["sd_ens"]} if "sd_ens" in out else {}
        pred = out["y_sens"]
        scale = np.maximum(cp.predict_intervals(pred,out["var_imp"],r,**args)["scale"][:,DEF5_IDX],.15)
        risk = eb.predict_exceedance(out["p_fine"],pred[:,DEF5_IDX],scale)
        prob = lambda array: float(array[0,dk])
        case["views"].append(dict(rate=r,pred_4vg=float(pred[0,k]),effective_scale=prob(scale),
            style_weighted_threshold=float(out["p_fine"][0]@eb.tau_matrix_[:,dk]),
            uniform_tail=float(ndtr((pred[0,k]-DEFECT_MAIN_TAU)/scale[0,dk])),
            eb_tail=prob(risk["p_per_defect"]),eb_union=float(risk["p_union"][0])))
    return case


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(diagnose(),ensure_ascii=False,indent=2))

