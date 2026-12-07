"""Fast 1-fold smoke test for B0, A1, Full, and A3 across 0%/30%/50%/70% missingness."""
import time
import numpy as np
from sklearn.metrics import f1_score, r2_score, roc_auc_score

from shared.contract_config import AF_30, CORE_40, MISSING_RATES, SENS_50
from shared.data_loader import (
    apply_mask,
    compute_fold_spearman_matrix,
    compute_louvain_from_matrix,
    generate_mcar_mask,
    get_or_create_louvain_communities,
    get_or_create_splits,
    load_raw_dataset,
)
from q2.multitask_models import fit_fold_pipeline, predict_fold_bundle


def main() -> None:
    ds = load_raw_dataset()
    splits = get_or_create_splits(ds.y_fine, ds.beer_ids)
    louv = get_or_create_louvain_communities(ds.R2_spearman, ds.chem_cols)
    fine_cls = sorted(set(ds.y_fine))
    coarse_cls = sorted(set(ds.y_coarse))
    f2i = {c: i for i, c in enumerate(fine_cls)}

    tr, te = splits[0]["train_idx"], splits[0]["test_idx"]
    Y = ds.Y_sens.to_numpy()
    c40 = [SENS_50.index(c) for c in CORE_40]
    af30 = [SENS_50.index(c) for c in AF_30]
    yte_f = np.array([f2i[s] for s in ds.y_fine[te]])
    yte_d = ds.y_defect_union[te]

    R_tr = compute_fold_spearman_matrix(ds.X_raw[tr])
    louv_tr = compute_louvain_from_matrix(R_tr, ds.chem_cols)

    for mode in ["B0", "A1", "Full", "A3"]:
        t0 = time.time()
        R_use = R_tr if mode == "A3" else ds.R2_spearman
        louv_use = louv_tr if mode == "A3" else louv
        bundle = fit_fold_pipeline(
            ds.X_raw[tr],
            ds.M_orig[tr],
            ds.C_lod[tr],
            Y[tr],
            ds.y_fine[tr],
            ds.Y_defect_5[tr],
            ds.chem_cols,
            fine_cls,
            coarse_cls,
            R_use,
            louv_use,
            mode=mode,
            build_inner_oof=(mode in ("Full", "A3")),
        )
        t_fit = time.time() - t0
        print(f"\n=== Mode: {mode} (fit={t_fit:.2f}s) ===")
        for r in MISSING_RATES:
            m = generate_mcar_mask(ds.M_orig[te], rate=r, repeat_idx=0)
            out = predict_fold_bundle(bundle, apply_mask(ds.X_raw[te], m), ds.C_lod[te])
            pf = out["p_fine"]
            ys = out["y_sens"]
            pd5 = out["p_def5"]
            p_union = 1.0 - np.prod(1.0 - pd5, axis=1)

            top1 = float(np.mean(pf.argmax(axis=1) == yte_f))
            top3 = float(np.mean([yte_f[i] in np.argsort(pf[i])[-3:] for i in range(len(yte_f))]))
            mf1 = float(f1_score(yte_f, pf.argmax(axis=1), average="macro", zero_division=0))
            c40_mae = float(np.mean(np.abs(ys[:, c40] - Y[te][:, c40])))
            c40_r2 = float(r2_score(Y[te][:, c40], ys[:, c40]))
            f50_r2 = float(r2_score(Y[te], ys))
            af30_mae = float(np.mean(np.abs(ys[:, af30] - Y[te][:, af30])))
            d_auc = float(roc_auc_score(yte_d, p_union))
            print(
                f"  r={r:.1f} | Style Top1={top1:.3f} Top3={top3:.3f} MacF1={mf1:.3f} | "
                f"C40_MAE={c40_mae:.4f} C40_R2={c40_r2:.4f} F50_R2={f50_r2:.4f} AF30_MAE={af30_mae:.4f} | "
                f"DefAUC={d_auc:.4f}"
            )


if __name__ == "__main__":
    main()
