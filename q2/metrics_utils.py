"""
Standardized evaluation metrics, Performance Degradation Rate (PDR), and paired Wilcoxon tests
for MathorCup 2026 Track A Semifinal Problem 2.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from shared.contract_config import AF_30, CORE_40, SENS_50

CORE_40_IDX = [SENS_50.index(c) for c in CORE_40]
AF_30_IDX = [SENS_50.index(c) for c in AF_30]


def _regression_block_metrics(Y_true: np.ndarray, Y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, mean per-target R2, and mean per-target Pearson r."""
    err = Y_pred - Y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    r2_list = []
    r_list = []
    for d in range(Y_true.shape[1]):
        yt = Y_true[:, d]
        yp = Y_pred[:, d]
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        sse = float(np.sum((yt - yp) ** 2))
        if sst > 1e-12:
            r2_list.append(1.0 - sse / sst)
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            r_val = float(pearsonr(yt, yp).statistic)
            if np.isfinite(r_val):
                r_list.append(r_val)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": float(np.mean(r2_list)) if r2_list else 0.0,
        "r": float(np.mean(r_list)) if r_list else 0.0,
    }


def evaluate_predictions(
    y_fine_idx_true: np.ndarray,
    p_fine: np.ndarray,
    Y_sens_true: np.ndarray,
    Y_sens_pred: np.ndarray,
    y_defect_union_true: np.ndarray,
    p_defect_union: np.ndarray,
) -> Dict[str, float]:
    """Evaluate Tasks 1, 2 (Core-40, Full-50, AF-30), and 3 on a single fold/mask evaluation."""
    pred_top1 = np.argmax(p_fine, axis=1)
    top1 = float(np.mean(pred_top1 == y_fine_idx_true))
    top3_idx = np.argsort(p_fine, axis=1)[:, -3:]
    top3 = float(np.mean([y_fine_idx_true[i] in top3_idx[i] for i in range(len(y_fine_idx_true))]))
    macro_f1 = float(f1_score(y_fine_idx_true, pred_top1, average="macro", zero_division=0))

    c40 = _regression_block_metrics(Y_sens_true[:, CORE_40_IDX], Y_sens_pred[:, CORE_40_IDX])
    f50 = _regression_block_metrics(Y_sens_true, Y_sens_pred)
    af30 = _regression_block_metrics(Y_sens_true[:, AF_30_IDX], Y_sens_pred[:, AF_30_IDX])

    p_def = np.clip(p_defect_union, 1e-6, 1.0 - 1e-6)
    if len(np.unique(y_defect_union_true)) >= 2:
        roc_auc = float(roc_auc_score(y_defect_union_true, p_def))
        pr_auc = float(average_precision_score(y_defect_union_true, p_def))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
    brier = float(brier_score_loss(y_defect_union_true, p_def))

    return {
        "style_top1": top1,
        "style_top3": top3,
        "style_macro_f1": macro_f1,
        "core40_mae": c40["mae"],
        "core40_rmse": c40["rmse"],
        "core40_r2": c40["r2"],
        "core40_r": c40["r"],
        "full50_mae": f50["mae"],
        "full50_rmse": f50["rmse"],
        "full50_r2": f50["r2"],
        "full50_r": f50["r"],
        "af30_mae": af30["mae"],
        "af30_rmse": af30["rmse"],
        "af30_r2": af30["r2"],
        "af30_r": af30["r"],
        "defect_roc_auc": roc_auc,
        "defect_pr_auc": pr_auc,
        "defect_brier": brier,
    }


def compute_pdr_pct(val_r: float, val_0: float, higher_is_better: bool) -> float:
    """
    Performance Degradation Rate (%) relative to 0% missingness baseline.
    Positive PDR always means degradation (worse performance than 0% baseline);
    lower/closer-to-zero PDR means stronger robustness.
    """
    denom = abs(val_0) if abs(val_0) > 1e-8 else 1e-8
    if higher_is_better:
        return float((val_0 - val_r) / denom * 100.0)
    return float((val_r - val_0) / denom * 100.0)


def paired_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value across matched folds/repeats."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff = arr_a[mask] - arr_b[mask]
    if diff.size < 5 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except ValueError:
        return 1.0
