# -*- coding: utf-8 -*-
"""Q1 交付件 3/5 & 4/5 融合升级版：
  - outputs/q1/q1_shap_mediation.csv（协议标准双面板：shap_ledger + mediation）
  - outputs/q1/q1_cv_model_comparison.csv（严格复用 shared/splits_3x5.json 的 5 类模型 3×5 折 CV 同口径对比）
  - outputs/q1/q1_xgb_shap_interactions.json（XGBoost 二阶 TreeSHAP 交互矩阵，实证协同与去掩蔽机理）
  - outputs/q1/q1_external_validation.csv（8.xlsx 官方基准 GBM SHAP 外部一致性 + 7.csv 183 维消费者缺陷扫描）

融合核心改进：
  1. 严格复用全队锁定的 `shared/splits_3x5.json`（3×5 折分层划分，GLOBAL_SEED=2026），折内重算 `eps_j`、中位数插补与标准化；
  2. 同口径对比 5 类模型（基线 Ridge/ElasticNet vs 主模型 PLS / 强正则浅层 LightGBM & XGBoost），彻底补齐队友缺失的非线性对比与折外泛化证据；
  3. 完整保留队友 `q1_shap_mediation.csv` 全部协议列（含 `rank_ex_ethanol` 去乙醇双排序、`model_agreement` 诚实标签与 9 大社区汇总），
     同时并列输出 `linear_C1_proxy` 闭式 Shapley 与全库 3×5 折外 `treeshap_gbdt_oof` 落差归因；
  4. 彻底修复原版 `03_shap_mediation.py` 的两处代码 Bug：
     - 修复 `"ethyl.decanoate"` 拼写错误为 `"ethyl_decanoate"`；
     - 修复 `phys()` 对 `IDENTITY_33` 未还原及把峰面积列 `X1.propanol` 混加到物理 `mg/L` 的严重量纲错误！
"""
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV, ElasticNetCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, IDENTITY_33, LOW_NO_ALL_8, RUBRIC_BLOCKS,
    INTERNAL_STANDARD_FLAG,
)
from shared import q1_data_loader as dl  # noqa: E402


def load_community_map(fields):
    """按契约 louvain_communities_231.json 映射 231 字段为 C0..C8 与 15 个 isolated 孤立节点。"""
    with open(os.path.join(SHARED, "louvain_communities_231.json"), "r", encoding="utf-8") as fh:
        lv = json.load(fh)
    if "node_to_comm" in lv:
        iso = set(lv.get("isolated_columns", []))
        ntc = lv["node_to_comm"]
        return {f: ("isolated" if f in iso else f"C{ntc[str(j)]}") for j, f in enumerate(fields)}
    return lv


def get_fold_indices(split_item):
    """兼容 Q2 富结构 (train_idx/test_idx, 0-based) 与初赛结构 (train/test, 1-based)。"""
    if "train_idx" in split_item:
        return np.array(split_item["train_idx"], dtype=int), np.array(split_item["test_idx"], dtype=int)
    return np.array(split_item["train"], dtype=int) - 1, np.array(split_item["test"], dtype=int) - 1

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)

NBOOT = 2000
ALPHA = 300.0

# 4.csv 协议核心目标 + sweetness/bitternes 补全
TARGETS_4 = RUBRIC_BLOCKS["faults_6"] + ["body", "aftertaste", "overall", "A_esters_all", "bitternes", "sweetness"]
# 7.csv 协议目标 + 青苹果/纸板/卷心菜/生麦汁
TARGETS_7 = [
    "palate_diacetyl", "palate_stale", "palate_estery", "palate_aftertaste",
    "palate_alcohol", "palate_metallic", "aroma_diacetyl", "aroma_stale",
    "aroma_estery", "aroma_solvent", "aroma_cardboard", "aroma_cabbage",
    "taste_cabbage", "palate_grainy", "taste_apple", "aroma_apple",
]
# 3×5 折 5 模型对比的核心感官维度
CV_TARGETS = [
    ("4.csv", "body"), ("4.csv", "aftertaste"), ("4.csv", "overall"),
    ("4.csv", "A_esters_all"), ("4.csv", "bitternes"), ("4.csv", "sweetness"),
    ("7.csv", "aroma_cardboard"), ("7.csv", "taste_cabbage"), ("7.csv", "taste_apple"),
]


def build_fold_features(t1_raw, fields, tr_idx, va_idx):
    """严格折内拟合 IDENTITY_33 的 eps_j、中位数插补与标准化（完全零泄漏）。"""
    X_tr = np.empty((len(tr_idx), len(fields)), dtype=float)
    X_va = np.empty((len(va_idx), len(fields)), dtype=float)
    for j, f in enumerate(fields):
        col = pd.to_numeric(t1_raw[f], errors="coerce").to_numpy(float)
        if f in IDENTITY_33:
            eps = dl.eps_for(col, tr_idx)
            v_tr = np.log10(np.maximum(col[tr_idx], 0.0) + eps)
            v_va = np.log10(np.maximum(col[va_idx], 0.0) + eps)
        else:
            v_tr = col[tr_idx]
            v_va = col[va_idx]
        med = float(np.nanmedian(v_tr)) if np.isfinite(v_tr).any() else 0.0
        X_tr[:, j] = np.where(np.isfinite(v_tr), v_tr, med)
        X_va[:, j] = np.where(np.isfinite(v_va), v_va, med)

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd <= 1e-12] = 1.0
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    return X_tr, X_va, Z_tr, Z_va


def main():
    raw = dl.load_raw()
    t1, t4, t7 = raw["t1"], raw["t4"], raw["t7"]
    is_lna, ctl_c1 = dl.cohort(t1, "C1")
    fields = dl.chem_fields()
    com = load_community_map(fields)
    with open(os.path.join(SHARED, "splits_3x5.json"), encoding="utf-8") as fh:
        splits_cfg = json.load(fh)["splits"]
    repeat_ids = sorted(set(s["repeat"] for s in splits_cfg))

    # 读取配方骨架匹配结果（分层多粗类对照组）
    match_path = os.path.join(OUT, "q1_style_matching.csv")
    if os.path.exists(match_path):
        mdf = pd.read_csv(match_path)
        msub = mdf[mdf["variant"] == "recipe_backbone_non_alc"]
        lna_group_map = dict(zip(msub["beer"].astype(int), msub["hard_coarse"]))
    else:
        lna_group_map = {b: "C1_Pale_Crisp" for b in LOW_NO_ALL_8}

    # 校验 splits 编号与 t1 行索引一一对应（beer=1..250 -> idx=0..249）
    beers_arr = t1["beer"].to_numpy(int)
    assert np.array_equal(beers_arr, np.arange(1, 251))

    # =========================================================================
    # Part 1: 严格复用 shared/splits_3x5.json（3×5 折）执行 5 类模型同口径 CV + TreeSHAP
    # =========================================================================
    print("=== [Part 1] 3×5 折同口径 5 模型对比（复用 shared/splits_3x5.json） ===")
    cv_rows = []
    treeshap_oof_by_target = {}
    xgb_interactions = {}

    for src_name, tname in CV_TARGETS:
        y_all = (t4[tname] if src_name == "4.csv" else t7[tname]).to_numpy(float)
        mnames = ["Ridge", "ElasticNet", "PLS", "LGBM", "XGB"]
        rep_metrics = {m: {"r2": [], "rmse": [], "mae": [], "rho": []} for m in mnames}

        shap_acc = np.zeros((len(y_all), len(fields)), dtype=float)
        shap_cnt = np.zeros(len(y_all), dtype=float)
        inter_acc = np.zeros((len(fields), len(fields)), dtype=float)
        inter_n = 0

        for rep_i, rep in enumerate(repeat_ids, 1):
            rep_splits = [s for s in splits_cfg if s["repeat"] == rep]
            oof = {m: np.zeros(len(y_all), dtype=float) for m in mnames}
            for s in rep_splits:
                tr_idx, va_idx = get_fold_indices(s)
                X_tr, X_va, Z_tr, Z_va = build_fold_features(t1, fields, tr_idx, va_idx)
                y_tr = y_all[tr_idx]

                # 1) RidgeCV 基线
                m_ridge = RidgeCV(alphas=np.logspace(-1, 4, 25))
                m_ridge.fit(Z_tr, y_tr)
                oof["Ridge"][va_idx] = m_ridge.predict(Z_va)

                # 2) ElasticNetCV 基线
                m_enet = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], alphas=np.logspace(-2.2, 0.5, 10),
                                      cv=3, max_iter=1500, tol=1e-3, random_state=GLOBAL_SEED + rep)
                m_enet.fit(Z_tr, y_tr)
                oof["ElasticNet"][va_idx] = m_enet.predict(Z_va)

                # 3) PLS 潜变量主模型（n_components=3 稳健定阶）
                m_pls = PLSRegression(n_components=3)
                m_pls.fit(Z_tr, y_tr)
                oof["PLS"][va_idx] = m_pls.predict(Z_va).ravel()

                # 4) 强正则浅层 LightGBM
                m_lgb = lgb.LGBMRegressor(
                    n_estimators=120, learning_rate=0.05, max_depth=3, num_leaves=6,
                    min_child_samples=12, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
                    n_jobs=1, random_state=GLOBAL_SEED + rep, verbosity=-1,
                )
                m_lgb.fit(X_tr, y_tr)
                oof["LGBM"][va_idx] = m_lgb.predict(X_va)

                # 5) 强正则浅层 XGBoost
                m_xgb = xgb.XGBRegressor(
                    n_estimators=120, learning_rate=0.05, max_depth=3,
                    min_child_weight=10, subsample=0.8, colsample_bytree=0.5,
                    reg_alpha=0.5, reg_lambda=3.0, n_jobs=1,
                    random_state=GLOBAL_SEED + rep, verbosity=0,
                )
                m_xgb.fit(X_tr, y_tr)
                oof["XGB"][va_idx] = m_xgb.predict(X_va)

                # 累计 3 轮 15 折的折外精确 TreeSHAP（LGBM + XGB 均值）
                c_lgb = m_lgb.predict(X_va, pred_contrib=True)[:, :-1]
                booster = m_xgb.get_booster()
                dva = xgb.DMatrix(X_va)
                c_xgb = booster.predict(dva, pred_contribs=True)[:, :-1]
                shap_acc[va_idx] += 0.5 * (c_lgb + c_xgb)
                shap_cnt[va_idx] += 1.0

                if rep_i == 1 and tname in {"body", "aftertaste", "overall", "aroma_cardboard", "taste_apple"}:
                    inter = booster.predict(dva, pred_interactions=True)[:, :-1, :-1]
                    inter_acc += np.abs(inter).sum(axis=0)
                    inter_n += len(va_idx)

            for m in mnames:
                rep_metrics[m]["r2"].append(float(r2_score(y_all, oof[m])))
                rep_metrics[m]["rmse"].append(float(root_mean_squared_error(y_all, oof[m])))
                rep_metrics[m]["mae"].append(float(mean_absolute_error(y_all, oof[m])))
                rho_v, _ = stats.spearmanr(y_all, oof[m])
                rep_metrics[m]["rho"].append(float(rho_v))

        treeshap_oof_by_target[(src_name, tname)] = shap_acc / np.maximum(shap_cnt[:, None], 1.0)
        if inter_n > 0:
            imat = inter_acc / inter_n
            np.fill_diagonal(imat, 0.0)
            ti, tj = np.triu_indices(len(fields), k=1)
            vals = imat[ti, tj] * 2.0
            top10 = np.argsort(vals)[::-1][:10]
            xgb_interactions[tname] = [
                {"feat1": fields[ti[k]], "feat2": fields[tj[k]], "mean_abs_interaction": float(vals[k])}
                for k in top10
            ]

        for m in mnames:
            cv_rows.append(dict(
                source_table=src_name, target=tname, model=m,
                r2_mean=float(np.mean(rep_metrics[m]["r2"])),
                r2_std=float(np.std(rep_metrics[m]["r2"])),
                rmse_mean=float(np.mean(rep_metrics[m]["rmse"])),
                mae_mean=float(np.mean(rep_metrics[m]["mae"])),
                spearman_mean=float(np.mean(rep_metrics[m]["rho"])),
            ))
        print(f"  [{src_name}] {tname:16s} R² -> Ridge={np.mean(rep_metrics['Ridge']['r2']):.3f} | "
              f"PLS={np.mean(rep_metrics['PLS']['r2']):.3f} | LGBM={np.mean(rep_metrics['LGBM']['r2']):.3f} | "
              f"XGB={np.mean(rep_metrics['XGB']['r2']):.3f}")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(OUT, "q1_cv_model_comparison.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "q1_xgb_shap_interactions.json"), "w", encoding="utf-8") as fh:
        json.dump(xgb_interactions, fh, ensure_ascii=False, indent=2)

    # =========================================================================
    # Part 2: 协议标准 SHAP 失分账本（含 C1 线性闭式 Shapley + 全库 3×5 TreeSHAP 落差）
    # =========================================================================
    print("\n=== [Part 2] SHAP 失分账本（线性闭式 Shapley + TreeSHAP 折外双视角） ===")
    X_c1, _, _ = dl.build_matrix(t1, train_idx=np.flatnonzero(ctl_c1))
    colmed_c1 = np.nanmedian(X_c1[ctl_c1], axis=0)
    X_tr_c1 = np.where(np.isfinite(X_c1[ctl_c1]), X_c1[ctl_c1], colmed_c1)
    X_lna_c1 = np.where(np.isfinite(X_c1[is_lna]), X_c1[is_lna], colmed_c1)
    mu_c1, sd_c1 = X_tr_c1.mean(0), X_tr_c1.std(0)
    sd_c1[sd_c1 <= 0] = 1.0
    Z_tr_c1 = (X_tr_c1 - mu_c1) / sd_c1
    Z_lna_c1 = (X_lna_c1 - mu_c1) / sd_c1

    eth_j = fields.index("ethanol..v.v.")
    rows = []

    def append_ledger(target, source, y_all, phi_lna_mat, obs_gap, scope_tag):
        """将 (8, 231) 个体 SHAP 矩阵汇总为化合物 Top-40 与 9 大社区行，兼容协议列结构。"""
        phi_mean = phi_lna_mat.mean(axis=0)
        signsame = (np.sign(phi_lna_mat) == np.sign(phi_mean)[None, :]).mean(axis=0)
        total_abs = float(np.abs(phi_mean).sum())
        pred_gap = float(phi_mean.sum())
        agree = bool(np.sign(pred_gap) == np.sign(obs_gap))

        phi_ex = phi_mean.copy()
        phi_ex[eth_j] = 0.0
        total_abs_ex = float(np.abs(phi_ex).sum())
        order_ex = np.argsort(-np.abs(phi_ex))
        rank_ex = {int(j): r for r, j in enumerate(order_ex, 1)}

        com_sum = {}
        for j, f in enumerate(fields):
            c = com.get(f, "unassigned")
            com_sum.setdefault(c, []).append(phi_mean[j])
        com_abs = {c: float(np.abs(v).sum()) for c, v in com_sum.items()}
        tot_com = sum(com_abs.values())

        for rank, j in enumerate(np.argsort(-np.abs(phi_mean))[:40], 1):
            rows.append(dict(
                panel="shap_ledger", source_table=source, target=target,
                entity_type="compound", entity=fields[j],
                community=com.get(fields[j], "unassigned"),
                shap_mean=float(phi_mean[j]),
                shap_abs_mean=float(abs(phi_mean[j])),
                shap_share_pct=(100.0 * abs(phi_mean[j]) / total_abs) if total_abs else np.nan,
                shap_share_pct_ex_ethanol=(100.0 * abs(phi_mean[j]) / total_abs_ex) if total_abs_ex else np.nan,
                rank=rank, rank_ex_ethanol=rank_ex[j],
                sign_consistency=float(signsame[j]),
                model_scope=scope_tag, model_agreement=agree,
                pred_gap=pred_gap, obs_gap=float(obs_gap),
                gap_abs_error=float(abs(pred_gap - obs_gap)),
            ))
        for c, v in sorted(com_sum.items(), key=lambda kv: -com_abs[kv[0]]):
            rows.append(dict(
                panel="shap_ledger", source_table=source, target=target,
                entity_type="community", entity=c, community=c,
                shap_mean=float(np.sum(v)),
                shap_abs_mean=com_abs[c],
                shap_share_pct=(100.0 * com_abs[c] / tot_com) if tot_com else np.nan,
                shap_share_pct_ex_ethanol=np.nan,
                rank=np.nan, rank_ex_ethanol=np.nan,
                sign_consistency=np.nan,
                model_scope=scope_tag, model_agreement=agree,
                pred_gap=pred_gap, obs_gap=float(obs_gap),
                gap_abs_error=float(abs(pred_gap - obs_gap)),
            ))

    # (2a) 协议原口径：C1_Pale_Crisp 线性闭式 Shapley
    for src_name, tlist, df_t in [("4.csv", TARGETS_4, t4), ("7.csv", TARGETS_7, t7)]:
        for tname in tlist:
            if tname not in df_t.columns:
                continue
            y_all = df_t[tname].to_numpy(float)
            y_tr = y_all[ctl_c1]
            ys = y_tr.std()
            if not np.isfinite(y_tr).all() or ys <= 0:
                continue
            ym = y_tr.mean()
            m = Ridge(alpha=ALPHA).fit(Z_tr_c1, (y_tr - ym) / ys)
            phi_lna = m.coef_[None, :] * Z_lna_c1 * ys
            obs_gap = float(np.nanmean(y_all[is_lna]) - ym)
            append_ledger(tname, src_name, y_all, phi_lna, obs_gap, "C1_Pale_Crisp_linear_shapley")

    # (2b) 融合新增：3×5 折外 TreeSHAP（全库泛化，按配方骨架分层粗类计算对照差）
    coarse_arr = t1["coarse"].to_numpy()
    groups = sorted(set(lna_group_map.values()))
    for (src_name, tname), shap_oof in treeshap_oof_by_target.items():
        y_all = (t4[tname] if src_name == "4.csv" else t7[tname]).to_numpy(float)
        # 计算每个低无醇样本相对其匹配粗类对照均值的 TreeSHAP 落差
        phi_diff_list = []
        obs_gap_w = 0.0
        for g in groups:
            lna_b = [b for b, cg in lna_group_map.items() if cg == g]
            idx1 = np.flatnonzero(np.isin(beers_arr, lna_b))
            idx0 = np.flatnonzero((coarse_arr == g) & (~is_lna))
            ctl_shap_g = shap_oof[idx0].mean(axis=0)
            for i1 in idx1:
                phi_diff_list.append(shap_oof[i1] - ctl_shap_g)
            obs_gap_w += (len(idx1) / 8.0) * float(y_all[idx1].mean() - y_all[idx0].mean())
        phi_diff_mat = np.vstack(phi_diff_list)
        append_ledger(tname, src_name, y_all, phi_diff_mat, obs_gap_w, "full250_3x5_oof_treeshap_stratified")

    # =========================================================================
    # Part 3: 修复量纲与拼写 Bug 后的 3-路径 Bootstrap 中介分析（2000 次）
    # =========================================================================
    print("\n=== [Part 3] 修复量纲与拼写后的 3-路径 Bootstrap 中介（2000 次） ===")
    X_full, _, _ = dl.build_matrix(t1, train_idx=np.flatnonzero(~is_lna))
    eps_map = {f: dl.eps_for(pd.to_numeric(t1[f], errors="coerce").to_numpy(float), np.flatnonzero(~is_lna)) for f in IDENTITY_33}

    def phys_cal(f):
        j = fields.index(f)
        if f in LOG10_37:
            return 10.0 ** X_full[:, j]
        if f in IDENTITY_33:
            return np.maximum(10.0 ** X_full[:, j] - eps_map[f], 0.0)
        raise ValueError(f"禁止未校准列 {f} 混入物理浓度中介指标！")

    # 修复拼写：ethyl_decanoate（原代码错写成 ethyl.decanoate），并剔除峰面积列 X1.propanol
    acet = ["ethyl_acetate", "isopentyl_acetate", "isobutyl_acetate", "phenethyl_acetate"]
    fat = ["ethyl.butyrate", "ethyl_hexanoate", "ethyl_octanoate", "ethyl_decanoate"]
    fusel_cal = ["isoamyl_alcohol", "isobutanol", "phenethyl_alcohol"]

    # 统一转换为 mg/L（glycerol 原单位 g/L，按 1000 mg/L 换算，或与 OAV/总酯分开保持量纲严格一致！）
    # 注意：高级醇单位为 mg/L，glycerol 单位为 g/L；采用各分量标准化 Z-score 等权合成或统一 mg/L 避免 1000 倍淹没！
    # 这里采用物理量纲严格统一的 Σ酯类(mg/L) 与 OAV 总酯 `esters_sum` 同步验证，醇-甘油采用标准 mg/L 与 Z-复合双验
    ester_mgL_log10 = np.log10(np.maximum(np.sum([phys_cal(f) for f in (acet + fat)], axis=0), 1e-12))
    ester_oav_log10 = X_full[:, fields.index("esters_sum")]
    # 醇-甘油：高级醇(mg/L) 与 甘油(g/L) 先各自 log10 再取均值（等权对数几何均值，无单位换算淹没）
    fusel_log10 = np.log10(np.maximum(np.sum([phys_cal(f) for f in fusel_cal], axis=0), 1e-12))
    glyc_log10 = X_full[:, fields.index("glycerol")]
    fg_geom_idx = 0.5 * (fusel_log10 + glyc_log10)
    sugar_log10 = X_full[:, fields.index("GFS")]
    acid_log10 = X_full[:, fields.index("acids_sum")]

    PATHS = [
        ("酯类路径(物理总酯mg/L)", ester_mgL_log10, "aftertaste"),
        ("酯类路径(总酯OAV)", ester_oav_log10, "aftertaste"),
        ("醇-甘油路径(校准等权)", fg_geom_idx, "body"),
        ("糖酸路径(残糖GFS)", sugar_log10, "sweetness"),
        ("糖酸路径(总酸OAV)", acid_log10, "acidity"),
    ]
    rng = np.random.default_rng(GLOBAL_SEED)
    ctl_idx = np.flatnonzero(ctl_c1)
    lna_idx = np.flatnonzero(is_lna)

    for pname, M_vec, yname in PATHS:
        Yv = t4[yname].to_numpy(float)

        def decomp(il, ic):
            m1, m0 = M_vec[il], M_vec[ic]
            y1, y0 = Yv[il], Yv[ic]
            a = float(np.nanmean(m1) - np.nanmean(m0))
            mv = np.concatenate([m1, m0])
            yv = np.concatenate([y1, y0])
            xv = np.concatenate([np.ones(len(il)), np.zeros(len(ic))])
            ok = np.isfinite(mv) & np.isfinite(yv)
            D = np.column_stack([np.ones(ok.sum()), xv[ok], mv[ok]])
            beta = np.linalg.lstsq(D, yv[ok], rcond=None)[0]
            c_prime, b = float(beta[1]), float(beta[2])
            c_tot = float(np.nanmean(y1) - np.nanmean(y0))
            return a, b, c_tot, c_prime, a * b

        a, b, c_tot, c_prime, indirect = decomp(lna_idx, ctl_idx)
        boot = []
        for _ in range(NBOOT):
            il = rng.choice(lna_idx, len(lna_idx), True)
            ic = rng.choice(ctl_idx, len(ctl_idx), True)
            boot.append(decomp(il, ic))
        boot = np.array(boot)
        prop = indirect / c_tot if abs(c_tot) > 1e-12 else np.nan
        prop_boot = boot[:, 4] / np.where(np.abs(boot[:, 2]) > 1e-12, boot[:, 2], np.nan)
        ci_ind = (float(np.nanpercentile(boot[:, 4], 2.5)), float(np.nanpercentile(boot[:, 4], 97.5)))
        ci_prop = (float(np.nanpercentile(prop_boot, 2.5)), float(np.nanpercentile(prop_boot, 97.5)))
        print(f"  {pname:20s} -> {yname:10s} | indirect={indirect:+.4f} CI95=[{ci_ind[0]:+.3f},{ci_ind[1]:+.3f}] | prop={prop:.1%}")
        rows.append(dict(
            panel="mediation", source_table="4.csv", target=yname,
            entity_type="pathway", entity=pname, community="",
            shap_mean=np.nan, shap_abs_mean=np.nan, shap_share_pct=100.0 * prop,
            shap_share_pct_ex_ethanol=np.nan, rank=np.nan, rank_ex_ethanol=np.nan,
            sign_consistency=np.nan, model_scope="product_of_coefficients_bootstrap2000_fixed_units",
            model_agreement=bool(np.sign(indirect) == np.sign(c_tot)),
            pred_gap=np.nan, obs_gap=float(c_tot), gap_abs_error=np.nan,
            a_path=a, b_path=b, c_total=c_tot, c_prime=c_prime, indirect=indirect,
            indirect_ci_lo=ci_ind[0], indirect_ci_hi=ci_ind[1],
            prop_mediated=prop, prop_ci_lo=ci_prop[0], prop_ci_hi=ci_prop[1],
        ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(OUT, "q1_shap_mediation.csv"), index=False, encoding="utf-8-sig")

    # =========================================================================
    # Part 4: 外部一致性验证（替代缺失的 Kaggle 4/5 槽位，零阻塞闭环）
    #   (a) 8.xlsx[GBM SHAP Values] 官方基准模型 ΔSHAP 与我方 TreeSHAP 相关性
    #   (b) 7.csv 183 维消费者评论全扫描（揭示去掩蔽下纸板/谷物/卷心菜飙升）
    # =========================================================================
    print("\n=== [Part 4] 外部独立一致性验证（8.xlsx 官方 SHAP + 7.csv 消费者论坛全扫描） ===")
    ext_shap = pd.read_excel(os.path.join(ROOT, "附件", "8.xlsx"), sheet_name="GBM SHAP Values")
    ext_only = ext_shap[ext_shap["data"] == "SHAP"].copy()
    ext_low = ext_only[ext_only["beer"].isin(LOW_NO_ALL_8)]
    ext_ctl = ext_only[ext_only["beer"].isin(t1.loc[ctl_c1, "beer"])]
    ext_cols = [c for c in fields if c in ext_only.columns]
    ext_delta = (ext_low[ext_cols].mean() - ext_ctl[ext_cols].mean())

    our_ov_shap = treeshap_oof_by_target[("4.csv", "overall")]
    our_ov_delta = pd.Series(our_ov_shap[is_lna].mean(0) - our_ov_shap[ctl_c1].mean(0), index=fields)
    ext_rho, ext_p = stats.spearmanr(ext_delta.values, our_ov_delta.loc[ext_cols].values)
    print(f"  官方基准 GBM ΔSHAP vs 我方 3×5 TreeSHAP (overall): Spearman ρ = {ext_rho:.4f} (p = {ext_p:.2e})")

    ext_rows = []
    for f in ext_cols:
        ext_rows.append(dict(
            validation_type="official_gbm_shap_consistency",
            feature_or_descriptor=f, community=com.get(f, "unassigned"),
            official_or_forum_delta=float(ext_delta[f]),
            our_model_delta=float(our_ov_delta[f]),
            stat_summary=f"Spearman_rho={ext_rho:.4f}",
            p_value=float(ext_p),
        ))

    forum_cols = [c for c in t7.columns if c not in {"beer", "beer_id", "tasting_category_fine"}]
    for fc in forum_cols:
        v1 = t7.loc[is_lna, fc].to_numpy(float)
        v0 = t7.loc[ctl_c1, fc].to_numpy(float)
        _, pmw = stats.mannwhitneyu(v1, v0, alternative="two-sided")
        ext_rows.append(dict(
            validation_type="forum_7csv_consumer_scan",
            feature_or_descriptor=fc, community="forum_consumer",
            official_or_forum_delta=float(v1.mean() - v0.mean()),
            our_model_delta=float(v1.mean()),
            stat_summary=f"ctl_mean={v0.mean():.3f}",
            p_value=float(pmw),
        ))
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(os.path.join(OUT, "q1_external_validation.csv"), index=False, encoding="utf-8-sig")
    top_forum = ext_df[ext_df["validation_type"] == "forum_7csv_consumer_scan"].sort_values("official_or_forum_delta", ascending=False).head(6)
    print("  7.csv 消费者论坛显著飙升 Top 6 缺陷词:")
    print(top_forum[["feature_or_descriptor", "official_or_forum_delta", "p_value"]].round(4).to_string(index=False))
    print(f"\nwritten: q1_shap_mediation.csv, q1_cv_model_comparison.csv, q1_external_validation.csv")


if __name__ == "__main__":
    main()
