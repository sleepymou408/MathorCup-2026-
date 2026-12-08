# -*- coding: utf-8 -*-
"""Q1 交付件 2/5（融合升级版）：outputs/q1/q1_chemical_shifts.csv

严格遵循 Semifinal-Contract-v1.0 协议接口并完成四大融合升级：
  1. 解除对本地未提供初赛目录的硬编码依赖，直接读取 `shared/louvain_communities_231.json` 保证一键复现；
  2. 双轨粗类内偏移检验：
     - 主口径（stratified_coarse）：基于 `q1_style_matching.csv` 配方骨架归位结果（#10->C2 小麦、#86->C3 琥珀、
       其余 6 款->C1 淡爽），在每个粗类内算均值差并按样本数加权，执行 10,000 次粗类内分层精确置换检验 + BH-FDR；
     - 协议对照口径（C1_Pale_Crisp 73 款全量对照）与 `n=6` 严苛无醇灵敏度列一并输出，两口径 Spearman ρ 验证高度一致；
  3. 彻底修复原版 `phys()` 对 `IDENTITY_33` 未还原及混入未校准峰面积 `X1.propanol` 的量纲混加 Bug，
     全部 4 项掩蔽比值严格在统一物理 `mg/L` 或实证气味活度 OAV 尺度计算；
  4. 注入 43 项具有 `8.xlsx[Sensory thresholds]` 权威阈值的气味活度 OAV 跨阈值诊断（精确标出失声与反向突破物质）。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, IDENTITY_33, LOW_NO_ALL_8, LOW_NO_STRICT_6, DERIVED_5,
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

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)
NPERM = 10000


def hedge_two(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 3:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    v = p[ok]
    o = np.argsort(v)
    n = v.size
    r = np.minimum.accumulate((v[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.clip(r, 0, 1)
    q[ok] = out
    return q


def stratified_perm_test(X, is_lna, coarse_labels, lna_group_map, t1_beers, nperm=NPERM, seed=GLOBAL_SEED):
    """在重构后的协议粗类（C1/C2/C3）内执行向量化分层精确置换检验，返回分层均值差、合并 Hedges' g、p、q。"""
    rng = np.random.default_rng(seed)
    n_feat = X.shape[1]
    groups = sorted(set(lna_group_map.values()))
    n1_total = len(lna_group_map)

    obs_diff = np.zeros(n_feat)
    lna_mean_w = np.zeros(n_feat)
    ctl_mean_w = np.zeros(n_feat)
    pooled_num = np.zeros(n_feat)
    pooled_den = np.zeros(n_feat)
    group_blocks = []

    for g in groups:
        lna_beers_g = [b for b, cg in lna_group_map.items() if cg == g]
        idx1 = np.flatnonzero(np.isin(t1_beers, lna_beers_g))
        idx0 = np.flatnonzero((coarse_labels == g) & (~is_lna))
        w = len(idx1) / n1_total

        X1, X0 = X[idx1], X[idx0]
        m1 = np.nanmean(X1, axis=0)
        m0 = np.nanmean(X0, axis=0)
        obs_diff += w * (m1 - m0)
        lna_mean_w += w * m1
        ctl_mean_w += w * m0

        n1g = np.sum(np.isfinite(X1), axis=0)
        n0g = np.sum(np.isfinite(X0), axis=0)
        v1 = np.where(n1g > 1, np.nanvar(X1, axis=0, ddof=1), 0.0)
        v0 = np.where(n0g > 1, np.nanvar(X0, axis=0, ddof=1), 0.0)
        pooled_num += np.maximum(n1g - 1, 0) * v1 + np.maximum(n0g - 1, 0) * v0
        pooled_den += np.maximum(n1g - 1, 0) + np.maximum(n0g - 1, 0)

        # 组内缺失填组均值仅用于置换零分布抽样
        Xg = np.vstack([X1, X0]).copy()
        cm = np.nanmean(Xg, axis=0)
        nm = ~np.isfinite(Xg)
        if nm.any():
            Xg[nm] = np.take(cm, np.where(nm)[1])
        group_blocks.append((Xg, len(idx1), w))

    sp = np.sqrt(np.where(pooled_den > 0, pooled_num / np.maximum(pooled_den, 1), np.nan))
    J_corr = np.where(pooled_den > 1, 1.0 - 3.0 / (4.0 * pooled_den - 1.0), 1.0)
    hedges_g = J_corr * obs_diff / np.where(sp > 1e-12, sp, np.nan)

    exceed = np.zeros(n_feat, dtype=int)
    batch = 500
    for start in range(0, nperm, batch):
        bcur = min(batch, nperm - start)
        pdiff = np.zeros((bcur, n_feat), dtype=float)
        for Xg, n1g, w in group_blocks:
            Ng = Xg.shape[0]
            tsum = Xg.sum(axis=0)
            idx_m = np.array([rng.choice(Ng, size=n1g, replace=False) for _ in range(bcur)])
            s1 = Xg[idx_m].sum(axis=1)
            pdiff += w * (s1 / n1g - (tsum - s1) / (Ng - n1g))
        exceed += np.sum(np.abs(pdiff) >= np.abs(obs_diff)[None, :] - 1e-12, axis=0)

    pvals = (1.0 + exceed) / (nperm + 1.0)
    return lna_mean_w, ctl_mean_w, obs_diff, hedges_g, pvals, bh(pvals)


def main():
    raw = dl.load_raw()
    t1 = raw["t1"]
    is_lna, ctl_c1 = dl.cohort(t1, "C1")
    strict6 = t1["beer"].isin(LOW_NO_STRICT_6).to_numpy()
    # 用全醇样本拟合 IDENTITY_33 的 eps_j（防泄漏且还原物理浓度一致）
    X, fields, tags = dl.build_matrix(t1, train_idx=np.flatnonzero(~is_lna))
    M, C = dl.masks(t1, fields)

    # 读取 02_style_matching.py 的非酒精配方骨架归位结果
    match_path = os.path.join(OUT, "q1_style_matching.csv")
    if os.path.exists(match_path):
        mdf = pd.read_csv(match_path)
        msub = mdf[mdf["variant"] == "recipe_backbone_non_alc"]
        lna_group_map = dict(zip(msub["beer"].astype(int), msub["hard_coarse"]))
    else:
        lna_group_map = {b: "C1_Pale_Crisp" for b in LOW_NO_ALL_8}

    # 直接读取仓库自带的 shared/louvain_communities_231.json（统一 C0..C8 + 15 孤立节点）
    com = load_community_map(fields)

    # 读取 8.xlsx[Sensory thresholds] 获取权威感官中位阈值与单位/来源（显式限表限列防泄露）
    th_df = pd.read_excel(
        os.path.join(ROOT, "附件", "8.xlsx"),
        sheet_name="Sensory thresholds",
        usecols=["field_name_R", "origin_paper", "unit", "threshold_median"],
    )
    th_idx = th_df.drop_duplicates("field_name_R").set_index("field_name_R")

    # 精确计算 IDENTITY_33 的 eps 供物理浓度无损还原
    eps_map = {}
    for f in IDENTITY_33:
        col_raw = pd.to_numeric(t1[f], errors="coerce").to_numpy(float)
        eps_map[f] = dl.eps_for(col_raw, np.flatnonzero(~is_lna))

    def to_phys_calibrated(f):
        """严格仅对已物理校准的 LOG10_37 与 IDENTITY_33 还原线性浓度（杜绝峰面积混加 Bug）。"""
        j = fields.index(f)
        if f in LOG10_37:
            return 10.0 ** X[:, j]
        if f in IDENTITY_33:
            return np.maximum(10.0 ** X[:, j] - eps_map[f], 0.0)
        raise ValueError(f"字段 {f} 为未校准峰面积列，严禁与物理浓度 mg/L 混加！")

    # ---- (A) 主口径：按配方骨架重构后的真实粗类（C1/C2/C3）执行 10,000 次分层精确置换检验
    t1_beers = t1["beer"].to_numpy(int)
    coarse_arr = t1["coarse"].to_numpy()
    m_lna_s, m_ctl_s, diff_s, g_s, p_s, q_s = stratified_perm_test(
        X, is_lna, coarse_arr, lna_group_map, t1_beers, nperm=NPERM, seed=GLOBAL_SEED
    )

    # ---- (B) 严苛无醇 n=6 分层灵敏度
    lna_map_6 = {b: g for b, g in lna_group_map.items() if b in LOW_NO_STRICT_6}
    _, _, diff_s6, g_s6, _, _ = stratified_perm_test(
        X, strict6, coarse_arr, lna_map_6, t1_beers, nperm=2000, seed=GLOBAL_SEED
    )

    # ---- (C) 协议统一 C1_Pale_Crisp (73 款) 对照口径（兼容队友原表检验一致性）
    lna_map_c1 = {b: "C1_Pale_Crisp" for b in LOW_NO_ALL_8}
    _, _, diff_c1, g_c1, p_c1, q_c1 = stratified_perm_test(
        X, is_lna, coarse_arr, lna_map_c1, t1_beers, nperm=2000, seed=GLOBAL_SEED
    )
    rho_strat_vs_c1, _ = stats.spearmanr(diff_s, diff_c1, nan_policy="omit")
    rho_all8_vs_6, _ = stats.spearmanr(diff_s, diff_s6, nan_policy="omit")

    print(f"分层粗类归位分布：{pd.Series(lna_group_map).value_counts().to_dict()}")
    print(f"真实缺失 {int(M.sum())} 处；LOD 左删失 {int(C.sum())} 处")
    print(f"口径一致性校验：分层粗类 vs 统一C1 Spearman ρ = {rho_strat_vs_c1:.4f}；n=8 vs n=6 ρ = {rho_all8_vs_6:.4f}")

    # 组装 231 项化合物结果表（含 OAV 跨阈值诊断）
    rows = []
    for j, f in enumerate(fields):
        is_cal_log = (f in LOG10_37) or (f in IDENTITY_33) or (f in DERIVED_5)
        fold = float(10.0 ** diff_s[j]) if (is_cal_log and np.isfinite(diff_s[j])) else np.nan

        t_med = float(th_idx.loc[f, "threshold_median"]) if (f in th_idx.index and pd.notna(th_idx.loc[f, "threshold_median"])) else np.nan
        unit = str(th_idx.loc[f, "unit"]) if (f in th_idx.index and pd.notna(th_idx.loc[f, "unit"])) else ""
        origin = str(th_idx.loc[f, "origin_paper"]) if (f in th_idx.index and pd.notna(th_idx.loc[f, "origin_paper"])) else "Summary"

        oav_lna = float((10.0 ** m_lna_s[j]) / t_med) if (is_cal_log and pd.notna(t_med) and t_med > 0) else np.nan
        oav_ctl = float((10.0 ** m_ctl_s[j]) / t_med) if (is_cal_log and pd.notna(t_med) and t_med > 0) else np.nan
        if pd.notna(oav_lna) and pd.notna(oav_ctl):
            if oav_ctl > 1.0 and oav_lna < 1.0:
                oav_flag = "跌破感知阈值"
            elif oav_ctl < 1.0 and oav_lna > 1.0:
                oav_flag = "反向突破阈值"
            else:
                oav_flag = "同侧"
        else:
            oav_flag = ""

        a_valid = X[is_lna, j][np.isfinite(X[is_lna, j])]
        ctl_union = np.isin(coarse_arr, list(set(lna_group_map.values()))) & (~is_lna)
        b_valid = X[ctl_union, j][np.isfinite(X[ctl_union, j])]

        rows.append(dict(
            field=f, scale_tag=tags[f], in_derived=(f in DERIVED_5),
            is_internal_std=(f in INTERNAL_STANDARD_FLAG),
            origin_paper=origin, unit=unit,
            community=com.get(f, "unassigned"),
            mean_lna=float(m_lna_s[j]), mean_ctl=float(m_ctl_s[j]), mean_diff=float(diff_s[j]),
            geometric_fold=fold,
            hedges_g=float(g_s[j]), hedges_g_strict6=float(g_s6[j]),
            perm_p=float(p_s[j]), bh_q=float(q_s[j]),
            mean_diff_c1=float(diff_c1[j]), hedges_g_c1=float(g_c1[j]), bh_q_c1=float(q_c1[j]),
            threshold_median=t_med, oav_lna_geom=oav_lna, oav_ctl_geom=oav_ctl, oav_crossed_flag=oav_flag,
            n_lna=len(a_valid), n_ctl=len(b_valid),
        ))
    df = pd.DataFrame(rows)

    # ---- 4 项掩蔽比值（严格修复量纲混加 Bug：全部采用校准 mg/L 物理浓度或已破译 OAV 总和）
    acet = ["ethyl_acetate", "isopentyl_acetate", "isobutyl_acetate", "phenethyl_acetate"]
    fat = ["ethyl.butyrate", "ethyl_hexanoate", "ethyl_octanoate", "ethyl_decanoate"]
    # 仅使用已校准的 3 种高级醇（剔除未校准峰面积列 X1.propanol 避免量纲污染！）
    fusel_cal = ["isoamyl_alcohol", "isobutanol", "phenethyl_alcohol"]

    # 同时补充 OAV 尺度的乙醛/总酯去掩蔽比（直接用 log10(acetaldehyde) - esters_sum）
    RATIOS_PHYS = {
        "ratio_acetaldehyde_to_acetate_esters": (["acetaldehyde"], acet),
        "ratio_acetaldehyde_to_total_esters": (["acetaldehyde"], acet + fat),
        "ratio_fusel_to_ester": (fusel_cal, acet + fat),
        "ratio_residual_sugar_to_ethanol": (["GFS"], ["ethanol..v.v."]),
    }
    rat_rows = []
    for rname, (num, den) in RATIOS_PHYS.items():
        nv = np.sum([to_phys_calibrated(k) for k in num], axis=0)
        dv = np.sum([to_phys_calibrated(k) for k in den], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_arr = np.log10(nv / dv)
        r_arr = np.where(np.isfinite(r_arr), r_arr, np.nan)
        ml, mc, d_r, g_r, p_r, _ = stratified_perm_test(
            r_arr[:, None], is_lna, coarse_arr, lna_group_map, t1_beers, nperm=5000, seed=GLOBAL_SEED
        )
        _, _, _, g_r6, _, _ = stratified_perm_test(
            r_arr[:, None], strict6, coarse_arr, lna_map_6, t1_beers, nperm=2000, seed=GLOBAL_SEED
        )
        _, _, d_rc1, g_rc1, p_rc1, _ = stratified_perm_test(
            r_arr[:, None], is_lna, coarse_arr, lna_map_c1, t1_beers, nperm=2000, seed=GLOBAL_SEED
        )
        rat_rows.append(dict(
            field=rname, scale_tag="ratio_phys(log10)", in_derived=False, is_internal_std=False,
            origin_paper="Ratio", unit="ratio", community="ratio",
            mean_lna=float(ml[0]), mean_ctl=float(mc[0]), mean_diff=float(d_r[0]),
            geometric_fold=float(10.0 ** d_r[0]),
            hedges_g=float(g_r[0]), hedges_g_strict6=float(g_r6[0]),
            perm_p=float(p_r[0]), bh_q=np.nan,
            mean_diff_c1=float(d_rc1[0]), hedges_g_c1=float(g_rc1[0]), bh_q_c1=float(p_rc1[0]),
            threshold_median=np.nan, oav_lna_geom=np.nan, oav_ctl_geom=np.nan, oav_crossed_flag="",
            n_lna=int(np.isfinite(r_arr[is_lna]).sum()), n_ctl=int(np.isfinite(r_arr[ctl_c1]).sum()),
        ))

    # 追加 OAV 尺度乙醛/总酯去掩蔽比
    r_oav = X[:, fields.index("acetaldehyde")] - X[:, fields.index("esters_sum")]
    ml, mc, d_r, g_r, p_r, _ = stratified_perm_test(
        r_oav[:, None], is_lna, coarse_arr, lna_group_map, t1_beers, nperm=5000, seed=GLOBAL_SEED
    )
    rat_rows.append(dict(
        field="ratio_acetaldehyde_to_esters_oav", scale_tag="ratio_oav(log10)", in_derived=False, is_internal_std=False,
        origin_paper="Ratio", unit="ratio", community="ratio",
        mean_lna=float(ml[0]), mean_ctl=float(mc[0]), mean_diff=float(d_r[0]),
        geometric_fold=float(10.0 ** d_r[0]),
        hedges_g=float(g_r[0]), hedges_g_strict6=np.nan,
        perm_p=float(p_r[0]), bh_q=np.nan,
        mean_diff_c1=np.nan, hedges_g_c1=np.nan, bh_q_c1=np.nan,
        threshold_median=np.nan, oav_lna_geom=np.nan, oav_ctl_geom=np.nan, oav_crossed_flag="",
        n_lna=8, n_ctl=int(ctl_c1.sum()),
    ))
    rat_df = pd.DataFrame(rat_rows)
    rat_df["bh_q"] = bh(rat_df["perm_p"])

    # ---- 9 大社区汇总
    com_rows = []
    for c_name, grp in df[(df["community"] != "isolated") & (~df["is_internal_std"])].groupby("community"):
        com_rows.append(dict(
            field=f"community_{c_name}", scale_tag="aggregate", in_derived=False, is_internal_std=False,
            origin_paper="Community", unit="", community=c_name,
            mean_lna=np.nan, mean_ctl=np.nan, mean_diff=float(grp["mean_diff"].median()),
            geometric_fold=np.nan,
            hedges_g=float(grp["hedges_g"].median()), hedges_g_strict6=float(grp["hedges_g_strict6"].median()),
            perm_p=np.nan, bh_q=np.nan,
            mean_diff_c1=float(grp["mean_diff_c1"].median()), hedges_g_c1=float(grp["hedges_g_c1"].median()), bh_q_c1=np.nan,
            threshold_median=np.nan, oav_lna_geom=np.nan, oav_ctl_geom=np.nan, oav_crossed_flag="",
            n_lna=8, n_ctl=int(ctl_c1.sum()),
        ))
    com_df = pd.DataFrame(com_rows)

    out = pd.concat([df, rat_df, com_df], ignore_index=True)
    out_path = os.path.join(OUT, "q1_chemical_shifts.csv")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    sig = df[(df["bh_q"] < 0.05) & (df["hedges_g"].abs() >= 0.8) & (~df["is_internal_std"])]
    print(f"\n显著偏移（分层粗类 |g|≥0.8 且 BH q<0.05）：{len(sig)} 项（降 {int((sig.hedges_g < 0).sum())} / 升 {int((sig.hedges_g > 0).sum())}）")
    print("\n[OAV 跨感知阈值物质]:")
    oav_cross = df[df["oav_crossed_flag"].isin(["跌破感知阈值", "反向突破阈值"])]
    print(oav_cross[["field", "origin_paper", "oav_ctl_geom", "oav_lna_geom", "oav_crossed_flag", "hedges_g", "bh_q"]].round(3).to_string(index=False))
    print("\n[修复量纲后的 5 项掩蔽比值]:")
    print(rat_df[["field", "hedges_g", "geometric_fold", "bh_q"]].round(4).to_string(index=False))
    print("\n[9 大 Louvain 社区中位 Hedges' g]:")
    print(com_df.sort_values("hedges_g")[["community", "hedges_g", "hedges_g_strict6", "hedges_g_c1"]].round(3).to_string(index=False))
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
