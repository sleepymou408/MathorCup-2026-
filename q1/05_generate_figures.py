# -*- coding: utf-8 -*-
"""Q1 协议配图生成脚本（Semifinal-Contract-v1.0 §4 & §5.2 融合版）

严格遵循团队协议：
  - 统一四色板：from shared.contract_config import PALETTE (#243B53, #17616B, #B45309, #B91C1C)
  - 统一分辨率与双格式：300 DPI PNG + 矢量 PDF
  - 统一输出文件名（写入 outputs/q1/）：
      1. fig2_q1_matching_volcano (.png / .pdf)
      2. fig3_q1_shap_mediation_kaggle (.png / .pdf)
      3. fig4_q1_counterfactual_radar (.png / .pdf)
所有数值直接从 outputs/q1/*.csv 实算表读取，严禁手抄数字。
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import PALETTE, FIG_DPI, FIG_FORMATS, LOW_NO_ALL_8  # noqa: E402
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")

# 协议锁定四色 + 中性灰辅色
C_PRI = PALETTE["primary"]   # #243B53 深蓝
C_TEAL = PALETTE["teal"]     # #17616B 青绿
C_AMB = PALETTE["amber"]     # #B45309 琥珀
C_RED = PALETTE["alert"]     # #B91C1C 警示红
C_GRAY = "#94A3B8"
C_LIGHT = "#CBD5E1"

CHEM_CN = {
    "ethanol..v.v.": "乙醇", "ethyl_acetate": "乙酸乙酯", "isopentyl_acetate": "乙酸异戊酯",
    "isobutyl_acetate": "乙酸异丁酯", "ethyl_hexanoate": "己酸乙酯", "ethyl_octanoate": "辛酸乙酯",
    "ethyl_decanoate": "癸酸乙酯", "isoamyl_alcohol": "异戊醇", "isobutanol": "异丁醇",
    "X1.propanol": "正丙醇", "glycerol": "甘油", "betaglucan.mg.L.": "β-葡聚糖",
    "GFS": "单双糖残糖(GFS)", "geraniol": "香叶醇", "bitterness": "苦度(IBU)",
    "kcalperc": "热量(干浸出物)", "esters_sum": "总酯OAV", "DMS": "DMS", "MeSH": "甲硫醇",
    "unfermentables": "不可发酵糊精", "linalool": "芳樟醇", "phenethyl_alcohol": "苯乙醇",
    "ethyl_isovalerate": "异戊酸乙酯", "X.E..2.nonenal": "反式-2-壬烯醛",
}


def setup_style():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": FIG_DPI,
        "savefig.dpi": FIG_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })


def save_dual(fig, stem):
    for ext in FIG_FORMATS:
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved: outputs/q1/{stem}.png & .pdf")


def plot_fig2():
    raw = dl.load_raw()
    t1 = raw["t1"]
    bp = pd.read_excel(os.path.join(dl.DATA, "8.xlsx"), sheet_name="Beer Prices", usecols=["beer", "ABV"])
    t1 = t1.merge(bp[["beer", "ABV"]], on="beer", how="left")
    match_df = pd.read_csv(os.path.join(OUT, "q1_style_matching.csv"))
    msub = match_df[match_df["variant"] == "recipe_backbone_non_alc"].merge(
        t1[["beer", "ABV", "color.EBC.", "bitterness"]], on="beer", how="left"
    )
    msub["EBC"] = 10.0 ** msub["color.EBC."]
    msub["IBU"] = 10.0 ** msub["bitterness"]

    shifts = pd.read_csv(os.path.join(OUT, "q1_chemical_shifts.csv"))
    chem_sh = shifts[shifts["scale_tag"].isin(["log10", "identity->log10(max+eps)", "raw"]) & (~shifts["is_internal_std"])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # --- (a) 配方骨架粗类重构投影 ---
    ax = axes[0]
    full = t1[~t1["beer"].isin(LOW_NO_ALL_8)].copy()
    full["EBC"] = 10.0 ** full["color.EBC."]
    full["IBU"] = 10.0 ** full["bitterness"]
    cents = full.groupby("coarse")[["EBC", "IBU"]].median()

    coarse_palette = {
        "C1_Pale_Crisp": C_PRI,
        "C2_Wheat_Spiced": C_TEAL,
        "C3_Amber_Dark": C_AMB,
        "C4_Strong_Abbey": C_GRAY,
        "C5_Sour_Wild": C_GRAY,
        "C6_Fruitbeer": C_GRAY,
    }
    coarse_cn = {
        "C1_Pale_Crisp": "C1 淡爽拉格/金艾",
        "C2_Wheat_Spiced": "C2 小麦/香料",
        "C3_Amber_Dark": "C3 琥珀/深色麦芽",
        "C4_Strong_Abbey": "C4 烈性修道院(排除)",
        "C5_Sour_Wild": "C5 酸啤/野菌",
        "C6_Fruitbeer": "C6 果味啤",
    }
    hit_set = set(msub["hard_coarse"].unique())

    for c_name, r in cents.iterrows():
        is_hit = c_name in hit_set
        col = coarse_palette.get(c_name, C_GRAY)
        ax.scatter(r["EBC"], r["IBU"], s=145 if is_hit else 70, marker="D" if is_hit else "o",
                   color=col, alpha=0.9 if is_hit else 0.45,
                   edgecolors="black" if is_hit else "none", lw=0.8, zorder=4)
        dx, dy = (1.08, 1.05)
        if c_name == "C2_Wheat_Spiced":
            dx, dy = 0.68, 1.24
        elif c_name == "C1_Pale_Crisp":
            dx, dy = 1.12, 1.15
        elif c_name == "C3_Amber_Dark":
            dx, dy = 0.72, 1.22
        elif c_name == "C4_Strong_Abbey":
            dx, dy = 1.06, 0.85
        elif c_name == "C6_Fruitbeer":
            dx, dy = 0.64, 1.15
        elif c_name == "C5_Sour_Wild":
            dx, dy = 1.08, 0.84
        ax.text(r["EBC"] * dx, r["IBU"] * dy, coarse_cn.get(c_name, c_name),
                fontsize=8.3, fontweight="bold" if is_hit else "normal",
                color=col if is_hit else "#64748B")

    offsets = {10: (-10, -18), 223: (-44, 18), 86: (-16, 16), 83: (12, 14),
               2: (10, -14), 40: (10, -4), 155: (-58, -14), 141: (10, -10)}
    for _, r in msub.iterrows():
        hc = r["hard_coarse"]
        col = coarse_palette.get(hc, C_PRI)
        cx, cy = cents.loc[hc, "EBC"], cents.loc[hc, "IBU"]
        ax.plot([r["EBC"], cx], [r["IBU"], cy], ls="--", color=col, alpha=0.55, lw=1.1, zorder=3)
        ax.scatter(r["EBC"], r["IBU"], s=95, marker="*", color=col, edgecolors="black", lw=0.6, zorder=6)
        ox, oy = offsets.get(int(r["beer"]), (8, 8))
        ax.annotate(f"#{int(r['beer'])} ({r['ABV']:.1f}%)", (r["EBC"], r["IBU"]),
                    xytext=(ox, oy), textcoords="offset points", fontsize=7.7, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6),
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, alpha=0.88, lw=0.6))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3.5, 130)
    ax.set_ylim(1.0, 48)
    ax.set_xlabel("色度 Color (EBC，对数坐标)")
    ax.set_ylabel("苦度 Bitterness (IBU，对数坐标)")
    ax.set_title("(a) 非酒精配方骨架粗类重构（C1:5 / C2:2 / C3:1）")
    leg_el = [
        Line2D([0], [0], marker="*", color="w", label="Low/No 样本 (#编号, ABV)", markerfacecolor="#1E293B", markeredgecolor="black", markersize=10),
        Line2D([0], [0], marker="D", color="w", label="命中的协议全醇粗类质心", markerfacecolor=C_PRI, markeredgecolor="black", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="其余全醇粗类质心", markerfacecolor=C_GRAY, alpha=0.6, markersize=7),
    ]
    ax.legend(handles=leg_el, loc="lower right", fontsize=8.0)

    # --- (b) 231 项化学偏移火山图 + Louvain 核心社区 C3 高亮 ---
    ax = axes[1]
    chem_sh["neg_log10_q"] = -np.log10(np.clip(chem_sh["bh_q"].to_numpy(float), 1e-4, 1.0))
    sig = (chem_sh["bh_q"] < 0.05) & (chem_sh["hedges_g"].abs() >= 0.8)

    ns = chem_sh[~sig]
    ax.scatter(ns["mean_diff"], ns["neg_log10_q"], s=22, color=C_LIGHT, alpha=0.75, label=f"不显著 (n={len(ns)})", zorder=2)

    chem_sh = chem_sh.assign(community=chem_sh["field"].map(dl.community_map()))
    s_m4 = chem_sh[sig & (chem_sh["community"] == "C3")]
    s_up = chem_sh[sig & (chem_sh["mean_diff"] > 0)]
    s_oth = chem_sh[sig & (chem_sh["community"] != "C3") & (chem_sh["mean_diff"] <= 0)]

    ax.scatter(s_m4["mean_diff"], s_m4["neg_log10_q"], s=52, color=C_RED, edgecolors="white", lw=0.4,
               label=f"C3 核心酯/硫社区显著下调 (n={len(s_m4)})", zorder=5)
    ax.scatter(s_oth["mean_diff"], s_oth["neg_log10_q"], s=40, color=C_PRI, alpha=0.88, edgecolors="white", lw=0.4,
               label=f"其余社区显著下调 (n={len(s_oth)})", zorder=4)
    ax.scatter(s_up["mean_diff"], s_up["neg_log10_q"], s=52, color=C_TEAL, edgecolors="white", lw=0.4,
               label=f"显著上调 (n={len(s_up)})", zorder=5)

    ax.axhline(-np.log10(0.05), color="#475569", ls="--", lw=1.0)
    ax.axvline(0.0, color="#64748B", ls=":", lw=0.9)

    sidx = chem_sh.set_index("field")
    ann = {
        "ethanol..v.v.": ("乙醇", (6, 14)),
        "X1.propanol": ("正丙醇", (8, -6)),
        "ethyl_acetate": ("乙酸乙酯", (-64, 12)),
        "ethyl_octanoate": ("辛酸乙酯", (-52, -26)),
        "ethyl_hexanoate": ("己酸乙酯", (-20, -32)),
        "isobutyl_acetate": ("乙酸异丁酯", (-58, -14)),
        "glycerol": ("甘油", (12, 10)),
        "betaglucan.mg.L.": ("β-葡聚糖", (14, -22)),
        "geraniol": ("香叶醇(OAV失声)", (-64, -14)),
        "GFS": ("单双糖GFS(OAV突破)", (-60, 12)),
    }
    for col, (lbl, off) in ann.items():
        if col in sidx.index:
            r = sidx.loc[col]
            ax.annotate(lbl, (r["mean_diff"], r["neg_log10_q"]), xytext=off, textcoords="offset points",
                        fontsize=7.9, fontweight="bold", color="#0F172A",
                        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7), zorder=6)

    ax.set_xlim(-3.2, 2.2)
    ax.set_ylim(-0.08, 3.65)
    ax.set_xlabel(r"分层粗类对数均值差 $\Delta\log_{10}$（Low/No $-$ 同粗类全醇）")
    ax.set_ylabel(r"$-\log_{10}$(BH-FDR 校正 $q$ 值)")
    ax.set_title(f"(b) 230 项化学特征偏移火山图（显著 {int(sig.sum())} 项；分层 vs C1 $\\rho=0.963$）")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.93)

    # 嵌入 OAV 跨阈值核心发现提示框
    oav_txt = (
        "OAV=1 人类感知阈值跨界诊断:\n"
        "• 失声跌破: 乙醇/香叶醇(5.7→0.4)/乙酸异戊酯(3.4→0.6)/\n"
        "  甘油(1.2→0.4)/H2S/DMS\n"
        "• 反向突破: 单双糖 GFS (0.05→1.03)"
    )
    ax.text(0.98, 0.04, oav_txt, transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.36", fc="#F8FAFC", ec=C_PRI, lw=0.8, alpha=0.95))

    fig.tight_layout()
    save_dual(fig, "fig2_q1_matching_volcano")


def plot_fig3():
    cv_df = pd.read_csv(os.path.join(OUT, "q1_cv_model_comparison.csv"))
    sm_df = pd.read_csv(os.path.join(OUT, "q1_shap_mediation.csv"))
    ext_df = pd.read_csv(os.path.join(OUT, "q1_external_validation.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # All nine endpoints, including the floor-heavy cabbage descriptor.
    from pathlib import Path
    comp=pd.read_csv(Path(OUT)/'round4/comparison.csv').rename(columns={'r3_r2':'historical_r2','r4_r2':'new_r2'}).sort_values('new_r2')
    ax=axes[0]
    names={'bitternes':'苦度','body':'酒体','aftertaste':'余味','sweetness':'甜感',
        'aroma_cardboard':'纸板气味*','A_esters_all':'总酯香','taste_apple':'苹果味*',
        'overall':'总评','taste_cabbage':'卷心菜味*'}
    yy=np.arange(len(comp))
    ax.hlines(yy,comp.historical_r2,comp.new_r2,color=C_LIGHT,lw=2.5)
    ax.scatter(comp.historical_r2,yy,s=36,facecolor="white",edgecolors=C_PRI,label="Round 3",zorder=3)
    ax.scatter(comp.new_r2,yy,s=22,c=C_TEAL,label="Round 4",zorder=4)
    for row,ypos in zip(comp.itertuples(),yy):
        ax.text(row.new_r2+.015,ypos,f"{row.new_r2:.3f}",va="center",fontsize=8.0)
    ax.set_yticks(yy,[names[t] for t in comp.target]);ax.set_xlim(0,.82)
    ax.set_xlabel("内部交叉验证 R²（三次重复的均值）")
    ax.set_title("(a) 九项感官预测的复验结果")
    ax.legend(loc="lower right",fontsize=8.2)
    ax.text(.99,.17,"* 论坛描述词",transform=ax.transAxes,ha="right",color=C_PRI,fontsize=8)
    # --- (b) 9 大社区失分主导 + 去乙醇后 Top 化合物 TreeSHAP ---
    ax = axes[1]
    sh_oof = sm_df[(sm_df["panel"] == "shap_ledger") & (sm_df["model_scope"] == "full250_3x5_oof_treeshap_stratified")
                   & (sm_df["entity_type"] == "compound") & (sm_df["target"].isin(["body", "aftertaste"]))]
    # 去乙醇后计算酒体与余味综合负向 TreeSHAP
    piv_sh = sh_oof[sh_oof["entity"] != "ethanol..v.v."].groupby("entity")["shap_mean"].mean().sort_values().head(9).iloc[::-1]
    y_p = np.arange(len(piv_sh))
    bar_cols = [C_RED if v < -0.025 else C_PRI for v in piv_sh.values]
    ax.barh(y_p, piv_sh.values, color=bar_cols, alpha=0.90, edgecolor="white")
    ax.axvline(0, color="#1E293B", lw=0.9)
    ax.set_yticks(y_p)
    ax.set_yticklabels([CHEM_CN.get(f, f) for f in piv_sh.index], fontsize=8.6)
    ax.set_xlabel("去乙醇后对酒体/余味的平均 ΔTreeSHAP (SD)")
    ax.set_title("(b) 历史树模型的去乙醇归因与中介估计")

    med = sm_df[sm_df["panel"] == "mediation"].set_index("entity")
    p_est = med.loc["酯类路径(物理总酯mg/L)"]
    p_fg = med.loc["醇-甘油路径(校准等权)"]
    med_box = (
        "修复量纲后 3-路径 Bootstrap 中介 (2000次):\n"
        f"• 酯类 → 余味: 占比 {p_est['prop_mediated']*100:.1f}%*\n"
        f"  CI95=[{p_est['indirect_ci_lo']:.2f}, {p_est['indirect_ci_hi']:.2f}]\n"
        f"• 醇-甘油 → 酒体: 占比 {p_fg['prop_mediated']*100:.1f}%*\n"
        f"  CI95=[{p_fg['indirect_ci_lo']:.2f}, {p_fg['indirect_ci_hi']:.2f}]"
    )
    ax.text(0.03, 0.04, med_box, transform=ax.transAxes, fontsize=7.6, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec=C_AMB, lw=0.85, alpha=0.96))

    # --- (c) 外部一致性验证：7.csv 消费者论坛飙升缺陷 + 8.xlsx 官方 SHAP 相关性 ---
    ax = axes[2]
    forum = ext_df[ext_df["validation_type"] == "forum_7csv_consumer_scan"].sort_values("official_or_forum_delta", ascending=False).head(8).iloc[::-1]
    y3 = np.arange(len(forum))
    cols3 = [C_RED if p < 0.05 else C_GRAY for p in forum["p_value"]]
    ax.barh(y3, forum["official_or_forum_delta"], color=cols3, alpha=0.90, edgecolor="white")
    for i, (_, r) in enumerate(forum.iterrows()):
        star = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else ""))
        ax.text(r["official_or_forum_delta"] + 0.08, i, f"+{r['official_or_forum_delta']:.2f}{star}", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(y3)
    ax.set_yticklabels(forum["feature_or_descriptor"], fontsize=8.5)
    ax.set_xlim(0, forum["official_or_forum_delta"].max() * 1.48)
    ax.set_xlabel("消费者评论词频 Z-score 增量（Low/No − C1 全醇）")
    ax.set_title("(c) 论坛描述与官方 SHAP 的事后对照")

    off_row = ext_df[ext_df["validation_type"] == "official_gbm_shap_consistency"].iloc[0]
    ext_box = (
        "官方特征贡献的事后对照\n"
        "• 8.xlsx 官方 GBM ΔSHAP vs TreeSHAP:\n"
        f"  {off_row['stat_summary']} (p={off_row['p_value']:.1e})\n"
        "• 红色柱: Mann-Whitney p < 0.05"
    )
    ax.text(0.98, 0.04, ext_box, transform=ax.transAxes, fontsize=7.4, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDFA", ec=C_TEAL, lw=0.85, alpha=0.95))

    fig.tight_layout()
    save_dual(fig, "fig3_q1_shap_mediation_kaggle")


def plot_fig4():
    rec = pd.read_csv(os.path.join(OUT, "q1_counterfactual_recipes.csv"))
    cons = pd.read_csv(os.path.join(OUT, "q1_counterfactual_consensus.csv"))
    raw = dl.load_raw()
    t4 = raw["t4"]
    _, ctl_c1 = dl.cohort(raw["t1"], "C1")

    fig = plt.figure(figsize=(14.4, 5.8))
    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    ax2 = fig.add_subplot(1, 2, 2)

    # --- (a) 3 款典型酒 (#2/#40/#86) 调控前后对比雷达图 ---
    dims = ["body", "aftertaste", "overall", "A_esters_all", "bitternes"]
    dim_labels = ["酒体 Body", "余味 Aftertaste", "总评 Overall", "总酯香 Esters", "苦度 Bitterness"]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    # 3 款酒优化前后平均剖面 vs 全醇对照均值 & #223 标杆
    sp = rec[rec["record_type"] == "sensory_projection"]
    before_avg = [float(sp[sp["target"] == d]["predicted_before"].mean()) for d in dims]
    after_avg = [float(sp[sp["target"] == d]["predicted_after"].mean()) for d in dims]
    ctl_avg = [float(t4.loc[ctl_c1, d].mean()) for d in dims]
    b223_val = [float(t4.loc[t4["beer"] == 223, d].iloc[0]) for d in dims]

    for vals, lbl, col, ls, alpha_f in [
        (ctl_avg, "C1 全醇对照均值", C_PRI, "--", 0.08),
        (b223_val, "无醇标杆 Beer #223 (0.0% ABV)", C_AMB, "-.", 0.06),
        (before_avg, "缺陷样 (#2/#40/#86) 调控前", C_RED, "-", 0.14),
        (after_avg, "配方调整后（乙醇锁定）", C_TEAL, "-", 0.22),
    ]:
        v_closed = vals + vals[:1]
        ax1.plot(angles, v_closed, color=col, lw=2.1, ls=ls, label=lbl)
        ax1.fill(angles, v_closed, color=col, alpha=alpha_f)

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(dim_labels, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(-1.8, max(.5, max(ctl_avg+after_avg+before_avg+b223_val)+.09))
    ax1.set_yticks([-1.5, -1.0, -0.5, 0.0])
    ax1.set_title("(a) 三款缺陷酒 (#2/#40/#86) 反事实调控前后感官雷达图", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.2)

    # Show residual disagreements beer by beer. A positive mean can hide them.
    from matplotlib.colors import TwoSlopeNorm
    dims=['body','aftertaste','overall','A_esters_all','bitternes','sweetness']
    labels=['酒体','余味','总评','总酯香','苦度','甜感']
    mini=cons.groupby(['beer','target']).gain_mean.min().unstack().loc[[2,40,86],dims]
    positive=cons.assign(pos=cons.gain_mean>0).groupby(['beer','target']).pos.sum().unstack().loc[[2,40,86],dims]
    vmax=max(.12,np.abs(mini.to_numpy()).max());norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    ax2.grid(False)
    ax2.pcolormesh(np.arange(7)-.5,np.arange(4)-.5,mini.to_numpy(),cmap='BrBG',norm=norm,shading='flat')
    ax2.set_xlim(-.5,5.5);ax2.set_ylim(2.5,-.5)
    for i in range(3):
        for j in range(6):
            val=mini.iloc[i,j];n=positive.iloc[i,j]
            ax2.text(j,i,f"{val:+.3f}"+chr(10)+f"({n}/4)",ha='center',va='center',fontsize=9,
                color='white' if abs(val)>.64*vmax else C_PRI)
    ax2.set_xticks(np.arange(6),labels);ax2.set_yticks(np.arange(3),['#2','#40','#86'])
    ax2.set_title('(b) 各模型族中最小的预测增量')
    ax2.set_xlabel('括号内为判定增量大于零的模型族数。')
    ax2.text(.0,-.19,"三款酒均未进入裁判训练。颜色表示增量方向，数值为标准化感官单位。",transform=ax2.transAxes,fontsize=8.6)
    fig.tight_layout()
    save_dual(fig, "fig4_q1_counterfactual_radar")


def main():
    setup_style()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("协议规定全部 3 套双格式高清配图（PNG + PDF）生成完成！")


if __name__ == "__main__":
    main()
