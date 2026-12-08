# -*- coding: utf-8 -*-
"""图 4｜Q1 社区层 SHAP 失分账本、物理校准五路径中介与折外预测检验

一图一结论
    C3（酯/硫社区）主导核心感官失分（3×5 折外 TreeSHAP 与 C1 闭式 Shapley 一致指向）；
    修复单位混加与癸酸乙酯漏项后，「酯类(mg/L)→aftertaste（63.3%）」「酯类(OAV)→aftertaste（35.5%）」
    与「醇-甘油→body（59.7%）」三条核心路径的 95% Bootstrap CI 均严格不含 0。

面板
    a  社区 × 4 核心维度的闭式 Shapley 占比热力图（C1_Pale_Crisp_linear_shapley 单一口径）
    b  修复物理量纲后的 5 条机理路径中介比例与 95% Bootstrap CI（实心 = 间接效应 CI 不含 0）
    c  3×5 折同口径 5 模型 CV R² 对比（Ridge / PLS / LGBM / XGB / Round4），直视 Round 4 预测增益
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import AMBER, INK, MIST, NAVY, PURPLE, RED, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_shap_mediation.csv")
led = d[(d["panel"] == "shap_ledger") & (d["model_scope"] == "C1_Pale_Crisp_linear_shapley")]
med = d[d["panel"] == "mediation"].reset_index(drop=True)
cv = load("q1/q1_cv_model_comparison.csv")

TARGETS = ["body", "aftertaste", "overall", "A_esters_all"]
T_LAB = ["body", "aftertaste", "overall", "A_esters"]

comm = led[led["entity_type"] == "community"]
M = (comm.pivot_table(index="community", columns="target",
                      values="shap_share_pct", aggfunc="first")[TARGETS]).fillna(0.0)
M = M.sort_values("body", ascending=False)
ROWS = ["M4 (C3)" if r == "M4" else r for r in M.index]
MV = M.to_numpy(float)

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 10.4)
gs = gspec(fig, 2, 2, left=1.80, right=0.35, top=0.75, bottom=1.85,
           wspace=3.35, hspace=1.65, width_ratios=[1.08, 1.15],
           height_ratios=[1.04, 0.96])
axa = fig.add_subplot(gs[:, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 1])

# ----------------------------------------------------------------- (a) 社区占比热力图
charts.heatmap(
    axa, MV, row_labels=ROWS, col_labels=T_LAB,
    cmap=style.CMAP_SEQ, vmin=0.0, vmax=float(MV.max()), fmt="{:.1f}",
    annot_fs=7.4, annot_thresh=0.0, cbar=False,
    xlabel="4 个核心感官维度（格内 = 社区闭式 SHAP 占比 %）",
    ylabel="社区（封板 M1–M9；M4 = 契约 C3）",
)
axa.tick_params(axis="x", labelsize=8.3)
axa.tick_params(axis="y", labelsize=8.3)
charts.panel_tag(axa, "a", dx=-0.055, dy=1.028)

# ----------------------------------------------------------------- (b) 修复后 5 路径中介比例
PM = med["prop_mediated"].to_numpy(float) * 100
LO = med["prop_ci_lo"].to_numpy(float) * 100
HI = med["prop_ci_hi"].to_numpy(float) * 100
IND_LO = med["indirect_ci_lo"].to_numpy(float)
IND_HI = med["indirect_ci_hi"].to_numpy(float)
NAME_MAP = {
    "酯类路径(物理总酯mg/L)": "总酯(mg/L) → aftertaste",
    "酯类路径(总酯OAV)": "总酯(OAV) → aftertaste",
    "醇-甘油路径(校准等权)": "醇-甘油 → body",
    "糖酸路径(残糖GFS)": "残糖 GFS → sweetness",
    "糖酸路径(总酸OAV)": "总酸(OAV) → acidity",
}
NAME = [NAME_MAP.get(e, e) for e in med["entity"].tolist()]
sig = (IND_LO > 0) | (IND_HI < 0)

for i in range(len(PM)):
    c = NAVY if sig[i] else SLATE
    axb.plot([LO[i], HI[i]], [i, i], color=c, lw=1.2, zorder=2,
             solid_capstyle="round")
    axb.scatter([PM[i]], [i], s=30, facecolor=c if sig[i] else "white",
                edgecolor=c, lw=1.0, zorder=3)
    axb.text(HI[i] + 4, i, f"{PM[i]:.1f}%", fontsize=7.0, color=INK,
             ha="left", va="center")

axb.axvline(0, color=INK, lw=0.8, zorder=1)
axb.axvline(100, color=MIST, lw=0.9, ls=(0, (3, 2)), zorder=1)
axb.text(102, len(PM) - 0.58, "100%", fontsize=7.0, color=SLATE, ha="left", va="center")
axb.set_yticks(range(len(PM)), NAME)
axb.invert_yaxis()
axb.set_ylim(len(PM) - 0.42, -0.58)
axb.set_xlim(-55, 200)
axb.set_xticks([-50, 0, 50, 100, 150])
axb.set_xlabel("中介比例（%，含 95% Bootstrap CI）")
axb.tick_params(axis="y", length=0, labelsize=7.5)
charts.y_grid(axb, axis="x")
charts.panel_tag(axb, "b", dx=-0.38, dy=1.045)

# ----------------------------------------------------------------- (c) 3×5 折 5 模型 CV R² 对比（含 Round 4）
CV_T = ["bitternes", "body", "aftertaste", "sweetness", "aroma_cardboard", "A_esters_all"]
CV_LAB = ["苦度", "醇厚度", "余味", "甜度", "纸板味", "总酯香"]
MODELS = ["Ridge", "PLS", "LGBM", "XGB", "Round4"]
MLAB = ["Ridge", "PLS", "LGBM", "XGB", "Round 4"]
MCOLS = [SLATE, TEAL, AMBER, PURPLE, NAVY]

piv = cv.pivot_table(index="target", columns="model", values="r2_mean", aggfunc="first").loc[CV_T, MODELS]
xp = np.arange(len(CV_T))
bw = 0.155
for k, (m, ml, col) in enumerate(zip(MODELS, MLAB, MCOLS)):
    offset = (k - 2.0) * bw
    axc.bar(xp + offset, piv[m].to_numpy(float), width=bw * 0.90, color=col,
            edgecolor="white", lw=0.35, label=ml, zorder=3)

axc.axhline(0, color=INK, lw=0.7, zorder=1)
axc.set_xticks(xp, CV_LAB)
axc.set_ylim(0.0, 0.88)
axc.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axc.set_ylabel("3×5 折 CV R²")
axc.set_xlabel("核心专家/消费者感官维度")
axc.tick_params(axis="x", labelsize=7.8)
charts.y_grid(axc)
axc.legend(loc="upper right", ncol=3, fontsize=7.0, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.28, columnspacing=0.60,
           labelspacing=0.18)
charts.panel_tag(axc, "c", dx=-0.18, dy=1.045)

save(fig, "fig4_q1_shap_mediation")
