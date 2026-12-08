# -*- coding: utf-8 -*-
"""图 2｜Q1 风格原型匹配：乙醇是否在"污染"相似度度量

一图一结论
    8 款低/无醇在含/去乙醇两种特征基下**硬归位全部落在 C1_Pale_Crisp**；
    差别只在"三法是否互相印证"——剔除乙醇后一致率由 **62.5% 升到 75%**。

面板
    a  8 款 × 6 粗类的多项 Logistic 后验热力图（去乙醇版），格内标数值
    b  后验最大值 dumbbell：空心 = 含乙醇，实心 = 去乙醇；横线蓝 = 三法一致、红 = 分歧

图内不写统计口径（n、误差棒含义、检验方法）；这些统一写在
`paper_figs/图注与说明.md` 的口径栏，正文引用即可。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import INK, MIST, NAVY, RED, SLATE

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_style_matching.csv")
BASE = "x_base_no_ethanol"
ETH = "x_base_226"

beers = sorted(d["beer"].unique())
LAB = [f"#{b}" for b in beers]

CLS = ["P_C1_Pale_Crisp", "P_C2_Wheat_Spiced", "P_C3_Amber_Dark",
       "P_C4_Strong_Abbey", "P_C5_Sour_Wild", "P_C6_Fruitbeer"]
CLS_LAB = ["C1", "C2", "C3", "C4", "C5", "C6"]

d_no = d[d["variant"] == BASE].set_index("beer").loc[beers]
d_et = d[d["variant"] == ETH].set_index("beer").loc[beers]

P = d_no[CLS].to_numpy(float)
Pmax_no = d_no["posterior_max"].to_numpy(float)
Pmax_et = d_et["posterior_max"].to_numpy(float)
agree_no = d_no["agree"].to_numpy(bool)

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 8.9)
gs = gspec(fig, 1, 2, left=1.55, right=0.35, top=0.60, bottom=1.95,
           wspace=2.65, width_ratios=[1.62, 1.0])
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])

# ----------------------------------------------------------------- (a) 后验热力图
charts.heatmap(
    axa, P, row_labels=LAB, col_labels=CLS_LAB,
    cmap=style.CMAP_SEQ, vmin=0.0, vmax=1.0, fmt="{:.2f}",
    annot_fs=7.2, annot_thresh=0.01, blank_text="·",
    cbar=True, cbar_frac=0.035, cbar_pad=0.02,
    xlabel="6 个粗类原型（色深 = 去乙醇版后验概率 P）",
    ylabel="低/无醇样本（beer）",
)
axa.tick_params(axis="x", labelsize=8.5)
axa.tick_params(axis="y", labelsize=8.5)
cbax = fig.axes[1]
cbax.tick_params(labelsize=7.0, width=0.5, length=2)
charts.panel_tag(axa, "a", dx=-0.045, dy=1.035)

# ----------------------------------------------------------------- (b) dumbbell
pos = np.arange(len(beers))
CONN = [NAVY if a else RED for a in agree_no]
for i in pos:
    axb.plot([Pmax_et[i], Pmax_no[i]], [i, i], color=CONN[i], lw=2.2, zorder=1,
             solid_capstyle="round")
axb.scatter(Pmax_et, pos, s=26, facecolor="white", edgecolor=SLATE, lw=0.9,
            zorder=3)
axb.scatter(Pmax_no, pos, s=26, facecolor=NAVY, edgecolor="white", lw=0.6,
            zorder=4)

for i in pos:
    if not agree_no[i]:
        axb.text((Pmax_et[i] + Pmax_no[i]) / 2, i - 0.26, "分歧", fontsize=7.0,
                 color=RED, ha="center", va="bottom", zorder=5)

axb.set_yticks(pos, LAB)
axb.invert_yaxis()
axb.set_xlim(0.28, 1.06)
axb.set_xticks([0.3, 0.5, 0.7, 0.9])
axb.set_ylim(len(beers) - 0.45, -0.75)
axb.set_xlabel("后验最大值 P\n（空心 = 含乙醇，实心 = 去乙醇）")
axb.tick_params(axis="y", length=0, labelsize=8.5)
charts.y_grid(axb, axis="x")
axb.axvline(1.0, color=MIST, lw=0.8, ls=(0, (3, 2)), zorder=1)
charts.panel_tag(axb, "b", dx=-0.165, dy=1.035)

save(fig, "fig2_q1_style_matching")
