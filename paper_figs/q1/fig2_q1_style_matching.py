# -*- coding: utf-8 -*-
"""图 2｜Q1 非酒精配方骨架风格匹配：精准还原 C1 / C2 / C3 真实基底

一图一结论
    基于不受脱醇直接支配的非酒精配方骨架（色度/苦度/pH/香料/焦糖麦芽/乳酸）及纯化学骨架对照，
    8 款低/无醇酒在两套口径下 100% 一致还原为 C1 淡爽 5 款（#2/#83/#141/#155/#223）、
    C2 小麦 2 款（#10/#40）、C3 琥珀 1 款（#86），纯化学口径三法一致率达 75.0%。

面板
    a  8 款 × 5 常规商业粗类的多项 Logistic 后验热力图（主推荐口径 recipe_backbone_non_alc）
    b  后验最大值 dumbbell：空心 = 纯化学骨架（chem_only），实心 = 配方骨架主口径（non_alc）；
       横线蓝 = 纯化学三法一致、红 = 分歧，右侧标注硬归位粗类
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import INK, MIST, NAVY, RED, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_style_matching.csv")
MAIN_VAR = "recipe_backbone_non_alc"
CHEM_VAR = "recipe_backbone_chem_only"

beers = sorted(d["beer"].unique())
LAB = [f"#{b}" for b in beers]

CLS = ["P_C1_Pale_Crisp", "P_C2_Wheat_Spiced", "P_C3_Amber_Dark",
       "P_C5_Sour_Wild", "P_C6_Fruitbeer"]
CLS_LAB = ["C1 淡爽", "C2 小麦", "C3 琥珀", "C5 酸啤", "C6 果味"]
SHORT_MAP = {
    "C1_Pale_Crisp": "C1",
    "C2_Wheat_Spiced": "C2",
    "C3_Amber_Dark": "C3",
    "C5_Sour_Wild": "C5",
    "C6_Fruitbeer": "C6",
}

d_main = d[d["variant"] == MAIN_VAR].set_index("beer").loc[beers]
d_chem = d[d["variant"] == CHEM_VAR].set_index("beer").loc[beers]

P = d_main[CLS].to_numpy(float)
Pmax_main = d_main["posterior_max"].to_numpy(float)
Pmax_chem = d_chem["posterior_max"].to_numpy(float)
agree_chem = d_chem["agree"].to_numpy(bool)
hard_short = [SHORT_MAP.get(c, c) for c in d_main["hard_coarse"].tolist()]

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 8.9)
gs = gspec(fig, 1, 2, left=1.55, right=0.85, top=0.60, bottom=1.95,
           wspace=2.45, width_ratios=[1.55, 1.05])
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])

# ----------------------------------------------------------------- (a) 后验热力图
charts.heatmap(
    axa, P, row_labels=LAB, col_labels=CLS_LAB,
    cmap=style.CMAP_SEQ, vmin=0.0, vmax=1.0, fmt="{:.2f}",
    annot_fs=7.4, annot_thresh=0.01, blank_text="·",
    cbar=True, cbar_frac=0.036, cbar_pad=0.022,
    xlabel="5 个常规商业基底粗类（色深 = 非酒精配方骨架后验 P）",
    ylabel="低/无醇样本（beer）",
)
axa.tick_params(axis="x", labelsize=8.0)
axa.tick_params(axis="y", labelsize=8.5)
cbax = fig.axes[1]
cbax.tick_params(labelsize=7.0, width=0.5, length=2)
charts.panel_tag(axa, "a", dx=-0.045, dy=1.035)

# ----------------------------------------------------------------- (b) dumbbell
pos = np.arange(len(beers))
CONN = [NAVY if a else RED for a in agree_chem]
for i in pos:
    axb.plot([Pmax_chem[i], Pmax_main[i]], [i, i], color=CONN[i], lw=2.2, zorder=1,
             solid_capstyle="round")
axb.scatter(Pmax_chem, pos, s=28, facecolor="white", edgecolor=SLATE, lw=0.9,
            zorder=3)
axb.scatter(Pmax_main, pos, s=28, facecolor=NAVY, edgecolor="white", lw=0.6,
            zorder=4)

ytr = axb.get_yaxis_transform()
for i in pos:
    if not agree_chem[i]:
        axb.text((Pmax_chem[i] + Pmax_main[i]) / 2, i - 0.25, "分歧", fontsize=7.0,
                 color=RED, ha="center", va="bottom", zorder=5)
    tag_col = NAVY if hard_short[i] == "C1" else (TEAL if hard_short[i] == "C2" else RED)
    axb.text(1.03, i, hard_short[i], transform=ytr, fontsize=7.5, color=tag_col,
             ha="left", va="center", clip_on=False)
axb.text(1.03, -0.78, "归位", transform=ytr, fontsize=7.2, color=SLATE,
         ha="left", va="center", clip_on=False)

axb.set_yticks(pos, LAB)
axb.invert_yaxis()
axb.set_xlim(0.42, 1.04)
axb.set_xticks([0.5, 0.7, 0.9, 1.0])
axb.set_ylim(len(beers) - 0.45, -0.78)
axb.set_xlabel("后验最大值 P\n（空心 = 纯化学骨架，实心 = 配方骨架）")
axb.tick_params(axis="y", length=0, labelsize=8.5)
charts.y_grid(axb, axis="x")
axb.axvline(1.0, color=MIST, lw=0.8, ls=(0, (3, 2)), zorder=1)
charts.panel_tag(axb, "b", dx=-0.165, dy=1.035)

save(fig, "fig2_q1_style_matching")
