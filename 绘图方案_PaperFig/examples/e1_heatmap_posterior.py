# -*- coding: utf-8 -*-
"""示例 1｜数据图·矩阵型：后验概率热力图 + 边缘棒棒糖（真实数据 q1_style_matching.csv）

演示要点
    · 热力图的价值在"一眼看出结构"，所以 6 列 × 16 行必须可读：
      行标签用编号、列标签用"类别码 + 中文"，数值直接印在格子里（深底自动白字）。
    · 右侧边缘面板只回答一个问题："该行最自信的类别有多自信、和硬分类一致吗"。
      这类"主图 + 边缘摘要"结构，比堆两张独立图更省版面。
    · 同一款的两个变体必须**成对相邻**（2、2′、10、10′…），否则读者要跨 8 行对照；
      成对之间加一条白分隔线，比拆成两张图省一半版面。
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _boot import DATA, OUT
from paperfig import charts, style
from paperfig.style import FS_TICK, NAVY, RED, SLATE

style.setup()

# ----------------------------------------------------------------- 数据
d = pd.read_csv(DATA / "q1" / "q1_style_matching.csv")
CLASSES = [
    ("C1_Pale_Crisp", "C1\n淡爽"),
    ("C2_Wheat_Spiced", "C2\n小麦"),
    ("C3_Amber_Dark", "C3\n琥珀"),
    ("C4_Strong_Abbey", "C4\n烈性"),
    ("C5_Sour_Wild", "C5\n酸啤"),
    ("C6_Fruitbeer", "C6\n果啤"),
]
VAR_A, VAR_B = "x_base_226", "x_base_no_ethanol"
d = d[d.variant.isin([VAR_A, VAR_B])].copy()
# 先按啤酒编号，再按变体：成对相邻，逐款对照
d["vorder"] = d.variant.map({VAR_A: 0, VAR_B: 1})
d = d.sort_values(["beer", "vorder"]).reset_index(drop=True)

M = d[[f"P_{c}" for c, _ in CLASSES]].to_numpy(float)
pmax = d["posterior_max"].to_numpy(float)
agree = d["agree"].to_numpy(bool)
rows = [f"{b}" if v == VAR_A else f"{b}′" for b, v in zip(d.beer, d.variant)]
n = len(d)

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 9.3)
axL, axR = style.panels(
    fig, 1, 2, left=2.35, right=0.32, top=0.95, bottom=1.95,
    wspace=1.85, width_ratios=[3.45, 1.0],
)[0]

# ----------------------------------------------------------------- (a) 热力图
charts.heatmap(
    axL, M, rows, [lab for _, lab in CLASSES],
    fmt="{:.2f}", annotate=True, annot_thresh=0.0, annot_fs=7.0,
    cbar=False, grid_lw=0.9, row_fs=FS_TICK,
)
axL.set_ylabel("低/无醇样本（beer 编号）", labelpad=4)
axL.set_xlabel("6 大类风格（后验概率）", labelpad=3)
axL.tick_params(axis="x", pad=2)
# 每对变体之间加一条白线：奇数行（1、3、5…）之后
for k in range(1, n, 2):
    axL.axhline(k, color="white", lw=2.2, zorder=5)
charts.panel_tag(axL, "a")

# ----------------------------------------------------------------- (b) 边缘棒棒糖
y = np.arange(n) + 0.5
cols = [NAVY if a else RED for a in agree]
axR.hlines(y, 0, pmax, color=cols, lw=0.9, zorder=2)
axR.scatter(pmax, y, s=13, color=cols, zorder=3, lw=0)
axR.axvline(1 / 6, color=SLATE, lw=0.7, ls=(0, (3, 2)), zorder=1)
axR.set_xlim(0, 1.06)
axR.set_ylim(axL.get_ylim())
axR.set_yticks([])
axR.set_xticks([0, 0.5, 1.0])
axR.set_xlabel("最大后验概率", labelpad=3)
axR.spines["left"].set_visible(False)
charts.y_grid(axR, axis="x")
# 先验线不单独标注：写进下方注记，避免与面板角标抢位置
charts.panel_tag(axR, "b")

handles = [
    Line2D([], [], marker="o", ls="-", color=NAVY, ms=4, lw=0.9, label="与硬分类一致"),
    Line2D([], [], marker="o", ls="-", color=RED, ms=4, lw=0.9, label="不一致（3/8 款）"),
]
axR.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.70, 1.005),
           fontsize=7.0, ncol=1, labelspacing=0.3, handlelength=1.4)

charts.stat_note(
    axL,
    "行 = 8 款 × 2 个特征变体（′ 为去乙醇），成对相邻；格内为后验概率，虚线为先验 1/6。",
    y=-0.20, fs=7.0,
)

# ----------------------------------------------------------------- 收尾
style.report(fig, "e1_heatmap_posterior")
print(style.save(fig, "e1_heatmap_posterior", outdir=OUT))

