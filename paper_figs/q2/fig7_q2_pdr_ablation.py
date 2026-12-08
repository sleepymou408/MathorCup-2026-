# -*- coding: utf-8 -*-
"""图 7｜Q2 缺失压力下的多任务表现与消融

一图一结论
    六模型在 0 → 70% MCAR 缺失率上的四条曲线显示：**Full 与 A3/Full-ResMAE 在高缺失下持续稳居前列**，
    而 B0（无补全）在高缺失下断崖式下降；到 70% 时 Full 的相对退化为 **12.9 / 2.6 / 11.7 / 3.1 %**，
    B0 则是 **50.4 / 12.9 / 63.3 / 5.8 %**。

面板
    a  风格 Top-1 准确率          b  Core-40 感官 MAE
    c  缺陷并集 ROC-AUC           d  70% 缺失下的相对退化率 PDR

口径
    误差棒 = ±1 SD（重复分层 3×5 折共 15 次评估；30/50/70% 各 MCAR 重复 5 次 → 75 次）；
    PDR = 相对该模型自身 0% 缺失结果的退化百分比；星号 = 与 B0 的 Wilcoxon 符号秩检验。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, line_err, load, save, style
from paperfig.style import AMBER, INK, MIST, NAVY, PURPLE, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q2/q2_cv_metrics_by_missing_rate.csv")
MODELS = ["B0", "Tabular_MAE", "A1", "A3", "Full_ResMAE", "Full"]
LAB = ["B0（无补全）", "Tabular-MAE", "A1", "A3", "Full-ResMAE", "Full（本文）"]
COL = [SLATE, AMBER, TEAL, PURPLE, NAVY, NAVY]
LS = [(0, (4, 2)), "-", "-", "-", (0, (4, 2)), "-"]
MK = ["o", "s", "^", "D", "v", "o"]
HOLLOW = [True, False, False, False, True, False]
RATES = [0.0, 0.3, 0.5, 0.7]
XL = [f"{r * 100:.0f}%" for r in RATES]


def col(m, r, c):
    v = d.query("model == @m and missing_rate == @r")[c]
    return float(v.iloc[0])


def row(m, c):
    return np.array([col(m, r, c) for r in RATES], float)


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 11.0)
gs = gspec(fig, 2, 2, left=1.65, right=0.40, top=1.50, bottom=1.95,
           wspace=1.85, hspace=1.35)
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 0])
axd = fig.add_subplot(gs[1, 1])

x = np.arange(len(RATES))

# ----------------------------------------------------------------- (a)(b)(c) 三条曲线
SPECS = [
    (axa, "style_top1_mean", "style_top1_std", "风格 Top-1 准确率", (0.20, 0.68), "a"),
    (axb, "core40_mae_mean", "core40_mae_std", "Core-40 感官 MAE", (0.315, 0.405), "b"),
    (axc, "defect_roc_auc_mean", "defect_roc_auc_std", "缺陷并集 ROC-AUC", (0.56, 0.74), "c"),
]
for ax, kmean, kstd, ylab, ylim, tag in SPECS:
    for i, m in enumerate(MODELS):
        line_err(ax, x, row(m, kmean), row(m, kstd), color=COL[i], marker=MK[i],
                 ls=LS[i], label=LAB[i], hollow=HOLLOW[i],
                 ms=3.6 if i < 2 else 3.2, lw=1.0)
    ax.set_xticks(x, XL)
    ax.set_xlim(-0.35, len(RATES) - 0.65)
    ax.set_ylim(*ylim)
    ax.set_xlabel("人为缺失率（MCAR）")
    ax.set_ylabel(ylab)
    charts.y_grid(ax)
    charts.panel_tag(ax, tag, dx=-0.115, dy=1.045)

# ----------------------------------------------------------------- (d) 70% PDR
PDR_KEYS = ["pdr_style_top1_pct", "pdr_core40_mae_pct", "pdr_core40_r2_pct", "pdr_defect_auc_pct"]
PDR_LAB = ["Top-1", "MAE", "R²", "AUC"]
V = np.array([[col(m, 0.7, k) for m in MODELS] for k in PDR_KEYS], float)
HATCH = ["", "///", "...", "\\\\", "", ""]
ALPHA = [1.0, 1.0, 1.0, 1.0, 0.55, 1.0]

charts.grouped_bar(
    axd, PDR_LAB, LAB, V.T,
    colors=COL, hatches=HATCH, alphas=ALPHA,
    edge_colors=["white"] * 6, bar_width=0.86,
    ylabel="相对退化率 PDR（%）", xlabel="70% 缺失下的四项指标",
    ylim=(0, 72), legend=False,
)
charts.zero_line(axd)
charts.panel_tag(axd, "d", dx=-0.115, dy=1.045)

# ----------------------------------------------------------------- 共享图例
handles = []
for i, m in enumerate(MODELS):
    (h,) = axa.plot([], [], color=COL[i], ls=LS[i], marker=MK[i], ms=3.4,
                    mfc="white" if HOLLOW[i] else COL[i], mec=COL[i], mew=0.7,
                    label=LAB[i], lw=1.0)
    handles.append(h)
fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=7.2,
           frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=2.0,
           columnspacing=1.0, handletextpad=0.4)

save(fig, "fig7_q2_pdr_ablation")
