# -*- coding: utf-8 -*-
"""示例 2｜数据图·比较型：多模型 × 多缺失率 的分组柱 + 误差棒 + 显著性

演示要点
    · 基线（B0）永远用"灰 + 斜线"表示：读者不需要看图例就知道哪根是参照物。
    · 同一模型的两条近似配置（Full / Full_ResMAE）用同色系深浅区分，
      比给 6 个模型配 6 个无关色相更容易读——色相数量应该等于"类"的数量。
    · 误差棒、检验方法、样本量必须写在图上：这是评审最容易挑的地方。
    · 星号只放在"该比的那一对"上（同缺失率 vs B0），不做全图撒星。
"""

import numpy as np
import pandas as pd

from _boot import DATA, OUT
from paperfig import charts, style
from paperfig.style import AMBER, FS_SMALL, INK, MIST, NAVY, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = pd.read_csv(DATA / "q2" / "q2_cv_metrics_by_missing_rate.csv")
MODELS = ["B0", "Tabular_MAE", "A3", "A1", "Full_ResMAE", "Full"]
NAMES = ["B0 基线", "Tabular-MAE", "A3", "A1", "Full-ResMAE", "Full（本文）"]
RATES = [0.0, 0.3, 0.5, 0.7]

V = np.array([[d.query("model == @m and missing_rate == @r")["style_top1_mean"].iloc[0]
               for r in RATES] for m in MODELS])
E = np.array([[d.query("model == @m and missing_rate == @r")["style_top1_std"].iloc[0]
               for r in RATES] for m in MODELS])
P = np.array([[d.query("model == @m and missing_rate == @r")["wilcoxon_p_vs_b0_style_top1"].iloc[0]
               for r in RATES] for m in MODELS])

COLORS = [MIST, SLATE, AMBER, TEAL, NAVY, NAVY]
ALPHAS = [1.0, 1.0, 1.0, 1.0, 0.55, 1.0]
EDGE = [SLATE, "white", "white", "white", "white", "white"]
HATCH = ["///", "", "", "", "", ""]


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


sig = {(i, g): stars(P[i, g]) for i in range(1, len(MODELS)) for g in range(len(RATES))
       if stars(P[i, g])}

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 8.8)
ax = style.panels(fig, 1, 1, left=1.55, right=0.35, top=1.20, bottom=1.85)[0, 0]

charts.grouped_bar(
    ax, [f"{r * 100:.0f}%" for r in RATES], NAMES, V, E,
    colors=COLORS, alphas=ALPHAS, hatches=HATCH, edge_colors=EDGE,
    ylabel="风格 Top-1 准确率", xlabel="人为缺失率（MCAR）",
    ylim=(0, 0.69), sig=sig, sig_color=INK,
    legend_kw=dict(ncol=6, bbox_to_anchor=(0.5, 1.125), fontsize=7.2,
                   columnspacing=1.0, handlelength=1.2, handletextpad=0.35),
)

charts.stat_note(
    ax,
    "误差棒 = ±1 SD（重复分层 3×5 折，共 15 次评估）；星号 = 同一缺失率下与 B0 的 Wilcoxon 符号秩检验\n"
    "（* p<0.05，** p<0.01，*** p<0.001）；灰底斜线柱为参照基线。",
    y=-0.175, fs=7.0,
)

# ----------------------------------------------------------------- 收尾
style.report(fig, "e2_grouped_bar_ablation")
print(style.save(fig, "e2_grouped_bar_ablation", outdir=OUT))



