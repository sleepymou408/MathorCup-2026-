# -*- coding: utf-8 -*-
"""示例 4｜数据图·四联版式：分布 / 排序 / 关系 / 矩阵 四种视角拼一页

演示要点
    · 一页四联的正确分工：每个面板回答一个独立问题，合起来回答一个问题。
        (a) 分布是否可分  (b) 哪个模型排序最高  (c) 误差与覆盖是否此消彼长  (d) 退化发生在哪一档
    · 面板角标 a/b/c/d 放在轴外左上，10 pt 加粗——评审按角标读图，不要用图内标题。
    · 六个模型在四个面板里共用同一个"模型 -> 颜色/标记"映射，
      图例只出现一次（页面底部），不做四份重复图例。
    · 面板 (d) 的数值已经印在格子里，就不再放色标（fig.colorbar）：省 1.2 cm 版面。
    · 口径注解留在 caption；若必须上图，单独成行放在图底部，不要塞进面板缝隙。
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _boot import DATA, OUT
from paperfig import charts, style
from paperfig.style import (AMBER, CMAP_SEQ, INK, MIST, NAVY, PURPLE, SLATE,
                            TEAL)

style.setup()

# ----------------------------------------------------------------- 数据
cv = pd.read_csv(DATA / "q2" / "q2_cv_metrics_by_missing_rate.csv")
fold = pd.read_csv(DATA / "q2" / "q2_fold_level_records.csv")
inst = pd.read_csv(DATA / "q2" / "q2_instrument_block_missing.csv")

MODELS = ["B0", "Tabular_MAE", "A3", "A1", "Full_ResMAE", "Full"]
NAMES = ["B0", "Tab-MAE", "A3", "A1", "Full-RMAE", "Full"]
# (a) 的横轴用两行标签，避免 22° 旋转造成的参差与留白
XLAB = ["B0", "Tab\nMAE", "A3", "A1", "Full\nRMAE", "Full"]
CMAP_MODEL = dict(zip(MODELS, [MIST, SLATE, AMBER, TEAL, PURPLE, NAVY]))
ALPHA_MODEL = dict(zip(MODELS, [1, 1, 1, 1, 1, 1]))
MARK_MODEL = dict(zip(MODELS, ["o", "s", "^", "v", "D", "o"]))
RATES = [0.0, 0.3, 0.5, 0.7]

fig = style.figure(16.0, 12.6)
axes = style.panels(fig, 2, 2, left=1.60, right=0.35, top=0.45, bottom=2.55,
                    wspace=2.20, hspace=1.45)
axa, axb = axes[0]
axc, axd = axes[1]

# ----------------------------------------------------------------- (a) 分布
samples = [fold.query("model == @m and missing_rate == 0.0")["core40_r2"].to_numpy(float)
           for m in MODELS]
charts.box_strip(axa, samples, XLAB, colors=[CMAP_MODEL[m] for m in MODELS],
                 ylabel="Core-40 $R^2$", widths=0.52, xrot=0, label_fs=8.0)
axa.set_ylim(0.130, 0.355)
charts.panel_tag(axa, "a")

# ----------------------------------------------------------------- (b) 排序
auc = np.array([cv.query("model == @m")["defect_roc_auc_mean"].mean() for m in MODELS])
charts.lollipop(axb, NAMES, auc, colors=[CMAP_MODEL[m] for m in MODELS],
                xlabel="缺陷判别 AUC（4 档平均）", value_fmt="{:.3f}",
                xlim=(0.55, 0.72))
axb.set_yticklabels(NAMES, fontsize=7.5)
charts.panel_tag(axb, "b")

# ----------------------------------------------------------------- (c) 关系
for m, nm in zip(MODELS, NAMES):
    s = inst.query("model == @m")
    axc.scatter(s["observed_missing_rate"] * 100, s["core40_mae"], s=26,
                marker=MARK_MODEL[m], color=CMAP_MODEL[m], alpha=ALPHA_MODEL[m],
                lw=0.5, edgecolor="white", zorder=3)
axc.axvline(100, color=SLATE, lw=0.7, ls=(0, (3, 2)), zorder=1)
axc.text(99, 0.3255, "全缺失", fontsize=7.0, color=SLATE, ha="right", va="bottom")
axc.set_xlabel("观测缺失率（%）")
axc.set_ylabel("Core-40 MAE")
axc.set_xlim(-4, 112)
axc.set_ylim(0.32, 0.41)
charts.fit_line(axc, inst["observed_missing_rate"] * 100, inst["core40_mae"],
                color=INK, ls=(0, (5, 2)), annotate=False)
r = inst[["observed_missing_rate", "core40_mae"]].corr().iloc[0, 1]
axc.text(0.03, 0.95, f"ρ = {r:.2f}（4 场景 × 4 模型 = {len(inst)} 点）",
         transform=axc.transAxes, fontsize=7.0, va="top")
charts.panel_tag(axc, "c")

# ----------------------------------------------------------------- (d) 矩阵
PDR = np.array([[cv.query("model == @m and missing_rate == @r")["pdr_core40_mae_pct"].iloc[0]
                 for r in RATES] for m in MODELS])
charts.heatmap(
    axd, PDR, [NAMES[MODELS.index(m)] for m in MODELS], [f"{r * 100:.0f}%" for r in RATES],
    cmap=CMAP_SEQ, vmin=0, vmax=float(PDR.max()),
    fmt="{:.1f}", annot_fs=7.0, cbar=False, blank_text="—",
    xlabel="人为缺失率",
)
axd.tick_params(axis="y", pad=1)
charts.panel_tag(axd, "d")

# ----------------------------------------------------------------- 统一图例
handles = [
    Line2D([], [], marker=MARK_MODEL[m], ls="-", color=CMAP_MODEL[m],
           alpha=ALPHA_MODEL[m], ms=4.5, lw=1.0, label=NAMES[i])
    for i, m in enumerate(MODELS)
]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, 0.062), columnspacing=1.6,
           handlelength=1.5, handletextpad=0.4)

fig.text(0.5, 0.010,
         "注：面板 (a) 为 75 个折级结果（3×5 折 × 5 次 MCAR 重复，0% 缺失）；"
         "面板 (c) 每个点为一个仪器块缺失场景；面板 (d) 为相对 B0 的 MAE 增幅。",
         ha="center", va="bottom", fontsize=7.0, color=INK)

# ----------------------------------------------------------------- 收尾
style.report(fig, "e4_four_panel_mix")
print(style.save(fig, "e4_four_panel_mix", outdir=OUT))





