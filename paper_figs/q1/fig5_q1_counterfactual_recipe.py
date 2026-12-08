# -*- coding: utf-8 -*-
"""图 5｜Q1 四道防线锁乙醇稀疏反事实配方：零 DMS 添加与四族方向共识

一图一结论
    在乙醇硬锁死、5 项缺陷物只压不升（零 DMS 添加）、乙酸乙酯 ≤ 23 mg/L 及马氏流形单调收缩下，
    每款缺陷酒仅调 8 项合规杠杆（覆盖糖化/发酵/后处理），在 Ridge/PLS/LGBM/XGB 四族折外模型上
    对余味、苦度、醇厚度、综合评分与酯香实现 100% 方向正增益共识（同步披露线性与树族幅度离散度）。

面板
    a  四族折外模型（Ridge / PLS / LGBM / XGB）× 6 维感官预测增益热力图（3 款酒均值 Δŷ）
    b  三款典型低/无醇酒预测 overall：调整前 → 调整后（含匹配基底粗类与落差缩小 %）
    c  24 项零 DMS 合规杠杆按工序（糖化 / 发酵 / 后处理）× 证据等级（L1 / L2 / L3）构成
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import AMBER, INK, MIST, NAVY, RED, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_counterfactual_recipes.csv")
cons = load("q1/q1_counterfactual_consensus.csv")
sens = d[d["record_type"] == "sensory_projection"]
bench = d[d["record_type"] == "benchmark_223"].set_index("beer")
lev = d[d["record_type"] == "compound_targets"].copy()

BEERS = [2, 40, 86]
ROLE_SHORT = {2: "#2 (C1)", 40: "#40 (C2)", 86: "#86 (C3)"}
BLAB = [ROLE_SHORT[b] for b in BEERS]

# (a) 四族模型 × 6 目标均值增益矩阵
MODELS = ["Ridge", "PLS", "LGBM", "XGB"]
TORD = ["bitternes", "aftertaste", "body", "overall", "A_esters_all", "sweetness"]
TLAB = ["苦度\nbitternes", "余味\naftertaste", "醇厚度\nbody",
        "综合\noverall", "总酯香\nA_esters", "甜度\nsweetness"]
piv_c = cons.groupby(["model", "target"])["gain_mean"].mean().unstack().loc[MODELS, TORD]
GM = piv_c.to_numpy(float)

# (b) overall dumbbell
ov_b = bench.loc[BEERS, "predicted_overall_before"].to_numpy(float)
ov_a = bench.loc[BEERS, "predicted_overall_after"].to_numpy(float)
pct = (sens[sens["target"] == "overall"].set_index("beer")
       .loc[BEERS, "gap_closed_pct"].to_numpy(float))

# (c) 规范合并 L2 与 L2/新检索文献 展示清晰工序×证据构成
lev["ev_grp"] = lev["evidence_level"].replace({"L2/新检索文献": "L2"})

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 11.7)
gs = gspec(fig, 2, 2, left=1.95, right=0.45, top=0.75, bottom=1.70,
           wspace=2.05, hspace=2.35, height_ratios=[1.02, 1.0])
axa = fig.add_subplot(gs[0, :])
axb = fig.add_subplot(gs[1, 0])
axc = fig.add_subplot(gs[1, 1])

# ----------------------------------------------------------------- (a) 四族模型共识热力图
vmax = float(np.max(np.abs(GM)))
charts.heatmap(
    axa, GM, row_labels=MODELS, col_labels=TLAB,
    cmap=style.CMAP_DIV, vmin=-vmax, vmax=vmax, fmt="{:+.3f}",
    annot_fs=7.6, annot_thresh=-1.0, cbar=True, cbar_frac=0.032, cbar_pad=0.018,
    xrot=0, grid_lw=1.0,
    xlabel="6 个核心评估维度（格内 = 三款酒预测增益均值 Δŷ；前 5 维四族 100% 同向正增益）",
    ylabel="折外裁判模型族",
)
for r_i in range(GM.shape[0]):
    for c_j in range(GM.shape[1]):
        if GM[r_i, c_j] < 0:
            axa.text(c_j + 0.5, r_i + 0.5, f"{GM[r_i, c_j]:+.3f}", ha="center", va="center",
                     fontsize=7.6, color=INK, zorder=10)
axa.tick_params(axis="x", labelsize=7.8)
axa.tick_params(axis="y", labelsize=8.3)
fig.axes[1].tick_params(labelsize=7.0, width=0.5, length=2)
charts.panel_tag(axa, "a", dx=-0.032, dy=1.055)

# ----------------------------------------------------------------- (b) overall dumbbell
pos = np.arange(len(BEERS))
for i in pos:
    axb.plot([ov_b[i], ov_a[i]], [i, i], color=MIST, lw=2.4, zorder=1,
             solid_capstyle="round")
axb.scatter(ov_b, pos, s=30, facecolor="white", edgecolor=SLATE, lw=0.9,
            zorder=3, label="调整前")
axb.scatter(ov_a, pos, s=30, facecolor=NAVY, edgecolor="white", lw=0.6,
            zorder=4, label="调整后")
for i in pos:
    axb.annotate("", xy=(ov_a[i], i), xytext=(ov_b[i], i),
                 arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85,
                                 shrinkA=2, shrinkB=2, mutation_scale=7),
                 zorder=5)
    axb.text(ov_a[i] + 0.012, i - 0.28, f"+{pct[i]:.1f}%", fontsize=7.2,
             color=NAVY, ha="left", va="center")

axb.set_yticks(pos, BLAB)
axb.invert_yaxis()
xmin = float(min(ov_b.min(), ov_a.min())) - 0.12
xmax = float(max(ov_b.max(), ov_a.max())) + 0.22
axb.set_xlim(xmin, xmax)
axb.set_ylim(len(BEERS) - 0.45, -0.60)
axb.set_xlabel("预测 overall（标准化感官评分）")
axb.tick_params(axis="y", labelsize=8.2)
charts.y_grid(axb, axis="x")
axb.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.35,
           labelspacing=0.25, bbox_to_anchor=(0.99, 0.02))
charts.panel_tag(axb, "b", dx=-0.145, dy=1.045)

# ----------------------------------------------------------------- (c) 合规杠杆工序 × 证据构成（顶部留白杜绝图例遮挡）
CATS = [
    ("后处理", "L1"),
    ("后处理", "L3"),
    ("发酵", "L2"),
    ("发酵", "L3"),
    ("糖化", "L2"),
]
CLAB = ["后处理 · L1 (单萜醇)", "后处理 · L3 (苦度)", "发酵 · L2 (甘油/醇)",
        "发酵 · L3 (果香酯)", "糖化 · L2 (糊精)"]
CCOL = [TEAL, SLATE, AMBER, NAVY, RED]
CHAT = ["", "///", "...", "", "\\\\"]
V = np.array([[int(((lev["beer"] == b) & (lev["stage"] == s) &
                   (lev["ev_grp"] == e)).sum()) for b in BEERS]
              for s, e in CATS], dtype=float)

bottom = np.zeros(len(BEERS))
xp = np.arange(len(BEERS))
for k in range(len(CATS)):
    axc.bar(xp, V[k], bottom=bottom, width=0.52, color=CCOL[k],
            edgecolor="white", lw=0.6, hatch=CHAT[k], label=CLAB[k], zorder=2)
    for g in range(len(BEERS)):
        if V[k, g] > 0:
            axc.text(xp[g], bottom[g] + V[k, g] / 2, "%d" % V[k, g], ha="center",
                     va="center", fontsize=7.0,
                     color="white" if k in (0, 3, 4) else INK)
    bottom += V[k]
for g in range(len(BEERS)):
    axc.text(xp[g], bottom[g] + 0.25, "共 %d 项" % int(bottom[g]), ha="center",
             va="bottom", fontsize=7.2, color=INK)

axc.set_xticks(xp, BLAB)
axc.set_ylim(0, 14.5)
axc.set_yticks([0, 2, 4, 6, 8])
axc.set_xlabel("反事实配方样酒（匹配基底）")
axc.set_ylabel("合规杠杆数（项，零 DMS）")
charts.y_grid(axc)
axc.legend(loc="upper center", ncol=2, fontsize=7.0, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.30, columnspacing=0.65,
           labelspacing=0.22, bbox_to_anchor=(0.50, 0.995))
charts.panel_tag(axc, "c", dx=-0.245, dy=1.045)

save(fig, "fig5_q1_counterfactual_recipe")
