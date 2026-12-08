# -*- coding: utf-8 -*-
"""图 5｜Q1 约束反事实配方：把落差补回来，而不是把酒改成另一款

一图一结论
    在乙醇锁定、同风格 P5–P95 区间、缺陷阈值与气味阈值四重约束下，8/8/8 个杠杆最多只动
    **8 项**，即可把三款低/无醇的 overall 落差分别缩小 **26.0% / 9.1% / 18.5%**，
    而**到标杆 Beer #223 的距离几乎不变**——配方朝的是"同风格感官目标"，不是复刻标杆。

面板
    a  3 款 × 14 个感官维度的落差缩小比例（格内 = %）
    b  预测 overall：调整前 → 调整后（dumbbell）
    c  杠杆构成：按工序（发酵 / 后处理）× 证据等级（L2 / L3 / 需实验验证）

口径
    目标函数 max λ·(感官收益) − ½‖u‖²，每款 ≤ 8 个杠杆，只允许有工艺对应物的 18 项化合物；
    缺陷硬上限（DMS / 双乙酰 / 4VG / t2n）与 11 项气味阈值封顶；30/30 护栏全部通过。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import AMBER, INK, MIST, NAVY, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_counterfactual_recipes.csv")
sens = d[d["record_type"] == "sensory_projection"]
bench = d[d["record_type"] == "benchmark_223"]
lev = d[d["record_type"] == "compound_targets"]

BEERS = [2, 40, 86]
BLAB = [f"#{b}" for b in BEERS]

GAIN = (sens.pivot_table(index="beer", columns="target", values="gap_closed_pct")
        .loc[BEERS])
TORD = list(GAIN.mean(axis=0).sort_values(ascending=False).index)
GV = GAIN[TORD].to_numpy(float)

ov_b = bench["predicted_overall_before"].to_numpy(float)
ov_a = bench["predicted_overall_after"].to_numpy(float)
db = bench["distance_to_bench_before"].to_numpy(float)
da = bench["distance_to_bench_after"].to_numpy(float)
pct = (sens[sens["target"] == "overall"].set_index("beer")
       .loc[BEERS, "gap_closed_pct"].to_numpy(float))

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 11.7)
gs = gspec(fig, 2, 2, left=1.85, right=0.40, top=0.75, bottom=1.70,
           wspace=2.05, hspace=2.40, height_ratios=[1.0, 1.0])
axa = fig.add_subplot(gs[0, :])
axb = fig.add_subplot(gs[1, 0])
axc = fig.add_subplot(gs[1, 1])

# ----------------------------------------------------------------- (a) 落差缩小热力图
charts.heatmap(
    axa, GV, row_labels=BLAB, col_labels=TORD,
    cmap=style.CMAP_SEQ, vmin=0.0, vmax=100.0, fmt="{:.0f}",
    annot_fs=7.4, annot_thresh=0.0, cbar=True, cbar_frac=0.035, cbar_pad=0.018,
    xrot=28, grid_lw=1.0,
    xlabel="14 个感官维度（格内 = 落差缩小比例 %）",
    ylabel="反事实配方样酒",
)
axa.tick_params(axis="x", labelsize=7.8)
axa.tick_params(axis="y", labelsize=8.5)
fig.axes[1].tick_params(labelsize=7.0, width=0.5, length=2)
charts.panel_tag(axa, "a", dx=-0.028, dy=1.055)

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
                 arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8,
                                 shrinkA=2, shrinkB=2, mutation_scale=7),
                 zorder=5)
    axb.text(ov_a[i] + 0.008, i - 0.32, "+%.1f%%" % pct[i], fontsize=7.2,
             color=NAVY, ha="left", va="center")

axb.set_yticks(pos, BLAB)
axb.invert_yaxis()
axb.set_xlim(-0.98, -0.38)
axb.set_ylim(len(BEERS) - 0.45, -0.55)
axb.set_xlabel("预测 overall（标准化感官评分）")
axb.tick_params(axis="y", labelsize=8.5)
charts.y_grid(axb, axis="x")
axb.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.35,
           labelspacing=0.25, bbox_to_anchor=(0.995, 0.02))
charts.panel_tag(axb, "b", dx=-0.115, dy=1.045)

# ----------------------------------------------------------------- (c) 杠杆构成
CATS = [("发酵", "L3"), ("发酵", "L2"), ("发酵", "需实验验证"), ("后处理", "L3")]
CLAB = ["发酵 · L3", "发酵 · L2", "发酵 · 需实验验证", "后处理 · L3"]
CCOL = [NAVY, TEAL, AMBER, SLATE]
CHAT = ["", "///", "...", "\\\\"]
V = np.array([[int(((lev["beer"] == b) & (lev["stage"] == s) &
                   (lev["evidence_level"] == e)).sum()) for b in BEERS]
              for s, e in CATS], dtype=float)

bottom = np.zeros(len(BEERS))
xp = np.arange(len(BEERS))
for k in range(len(CATS)):
    axc.bar(xp, V[k], bottom=bottom, width=0.55, color=CCOL[k],
            edgecolor="white", lw=0.6, hatch=CHAT[k], label=CLAB[k], zorder=2)
    for g in range(len(BEERS)):
        if V[k, g] > 0:
            axc.text(xp[g], bottom[g] + V[k, g] / 2, "%d" % V[k, g], ha="center",
                     va="center", fontsize=7.2,
                     color="white" if k in (0, 2) else INK)
    bottom += V[k]
for g in range(len(BEERS)):
    axc.text(xp[g], bottom[g] + 0.22, "共 %d 项" % int(bottom[g]), ha="center",
             va="bottom", fontsize=7.2, color=INK)

axc.set_xticks(xp, BLAB)
axc.set_ylim(0, 13.0)
axc.set_yticks([0, 2, 4, 6, 8])
axc.set_xlabel("反事实配方样酒")
axc.set_ylabel("杠杆数（项）")
charts.y_grid(axc)
axc.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.4,
           labelspacing=0.25, bbox_to_anchor=(0.005, 0.995))
charts.panel_tag(axc, "c", dx=-0.245, dy=1.045)

save(fig, "fig5_q1_counterfactual_recipe")
