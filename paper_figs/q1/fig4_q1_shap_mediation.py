# -*- coding: utf-8 -*-
"""图 4｜Q1 SHAP 账本与三路径中介：失分到底是从哪个社区漏掉的

一图一结论
    在 4 个「模型方向与实测一致」的核心维度上，**C3（酯/硫社区）单独占 36%–56%** 的
    失分账本；4 条中介路径里，只有「醇-甘油 → body」的 95% CI 不含 0（中介 46.4%），
    其余三条只能作方向性证据。

面板
    a  社区 × 4 核心维度的 SHAP 占比热力图（格内标数值）
    b  4 条路径的中介比例与 95% CI（Bootstrap 2000 次）
    c  22 个目标的「预测落差 vs 实测落差」：圆 = 方向一致，叉 = 方向相反

口径
    闭式 Shapley：φ_j = w_j (x_j − E[x_j])，模型只在 C1_Pale_Crisp 全醇 73 款上拟合；
    中介 = product-of-coefficients，Bootstrap 2000 次；22 个目标中 11 个方向一致。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import INK, MIST, NAVY, RED, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_shap_mediation.csv")
led = d[d["panel"] == "shap_ledger"]
med = d[d["panel"] == "mediation"].reset_index(drop=True)

TARGETS = ["body", "aftertaste", "overall", "A_esters_all"]
T_LAB = ["body", "aftertaste", "overall", "A_esters"]

comm = led[led["entity_type"] == "community"]
M = (comm.pivot_table(index="community", columns="target",
                      values="shap_share_pct", aggfunc="sum")[TARGETS])
M = M.sort_values("body", ascending=False)
ROWS = list(M.index)
MV = M.to_numpy(float)

# 化合物层：22 个目标各一行 pred_gap / obs_gap / 方向标志
cmpd = led[led["entity_type"] == "compound"]
tgt = (cmpd.groupby("target")
       .agg(pred=("pred_gap", "first"), obs=("obs_gap", "first"),
            agree=("model_agreement", "first"))
       .reset_index())
n_ok = int(tgt["agree"].sum())
n_all = len(tgt)

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 10.1)
gs = gspec(fig, 2, 2, left=1.90, right=0.35, top=0.80, bottom=1.85,
           wspace=2.30, hspace=1.60, width_ratios=[1.28, 1.0],
           height_ratios=[1.0, 0.94])
axa = fig.add_subplot(gs[:, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 1])

# ----------------------------------------------------------------- (a) 社区占比热力图
charts.heatmap(
    axa, MV, row_labels=ROWS, col_labels=T_LAB,
    cmap=style.CMAP_SEQ, vmin=0.0, vmax=float(MV.max()), fmt="{:.1f}",
    annot_fs=7.4, annot_thresh=0.0, cbar=False,
    xlabel="4 个方向一致的核心感官维度（格内 = 社区 SHAP 占比 %）",
    ylabel="社区（C0–C8 + 孤立组）",
)
axa.tick_params(axis="x", labelsize=8.5)
axa.tick_params(axis="y", labelsize=8.5)
charts.panel_tag(axa, "a", dx=-0.055, dy=1.030)

# ----------------------------------------------------------------- (b) 中介比例
PM = med["prop_mediated"].to_numpy(float) * 100
LO = med["prop_ci_lo"].to_numpy(float) * 100
HI = med["prop_ci_hi"].to_numpy(float) * 100
NAME = ["酯类 → aftertaste", "醇-甘油 → body", "糖 → sweetness", "酸 → acidity"]
sig = (LO > 0) | (HI < 0)

for i in range(len(PM)):
    c = NAVY if sig[i] else SLATE
    axb.plot([LO[i], HI[i]], [i, i], color=c, lw=1.1, zorder=2,
             solid_capstyle="round")
    axb.scatter([PM[i]], [i], s=30, facecolor=c if sig[i] else "white",
                edgecolor=c, lw=1.0, zorder=3)
    axb.text(HI[i] + 4, i, f"{PM[i]:.1f}%", fontsize=7.0, color=INK,
             ha="left", va="center")

axb.axvline(0, color=INK, lw=0.8, zorder=1)
axb.axvline(100, color=MIST, lw=0.9, ls=(0, (3, 2)), zorder=1)
axb.text(101, 3.42, "100%", fontsize=7.0, color=SLATE, ha="left", va="center")
axb.set_yticks(range(len(PM)), NAME)
axb.invert_yaxis()
axb.set_ylim(len(PM) - 0.45, -0.55)
axb.set_xlim(-60, 195)
axb.set_xticks([-50, 0, 50, 100, 150])
axb.set_xlabel("中介比例（%，含 95% Bootstrap CI）")
axb.tick_params(axis="y", length=0, labelsize=8.0)
charts.y_grid(axb, axis="x")
charts.panel_tag(axb, "b", dx=-0.315, dy=1.045)

# ----------------------------------------------------------------- (c) 预测 vs 实测
ok_m = tgt["agree"].to_numpy(bool)
axc.plot([-1.9, 4.1], [-1.9, 4.1], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
axc.scatter(tgt["obs"][ok_m], tgt["pred"][ok_m], s=22, color=NAVY, marker="o",
            lw=0, zorder=3, label="方向一致（%d/%d）" % (n_ok, n_all))
axc.scatter(tgt["obs"][~ok_m], tgt["pred"][~ok_m], s=24, color=RED, marker="X",
            lw=0.4, edgecolor="white", zorder=4, label="方向相反（%d/%d）" % (n_all - n_ok, n_all))

axc.set_xlim(-1.9, 4.1)
axc.set_ylim(-1.9, 4.1)
axc.set_xlabel("实测落差 Δ（低/无醇 − 对照）")
axc.set_ylabel("预测落差（线性代理）")
axc.set_xticks([-1, 0, 1, 2, 3, 4])
axc.set_yticks([-1, 0, 1, 2, 3, 4])
charts.y_grid(axc)
axc.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.35,
           labelspacing=0.25, bbox_to_anchor=(0.015, 0.985))
charts.panel_tag(axc, "c", dx=-0.185, dy=1.045)

save(fig, "fig4_q1_shap_mediation")
