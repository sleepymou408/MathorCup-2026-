# -*- coding: utf-8 -*-
"""图 8｜Q2 共形校准、三色分诊与批次补测

一图一结论
    在 0 → 70% 缺失的整个压力谱上，**Mask-Conditional 共形（Round 4）**把边际覆盖稳在
    **91.6%–92.0%**、40 维联合覆盖稳在 **92.8%–93.1%**（名义 90%），RAPS 集合覆盖达 **94.0%–94.9%**；
    分诊的绿区 FNR 在 0% 档低至 **0.6%**（70% 档 4.3%），红区精度跃升至 **46.9%–51.2%**。

面板
    a  覆盖率 vs 缺失率（名义 90% ±0.02 容差带）
    b  平均预测区间宽度 PIW：Mask-Conditional vs 普通 Split-CP
    c  Mondrian 三色分诊构成（100% 堆叠）＋ 绿区 FNR
    d  典型批次（Beer #2，50% 缺失，黄灯）：8 个核心感官维的预测区间与真值

口径
    α = 0.10（名义覆盖 90%）；15 个外层折 × 5 次 MCAR 掩码；区间与分诊均为严格折外预测。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, load_json, save, style
from paperfig.style import AMBER, INK, MIST, NAVY, RED, SLATE, TEAL, YELLOW

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q2/q2_conformal_calibration.csv").sort_values("missing_rate")
R = d["missing_rate"].to_numpy(float)
XL = [f"{r * 100:.0f}%" for r in R]
x = np.arange(len(R))
NOM = 0.90

cases = load_json("q2/q2_batch_demo_cases.json")["cases"]
case = next(c for c in cases if c["beer_id"] == 2)
hl = case["sensory_highlights"][:8]

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 10.8)
gs = gspec(fig, 2, 2, left=1.70, right=0.40, top=0.95, bottom=1.95,
           wspace=1.90, hspace=1.45)
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 0])
axd = fig.add_subplot(gs[1, 1])

# ----------------------------------------------------------------- (a) 覆盖率
axa.axhspan(NOM - 0.02, NOM + 0.02, color=MIST, alpha=0.45, lw=0, zorder=0)
axa.axhline(NOM, color=INK, lw=0.9, ls=(0, (1, 1.8)), zorder=1)
S = [
    ("marginal_coverage_core40", "边际（Core-40）", NAVY, "o", "-"),
    ("joint_coverage_core40", "联合（Core-40）", AMBER, "^", "-"),
    ("aps_coverage", "RAPS 集合覆盖", TEAL, "s", "-"),
    ("plain_cp_coverage_core40", "普通 Split-CP", SLATE, "o", (0, (4, 2))),
]
for key, lab, c, mk, ls in S:
    charts.line_band(axa, x, d[key], label=lab, color=c, marker=mk, ls=ls,
                     ms=3.4, hollow=(ls != "-"))

axa.set_xlim(-0.4, len(R) - 0.6)
axa.set_ylim(0.878, 0.962)
axa.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96])
axa.set_xticks(x, XL)
axa.set_xlabel("人为缺失率（MCAR）")
axa.set_ylabel("覆盖率")
charts.y_grid(axa)
axa.text(len(R) - 0.65, NOM + 0.0016, "名义 90%（±0.02）", fontsize=7.0, color=INK,
         ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
axa.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.4, ncol=2,
           columnspacing=0.8, labelspacing=0.25, bbox_to_anchor=(0.008, 0.010))
charts.panel_tag(axa, "a", dx=-0.135, dy=1.040)

# ----------------------------------------------------------------- (b) 区间宽度
charts.line_band(axb, x, d["mean_piw_core40"], label="Mask-Conditional", color=NAVY,
                 marker="o", ms=3.6)
charts.line_band(axb, x, d["plain_cp_piw_core40"], label="普通 Split-CP", color=SLATE,
                 marker="o", ms=3.4, ls=(0, (4, 2)), hollow=True)
axb.set_xlim(-0.4, len(R) - 0.6)
axb.set_ylim(1.396, 1.478)
axb.set_yticks([1.40, 1.42, 1.44, 1.46])
axb.set_xticks(x, XL)
axb.set_xlabel("人为缺失率（MCAR）")
axb.set_ylabel("平均区间宽度 PIW（Core-40）")
charts.y_grid(axb)
axb.text(x[0], d["mean_piw_core40"].iloc[0] - 0.0042,
         f"{d['mean_piw_core40'].iloc[0]:.3f}", fontsize=7.0, color=NAVY,
         ha="center", va="top")
axb.text(x[-1], d["mean_piw_core40"].iloc[-1] + 0.0032,
         f"{d['mean_piw_core40'].iloc[-1]:.3f}", fontsize=7.0, color=NAVY,
         ha="center", va="bottom")
axb.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white",
           edgecolor="none", framealpha=0.95, handletextpad=0.4,
           labelspacing=0.25, bbox_to_anchor=(0.012, 0.988))
charts.panel_tag(axb, "b", dx=-0.035, dy=1.045)

# ----------------------------------------------------------------- (c) 三色分诊
TRI = np.vstack([d["triage_green_rate"], d["triage_yellow_rate"],
                 d["triage_red_rate"]]).astype(float)
charts.stacked_bar(
    axc, XL, ["绿 放行", "黄 复检", "红 拦下"], TRI,
    colors=[TEAL, YELLOW, RED], hatches=["", "", ""], percent=True,
    value_fmt="{:.0%}", min_label=0.05, bar_width=0.58,
    ylabel="批次占比", xlabel="人为缺失率（MCAR）｜绿 放行 · 黄 复检 · 红 拦下",
    legend=False,
)
for i in x:
    axc.text(i, 1.020, "FNR %.1f%%" % (d["triage_green_fnr"].iloc[i] * 100),
             fontsize=7.0, color=TEAL, ha="center", va="bottom")
axc.set_ylim(0, 1.0)
charts.panel_tag(axc, "c", dx=-0.135, dy=1.115)

# ----------------------------------------------------------------- (d) 批次区间
dims = [h["dim"] for h in hl]
pred = np.array([h["pred"] for h in hl], float)
lo = np.array([h["lower"] for h in hl], float)
hi = np.array([h["upper"] for h in hl], float)
tru = np.array([h["true"] for h in hl], float)
cov = [bool(h["covered"]) for h in hl]
pos = np.arange(len(dims))[::-1]

for k, i in enumerate(pos):
    j = len(dims) - 1 - k
    axd.plot([lo[j], hi[j]], [i, i], color=NAVY if cov[j] else RED, lw=1.1, zorder=2,
             solid_capstyle="round")
    axd.scatter([pred[j]], [i], s=20, facecolor=NAVY if cov[j] else RED,
                edgecolor="white", lw=0.5, zorder=3)
    axd.scatter([tru[j]], [i], s=22, marker="D", facecolor="white",
                edgecolor=INK, lw=0.8, zorder=4)

axd.axvline(0, color=MIST, lw=0.8, ls=(0, (3, 2)), zorder=1)
axd.set_yticks(pos, dims)
axd.set_ylim(-0.6, len(dims) - 0.4)
axd.set_xlabel("标准化感官评分（预测区间 vs 真值）")
axd.tick_params(axis="y", length=0, labelsize=7.8)
charts.y_grid(axd, axis="x")
charts.panel_tag(axd, "d", dx=-0.235, dy=1.040)

save(fig, "fig8_q2_conformal_triage")
