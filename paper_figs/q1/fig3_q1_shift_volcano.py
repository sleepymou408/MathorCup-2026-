# -*- coding: utf-8 -*-
"""图 3｜Q1 化学偏移：一场"抽空"，不是"换风格"

一图一结论
    低/无醇相对 C1 全醇对照的 **81 项**显著偏移里，**74 项为下调**，且幅度最大的一整块
    集中在 **C3（酯/硫社区，即初赛 M4；社区 g 中位 −2.57）**；上调项几乎全是"掩蔽比值"
    （醇/酯比、残糖/乙醇）与少数醇类。

面板
    a  火山图：x = Hedges' g，y = −log10(BH q)；四类标记区分 C3 / 其他社区 / 掩蔽比值 / 不显著
    b  社区层汇总：各社区 g 中位数（棒棒糖）＋ 显著项数 / 社区项数

口径
    n = 8 款低/无醇 vs 73 款 C1_Pale_Crisp 全醇；置换检验 2000 次（seed 2026），
    Benjamini–Hochberg 校正；显著 = |g| ≥ 0.8 且 q < 0.05。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import charts, gspec, load, save, style
from paperfig.style import INK, NAVY, RED, SLATE, TEAL

style.setup()

# ----------------------------------------------------------------- 数据
d = load("q1/q1_chemical_shifts.csv")
# 表尾 9 行是"社区层汇总"（community_C0…C8），只用于 b 图的社区中位数，不进火山图，
# 也不参与社区内部的项数统计——否则中位数与 n 会把汇总行当成一项化合物。
d = d[~d["field"].astype(str).str.startswith("community_")].reset_index(drop=True)
G = d["hedges_g"].to_numpy(float)
Q = d["bh_q"].to_numpy(float)
COMM = d["community"].astype(str).to_numpy()
FIELD = d["field"].astype(str).to_numpy()

has_q = np.isfinite(Q) & (Q > 0)
Y = np.full(len(d), np.nan)
Y[has_q] = -np.log10(Q[has_q])

SIG = (np.abs(G) >= 0.8) & (Q < 0.05)
IS_RATIO = np.array([f.startswith("ratio_") for f in FIELD])
IS_C3 = COMM == "C3"

N_SIG = int(np.nansum(SIG))
N_DOWN = int(np.nansum(SIG & (G < 0)))
N_UP = int(np.nansum(SIG & (G > 0)))

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 8.8)
gs = gspec(fig, 1, 2, left=1.80, right=1.35, top=0.75, bottom=1.75,
           wspace=2.20, width_ratios=[2.05, 1.0])
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])

# ----------------------------------------------------------------- (a) 火山图
bg = has_q & ~SIG
axa.scatter(G[bg], Y[bg], s=9, color=SLATE, alpha=0.55, lw=0, zorder=2,
            label="不显著（n = %d）" % int(bg.sum()))
m_other = SIG & ~IS_C3 & ~IS_RATIO
axa.scatter(G[m_other], Y[m_other], s=16, color=TEAL, marker="^", lw=0, zorder=3,
            label="显著 · 其他社区（%d）" % int(m_other.sum()))
m_c3 = SIG & IS_C3
axa.scatter(G[m_c3], Y[m_c3], s=17, color=NAVY, marker="o", lw=0, zorder=4,
            label="显著 · C3 酯/硫社区（%d）" % int(m_c3.sum()))
m_ratio = SIG & IS_RATIO
axa.scatter(G[m_ratio], Y[m_ratio], s=26, color=RED, marker="s", lw=0, zorder=5,
            label="显著 · 掩蔽比值（%d）" % int(m_ratio.sum()))

axa.axvline(0, color=INK, lw=0.8, zorder=1)
axa.axvline(-0.8, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.axvline(0.8, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.axhline(-np.log10(0.05), color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.text(3.95, -np.log10(0.05) + 0.12, "q = 0.05", fontsize=7.0, color=INK,
         ha="right", va="bottom")
axa.text(0.86, 5.02, "|g| = 0.8", fontsize=7.0, color=INK, ha="left", va="bottom")

axa.set_xlim(-6.05, 4.25)
axa.set_ylim(-0.25, 6.05)
axa.set_xticks([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4])
axa.set_xlabel("Hedges' g（低/无醇 − C1 全醇；负值 = 下调）")
axa.set_ylabel("−log10（BH q）")
charts.y_grid(axa)

# 四个强下调项同处一条水平带，用竖直引线向上错开标注，避免互相压字
ANN = [
    ("ethanol..v.v.", "ethanol", 3.10),
    ("ethyl_acetate", "ethyl_acetate", 3.62),
    ("ethyl_octanoate", "ethyl_octanoate", 4.14),
    ("isoamyl_alcohol", "isoamyl_alcohol", 4.66),
]
idx = {f: i for i, f in enumerate(FIELD)}
for name, disp, ty in ANN:
    i = idx.get(name)
    if i is None or not np.isfinite(Y[i]):
        continue
    axa.plot([G[i], G[i]], [Y[i] + 0.10, ty - 0.14], color=INK, lw=0.5, zorder=6)
    axa.text(G[i], ty, disp, fontsize=7.0, color=INK, ha="center", va="bottom",
             zorder=8)

# 上调侧：掩蔽比值与残糖
for name, disp, dxy, ha in [
    ("ratio_fusel_to_ester", "醇/酯比", (12, 14), "left"),
    ("ratio_residual_sugar_to_ethanol", "残糖/乙醇", (-4, -26), "right"),
    ("GFS", "GFS（残糖）", (-4, -20), "right"),
]:
    i = idx.get(name)
    if i is None or not np.isfinite(Y[i]):
        continue
    axa.annotate(disp, xy=(G[i], Y[i]), xytext=dxy, textcoords="offset points",
                 ha=ha, va="center", fontsize=7.0, color=INK, zorder=8,
                 arrowprops=dict(arrowstyle="-", color=INK, lw=0.6,
                                 shrinkA=1, shrinkB=2))

axa.legend(loc="upper center", bbox_to_anchor=(0.47, 1.005), ncol=2, fontsize=7.2,
           frameon=True, facecolor="white", edgecolor="none", framealpha=0.95,
           handletextpad=0.35, columnspacing=1.1, labelspacing=0.28)
charts.panel_tag(axa, "a", dx=-0.105, dy=1.030)

# ----------------------------------------------------------------- (b) 社区汇总
g = (d.groupby("community")
       .agg(med=("hedges_g", "median"), n=("field", "size"))
       .reset_index())
sig_cnt = d[SIG].groupby("community").size().rename("ns")
g = g.merge(sig_cnt, left_on="community", right_index=True, how="left")
g["ns"] = g["ns"].fillna(0).astype(int)
g = g.sort_values("med", ascending=True).reset_index(drop=True)

order = list(g.index)
vals = g["med"].to_numpy(float)
labs = g["community"].tolist()
cnt = [f"{int(a)}/{int(b)}" for a, b in zip(g["ns"], g["n"])]
cols = [RED if l == "ratio" else (NAVY if v < 0 else TEAL) for l, v in zip(labs, vals)]

for i in order:
    axb.plot([0, vals[i]], [i, i], color=cols[i], lw=1.0, zorder=2)
    axb.scatter([vals[i]], [i], s=30, color=cols[i], lw=0, zorder=3)
axb.axvline(0, color=INK, lw=0.8, zorder=1)
axb.set_yticks(order, labs)
axb.invert_yaxis()
axb.set_xlim(-3.45, 2.25)
axb.set_xticks([-3, -2, -1, 0, 1, 2])
axb.set_ylim(len(order) - 0.4, -1.15)
axb.set_xlabel("社区内 Hedges' g 的中位数")
axb.set_ylabel("社区")
axb.tick_params(axis="y", length=0, labelsize=8.0)
charts.y_grid(axb, axis="x")
ytr = axb.get_yaxis_transform()
for i in order:
    v = vals[i]
    tx = v - 0.10 if v >= 0 else v + 0.10
    axb.text(tx, i, f"{v:+.2f}", ha="right" if v >= 0 else "left", va="center",
             fontsize=7.0, color=INK, zorder=5,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"))
    axb.text(1.035, i, cnt[i], transform=ytr,
             ha="left", va="center", fontsize=7.0, color=SLATE, clip_on=False)
axb.text(1.035, -0.95, "显著/项数", transform=ytr, ha="left", va="center",
         fontsize=7.0, color=SLATE, clip_on=False)
charts.panel_tag(axb, "b", dx=-0.145, dy=1.030)

save(fig, "fig3_q1_shift_volcano")
