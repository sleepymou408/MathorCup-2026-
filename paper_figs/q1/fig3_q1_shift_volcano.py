# -*- coding: utf-8 -*-
"""图 3｜Q1 分层粗类内化学偏移：一场集中在 C3 社区的系统性抽空

一图一结论
    在重构后的 C1/C2/C3 基底粗类内执行 10,000 次分层置换检验，235 项（剔除内标）中
    83 项显著偏移（下调 76 / 上调 7），C3 酯/硫社区中位 g = −2.65 居首；
    右侧上调由残糖 GFS 与修复物理量纲后的「残糖/乙醇」「醇/酯比」主导。

面板
    a  火山图：x = 分层 Hedges' g，y = −log10(BH q)；顶部留白置图例，零遮挡标注关键化合物与比值
    b  社区层汇总：各社区中位 Hedges' g（棒棒糖）＋ 显著项数 / 社区项数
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
d = d[~d["field"].astype(str).str.startswith("community_")].copy()
d = d[~d["is_internal_std"].fillna(False).astype(bool)].reset_index(drop=True)
# 优先映射 integration/communities/ 的契约社区标签（C0–C8 + isolated），保持与全局口径一致
_comm_view = Path(__file__).resolve().parents[2] / "integration" / "communities" / "fields.csv"
if _comm_view.exists():
    import pandas as _pd
    _cmap = _pd.read_csv(_comm_view).set_index("field")["community"].to_dict()
    d["community"] = [
        _cmap.get(f, c) if not str(f).startswith("ratio_") else "ratio"
        for f, c in zip(d["field"].astype(str), d["community"].astype(str))
    ]

G = d["hedges_g"].to_numpy(float)
Q = d["bh_q"].to_numpy(float)
COMM = d["community"].astype(str).to_numpy()
FIELD = d["field"].astype(str).to_numpy()

has_q = np.isfinite(Q) & (Q > 0)
Y = np.full(len(d), np.nan)
Y[has_q] = -np.log10(Q[has_q])

SIG = has_q & (np.abs(G) >= 0.8) & (Q < 0.05)
IS_RATIO = np.array([f.startswith("ratio_") for f in FIELD])
IS_C3 = COMM == "C3"

# ----------------------------------------------------------------- 画布
fig = style.figure(16.0, 8.9)
gs = gspec(fig, 1, 2, left=1.75, right=1.35, top=0.75, bottom=1.75,
           wspace=2.15, width_ratios=[2.05, 1.0])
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
axa.text(4.10, -np.log10(0.05) + 0.10, "q = 0.05", fontsize=7.0, color=INK,
         ha="right", va="bottom")
axa.text(-0.92, 0.25, "|g| = 0.8", fontsize=7.0, color=INK, ha="right", va="bottom")

axa.set_xlim(-7.55, 4.30)
axa.set_ylim(-0.22, 5.45)
axa.set_xticks([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4])
axa.set_yticks([0, 1, 2, 3, 4, 5])
axa.set_xlabel("分层粗类内 Hedges' g（低/无醇 − 匹配基底全醇；负值 = 下调）")
axa.set_ylabel("−log10（BH q）")
charts.y_grid(axa)

# 左侧四个强下调项用阶梯引线错开，位于图例下方（y <= 4.35），零遮挡
idx = {f: i for i, f in enumerate(FIELD)}
ANN_LEFT = [
    ("ethanol..v.v.", "ethanol", 3.60, "center"),
    ("ethyl_acetate", "ethyl_acetate", 3.98, "center"),
    ("ethyl_octanoate", "ethyl_octanoate", 4.34, "center"),
    ("isoamyl_alcohol", "isoamyl_alcohol", 3.66, "center"),
]
for name, disp, ty, ha in ANN_LEFT:
    i = idx.get(name)
    if i is None or not np.isfinite(Y[i]):
        continue
    axa.plot([G[i], G[i]], [Y[i] + 0.10, ty - 0.08], color=INK, lw=0.5, zorder=6)
    axa.text(G[i], ty, disp, fontsize=7.0, color=INK, ha=ha, va="bottom", zorder=8)

# 右侧上调项：GFS 往右下引出避开 |g|=0.8 虚线；两个比值向上错开且低于图例底边 (y <= 4.45)
ANN_RIGHT = [
    ("GFS", "GFS（残糖）", (1.85, 2.22), "left"),
    ("ratio_fusel_to_ester", "醇/酯比", (2.00, 3.88), "center"),
    ("ratio_residual_sugar_to_ethanol", "残糖/乙醇", (3.15, 4.25), "center"),
]
for name, disp, (tx, ty), ha in ANN_RIGHT:
    i = idx.get(name)
    if i is None or not np.isfinite(Y[i]):
        continue
    axa.annotate(disp, xy=(G[i], Y[i]), xytext=(tx, ty),
                 ha=ha, va="center", fontsize=7.0, color=INK, zorder=8,
                 arrowprops=dict(arrowstyle="-", color=INK, lw=0.55,
                                 shrinkA=1, shrinkB=3))

# 图例固定在顶部纯净空白带 (y ∈ [4.55, 5.42])，绝不遮挡任何数据点
axa.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=7.0,
           frameon=True, facecolor="white", edgecolor="none", framealpha=0.95,
           handletextpad=0.30, columnspacing=1.0, labelspacing=0.24)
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
axb.set_xlim(-3.55, 2.25)
axb.set_xticks([-3, -2, -1, 0, 1, 2])
axb.set_ylim(len(order) - 0.4, -1.15)
axb.set_xlabel("社区内 Hedges' g 的中位数")
axb.set_ylabel("社区")
axb.tick_params(axis="y", length=0, labelsize=8.0)
charts.y_grid(axb, axis="x")
ytr = axb.get_yaxis_transform()
for i in order:
    v = vals[i]
    tx = v - 0.12 if v >= 0 else v + 0.12
    axb.text(tx, i, f"{v:+.2f}", ha="right" if v >= 0 else "left", va="center",
             fontsize=7.0, color=INK, zorder=5,
             bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))
    axb.text(1.035, i, cnt[i], transform=ytr,
             ha="left", va="center", fontsize=7.0, color=SLATE, clip_on=False)
axb.text(1.035, -0.95, "显著/项数", transform=ytr, ha="left", va="center",
         fontsize=7.0, color=SLATE, clip_on=False)
charts.panel_tag(axb, "b", dx=-0.145, dy=1.030)

save(fig, "fig3_q1_shift_volcano")
