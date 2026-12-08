# -*- coding: utf-8 -*-
"""示例 3｜数据图·双联版式：覆盖率曲线 + 分诊构成（真实数据 q2_conformal_calibration.csv）

演示要点
    · 左宽右窄的双联版式：左边讲"结论是否达标"，右边讲"代价由谁承担"。
      共享横轴（缺失率），读者只扫一次 x 轴。
    · 覆盖率类图必须配"名义目标线 + 容差带"，否则读者无法判断 90% 是否被守住。
    · 窄面板（< 5 cm）不要塞 3 条图例；直接把百分比写进色块，
      图例压到顶部一行、字号 7 pt，这是窄面板的极限做法。
    · 构成图用百分比堆叠而非绝对值堆叠：分诊是"每一批里各占多少"的语义。
"""

import numpy as np
import pandas as pd

from _boot import DATA, OUT
from paperfig import charts, style
from paperfig.style import AMBER, INK, MIST, NAVY, RED, SLATE, TEAL, YELLOW

style.setup()

# ----------------------------------------------------------------- 数据
d = pd.read_csv(DATA / "q2" / "q2_conformal_calibration.csv").sort_values("missing_rate")
x = np.arange(len(d))
xl = [f"{v * 100:.0f}%" for v in d["missing_rate"]]
nominal = 0.90

fig = style.figure(16.0, 7.2)
axa, axb = style.panels(
    fig, 1, 2, left=1.55, right=0.40, top=0.55, bottom=1.80,
    wspace=1.95, width_ratios=[2.05, 1.0],
)[0]

# ----------------------------------------------------------------- (a) 覆盖率
axa.axhspan(nominal - 0.02, nominal + 0.02, color=MIST, alpha=0.45, lw=0, zorder=0)
axa.axhline(nominal, color=INK, lw=0.9, ls=(0, (1, 1.8)), zorder=1)
charts.line_band(axa, x, d["marginal_coverage_core40"], label="边际覆盖（Core-40）",
                 color=NAVY, marker="o")
charts.line_band(axa, x, d["marginal_coverage_full50"], label="边际覆盖（Full-50）",
                 color=TEAL, marker="s", ms=3.8)
charts.line_band(axa, x, d["joint_coverage_core40"], label="联合覆盖（Core-40）",
                 color=AMBER, marker="^", ms=3.8)
charts.line_band(axa, x, d["plain_cp_coverage_core40"], label="普通 CP 基线",
                 color=SLATE, marker="o", ms=3.4, ls=(0, (5, 2)), hollow=True)

axa.set_ylim(0.8845, 0.9215)
axa.set_yticks([0.89, 0.90, 0.91, 0.92])
axa.set_xlim(-0.45, len(x) - 0.55)
axa.set_xticks(x, xl)
axa.set_xlabel("人为缺失率")
axa.set_ylabel("覆盖率")
charts.y_grid(axa)

axa.text(len(x) - 0.55, nominal + 0.0016, "名义 90%（±0.02）", fontsize=7.0,
         color=INK, ha="right", va="bottom",
         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
axa.set_xticks(x, xl)

axa.legend(loc="lower left", fontsize=7.2, ncol=1, handlelength=1.6,
           labelspacing=0.32, bbox_to_anchor=(0.008, 0.008), frameon=True,
           facecolor="white", edgecolor="none", framealpha=0.95)
charts.panel_tag(axa, "a", dx=-0.095, dy=1.03)

# ----------------------------------------------------------------- (b) 分诊构成
triage = np.vstack([
    d["triage_green_rate"].to_numpy(),
    d["triage_yellow_rate"].to_numpy(),
    d["triage_red_rate"].to_numpy(),
])
charts.stacked_bar(
    axb, xl, ["绿 放行", "黄 复检", "红 拦下"], triage,
    colors=[TEAL, YELLOW, RED], hatches=["", "", ""], percent=True,
    value_fmt="{:.0%}", min_label=0.05, bar_width=0.58,
    ylabel="分诊占比", xlabel="人为缺失率",
    legend_kw=dict(ncol=3, fontsize=7.0, bbox_to_anchor=(0.5, 1.085),
                   columnspacing=0.55, handlelength=1.0, handletextpad=0.3),
)
charts.panel_tag(axb, "b", dx=-0.30, dy=1.03)

charts.stat_note(
    axa, "阴影 = 名义覆盖率 ±0.02 容差带；灰色虚线 = 普通 CP（未做缺失压测校准）。",
    y=-0.285, fs=7.0,
)

# ----------------------------------------------------------------- 收尾
style.report(fig, "e3_conformal_dashboard")
print(style.save(fig, "e3_conformal_dashboard", outdir=OUT))





