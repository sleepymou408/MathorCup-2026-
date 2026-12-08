# -*- coding: utf-8 -*-
"""示例 10｜机制示意：中介效应（X → M → Y）+ 未观测混杂

这一张不是"流程"，而是"关系"：
    · 方框 = 变量（不是步骤），所以**不需要编号、不需要判定**；
    · 直角正交箭头 = 可识别路径（a、b），直接效应 c′ 走水平主线；
    · **曲线虚线箭头** = 未观测混杂（不经过 M 的那条"虚线"），曲线一出，
      读者就知道"这不是流程的一步"；
    · 系数标在箭头旁边，用浅灰芯片垫底，压线不糊。
    · 图里只放名词短语与系数；"控制了什么"写进 caption，不占图面。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import TONES

style.setup()

f = flow.Flow(16.0, 6.4)
T = TONES["blue"]

f.box("frame", "", x=8.0, y=3.20, w=15.50, h=5.90, lw=0.8, dash=True, zorder=0.4)

X = f.box("X", "化学位移\n低/无醇 vs 全样本", x=2.85, y=3.35, w=3.10, h=0.95, fs=7.2,
          kind="round")
M = f.box("M", "风格后验（6 大类）", x=8.00, y=1.55, w=3.40, h=0.90, fs=7.2,
          kind="round")
Y = f.box("Y", "感官缺陷\nCore-40 / Full-50", x=13.15, y=3.35, w=3.10, h=0.95, fs=7.2,
          kind="round")

# a：X → M（上折）；b：M → Y（下折）；c′：X → Y（水平主线）
f.path([(X.x, 3.35 - 0.475), (X.x, 1.55), (M.x - 1.70, 1.55)])
f.path([(M.x + 1.70, 1.55), (Y.x, 1.55), (Y.x, 3.35 - 0.475)])
f.arrow(X, Y, side=("right", "left"), route="straight")

f.text(4.30, 1.72, "a", fs=7.4, ha="left", va="top")
f.text(11.70, 1.72, "b", fs=7.4, ha="right", va="top")
f.text(8.00, 3.50, "c′  直接效应", fs=7.2, ha="center", va="top")

# 未观测混杂：曲线虚线
f.arc(X, Y, side=("bottom", "bottom"), rad=0.28, ls=(0, (3, 2)), lw=0.7,
      label="未观测混杂（设备 / 批次）", label_dy=0.62)

fig, issues, paths = f.finish("e10_mediation", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e10_mediation")
print(paths)





