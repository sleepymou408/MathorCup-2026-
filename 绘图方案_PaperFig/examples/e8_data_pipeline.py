# -*- coding: utf-8 -*-
"""示例 8｜流程图·横向数据治理管线（含判定、旁路合并、留痕收集）

与 e5/e6/e7 的区别：**横向主线 + 一处判定 + 一条旁路回流 + 一条留痕收集线**。
演示的句式：
    · 横向管线：主流程一律左→右，读者不需要来回找起点；
    · 菱形只有两条出边（是 / 否），"是"走下方旁路，并入下一步；
    · 旁路并入时用圆点 + 竖直汇入，避免两条线在同一高度并排；
    · 虚线框 = 产物/档案（审计表），用**点线**收集各步的留痕（不是数据流）。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import BLACK, CHIP, TONES

style.setup()

f = flow.Flow(16.0, 6.9)
T = TONES["blue"]

f.box("frame", "", x=8.0, y=3.25, w=15.50, h=6.10, lw=0.8, dash=True, zorder=0.4)

Y = 1.95
W, H = 2.20, 0.95
s1 = f.box("s1", "附件 1–8\n化学 / 感官", x=1.85, y=Y, w=W, h=H, fs=7.2, kind="round")
s2 = f.box("s2", "主键对齐\nbeer 1–250", x=4.35, y=Y, w=W, h=H, fs=7.2)
d1 = f.diamond("d1", "LOD = −1.8178？", x=6.85, y=Y, w=2.10, h=1.40, fs=7.0)
s3 = f.box("s3", "尺度三态\n（三套并列）", x=9.55, y=Y, w=W, h=H, fs=7.2)
s4 = f.box("s4", "折内插补\n训练折拟合", x=11.85, y=Y, w=W, h=H, fs=7.2)
s5 = f.box("s5", "建模矩阵\n250 × 231", x=14.35, y=Y, w=W, h=H, fs=7.2, kind="round")

f.arrow(s1, s2, route="straight")
f.arrow(s2, d1, route="straight")
f.arrow(d1, s3, side=("right", "left"), route="straight", label="否", label_dy=-0.22,
        label_ha="center")
f.arrow(s3, s4, route="straight")
f.arrow(s4, s5, route="straight")

# 是：下探到"删失标记"，再并入尺度变换
by = 3.85
c1 = f.box("c1", "删失标记\n6 807 处", x=6.85, y=by, w=W, h=0.85, fs=7.2)
f.arrow(d1, c1, label="是", label_dx=0.16, label_ha="left")
f.path([(6.85 + W / 2, by), (9.55, by), (9.55, Y + H / 2 + 0.05)])
f.dot(9.55, by)
f.mark(c1.x + c1.w / 2 - 0.02, c1.y - c1.h / 2 + 0.02, "bolt", size=0.50,
       pin=True)
f.mark(s5.x + s5.w / 2 - 0.30, s5.y + 0.03, "check", size=0.30)

# 留痕：点线从两步收集到虚线档案框（不是数据流）
ay = 5.45
f.box("audit", "审计表与复现证据：主键冲突 · LOD 6 807 处 · 尺度三态（每步留痕）",
      x=9.30, y=ay, w=12.40, h=0.80, fs=7.0, dash=True, lw=0.7, zorder=1.4)
for xs in (4.35, 11.85):
    f.path([(xs, Y + H / 2 + 0.02), (xs, ay - 0.40)], ls=(0, (1.2, 1.8)),
           lw=0.6)


fig, issues, paths = f.finish("e8_data_pipeline", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e8_data_pipeline")
print(paths)







