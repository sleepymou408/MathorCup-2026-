# -*- coding: utf-8 -*-
"""示例 7｜流程图·分层架构：四层泳道 + 折内/折外边界 + 分发总线

演示要点
    · 每层左侧是一条**暗艳色标题栏 + 白色加粗黑体竖排**；层体是同色 10% 浅底。
    · 框线、箭头、文字全部纯黑：颜色只用来"分区"，不用来"分类"。
    · 分层架构与流程图的区别：层内是"并列模块"，层间是"单向数据流"。
      所以层内不画横向箭头（那是序列），层间只画竖向箭头（那是流向）。
    · 把一个宽盒（融合层）向下分发到三个下游模块时，用"总线"：
      一条竖线 → 一条横线 → 三条竖线；不要画三条斜线。
    · 方框与泳道边界、方框与方框之间至少留 0.25 cm，否则印刷后两条线会粘住。
    · 层名里直接写明"折内训练"，把防泄露约束写在图上，比写在正文里更可靠。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import TONES

style.setup()

f = flow.Flow(16.0, 10.2)
LX, LW = 0.35, 15.30          # 泳道左边界与总宽
C = (4.0, 8.0, 12.0)          # 三列中心（层内模块与层间箭头共用，保证笔直）
BW, BH, NFS = 3.50, 0.88, 7.3
HDR = 1.25                    # 左侧标题栏宽度

T1, T2, T3, T4 = TONES["blue"], TONES["teal"], TONES["purple"], TONES["gold"]

# ---------------------------------------------------------------- ① 数据层
f.lane(LX, 0.35, LW, 1.88, label="① 数据层", tone=T1, header=HDR)
y1 = 1.40
r1 = [f.box("d1", "附件 1–8\n化学表 · 感官表 · 元数据", x=C[0], y=y1, w=BW, h=BH, fs=NFS),
      f.box("d2", "冻结证据库\n102 条化学规则 · 35 篇文献", x=C[1], y=y1, w=BW, h=BH, fs=NFS),
      f.box("d3", "统一折划分\n3×5 折 · seed 2026", x=C[2], y=y1, w=BW, h=BH, fs=NFS)]

# ---------------------------------------------------------------- ② 特征层
f.lane(LX, 2.45, LW, 1.80, label="② 特征层", tone=T2, header=HDR)
y2 = 3.42
r2 = [f.box("f1", "化学块 231 维\nlog10 / offset / 原表三态", x=C[0], y=y2, w=BW, h=BH, fs=NFS),
      f.box("f2", "感官块 50 维\nCore-40 / Full-50", x=C[1], y=y2, w=BW, h=BH, fs=NFS),
      f.box("f3", "折内插补\n训练折拟合，验证折应用", x=C[2], y=y2, w=BW, h=BH, fs=NFS)]

# ---------------------------------------------------------------- ③ 模型层
f.lane(LX, 4.50, LW, 2.70, label="③ 模型层\n（折内训练）", tone=T3, header=HDR, header_fs=7.0)
y3 = 5.32
r3 = [f.box("m1", "风格专家\n6 大类 Softmax 分类", x=C[0], y=y3, w=BW, h=BH, fs=NFS),
      f.box("m2", "感官专家\nCore-40 多输出回归", x=C[1], y=y3, w=BW, h=BH, fs=NFS),
      f.box("m3", "缺陷专家\n并集风险二分类", x=C[2], y=y3, w=BW, h=BH, fs=NFS)]
fus = f.box("fus", "融合层：多任务加权 + 证据约束（9 社区 · 102 条规则）", x=8.0,
            y=6.50, w=8.6, h=0.86, fs=NFS)

# ---------------------------------------------------------------- ④ 决策层
f.lane(LX, 7.45, LW, 2.15, label="④ 决策层", tone=T4, header=HDR)
y4 = 8.52
r4 = [f.box("o1", "共形区间\nα = 0.10，名义覆盖 90%", x=C[0], y=y4, w=BW, h=BH, fs=NFS),
      f.box("o2", "三色分诊\n绿放行 / 黄复检 / 红拦下", x=C[1], y=y4, w=BW, h=BH, fs=NFS),
      f.box("o3", "预警与配方\n阈值卡 + 反事实配方", x=C[2], y=y4, w=BW, h=BH, fs=NFS)]

# 残差直连（跳连）：绕开专家层，直接进融合层，末端用 ⊕ 求和
f.path([(13.75, 3.42), (14.62, 3.42), (14.62, 6.50), (12.30, 6.50)],
       ls=(0, (3, 2)), lw=0.7)
f.oplus(12.30, 6.50, r=0.135)
f.text(15.02, 4.95, "残差直连", fs=7.0, rotation=90, ha="center", va="center")

# ---------------------------------------------------------------- 层间连线
for k in range(3):
    f.arrow(r1[k], r2[k])
    f.arrow(r2[k], r3[k])
for k in range(3):
    f.arrow(r3[k], fus, side=("bottom", "top"))

bus_y = 7.33
f.path([(8.0, 6.93), (8.0, bus_y)], head="")            # 主干下探
f.path([(C[0], bus_y), (C[2], bus_y)], head="")          # 横向总线
for k in range(3):
    f.path([(C[k], bus_y), (C[k], y4 - BH / 2 + 0.06)])  # 三条支线入决策层

# ---------------------------------------------------------------- 收尾
fig, issues, paths = f.finish("e7_architecture", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e7_architecture")
print(paths)





