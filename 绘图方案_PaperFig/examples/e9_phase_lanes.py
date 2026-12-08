# -*- coding: utf-8 -*-
"""示例 9｜架构图·三相位泳道（训练 / 校准 / 评估）+ 数据分区小图案

与 e7（按"层"切）的区别：这里按**相位**切，回答"同一批数据在三个阶段里各扮演什么角色"。
    · 三条泳道 = 三个相位，左侧 ggsci 标题栏；
    · 每道右侧三个小格 = 数据分区（训 / 校 / 测）：
      **实线格 = 该阶段用到的部分，虚线格 = 不参与**（沿用"实线=会发生"的语义）；
    · 相位之间没有竖直箭头：它们不是流水线，而是同一数据的三次使用，用顺序暗示即可；
    · 点线把小格接到该阶段的最后一步，表示"结果落在这一部分数据上"。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import BLACK, MIST, TONES

style.setup()

f = flow.Flow(16.0, 7.8)

T1, T2, T3 = TONES["blue"], TONES["teal"], TONES["purple"]

f.box("frame", "", x=8.0, y=3.90, w=15.50, h=7.30, lw=0.8, dash=True, zorder=0.4)

LANES = [
    ("train", "① 训练相位", T1, 0.55,
     ["拟合插补器\n训练折内", "训练三专家\n风格 / 感官 / 缺陷", "保存折内模型\n与插补参数"], (1, 0, 0)),
    ("calib", "② 校准相位", T2, 2.85,
     ["计算 OOF 残差\n留出校准子集", "取分位数 $\\hat q$\nα = **0.10**", "冻结阈值\n写入只读配置"], (0, 1, 0)),
    ("eval", "③ 评估相位", T3, 5.15,
     ["OOF 预测\n逐折拼接", "覆盖率 / 区间宽度\n分诊三色占比", "交付指标\nfig5–fig7"], (0, 0, 1)),
]

CZ = (3.60, 6.40, 9.20)          # 三步的列中心
BW, BH = 2.35, 0.85
CX0, CW, CGAP = 11.75, 1.15, 0.06   # 数据分区小格

for name, label, tone, y0, steps, used in LANES:
    f.lane(0.45, y0, 15.10, 2.10, label=label, tone=tone)
    yc = y0 + 1.05
    made = []
    for i, (cx, txt) in enumerate(zip(CZ, steps)):
        made.append(f.box(f"{name}{i}", txt, x=cx, y=yc, w=BW, h=BH, fs=7.0))
    for i in range(2):
        f.arrow(made[i], made[i + 1], route="straight")

    # 数据分区小格：实线 = 本阶段用到，虚线 = 不参与
    for k, on in enumerate(used):
        x = CX0 + k * (CW + CGAP)
        f.box(f"{name}p{k}", ["训", "校", "测"][k],
              x=x + CW / 2, y=yc, w=CW, h=0.55, fs=7.0,
              fc=MIST if on else "white", dash=not on, lw=0.7, zorder=2.5)
    f.path([(CZ[2] + BW / 2, yc), (CX0 - 0.10, yc)], ls=(0, (1.2, 1.8)), lw=0.6)

fig, issues, paths = f.finish("e9_phase_lanes", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e9_phase_lanes")
print(paths)


