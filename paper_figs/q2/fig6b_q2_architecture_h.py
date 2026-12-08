# -*- coding: utf-8 -*-
"""图 6b｜Q2 三模态融合与共形预警架构（横版：五阶段自左向右）

与竖版（`fig6_q2_architecture.py`）内容一致，只把"层"横过来：
       输入 → 折内补全 → 三专家 → 融合与判定 → 共形分诊
三条通道在横版里变成三行，融合层是跨三行的宽盒，判定菱形在融合列内；
判定"是"经竖总线分发到三个交付件；判定"否"沿下方外侧回环重校准（≤ 3 轮，用尽 ✗ 报未校准）；
黄灯补测沿最下方外侧回填到下一批的模态 1（控制流，实线）。

规范对应
    · 阶段列 = 虚线容器 + 顶部层标题带（band）；列内并列、列间单向（只画水平箭头）；
    · 宽盒接收三路 = 三条水平箭头直接进盒左边；宽盒分发三路 = 竖总线 + 三条水平支线；
    · 回环走容器外侧，标上限并画出上限用尽后的终止出口。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import OUT, flow, style
from paperfig.style import TONES

style.setup()

# ----------------------------------------------------------------- 画布
W, H = 16.0, 7.35
f = flow.Flow(W, H)
NFS = 7.0

R1, R2, R3 = 1.55, 3.15, 4.75          # 三条通道的行中心
BH = 1.20                              # 节点高（容纳 3 行文字）

S1, S2, S3 = (0.60, 2.80), (3.08, 5.28), (5.56, 7.76)
S4, S5 = (8.04, 12.90), (13.40, 15.82)
CX = [(a + b) / 2 for a, b in (S1, S2, S3, S4, S5)]

T1, T2, T3, T4, T5 = (TONES["blue"], TONES["teal"], TONES["purple"],
                      TONES["gold"], TONES["red"])

# ----------------------------------------------------------------- 阶段容器
for (x0, x1), lab, tone in [
    (S1, "① 模态输入", T1), (S2, "② 折内补全", T2), (S3, "③ 三专家", T3),
    (S5, "⑤ 共形分诊", T5),
]:
    f.band(x0, 0.40, x1 - x0, 5.60, label=lab, tone=tone, header=0.50, fs=7.0)
f.band(S4[0], 0.40, S4[1] - S4[0], 6.15, label="④ 融合与校验", tone=T4,
       header=0.50, fs=7.0)

# ----------------------------------------------------------------- 三条通道
d1 = f.box("d1", "模态 1 · 附件 1\n**231** 维谱\n+ LOD 掩码", x=CX[0], y=R1, w=2.20, h=BH, fs=NFS)
d2 = f.box("d2", "模态 2 · 附件 2\nSpearman 图\n**9** 社区", x=CX[0], y=R2, w=2.20, h=BH, fs=NFS)
d3 = f.box("d3", "模态 3 · 附件 3\n**6→24** 评分卡\n父–子门控", x=CX[0], y=R3, w=2.20, h=BH, fs=NFS)

c1 = f.box("c1", "Copula 补全\n解析方差 σ²\n（折内）", x=CX[1], y=R1, w=2.20, h=BH, fs=NFS)
c2 = f.box("c2", "缺失率分桶\n+ 逐维 SVR\n**6** 组树模型", x=CX[1], y=R2, w=2.20, h=BH, fs=NFS)
c3 = f.box("c3", "**6** 语义块\nOOF 岭校正\n父–子门控", x=CX[1], y=R3, w=2.20, h=BH, fs=NFS)

e1 = f.box("e1", "风格专家\nSoftmax 后验\n（**6** 类）", x=CX[2], y=R1, w=2.20, h=BH, fs=NFS)
e2 = f.box("e2", "感官专家\nCore-40\n多输出回归", x=CX[2], y=R2, w=2.20, h=BH, fs=NFS)
e3 = f.box("e3", "缺陷专家\nNoisy-OR\n并集概率", x=CX[2], y=R3, w=2.20, h=BH, fs=NFS)

# ----------------------------------------------------------------- 融合与判定
fus = f.box("fus", "多任务融合\n+ EB 收缩\n+ 证据约束\n**9** 社区\n**102** 规则",
            x=9.02, y=3.15, w=1.80, h=4.10, fs=NFS)
q = f.diamond("q", "覆盖 ≥ **90%**\nFNR ≤ **3%**", x=11.55, y=3.15,
              w=2.70, h=2.30, fs=7.0)

# ----------------------------------------------------------------- 交付件
o1 = f.box("o1", "RAPS 风格集合\nα = **0.10**\n覆盖 **90%**", x=CX[4], y=R1, w=2.36, h=BH, fs=NFS)
o2 = f.box("o2", "Mondrian\n三色分诊\n绿 / 黄 / 红", x=CX[4], y=R2, w=2.36, h=BH, fs=NFS)
o3 = f.box("o3", "批次区间\n+ 补测推荐\n黄灯 **Top-3**", x=CX[4], y=R3, w=2.36, h=BH, fs=NFS)

# ----------------------------------------------------------------- 主数据流
for a, b in ((d1, c1), (d2, c2), (d3, c3), (c1, e1), (c2, e2), (c3, e3)):
    f.arrow(a, b)
for e in (e1, e2, e3):
    f.arrow(e, fus, side=("right", "left"))
f.arrow(fus, q, side=("right", "left"))

# 判定"是"：右行 → 竖总线（分叉点）→ 三条水平支线
BUS_X = 13.16
f.path([(q.box[2], 3.15), (BUS_X, 3.15)], head="")
f.dot(BUS_X, 3.15)
f.path([(BUS_X, R1), (BUS_X, R3)], head="")
for r in (R1, R2, R3):
    f.path([(BUS_X, r), (S5[0] - 0.02, r)])
f.text(13.16, 2.94, "是", fs=7.0, color=flow.BLACK, ha="center", va="bottom", bg=flow.CHIP)
f.mark(12.80, 3.46, kind="check", size=0.24)

# 判定"否"：下方外侧回环（≤ 3 轮），并画出上限用尽后的出口（✗ 报未校准）
LOOP_Y = 5.62
f.path([(11.55, q.box[3]), (11.55, LOOP_Y), (9.02, LOOP_Y), (9.02, fus.box[3])])
f.text(9.55, LOOP_Y + 0.20, "否：扩大 α 重校准（≤ 3 轮）", fs=7.0,
       color=flow.BLACK, ha="center", va="center", bg=flow.CHIP)

f.dot(11.55, LOOP_Y)
f.path([(11.55, LOOP_Y), (11.55, 5.92)])
f.mark(11.55, 5.74, kind="cross", size=0.20)
f.pill("fail", "", x=11.55, y=6.20, w=1.70, h=0.56, fs=7.0)
f.text(11.55, 6.20, "报未校准", fs=7.0, color=flow.BLACK, ha="center", va="center")

# 跨批回填：黄灯补测 → 下一批的模态 1（控制流，实线；走最下方外侧）
RAIL_Y = 7.02
f.path([(o3.x, o3.box[3]), (o3.x, RAIL_Y), (0.32, RAIL_Y), (0.32, R1),
        (d1.box[0], R1)])
f.text(7.30, RAIL_Y, "补测回填（下一批）", fs=7.0, color=flow.BLACK,
       ha="center", va="center", bg=flow.CHIP)

# ----------------------------------------------------------------- 收尾
fig, issues, paths = f.finish("fig6b_q2_architecture_h", outdir=str(OUT))
print("  流程自检：" + ("通过" if not issues else str(issues)))
print("  [OK] fig6b_q2_architecture_h: 16.00 × 7.35 cm")
print("   -> " + ", ".join(Path(p).name for p in paths.values()))
