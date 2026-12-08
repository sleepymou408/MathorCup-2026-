# -*- coding: utf-8 -*-
"""图 6｜Q2 三模态融合与共形预警架构（竖版：五层流程 + 判定回环）

一图一结论
    三份附件沿三条通道进入折内补全与三专家，在融合层合成"风格集合 + 感官区间 + 五缺陷并集概率"，
    再由一次**覆盖达标判定**决定是否交付：不达标就带"扩大 α"重校准（≤ 3 轮，用尽则报未校准），
    达标才进入三色分诊；黄灯批次的 Top-3 补测建议回填到下一批的模态 1。

规范要点（PaperFig §7）
    · 层容器虚线（分组），节点实线（真的会执行的一步）；颜色只上层标题条；
    · 层内并列、层间单向；宽盒分发用"竖→横→三条竖"总线，分叉点画实心圆点；
    · 回环走外侧、标上限、**并画出上限用尽后的出口**（✗ 报未校准）；
    · 回环与跨批回填都是控制流，用实线；只有"可选/异步旁路"才用虚线。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fig_common import OUT, flow, style
from paperfig.style import TONES

style.setup()

# ----------------------------------------------------------------- 画布
W, H = 16.0, 11.65
f = flow.Flow(W, H)
LX, LW, HDR = 0.30, 15.05, 1.18
C = (4.10, 8.10, 12.10)
BW, NFS = 3.55, 7.3

T1, T2, T3, T4, T5 = (TONES["blue"], TONES["teal"], TONES["purple"],
                      TONES["gold"], TONES["red"])

# ----------------------------------------------------------------- ① 三模态输入
f.lane(LX, 0.78, LW, 1.62, label="① 模态输入", tone=T1, header=HDR)
y1 = 1.59
d1 = f.box("d1", "模态 1 · 附件 1\n**231** 维谱 + LOD 掩码", x=C[0], y=y1, w=BW, h=0.90, fs=NFS)
d2 = f.box("d2", "模态 2 · 附件 2\nSpearman 图 · **9** 社区", x=C[1], y=y1, w=BW, h=0.90, fs=NFS)
d3 = f.box("d3", "模态 3 · 附件 3\n**6→24** 父子评分卡", x=C[2], y=y1, w=BW, h=0.90, fs=NFS)

# ----------------------------------------------------------------- ② 折内补全
f.lane(LX, 2.66, LW, 1.62, label="② 折内补全", tone=T2, header=HDR)
y2 = 3.47
c1 = f.box("c1", "Copula 辅助补全\n解析方差 σ²（折内）", x=C[0], y=y2, w=BW, h=0.90, fs=NFS)
c2 = f.box("c2", "缺失率分桶 + 逐维 SVR\n**6** 组树模型按桶择优", x=C[1], y=y2, w=BW, h=0.90, fs=NFS)
c3 = f.box("c3", "**6** 语义块 OOF 岭校正\n父–子门控（只在本折）", x=C[2], y=y2, w=BW, h=0.90, fs=NFS)

# ----------------------------------------------------------------- ③ 三专家
f.lane(LX, 4.54, LW, 1.62, label="③ 三专家", tone=T3, header=HDR)
y3 = 5.35
e1 = f.box("e1", "风格专家\nSoftmax 后验（**6** 类）", x=C[0], y=y3, w=BW, h=0.90, fs=NFS)
e2 = f.box("e2", "感官专家\nCore-40 多输出回归", x=C[1], y=y3, w=BW, h=0.90, fs=NFS)
e3 = f.box("e3", "缺陷专家\nNoisy-OR 并集概率", x=C[2], y=y3, w=BW, h=0.90, fs=NFS)

# ----------------------------------------------------------------- ④ 融合与校验
f.lane(LX, 6.42, LW, 2.80, label="④ 融合与校验", tone=T4, header=HDR)
fus = f.box("fus", "多任务融合 + EB 收缩与证据约束（**9** 社区 · **102** 条规则）",
            x=8.10, y=6.98, w=9.40, h=0.90, fs=NFS)
q = f.diamond("q", "联合覆盖 ≥ **90%**\n且绿区 FNR ≤ **3%**？", x=8.10, y=8.45,
              w=4.90, h=1.05, fs=7.2)

# ----------------------------------------------------------------- ⑤ 共形与分诊
f.lane(LX, 9.77, LW, 1.62, label="⑤ 共形分诊", tone=T5, header=HDR)
y5 = 10.58
o1 = f.box("o1", "RAPS 风格集合\nα = **0.10**，覆盖 **90%**", x=C[0], y=y5, w=BW, h=0.90, fs=NFS)
o2 = f.box("o2", "Mondrian 三色分诊\n绿放行 / 黄复检 / 红拦下", x=C[1], y=y5, w=BW, h=0.90, fs=NFS)
o3 = f.box("o3", "批次区间 + 补测推荐\n黄灯 **Top-3** 化合物", x=C[2], y=y5, w=BW, h=0.90, fs=NFS)

# ----------------------------------------------------------------- 层间主数据流
for a, b in ((d1, c1), (d2, c2), (d3, c3), (c1, e1), (c2, e2), (c3, e3)):
    f.arrow(a, b)
for e in (e1, e2, e3):
    f.arrow(e, fus, side=("bottom", "top"))
f.arrow(fus, q, side=("bottom", "top"))

# 判定"是"：下行 → 分叉点 → 总线 → 三条支线
bus_y = 9.50
f.path([(8.10, q.box[3]), (8.10, bus_y)], head="")
f.dot(8.10, bus_y)
f.path([(C[0], bus_y), (C[2], bus_y)], head="")
for k in range(3):
    f.path([(C[k], bus_y), (C[k], y5 - 0.90 / 2 + 0.02)])
f.text(8.32, 9.30, "是", fs=7.2, color=flow.BLACK, ha="left", va="center")
f.mark(7.84, 9.30, kind="check", size=0.28)

# 判定"否"：外侧回环（≤ 3 轮，实线），并画出上限用尽后的出口（✗ 报未校准）
LOOP_X = 13.35
f.path([(q.box[2], 8.45), (LOOP_X, 8.45)], head="")
f.path([(LOOP_X, 8.45), (LOOP_X, 6.98)], head="")
f.path([(LOOP_X, 6.98), (12.80, 6.98)])
f.text(11.95, 8.59, "否：扩大 α 重校准（≤ 3 轮）", fs=7.0, color=flow.BLACK,
       ha="center", va="center", bg=flow.CHIP)

f.dot(LOOP_X, 8.10)
f.path([(LOOP_X, 8.10), (13.95, 8.10)])
f.mark(13.66, 8.10, kind="cross", size=0.21)
f.pill("fail", "", x=14.60, y=8.10, w=1.30, h=0.62, fs=7.0)
f.text(14.60, 8.10, "报未校准", fs=7.0, color=flow.BLACK, ha="center", va="center")

# 跨批回填：黄灯补测 → 下一批的模态 1（控制流，实线；走层外的右侧通道）
ASY_X = 15.55
f.path([(o3.box[2], y5), (ASY_X, y5), (ASY_X, 0.40), (C[0], 0.40)], head="")
f.path([(C[0], 0.40), (C[0], d1.box[1])])
f.text(9.30, 0.40, "补测回填（下一批）", fs=7.0, color=flow.BLACK,
       ha="center", va="center", bg=flow.CHIP)

# ----------------------------------------------------------------- 收尾
fig, issues, paths = f.finish("fig6_q2_architecture", outdir=str(OUT))
print("  流程自检：" + ("通过" if not issues else str(issues)))
print("  [OK] fig6_q2_architecture: 16.00 × 11.65 cm")
print("   -> " + ", ".join(Path(p).name for p in paths.values()))
