# -*- coding: utf-8 -*-
"""示例 5｜流程图·技术路线：外框 + 三层 + 层内两组

混搭规则（每处都有语义，不是装饰）：
    · **虚线外框**（整图）= 这是一个框架，不是一步流程；
    · **虚线层框** + ggsci 色标题条 = 三层；层内再套**虚线组框** = 两问并行；
    · **实线矩形** = 会执行的一步；**圆角矩形** = 输入（数据源）；
    · **实线箭头** = 主数据流；**圆点** = 分支点（分叉不再凭空出现）；
    · **虚线括号 + 小字** = 两链共用的口径（不是数据流，所以不画箭头）。
    · 组框不写标题：能靠位置与图注读懂，就不在框里再叠一层字（衬线小字挤在框内最显乱）。
    · 下方不放图例：线型含义写进 caption，图面只留内容。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import BLACK, TONES

style.setup()

f = flow.Flow(16.0, 12.0)

T_DATA, T_METHOD, T_OUT = TONES["blue"], TONES["teal"], TONES["gold"]
CX = (3.85, 8.0, 12.15)          # 三列中心

# ---------------------------------------------------------------- 外框（虚线）
f.box("frame", "", x=8.0, y=5.95, w=15.50, h=11.40, lw=0.8, dash=True, zorder=0.4)

# ---------------------------------------------------------------- ① 数据层
f.band(0.45, 0.50, 15.10, 2.40, label="① 数据基础与治理", tone=T_DATA)
dy = 1.98
a1 = f.box("a1", "附件 1–8\n231 化学维 · 50 感官维", x=CX[0], y=dy, w=3.50,
           h=1.35, fs=7.2, kind="round")
a2 = f.box("a2", "审计与对齐\n主键 beer（1–250）\nLOD 缺失 6 807 处", x=CX[1], y=dy,
           w=4.00, h=1.35, fs=7.2, kind="round")
a3 = f.box("a3", "尺度三态\nlog10 / offset / 原表\n三套并列", x=CX[2], y=dy,
           w=3.50, h=1.35, fs=7.2, kind="round")
f.arrow(a1, a2, route="straight")
f.arrow(a2, a3, route="straight")

# ---------------------------------------------------------------- ② 方法层
f.band(0.45, 3.10, 15.10, 5.80, label="② 方法层：两问并行", tone=T_METHOD)
f.text(15.35, 3.40, "统一 3×5 折协议（seed 2026）", fs=7.0, color="white",
       ha="right", va="center")

G1 = f.box("g1", "", x=CX[0], y=6.45, w=6.55, h=4.00, dash=True, lw=0.7, zorder=1.2)
G2 = f.box("g2", "", x=CX[2], y=6.45, w=6.55, h=4.00, dash=True, lw=0.7, zorder=1.2)

Q1 = [("q1a", "化学位移评估\n低/无醇 vs 全样本对照"),
      ("q1b", "风格匹配（6 大类）\n贝叶斯后验 + 马氏距离"),
      ("q1c", "SHAP 中介分析\nCore-40 维度归因")]
Q2 = [("q2a", "缺失压测\n**0 / 30 / 50 / 70%** · MCAR×**5**"),
      ("q2b", "多源融合模型\n**6** 组消融 + 共形校准"),
      ("q2c", "分诊策略\n绿放行 / 黄复检 / 红拦下")]
ys = [5.04, 6.45, 7.86]
made = {}
for i, ((n1, t1), (n2, t2)) in enumerate(zip(Q1, Q2)):
    made[n1] = f.box(n1, t1, x=CX[0], y=ys[i], w=5.55, h=0.88, fs=7.2)
    made[n2] = f.box(n2, t2, x=CX[2], y=ys[i], w=5.55, h=0.88, fs=7.2)
for chain in (Q1, Q2):
    for k in range(2):
        f.arrow(made[chain[k][0]], made[chain[k + 1][0]])

# ① → ②：主干下探、分支点画圆点、过标题带断线
f.path([(8.00, dy + 0.675), (8.00, 3.00), (CX[0], 3.00), (CX[0], 3.10)], head="")
f.path([(8.00, dy + 0.675), (8.00, 3.00), (CX[2], 3.00), (CX[2], 3.10)], head="")
f.path([(CX[0], 3.70), (CX[0], 4.45)])
f.path([(CX[2], 3.70), (CX[2], 4.45)])
f.dot(8.00, 3.00)

# 两链共用口径：虚线括号 + 小字（不是数据流，所以不画箭头）
f.path([(CX[0], 8.45), (CX[0], 8.55), (CX[2], 8.55), (CX[2], 8.45)],
       ls=(0, (2.4, 1.6)), head="", lw=0.6)
f.text(8.0, 8.70, "两链共用：3×5 折划分 · 9 大社区 · 102 条化学规则", fs=7.0,
       ha="center", va="top")

# ---------------------------------------------------------------- ③ 交付层
f.band(0.45, 9.10, 15.10, 2.30, label="③ 交付与评价", tone=T_OUT)
by = 10.50
b1 = f.box("b1", "配方卡\n3 款 × 五大工序", x=CX[0], y=by, w=3.55, h=0.95, fs=7.2)
b2 = f.box("b2", "图 1–7 与证据包\n审计表 · 复现脚本", x=CX[1], y=by, w=3.55,
           h=0.95, fs=7.2)
b3 = f.box("b3", "预警阈值\n覆盖率 / 分诊指标", x=CX[2], y=by, w=3.55, h=0.95, fs=7.2)

f.path([(CX[0], 8.45), (CX[0], 9.10)], head="")          # 过标题带断线
f.path([(CX[0], 9.70), (CX[0], by - 0.525)])
f.path([(CX[2], 8.45), (CX[2], 9.10)], head="")
f.path([(CX[2], 9.70), (CX[2], by - 0.525)])
f.arrow(b1, b2, side=("right", "left"))
f.arrow(b3, b2, side=("left", "right"))

# ---------------------------------------------------------------- 收尾
fig, issues, paths = f.finish("e5_roadmap", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e5_roadmap")
print(paths)
