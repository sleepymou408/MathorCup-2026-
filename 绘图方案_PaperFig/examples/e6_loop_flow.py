# -*- coding: utf-8 -*-
"""示例 6｜流程图·判定与回环：缺失压测 → 共形校准 → 判定 → 回环 / 放行 / 放弃

演示要点
    · 框线、箭头、文字全部**纯黑**；颜色只出现在"面"上（浅色填充），不出现在线和字上。
    · 判定菱形必须有且只有两条出边，"是 / 否"写在线的起点旁，不写在菱形里。
    · 回环线走外侧（左），并从"被重做的那一步"接入，而不是接回起点：
      接回起点意味着整条流水线重算，语义不同，评审会问。
    · 回环必须写上限（"≤ 3 轮"），并且**把上限用尽后的出口画出来**（报「未校准」）；
      只写"最多 3 轮"却没有失败出口，是流程图最常见的自相矛盾。
    · 右侧注释框用直角框 + 浅底 + "注："前缀，与流程节点在形状上区分开。
"""

from _boot import OUT
from paperfig import flow, style
from paperfig.style import ACCENT_PALE, BLACK, PAPER, TONES

style.setup()

f = flow.Flow(16.0, 10.8)
X = 7.5
BW, NFS = 5.9, 7.5

F_STEP = "white"   # 处理步骤：统一白底黑字
F_JUDGE = flow.tint(ACCENT_PALE, 0.50)   # 判定/调整：NPG 浅鲑鱼，全图唯一用色

# ---------------------------------------------------------------- 主干
start = f.pill("start", "输入：矩阵 X（**250×231**）与标签 y（Core-40）",
               x=X, y=0.78, w=6.2, h=0.64, fs=7.0, fc=PAPER)
s1 = f.box("s1", "MCAR 压测\n缺失率 **0 / 30 / 50 / 70%**，各重复 **5** 次", x=X, y=1.98,
           w=BW, h=0.92, fs=NFS, fc=F_STEP)
s2 = f.box("s2", "折内插补\n训练折拟合，验证折应用", x=X, y=3.18, w=BW, h=0.92,
           fs=NFS, fc=F_STEP)
s3 = f.box("s3", "多任务训练\n风格分类 · 感官回归 · 缺陷判别", x=X, y=4.38,
           w=BW, h=0.92, fs=NFS, fc=F_STEP)
s4 = f.box("s4", "折外（OOF）预测与共形校准\n**α = 0.10**，分位数取训练折残差", x=X,
           y=5.62, w=BW, h=0.95, fs=NFS, fc=F_STEP)
d1 = f.diamond("d1", "覆盖率 ∈\n[**0.88**, **0.92**]？", x=X, y=7.18, w=4.9, h=1.60,
                fs=7.4, fc=F_JUDGE)
s5 = f.box("s5", "冻结分位数，确定分诊阈值（绿 / 黄 / 红）", x=X, y=8.78,
           w=BW, h=0.86, fs=NFS, fc=F_STEP)
end = f.pill("end", "输出：预警策略与折级证据包", x=X, y=10.15, w=BW, h=0.62,
             fs=7.4, fc=F_STEP)

for a, b in [(start, s1), (s1, s2), (s2, s3), (s3, s4), (s4, d1)]:
    f.arrow(a, b)
f.arrow(d1, s5, label="是", label_dx=0.18, label_ha="left")
f.arrow(s5, end)

# ---------------------------------------------------------------- 否：回环
loop = f.box("loop", "调整 α\n按社区分层重校准", x=2.45, y=7.18, w=3.2,
             h=1.00, fs=7.2, fc=F_JUDGE)
f.arrow(d1, loop, label="否", label_dy=-0.16)
f.path([(2.45, 6.68), (2.45, 5.62), (4.55, 5.62)], label="≤ 3 轮",
       label_dy=-0.12, label_ha="left")

# ---------------------------------------------------------------- 轮次用尽：放弃出口
fail = f.pill("fail", "报「未校准」并终止", x=2.45, y=9.30, w=3.9,
              h=0.62, fs=7.2, fc=PAPER)
f.arrow(loop, fail, label="≥ 3 轮", label_dy=-0.14, label_ha="left")
f.mark(fail.x - fail.w / 2 + 0.42, fail.y - 0.02, "cross", size=0.26)
f.mark(X - BW / 2 + 0.42, end.y - 0.02, "check", size=0.26)

# ---------------------------------------------------------------- 判定准则注释框
f.box("rule", "", x=13.05, y=5.55, w=4.35, h=2.75, kind="rect", fc=PAPER,
      ec=BLACK, lw=0.6)
f.text(11.10, 4.52, "注：判定准则", fs=7.6, color=BLACK, weight="bold",
       family=style.FONT_CJK_BOLD)
f.text(11.10, 5.05, "① 覆盖率达名义值 **±0.02**\n② 未达则调整 α 或按社区分层\n"
                    "③ 最多 **3** 轮，用尽即终止\n④ 宽度不因缺失率显著膨胀",
       fs=7.2, va="top", linespacing=1.55)

# 注释框 → 判定：**引用**关系，用虚线箭头（不是数据流）
f.path([(10.87, 6.92), (10.30, 6.92), (10.30, 7.18), (9.97, 7.18)],
       ls=(0, (2.6, 1.8)), lw=0.6)
f.text(10.36, 6.72, "依据", fs=7.0, ha="left", va="center")

# ---------------------------------------------------------------- 收尾
fig, issues, paths = f.finish("e6_loop_flow", outdir=OUT)
print(f"  流程自检：{'通过' if not issues else issues}")
style.report(fig, "e6_loop_flow")
print(paths)








