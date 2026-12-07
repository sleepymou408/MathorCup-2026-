"""
B3  结果图（matplotlib，方案B：白底黑字 + 单一深红强调 + 中性灰阶）

方案B 对"结果图"的口径（与流程图共用同一套视觉规则）：
  · 画布宽度 6.30 in ≈ 16 cm，按论文满栏宽设计，插入时不缩放；
  · 正文 7.5 pt / 轴标签 8 pt / 刻度 7 pt / 图例 6.6 pt —— 比流程图小一号；
  · 中文走黑体、西文与数字走 Times；数学走 STIX（与正文公式同字形）；
  · 白底、黑线、灰阶填充分区；**唯一强调色是深红 #C00000**，
    只用于"本文方法"和"最优值"，绝不用来区分普通类别；
  · 输出 PDF（矢量）+ 300 dpi PNG（Word 用）各一份。

运行：python B3_result.py     （在 examples 目录下）
输出：../out/B3_result.pdf, ../out/B3_result.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 字体
# 关键坑：matplotlib 的 font.family 给"字体列表"并不会做逐字形回退
# （实测 3.10 仍会把缺字打到默认字体上，中文变成方框）。
# 因此这里只用一个**同时含中文与西文字形**的字体：宋体。它的西文是 Times 风格衬线体，
# 与 Word 正文的「宋体 + Times New Roman」观感一致；数学仍走 STIX。
def pick_cjk():
    for path in (r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\simhei.ttf",
                 r"C:\Windows\Fonts\msyh.ttc"):
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            return fm.FontProperties(fname=path).get_name(), path
    return "DejaVu Sans", "(none)"

CJK, CJK_PATH = pick_cjk()

plt.rcParams.update({
    "font.family": CJK,                 # 单一家族：中文 + 西文都由它提供
    "mathtext.fontset": "stix",         # 公式与正文同字形
    "axes.unicode_minus": False,
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,  "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "black", "axes.labelcolor": "black",
    "text.color": "black", "axes.titlecolor": "black",
})

C_RED = "#C00000"      # 唯一强调色
C_INK = "#1A1A1A"      # 主数据
C_GREY = "#8C8C8C"     # 对照/结构
C_LIGHT = "#D9D9D9"    # 柱底/填充

# ---------------------------------------------------------------- 数据（示意值）
rng = np.random.default_rng(20261207)
t = np.arange(96) * 0.25                       # 0.25 h 粒度
base = 38 + 26 * np.exp(-((t - 8.0) ** 2) / 1.15) + 31 * np.exp(-((t - 18.0) ** 2) / 2.0)
demand = base + rng.normal(0, 2.6, size=t.size)
forecast = base + rng.normal(0, 2.0, size=t.size)
half = 4.5 + 1.6 * np.abs(np.sin(np.pi * t / 12))     # 95% 区间半宽

steps = np.array([15, 30, 45, 60])
mae_base = np.array([9.08, 11.45, 13.20, 15.02])      # 最优常数基线
mae_ours = np.array([7.42, 9.05, 10.31, 11.68])       # 本文方法

# ---------------------------------------------------------------- 画布
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(6.30, 2.42), dpi=300,
    gridspec_kw={"width_ratios": [1.95, 1.0], "wspace": 0.28},
)

# ============================ (a) 96 点预测曲线 ============================
ax1.fill_between(t, forecast - half, forecast + half, color=C_LIGHT,
                 alpha=0.55, linewidth=0, label="95% 预测区间")
ax1.plot(t, demand, color=C_INK, linewidth=0.7, label="实测客流")
ax1.plot(t, forecast, color=C_RED, linewidth=0.9, linestyle=(0, (4, 1.6)),
         label="本文方法")

# 峰值标注：只标一个，且用中性灰引线，不与强调色抢注意力
ipk = int(np.argmax(demand))
ax1.annotate(f"峰值 {demand[ipk]:.0f}",
             xy=(t[ipk], demand[ipk]), xytext=(t[ipk] + 1.4, demand[ipk] + 11),
             fontsize=6.6, ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=C_GREY, linewidth=0.5,
                             shrinkA=0, shrinkB=2))

ax1.set_xlim(0, 24)
ax1.set_xticks(range(0, 25, 4))
ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)])
ax1.set_xlabel("时刻")
ax1.set_ylabel("客流量 / 人次$\\cdot$h$^{-1}$")
ax1.set_title("(a) 96 点短时客流预测", loc="left", fontweight="bold", pad=4)
ax1.legend(loc="upper left", frameon=False, handlelength=1.9,
           borderaxespad=0.3, ncol=1)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# ============================ (b) 四档 MAE 对比 ============================
x = np.arange(len(steps))
w = 0.34
ax2.bar(x - w / 2 - 0.01, mae_base, width=w, color="white", edgecolor=C_GREY,
        linewidth=0.6, hatch="///", label="最优常数基线")
ax2.bar(x + w / 2 + 0.01, mae_ours, width=w, color=C_LIGHT, edgecolor=C_INK,
        linewidth=0.6, label="本文方法")

# 最优的一根用深红实心 + 数值标注：全图只有这一处红色块
k = int(np.argmin(mae_ours))
ax2.bar(x[k] + w / 2 + 0.01, mae_ours[k], width=w, color=C_RED,
        edgecolor=C_RED, linewidth=0.6, zorder=3)
ax2.text(x[k] + w / 2 + 0.01, mae_ours[k] + 0.45, f"{mae_ours[k]:.2f}",
         ha="center", va="bottom", fontsize=6.4, color=C_RED, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels([f"{s}" for s in steps])
ax2.set_xlabel("预测步长 / min")
ax2.set_ylabel("MAE / 人次$\\cdot$h$^{-1}$")
ax2.set_title("(b) 四档误差对比", loc="left", fontweight="bold", pad=4)
ax2.set_ylim(0, 18)
ax2.legend(loc="upper left", frameon=False, handlelength=1.6,
           borderaxespad=0.3)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

# tight_layout 遇到带 annotation 的坐标轴会报警，这里用显式边距，尺寸完全可控
fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.175, wspace=0.30)

# ---------------------------------------------------------------- 输出
fig.savefig(os.path.join(OUT, "B3_result.pdf"))
fig.savefig(os.path.join(OUT, "B3_result.png"), dpi=300)
print("saved:", os.path.join(OUT, "B3_result.pdf"))
print("cjk font:", CJK)
