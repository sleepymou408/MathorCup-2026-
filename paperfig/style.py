# -*- coding: utf-8 -*-
"""PaperFig · 学术论文统一绘图样式（数据图 / 流程图共用同一套排版基因）。

定位
    一份投稿级图表的"公共基座"：物理尺寸用 cm、字号用 pt、配色只有一组合法值、
    导出固定 PDF + PNG(600 dpi) + SVG。数据图和流程图都从这里取参数，
    因此全文所有图在字体、字号、线宽、颜色上天然一致。

三条硬规则（`check()` 会逐条机器自检）
    1) 图内不放标题 —— 标题归 caption；面板用 a/b/c 角标区分。
    2) 最小字号 >= 7 pt，最细线 >= 0.4 pt —— 300 dpi 印刷仍可辨。
    3) 只允许 PALETTE 内的颜色 —— 灰度打印时仍能靠明度阶梯区分。

用法
    from paperfig import style, charts, flow
    style.setup()
    fig = style.figure(16.0, 6.0)
    ax, = style.panels(fig, 1, 1)
    ...
    style.save(fig, "fig2_xxx", outdir="out")
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.text import Text as _MplText
from matplotlib.lines import Line2D as _MplLine

# --------------------------------------------------------------------------
# 单位换算：全部物理量以 cm / pt 表达，与印刷尺寸一一对应
# --------------------------------------------------------------------------
CM = 1.0 / 2.54          # 1 cm = 0.3937 in
PT = 2.54 / 72.0         # 1 pt = 0.03528 cm


def cm2in(x: float) -> float:
    return float(x) * CM


def in2cm(x: float) -> float:
    return float(x) / CM


# --------------------------------------------------------------------------
# 版面：论文正文栏宽（与本项目 README / 协议 §5.2 的 16.00 cm 一致）
# --------------------------------------------------------------------------
W_SINGLE = 8.0           # 半栏
W_FULL = 16.0            # 通栏
GOLDEN = 0.618
DEFAULT_W, DEFAULT_H = W_FULL, round(W_FULL * GOLDEN, 2)

# --------------------------------------------------------------------------
# 字号（pt）
# --------------------------------------------------------------------------
FS_TICK = 8.5            # 刻度数字
FS_LABEL = 9.5           # 坐标轴标题、图例主条目
FS_LEGEND = 8.5
FS_ANNOT = 8.0           # 图内标注、数值标签
FS_PANEL = 10.0          # a / b / c 面板角标（加粗）
FS_SMALL = 7.5           # 流程图步骤文字
FS_MIN = 7.0             # 硬下限

# --------------------------------------------------------------------------
# 线宽（pt）
# --------------------------------------------------------------------------
LW_AXIS = 0.8
LW_DATA = 1.25
LW_THIN = 0.8
LW_GRID = 0.5
LW_EDGE = 0.5
LW_MIN = 0.4

# --------------------------------------------------------------------------
# 颜色：两套分工明确的色板
#   · 数据图（图表/散点/热力）—— 鲜艳、饱和，用于"讲数值"
#   · 流程图（方框/泳道/箭头）—— 线条纯黑，填充用暗艳色的浅调，标题用暗艳色块
# 全部色值都在 PALETTE 内，`check()` 会拦截任何越界颜色。
# --------------------------------------------------------------------------
BLACK = "#000000"        # 流程图的框线、箭头、文字：纯黑
INK = "#000000"          # 数据图的坐标轴与文字：纯黑

# —— 数据图主色：鲜艳（蓝 / 红 / 橙 / 青绿 / 紫 / 黄）
NAVY = "#14508C"         # 蓝
RED = "#C1121F"          # 红
AMBER = "#E87400"        # 橙
TEAL = "#00857C"         # 青绿
PURPLE = "#5B3A8E"       # 紫
YELLOW = "#EFB007"       # 黄

# —— 中性
SLATE = "#7C8794"        # 岩灰（基线、次要注释）
MIST = "#D6DCE3"         # 雾灰（网格、容差带）
PAPER = "#F4F7FA"        # 极浅底（注释框、分区带底）
CHIP = "#E8EBEF"         # 标签芯片底（箭头上的"是/否/≤3 轮"），比纸面深一档才看得出是标签
BOLT_FILL = "#FFFF00"    # 闪电填充（纯黄）：只给 f.mark(kind="bolt") 用，不进其他元素

# —— 流程图配色：取自 R 包 ggsci 的期刊色板（NPG / Lancet / AAAS / JCO）
#    NPG = Nature Publishing Group；只用其"深色档"做层标题，浅色档做淡底
GSCI = {
    "npg": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
            "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"],
    "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F",
               "#FDAF91", "#AD002A", "#ADB6B6", "#1B1919"],
    "aaas": ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280",
             "#BB0021", "#5F559B", "#A20056", "#808180", "#1B1919"],
    "jco": ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC",
            "#003C67", "#8F7700", "#3B3B3B", "#A73030"],
}

# 层标题带：取 ggsci 的深色档，明度 < 0.20，保证白色加粗黑体压得住
TONE_BLUE = "#00468B"      # Lancet 深蓝
TONE_TEAL = "#008280"      # AAAS 青绿
TONE_PURPLE = "#631879"    # AAAS 深紫
TONE_RED = "#AD002A"       # Lancet 深红
TONE_BROWN = "#7E6148"     # NPG 棕
TONE_GOLD = "#8F7700"      # JCO 金褐
TONE_GREEN = "#008B45"     # AAAS 绿
TONES = {
    "blue": TONE_BLUE, "teal": TONE_TEAL, "purple": TONE_PURPLE,
    "red": TONE_RED, "brown": TONE_BROWN, "gold": TONE_GOLD, "green": TONE_GREEN,
}

# 流程图的"唯一浅色点缀"：判定菱形用 NPG 浅鲑鱼，仅此一处
ACCENT_PALE = "#F39B7F"

PALETTE = {
    "black": BLACK, "ink": INK,
    "navy": NAVY, "red": RED, "amber": AMBER, "teal": TEAL,
    "purple": PURPLE, "yellow": YELLOW,
    "slate": SLATE, "mist": MIST, "paper": PAPER, "chip": CHIP,
    "bolt_fill": BOLT_FILL,
    "tone_blue": TONE_BLUE, "tone_teal": TONE_TEAL, "tone_purple": TONE_PURPLE,
    "tone_red": TONE_RED, "tone_brown": TONE_BROWN, "tone_gold": TONE_GOLD,
    "tone_green": TONE_GREEN, "accent_pale": ACCENT_PALE,
}

# 类别序列：颜色 + 线型/填充 + 标记，三重冗余 —— 黑白印刷也不丢信息
SERIES_COLORS = [NAVY, RED, AMBER, TEAL, PURPLE, YELLOW, SLATE, MIST]
SERIES_HATCH = ["", "///", "...", "\\\\", "xx", "..", "", ""]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "."]
SERIES_LINES = ["-", "--", "-.", ":", "-", "--", "-", "-"]

# 顺序色标（热力图/密度）：白 -> 鲜蓝 -> 深蓝
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "paper_seq", ["#FFFFFF", "#DCE7F2", "#9FBFDC", "#4C7FB0", "#1B4A7A", "#0E2E4F"]
)
# 发散色标（残差/相关/Δ）：红 <- 白 -> 青绿，零值固定为白
CMAP_DIV = LinearSegmentedColormap.from_list(
    "paper_div", ["#8C1120", "#C1121F", "#EFC6C8", "#FFFFFF",
                  "#B9D8D5", "#00857C", "#04453F"]
)

# --------------------------------------------------------------------------
# 字体：西文 Times New Roman + 中文宋体 SimSun（逐字回退，mpl >= 3.6 原生支持）
# --------------------------------------------------------------------------
FONT_LATIN = "Times New Roman"
FONT_CJK = "SimSun"
FONT_CJK_BOLD = "SimHei"     # 只用于流程图"层标题"：白字加粗，靠描边模拟加粗
_MATH_RM = FONT_LATIN
_FONT_FILES = (
    "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/timesi.ttf", "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)

_READY = False


def setup(*, base_scale: float = 1.0, use_grid: bool = False, verbose: bool = False) -> None:
    """安装全局样式。幂等，可在每个脚本开头直接调用。

    base_scale  : 整体字号缩放（8.0 cm 半栏图可用 0.95，通栏用 1.0）
    use_grid    : 是否默认打开网格（本方案默认关闭：学术图靠刻度与数据线，不靠网格）
    """
    global _READY
    for path in _FONT_FILES:
        if os.path.exists(path):
            try:
                font_manager.fontManager.addfont(path)
            except Exception:      # 字体损坏不应阻断绘图
                pass

    s = float(base_scale)
    rc = {
        # ---- 字体与数学
        "font.family": [FONT_LATIN, FONT_CJK],
        "font.serif": [FONT_LATIN, FONT_CJK],
        "font.sans-serif": [FONT_LATIN, FONT_CJK],
        "mathtext.fontset": "custom",
        "mathtext.rm": _MATH_RM,
        "mathtext.it": f"{_MATH_RM}:italic",
        "mathtext.bf": f"{_MATH_RM}:bold",
        "axes.unicode_minus": False,
        # ---- 字号
        "font.size": FS_TICK * s,
        "axes.titlesize": FS_LABEL * s,
        "axes.labelsize": FS_LABEL * s,
        "xtick.labelsize": FS_TICK * s,
        "ytick.labelsize": FS_TICK * s,
        "legend.fontsize": FS_LEGEND * s,
        "figure.titlesize": FS_LABEL * s,
        # ---- 线条
        "axes.linewidth": LW_AXIS,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "xtick.major.width": LW_AXIS,
        "ytick.major.width": LW_AXIS,
        "xtick.minor.width": LW_AXIS * 0.8,
        "ytick.minor.width": LW_AXIS * 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": LW_DATA,
        "lines.markersize": 4.2,
        "patch.linewidth": LW_EDGE,
        "hatch.linewidth": 0.45,   # 纹理线要细：粗了会变成波点，压过数据本身
        # ---- 图例
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "legend.borderaxespad": 0.2,
        # ---- 网格
        "axes.grid": bool(use_grid),
        "grid.color": MIST,
        "grid.linewidth": LW_GRID,
        "grid.alpha": 1.0,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        # ---- 颜色与循环
        "axes.prop_cycle": mpl.cycler(color=SERIES_COLORS),
        # ---- 画布与导出
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "standard",     # 固定画布，版面可预测；tight 会让各图宽度不一
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,             # TrueType 内嵌：矢量可编辑、字体不丢
        "ps.fonttype": 42,
        "svg.fonttype": "path",         # SVG 转路径：换机器不变形
        "figure.autolayout": False,
        "path.simplify": False,         # 保留真实数据点，避免曲线被"简化"出伪拐点
    }
    plt.rcParams.update(rc)
    _READY = True
    if verbose:
        print(f"[paperfig] style ready: {FONT_LATIN} + {FONT_CJK}, basis {W_FULL} cm")


def _ensure() -> None:
    if not _READY:
        setup()


# --------------------------------------------------------------------------
# 建图与版式
# --------------------------------------------------------------------------
def figure(width_cm: float = DEFAULT_W, height_cm: float = DEFAULT_H, **kw) -> plt.Figure:
    """按物理尺寸建图：figure(16.0, 6.0) 得到 16 cm × 6 cm 的成图。"""
    _ensure()
    return plt.figure(figsize=(cm2in(width_cm), cm2in(height_cm)), **kw)


def panels(fig: plt.Figure, nrows: int = 1, ncols: int = 1, *,
           left: float = 1.35, right: float = 0.30, top: float = 0.35, bottom: float = 1.05,
           wspace: float = 1.20, hspace: float = 0.95,
           width_ratios=None, height_ratios=None, sharex=False, sharey=False):
    """用 cm 指定页边距与面板间距，返回 axes 数组（尺寸可预测，不靠 tight_layout 试凑）。

    参数均为 cm：left/right/top/bottom 为图内留白，wspace/hspace 为面板间隙。
    """
    _ensure()
    w_cm, h_cm = in2cm(fig.get_size_inches()[0]), in2cm(fig.get_size_inches()[1])
    gap_w, gap_h = float(wspace), float(hspace)
    aw = max((w_cm - left - right - (ncols - 1) * gap_w) / ncols, 0.5)
    ah = max((h_cm - top - bottom - (nrows - 1) * gap_h) / nrows, 0.5)
    gs = fig.add_gridspec(
        nrows, ncols,
        left=left / w_cm, right=1.0 - right / w_cm,
        top=1.0 - top / h_cm, bottom=bottom / h_cm,
        wspace=gap_w / aw, hspace=gap_h / ah,
        width_ratios=width_ratios, height_ratios=height_ratios,
    )
    axes = gs.subplots(sharex=sharex, sharey=sharey, squeeze=False)
    return axes


# --------------------------------------------------------------------------
# 灰度与对比度（配色合法性的量化依据）
# --------------------------------------------------------------------------
def luminance(color) -> float:
    """返回 sRGB 相对明度 0–1（用于灰度打印可读性评估）。"""
    r, g, b = to_rgb(color)
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast_text(bg, dark=INK, light="white", thresh: float = 0.32) -> str:
    """深底白字 / 浅底黑字：热力图数字与色块叠字的自动取色。"""
    return light if luminance(bg) < thresh else dark


def gray_safe(colors, min_step: float = 0.045) -> bool:
    """一组颜色按明度排序后相邻差是否都 >= min_step（灰度打印可分）。"""
    ls = sorted(luminance(c) for c in colors)
    return all(b - a >= min_step for a, b in zip(ls, ls[1:]))


# --------------------------------------------------------------------------
# 导出
# --------------------------------------------------------------------------
def save(fig: plt.Figure, name: str, outdir: str | os.PathLike = "out",
         formats=("pdf", "png", "svg"), dpi: int | None = None,
         close: bool = True) -> dict:
    """按固定规格导出：PDF（投稿/矢量）+ PNG（Word/预览，600 dpi）+ SVG（可再编辑）。"""
    _ensure()
    if dpi is None:
        dpi = int(os.environ.get("PAPERFIG_DPI", 600))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(name).with_suffix("")
    paths = {}
    for fmt in formats:
        p = out / f"{stem}.{fmt}"
        # 不用 bbox_inches="tight"：版面由 cm 边距决定，导出必须与设计尺寸逐像素一致
        fig.savefig(p, format=fmt, dpi=dpi if fmt == "png" else None,
                    facecolor="white")
        paths[fmt] = str(p)
    if close:
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------
# 自检：把"好看"变成可执行断言
# --------------------------------------------------------------------------
def check(fig: plt.Figure, name: str = "figure", *, strict: bool = False) -> list[str]:
    """检查一张图是否满足本方案的硬规则，返回问题清单（空 = 通过）。

    检查项：最小字号、最细线宽、成图宽度、图内标题、颜色合法性、数据是否被裁掉。
    """
    issues: list[str] = []

    # 1) 字号
    small = []
    for t in fig.findobj(_MplText):
        if not t.get_visible() or not str(t.get_text()).strip():
            continue
        fs = t.get_fontsize()
        if fs < FS_MIN - 1e-6:
            small.append((round(float(fs), 2), str(t.get_text())[:18]))
    if small:
        small.sort()
        issues.append(f"字号 < {FS_MIN} pt 共 {len(small)} 处（最小 {small[0][0]} pt：{small[0][1]!r}）")

    # 2) 线宽
    thin = []
    for ln in fig.findobj(_MplLine):
        if not ln.get_visible():
            continue
        lw = ln.get_linewidth()
        if lw is not None and 0 < lw < LW_MIN - 1e-6:
            thin.append(round(float(lw), 2))
    if thin:
        issues.append(f"线宽 < {LW_MIN} pt 共 {len(thin)} 条（最小 {min(thin)} pt）")
    for ax in fig.axes:
        for sp in ax.spines.values():
            lw = sp.get_linewidth()
            if 0 < lw < LW_MIN - 1e-6:
                issues.append(f"坐标轴脊线过细：{lw} pt")
                break

    # 3) 尺寸（投稿系统要求 7–17 cm 之间的通栏或半栏）
    w_cm = in2cm(fig.get_size_inches()[0])
    h_cm = in2cm(fig.get_size_inches()[1])
    if not (7.0 <= w_cm <= 17.0):
        issues.append(f"成图宽度 {w_cm:.2f} cm 超出 7–17 cm（半栏/通栏规范）")
    if not (2.5 <= h_cm <= 14.0):
        issues.append(f"成图高度 {h_cm:.2f} cm 超出 2.5–14 cm（单页可容纳）")

    # 4) 图内标题
    for i, ax in enumerate(fig.axes):
        ttl = ax.get_title()
        if ttl and ttl.strip():
            issues.append(f"axes[{i}] 存在图内标题 {ttl[:20]!r}：学术图标题应写入 caption")

    # 5) 颜色合法性（只允许调色板 + 白/黑/灰阶中间量）
    allowed = {c.lower() for c in PALETTE.values()} | {"#ffffff", "#000000"}
    bad = []
    for ln in fig.findobj(_MplLine):
        c = ln.get_color()
        if isinstance(c, str) and c.startswith("#") and c.lower() not in allowed:
            bad.append(c)
    for pt in fig.findobj(mpl.patches.Patch):
        fc = pt.get_facecolor()
        if fc is not None and len(fc) == 4:
            hexc = mpl.colors.to_hex(fc)
            if hexc.lower() not in allowed and fc[3] > 0.01:
                bad.append(hexc)
    bad = sorted(set(bad))
    if bad:
        issues.append(f"出现调色板外的颜色：{bad[:6]}")

    # 6) 数据裁切
    for i, ax in enumerate(fig.axes):
        data_children = [ln for ln in ax.lines if ln.get_visible()]
        limits = ax.get_xlim(), ax.get_ylim()
        for ln in data_children:
            xd, yd = ln.get_xdata(), ln.get_ydata()
            if len(xd) == 0:
                continue
            try:
                xs, ys = np.asarray(xd, float), np.asarray(yd, float)
            except Exception:
                continue
            if xs.size and np.isfinite(xs).any():
                lo, hi = limits[0]
                if np.nanmin(xs) < min(lo, hi) - 1e-9 or np.nanmax(xs) > max(lo, hi) + 1e-9:
                    if not ln.get_clip_on():
                        issues.append(f"axes[{i}] 数据点越出坐标范围且未裁剪")
                    break

    if strict and issues:
        raise AssertionError(f"{name} 未通过样式自检：\n  - " + "\n  - ".join(issues))
    return issues


def report(fig: plt.Figure, name: str = "figure") -> None:
    """打印自检结果（示例脚本统一调用，作为"图已合规"的机器证据）。"""
    issues = check(fig, name)
    w_cm = in2cm(fig.get_size_inches()[0])
    h_cm = in2cm(fig.get_size_inches()[1])
    if not issues:
        print(f"  [OK] {name}: {w_cm:.2f} × {h_cm:.2f} cm，样式自检 6/6 通过")
    else:
        print(f"  [!!] {name}: {w_cm:.2f} × {h_cm:.2f} cm")
        for it in issues:
            print(f"       - {it}")


# numpy 只在自检里用到，延迟导入避免影响导入速度
import numpy as np  # noqa: E402  (放在文件末尾，保持上方常量区整洁)






