# -*- coding: utf-8 -*-
"""PaperFig · 流程图引擎（在 matplotlib 坐标轴里画，单位 cm，与数据图同一套排版）。

为什么不用 Visio / draw.io / TikZ
    论文里的流程图和数据图必须是"同一双手画的"：同字体、同字号、同线宽、同色。
    把它们放进同一套 matplotlib 参数里，并在 cm 坐标系中排版，可以做到
      · 图的物理尺寸 = 排版尺寸，8 pt 就是纸面 8 pt；
      · 所有图共享 style.py 的字体/颜色/导出规格；
      · 版式是可执行代码，改一句话就重排，不产生"手拖歪了 0.3 mm"的图。

四种基本语汇
    box / diamond / pill · band（分区带）· lane（泳道）· badge（编号圆徽）
    arrow（正交路由 + 自动锚点 + 线上标签）

用法
    f = Flow(16.0, 9.0)                       # 16 cm × 9 cm
    a = f.box("a", "数据审计\\n附件 1–8", x=4.0, y=2.2, w=3.6, h=1.1)
    b = f.diamond("b", "通过?", x=4.0, y=4.2, w=3.2, h=1.5)
    f.arrow(a, b, label="n=250")
    f.arrow(b, a, label="否", side=("left", "left"), bend=1.6)
    f.finish("fig_flow")
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from . import style
from .style import (AMBER, BLACK, BOLT_FILL, CHIP, CM, FS_ANNOT, FS_LABEL, FS_SMALL, INK, MIST,
                    NAVY, PAPER, RED, SLATE, TEAL, TONES, PT, contrast_text)

__all__ = ["Flow", "Node", "wrap_text", "text_em", "tint", "tint_color"]


# --------------------------------------------------------------------------
# 文本度量：按字宽（em）估行宽，用于自动换行与溢出检测
# --------------------------------------------------------------------------
def _char_em(ch: str) -> float:
    if ch == " ":
        return 0.30
    if ch in "iljI.,;:!'|`":
        return 0.28
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.00
    if ch.isupper():
        return 0.66
    if ch.isdigit():
        return 0.52
    return 0.52


def text_em(s: str) -> float:
    """字符串宽度（以 em 为单位，1 em = 当前字号）。"""
    return sum(_char_em(c) for c in s)


def _tokens(s: str):
    """切分为可断行单元：CJK 逐字、西文按词、空格独立。"""
    toks, buf = [], ""
    for ch in s:
        wide = unicodedata.east_asian_width(ch) in ("W", "F")
        if wide or ch in "，。、；：？！（）【】《》“”‘’":
            if buf:
                toks.append(buf)
                buf = ""
            toks.append(ch)
        elif ch == " ":
            if buf:
                toks.append(buf)
                buf = ""
            toks.append(" ")
        else:
            buf += ch
    if buf:
        toks.append(buf)
    return toks


def wrap_text(text: str, max_cm: float, fs: float) -> str:
    """按可用宽度（cm）与字号（pt）自动换行；已有 \\n 视为强制换行。"""
    limit = max(max_cm / (fs * PT), 1.0)
    out = []
    for para in str(text).split("\n"):
        line, cur = [], 0.0
        for tok in _tokens(para):
            w = text_em(tok)
            if cur + w <= limit or not line:
                line.append(tok)
                cur += w
            else:
                out.append("".join(line).rstrip())
                line, cur = ([tok] if tok != " " else []), (w if tok != " " else 0.0)
        out.append("".join(line).rstrip())
    return "\n".join(out)


def n_lines(text: str) -> int:
    return max(1, str(text).count("\n") + 1)


def script_runs(line: str):
    """把一行文字切成"中文段 / 西文段"的连续块，用于逐段设置字体与粗细。"""
    runs: list[list[str]] = []
    for ch in str(line):
        kind = "cjk" if unicodedata.east_asian_width(ch) in ("W", "F") else "lat"
        if runs and runs[-1][0] == kind:
            runs[-1][1] += ch
        else:
            runs.append([kind, ch])
    return runs


def _is_word(txt: str) -> bool:
    """含 ASCII 字母才算"英文"：纯数字（102、0/30/50/70%）默认不加粗。"""
    return any(c.isascii() and c.isalpha() for c in txt)


def bold_segments(line: str):
    """按 `**…**` 切成 (文本, 是否强制加粗)。

    西文由 `_is_word` 自动加粗；**数字与公式按需**由作者用 `**` 显式标出，
    例如 "α = **0.10**"、"[**0.88**, **0.92**]"。只包数值/公式，不要包整句。
    """
    parts = str(line).split("**")
    return [(p, i % 2 == 1) for i, p in enumerate(parts) if p]


_SPACE_CACHE: dict = {}


def _adv_cm(txt: str, fs: float, family: str, weight: str = "normal") -> float | None:
    """用 "前缀 + x" 与 "x" 的宽度差，实测一段文字的真实推进宽度（含首尾空格）。"""
    try:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        fp = FontProperties(family=family, weight=weight, size=fs)
        w1 = TextPath((0, 0), txt + "x", size=fs, prop=fp, usetex=False).get_extents().width
        w0 = TextPath((0, 0), "x", size=fs, prop=fp, usetex=False).get_extents().width
        return (w1 - w0) * PT
    except Exception:
        return None


def run_width_cm(txt: str, fs: float, family=None, weight: str = "normal") -> float:
    """一段文字的横向占位宽度（cm），按"推进宽度"逐字符累加。

    关键：必须**按渲染时的实际字体**分别测量 —— 西文用 Times、全角字用 1 em 步进。
    混在一段里用一个字体测（例如整段按宋体算），空格会被算成 0.5 em（宋体）而不是
    0.25 em（Times），于是每过一处空格就多出 0.25 em 的缝。
    """
    if not txt:
        return 0.0
    total = 0.0
    buf = ""
    kind_now = None

    def _flush() -> None:
        nonlocal total, buf
        if not buf:
            return
        if kind_now == "cjk":
            total += len(buf) * fs * PT
        else:
            w = _adv_cm(buf, fs, style.FONT_LATIN, weight)
            total += w if (w is not None and w > 0) else text_em(buf) * fs * PT
        buf = ""

    for ch in txt:
        kind = "cjk" if unicodedata.east_asian_width(ch) in ("W", "F") else "lat"
        if kind != kind_now:
            _flush()
            kind_now = kind
        buf += ch
    _flush()
    return total


def tint(color, alpha: float = 0.10):
    """同色相浅色填充：只改透明度，不引入调色板以外的色值（自检仍通过）。"""
    return to_rgba(color, alpha)


def tint_color(color, alpha: float = 0.10):
    """泳道标题栏底色。"""
    return to_rgba(color, alpha)


# --------------------------------------------------------------------------
# 节点
# --------------------------------------------------------------------------
@dataclass
class Node:
    name: str
    x: float
    y: float
    w: float
    h: float
    text: str = ""
    kind: str = "rect"                  # rect | round | pill | diamond | ghost
    fs: float = FS_SMALL
    fc: str = "white"
    ec: str = BLACK
    lw: float = 0.8
    tc: str | None = None          # None = 按底色自动取黑/白
    text_w: float | None = None          # 文字可用宽度（cm），默认按形状推导
    dash: bool = False                   # 虚线框（容器用；节点用实线）
    weight: str = "normal"
    zorder: float = 3.0
    extra: dict = field(default_factory=dict)

    # ---- 几何
    @property
    def box(self):
        return (self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2)

    def anchor(self, side: str):
        if side == "top":
            return (self.x, self.y - self.h / 2)
        if side == "bottom":
            return (self.x, self.y + self.h / 2)
        if side == "left":
            return (self.x - self.w / 2, self.y)
        if side == "right":
            return (self.x + self.w / 2, self.y)
        return (self.x, self.y)


# --------------------------------------------------------------------------
# 画布
# --------------------------------------------------------------------------
class Flow:
    def __init__(self, width: float = style.W_FULL, height: float | None = None,
                 *, aspect: float = 9 / 16, fs: float = FS_SMALL,
                 lw: float = 0.8, bg: str = "white", z_base: float = 0.0):
        style._ensure()
        self.W = float(width)
        self.H = float(height) if height is not None else round(self.W * aspect, 2)
        self.fs, self.lw = fs, lw
        self.nodes: dict[str, Node] = {}
        self.warnings: list[str] = []
        self.fig = plt.figure(figsize=(self.W * CM, self.H * CM))
        self.fig.patch.set_facecolor(bg)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(self.H, 0)          # y 向下：排版直觉（自上而下）
        self.ax.set_aspect("equal")
        self.ax.set_axis_off()
        self._z = z_base

    # ---------------- 底层绘制 ----------------
    def _rich(self, x, y, s, *, fs, color, ha="center", va="center",
              linespacing=1.45, zorder=6.0):
        """富文本：**西文自动加粗**（Times Bold），中文保持宋体常规。

        做法：按"中文段 / 西文段"切分，逐段 create → 用渲染器实测像素宽度 → 回填坐标。
        手算宽度靠不住（宋体的空格是 0.5 em、Times 是 0.25 em，混排必出缝），
        实测才是唯一靠谱的方式；matplotlib 本身无法在一段 text 里混排字重。
        """
        if getattr(self, "_renderer", None) is None:
            self.fig.canvas.draw()
            self._renderer = self.fig.canvas.get_renderer()
        cm_per_px = 2.54 / self.fig.dpi          # 图上 1 px 对应多少 cm

        lines = str(s).split("\n")
        lh = fs * linespacing * PT
        n = len(lines)
        y0 = y - (n - 1) * lh / 2 if va == "center" else y
        objs = []
        for i, line in enumerate(lines):
            yy = y0 + i * lh
            items = []
            for seg, forced in bold_segments(line):
                for kind, txt in script_runs(seg):
                    if not txt:
                        continue
                    ascii_only = all(c.isascii() for c in txt)
                    bold = forced or (ascii_only and _is_word(txt))
                    kw = dict(fontsize=fs, color=color, ha="left", va="center",
                              weight="bold" if bold else "normal", zorder=zorder)
                    # 纯 ASCII 段固定用 Times（可加粗）；其余走 rcParams 回退链，
                    # 让 ∈ ① × 这类符号落到宋体，避免"缺字形"方框。
                    if ascii_only:
                        kw["family"] = style.FONT_LATIN
                    t = self.ax.text(0.0, yy, txt, **kw)
                    w = t.get_window_extent(renderer=self._renderer).width * cm_per_px
                    items.append((t, w))
            total = sum(w for _, w in items)
            if ha == "center":
                xx = x - total / 2
            elif ha == "right":
                xx = x - total
            else:
                xx = x
            for t, w in items:
                t.set_position((xx, yy))
                xx += w
                objs.append(t)
        return objs

    def _text(self, x, y, s, *, fs=None, color=BLACK, ha="center", va="center",
              weight="normal", family=None, zorder=6.0, rotation=0, bg=None,
              style_="normal", wrap=None, linespacing=1.45):
        fs = self.fs if fs is None else fs
        if wrap:
            s = wrap_text(s, wrap, fs)
        # 未指定 family、非旋转、无底框 → 走富文本（西文加粗）
        if rotation == 0 and bg is None and family is None and str(s):
            return self._rich(x, y, s, fs=fs, color=color, ha=ha, va=va,
                              linespacing=linespacing, zorder=zorder)
        kw = dict(fontsize=fs, color=color, ha=ha, va=va, weight=weight,
                  zorder=zorder, rotation=rotation, linespacing=linespacing,
                  multialignment="center" if ha == "center" else ha)
        if family:
            kw["family"] = family
        if style_ != "normal":
            kw["style"] = style_
        # 黑体没有真粗体：用同色细描边模拟加粗（白色标题尤其需要）
        if weight == "bold" and family and "SimHei" in str(family):
            import matplotlib.patheffects as pe
            kw["path_effects"] = [pe.withStroke(linewidth=0.38, foreground=color)]
        if bg:
            kw["bbox"] = dict(boxstyle="round,pad=0.22", fc=bg, ec="none", alpha=1.0)
        return self.ax.text(x, y, s, **kw)

    # ---------------- 图元 ----------------
    def box(self, name: str, text: str = "", *, x: float = 0.0, y: float = 0.0,
            w: float = 3.4, h: float = 1.0, kind: str = "rect", fs: float | None = None,
            fc: str = "white", ec: str = BLACK, lw: float | None = None, tc: str | None = None,
            text_w: float | None = None, weight: str = "normal", zorder: float | None = None,
            dash: bool = False,
            **extra) -> Node:
        """添加方框（rect 直角 / round 圆角 / pill 胶囊），返回节点对象供连线用。"""
        n = Node(name=name, x=x, y=y, w=w, h=h, text=text, kind=kind,
                 fs=self.fs if fs is None else fs, fc=fc, ec=ec,
                 lw=self.lw if lw is None else lw, tc=tc, text_w=text_w, dash=dash,
                 weight=weight, zorder=self._z + 3.0 if zorder is None else zorder,
                 extra=extra)
        self._draw_node(n)
        self.nodes[name] = n
        return n

    def diamond(self, name: str, text: str = "", *, x: float = 0.0, y: float = 0.0,
                w: float = 3.2, h: float = 1.5, **kw) -> Node:
        """判定菱形。文字可用宽度自动收到 0.62w，避免文字压到斜边。"""
        kw.setdefault("text_w", w * 0.62)
        kw.setdefault("fs", self.fs - 0.5)
        return self.box(name, text, x=x, y=y, w=w, h=h, kind="diamond", **kw)

    def pill(self, name: str, text: str = "", *, x: float = 0.0, y: float = 0.0,
             w: float = 2.6, h: float = 0.8, **kw) -> Node:
        return self.box(name, text, x=x, y=y, w=w, h=h, kind="pill", **kw)

    def band(self, x: float, y: float, w: float, h: float, *, label: str | None = None,
             tone: str | None = None, header: float = 0.60, dashed: bool = True,
             fs: float | None = None, zorder: float = 1.0) -> None:
        """分区带：顶部一条暗艳色标题带（白字加粗黑体）+ **白底虚线框**。

        层体不铺底色、外框用虚线：层级只靠标题带识别，页面保持干净、印刷省墨，
        虚线也让读者一眼分清"容器"与"流程节点"（节点是实线框）。
        tone   : 标题带底色，取 style.TONES 里的键或任意十六进制色
        header : 标题带高度（cm），band 的总高 h 已包含它
        """
        tone = TONES["blue"] if tone is None else TONES.get(tone, tone)
        self.ax.add_patch(Rectangle(
            (x, y), w, h, fc="white", ec=BLACK, lw=0.6,
            ls=(0, (4.0, 2.0)) if dashed else "-", zorder=zorder))
        if label:
            self.ax.add_patch(Rectangle((x, y), w, header, fc=tone, ec=BLACK,
                                        lw=0.6, zorder=zorder + 0.1))
            self._text(x + 0.30, y + header / 2, label, fs=fs or 7.8,
                       color="white", ha="left", va="center", weight="bold",
                       family=style.FONT_CJK_BOLD, zorder=zorder + 0.2)

    def lane(self, x: float, y: float, w: float, h: float, *, label: str,
             header: float = 1.22, tone: str | None = None,
             header_fs: float = 7.6, dashed: bool = True,
             zorder: float = 1.0) -> None:
        """泳道：**白底虚线框** + 左侧整条暗艳色标题栏（白色加粗黑体竖排）。"""
        tone = TONES["blue"] if tone is None else TONES.get(tone, tone)
        self.ax.add_patch(Rectangle(
            (x, y), w, h, fc="white", ec=BLACK, lw=0.6,
            ls=(0, (4.0, 2.0)) if dashed else "-", zorder=zorder))
        self.ax.add_patch(Rectangle((x, y), header, h, fc=tone, ec=BLACK,
                                    lw=0.6, zorder=zorder + 0.1))
        self._text(x + header / 2, y + h / 2, label, fs=header_fs,
                   color="white", rotation=90, weight="bold",
                   family=style.FONT_CJK_BOLD, zorder=zorder + 0.2)

    def badge(self, x: float, y: float, num, *, r: float = 0.21,
              fc: str | None = None, tc: str = "white", fs: float = 7.2,
              zorder: float = 7.0):
        """编号圆徽：暗色底 + 白字 + 黑边。"""
        fc = TONES["blue"] if fc is None else TONES.get(fc, fc)
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=BLACK, lw=0.7, zorder=zorder))
        self._text(x, y + 0.01, str(num), fs=fs, color=tc, weight="bold", zorder=zorder + 0.1)

    def dot(self, x: float, y: float, r: float = 0.055, color: str = BLACK,
            zorder: float = 6.0):
        """连接点圆点：分支/合并处的小实心圆，替代"凭空分叉"的箭头起点。"""
        self.ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=zorder))

    def arc(self, a, b, *, side=("bottom", "bottom"), rad: float = 0.3,
            ls: str = "-", color: str = BLACK, lw: float | None = None,
            head: str = "-|>", label: str | None = None, label_fs: float = 7.2,
            label_dy: float = 0.0, head_size: float = 8.0, zorder: float = 2.6):
        """曲线箭头：只用于"概念关系"（混杂、相关、反馈），不用于流程步骤。

        流程走直角正交线；一旦出现曲线，读者就知道"这不是流程中的一步"。
        箭头单独用一小段实线画：若跟曲线共用 patch，虚线会把箭头轮廓也打碎。
        side : 起止锚点，如 ("bottom","bottom")、("top","top")
        rad  : 弯曲程度（正负决定弯向哪一侧）
        """
        from matplotlib.patches import FancyArrowPatch
        p0 = a.anchor(side[0]) if isinstance(a, Node) else tuple(a)
        p1 = b.anchor(side[1]) if isinstance(b, Node) else tuple(b)
        lw = self.lw if lw is None else lw
        self.ax.add_patch(FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
            color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=zorder))
        if head:
            # arc3 的控制点：中点 + (rad·dy, −rad·dx)；末端切线 = P1 − C
            cx = (p0[0] + p1[0]) / 2 + rad * (p1[1] - p0[1])
            cy = (p0[1] + p1[1]) / 2 - rad * (p1[0] - p0[0])
            dx, dy = p1[0] - cx, p1[1] - cy
            seg = (dx * dx + dy * dy) ** 0.5 or 1.0
            tail = 0.12
            self.ax.annotate(
                "", xy=p1, xytext=(p1[0] - dx / seg * tail, p1[1] - dy / seg * tail),
                arrowprops=dict(arrowstyle=head, color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=head_size),
                zorder=zorder + 0.05, annotation_clip=False)
        if label:
            self._text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + label_dy,
                       label, fs=label_fs, color=color, ha="center", va="center",
                       bg=CHIP, zorder=zorder + 0.2)
        return p0, p1

    # ---------------- 小图案（glyph） ----------------
    def mark(self, x: float, y: float, kind: str = "check", size: float = 0.30,
             color: str | None = None, lw: float = 1.5, zorder: float = 7.0,
             pin: bool = False):
        """状态小图案：✓ 通过 / ✗ 失败 / ⚡ 告警 / ! 注意。

        kind : "check" | "cross" | "bolt" | "bang"
        语义固定：✓ = 通过/达标，✗ = 失败/不通过，⚡ = 异常/需处理，! = 待确认。
        pin  : True = "图钉"式贴在框角（尺寸 0.45–0.60 cm，压在边框上），
               传进来的 (x, y) 就是框角坐标；False = 行内小标记（0.24–0.30 cm）。
        """
        palette = {"check": TONES["green"], "cross": TONES["red"],
                   "bolt": BOLT_FILL, "bang": TONES["gold"]}
        c = color or palette.get(kind, BLACK)
        s = size / 2
        if pin:
            zorder = max(zorder, 8.0)      # 角钉必须压在框线与其它标注之上
        if kind == "check":
            self.ax.plot([x - s, x - s * 0.15, x + s], [y, y + s * 0.75, y - s * 0.85],
                         color=c, lw=lw, solid_capstyle="round",
                         solid_joinstyle="round", zorder=zorder)
        elif kind == "cross":
            self.ax.plot([x - s, x + s], [y - s, y + s], color=c, lw=lw,
                         solid_capstyle="round", zorder=zorder)
            self.ax.plot([x - s, x + s], [y + s, y - s], color=c, lw=lw,
                         solid_capstyle="round", zorder=zorder)
        elif kind == "bolt":
            # 闪电形：轮廓取自 Word「形状 → 星与旗帜 → 闪电形」，12 个顶点、含黑边
            BOLT = [(0.998, 1.000), (0.463, 0.690), (0.553, 0.645), (0.228, 0.450),
                    (0.342, 0.388), (0.000, 0.178), (0.397, 0.000), (0.601, 0.281),
                    (0.522, 0.318), (0.772, 0.553), (0.693, 0.601)]
            bw, bh = 1.68 * s, 2.0 * s        # 宽高比 ≈ 0.84
            pts = [(x + (u - 0.5) * bw, y + (v - 0.5) * bh) for u, v in BOLT]
            self.ax.add_patch(Polygon(pts, closed=True, fc=c, ec=BLACK,
                                      lw=max(0.5, lw * 0.45), joinstyle="miter",
                                      zorder=zorder))
        elif kind == "bang":
            self.ax.plot([x, x], [y - s, y + s * 0.25], color=c, lw=lw,
                         solid_capstyle="round", zorder=zorder)
            self.ax.add_patch(Circle((x, y + s * 0.72), s * 0.16, fc=c, ec="none",
                                     zorder=zorder))

    def oplus(self, x: float, y: float, r: float = 0.14, lw: float = 0.8,
              color: str = BLACK, zorder: float = 7.0):
        """残差/求和节点 ⊕：跳连（skip connection）的汇合点。"""
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=lw, zorder=zorder))
        self.ax.plot([x - r * 0.62, x + r * 0.62], [y, y], color=color, lw=lw,
                     zorder=zorder + 0.1, solid_capstyle="round")
        self.ax.plot([x, x], [y - r * 0.62, y + r * 0.62], color=color, lw=lw,
                     zorder=zorder + 0.1, solid_capstyle="round")

    def corner(self, x: float, y: float, size: float = 0.32, lw: float = 0.7,
               color: str = BLACK, zorder: float = 1.2):
        """左下角/右上角的小直角刻度（技术图纸式的"角标"），可选用作分组锚点。"""
        self.ax.plot([x, x + size], [y, y], color=color, lw=lw, zorder=zorder,
                     solid_capstyle="butt")
        self.ax.plot([x, x], [y, y + size], color=color, lw=lw, zorder=zorder,
                     solid_capstyle="butt")

    def text(self, x: float, y: float, s: str, **kw):
        kw.setdefault("ha", "left")
        return self._text(x, y, s, **kw)

    # ---------------- 连线 ----------------
    def _auto_sides(self, a: Node, b: Node):
        dx, dy = b.x - a.x, b.y - a.y
        if abs(dy) >= abs(dx):
            return ("bottom", "top") if dy > 0 else ("top", "bottom")
        return ("right", "left") if dx > 0 else ("left", "right")

    def _route(self, p0, p1, s0: str, s1: str, route: str, bend: float | None,
               via=None):
        if via:
            return [(p0, *via, p1)][0]
        vertical = {"top", "bottom"}
        if route == "straight":
            return [p0, p1]
        if abs(p0[0] - p1[0]) < 1e-9 or abs(p0[1] - p1[1]) < 1e-9:
            return [p0, p1]
        if s0 in vertical and s1 in vertical:
            mid = bend if bend is not None else (p0[1] + p1[1]) / 2
            return [p0, (p0[0], mid), (p1[0], mid), p1]
        if s0 not in vertical and s1 not in vertical:
            mid = bend if bend is not None else (p0[0] + p1[0]) / 2
            return [p0, (mid, p0[1]), (mid, p1[1]), p1]
        # 一横一竖：L 形折角
        if s0 in vertical:
            return [p0, (p0[0], p1[1]), p1]
        return [p0, (p1[0], p0[1]), p1]

    def arrow(self, a, b, *, label: str | None = None, side=None, route: str = "auto",
              bend: float | None = None, via=None, color: str = BLACK,
              lw: float | None = None, ls: str = "-", head: str = "-|>",
              head_size: float = 8.0, label_fs: float = 7.2,
              label_color: str | None = None, label_dx: float = 0.0,
              label_dy: float = 0.0, label_bg: bool = True, label_ha: str | None = None,
              zorder: float = 2.6):
        """在两个节点之间连线。自动选锚点 + 自动正交路由；也可 side=(s0, s1) 强制。

        a, b   : Node 或 (x, y) 元组
        side   : ("bottom","top") 之类；None 自动判断
        route  : "auto" | "straight"
        bend   : 折线拐点的绝对坐标（竖直走线时为 y，水平走线时为 x）
        via    : 手工折点列表，优先级最高
        """
        na = a if isinstance(a, Node) else None
        nb = b if isinstance(b, Node) else None
        s0, s1 = (side if side else (self._auto_sides(na, nb) if (na and nb) else ("bottom", "top")))
        p0 = na.anchor(s0) if na else tuple(a)
        p1 = nb.anchor(s1) if nb else tuple(b)
        # 宽盒子对接时把锚点"滑"到正对位置：避免出现 Z 形折线从盒子里穿过去
        vert = {"top", "bottom"}
        if na and nb:
            if s0 in vert and s1 in vert:
                if nb.x - nb.w / 2 + 0.06 <= p0[0] <= nb.x + nb.w / 2 - 0.06:
                    p1 = (p0[0], p1[1])
                elif na.x - na.w / 2 + 0.06 <= p1[0] <= na.x + na.w / 2 - 0.06:
                    p0 = (p1[0], p0[1])
            elif s0 not in vert and s1 not in vert:
                if nb.y - nb.h / 2 + 0.06 <= p0[1] <= nb.y + nb.h / 2 - 0.06:
                    p1 = (p1[0], p0[1])
                elif na.y - na.h / 2 + 0.06 <= p1[1] <= na.y + na.h / 2 - 0.06:
                    p0 = (p0[0], p1[1])
        pts = self._route(p0, p1, s0, s1, route, bend, via)
        return self.path(pts, label=label, color=color, lw=lw, ls=ls, head=head,
                         head_size=head_size, label_fs=label_fs,
                         label_color=label_color, label_dx=label_dx, label_dy=label_dy,
                         label_bg=label_bg, label_ha=label_ha, zorder=zorder)

    def path(self, pts, *, label: str | None = None, color: str = BLACK,
             lw: float | None = None, ls: str = "-", head: str = "-|>",
             head_size: float = 8.0, label_fs: float = 7.2,
             label_color: str | None = None, label_dx: float = 0.0,
             label_dy: float = 0.0, label_bg: bool = True, label_ha: str | None = None,
             zorder: float = 2.6):
        """按给定的折点序列画正交线（拐角为尖角，符合期刊流程图惯例）。"""
        lw = self.lw if lw is None else lw
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.ax.add_line(Line2D(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder,
                                solid_capstyle="butt", solid_joinstyle="miter",
                                dash_capstyle="butt"))
        if head and len(pts) >= 2:
            # 箭头只画"末梢 0.12 cm"的一段：整段重描会把虚线压成实线
            x_prev, y_prev = pts[-2]
            x_end, y_end = pts[-1]
            dx, dy = x_end - x_prev, y_end - y_prev
            seg = (dx * dx + dy * dy) ** 0.5 or 1.0
            tail = 0.12
            x_tail = x_end - dx / seg * tail
            y_tail = y_end - dy / seg * tail
            self.ax.annotate(
                "", xy=(x_end, y_end), xytext=(x_tail, y_tail),
                arrowprops=dict(arrowstyle=head, color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=head_size),
                zorder=zorder + 0.05, annotation_clip=False,
            )
        if label:
            # 标签放在最长一段上，白底压线，避免线穿过文字
            i = max(range(len(pts) - 1), key=lambda k: abs(pts[k + 1][0] - pts[k][0]) + abs(pts[k + 1][1] - pts[k][1]))
            (x0, y0), (x1, y1) = pts[i], pts[i + 1]
            mx, my = (x0 + x1) / 2 + label_dx, (y0 + y1) / 2 + label_dy
            ha = label_ha or ("center" if abs(y1 - y0) < 1e-9 else "left" if x1 > x0 else "right")
            self._text(mx, my, label, fs=label_fs, color=label_color or color,
                       ha=ha, va="center",
                       bg=CHIP if label_bg else None,   # 浅灰芯片，不用纯白（会与纸面重合）
                       zorder=zorder + 0.2)
        return pts

    # ---------------- 节点绘制 ----------------
    def _draw_node(self, n: Node):
        x0, y0 = n.x - n.w / 2, n.y - n.h / 2
        if n.kind == "ghost":
            pass
        elif n.kind in ("round", "pill"):
            r = n.h / 2 if n.kind == "pill" else min(0.18, n.h / 3)
            self.ax.add_patch(FancyBboxPatch(
                (x0, y0), n.w, n.h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=n.fc, ec=n.ec, lw=n.lw, zorder=n.zorder))
        elif n.kind == "diamond":
            self.ax.add_patch(Polygon(
                [(n.x, y0), (n.x + n.w / 2, n.y), (n.x, y0 + n.h), (n.x - n.w / 2, n.y)],
                closed=True, fc=n.fc, ec=n.ec, lw=n.lw, zorder=n.zorder))
        else:
            self.ax.add_patch(Rectangle(
                (x0, y0), n.w, n.h, fc=n.fc, ec=n.ec, lw=n.lw, zorder=n.zorder,
                ls=(0, (4.0, 2.0)) if n.dash else "-"))
        if n.text:
            tw = n.text_w if n.text_w is not None else max(n.w - 0.26, 0.6)
            txt = wrap_text(n.text, tw, n.fs)
            n.text = txt
            color = n.tc if n.tc else contrast_text(n.fc)
            self._text(n.x, n.y, txt, fs=n.fs, color=color, weight=n.weight,
                       zorder=n.zorder + 2.0, wrap=None)
            # 溢出检测：行数 × 行高 是否超出框高
            need = n_lines(txt) * n.fs * 1.45 * PT
            if need > n.h - 0.10:
                self.warnings.append(
                    f"节点 {n.name!r} 文字高度 {need:.2f} cm 超过框高 {n.h - 0.10:.2f} cm")

    # ---------------- 自检与收尾 ----------------
    def _check(self) -> list[str]:
        iss = list(self.warnings)
        # 重叠
        names = list(self.nodes)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = self.nodes[names[i]], self.nodes[names[j]]
                if a.dash or b.dash:      # 容器（虚线框）本就包含节点，不参与重叠判定
                    continue
                ax0, ay0, ax1, ay1 = a.box
                bx0, by0, bx1, by1 = b.box
                if ax0 < bx1 - 0.02 and bx0 < ax1 - 0.02 and ay0 < by1 - 0.02 and by0 < ay1 - 0.02:
                    iss.append(f"节点重叠：{names[i]!r} 与 {names[j]!r}")
        # 出界
        for n in self.nodes.values():
            x0, y0, x1, y1 = n.box
            if x0 < -0.01 or y0 < -0.01 or x1 > self.W + 0.01 or y1 > self.H + 0.01:
                iss.append(f"节点越界：{n.name!r}")
        return iss

    def finish(self, name: str | None = None, outdir="out",
               formats=("pdf", "png", "svg"), dpi: int = 600, close: bool = True):
        """自检 + 导出。返回 (fig, issues)。"""
        issues = self._check()
        paths = {}
        if name:
            paths = style.save(self.fig, name, outdir=outdir, formats=formats,
                               dpi=dpi, close=close)
        return self.fig, issues, paths














