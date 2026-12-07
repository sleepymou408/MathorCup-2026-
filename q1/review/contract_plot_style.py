# -*- coding: utf-8 -*-
"""`src/plot_style.py` 的替换版本（契约配色 + 宋体/Times + PNG+PDF 双出）。

用法：
    copy q1/review/contract_plot_style.py <repo>/src/plot_style.py
接口与原文件完全兼容（`setup_academic_style()`、`save_fig(fig, path)`、
`PALETTE`、`ORIGIN_COLORS`、`ORIGIN_CN` 均保留）。

改动三处
    1. 配色统一到团队协议 §5.2 主色：`#243B53` / `#17616B` / `#B45309` / `#B91C1C`
       （原 Nature 风格 #1B4F72/#C0392B/#148F77/#D68910 与契约不符）
    2. 字体改为 宋体 + Times New Roman（中文宋体、西文数字 Times），
       原为 Microsoft YaHei 纯西文 sans-serif
    3. `save_fig` 同时输出 300 DPI PNG 与矢量 PDF（契约要求 PNG+PDF）
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- 契约 §5.2 主色（仅这四个是协议规定的）
CONTRACT = {
    "primary": "#243B53",   # 深蓝
    "teal": "#17616B",      # 青绿
    "amber": "#B45309",     # 琥珀
    "alert": "#B91C1C",     # 警示红
}

# 保留原键名，值改为契约色（未规定的辅助色取主色系同族淡色调，并在此声明）
PALETTE = {
    "navy": CONTRACT["primary"],
    "crimson": CONTRACT["alert"],
    "teal": CONTRACT["teal"],
    "amber": CONTRACT["amber"],
    "purple": "#5C6B7A",    # 辅助中性（契约未规定，同族灰蓝）
    "slate": "#7A8794",     # 辅助中性
    "light_gray": "#D5D8DC",
    "bg_gray": "#F8F9F9",
}

# 化学来源 6 类 + 汇总：前四个用契约主色，其余为同族淡调（已在图注中说明）
ORIGIN_COLORS = {
    "Yeast": CONTRACT["alert"],
    "Hops": CONTRACT["teal"],
    "Malt": CONTRACT["amber"],
    "Spices": "#8A6A3F",
    "Wild flora": "#2E7D8A",
    "Others": "#7A8794",
    "Summary": CONTRACT["primary"],
}

ORIGIN_CN = {
    "Yeast": "酵母代谢 (Yeast)",
    "Hops": "酒花来源 (Hops)",
    "Malt": "麦芽来源 (Malt)",
    "Spices": "香料来源 (Spices)",
    "Wild flora": "野生菌群 (Wild flora)",
    "Others": "其他/理化 (Others)",
    "Summary": "汇总属性 (Summary)",
}

FONT_LATIN = "Times New Roman"
FONT_CJK = "SimSun"
_FONT_FILES = ("C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf",
               "C:/Windows/Fonts/simsun.ttc")


def setup_academic_style():
    """配置全局样式：中文宋体、西文数字 Times、契约配色、PNG+PDF 双出。"""
    for p in _FONT_FILES:
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": [FONT_LATIN, FONT_CJK],   # 回退链：西文→Times，中文→宋体
        "font.sans-serif": [FONT_LATIN, FONT_CJK],
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT_LATIN,
        "mathtext.it": FONT_LATIN + ":italic",
        "mathtext.bf": FONT_LATIN + ":bold",
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "svg.fonttype": "path",
        "axes.titlesize": 11,
        "axes.titleweight": "normal",            # 宋体无粗体字面，避免半粗
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.20,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_fig(fig, path_png):
    """同时保存 300 DPI PNG 与矢量 PDF（契约 §5.2 要求 PNG+PDF）。"""
    stem, _ = os.path.splitext(str(path_png))
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(stem + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
