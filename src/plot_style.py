# -*- coding: utf-8 -*-
"""
统一中文学术图表样式配置模块（供问题 1 与问题 2 共用）
遵循顶刊简洁配色、300 DPI 高清矢量/光栅导出、中英文字体混排规范。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Nature / Science 风格高对比学术配色
PALETTE = {
    "navy": "#1B4F72",      # 主深蓝（稳健主色/全醇基准）
    "crimson": "#C0392B",   # 砖红（显著下调/核心缺陷/低无醇警示）
    "teal": "#148F77",      # 蓝绿（显著上调/正效用修复）
    "amber": "#D68910",     # 琥珀橙（次要强调/乙醛与麦汁醛）
    "purple": "#6C3483",    # 紫（交互/复杂模型）
    "slate": "#5D6D7E",     # 灰蓝（中性/不显著背景）
    "light_gray": "#D5D8DC",
    "bg_gray": "#F8F9F9",
}

ORIGIN_COLORS = {
    "Yeast": "#C0392B",
    "Hops": "#148F77",
    "Malt": "#D68910",
    "Spices": "#6C3483",
    "Wild flora": "#2E86C1",
    "Others": "#5D6D7E",
    "Summary": "#1B4F72",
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


def setup_academic_style():
    """配置全局 Matplotlib 学术中文样式。"""
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })


def save_fig(fig, path_png):
    """保存 300 DPI PNG 图并释放内存。"""
    fig.savefig(path_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
