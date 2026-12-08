# -*- coding: utf-8 -*-
"""PaperFig · 学术论文统一绘图方案（数据图 + 流程图共用一套排版基因）。

子模块
    style   版面尺寸 / 字号 / 配色 / 导出 / 自检
    charts  数据图标准件（分组柱、置信带、热力图、箱线、ROC、棒棒糖…）
    flow    流程图引擎（方框、菱形、分区带、泳道、正交连线、自动锚点）

最小示例
    >>> from paperfig import style, charts, flow
    >>> style.setup()                      # 安装全局样式（幂等）
    >>> f = style.figure(16.0, 6.0)        # 16 cm × 6 cm
    >>> ax = style.panels(f)[0, 0]         # 用 cm 定义页边距的面板
    >>> charts.grouped_bar(ax, ["0%", "30%"], ["A", "B"], [[1, 2], [2, 3]])
    >>> style.report(f, "demo")            # 样式自检
    >>> style.save(f, "demo", outdir="out")
"""

from . import charts, flow, style          # noqa: F401
from .style import (AMBER, BLACK, CM, CMAP_DIV, CMAP_SEQ, FS_ANNOT, FS_LABEL,
                    FS_MIN, FS_PANEL, FS_SMALL, FS_TICK, INK, MIST, NAVY, PAPER,
                    PT, PURPLE, RED, SLATE, TEAL, TONES, W_FULL, W_SINGLE, YELLOW)  # noqa: F401

__version__ = "1.0.0"
__all__ = ["style", "charts", "flow", "__version__"]

