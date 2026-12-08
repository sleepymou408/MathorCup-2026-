# -*- coding: utf-8 -*-
"""paper_figs 公共引导：路径、读表、版式与导出助手。

与 `绘图方案_PaperFig/规范.md` 的对应关系
    · 尺寸：一张图 = style.figure(宽_cm, 高_cm)，绝不写英寸；
    · 版式：边距与面板间距一律用 cm（gspec / style.panels），不用 tight_layout；
    · 导出：PDF(矢量) + PNG(600 dpi) + SVG(路径)，并打印 style.check() 的自检结果；
    · 颜色：只取 paperfig.style.PALETTE，自检会拦住越界色。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs"
OUT = Path(os.environ.get("PAPERFIG_OUT", ROOT / "outputs" / "figures"))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paperfig import charts, flow, style  # noqa: E402,F401  (供子脚本 from fig_common import *)

__all__ = [
    "ROOT", "DATA", "OUT", "pd", "np", "style", "charts", "flow",
    "load", "load_json", "gspec", "line_err", "save", "ok", "fmt",
]

FS_NOTE = 7.0


def load(rel: str) -> pd.DataFrame:
    """读 outputs/ 下的交付表（相对路径，如 'q1/q1_chemical_shifts.csv'）。"""
    return pd.read_csv(DATA / rel)


def load_json(rel: str):
    return json.loads((DATA / rel).read_text(encoding="utf-8"))


def gspec(fig, nrows: int, ncols: int, *, left=1.55, right=0.35, top=0.55, bottom=1.60,
          wspace=1.20, hspace=0.95, width_ratios=None, height_ratios=None):
    """与 style.panels 同口径的 cm 版式，但返回 GridSpec —— 需要跨行/跨列合并时用它。"""
    w_cm = style.in2cm(fig.get_size_inches()[0])
    h_cm = style.in2cm(fig.get_size_inches()[1])
    aw = max((w_cm - left - right - (ncols - 1) * wspace) / ncols, 0.5)
    ah = max((h_cm - top - bottom - (nrows - 1) * hspace) / nrows, 0.5)
    return fig.add_gridspec(
        nrows, ncols,
        left=left / w_cm, right=1.0 - right / w_cm,
        top=1.0 - top / h_cm, bottom=bottom / h_cm,
        wspace=wspace / aw, hspace=hspace / ah,
        width_ratios=width_ratios, height_ratios=height_ratios,
    )


def line_err(ax, x, y, err, *, color, marker="o", ls="-", label=None,
             ms=3.4, lw=1.0, capsize=1.6, hollow=True, zorder=3.0, alpha=1.0):
    """折线 + 误差棒（±1 SD）。论文里"随一个连续量怎么变"就该带误差棒。"""
    ax.errorbar(
        x, y, yerr=err, color=color, lw=lw, ls=ls, marker=marker, ms=ms,
        mfc="white" if hollow else color, mec=color, mew=0.7,
        elinewidth=0.7, capsize=capsize, capthick=0.7,
        label=label, zorder=zorder, alpha=alpha,
    )


def save(fig, name: str, *, formats=("pdf", "png", "svg")) -> dict:
    """自检 + 三格式导出（PDF / PNG 600 dpi / SVG）。"""
    style.report(fig, name)
    paths = style.save(fig, name, outdir=OUT, formats=formats)
    print("   -> " + ", ".join(Path(p).name for p in paths.values()))
    return paths


def fmt(x, nd=1) -> str:
    return f"{x:.{nd}f}"


def ok(flag: bool) -> str:
    return "一致" if flag else "相反"
