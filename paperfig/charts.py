# -*- coding: utf-8 -*-
"""PaperFig · 数据图构件（学术论文常用图型的"标准件"）。

设计约定
    · 每个函数只做一件事，轴对象自己传，方便拼多面板；
    · 所有默认值来自 style.py（字号/线宽/配色），调用处不需要再写样式；
    · 颜色 + 填充纹理 + 标记三重冗余，黑白打印仍然可读；
    · 误差/显著性/统计口径写在图上（误差棒 = ±1 SD，n = ...），不做"裸图"。

常用
    charts.grouped_bar      分组柱（误差棒 + 显著性星号）
    charts.line_band        折线 + 置信带
    charts.heatmap          带数值标注的热力图
    charts.stacked_bar      构成堆叠柱
    charts.box_strip        箱线 + 散点（小样本首选）
    charts.roc               ROC 曲线
    charts.lollipop         棒棒糖图（长类目排序比较）
    charts.panel_tag        a/b/c 面板角标
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .style import (AMBER, CMAP_DIV, CMAP_SEQ, FS_ANNOT, FS_LABEL, FS_PANEL,
                    FS_SMALL, FS_TICK, INK, LW_DATA, LW_THIN, MIST, NAVY, RED,
                    SERIES_COLORS, SERIES_HATCH, SERIES_MARKERS, SLATE, TEAL,
                    contrast_text, luminance)

__all__ = [
    "grouped_bar", "line_band", "heatmap", "stacked_bar", "box_strip", "roc",
    "lollipop", "panel_tag", "bracket", "annot", "zero_line", "fit_line",
    "stat_note", "y_grid", "fmt_pct",
]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _pick(seq, i, default):
    return seq[i % len(seq)] if seq is not None else default


def fmt_pct(x, nd=1):
    return f"{x * 100:.{nd}f}%"


def y_grid(ax, axis="y"):
    """只保留横向浅网格（柱状/线图默认用这个，避免竖线干扰读数）。"""
    ax.grid(False)
    ax.grid(True, axis=axis, color=MIST, lw=0.5, ls="-", alpha=1.0, zorder=0)


def zero_line(ax, axis="y"):
    lw = 0.9
    if axis == "y":
        ax.axhline(0, color=INK, lw=lw, zorder=1.5, clip_on=False)
    else:
        ax.axvline(0, color=INK, lw=lw, zorder=1.5, clip_on=False)


def panel_tag(ax, tag, *, dx=0.0, dy=1.03, fs=FS_PANEL, color=INK):
    """面板角标：加粗小写字母，压在坐标轴左上外侧（(a)/(b) 的 a、b）。"""
    ax.text(dx, dy, tag, transform=ax.transAxes, fontsize=fs, fontweight="bold",
            color=color, ha="left", va="bottom")


def stat_note(ax, s, *, x=0.0, y=-0.32, fs=FS_SMALL, ha="left"):
    """统计口径注记（误差棒含义、n、检验方法），放在轴下方。"""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=fs, color=SLATE,
            ha=ha, va="top", linespacing=1.3)


def annot(ax, xy, text, *, xytext=None, color=INK, fs=FS_ANNOT, arrow=True,
          ha="left", va="center", lw=0.7, ls="-", shrink=2.0):
    """带引线的图内标注。"""
    xytext = xytext or (xy[0], xy[1])
    if arrow:
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color,
                    ha=ha, va=va, linespacing=1.3,
                    arrowprops=dict(arrowstyle="-", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=shrink,
                                    connectionstyle="arc3,rad=0.0"))
    else:
        ax.text(xytext[0], xytext[1], text, fontsize=fs, color=color, ha=ha, va=va)


def bracket(ax, x1, x2, y, text, *, h=None, fs=FS_ANNOT, color=INK, lw=0.7, pad=0.006):
    """显著性横括号 + 星号（y 为横线高度，h 为竖向腿高）。"""
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    h = span * 0.012 if h is None else h
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, lw=lw,
            clip_on=False, zorder=6)
    ax.text((x1 + x2) / 2, y + pad * span, text, ha="center", va="bottom",
            fontsize=fs, color=color, zorder=6)


# --------------------------------------------------------------------------
# 分组柱：论文里"多模型 × 多条件"的标准画法
# --------------------------------------------------------------------------
def grouped_bar(ax, groups, series, values, errors=None, *, colors=None, hatches=None,
                alphas=None, edge_colors=None, bar_width=0.82, ylabel=None, xlabel=None, ylim=None,
                value_fmt=None, value_fs=FS_ANNOT, legend=True, legend_kw=None,
                sig=None, sig_color=INK, error_kw=None, edge_color="white", lw_edge=0.5,
                baseline=0.0, zorder=2.0, alpha=1.0):
    """画分组柱。

    groups : 横轴类目（如缺失率 ["0%", "30%", "50%", "70%"]）
    series : 图例名（如模型名）
    values : shape = (len(series), len(groups)) 的二维数值
    errors : 同 shape 的误差（±1 SD / 95% CI，由调用方保证口径一致）
    sig    : {(series_idx, group_idx): "*"} 显著性标记，画在误差棒顶端之上
    """
    V = np.asarray(values, dtype=float)
    if V.ndim != 2:
        raise ValueError("values 必须是二维数组 (n_series, n_groups)")
    ns, ng = V.shape
    if len(series) != ns or len(groups) != ng:
        raise ValueError(f"尺寸不符：values{V.shape} vs series={len(series)}, groups={len(groups)}")
    E = None if errors is None else np.asarray(errors, dtype=float)

    idx = np.arange(ng)
    bw = bar_width / ns
    ex = dict(ecolor=INK, lw=0.8, capsize=2.0, capthick=0.8, zorder=zorder + 3)
    if error_kw:
        ex.update(error_kw)

    bars = []
    for i in range(ns):
        off = (i - (ns - 1) / 2) * bw
        b = ax.bar(idx + off, V[i] - baseline, width=bw * 0.94, bottom=baseline,
                   color=_pick(colors, i, SERIES_COLORS[i % len(SERIES_COLORS)]),
                   edgecolor=_pick(edge_colors, i, edge_color), lw=lw_edge,
                   alpha=alpha if alphas is None else alphas[i % len(alphas)],
                   hatch=_pick(hatches, i, SERIES_HATCH[i % len(SERIES_HATCH)]),
                   label=series[i], zorder=zorder,
                   yerr=None if E is None else E[i], error_kw=ex)
        bars.append(b)

    if value_fmt:
        for i in range(ns):
            off = (i - (ns - 1) / 2) * bw
            for g in range(ng):
                top = V[i, g] + (0 if E is None else E[i, g])
                ax.text(idx[g] + off, top, value_fmt.format(V[i, g]), ha="center",
                        va="bottom", fontsize=value_fs, color=INK, zorder=zorder + 4)

    if sig:
        rng = (np.nanmax(V + (E if E is not None else 0)) - np.nanmin(V)) or 1.0
        for (i, g), mark in sig.items():
            off = (i - (ns - 1) / 2) * bw
            top = V[i, g] + (0 if E is None else E[i, g])
            ax.text(idx[g] + off, top + rng * 0.018, mark, ha="center", va="bottom",
                    fontsize=7.0, color=sig_color, zorder=zorder + 5)

    ax.set_xticks(idx)
    ax.set_xticklabels([str(g) for g in groups])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    y_grid(ax)
    if legend:
        lk = dict(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=min(ns, 4),
                  fontsize=FS_SMALL, frameon=False, columnspacing=1.0)
        if legend_kw:
            lk.update(legend_kw)
        ax.legend(**lk)
    return bars


# --------------------------------------------------------------------------
# 折线 + 置信带
# --------------------------------------------------------------------------
def line_band(ax, x, y, lo=None, hi=None, *, label=None, color=None, marker="o",
              ms=4.2, lw=LW_DATA, ls="-", band_alpha=0.16, zorder=3.0,
              hollow=False, mec="white", mew=0.6, mfc=None):
    """折线，可选填充带（CI/四分位）。填充带不带边框，避免出现"双层轮廓"。"""
    color = color or SERIES_COLORS[0]
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if lo is not None and hi is not None:
        ax.fill_between(x, np.asarray(lo, float), np.asarray(hi, float),
                        color=color, alpha=band_alpha, lw=0, zorder=zorder - 0.5)
    fmt = marker if marker else ""
    ax.plot(x, y, color=color, lw=lw, ls=ls, marker=fmt, ms=ms, label=label,
            mec=mec, mew=mew, mfc="white" if hollow else (mfc or color),
            zorder=zorder)
    return ax


# --------------------------------------------------------------------------
# 热力图（带数值标注，深底自动白字）
# --------------------------------------------------------------------------
def heatmap(ax, M, row_labels=None, col_labels=None, *, cmap=None, vmin=None, vmax=None,
            fmt="{:.2f}", annotate=True, annot_min=0.0, annot_thresh=0.005,
            annot_fs=None, cbar=True, cbar_label=None, cbar_frac=0.045,
            cbar_pad=0.015, grid_color="white", grid_lw=1.0,
            xlabel=None, ylabel=None, xrot=0, row_fs=None, blank_text=None):
    """画热力图：pcolormesh + 白色分隔线 + 单元格数值。

    annot_min / annot_thresh：小于阈值（|值| < thresh）的格不出数字，避免噪点铺满；
    annot_min 用于"只标出较大的格"。
    """
    M = np.asarray(M, dtype=float)
    nr, nc = M.shape
    cmap = cmap or CMAP_SEQ
    if vmin is None:
        vmin = float(np.nanmin(M))
    if vmax is None:
        vmax = float(np.nanmax(M))
    mesh = ax.pcolormesh(np.arange(nc + 1), np.arange(nr + 1), M,
                         cmap=cmap, vmin=vmin, vmax=vmax,
                         edgecolors=grid_color, linewidth=grid_lw, zorder=2)
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    ax.set_aspect("auto")

    if col_labels is not None:
        ax.set_xticks(np.arange(nc) + 0.5)
        ax.set_xticklabels([str(c) for c in col_labels], rotation=xrot,
                           ha="center" if xrot == 0 else "right",
                           rotation_mode="anchor")
    if row_labels is not None:
        ax.set_yticks(np.arange(nr) + 0.5)
        ax.set_yticklabels([str(r) for r in row_labels], fontsize=row_fs or FS_TICK)
    ax.tick_params(length=0)

    if annotate:
        fs = annot_fs or FS_ANNOT - 0.5
        for i in range(nr):
            for j in range(nc):
                v = M[i, j]
                if not np.isfinite(v) or abs(v) < annot_thresh or v < annot_min:
                    if blank_text is not None:
                        ax.text(j + 0.5, i + 0.5, blank_text, ha="center", va="center",
                                fontsize=fs, color=SLATE, zorder=4)
                    continue
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                # 用色标反查近似背景色来定字色（pcolormesh 的色阶）
                bg = cmap(np.clip(frac, 0, 1))
                ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center",
                        fontsize=fs, color=contrast_text(bg), zorder=4)

    for sp in ax.spines.values():
        sp.set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    if cbar:
        cb = ax.figure.colorbar(mesh, ax=ax, fraction=cbar_frac, pad=cbar_pad)
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=FS_TICK - 0.5, width=0.5, length=2)
        if cbar_label:
            cb.set_label(cbar_label, fontsize=FS_SMALL)
    return mesh


# --------------------------------------------------------------------------
# 构成堆叠柱
# --------------------------------------------------------------------------
def stacked_bar(ax, groups, series, values, *, colors=None, hatches=None,
                bar_width=0.62, ylabel=None, xlabel=None, percent=False,
                value_fmt=None, value_fs=FS_ANNOT - 0.5, min_label=0.05,
                legend=True, legend_kw=None, edge_color="white", lw_edge=0.6,
                ylim=None):
    """构成堆叠柱（如分诊绿/黄/红占比）。percent=True 时归一化为 100%。"""
    V = np.asarray(values, dtype=float)
    ns, ng = V.shape
    idx = np.arange(ng)
    if percent:
        V = V / np.maximum(V.sum(axis=0, keepdims=True), 1e-12)
    bottom = np.zeros(ng)
    for i in range(ns):
        ax.bar(idx, V[i], width=bar_width, bottom=bottom,
               color=_pick(colors, i, SERIES_COLORS[i % len(SERIES_COLORS)]),
               edgecolor=edge_color, lw=lw_edge,
               hatch=_pick(hatches, i, SERIES_HATCH[i % len(SERIES_HATCH)]),
               label=series[i], zorder=2)
        if value_fmt:
            for g in range(ng):
                if V[i, g] >= min_label:
                    ax.text(idx[g], bottom[g] + V[i, g] / 2, value_fmt.format(V[i, g]),
                            ha="center", va="center", fontsize=value_fs,
                            color=contrast_text(to_hex(
                                ax.patches[-ng + g].get_facecolor())), zorder=4)
        bottom += V[i]
    ax.set_xticks(idx)
    ax.set_xticklabels([str(g) for g in groups])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    elif percent:
        ax.set_ylim(0, 1.0)
    if percent:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    y_grid(ax)
    if legend:
        lk = dict(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=min(ns, 4),
                  fontsize=FS_SMALL, frameon=False, columnspacing=1.0)
        if legend_kw:
            lk.update(legend_kw)
        ax.legend(**lk)
    return ax


# --------------------------------------------------------------------------
# 箱线 + 散点（小样本、非正态时比柱图更诚实）
# --------------------------------------------------------------------------
def box_strip(ax, samples, labels, *, colors=None, widths=0.52, points=True,
              jitter=0.11, ms=2.6, seed=2026, ylabel=None, xlabel=None,
              show_fliers=False, boxprops_alpha=0.85, ylim=None, point_color=None,
              median_lw=1.1, xrot=0, label_fs=None):
    """箱线图 + 抖动散点：既给出分布，又让读者看到每个样本。"""
    bp = ax.boxplot(samples, widths=widths, patch_artist=True, showfliers=show_fliers,
                    medianprops=dict(color=INK, lw=median_lw),
                    whiskerprops=dict(color=INK, lw=0.7, ls="-"),
                    capprops=dict(color=INK, lw=0.7),
                    boxprops=dict(lw=0.7, edgecolor=INK),
                    flierprops=dict(marker="o", ms=2, mfc="none", mec=SLATE, mew=0.5))
    for i, patch in enumerate(bp["boxes"]):
        c = _pick(colors, i, SERIES_COLORS[i % len(SERIES_COLORS)])
        patch.set_facecolor(c)
        patch.set_alpha(boxprops_alpha)
    if points:
        rng = np.random.default_rng(seed)
        for i, s in enumerate(samples):
            s = np.asarray(s, float)
            xj = i + 1 + rng.uniform(-jitter, jitter, size=s.size)
            ax.scatter(xj, s, s=ms, color=point_color or INK, alpha=0.55,
                       lw=0, zorder=4)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels([str(l) for l in labels], rotation=xrot,
                       ha="center" if xrot == 0 else "right",
                       rotation_mode="anchor", fontsize=label_fs)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="x", length=0)
    y_grid(ax)
    return bp


# --------------------------------------------------------------------------
# ROC 曲线
# --------------------------------------------------------------------------
def roc(ax, fpr, tpr, auc_value=None, *, label=None, color=None, lw=LW_DATA, ls="-",
        diag=True, diag_color=MIST):
    """ROC 曲线 + 对角线（随机基线）。AUC 写进图例，不写进图上大标题。"""
    color = color or SERIES_COLORS[0]
    ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
            label=(f"{label} " if label else "") + (f"(AUC = {auc_value:.3f})" if auc_value is not None else ""),
            zorder=3)
    if diag:
        ax.plot([0, 1], [0, 1], color=diag_color, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("假阳性率 (1 − 特异度)")
    ax.set_ylabel("真阳性率 (灵敏度)")
    y_grid(ax, axis="both")
    return ax


# --------------------------------------------------------------------------
# 棒棒糖图：类目多、需要排序比较时比柱状更省墨
# --------------------------------------------------------------------------
def lollipop(ax, labels, values, *, colors=None, horizontal=True, ms=4.6,
             lw=0.9, base=0.0, ylabel=None, xlabel=None, value_fmt=None,
             value_fs=FS_ANNOT - 0.5, sort=False, highlight=None,
             highlight_color=RED, xlim=None, grid_axis="x"):
    """棒棒糖（点线）图。horizontal=True 时类目在 y 轴，适合长标签排序图。"""
    values = np.asarray(values, float)
    order = np.argsort(values)[::-1] if sort else np.arange(len(values))
    lab = [labels[i] for i in order]
    val = values[order]
    cols = [_pick(colors, i, SERIES_COLORS[0]) for i in range(len(val))]
    if highlight:
        for i, l in enumerate(lab):
            if l in highlight:
                cols[i] = highlight_color
    pos = np.arange(len(val))
    if horizontal:
        ax.hlines(pos, base, val, color=cols, lw=lw, zorder=2)
        ax.scatter(val, pos, s=ms ** 2 * 0.55, color=cols, zorder=3, lw=0)
        ax.set_yticks(pos)
        ax.set_yticklabels(lab)
        ax.invert_yaxis()
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        if value_fmt:
            for p, v in zip(pos, val):
                ax.text(v, p, " " + value_fmt.format(v), va="center", ha="left",
                        fontsize=value_fs, color=INK)
    else:
        ax.vlines(pos, base, val, color=cols, lw=lw, zorder=2)
        ax.scatter(pos, val, s=ms ** 2 * 0.55, color=cols, zorder=3, lw=0)
        ax.set_xticks(pos)
        ax.set_xticklabels(lab)
        if ylabel:
            ax.set_ylabel(ylabel)
        if value_fmt:
            for p, v in zip(pos, val):
                ax.text(p, v, value_fmt.format(v), ha="center", va="bottom",
                        fontsize=value_fs, color=INK)
    if xlim:
        ax.set_xlim(*xlim)
    ax.tick_params(axis="y" if horizontal else "x", length=0)
    y_grid(ax, axis=grid_axis)
    return ax


# --------------------------------------------------------------------------
# 线性拟合（含方程与 R² 标注）
# --------------------------------------------------------------------------
def fit_line(ax, x, y, *, color=None, lw=1.0, ls="--", annotate=True, pos=(0.04, 0.94),
             fs=FS_ANNOT - 0.5, ci=None):
    """最小二乘拟合直线，返回 (slope, intercept, r2)；可选 95% CI 带。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m, b = np.polyfit(x, y, 1)
    yhat = m * x + b
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    r2 = 1 - ss_res / ss_tot
    color = color or SERIES_COLORS[0]
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, m * xs + b, color=color, lw=lw, ls=ls, zorder=4)
    if ci is not None:
        ax.fill_between(xs, m * xs + b - ci, m * xs + b + ci, color=color,
                        alpha=0.12, lw=0, zorder=3)
    if annotate:
        ax.text(pos[0], pos[1], f"$y = {m:.3g}\\,x {b:+.3g}$\n$R^2 = {r2:.3f}$",
                transform=ax.transAxes, fontsize=fs, ha="left", va="top",
                linespacing=1.4, color=INK)
    return m, b, r2


