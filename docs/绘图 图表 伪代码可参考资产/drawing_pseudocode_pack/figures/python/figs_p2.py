"""Problem 2(1) figures: observable domain of T2, the selected station pair, and
the accuracy-versus-intersection-angle envelope."""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import uavcore as U  # noqa: E402

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.unicode_minus": False, "font.size": 7.5,
    "axes.titlesize": 8.5, "axes.labelsize": 8.0, "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0, "legend.fontsize": 6.6, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "figure.dpi": 300,
})
FIGW = 6.30
C_BLD, C_OBS, C_OPT, C_VEH, GOLD = "#9e9e9e", "#5aa87f", "#c00000", "#1f4e8c", "#ffd24d"

R_ = json.load(open(os.path.join(HERE, "results_p2_1.json"), encoding="utf-8"))
T2 = np.array([R_["target_T2"]["x"], R_["target_T2"]["y"], R_["target_T2"]["H"]])
R0 = R_["r0_m"]
OPT, ROB = R_["optimum"], R_["robust"]
P1, P2 = (np.array(v) for v in OPT["stations"])
VEH = dict(U.VEHICLES)

# observable mask for T2 (0.1 m, cell centres) -> plotting grid
ax_ = (np.arange(1000) + 0.5) * 0.1
X, Y = np.meshgrid(ax_, ax_)
MASK = U.observable_mask(X, Y, T2)


def base(ax, xlim, ylim, blab=5.6):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, lw=0.8, ec="k", zorder=6))
    for name, x1, x2, y1, y2, h in U.BUILDINGS:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=C_BLD, ec="k", lw=0.5,
                               alpha=0.9, zorder=7))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{name}\n$h$={h:g}", ha="center",
                va="center", fontsize=blab, color="w", weight="bold", zorder=8,
                linespacing=0.9, clip_on=True)
    ax.grid(alpha=0.14, lw=0.35)


fig = plt.figure(figsize=(FIGW, 7.4), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], hspace=0.30, wspace=0.26,
                      left=0.085, right=0.985, bottom=0.07, top=0.96)

# ---------------------------------------------------------------- (a) field
ax = fig.add_subplot(gs[0, 0])
base(ax, (0, 100), (0, 100))
ax.contourf(ax_, ax_, MASK.astype(float), levels=[0.5, 1.5], colors=[C_OBS],
            alpha=0.42, zorder=2)
ax.contour(ax_, ax_, MASK.astype(float), levels=[0.5], colors=["0.15"], linewidths=0.45,
           zorder=3)
for v, p in VEH.items():
    ax.plot(*p, "s", ms=3.6, mfc="none", mec=C_VEH, mew=0.8, zorder=9)
    ax.text(p[0] + 1.4, p[1] - 3.4, v, fontsize=5.8, color=C_VEH, zorder=9)
ax.plot(T2[0], T2[1], "^", ms=8, mfc=C_OPT, mec="k", mew=0.5, zorder=10)
ax.annotate("T2 (11.03, 72.50)", (T2[0], T2[1]), textcoords="offset points",
            xytext=(10, 26), fontsize=6.0, weight="bold", zorder=12,
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.0),
            arrowprops=dict(arrowstyle="->", lw=0.6, color="k"))
ax.set_title("(a)  observable domain $\\mathcal{A}(T_2)$", loc="left",
             fontsize=8.5, fontweight="bold", pad=3.5)
leg = [Line2D([], [], color=C_OBS, lw=5, alpha=0.45, label="observable domain"),
       Line2D([], [], marker="s", color="none", mfc="none", mec=C_VEH, ms=4,
              label="vehicle"),
       Line2D([], [], marker="^", color="none", mfc=C_OPT, mec="k", ms=6, label="target")]


# ---------------------------------------------------------------- (b) zoom
ax = fig.add_subplot(gs[0, 1])
ZL = (1.0, 21.0, 61.0, 85.0)
base(ax, (ZL[0], ZL[1]), (ZL[2], ZL[3]), blab=6.0)
ax.contourf(ax_, ax_, MASK.astype(float), levels=[0.5, 1.5], colors=[C_OBS],
            alpha=0.45, zorder=2)
ax.contour(ax_, ax_, MASK.astype(float), levels=[0.5], colors=["0.15"], linewidths=0.5,
           zorder=3)
for name, x1, x2, y1, y2, h in U.BUILDINGS:
    ax.add_patch(Rectangle((x1 - 1.5, y1 - 1.5), x2 - x1 + 3, y2 - y1 + 3, fill=False,
                           ec=C_OPT, lw=0.5, ls=(0, (3, 2)), zorder=7.6))
ph = np.linspace(0, 360, 1440)
rx, ry = T2[0] + R0 * np.cos(np.deg2rad(ph)), T2[1] + R0 * np.sin(np.deg2rad(ph))
ok = U.observable_mask(rx, ry, T2)
ax.plot(rx[ok], ry[ok], "-", color=C_OPT, lw=1.4, zorder=8.5,
        label="$r=r^{*}=5.819$ m (elevation cap)")
ax.plot(rx[~ok], ry[~ok], ".", color=C_OPT, ms=0.9, zorder=8.5)
ax.plot([P1[0], T2[0]], [P1[1], T2[1]], "-", color="#00456b", lw=1.0, zorder=9)
ax.plot([P2[0], T2[0]], [P2[1], T2[1]], "-", color="#00456b", lw=1.0, zorder=9)
ax.plot([P1[0], P2[0]], [P1[1], P2[1]], "--", color="#6b0033", lw=1.1, zorder=9)
for p, v, dy in ((P1, OPT["vehicles"][0], -3.4), (P2, OPT["vehicles"][1], 2.2)):
    ax.plot(*p, "*", ms=10, mfc=GOLD, mec="k", mew=0.4, zorder=11)
    ax.text(p[0] - 1.2, p[1] + dy, f"$P_{{{1 if p is P1 else 2}}}$ ({v})",
            fontsize=6.2, zorder=11)
ax.plot(T2[0], T2[1], "^", ms=8, mfc=C_OPT, mec="k", mew=0.5, zorder=10)
ax.text(7.3, 74.4, "$\\gamma=90^\\circ$", fontsize=6.8, color="#00456b", zorder=12,
        bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.0))
ax.set_title("(b)  selected pair: both stations on the elevation cap, $\\gamma=90^\\circ$",
             loc="left", fontsize=8.5, fontweight="bold", pad=3.5)

# ---------------------------------------------------------------- (c) F(gamma)
ax = fig.add_subplot(gs[1, :])
env = np.array([[e["gamma"], e["F"]] for e in R_["envelope"]])
ax.semilogy(env[:, 0], env[:, 1], "-", color=C_VEH, lw=1.2, label="$F^{*}(\\gamma)$")
ax.axhline(OPT["F"], color=C_OPT, lw=0.6, ls=":")
ax.plot([OPT["gamma"]], [OPT["F"]], "*", ms=12, mfc=GOLD, mec="k", mew=0.4, zorder=5)
ax.annotate(f"optimum: $\\gamma=90^\\circ$, $F=r_0^2$ = {OPT['F']:.2f} m$^2$",
            (90, OPT["F"]), textcoords="offset points", xytext=(14, 30), fontsize=6.6,
            bbox=dict(fc="w", ec=C_OPT, lw=0.4, alpha=0.95, pad=1.8),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT))
ax.axhline(ROB["F"], color="0.45", lw=0.6, ls="--")
ax.text(150, ROB["F"] * 1.35, f"robust (tilt $\\leq 75^\\circ$): {ROB['F']:.1f} m$^2$",
        fontsize=6.2, color="0.35", ha="right")
ax.set_xlabel("intersection angle $\\gamma$ / deg")
ax.set_ylabel("$F$ / m$^2$")
ax.set_xlim(5, 180)
ax.set_title("(c)  best achievable $F=r_1r_2/|\\sin\\gamma|$ for each intersection angle",
             loc="left", fontsize=8.5, fontweight="bold", pad=3.5)
ax.grid(alpha=0.2, lw=0.35, which="both")

for name in ("fig1_p2_1",):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("saved figs/fig1_p2_1.png/.pdf")
print(f"F*={OPT['F']:.4f} m^2, b={OPT['baseline']:.4f} m, gamma={OPT['gamma']:.4f}, "
      f"area={OPT['area_m2']:.5f} m^2, sigma_max={OPT['sigma_max_m']:.4f} m")
