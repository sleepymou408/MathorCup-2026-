"""Problem 1 figures (publication format).

Rules enforced here (2026 ShuWei Cup format spec):
  * no Chinese characters anywhere inside a figure  -> all labels are English;
  * figure designed at final print width 16 cm (6.30 in) so that 7-9 pt text
    stays 7-9 pt in the paper (body text is 12 pt Times New Roman);
  * serif / Times New Roman + STIX math to match the body font;
  * captions go BELOW the figure and are kept in README.md, so single-panel
    figures carry no title and multi-panel figures carry only short labels;
  * 300 dpi PNG + vector PDF.

Reads cache_p1.npz / results_p1.json produced by solve_p1.py.
"""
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import uavcore as U  # noqa: E402

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------ typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "figure.dpi": 300,
})

FIGW = 6.30                      # 16 cm, full text width
C_BLD = "#9e9e9e"
C_GEO = "#8ecf8e"
C_ELEV = "#a9cbe8"
C_OCC = "#f2b46d"
C_OBS = "#5aa87f"
C_OPT = "#c00000"
C_VEH = "#1f4e8c"
C_CTR = "#3b3b3b"
GOLD = "#ffd24d"

D = np.load(os.path.join(HERE, "cache_p1.npz"))
R_ = json.load(open(os.path.join(HERE, "results_p1.json"), encoding="utf-8"))

xs = D["xs"]
X, Y = np.meshgrid(xs, xs)
veh, elev, blocked, who, obs, T1 = (D["veh"], D["elev"], D["blocked"], D["who"],
                                    D["obs"], D["T1"])
Rr = np.hypot(X - T1[0], Y - T1[1])
R0 = float(R_["r0"])
QMAX = float(R_["Q_max"])
S = R_["optimal_station"]
XS, YS = S["x"], S["y"]
ALERT = U.BASE_ALERTS["T1"]
LO, HI = R_["optimal_arc"]["arcs"][0]
PHI_TOP = float(R_["optimal_arc"]["analytic_phi_top"])
PHI_RIGHT = float(R_["optimal_arc"]["analytic_phi_right"])
Q = 1.0 / Rr
QE = R_["areas_m2"]
QLEV = [0.015, 0.02, 0.03, 0.05, 0.08, 0.12]
QLAB = [0.015, 0.02, 0.03, 0.05]


# --------------------------------------------------------------- helpers
def base_map(ax, xlim=(0, 100), ylim=(0, 100), shown=6.0, blab=5.6, center=True,
             tlab=(1.8, -5.2)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_facecolor("#fcfcfc")
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, lw=0.8, ec="k", zorder=6))
    for name, x1, x2, y1, y2, h in U.BUILDINGS:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=C_BLD, ec="k", lw=0.5,
                               alpha=0.9, zorder=7))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{name}\n$h$={h:g}", ha="center",
                va="center", fontsize=blab, color="w", weight="bold", zorder=8,
                linespacing=0.9, clip_on=True)
    if center:
        ax.plot(50, 50, "o", ms=2.6, mfc=C_CTR, mec="k", mew=0.4, zorder=9)
        ax.text(51.5, 48.6, "O", fontsize=shown, zorder=9, clip_on=True)
        tt = math.radians(ALERT[0])
        ax.plot([50, 50 + 62 * math.cos(tt)], [50, 50 + 62 * math.sin(tt)], "--",
                color="0.45", lw=0.6, zorder=5)
    ax.plot(T1[0], T1[1], "^", ms=8.0, mfc=C_OPT, mec="k", mew=0.5, zorder=10)
    ax.text(T1[0] + tlab[0], T1[1] + tlab[1], "T1", fontsize=shown, weight="bold",
            zorder=10, clip_on=True)
    ax.grid(alpha=0.14, lw=0.35)


def fill_mask(ax, M, color, alpha=0.55, line=True, z=2, lw=0.5):
    ax.contourf(xs, xs, M.astype(float), levels=[0.5, 1.5], colors=[color], alpha=alpha,
                zorder=z)
    if line:
        ax.contour(xs, xs, M.astype(float), levels=[0.5], colors=["0.15"], linewidths=lw,
                   zorder=z + 0.1)


def net_clear(ax, r=1.5):
    for name, x1, x2, y1, y2, h in U.BUILDINGS:
        ax.add_patch(Rectangle((x1 - r, y1 - r), x2 - x1 + 2 * r, y2 - y1 + 2 * r,
                               fill=False, ec=C_OPT, lw=0.45, ls=(0, (3, 2)), zorder=7.6))
    ax.add_patch(Rectangle((r, r), 100 - 2 * r, 100 - 2 * r, fill=False, ec=C_OPT,
                           lw=0.45, ls=(0, (1, 1.4)), zorder=7.6))


def panel(ax, label, text):
    ax.set_title(f"{label}  {text}", loc="left", fontsize=8.5, fontweight="bold", pad=3.5)


def note(ax, x, y, s, fs=6.4, va="top", ec="0.65"):
    ax.text(x, y, s, fontsize=fs, va=va, ha="left", zorder=13, clip_on=True,
            linespacing=1.3,
            bbox=dict(fc="w", ec=ec, lw=0.4, alpha=0.94, pad=2.4))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# ================================================== Figure 1: constraints
fig, axs = plt.subplots(2, 2, figsize=(FIGW, 6.55), dpi=300)

ax = axs[0, 0]
base_map(ax)
fill_mask(ax, veh, C_GEO, 0.62)
net_clear(ax)
panel(ax, "(a)", "Vehicle geometry")
note(ax, 2.5, 97, "field inset 1.5 m\nbuilding clearance 1.5 m\n"
                  f"$A_{{geo}}$ = {QE['vehicle_feasible']:.0f} m$^2$", fs=6.2)

ax = axs[0, 1]
ZL = (66.0, 98.0, 54.0, 86.0)
base_map(ax, xlim=(ZL[0], ZL[1]), ylim=(ZL[2], ZL[3]), blab=6.0, tlab=(1.4, 2.2))
ax.contourf(xs, xs, (Rr >= R0).astype(float), levels=[0.5, 1.5], colors=[C_ELEV],
            alpha=0.55, zorder=2)
ax.add_patch(Circle((T1[0], T1[1]), R0, fc="w", ec=C_OPT, lw=0.7, hatch="//////",
                    alpha=0.45, zorder=3))
net_clear(ax)
ax.add_patch(Circle((T1[0], T1[1]), R0, fill=False, ec=C_OPT, lw=0.7, zorder=6.5))
ax.annotate("$\\varepsilon>80^\\circ$:\nforbidden", (T1[0] - R0 * 0.72, T1[1] - R0 * 0.72),
            textcoords="offset points", xytext=(-38, -24), fontsize=6.4,
            bbox=dict(fc="w", ec=C_OPT, lw=0.4, alpha=0.95, pad=1.8), zorder=13,
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT))
ax.annotate(f"$r^*$ = {R0:.2f} m", (T1[0] - R0 * 0.707, T1[1] + R0 * 0.707),
            textcoords="offset points", xytext=(-34, 12), fontsize=6.4, zorder=13,
            arrowprops=dict(arrowstyle="->", lw=0.6, color="0.25"))
panel(ax, "(b)", "Gimbal elevation $\\varepsilon=\\arctan(43/r)\\leq80^\\circ$")
ins = inset_axes(ax, width="27%", height="27%", loc="lower right", borderpad=0.9)
ins.set_xlim(0, 100)
ins.set_ylim(0, 100)
ins.set_aspect("equal")
ins.add_patch(Rectangle((0, 0), 100, 100, fc="#fcfcfc", ec="k", lw=0.5))
for name, x1, x2, y1, y2, h in U.BUILDINGS:
    ins.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=C_BLD, ec="k", lw=0.3))
ins.plot(T1[0], T1[1], "^", ms=2.6, mfc=C_OPT, mec="k", mew=0.2)
ins.add_patch(Rectangle((ZL[0], ZL[2]), ZL[1] - ZL[0], ZL[3] - ZL[2], fill=False,
                        ec=C_OPT, lw=0.7))
ins.set_xticks([])
ins.set_yticks([])
ins.set_title("full field", fontsize=5.4, pad=1.2)

ax = axs[1, 0]
base_map(ax)
fill_mask(ax, ~blocked, C_OCC, 0.5)
ax.text(46, 54, "B2 shadow", fontsize=5.8, color="#7a3800", ha="center", va="center",
        zorder=5, style="italic", bbox=dict(fc="w", ec="none", alpha=0.6, pad=0.5))
panel(ax, "(c)", "Line-of-sight occlusion")
note(ax, 2.5, 97, "orange: clear LOS\nwhite: occluded\n"
                  f"{QE['occlusion_removed']:.0f} m$^2$ removed", fs=6.2)

ax = axs[1, 1]
base_map(ax, tlab=(2.0, 0.6))
fill_mask(ax, obs, C_OBS, 0.42)
Qm = np.ma.masked_where(~obs, Q)
cs = ax.contour(xs, xs, Qm, levels=QLEV, colors="0.2", linewidths=0.4, zorder=4.3)
ax.clabel(cs, levels=QLAB, fmt="%.3f", fontsize=5.0, inline=True)
ph = np.linspace(LO, HI, 1500)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph)), T1[1] + R0 * np.sin(np.deg2rad(ph)),
        "-", color=C_OPT, lw=1.7, zorder=8.6, solid_capstyle="round")
ph2 = np.linspace(PHI_TOP, PHI_RIGHT, 200)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph2)), T1[1] + R0 * np.sin(np.deg2rad(ph2)),
        ":", color="0.25", lw=0.9, zorder=9.2)
ax.plot(XS, YS, "*", ms=9.5, mfc=GOLD, mec="k", mew=0.5, zorder=11)
ax.plot([XS, T1[0]], [YS, T1[1]], "-", color=C_OPT, lw=0.7, zorder=8.4)
panel(ax, "(d)", "Observable domain $\\mathcal{A}$ and iso-lines of $Q=1/r$")
note(ax, 2.5, 97, f"$A$ = {QE['observable']:.0f} m$^2$\n"
                  f"({QE['observable']/100:.1f}% of field)", fs=6.2)
ax.annotate(f"$S^*$({XS:.2f}, {YS:.2f})", (XS, YS), textcoords="offset points",
            xytext=(-62, 17), fontsize=6.4, zorder=13,
            bbox=dict(fc="w", ec=C_OPT, lw=0.4, alpha=0.95, pad=1.8),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT))

fig.subplots_adjust(left=0.075, right=0.985, bottom=0.055, top=0.965, wspace=0.20,
                    hspace=0.30)
save(fig, "fig1_constraints")

# ================================================== Figure 2: main result
fig, ax = plt.subplots(figsize=(FIGW, 6.15), dpi=300)
base_map(ax, tlab=(-10.6, 3.2))
fill_mask(ax, obs, C_OBS, 0.40)
net_clear(ax)
Qm = np.ma.masked_where(~obs, Q)
cs = ax.contour(xs, xs, Qm, levels=QLEV, colors="0.2", linewidths=0.45, zorder=4.3)
ax.clabel(cs, levels=QLAB, fmt="%.3f", fontsize=5.4, inline=True)
ph = np.linspace(LO, HI, 2400)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph)), T1[1] + R0 * np.sin(np.deg2rad(ph)),
        "-", color=C_OPT, lw=2.0, zorder=8.6, solid_capstyle="round")
ph2 = np.linspace(PHI_TOP, PHI_RIGHT, 300)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph2)), T1[1] + R0 * np.sin(np.deg2rad(ph2)),
        ":", color="0.25", lw=0.9, zorder=9.2)
ax.plot(XS, YS, "*", ms=11, mfc=GOLD, mec="k", mew=0.5, zorder=11)
ax.plot([XS, T1[0]], [YS, T1[1]], "-", color=C_OPT, lw=0.8, zorder=8.4)
off = {"V1": (-3.6, -3.4), "V2": (-3.9, -3.4), "V3": (0.9, -3.4), "V4": (0.9, 1.4),
       "V5": (0.9, -3.4)}
for nm, v in U.VEHICLES.items():
    ax.plot(v[0], v[1], "s", ms=3.6, mfc="none", mec=C_VEH, mew=0.8, zorder=9)
    ax.text(v[0] + off[nm][0], v[1] + off[nm][1], nm, fontsize=5.8, color=C_VEH, zorder=9)
ax.annotate(f"$S^*$({XS:.2f}, {YS:.2f})\n$r^*$ = {R0:.3f} m, $\\varepsilon^*$ = 80$^\\circ$\n"
            f"$Q^*$ = {QMAX:.5f} m$^{{-1}}$", (XS, YS), textcoords="offset points",
            xytext=(-116, 20), fontsize=6.8,
            bbox=dict(fc="w", ec=C_OPT, lw=0.5, alpha=0.96, pad=2.2),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT), zorder=13)
leg = [Line2D([], [], color=C_OBS, lw=5, alpha=0.45,
              label=f"observable domain $\\mathcal{{A}}$ ({QE['observable']:.0f} m$^2$)"),
       Line2D([], [], color=C_OPT, lw=1.8, label="optimal set: arc $r=r^*$ (283.85$^\\circ$)"),
       Line2D([], [], color="0.25", lw=0.9, ls=":", label="arc cut by B2 clearance zone"),
       Line2D([], [], marker="*", color="none", mfc=GOLD, mec="k", ms=8,
              label="selected station $S^*$"),
       Line2D([], [], color="0.2", lw=0.45, label="iso-lines of $Q=1/r$"),
       Line2D([], [], marker="s", color="none", mfc="none", mec=C_VEH, ms=4,
              label="initial vehicle position")]
ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=2,
          fontsize=6.4, framealpha=0.95, handlelength=1.8, columnspacing=1.2,
          borderaxespad=0.2)
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.155, top=0.985)
save(fig, "fig2_observable")

# ================================================== Figure 3: 3-D view
def box_faces(x1, x2, y1, y2, h):
    v = np.array([[x1, y1, 0], [x2, y1, 0], [x2, y2, 0], [x1, y2, 0],
                  [x1, y1, h], [x2, y1, h], [x2, y2, h], [x1, y2, h]], float)
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
           [3, 0, 4, 7]]
    return [v[i] for i in idx]


fig = plt.figure(figsize=(FIGW, 4.45), dpi=300)
ax = fig.add_axes([0.02, 0.03, 0.96, 0.95], projection="3d")
for name, x1, x2, y1, y2, h in U.BUILDINGS:
    pc = Poly3DCollection(box_faces(x1, x2, y1, y2, h), facecolor=C_BLD, edgecolor="k",
                          linewidths=0.25, alpha=0.42)
    ax.add_collection3d(pc)
ax.contourf(xs, xs, np.ma.masked_where(~obs, np.ones_like(X)), levels=[0.5, 1.5],
            zdir="z", offset=0.0, colors=[C_OBS], alpha=0.5)
ax.plot([XS, T1[0]], [YS, T1[1]], [U.CAM_H, T1[2]], "-", color=C_OPT, lw=1.9, zorder=30)
ax.plot([XS, XS], [YS, YS], [0, U.CAM_H], "k-", lw=0.6)
ax.plot([T1[0], T1[0]], [T1[1], T1[1]], [0, T1[2]], "k:", lw=0.6)
ax.plot([XS, T1[0]], [YS, T1[1]], [0.05, 0.05], "--", color=C_OPT, lw=1.0)
ax.scatter([XS], [YS], [U.CAM_H], marker="*", s=110, c=GOLD, ec="k", lw=0.4, zorder=31)
ax.scatter([T1[0]], [T1[1]], [T1[2]], marker="^", s=60, c=C_OPT, ec="k", lw=0.4,
           zorder=31)
ax.text(XS + 1.6, YS - 2.2, U.CAM_H + 3.0, "$S^*$", fontsize=8.5, color="k")
ax.text(T1[0] + 1.8, T1[1], T1[2] + 1.6, "T1", fontsize=8.5)
ax.text(58, 66, 44, "$\\varepsilon^* = 80^\\circ$\n$r^* = 7.58$ m", fontsize=7.2,
        color=C_OPT)
ax.plot([58, (XS + T1[0]) / 2], [66, (YS + T1[1]) / 2], [42.5, 24.5],
        color=C_OPT, lw=0.5, ls="-")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_zlim(0, 52)
ax.set_box_aspect((1, 1, 0.55))
ax.set_xlabel("x / m", labelpad=0)
ax.set_ylabel("y / m", labelpad=0)
ax.text2D(0.085, 0.55, "z / m", transform=ax.transAxes, rotation=90,
          va="center", ha="center", fontsize=8)
ax.tick_params(labelsize=6.2, pad=-1)
ax.view_init(elev=25, azim=-118)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_edgecolor("0.82")
    axis.pane.set_facecolor((0.98, 0.98, 0.98, 1.0))
save(fig, "fig3_3d")

# =============================================== Figure 4: tie-break rules
cands = R_["tie_break_candidates"]
fig = plt.figure(figsize=(FIGW, 6.20), dpi=300)
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.34], hspace=0.32,
                      left=0.105, right=0.985, bottom=0.06, top=0.965)

ax = fig.add_subplot(gs[0])
g = np.linspace(LO, HI, 4001)
sv = []
for p in g:
    x = T1[0] + R0 * math.cos(math.radians(p))
    y = T1[1] + R0 * math.sin(math.radians(p))
    sv.append(min(U.building_clearance(np.array([x]), np.array([y]))[0],
                  min(x, 100 - x, y, 100 - y)) - 1.5)
sv = np.array(sv)
ax.plot(g, sv, "-", color=C_VEH, lw=1.0)
ax.axhline(0, color="0.55", lw=0.5, ls="--")
p_star = S["phi"] if S["phi"] >= g[0] else S["phi"] + 360
ax.plot([p_star], [S["slack"]], "*", ms=11, mfc=GOLD, mec="k", mew=0.4, zorder=5)
c3 = cands["min_dispatch_distance"]
p3 = c3["phi_wrapped"] if c3["phi_wrapped"] >= g[0] else c3["phi_wrapped"] + 360
ax.plot([p3], [c3["slack"]], "o", ms=4.2, mfc="none", mec="#2ca02c", mew=1.0, zorder=5)
c4 = cands["lexicographic_min_y"]
p4 = c4["phi_wrapped"] if c4["phi_wrapped"] >= g[0] else c4["phi_wrapped"] + 360
ax.plot([p4], [c4["slack"]], "s", ms=4.2, mfc="none", mec="#8c564b", mew=1.0, zorder=5)
ax.annotate(f"R1+R2 (adopted)\nglobal max $m$ = {S['slack']:.2f} m",
            (p_star, S["slack"]), textcoords="offset points", xytext=(-118, -92),
            fontsize=6.4, bbox=dict(fc="w", ec=C_OPT, lw=0.4, alpha=0.95, pad=1.6),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT))
ax.annotate("R3", (p3, c3["slack"]), textcoords="offset points",
            xytext=(4, 4), fontsize=6.4, color="#1a6b1a")
ax.annotate("R4", (p4, c4["slack"]), textcoords="offset points",
            xytext=(5, -10), fontsize=6.4, color="#6d3f36")
ax.set_xlabel("arc parameter $\\varphi$ / deg  (from 236.90$^\\circ$ to 520.75$^\\circ$)")
ax.set_ylabel("geometric slack $m$ / m")
panel(ax, "(a)", "Tie-break profile on the optimal arc (not unimodal)")
ax.grid(alpha=0.22, lw=0.35)
ax.set_xlim(LO, HI)

ax = fig.add_subplot(gs[1])
base_map(ax, xlim=(74.5, 99.5), ylim=(59.0, 82.0), shown=7.0, blab=6.2, center=False,
         tlab=(1.6, -2.6))
ph = np.linspace(LO, HI, 1200)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph)), T1[1] + R0 * np.sin(np.deg2rad(ph)),
        "-", color=C_OPT, lw=2.0, zorder=8.6, solid_capstyle="round")
ph2 = np.linspace(PHI_TOP, PHI_RIGHT, 200)
ax.plot(T1[0] + R0 * np.cos(np.deg2rad(ph2)), T1[1] + R0 * np.sin(np.deg2rad(ph2)),
        ":", color="0.25", lw=1.0, zorder=9.2)
for name, x1, x2, y1, y2, h in U.BUILDINGS:
    ax.add_patch(Rectangle((x1 - 1.5, y1 - 1.5), x2 - x1 + 3, y2 - y1 + 3, fill=False,
                           ec=C_OPT, lw=0.55, ls=(0, (3, 2)), zorder=7.6))
ax.plot(XS, YS, "*", ms=10, mfc=GOLD, mec="k", mew=0.4, zorder=11)
ax.annotate(f"$S^*$({XS:.2f}, {YS:.2f}),  $m$ = {S['slack']:.2f} m", (XS, YS),
            textcoords="offset points", xytext=(-80, 34), fontsize=6.4,
            bbox=dict(fc="w", ec=C_OPT, lw=0.4, alpha=0.95, pad=1.8),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=C_OPT))
for nm, mk, cl, dy, ha in [("min_dispatch_distance", "o", "#2ca02c", -10, "left"),
                           ("lexicographic_min_y", "s", "#8c564b", -10, "left")]:
    c = cands[nm]
    ax.plot(c["x"], c["y"], mk, ms=5, mfc="none", mec=cl, mew=1.1, zorder=11)
    ax.annotate(f"({c['x']:.2f}, {c['y']:.2f})", (c["x"], c["y"]),
                textcoords="offset points", xytext=(3, dy), fontsize=5.8,
                color=cl, ha=ha)
panel(ax, "(b)", "Tied optima under different tie-break rules (identical $Q$)")
save(fig, "fig4_tiebreak")
