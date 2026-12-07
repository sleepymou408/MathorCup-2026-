"""Problem 3 figures: error budget, probability of the 5-degree tolerance, the
projected-normal density, variance shares and the (a, b) feasibility region."""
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
from matplotlib.patches import Arc, Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import bearing as B  # noqa: E402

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
C_LOC, C_ZERO, C_CTRL, C_TOT = "#1f4e8c", "#e08214", "#5aa87f", "#111111"
C_OPT = "#c00000"

R_ = json.load(open(os.path.join(HERE, "results_p3.json"), encoding="utf-8"))
A_LOC, B_LOC = R_["budget"]["sigma_s"]
ZERO, CTRL = B.ZERO_DEG, B.CTRL_DEG
R, TOL, CONF = B.R_FIXED, B.TOL_DEG, B.CONF
SG = R_["budget"]["sigma_gimbal_deg"]
STOT_MAX = R_["budget"]["sigma_total_max_deg"]
S_MAX = R_["budget"]["s_max_m"]
SIG_STAR = R_["budget"]["sigma_loc_max_m"]
S80 = 80.0


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", name)


def line_angle(ax, x0, y0, x1, y1):
    """Display angle [deg] of a line given in data coordinates."""
    p0 = ax.transData.transform((x0, y0))
    p1 = ax.transData.transform((x1, y1))
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


# =====================================================================  fig 1
fig = plt.figure(figsize=(FIGW, 2.85), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.26, left=0.085, right=0.985, bottom=0.155,
                      top=0.945)

s = np.linspace(0.0, 100.0, 401)
sg = B.sigma_geo_deg(s)
st = B.sigma_total_deg(s)

ax = fig.add_subplot(gs[0, 0])
ax.axvspan(0.0, S_MAX, color=C_LOC, alpha=0.06, lw=0)
ax.plot(s, sg, color=C_LOC, lw=1.3, label=r"localisation, $\sigma(s)/r$")
ax.plot(s, np.full_like(s, ZERO), ls="-.", color=C_ZERO, lw=1.0,
        label=r"zero offset, $0.8^\circ$")
ax.plot(s, np.full_like(s, CTRL), ls=":", color=C_CTRL, lw=1.4,
        label=r"control, $0.6^\circ$")
ax.plot(s, st, color=C_TOT, lw=1.7, label=r"total $\sigma_{\Delta\psi}$")
ax.axhline(STOT_MAX, ls="--", color=C_OPT, lw=1.0)
ax.text(1.5, STOT_MAX + 0.10, r"$\sigma_{\max}=2.551^\circ$", color=C_OPT,
        fontsize=6.8)
ax.axvline(S_MAX, color=C_OPT, lw=0.9)
ax.plot([S_MAX], [STOT_MAX], "o", ms=4.2, mfc=C_OPT, mec="w", mew=0.6, zorder=8)
ax.annotate(r"$s_{\max}=66.8373$ m", xy=(S_MAX, STOT_MAX + 0.04), xytext=(38.0, 3.02),
            fontsize=6.8, color=C_OPT,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_OPT))
ax.set_xlim(0, 100)
ax.set_ylim(0, 3.35)
ax.set_xlabel(r"cumulative travel $s$ / m")
ax.set_ylabel(r"1$\sigma$ bearing error / deg")
ax.set_title("(a) error budget versus travel", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.35)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, borderpad=0.35,
          handlelength=1.7, labelspacing=0.28)

ax = fig.add_subplot(gs[0, 1])
pe = np.array([B.prob_exact(x, TOL, R, A_LOC, B_LOC) for x in s])
pg = np.atleast_1d(B.prob_gauss(s, TOL, R, A_LOC, B_LOC))
ax.plot(s, pg, color=C_LOC, lw=1.5, label="Gaussian (linearised)")
ax.plot(s, pe, color=C_OPT, lw=1.1, ls="--", label="exact distribution")
ax.axhline(CONF, ls=":", color="k", lw=0.9)
ax.text(2, CONF + 0.006, r"requirement $0.95$", fontsize=6.8)
ax.axvline(S_MAX, color="k", lw=0.7, ls="-.")
ax.plot([S_MAX], [0.95], "o", ms=4.2, mfc=C_OPT, mec="w", mew=0.6, zorder=8)
ax.plot([S80], [float(B.prob_gauss(S80, TOL, R, A_LOC, B_LOC))], "s", ms=4.0,
        mfc="w", mec=C_OPT, mew=0.9, zorder=8)
ax.annotate(r"$s=80$ m: $P=0.915<0.95$",
            xy=(S80 - 0.5, 0.918), xytext=(25.0, 0.858), fontsize=6.6,
            color=C_OPT, arrowprops=dict(arrowstyle="-", lw=0.6, color=C_OPT))
ax.set_xlim(0, 100)
ax.set_ylim(0.60, 1.005)
ax.set_xlabel(r"cumulative travel $s$ / m")
ax.set_ylabel(r"$P(|\Delta\psi|\leq 5^\circ)$")
ax.set_title("(b) probability of the tolerance", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.35)
ax.legend(loc="lower left", frameon=True, framealpha=0.94, borderpad=0.35,
          handlelength=1.9, labelspacing=0.28)
save(fig, "fig1_budget")

# =====================================================================  fig 2
FH = 2.10
fig = plt.figure(figsize=(FIGW, FH), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.24,
                      left=0.055, right=0.985, bottom=0.185, top=0.895)

# ---- (a) geometry of the cross-range error
ax = fig.add_subplot(gs[0, 0])
XL = (-14.0, 47.0)
PT = np.array([0.0, 0.0])
TG = np.array([40.0, 0.0])
DP, DQ = 4.0, 7.0                      # exaggerated error components
PH = PT + np.array([DP, DQ])
SIGX = DQ                              # drawn 1-sigma of the localisation error
ax.add_patch(plt.Rectangle((-0.75, -SIGX), 1.5, 2 * SIGX, fc=C_LOC, alpha=0.16,
                           lw=0, zorder=1))
ax.plot([PT[0], PH[0]], [PT[1], PT[1]], ":", color="#999999", lw=0.7, zorder=2)
ax.plot([PH[0], PH[0]], [PT[1], PH[1]], ":", color="#999999", lw=0.7, zorder=2)
ax.annotate("", xy=PH, xytext=PT, zorder=3,
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#777777",
                            shrinkA=0, shrinkB=0, mutation_scale=6))
ax.plot([PT[0], TG[0]], [PT[1], TG[1]], "-", color=C_TOT, lw=1.3, zorder=4)
ax.plot([PH[0], TG[0]], [PH[1], TG[1]], "--", color=C_LOC, lw=1.2, zorder=4)
ax.plot(*PT, "s", ms=4.6, mfc=C_TOT, mec="w", mew=0.6, zorder=6)
ax.plot(*PH, "s", ms=4.6, mfc=C_LOC, mec="w", mew=0.6, zorder=6)
ax.plot(*TG, "^", ms=6.4, mfc=C_OPT, mec="w", mew=0.6, zorder=6)
a1 = math.degrees(math.atan2(PH[1] - TG[1], PH[0] - TG[0]))
ax.add_patch(Arc(TG, 30, 30, theta1=a1, theta2=180.0, color=C_OPT, lw=1.1,
                 zorder=5))
ax.annotate(r"$\Delta\psi_{\mathrm{geo}}$", xy=(25.0, 1.62), xytext=(20.0, 7.6),
            fontsize=7.4, color=C_OPT,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_OPT))
ax.text(-3.9, -2.1, r"$P$", fontsize=8.0)
ax.text(5.3, 8.6, r"$\hat{P}=P+e$", fontsize=8.0, color=C_LOC)
ax.text(1.4, -2.1, r"$\delta_\parallel$", fontsize=7.2, color="#555555")
ax.text(4.9, 3.0, r"$\delta_\perp$", fontsize=7.2, color="#555555")
ax.annotate(r"$1\sigma$ band", xy=(-0.8, 6.9), xytext=(-13.5, 12.4),
            fontsize=6.4, color=C_LOC,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_LOC))
ax.text(41.8, -3.9, r"$T$", fontsize=8.0, color=C_OPT)
ax.text(17.0, -2.7, r"$r=40$ m", fontsize=7.2)
ax.text(-13.5, -13.4,
        r"$\Delta\psi_{\mathrm{geo}}=-\arctan\left[\delta_\perp/(r-\delta_\parallel)"
        r"\right]\;\simeq\;-\delta_\perp/r$", fontsize=6.9)
ax.set_xlim(*XL)
pos = ax.get_position()
yspan = (XL[1] - XL[0]) * (pos.height * FH) / (pos.width * FIGW)
ax.set_ylim(-0.5 * yspan + 0.6, 0.5 * yspan + 0.6)
ax.axis("off")
ax.set_title("(a) geometry of the bearing error", fontsize=8.0, pad=2)

# ---- (b) density at the allowable distance
ax = fig.add_subplot(gs[0, 1])
t = np.linspace(-9.0, 9.0, 1801)
fex = B.density_exact(t, S_MAX)
fnm = np.exp(-0.5 * (t / STOT_MAX) ** 2) / (STOT_MAX * math.sqrt(2 * math.pi))
ax.axvspan(-TOL, TOL, color=C_CTRL, alpha=0.18, lw=0)
ax.semilogy(t, fnm, color=C_LOC, lw=1.5, label=r"Gaussian, $\sigma=2.551^\circ$")
ax.semilogy(t, fex, color=C_OPT, lw=1.0, ls="--", label=r"exact, $s=s_{\max}$")
ax.axvline(-TOL, color="k", lw=0.7, ls=":")
ax.axvline(TOL, color="k", lw=0.7, ls=":")
ax.set_xlim(-9, 9)
ax.set_ylim(1e-5, 0.8)
ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax.set_xlabel(r"bearing deviation $\Delta\psi$ / deg")
ax.set_ylabel(r"density / deg$^{-1}$")
ax.set_title(r"(b) exact distribution at $s_{\max}$", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.35, which="both")
ax.legend(loc="upper right", frameon=True, framealpha=0.94, borderpad=0.35,
          handlelength=1.9)
axi = ax.inset_axes([0.22, 0.10, 0.40, 0.31])
m = np.abs(t) <= 7.0
axi.plot(t[m], fex[m] / fnm[m], color=C_TOT, lw=1.0)
axi.axhline(1.0, color=C_LOC, lw=0.7, ls=":")
axi.set_ylim(0.99, 1.01)
axi.set_xlim(-7, 7)
axi.set_yticks([0.99, 1.00, 1.01])
axi.tick_params(labelsize=5.6, pad=1.5, length=2)
axi.set_title("exact / normal", fontsize=5.8, pad=2)
axi.grid(alpha=0.15, lw=0.3)
save(fig, "fig2_distribution")

# =====================================================================  fig 3
fig = plt.figure(figsize=(FIGW, 2.95), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.27, left=0.085, right=0.985, bottom=0.155,
                      top=0.945)

# ---- (a) variance shares
ax = fig.add_subplot(gs[0, 0])
s = np.linspace(0.0, 100.0, 401)
sgd = B.sigma_geo_deg(s)
std = B.sigma_total_deg(s)
sh_l = 100 * sgd ** 2 / std ** 2
sh_z = 100 * ZERO ** 2 / std ** 2
sh_c = 100 * CTRL ** 2 / std ** 2
ax.stackplot(s, sh_l, sh_z, sh_c, colors=[C_LOC, C_ZERO, C_CTRL],
             labels=["localisation", "zero offset", "control"], lw=0)
ax.axvline(S_MAX, color="k", lw=0.9, ls="-.")
ax.axvline(R_["contributions"]["geo_equals_gimbal_s"], color="w", lw=0.9, ls=":")
ax.plot([S_MAX], [float(np.interp(S_MAX, s, sh_l))], "o", ms=3.4,
        mfc="w", mec="k", mew=0.7, zorder=6)
ax.text(S_MAX + 1.5, 40, r"$s_{\max}$", fontsize=7.0)
ax.text(21.5, 92, "crossover\n(50 / 50)", fontsize=6.2, ha="left")
ax.text(72.5, 30, "at $s_{\\max}$:\n84.6 / 9.8 / 5.5 %", fontsize=6.4,
        color="w", ha="left")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel(r"cumulative travel $s$ / m")
ax.set_ylabel("share of variance / %")
ax.set_title("(a) which error dominates", fontsize=8.0)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, borderpad=0.35,
          handlelength=1.1, labelspacing=0.25)

# ---- (b) the (a, b) feasibility region
ax = fig.add_subplot(gs[0, 1])
BM = SIG_STAR / S80 * 1e3                      # b in units of 1e-3 m/m
amax, bmax = 1.75, 1.30 * BM
bv = lambda a: 1e3 * (SIG_STAR - a) / S80
ax.add_patch(Polygon([[0, 0], [amax, 0], [amax, bv(amax)], [0, BM]], closed=True,
                     fc=C_CTRL, alpha=0.20, lw=0, zorder=1))
ax.add_patch(Polygon([[0, BM], [amax, bv(amax)], [amax, bmax], [0, bmax]],
                     closed=True, fc=C_OPT, alpha=0.06, lw=0, zorder=1))
ax.plot([0, SIG_STAR], [BM, 0], color="k", lw=1.5, zorder=4)
ax.plot([0.30], [0.020 * 1e3], marker="X", ms=6.4, mfc=C_OPT, mec="w", mew=0.7,
        zorder=9)
ax.annotate("current spec $(a,b)=(0.3,\\,0.02)$\n"
            r"$\sigma(80\,\mathrm{m})=1.90$ m,  $P=0.915$",
            xy=(0.315, 0.020 * 1e3 + 0.2), xytext=(0.52, 24.6), fontsize=6.4,
            color=C_OPT, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_OPT))
for xy in ((0.30, bv(0.30)), (SIG_STAR - S80 * 0.020, 0.020 * 1e3), (0.0, BM)):
    ax.plot([xy[0]], [xy[1]], "o", ms=4.2, mfc="w", mec=C_TOT, mew=1.0, zorder=9)
ax.text(0.72, 5.6, r"$b\leq0.0167$  $(a=0.3)$" "\n"
        r"$a\leq0.038$  $(b=0.02)$" "\n" r"$b_{\max}=0.0205$  $(a=0)$",
        fontsize=5.8, va="top", ha="left", linespacing=1.4)
ax.text(0.10, 8.6, r"feasible for 80 m of travel", fontsize=6.6,
        color="#2a6242", ha="left")
ax.set_xlim(0, amax)
ax.set_ylim(0, bmax)
ax.set_xlabel(r"constant term $a$ / m")
ax.set_ylabel(r"growth term $b$ / ($10^{-3}$ m m$^{-1}$)")
ax.set_title(r"(b) admissible $(a,b)$ for 80 m: $a+80b\leq1.638$ m", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.35)
save(fig, "fig3_ab_region")

