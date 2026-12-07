"""Problem 4 figures: baseline and disturbance geometry, the new-alert sector
analysis, the rescheduled timelines, and the failure / outage comparisons."""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import uavcore as U  # noqa: E402

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.unicode_minus": False, "font.size": 7.5,
    "axes.titlesize": 8.5, "axes.labelsize": 8.0, "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0, "legend.fontsize": 6.4, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "figure.dpi": 300,
})
FIGW = 6.30
C_TRAV, C_SLEW, C_OBS, C_RST = "#9ecae1", "#e08214", "#5aa87f", "#c8c8c8"
C_S0, C_S1, C_S2 = "#8c8c8c", "#e08214", "#1f4e8c"
C_OPT = "#c00000"
C_BLD = "#9e9e9e"

R_ = json.load(open(os.path.join(HERE, "results_p4.json"), encoding="utf-8"))
VN = list(U.VEHICLES)
VEH = dict(U.VEHICLES)
BAND = ["T1", "T2", "T3"]
TARGETS = {k: U.target_position(*v) for k, v in U.BASE_ALERTS.items()}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", name)


def field(ax, xlim=(0, 100), ylim=(0, 100)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, lw=0.8, ec="k", zorder=6))
    for name, x1, x2, y1, y2, h in U.BUILDINGS:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=C_BLD, ec="k", lw=0.5,
                               alpha=0.85, zorder=7))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, name, ha="center", va="center",
                fontsize=5.2, color="w", weight="bold", zorder=8)
    ax.grid(alpha=0.13, lw=0.3)


# =====================================================================  fig 1
fig = plt.figure(figsize=(FIGW, 2.95), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.30,
                      left=0.075, right=0.985, bottom=0.155, top=0.945)

# ---- (a) where everything is when the disturbance hits
ax = fig.add_subplot(gs[0, 0])
field(ax, (0, 100), (0, 100))
ax.add_patch(Circle((50, 50), 30, fill=False, ls=(0, (4, 2)), lw=0.7, ec="#777777"))
ax.add_patch(Circle((50, 50), 50, fill=False, ls=(0, (4, 2)), lw=0.7, ec="#777777"))
for a, T in TARGETS.items():
    ax.plot(T[0], T[1], "^", ms=5.6, mfc=C_OPT, mec="w", mew=0.5, zorder=9)
    off = {"T1": (1.8, 2.2), "T2": (-1.2, -7.0), "T3": (1.8, 1.8)}[a]
    ax.text(T[0] + off[0], T[1] + off[1], a, fontsize=6.4, color=C_OPT, zorder=9)
Tn = R_["details"]["combo"]["newT"]
if Tn is not None:
    ax.plot(Tn[0], Tn[1], "*", ms=8.0, mfc="#7b2d8b", mec="w", mew=0.5, zorder=9)
    ax.text(Tn[0] + 2.6, Tn[1] + 1.8, "T4 (example)", fontsize=6.2, color="#7b2d8b")
st = None
for v in VN:
    x0, y0 = VEH[v]
    ax.plot(x0, y0, "s", ms=3.6, mfc="w", mec=C_S1, mew=0.9, zorder=8)
    ax.text(x0 - 2.2, y0 + 1.2, v, fontsize=5.8, color=C_S1, ha="right")
# positions at t = 5 (recomputed here from the baseline timeline)
BL = R_["check"]["timeline"]
for v in VN:
    ms = sorted(BL[v], key=lambda m: m["depart"])
    cur = None
    for m in ms:
        if m["depart"] <= 5.0:
            cur = m
    if cur is None:
        continue
    if 5.0 < cur["arrive"]:
        f = (5.0 - cur["depart"]) / max(cur["travel_s"], 1e-9)
        p0 = np.asarray(VEH[v], float) if ms.index(cur) == 0 else np.asarray(ms[ms.index(cur) - 1]["station"], float)
        pos = p0 + f * (np.asarray(cur["station"], float) - p0)
    else:
        pos = np.asarray(cur["station"], float)
    ax.plot(pos[0], pos[1], "o", ms=3.4, mfc=C_S2, mec="w", mew=0.5, zorder=9)
ax.plot([], [], "s", ms=3.6, mfc="w", mec=C_S1, mew=0.9, label="$t=0$")
ax.plot([], [], "o", ms=3.4, mfc=C_S2, mec="w", mew=0.5, label="$t=5$ s")
ax.plot([], [], "^", ms=5.0, mfc=C_OPT, mec="w", mew=0.5, label="alerts T1-T3")
ax.legend(loc="lower left", frameon=True, framealpha=0.93, borderpad=0.3,
          handletextpad=0.3, labelspacing=0.25, fontsize=5.8)
ax.set_title("(a) fleet at the disturbance time", fontsize=8.0)

# ---- (b) base
ax = fig.add_subplot(gs[0, 1])
lanes = list(reversed(VN))
for i, v in enumerate(lanes):
    for m in BL[v]:
        y = i
        if m["travel_s"] > 1e-9:
            ax.barh(y, m["travel_s"], left=m["depart"], height=0.52, color=C_TRAV,
                    ec="w", lw=0.3, zorder=3)
        if m["slew_s"] > 1e-9:
            ax.barh(y, m["slew_s"], left=m["arrive"], height=0.52, color=C_SLEW,
                    ec="w", lw=0.3, zorder=3)
        ax.barh(y, 5.0, left=m["obs_start"], height=0.52, color=C_OBS, ec="w", lw=0.3,
                zorder=3)
        ax.barh(y, m["reset_end"] - m["obs_end"], left=m["obs_end"], height=0.52,
                color=C_RST, ec="w", lw=0.3, zorder=3)
        ax.text(m["obs_start"] + 2.5, y, m["alert"], ha="center", va="center",
                fontsize=5.0, color="w", weight="bold", zorder=4)
ax.axvline(5.0, color=C_OPT, lw=0.9, ls="-")
ax.text(5.6, len(lanes) - 0.35, "disturbance $t=5$ s", fontsize=6.2, color=C_OPT)
ax.axvline(60.0, color="k", lw=0.6, ls=":")
ax.set_xlim(0, 26)
ax.set_ylim(-0.6, len(lanes) - 0.1)
ax.set_yticks(range(len(lanes)))
ax.set_yticklabels(lanes)
ax.set_xlabel("time / s")
ax.set_title("(b) baseline schedule (Problem 2(2))", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.3, axis="x")
for lab, col in (("travel", C_TRAV), ("slew", C_SLEW), ("observe 5 s", C_OBS),
                 ("reset", C_RST)):
    ax.barh([], [], color=col, label=lab)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="w") for c in
           (C_TRAV, C_SLEW, C_OBS, C_RST)]
ax.legend(handles, ["travel", "slew", "observe 5 s", "reset"], loc="lower right",
          frameon=True, framealpha=0.93, fontsize=5.6, borderpad=0.3,
          handlelength=0.9, labelspacing=0.2)
save(fig, "fig1_setting")

# =====================================================================  fig 2
fig = plt.figure(figsize=(FIGW, 2.75), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.26, left=0.085, right=0.985, bottom=0.16,
                      top=0.94)
rows = R_["single_new"]
th = sorted({r["theta"] for r in rows})
ax = fig.add_subplot(gs[0, 0])
for pol, col, mk, ls, lw in (("S0", C_S0, "o", "-", 1.0),
                             ("S1", C_S1, "s", (0, (3, 2)), 2.0),
                             ("S2", C_S2, "^", "-", 1.0)):
    y = [next(r[pol]["t_last"] for r in rows if r["theta"] == t and r["R"] == 40.0)
         for t in th]
    ax.plot(th, y, ls=ls, color=col, marker=mk, ms=3.0, lw=lw, label=pol, zorder=3)
ax.set_xlim(-8, 338)
ax.set_ylim(14, 32)
ax.set_xticks(th)
ax.set_xlabel(r"new-alert azimuth $\theta$ / deg")
ax.set_ylabel(r"$t_{\rm last}$ / s")
ax.set_title(r"(a) latest start, $R=40$ m", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.3)
ax.legend(loc="upper left", frameon=True, framealpha=0.93, ncol=3, borderpad=0.3,
          handlelength=1.4, columnspacing=0.9)

ax = fig.add_subplot(gs[0, 1])
for R in (30.0, 40.0, 50.0):
    y = [next(r["S0"]["t_last"] - r["S2"]["t_last"] for r in rows
              if r["theta"] == t and r["R"] == R) for t in th]
    ax.plot(th, y, "-o", ms=2.6, lw=1.0, label=f"$R={R:.0f}$ m")
ax.axhline(0.0, color="k", lw=0.6)
ax.set_xlim(-8, 338)
ax.set_xticks(th)
ax.set_xlabel(r"new-alert azimuth $\theta$ / deg")
ax.set_ylabel(r"$t_{\rm last}$(retain) $-$ $t_{\rm last}$(reschedule) / s")
ax.set_title("(b) gain from rescheduling", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.3)
ax.legend(loc="upper left", frameon=True, framealpha=0.93, borderpad=0.3,
          handlelength=1.4, labelspacing=0.25)
save(fig, "fig2_sector")

# =====================================================================  fig 3
det = R_["details"]["combo"]
BL0 = R_["check"]["timeline"]


def history(tau, failed):
    """Baseline missions that were actually executed before tau."""
    obs = {a: (B["start"] < tau and not any(v in failed for v in B["veh"]))
           for a, B in R_["check"]["baseline"].items()}
    return {v: [m for m in ms if m.get("obs_start") is not None and obs.get(m["alert"])]
            for v, ms in BL0.items()}


def gantt(ax, timeline, tag, failed=(), tau=5.0, xmax=45.0, hist=None):
    """Bars of the executed plan; the original plan is drawn faint behind it."""
    lanes = list(reversed(VN))
    for i, v in enumerate(lanes):
        y = i
        for m in BL0.get(v, []):                     # original plan (reference)
            if m["travel_s"] > 1e-9:
                ax.barh(y, m["travel_s"], left=m["depart"], height=0.52,
                        color=C_TRAV, alpha=0.30, lw=0, zorder=1)
            if m["slew_s"] > 1e-9:
                ax.barh(y, m["slew_s"], left=m["arrive"], height=0.52,
                        color=C_SLEW, alpha=0.30, lw=0, zorder=1)
            if m.get("obs_start") is not None:
                ax.barh(y, 5.0, left=m["obs_start"], height=0.52, color=C_OBS,
                        alpha=0.30, lw=0, zorder=1)
        seq = list((hist or {}).get(v, [])) + list(timeline.get(v, []))
        for m in seq:                                # executed plan
            if m["travel_s"] > 1e-9:
                ax.barh(y, m["travel_s"], left=m["depart"], height=0.52,
                        color=C_TRAV, ec="w", lw=0.3, zorder=3)
            if m["slew_s"] > 1e-9:
                ax.barh(y, m["slew_s"], left=m["arrive"], height=0.52, color=C_SLEW,
                        ec="w", lw=0.3, zorder=3)
            if m.get("obs_start") is None:
                continue
            ax.barh(y, 5.0, left=m["obs_start"], height=0.52, color=C_OBS, ec="w",
                    lw=0.3, zorder=3)
            ax.barh(y, m["reset_end"] - m["obs_end"], left=m["obs_end"], height=0.52,
                    color=C_RST, ec="w", lw=0.3, zorder=3)
            ax.text(m["obs_start"] + 2.5, y, m["alert"], ha="center", va="center",
                    fontsize=4.8, color="w", weight="bold", zorder=4)
        if v in failed:
            ax.axhspan(i - 0.34, i + 0.34, color="#e8b4b4", alpha=0.35, lw=0, zorder=0)
            ax.text(xmax - 0.6, y, "failed", ha="right", va="center", fontsize=5.6,
                    color=C_OPT)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels(["$%s$" % v for v in lanes], fontsize=6.6)
    ax.set_ylim(-0.6, len(lanes) - 0.1)
    ax.axvline(tau, color=C_OPT, lw=0.9, ls="-")
    ax.axvline(60.0, color="k", lw=0.6, ls=":")
    ax.set_xlim(0, xmax)
    ax.grid(alpha=0.16, lw=0.3, axis="x")
    ax.set_title(tag, fontsize=8.0)


fig = plt.figure(figsize=(FIGW, 3.9), dpi=300)
gs = fig.add_gridspec(2, 1, hspace=0.46, left=0.085, right=0.985, bottom=0.10,
                      top=0.945)
ax = fig.add_subplot(gs[0, 0])
gantt(ax, det["S0"]["timeline"],
      r"(a) retain: $\eta=%.2f$, $t_{\rm last}$ capped at %.0f s" % (det["S0"]["eta"], det["S0"]["t_last"]),
      failed=det["failed"], tau=det["tau"])
ax.set_xlabel("")
ax.text(det["tau"] + 0.5, 4.42, "link restored", fontsize=6.0, color=C_OPT)
ax = fig.add_subplot(gs[1, 0])
gantt(ax, det["S2"]["timeline"],
      r"(b) reschedule: $\eta=%.2f$, $t_{\rm last}=%.1f$ s" % (det["S2"]["eta"], det["S2"]["t_last"]),
      failed=det["failed"], tau=det["tau"], hist=history(det["tau"], det["failed"]))
ax.set_xlabel("time / s  (faint = original plan, solid = executed)")
save(fig, "fig3_timelines")

# =====================================================================  fig 4
fig = plt.figure(figsize=(FIGW, 2.75), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.27, left=0.085, right=0.985, bottom=0.16,
                      top=0.94)
xf = R_["single_fail"]
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(xf))
for k, (pol, col) in enumerate((("S0", C_S0), ("S2", C_S2))):
    y = [r[pol]["t_last"] for r in xf]
    ax.bar(x + (k - 0.5) * 0.3, y, width=0.28, color=col, ec="w", lw=0.4,
           label=pol, zorder=3)
    for xi, yi, r in zip(x, y, xf):
        ax.text(xi + (k - 0.5) * 0.3, yi + 1.2, f"{r[pol]['eta']:.2f}", ha="center",
                fontsize=5.0, color="#333333")
ax.set_xticks(x)
ax.set_xticklabels([r["failed"][0] for r in xf])
ax.set_xlabel("failed vehicle")
ax.set_ylabel(r"$t_{\rm last}$ / s")
ax.set_ylim(0, 70)
ax.axhline(60, color="k", ls=":", lw=0.7)
ax.set_title(r"(a) one vehicle fails ($\eta$ above the bars)", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.3, axis="y")
ax.legend(loc="upper left", frameon=True, framealpha=0.93, ncol=2, borderpad=0.3,
          handlelength=1.0, columnspacing=0.8, fontsize=6.0)

ax = fig.add_subplot(gs[0, 1])
comb = R_["combined"]
taus = sorted({r["trec"] for r in comb if r["trec"] is not None})
xs = [5.0] + taus
for pol, col, mk in (("S1", C_S1, "s"), ("S2", C_S2, "^")):
    y = []
    for t_ in xs:
        sel = [r for r in comb if (r["trec"] == t_ if t_ > 5.0 else r["trec"] is None)]
        y.append(float(np.mean([r[pol]["t_last"] for r in sel])))
    ax.plot(xs, y, "-" + mk, color=col, ms=3.2, lw=1.1, label=pol)
sel0 = [r["S0"]["t_last"] for r in comb]
ax.axhline(float(np.mean(sel0)), color=C_S0, lw=1.1, ls="--",
           label=r"S0 (mean $\eta=0.70$)")
ax.set_xlabel(r"link-restored time $t_{\rm rec}$ / s")
ax.set_ylabel(r"mean $t_{\rm last}$ / s")
ax.set_xticks(xs)
ax.set_ylim(0, 70)
ax.set_title(r"(b) combined disturbances", fontsize=8.0)
ax.grid(alpha=0.16, lw=0.3)
ax.legend(loc="lower right", frameon=True, framealpha=0.93, borderpad=0.3,
          handlelength=1.6, labelspacing=0.25)
save(fig, "fig4_failure_outage")
