"""Problem 2(2) figures: station map and the Gantt timeline of the schedule."""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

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
C = {"T1": "#c00000", "T2": "#1f4e8c", "T3": "#2e7d32"}
C_BLD = "#9e9e9e"

R_ = json.load(open(os.path.join(HERE, "results_p2_2.json"), encoding="utf-8"))
OPT = R_["optimum"]
TL = OPT["timeline"]
ALERTS = {k: U.target_position(*v) for k, v in U.BASE_ALERTS.items()}
VEH = dict(U.VEHICLES)
VN = list(VEH)

# stations actually used per alert
ST = {a: {} for a in ALERTS}
for v, ms in TL.items():
    for m in ms:
        ST[m["alert"]][v] = m["station"]

fig = plt.figure(figsize=(FIGW, 7.1), dpi=300)
gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.32,
                      left=0.085, right=0.985, bottom=0.075, top=0.955)

# ------------------------------------------------------------------ (a) map
ax = fig.add_subplot(gs[0])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect("equal")
ax.set_xlabel("x / m")
ax.set_ylabel("y / m")
ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, lw=0.8, ec="k"))
for name, x1, x2, y1, y2, h in U.BUILDINGS:
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=C_BLD, ec="k", lw=0.5,
                           alpha=0.85, zorder=3))
    ax.text((x1 + x2) / 2, (y1 + y2) / 2, name, ha="center", va="center", fontsize=5.6,
            color="w", weight="bold", zorder=4)
for a, T in ALERTS.items():
    ax.plot(T[0], T[1], "^", ms=7.5, mfc=C[a], mec="k", mew=0.4, zorder=8)
    ax.text(T[0] + 1.6, T[1] - 4.4, a, fontsize=6.4, weight="bold", color=C[a], zorder=9,
            bbox=dict(fc="w", ec="none", alpha=0.75, pad=0.8))
    xy = list(ST[a].values())
    for p in xy:
        ax.plot(p[0], p[1], "o", ms=4.6, mfc="w", mec=C[a], mew=1.0, zorder=8)
        ax.plot([p[0], T[0]], [p[1], T[1]], "-", color=C[a], lw=0.55, alpha=0.75, zorder=5)
    if len(xy) == 2:
        ax.plot([xy[0][0], xy[1][0]], [xy[0][1], xy[1][1]], "--", color=C[a], lw=0.8,
                alpha=0.9, zorder=6)
        p, q = np.array(xy[0]), np.array(xy[1])
        f1 = math.degrees(math.atan2(p[1] - T[1], p[0] - T[0]))
        f2 = math.degrees(math.atan2(q[1] - T[1], q[0] - T[0]))
        gam = abs((f2 - f1 + 180) % 360 - 180)
        ax.text(T[0] - 8.5, T[1] + 3.2, f"$\\gamma$={gam:.0f}$^\\circ$", fontsize=5.8,
                color=C[a], zorder=9)
for v, p in VEH.items():
    ax.plot(*p, "s", ms=3.4, mfc="none", mec="#1f4e8c", mew=0.8, zorder=9)
    ax.text(p[0] + 1.4, p[1] + 1.2, v, fontsize=5.6, color="#1f4e8c", zorder=9,
            bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.6))
ax.set_title("(a)  stations of the optimised schedule (circles), bearings and baselines",
             loc="left", fontsize=8.5, fontweight="bold", pad=3.5)
ax.grid(alpha=0.12, lw=0.3)

# --------------------------------------------------------------- (b) Gantt
ax = fig.add_subplot(gs[1])
rows = {v: k for k, v in enumerate(VN)}
seg = {"travel": ("#c9c9c9", "travel"), "slew": ("#7fa9d4", "gimbal slew"),
       "wait": ("#ffffff", "waiting"), "obs": ("#5ab87a", "observation (5 s)"),
       "reset": ("#e8b25c", "gimbal reset")}
drawn = {}
for v, ms in TL.items():
    y = rows[v]
    for m in ms:
        for key, (t0, t1) in (("travel", (m["depart"], m["arrive"])),
                              ("slew", (m["arrive"], m["ready"])),
                              ("wait", (m["ready"], m["obs_start"])),
                              ("obs", (m["obs_start"], m["obs_end"])),
                              ("reset", (m["obs_end"], m["reset_end"]))):
            if t1 > t0:
                ax.broken_barh([(t0, t1 - t0)], (y - 0.32, 0.64),
                               facecolors=seg[key][0], edgecolors="k", linewidths=0.25,
                               zorder=3)
                if key not in drawn:
                    drawn[key] = True
        ax.text(m["obs_start"] + 2.5, y, f"T{m['alert'][1]}", ha="center", va="center",
                fontsize=6.0, color="k", zorder=5)
for a in ALERTS:
    s = OPT["starts"][a]
    ax.axvline(s, color=C[a], lw=0.8, ls=(0, (2, 2)), zorder=2)
    yy, ha, dx = {"T1": (4.48, "left", 0.18), "T2": (4.74, "right", -0.18),
                          "T3": (4.48, "left", 0.18)}[a]
    ax.text(s + dx, yy, f"{a} {s:.1f} s", fontsize=5.8, color=C[a], ha=ha, va="bottom")
ax.set_yticks(list(rows.values()))
ax.set_yticklabels([f"{v}" for v in rows])
ax.set_ylim(-0.7, 5.05)
ax.set_xlim(0, max(m["reset_end"] for ms in TL.values() for m in ms) + 2)
ax.set_xlabel("time / s")
ax.set_title("(b)  vehicle timelines ($t_{\\max}$ = %.2f s)" % OPT["tmax"], loc="left",
             fontsize=8.5, fontweight="bold", pad=3.5)
handles = [Rectangle((0, 0), 1, 1, fc=seg[k][0], ec="k", lw=0.3) for k in
           ("travel", "slew", "wait", "obs", "reset")]
ax.legend(handles, ["travel", "gimbal slew", "waiting", "observation (5 s)", "reset"],
          loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=5, fontsize=5.9,
          frameon=False, borderaxespad=0.05, handlelength=1.1, columnspacing=0.8)
ax.grid(alpha=0.2, lw=0.3, axis="x")

for name in ("fig2_p2_2",):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("saved figs/fig2_p2_2.png/.pdf")
print("stations:", {a: {v: [round(c, 2) for c in p] for v, p in ST[a].items()} for a in ST})
print("starts:", OPT["starts"], "tmax", OPT["tmax"])

# --------------------------------------------------------------------------
# fig3: speed-first plan (literal min-max) against the adopted accuracy-first
# plan, same Gantt encoding
# --------------------------------------------------------------------------
if "loose" in R_:
    fig = plt.figure(figsize=(FIGW, 5.9), dpi=300)
    panels = [("speed first: literal min-max", "loose", "$t_{\\max}$ = %.2f s,  "
                                                "$\\sigma_{\\max}$ = %.2f m"),
              ("accuracy first: adopted", "optimum", "$t_{\\max}$ = %.2f s,  "
                                                   "$\\sigma_{\\max}$ = %.2f m")]
    for sub, (lab, key, fmt) in enumerate(panels):
        ax = fig.add_subplot(2, 1, sub + 1)
        plan = R_[key]
        for v, ms in plan["timeline"].items():
            y = rows[v]
            for m in ms:
                for kk, (t0, t1) in (("travel", (m["depart"], m["arrive"])),
                                     ("slew", (m["arrive"], m["ready"])),
                                     ("wait", (m["ready"], m["obs_start"])),
                                     ("obs", (m["obs_start"], m["obs_end"])),
                                     ("reset", (m["obs_end"], m["reset_end"]))):
                    if t1 > t0:
                        ax.broken_barh([(t0, t1 - t0)], (y - 0.32, 0.64),
                                       facecolors=seg[kk][0], edgecolors="k",
                                       linewidths=0.25, zorder=3)
                ax.text(m["obs_start"] + 2.5, y, f"T{m['alert'][1]}", ha="center",
                        va="center", fontsize=6.0, zorder=5)
        for a in ALERTS:
            s = plan["starts"][a]
            ax.axvline(s, color=C[a], lw=0.8, ls=(0, (2, 2)), zorder=2)
            yy, ha, dx = {"T1": (4.48, "left", 0.18), "T2": (4.74, "right", -0.18),
                          "T3": (4.48, "left", 0.18)}[a]
            ax.text(s + dx, yy, f"{a} {s:.1f} s", fontsize=5.8, color=C[a], ha=ha,
                    va="bottom")
        ax.set_yticks(list(rows.values()))
        ax.set_yticklabels(list(rows))
        ax.set_ylim(-0.7, 5.05)
        ax.set_xlim(0, max(m["reset_end"] for ms in plan["timeline"].values()
                           for m in ms) + 2)
        ax.set_xlabel("time / s")
        sig = max(plan["geometry"][a]["sigma_max_m"] for a in ALERTS)
        ax.set_title(f"({chr(97 + sub)})  {lab}:  " + fmt % (plan["tmax"], sig),
                     loc="left", fontsize=8.0, fontweight="bold", pad=3.0)
        ax.grid(alpha=0.2, lw=0.3, axis="x")
    handles = [Rectangle((0, 0), 1, 1, fc=seg[k][0], ec="k", lw=0.3) for k in
               ("travel", "slew", "wait", "obs", "reset")]
    fig.legend(handles, ["travel", "gimbal slew", "waiting", "observation (5 s)",
                         "reset"], loc="lower center", ncol=5, fontsize=6.0,
               frameon=False, bbox_to_anchor=(0.55, 0.005))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.10, top=0.94, hspace=0.55)
    for name in ("fig3_p2_2",):
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight",
                    pad_inches=0.02)
        fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print("saved figs/fig3_p2_2.png/.pdf")
