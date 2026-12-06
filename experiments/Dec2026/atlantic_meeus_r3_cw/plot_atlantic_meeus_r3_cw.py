#!/usr/bin/env python3
"""Plot 3-leg Atlantic (Baltic MSL, NAO, TNA) TIDES=MEEUS_R3 + CW holdout comparison."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.loads(open(os.path.join(BASE, "atlantic_meeus_r3_cw_results.json")).read())
OUT_PNG = os.path.join(BASE, "atlantic_meeus_r3_cw_summary.png")

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.5,
})

fig = plt.figure(figsize=(14, 9.6))
gs = fig.add_gridspec(4, 1, height_ratios=[1.25, 0.9, 0.9, 0.9], hspace=0.38)

# Panel A: 2000-2023 Forward Holdout progression across arms
ax = fig.add_subplot(gs[0])
arms = [
    ("M1: MEEUS\nMay+SOIw",       "M1_MEEUS_May_NoCW_SOIw_HO2000"),
    ("M1b: MEEUS\nMay+ModW",      "M1b_MEEUS_May_NoCW_ModW_HO2000"),
    ("M2: MEEUS\nJan+ModW",       "M2_MEEUS_Jan_NoCW_ModW_HO2000"),
    ("M3: MEEUS\nJan+NativeCW",   "M3_MEEUS_Jan_NativeCW_HO2000"),
    ("M4: MEEUS\nJan+ManifCW",    "M4_MEEUS_Jan_ManifoldCW_HO2000"),
    ("M5: MEEUS\nBothCW+Ref",     "M5_MEEUS_Jan_BothCW_Ref_HO2000"),
    ("M6: dLOD\nDRAC13+CW",       "M6_Baseline_dLOD_DRAC13_CW_HO2000"),
]
x = np.arange(len(arms))
w = 0.20
bal_v  = [RES[k]["per_leg"]["BALTIC"]["HO"] for _, k in arms]
nao_v  = [RES[k]["per_leg"]["NAO"]["HO"] for _, k in arms]
tna_v  = [RES[k]["per_leg"]["TNA"]["HO"] for _, k in arms]
mean_v = [RES[k]["mean_HO"] for _, k in arms]

ax.bar(x - 1.5*w, bal_v,  w, color="#2b6cb0", label="Baltic MSL (baltic_3pt_na)")
ax.bar(x - 0.5*w, nao_v,  w, color="#16a34a", label="NAO")
ax.bar(x + 0.5*w, tna_v,  w, color="#9333ea", label="TNA")
ax.bar(x + 1.5*w, mean_v, w, color="#d95319", label="3-Leg Mean HO")
ax.axhline(0, color="#444444", lw=0.8)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([lb for lb, _ in arms], fontsize=8.8)
ax.set_ylabel("Holdout r (2000–2023)")
ax.set_ylim(-0.24, 0.32)
ax.set_title("A. Atlantic 3-Leg Forward Holdout (2000–2023) — Effect of Winding Scale, Winter Strobe & Pole Tide / CW",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6, ncol=4)

# Panels B-D: M3_MEEUS_Jan_NativeCW_HO2000 time series for BALTIC, NAO, TNA
best_dir = os.path.join(BASE, "M3_MEEUS_Jan_NativeCW_HO2000")
leg_names = ["BALTIC (baltic_3pt_na)", "NAO", "TNA"]
leg_keys = ["BALTIC", "NAO", "TNA"]
for idx in range(3):
    axp = fig.add_subplot(gs[idx + 1])
    a = np.loadtxt(os.path.join(best_dir, f"lte_results.{idx+1}.csv"), delimiter=",")
    t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
    axp.axvspan(2000.0, 2023.4, color="#fef3c7", alpha=0.55, zorder=0)
    axp.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
    axp.plot(t, obs, color="#2c3e50", lw=0.65, alpha=0.70, label="Observed")
    axp.plot(t, mod, color="#d95319", lw=1.05, alpha=0.92, label="M3: MEEUS_R3 + Jan Strobe + Native CW")
    axp.axhline(0, color="#888888", lw=0.5, ls=":")
    axp.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    axp.set_ylabel(leg_keys[idx])
    axp.set_xlim(1880, 2024)
    st = RES["M3_MEEUS_Jan_NativeCW_HO2000"]["per_leg"][leg_keys[idx]]
    axp.set_title(
        f"{chr(66+idx)}. {leg_names[idx]}  |  Train 1880–2000: r = {st['TR']:+.3f}   |   Holdout 2000–2023: r = {st['HO']:+.3f} (9-mo: {st['HO_9mo']:+.3f})",
        loc="left", fontweight="bold", fontsize=10,
    )
    if idx == 0:
        axp.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)
    if idx == 2:
        axp.set_xlabel("Year")

fig.suptitle("Atlantic 3-Leg Evaluation: TIDES=MEEUS_R3 + Pole Tide / Chandler Wobble vs. dLOD DRAC13_CW",
             fontsize=12.2, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
