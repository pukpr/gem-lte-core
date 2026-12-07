#!/usr/bin/env python3
"""Full-span & OOS comparison dashboard: emi.dat fit by TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/emi_meeus")
D = json.loads((DIR / "emi_meeus_results.json").read_text())

t = np.array(D["t"])
obs = np.array(D["obs"])
m_plot = t >= 1882.0
tp = t[m_plot]
obsp = obs[m_plot]

f_main = D["fits"]["MEEUS_MAIN_NM2_noTrend"]
f_r3   = D["fits"]["MEEUS_R3_NM2_noTrend"]
pm = np.array(f_main["pred"])[m_plot]
pr = np.array(f_r3["pred"])[m_plot]

cv_m = D["rolling_cv"]["MEEUS_MAIN_NM2_noTrend"]
cv_r = D["rolling_cv"]["MEEUS_R3_NM2_noTrend"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": ":",
    "grid.linewidth": 0.8,
})

C_OBS  = "#1d4ed8"   # blue = observed
C_MOD  = "#dc2626"   # red  = model
C_R3   = "#0f766e"   # teal = MEEUS_R3 in overlay/CV

fig = plt.figure(figsize=(16.5, 11.4), facecolor="white")
gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 1.05], width_ratios=[1.15, 1.0],
                       left=0.055, right=0.98, top=0.90, bottom=0.065, hspace=0.34, wspace=0.18)

fig.suptitle(
    "ENSO Modoki Index (emi.dat, 1882–2018.83): TIDES=MEEUS_MAIN (54 DOF) vs. TIDES=MEEUS_R3 (53 DOF)",
    fontsize=14.5, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.932,
    "Zero-shot canonical ENSO manifold & NM=2 windings projected via OLS on 1882–2000 (F9 = -1, besk = 0, TREND = FALSE)  |  "
    "Strictly out-of-sample holdout: 2000–2018.83",
    fontsize=9.8, color="#475569", ha="left"
)

# ------------------------------------------------------------------
# Panel A: Full-span MEEUS_MAIN vs Observed emi.dat
# ------------------------------------------------------------------
axA = fig.add_subplot(gs[0, :])
axA.axvspan(2000.0, 2019.0, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2018.83)")
axA.axvline(2000.0, color="#d97706", ls="--", lw=1.1, zorder=1)
axA.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
axA.plot(tp, obsp, color=C_OBS, lw=1.1, alpha=0.88, label="Observed emi.dat")
axA.plot(tp, pm,   color=C_MOD, lw=1.25, alpha=0.92, label="MEEUS_MAIN Model (NM=2, 54 DOF)")
axA.set_xlim(1882, 2019.2)
axA.set_ylim(-1.65, 1.65)
axA.set_ylabel("EMI (°C)", fontsize=9.5, fontweight="bold", color="#1e293b")
axA.set_title(
    f"A. TIDES=MEEUS_MAIN Full Span  |  TR (1882–2000): {f_main['TR_raw']:+.3f}   |   "
    f"HO (2000–2019): raw {f_main['HO_raw']:+.3f}, Tri3 {f_main['HO_tri3']:+.3f}, DTW±3m {f_main['HO_DTW3']:+.3f} ({f_main['HO_Z']:+.1f}σ)",
    fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
axA.grid(True)
axA.legend(loc="upper left", ncol=3, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel B: Full-span MEEUS_R3 vs Observed emi.dat
# ------------------------------------------------------------------
axB = fig.add_subplot(gs[1, :], sharex=axA)
axB.axvspan(2000.0, 2019.0, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2018.83)")
axB.axvline(2000.0, color="#d97706", ls="--", lw=1.1, zorder=1)
axB.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
axB.plot(tp, obsp, color=C_OBS, lw=1.1, alpha=0.88, label="Observed emi.dat")
axB.plot(tp, pr,   color=C_MOD, lw=1.25, alpha=0.92, label="MEEUS_R3 Model (NM=2, 53 DOF)")
axB.set_xlim(1882, 2019.2)
axB.set_ylim(-1.65, 1.65)
axB.set_ylabel("EMI (°C)", fontsize=9.5, fontweight="bold", color="#1e293b")
axB.set_title(
    f"B. TIDES=MEEUS_R3 Full Span  |  TR (1882–2000): {f_r3['TR_raw']:+.3f}   |   "
    f"HO (2000–2019): raw {f_r3['HO_raw']:+.3f}, Tri3 {f_r3['HO_tri3']:+.3f}, DTW±3m {f_r3['HO_DTW3']:+.3f} ({f_r3['HO_Z']:+.1f}σ)",
    fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
axB.grid(True)
axB.legend(loc="upper left", ncol=3, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel C1 (Bottom-Left): Zoomed OOS Holdout 2000-2019
# ------------------------------------------------------------------
axC1 = fig.add_subplot(gs[2, 0])
m_ho = tp >= 2000.0
axC1.axhline(0.0, color="#94a3b8", lw=0.8)
axC1.plot(tp[m_ho], obsp[m_ho], color=C_OBS, lw=1.8, label="Observed emi.dat")
axC1.plot(tp[m_ho], pm[m_ho],   color=C_MOD, lw=1.8, label=f"MEEUS_MAIN (HO {f_main['HO_raw']:+.3f}, DTW3 {f_main['HO_DTW3']:+.3f})")
axC1.plot(tp[m_ho], pr[m_ho],   color=C_R3,  lw=1.5, ls="--", label=f"MEEUS_R3 (HO {f_r3['HO_raw']:+.3f}, DTW3 {f_r3['HO_DTW3']:+.3f})")
axC1.set_xlim(2000.0, 2019.0)
axC1.set_ylim(-1.55, 1.55)
axC1.set_xlabel("Year", fontsize=9.2, fontweight="bold", color="#1e293b")
axC1.set_ylabel("EMI (°C)", fontsize=9.5, fontweight="bold", color="#1e293b")
axC1.set_title("C. Strictly Out-of-Sample Holdout Zoom (2000–2018.83)", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
axC1.grid(True)
axC1.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel C2 (Bottom-Right): 13-Fold Rolling 10-Yr OOS Skill (1882-2019)
# ------------------------------------------------------------------
axC2 = fig.add_subplot(gs[2, 1])
fm = cv_m["folds"]
fr = cv_r["folds"]
decs = [f"{f['decade'].split('-')[0]}\n-{f['decade'].split('-')[1][2:]}" for f in fm]
rm = [f["r"] for f in fm]
rr = [f["r"] for f in fr]
xd = np.arange(len(decs))

axC2.axhline(0.0, color="#475569", lw=0.9)
axC2.plot(xd, rm, "-o", color=C_MOD, lw=2.0, ms=5.2,
          label=f"MEEUS_MAIN ({cv_m['pos_folds']}/{cv_m['n_folds']} pos, 137y OOS {cv_m['OOS_raw']:+.3f}, {cv_m['Z_circ']:+.1f}σ)")
axC2.plot(xd, rr, "-s", color=C_R3,  lw=1.9, ms=4.8,
          label=f"MEEUS_R3   ({cv_r['pos_folds']}/{cv_r['n_folds']} pos, 137y OOS {cv_r['OOS_raw']:+.3f}, {cv_r['Z_circ']:+.1f}σ)")
axC2.fill_between(xd, rr, rm, where=np.array(rm) >= np.array(rr), color=C_MOD, alpha=0.10, interpolate=True)
axC2.fill_between(xd, rr, rm, where=np.array(rm) <  np.array(rr), color=C_R3,  alpha=0.14, interpolate=True)

axC2.set_xticks(xd)
axC2.set_xticklabels(decs, fontsize=7.6)
axC2.set_ylim(-0.18, 0.80)
axC2.set_xlabel("Held-Out Decade", fontsize=9.2, fontweight="bold", color="#1e293b")
axC2.set_ylabel("OOS Pearson R", fontsize=9.5, fontweight="bold", color="#1e293b")
axC2.set_title("D. 13-Fold Rolling 10-Yr OOS Cross-Validation (1882–2018.83)", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
axC2.grid(True)
axC2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "emi_meeus_main_vs_r3.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
