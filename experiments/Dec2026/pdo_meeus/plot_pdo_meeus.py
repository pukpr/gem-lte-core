#!/usr/bin/env python3
"""4-Panel PDO Dashboard: MEEUS_MAIN vs MEEUS_R3 Fits, Spectral Budget, and Path to TR R > 0.70."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/pdo_meeus")
D = json.loads((DIR / "pdo_meeus_results.json").read_text())

t = np.array(D["t"])
obs = np.array(D["obs"])
m = t >= 1882.0
tp = t[m]
obsp = obs[m]

f_main = D["fits"]["MEEUS_MAIN_NM2_noTrend"]
f_r3   = D["fits"]["MEEUS_R3_NM2_noTrend"]
pm = np.array(f_main["pred"])[m]
pr = np.array(f_r3["pred"])[m]
cv_m = D["rolling_cv"]["MEEUS_MAIN_NM2"]
cv_r = D["rolling_cv"]["MEEUS_R3_NM2"]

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
C_R3   = "#0f766e"   # teal = MEEUS_R3

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.4), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.085, wspace=0.19, hspace=0.33)

fig.suptitle(
    "Pacific Decadal Oscillation (pdo.dat, 1882–2022): TIDES=MEEUS_MAIN vs. TIDES=MEEUS_R3 & Path to R > 0.70",
    fontsize=14.3, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Zero-shot canonical ENSO manifold & NM=2 windings (F9 = -1, besk = 0, TREND = FALSE)  |  "
    "MEEUS_MAIN captures R=+0.909 of the >25 yr PDO arch; reaching R>0.70 requires 2-timescale memory + weather filtering",
    fontsize=9.6, color="#475569", ha="left"
)

# ------------------------------------------------------------------
# Panel A: MEEUS_MAIN Full Span
# ------------------------------------------------------------------
ax = axes[0, 0]
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
ax.plot(tp, obsp, color=C_OBS, lw=0.95, alpha=0.82, label="Observed pdo.dat")
ax.plot(tp, pm,   color=C_MOD, lw=1.35, alpha=0.92, label="MEEUS_MAIN (NM=2, 54 DOF)")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-3.6, 3.6)
ax.set_ylabel("PDO Index", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title(
    f"A. TIDES=MEEUS_MAIN  |  TR {f_main['TR_raw']:+.3f}, HO {f_main['HO_raw']:+.3f} (DTW3 {f_main['HO_DTW3']:+.3f}), "
    f"140y CV {cv_m['OOS_raw']:+.3f} ({cv_m['Z_circ']:+.1f}σ, 14/14)",
    fontsize=9.9, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel B: MEEUS_R3 Full Span
# ------------------------------------------------------------------
ax = axes[0, 1]
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
ax.plot(tp, obsp, color=C_OBS, lw=0.95, alpha=0.82, label="Observed pdo.dat")
ax.plot(tp, pr,   color=C_MOD, lw=1.35, alpha=0.92, label="MEEUS_R3 (NM=2, 53 DOF)")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-3.6, 3.6)
ax.set_ylabel("PDO Index", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title(
    f"B. TIDES=MEEUS_R3  |  TR {f_r3['TR_raw']:+.3f}, HO {f_r3['HO_raw']:+.3f} (DTW3 {f_r3['HO_DTW3']:+.3f}), "
    f"140y CV {cv_r['OOS_raw']:+.3f} ({cv_r['Z_circ']:+.1f}σ, 13/14)",
    fontsize=9.9, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel C: Spectral Variance Budget & Band-by-Band Skill
# ------------------------------------------------------------------
ax = axes[1, 0]
bud = D["spectral_budget"]
bkeys = list(bud.keys())
blbls = [f"{k.split(' (')[0]}\n({k.split('(')[1]}\n[{bud[k]['var_pct']:.1f}% var]" for k in bkeys]
rm = [bud[k]["main_r"] for k in bkeys]
rr = [bud[k]["r3_r"] for k in bkeys]
xb = np.arange(len(bkeys))
w = 0.34
b1 = ax.bar(xb - w/2, rm, w, color=C_MOD, alpha=0.88, label="MEEUS_MAIN (AR2, τ≈17.3 yr)")
b2 = ax.bar(xb + w/2, rr, w, color=C_R3,  alpha=0.88, label="MEEUS_R3 (AR1, τ≈4.6 yr)")

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.022, f"{h:+.2f}",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e293b")

ax.axhline(0.70, color="#64748b", ls="--", lw=1.0, label="R = 0.70 target")
ax.set_xticks(xb)
ax.set_xticklabels(blbls, fontsize=8.4, fontweight="bold")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Band-Passed Correlation R (1882–2000)", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title("C. Spectral Variance Budget & Band-by-Band Skill of pdo.dat", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# Panel D: Ablation Roadmap to TR R > 0.70 (TR & HO)
# ------------------------------------------------------------------
ax = axes[1, 1]
abls = D["ablations"][:7]  # steps 0..6
short_lbls = [
    "0. Base\nNM=2",
    "1. +12m\nAR1",
    "2. +2-TS\nManifold",
    "3. +MD\nArch",
    "4. Comb\n(raw mo)",
    "5. Comb\n(12m avg)",
    "6. Comb\n(36m avg)",
]
xa = np.arange(len(short_lbls))
m_tr = [a["main_TR"] for a in abls]
m_ho = [a["main_HO"] for a in abls]
r_tr = [a["r3_TR"] for a in abls]
r_ho = [a["r3_HO"] for a in abls]

ax.axhline(0.70, color="#dc2626", ls="--", lw=1.2, alpha=0.75, label="TR R = 0.70 threshold")
ax.plot(xa, m_tr, "-o",  color=C_MOD, lw=2.2, ms=6.0, label="MEEUS_MAIN TR (1882–2000)")
ax.plot(xa, m_ho, "--^", color=C_MOD, lw=1.6, ms=5.2, alpha=0.75, label="MEEUS_MAIN HO (2000–2022)")
ax.plot(xa, r_tr, "-s",  color=C_R3,  lw=2.0, ms=5.5, label="MEEUS_R3 TR (1882–2000)")
ax.plot(xa, r_ho, "--v", color=C_R3,  lw=1.5, ms=4.8, alpha=0.75, label="MEEUS_R3 HO (2000–2022)")

for i, (v_tr, v_ho) in enumerate(zip(m_tr, m_ho)):
    if i in (0, 2, 4, 5, 6):
        ax.text(i, v_tr + 0.025, f"{v_tr:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")

ax.set_xticks(xa)
ax.set_xticklabels(short_lbls, fontsize=8.0, fontweight="bold")
ax.set_ylim(0.18, 0.94)
ax.set_ylabel("Pearson Correlation R", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title("D. Mechanism Ablation Roadmap: What Is Needed for TR R > 0.70?", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "pdo_meeus_main_vs_r3.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
