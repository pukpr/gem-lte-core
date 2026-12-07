#!/usr/bin/env python3
"""Render 4-panel Comprehensive NINOx Validation Dashboard."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/ninox_comprehensive_val")
D = json.loads((BASE / "ninox_comprehensive_validation.json").read_text())
OUT_PNG = BASE / "ninox_comprehensive_validation.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.2,
})

fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), gridspec_kw={"hspace": 0.34, "wspace": 0.22})

# Panel A: Pillar 1 — Basin-of-Attraction / Warm-Start Perturbation Recovery
ax = axes[0, 0]
wb = D["pillar1_perturbation"]["winding_basin"]
jb = D["pillar1_perturbation"]["joint_basin"]
lw = [r["level"] * 100 for r in wb]
lj = [r["level"] * 100 for r in jb]
ax.plot(lw, [r["before_TR"] for r in wb], "--o", color="#93c5fd", lw=1.3, label="Winding perturb: Before LM (TR)")
ax.plot(lw, [r["after_TR"]  for r in wb], "-o",  color="#1d4ed8", lw=1.7, label="Winding perturb: After LM (TR)")
ax.plot(lj, [r["before_TR"] for r in jb], "--s", color="#fca5a5", lw=1.3, label="Joint manifold+wind: Before LM (TR)")
ax.plot(lj, [r["after_TR"]  for r in jb], "-s",  color="#dc2626", lw=1.7, label="Joint manifold+wind: After LM (TR)")
ax.axhline(D["pillar1_perturbation"]["warm_TR"], color="#16a34a", ls=":", lw=1.1, label=f"Warm-start baseline ({D['pillar1_perturbation']['warm_TR']:+.3f})")
ax.axvspan(0, 5.5, color="#fef3c7", alpha=0.45, label="Local LM Basin (≤±5%: 80–100% rec.)")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("Initial Perturbation Amplitude (±%)")
ax.set_ylabel("4-Leg Mean Training R (1882–2000)")
ax.set_ylim(0.28, 0.68)
ax.set_title("A. Pillar 1: Basin-of-Attraction & Homotopy LM Recovery", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.5)

# Panel B: Pillar 2 — 14-Fold Rolling 10-Year Out-of-Sample CV (1882-2022)
ax = axes[0, 1]
folds = D["pillar2_rolling_cv"]["folds"]
decs = [f["decade"][:4] for f in folds]
x = np.arange(len(decs))
ax.plot(x, [f["NINO4"]   for f in folds], "-o", color="#2563eb", lw=1.2, ms=4, alpha=0.85, label="NINO4 (14/14+, Z=+9.2σ)")
ax.plot(x, [f["NINO3.4"] for f in folds], "-s", color="#dc2626", lw=1.6, ms=4.5, label="NINO3.4 (14/14+, Z=+9.9σ)")
ax.plot(x, [f["NINO3"]   for f in folds], "-^", color="#16a34a", lw=1.2, ms=4, alpha=0.85, label="NINO3 (14/14+, Z=+9.9σ)")
ax.plot(x, [f["NINO1+2"] for f in folds], ":d", color="#64748b", lw=1.2, ms=4, label="NINO1+2 (14/14+, Z=+7.9σ)")
ax.axhline(0, color="#444444", lw=0.7)
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x[::2])
ax.set_xticklabels([f"{decs[i]}s" for i in range(0, len(decs), 2)], fontsize=8.4)
ax.set_ylim(-0.05, 0.96)
ax.set_xlabel("Held-Out 10-Year Decade (EXCLUDE=TRUE)")
ax.set_ylabel("Out-of-Sample Raw Monthly R")
ax.set_title("B. Pillar 2: 14-Fold Rolling 10-Yr OOS CV (56/56 Leg-Decades > 0!)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=7.4)

# Panel C: Pillar 3 — MZI Folded Mirror Symmetry Z-Scores (Observed vs Model)
ax = axes[1, 0]
legs = ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]
p3 = D["pillar3_mzi_mirror"]
z_obs = [p3[k]["obs_Z"] for k in legs]
z_mod = [p3[k]["mod_Z"] for k in legs]
x3 = np.arange(len(legs))
w = 0.34
b1 = ax.bar(x3 - w/2, z_obs, w, color="#1d4ed8", label="Observed MZI Mirror Z (Mo 11.7–12.3)")
b2 = ax.bar(x3 + w/2, z_mod, w, color="#dc2626", label="MEEUS_MAIN Model MZI Z (Mo 1.7–1.8)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.4, f"+{h:.1f}σ", ha="center", va="bottom", fontsize=7.6)
ax.axhline(2.0, color="#16a34a", ls="--", lw=0.9, label="2σ significance threshold")
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x3); ax.set_xticklabels(legs, fontsize=9.0)
ax.set_ylim(0, 32)
ax.set_ylabel("Coherent MZI Mirror Z-Score (σ)")
ax.set_title("C. Pillar 3: Mach–Zehnder Annual Mirror Symmetry (1.0 cpy)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.8)

# Panel D: Pillar 4 — Independent Subsurface TAO Buoy 20°C Isotherm Validation
ax = axes[1, 1]
regs = ["West", "Central", "East", "Tilt(E-W)"]
p4 = D["pillar4_tao_buoy"]
r_full = [p4[k]["full_R"] for k in regs]
r_oos  = [p4[k]["oos_R"]  for k in regs]
z_oos  = [p4[k]["oos_Z"]  for k in regs]
dtw_o  = [p4[k]["oos_DTW3"] for k in regs]
x4 = np.arange(len(regs))
w4 = 0.28
b1 = ax.bar(x4 - w4/2, r_full, w4, color="#1d4ed8", label="Full 1982–2023 (Mod NINO3.4 vs TAO ISO20)")
b2 = ax.bar(x4 + w4/2, r_oos,  w4, color="#dc2626", label="Strictly OOS 2000–2023 (Mod vs TAO ISO20)")
for i, (bar, zv) in enumerate(zip(b2, z_oos)):
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    dy = 0.025 if h >= 0 else -0.03
    ax.text(bar.get_x() + bar.get_width()/2, h + dy, f"{h:+.2f}\n({zv:+.1f}σ)", ha="center", va=va, fontsize=7.3, fontweight="bold")
ax.axhline(0, color="#444444", lw=0.8)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x4); ax.set_xticklabels(regs, fontsize=9.0)
ax.set_ylim(-0.75, 0.80)
ax.set_ylabel("Correlation with Subsurface TAO 20°C Isotherm (R)")
ax.set_title("D. Pillar 4: Independent TAO Buoy Thermocline Validation (Never Trained)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6)

fig.suptitle("Comprehensive 4-Pillar Statistical Validation — 4-Leg NINOx (TIDES=MEEUS_MAIN, NM=2, F9=−1, besk=0)",
             fontsize=11.6, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.960])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
plt.close(fig)
print(f"Saved {OUT_PNG}")
