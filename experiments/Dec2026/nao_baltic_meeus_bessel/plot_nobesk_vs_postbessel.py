#!/usr/bin/env python3
"""Plot Bessel-free MEEUS_R3 manifold match vs true Post-Bessel dLOD manifold on NAO+Baltic."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES_ALL = json.loads(open(os.path.join(BASE, "nao_baltic_meeus_bessel_results.json")).read())
RES_NB  = json.loads(open(os.path.join(BASE, "nobesk_postbessel_match_results.json")).read())
OUT_PNG = os.path.join(BASE, "nobesk_vs_postbessel_manifolds.png")

d2 = np.loadtxt(os.path.join(BASE, "D2_dLOD_Z52_PostBessel_HO2000", "lte_results.1.csv"), delimiter=",")
nb = np.loadtxt(os.path.join(BASE, "NoBesk_MEEUS_R3_Match", "lte_results.1.csv"), delimiter=",")
m2 = np.loadtxt(os.path.join(BASE, "M2_MEEUS_R3_PostBessel_HO2000", "lte_results.1.csv"), delimiter=",")

t = d2[:, 0]
def znorm_tr(x):
    m = t < 2000.0
    return (x - np.mean(x[m])) / np.std(x[m])

f_d2 = znorm_tr(d2[:, 3])
f_nb = znorm_tr(nb[:, 3])
f_m2 = znorm_tr(m2[:, 3])
# Flip sign if negatively correlated on train
if np.corrcoef(f_nb[t < 2000], f_d2[t < 2000])[0, 1] < 0:
    f_nb = -f_nb
if np.corrcoef(f_m2[t < 2000], f_d2[t < 2000])[0, 1] < 0:
    f_m2 = -f_m2

print("Manifold CC(NoBesk_Match, dLOD_PostBessel): TR=", round(float(np.corrcoef(f_nb[t<2000], f_d2[t<2000])[0,1]), 4),
      "HO=", round(float(np.corrcoef(f_nb[t>=2000], f_d2[t>=2000])[0,1]), 4))
print("Manifold std in 2000-2025: d2=", round(float(np.std(f_d2[t>=2000])), 3),
      "nb=", round(float(np.std(f_nb[t>=2000])), 3))

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.8,
})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.8),
                               gridspec_kw={"height_ratios": [1.15, 0.95], "hspace": 0.36})

ax1.axvspan(2000.0, 2025.8, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2025)")
ax1.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
ax1.plot(t, f_d2, color="#2b6cb0", lw=1.5, alpha=0.9, label="Target: dLOD Z52 Post-Bessel Manifold (besk = 0.201)")
ax1.plot(t, f_nb, color="#d95319", lw=1.15, alpha=0.9,
         label=f"Bessel-FREE MEEUS_R3 Matched (besk = 0): TR r = {RES_NB['NoBesk_MEEUS_R3_Match']['manifold_match']['cc_man_tr']:+.3f}, HO r = {RES_NB['NoBesk_MEEUS_R3_Match']['manifold_match']['cc_man_ho']:+.3f}")
ax1.plot(t, f_m2, color="#16a34a", lw=1.0, ls="--", alpha=0.8, label="MEEUS_R3 WITH Post-Bessel (besk = 0.201)")
ax1.axhline(0, color="#888888", lw=0.6, ls=":")
ax1.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax1.set_ylabel("Manifold (train z-score)")
ax1.set_xlabel("Year")
ax1.set_xlim(1880, 2025.5)
ax1.set_title("A. Can Bessel-Free MEEUS_R3 (besk = 0) Mimic the Post-Bessel NAO/Baltic Manifold? (Matches 1880–2000, Diverges 2000–2025)",
              loc="left", fontweight="bold", fontsize=10.5)
ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)

# Panel B: Bar chart of 2000-2025 Holdout across Post-Bessel vs ALL Bessel-free variants
bars = [
    ("D2: dLOD Z52\nPost-Bessel\n(besk=0.201)",   RES_ALL["D2_dLOD_Z52_PostBessel_HO2000"]["mean_TR"], RES_ALL["D2_dLOD_Z52_PostBessel_HO2000"]["mean_HO"]),
    ("M2: MEEUS_R3\nPost-Bessel\n(besk=0.201)",   RES_ALL["M2_MEEUS_R3_PostBessel_HO2000"]["mean_TR"], RES_ALL["M2_MEEUS_R3_PostBessel_HO2000"]["mean_HO"]),
    ("NoBesk Match\nMEEUS_R3\n(besk=0)",          RES_NB["NoBesk_MEEUS_R3_Match"]["ada_eval"]["mean_TR"], RES_NB["NoBesk_MEEUS_R3_Match"]["ada_eval"]["mean_HO"]),
    ("NoBesk Match\nMEEUS_R3+Mt\n(besk=0)",       RES_NB["NoBesk_MEEUS_R3_Mt_Match"]["ada_eval"]["mean_TR"], RES_NB["NoBesk_MEEUS_R3_Mt_Match"]["ada_eval"]["mean_HO"]),
    ("M4: MEEUS_R3\nFree Refine\n(besk=0)",       RES_ALL["M4_MEEUS_R3_NoBessel_HO2000"]["mean_TR"], RES_ALL["M4_MEEUS_R3_NoBessel_HO2000"]["mean_HO"]),
]
x = np.arange(len(bars))
w = 0.28
ax2.bar(x - 0.5*w, [b[1] for b in bars], w, color="#2c3e50", label="2-Leg Mean Train r (1880–2000)")
ax2.bar(x + 0.5*w, [b[2] for b in bars], w, color="#d95319", label="2-Leg Mean Holdout r (2000–2025)")
ax2.axvline(1.5, color="#888888", lw=1.0, ls=":")
ax2.axhline(0, color="#444444", lw=0.8)
ax2.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([b[0] for b in bars], fontsize=8.8)
ax2.set_ylabel("2-Leg Mean r (NAO + Baltic)")
ax2.set_ylim(-0.18, 0.56)
ax2.set_title("B. NAO + Baltic 2000–2025 Holdout — Every Bessel-Free Variant Overfits (HO < 0); Both Post-Bessel Models Stay Positive",
              loc="left", fontweight="bold", fontsize=10.5)
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

fig.suptitle("Bessel-Free MEEUS_R3 vs. True Post-Bessel Manifold on NAO + Baltic MSL",
             fontsize=12, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
