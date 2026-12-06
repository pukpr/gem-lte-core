#!/usr/bin/env python3
"""Plot Post-Bessel TIDES=MEEUS_R3 vs dLOD Z52 on 2-leg NAO + Baltic MSL."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.loads(open(os.path.join(BASE, "nao_baltic_meeus_bessel_results.json")).read())
OUT_PNG = os.path.join(BASE, "nao_baltic_meeus_bessel.png")

m2_nao = np.loadtxt(os.path.join(BASE, "M2_MEEUS_R3_PostBessel_HO2000", "lte_results.1.csv"), delimiter=",")
m2_bal = np.loadtxt(os.path.join(BASE, "M2_MEEUS_R3_PostBessel_HO2000", "lte_results.2.csv"), delimiter=",")
d2_nao = np.loadtxt(os.path.join(BASE, "D2_dLOD_Z52_PostBessel_HO2000", "lte_results.1.csv"), delimiter=",")
d2_bal = np.loadtxt(os.path.join(BASE, "D2_dLOD_Z52_PostBessel_HO2000", "lte_results.2.csv"), delimiter=",")

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.5,
})

fig, axes = plt.subplots(3, 1, figsize=(14, 9.6),
                         gridspec_kw={"height_ratios": [1.05, 1.05, 0.95], "hspace": 0.34})

# Panel A: NAO (2000-2025 Holdout)
ax = axes[0]
ax.axvspan(2000.0, 2025.8, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2025)")
ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
ax.plot(m2_nao[:, 0], m2_nao[:, 2], color="#2c3e50", lw=0.7, alpha=0.70, label="Observed NAO")
ax.plot(m2_nao[:, 0], m2_nao[:, 1], color="#d95319", lw=1.05, alpha=0.92,
        label=f"MEEUS_R3 Post-Bessel (besk=0.201): TR={RES['M2_MEEUS_R3_PostBessel_HO2000']['per_leg']['NAO']['TR']:+.3f}, HO={RES['M2_MEEUS_R3_PostBessel_HO2000']['per_leg']['NAO']['HO']:+.3f}")
ax.plot(d2_nao[:, 0], d2_nao[:, 1], color="#2b6cb0", lw=0.9, ls="--", alpha=0.80,
        label=f"dLOD Z52 Post-Bessel (besk=0.201): TR={RES['D2_dLOD_Z52_PostBessel_HO2000']['per_leg']['NAO']['TR']:+.3f}, HO={RES['D2_dLOD_Z52_PostBessel_HO2000']['per_leg']['NAO']['HO']:+.3f}")
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("NAO")
ax.set_xlim(1880, 2026)
ax.set_title("A. NAO — Post-Bessel TIDES=MEEUS_R3 vs. dLOD Z52 (Train 1880–2000, Holdout 2000–2025)",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)

# Panel B: Baltic MSL (baltic_3pt_na)
ax = axes[1]
ax.axvspan(2000.0, 2025.8, color="#fef3c7", alpha=0.55, zorder=0)
ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
ax.plot(m2_bal[:, 0], m2_bal[:, 2], color="#2c3e50", lw=0.7, alpha=0.70, label="Observed Baltic MSL (baltic_3pt_na)")
ax.plot(m2_bal[:, 0], m2_bal[:, 1], color="#d95319", lw=1.05, alpha=0.92,
        label=f"MEEUS_R3 Post-Bessel: TR={RES['M2_MEEUS_R3_PostBessel_HO2000']['per_leg']['BALTIC_NA']['TR']:+.3f}, HO={RES['M2_MEEUS_R3_PostBessel_HO2000']['per_leg']['BALTIC_NA']['HO']:+.3f}")
ax.plot(d2_bal[:, 0], d2_bal[:, 1], color="#2b6cb0", lw=0.9, ls="--", alpha=0.80,
        label=f"dLOD Z52 Post-Bessel: TR={RES['D2_dLOD_Z52_PostBessel_HO2000']['per_leg']['BALTIC_NA']['TR']:+.3f}, HO={RES['D2_dLOD_Z52_PostBessel_HO2000']['per_leg']['BALTIC_NA']['HO']:+.3f}")
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Baltic MSL (mm)")
ax.set_xlim(1880, 2026)
ax.set_title("B. Baltic MSL (baltic_3pt_na) — Post-Bessel TIDES=MEEUS_R3 vs. dLOD Z52",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)

# Panel C: Summary bar chart comparing Full vs HO2000 and Post-Bessel vs No-Bessel
ax = axes[2]
bars = [
    ("D1: dLOD Z52\nPost-Bessel (Full)", "D1_dLOD_Z52_PostBessel_Full", True),
    ("M1: MEEUS_R3\nPost-Bessel (Full)", "M1_MEEUS_R3_PostBessel_Full", True),
    ("M3: MEEUS_R3\nNo-Bessel (Full)",   "M3_MEEUS_R3_NoBessel_Full",   True),
    ("D2: dLOD Z52\nPost-Bessel (HO2k)", "D2_dLOD_Z52_PostBessel_HO2000", False),
    ("M2: MEEUS_R3\nPost-Bessel (HO2k)", "M2_MEEUS_R3_PostBessel_HO2000", False),
    ("M4: MEEUS_R3\nNo-Bessel (HO2k)",   "M4_MEEUS_R3_NoBessel_HO2000",   False),
]
x = np.arange(len(bars))
w = 0.25
tr_v = [RES[k]["mean_TR"] for _, k, _ in bars]
ho_v = [RES[k]["mean_HO"] for _, k, _ in bars]
ax.bar(x - 0.5*w, tr_v, w, color="#2c3e50", label="2-Leg Mean Train r (1880–2000)")
ax.bar(x + 0.5*w, ho_v, w, color="#d95319", label="2-Leg Mean Post-2000 r (in-sample for Full; OOS for HO2k)")
ax.axvline(2.5, color="#888888", lw=1.0, ls=":")
ax.axhline(0, color="#444444", lw=0.8)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([lb for lb, _, _ in bars], fontsize=8.6)
ax.set_ylabel("2-Leg Mean r")
ax.set_ylim(-0.18, 0.56)
ax.set_title("C. Summary — Post-Bessel (besk=0.201) Enables MEEUS_R3 on NAO+Baltic & Prevents No-Bessel Overfitting (-0.115 -> +0.049 HO)",
             loc="left", fontweight="bold", fontsize=10.5)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

fig.suptitle("Post-Bessel Manifold Compatibility Test: TIDES=MEEUS_R3 vs. dLOD Z52 on NAO + Baltic MSL",
             fontsize=12.2, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
