#!/usr/bin/env python3
"""Plot PDO Mt (9.133 d) multidecadal arch perturbation study."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.loads(open(os.path.join(BASE, "pdo_mt_perturbation_results.json")).read())
OUT_PNG = os.path.join(BASE, "pdo_mt_perturbation.png")

a_pure = np.loadtxt(os.path.join(BASE, "B1_MEEUS_R3_Pure_B8_982_TREND0", "lte_results.csv"), delimiter=",")
a_mt   = np.loadtxt(os.path.join(BASE, "B2c_MEEUS_R3_Mt1x_B8_995_TREND0", "lte_results.csv"), delimiter=",")
a_z52  = np.loadtxt(os.path.join(BASE, "A1_Z52_Full_MtON_TREND0", "lte_results.csv"), delimiter=",")

t = a_pure[:, 0]
obs = a_pure[:, 2]
m_post = (t >= 2018.6) & (t <= 2022.5)
print("Strict post-XLSM 2018.6-2022.5 PDO CC:")
print("  B1 Pure MEEUS_R3 (flat):", round(float(np.corrcoef(a_pure[m_post, 1], obs[m_post])[0, 1]), 4))
print("  B2c MEEUS_R3 + Mt 1x:   ", round(float(np.corrcoef(a_mt[m_post, 1], obs[m_post])[0, 1]), 4))
print("  A1 dLOD Z52 (arched):   ", round(float(np.corrcoef(a_z52[m_post, 1], obs[m_post])[0, 1]), 4))

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.8,
})

fig, axes = plt.subplots(3, 1, figsize=(14, 10.2),
                         gridspec_kw={"height_ratios": [1.25, 0.95, 0.95], "hspace": 0.34})

# Panel A: PDO time series (TREND=FALSE, isolating pure manifold!)
ax = axes[0]
ax.axvspan(2000.0, 2022.1, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2022)")
ax.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
ax.plot(t, obs, color="#2c3e50", lw=0.8, alpha=0.72, label="Observed PDO (monthly)")
ax.plot(t, a_pure[:, 1], color="#d95319", lw=1.35, alpha=0.95,
        label=f"Pure MEEUS_R3 (flat, Arch=12%): TR={RES['B1_MEEUS_R3_Pure_B8_982_TREND0']['TR']:+.3f}, HO={RES['B1_MEEUS_R3_Pure_B8_982_TREND0']['HO']:+.3f} (9mo {RES['B1_MEEUS_R3_Pure_B8_982_TREND0']['HO_9mo']:+.3f})")
ax.plot(t, a_mt[:, 1], color="#16a34a", lw=1.05, ls="-.", alpha=0.85,
        label=f"MEEUS_R3 + Mt 1x (B8=0.995, Arch=92%): TR={RES['B2c_MEEUS_R3_Mt1x_B8_995_TREND0']['TR']:+.3f}, HO={RES['B2c_MEEUS_R3_Mt1x_B8_995_TREND0']['HO']:+.3f}")
ax.plot(t, a_z52[:, 1], color="#2b6cb0", lw=1.05, ls="--", alpha=0.85,
        label=f"dLOD Z52 (arched, Arch=87%): TR={RES['A1_Z52_Full_MtON_TREND0']['TR']:+.3f}, HO={RES['A1_Z52_Full_MtON_TREND0']['HO']:+.3f}")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("PDO")
ax.set_xlim(1880, 2022.1)
ax.set_title("A. PDO Fit & Forward Holdout (2000–2022, TREND=FALSE) — Flat MEEUS_R3 vs. Arched Mt/dLOD Manifolds",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4, ncol=2)

# Panel B: Normalized Manifolds (flat vs arched!)
ax = axes[1]
def znorm(x): return (x - np.mean(x)) / np.std(x)
ax.axvspan(2000.0, 2022.1, color="#fef3c7", alpha=0.55, zorder=0)
ax.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
ax.plot(t, znorm(a_pure[:, 3]), color="#d95319", lw=1.0, alpha=0.9, label="Pure MEEUS_R3 Manifold (flat, >15yr var = 12.2%)")
ax.plot(t, znorm(a_mt[:, 3]), color="#16a34a", lw=1.25, alpha=0.9, label="MEEUS_R3 + Mt 1x (B8=0.995) Manifold (arched, >15yr var = 92.1%)")
ax.plot(t, znorm(a_z52[:, 3]), color="#2b6cb0", lw=1.2, ls="--", alpha=0.85, label="dLOD Z52 Manifold (arched, >15yr var = 87.1%)")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Manifold (z-score)")
ax.set_xlabel("Year")
ax.set_xlim(1880, 2022.1)
ax.set_title("B. Underlying Manifolds (z-normalized) — Flat MEEUS_R3 vs. Multidecadal Arches",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6, ncol=2)

# Panel C: Summary bar comparison (TR vs HO vs MD_15yr across key arms)
ax = axes[2]
bars = [
    ("dLOD Z52\n(Arched 87%)",          "A1_Z52_Full_MtON_TREND0"),
    ("dLOD Z52\n(Mt=0, Besk=0)",        "A3_Z52_Mt0_Besk0_TREND0"),
    ("MEEUS_R3 Pure\n(Flat 12%, T0)",   "B1_MEEUS_R3_Pure_B8_982_TREND0"),
    ("MEEUS_R3 Pure\n(Flat 12%, T1)",   "B1_MEEUS_R3_Pure_B8_982_TREND1"),
    ("MEEUS_R3 + Mt1x\n(B8=.982, 80%)", "B2a_MEEUS_R3_Mt1x_B8_982_TREND0"),
    ("MEEUS_R3 + Mt1x\n(B8=.995, 92%)", "B2c_MEEUS_R3_Mt1x_B8_995_TREND0"),
    ("MEEUS_R3 + Mt1x\n(Refined, 92%)", "B4_MEEUS_R3_Mt1x_995_Refined_TREND0"),
]
x = np.arange(len(bars))
w = 0.25
tr_v = [RES[k]["TR"] for _, k in bars]
ho_v = [RES[k]["HO"] for _, k in bars]
md_v = [RES[k]["MD_15yr"] for _, k in bars]

ax.bar(x - w, tr_v, w, color="#2c3e50", label="Train r (1880–2000)")
ax.bar(x,     ho_v, w, color="#d95319", label="Holdout r (2000–2022)")
ax.bar(x + w, md_v, w, color="#2b6cb0", alpha=0.8, label="Multidecadal >15yr r (in-sample)")
ax.axhline(0, color="#444444", lw=0.8)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([lb for lb, _ in bars], fontsize=8.6)
ax.set_ylabel("Correlation r")
ax.set_ylim(-0.35, 0.85)
ax.set_title("C. Perturbation Summary — Multidecadal Arch Boosts In-Sample >15yr Fit but Hurts 2000–2022 PDO Holdout",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8, ncol=3)

fig.suptitle("PDO Perturbation Study: Is the Aliased Mt (9.133 d) Multidecadal Arch Needed?",
             fontsize=12.5, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
