#!/usr/bin/env python3
"""Plot SOI parameter pruning Pareto frontier and pruned Ada lt.exe fit."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
PARETO_JSON = os.path.join(BASE, "soi_pruning_pareto.json")
OUT_PNG = os.path.join(BASE, "soi_pruning_pareto.png")

rows = json.loads(open(PARETO_JSON).read())
ada_p3 = np.loadtxt("/tmp/ada_P3_NM2_NoHi_NoW3_NoFIR/lte_results.csv", delimiter=",")
ada_p5b = np.loadtxt("/tmp/ada_P5b_NM1_C1Only_NoFIR/lte_results.csv", delimiter=",")

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 10,
})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2),
                               gridspec_kw={"height_ratios": [1.0, 1.1], "hspace": 0.34})

# Panel A: Parameter count vs Train / Holdout r (Pareto frontier)
xs = [r["n_params"] for r in rows]
y_tr = [r["r_tr"] for r in rows]
y_ho = [r["r_ho"] for r in rows]
labels = [r["name"].split(":")[0] for r in rows]

ax1.plot(xs, y_tr, "o-", color="#2c3e50", lw=1.5, ms=6, label="Train r (1882–2000)")
ax1.plot(xs, y_ho, "s-", color="#d95319", lw=1.6, ms=6.5, label="Holdout r (2000.5–2018.5)")

# Highlight Ada lt.exe WRIDGE=0.002 verified points
ada_pts = [
    (55, 0.6605, "Ada P1 (NM=2)", (6, -14)),
    (53, 0.6527, "Ada P3 (NM=2, NoFIR)", (-15, -24)),
    (50, 0.6273, "Ada P5b (NM=1, NoFIR)", (-55, -18)),
]
for xp, yp, lb, offs in ada_pts:
    ax1.scatter([xp], [yp], marker="*", s=130, color="#2b6cb0", zorder=5)
    ax1.annotate(lb, (xp, yp), xytext=offs, textcoords="offset points",
                 fontsize=8.3, color="#2b6cb0", fontweight="bold")

for x, yt, yh, lb in zip(xs, y_tr, y_ho, labels):
    if lb in ("Full R^3 (2) baseline", "P1", "P3", "P5", "P6_ref", "P7_ref"):
        short = "Full (61p)" if "Full" in lb else lb
        ax1.annotate(short, (x, yt), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=8.2, color="#2c3e50")

ax1.axvline(53, color="#2b6cb0", lw=0.9, ls=":", alpha=0.7)
ax1.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax1.set_xlabel("Active Parameter Count (Tidal + Manifold + LTE)")
ax1.set_ylabel("Correlation r")
ax1.set_xlim(40, 63)
ax1.set_ylim(0.05, 0.88)
ax1.set_title("A. SOI Parameter Pruning Pareto Frontier — Train (1882–2000) vs. Holdout (2000.5–2018.5)",
              loc="left", fontweight="bold", fontsize=11)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

# Panel B: Pruned Ada lt.exe time series (P3: NM=2, NoFIR, NoHi, NoW3 & P5b: NM=1, NoFIR)
t = ada_p3[:, 0]
obs = ada_p3[:, 2]
m_tr = t < 2000.0
m_ho = t >= 2000.5
ax2.axvspan(2000.0, 2018.6, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2018.5)")
ax2.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
ax2.plot(t, obs, color="#2c3e50", lw=1.1, alpha=0.85, label="Observed SOI (R^3 (2) Col G)")
ax2.plot(t, ada_p3[:, 1], color="#d95319", lw=1.2, alpha=0.92,
         label=f"Ada P3: NM=2, NoFIR, NoHi, NoW3 (TR={np.corrcoef(ada_p3[m_tr,1], obs[m_tr])[0,1]:+.3f}, HO={np.corrcoef(ada_p3[m_ho,1], obs[m_ho])[0,1]:+.3f})")
ax2.plot(t, ada_p5b[:, 1], color="#2b6cb0", lw=1.05, ls="--", alpha=0.88,
         label=f"Ada P5b: NM=1 (C1 only), NoFIR (TR={np.corrcoef(ada_p5b[m_tr,1], obs[m_tr])[0,1]:+.3f}, HO={np.corrcoef(ada_p5b[m_ho,1], obs[m_ho])[0,1]:+.3f})")
ax2.axhline(0, color="#888888", lw=0.6, ls=":")
ax2.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax2.set_ylabel("SOI")
ax2.set_xlabel("Year")
ax2.set_xlim(1882, 2018.6)
ax2.set_title("B. Pruned & Regularized Ada lt.exe Fits (TIDES=MEEUS_R3, WRIDGE=0.002, Pure 1st-Order IIR)",
              loc="left", fontweight="bold", fontsize=11)
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

fig.suptitle("SOI Parameter Pruning & Regularization Audit (TIDES=MEEUS_R3, No Bessel)",
             fontsize=12, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
