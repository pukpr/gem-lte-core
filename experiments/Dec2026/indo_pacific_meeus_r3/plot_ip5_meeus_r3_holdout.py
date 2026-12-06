#!/usr/bin/env python3
"""Render clean white-background 5-leg Indo-Pacific + shared MEEUS_R3 manifold holdout figure."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(BASE, "MEEUS_R3_REFINE_TRI9_HO2000")
OUT_PNG = os.path.join(BASE, "ip5_meeus_r3_holdout2000.png")

LEGS = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "IODE"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.5,
})

fig, axes = plt.subplots(6, 1, figsize=(14, 12.2), sharex=True,
                         gridspec_kw={"height_ratios": [1, 1, 1, 1, 1, 0.9], "hspace": 0.30})

man_shared = None
t_shared = None

for idx, name in enumerate(LEGS):
    a = np.loadtxt(os.path.join(RUN_DIR, f"lte_results.{idx+1}.csv"), delimiter=",")
    t, mod, obs, man = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    if man_shared is None:
        t_shared, man_shared = t, man

    m_tr = (t < 2000.0)
    m_ho = (t >= 2000.5) & (t <= 2022.5)
    m_post = (t >= 2018.6) & (t <= 2022.5)
    c_tr = np.corrcoef(mod[m_tr], obs[m_tr])[0, 1]
    c_ho = np.corrcoef(mod[m_ho], obs[m_ho])[0, 1]
    c_post = np.corrcoef(mod[m_post], obs[m_post])[0, 1]

    ax = axes[idx]
    ax.axvspan(2000.0, 2018.58, color="#fef3c7", alpha=0.55, zorder=0)
    ax.axvspan(2018.58, 2022.5, color="#fee2e2", alpha=0.65, zorder=0)
    ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
    ax.axvline(2018.58, color="#b91c1c", lw=0.9, ls=":", zorder=1)
    ax.plot(t, obs, color="#2c3e50", lw=0.75, alpha=0.80, label="Observed")
    ax.plot(t, mod, color="#d95319", lw=1.05, alpha=0.92, label="MEEUS_R3 Model")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel(name)
    ax.set_title(
        f"{name}  |  Train 1880–2000: r = {c_tr:+.3f}   |   Holdout 2000–2022: r = {c_ho:+.3f}   |   Strict Post-XLSM 2018.6–2022.5: r = {c_post:+.3f}",
        loc="left", fontweight="bold", fontsize=10,
    )
    if idx == 0:
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, ncol=2)

# Bottom panel: shared Bessel-free MEEUS_R3 manifold
ax = axes[5]
ax.axvspan(2000.0, 2018.58, color="#fef3c7", alpha=0.55, zorder=0, label="SST Holdout (2000–2018.6)")
ax.axvspan(2018.58, 2022.5, color="#fee2e2", alpha=0.65, zorder=0, label="Blind Post-XLSM Future (2018.6–2022.5)")
ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
ax.axvline(2018.58, color="#b91c1c", lw=0.9, ls=":", zorder=1)
ax.plot(t_shared, man_shared, color="#2b6cb0", lw=1.05, alpha=0.95, label="Shared MEEUS_R3 Manifold F(t) (besk = 0)")
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Manifold F(t)")
ax.set_xlabel("Year")
ax.set_title("Shared Bessel-Free Analytic Meeus Ch. 47 R^3 (2) Manifold F(t) (0 Free Tidal Factors, NM = 3, OUT_FILTER = TRI9)",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3, ncol=3)
ax.set_xlim(1880, 2022.5)

fig.suptitle("5-Leg Equatorial Indo-Pacific Holdout (2000–2022) — Warm-Started Analytic TIDES=MEEUS_R3 (No Bessel)",
             fontsize=12, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.978])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
