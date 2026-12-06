#!/usr/bin/env python3
"""
SOI Time-Series Fit + Aligned Bottom Manifold (1880-2018)
=========================================================
Clean white-background 3-panel figure comparing:
  - Observed SOI (soi_fit.xlsm Col G)
  - Ada lt.exe eq5_asym626_F9 fit (CC_raw=+0.736, CC_9mo=+0.861, dLOD=0.981)
  - Excel soi_fit.xlsm Col T model (CC_raw=+0.687, CC_9mo=+0.825)
  - Aligned bottom manifolds: Excel Col R, Ada Dec2026/soi projection
    (CC=+0.753 vs Col R), and Ada eq5_asym626_F9 manifold.
"""

import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_soi_plot")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
SOI_DIR = ROOT / "soi"
EQ5_CSV = ROOT / "soi_xlsm_equiv/eq5_asym626_F9/lte_results.csv"
SOI_PROJ_CSV = SOI_DIR / "lte_results.csv"
XLSM_NPZ = ROOT / "soi_xlsm_equiv/xlsm_main_extracted.npz"
OUT_PNG = SOI_DIR / "soi_xlsm_vs_ada_fit.png"


def znorm(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def ma(x, w=9):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def main():
    xl = np.load(XLSM_NPZ)
    a_eq = np.loadtxt(EQ5_CSV, delimiter=",")
    a_pr = np.loadtxt(SOI_PROJ_CSV, delimiter=",")

    ok = (a_eq[:, 2] != 0.0) & (a_eq[:, 0] >= 1880.25) & (a_eq[:, 0] <= 2018.55)
    t = a_eq[ok, 0]
    m_eq = a_eq[ok, 1]
    obs = a_eq[ok, 2]
    f_eq = a_eq[ok, 3]

    # Align Excel Col T, Col R, and Dec2026/soi projected manifold onto t
    ok_t = np.isfinite(xl["T"])
    ok_r = np.isfinite(xl["R"])
    m_xl = np.interp(t, xl["F"][ok_t], xl["T"][ok_t])
    f_xl = np.interp(t, xl["F"][ok_r], xl["R"][ok_r])
    f_pr = np.interp(t, a_pr[:, 0], a_pr[:, 3])

    cc_eq_raw = float(np.corrcoef(obs, m_eq)[0, 1])
    cc_xl_raw = float(np.corrcoef(obs, m_xl)[0, 1])
    obs_9, meq_9, mxl_9 = ma(obs, 9)[4:-4], ma(m_eq, 9)[4:-4], ma(m_xl, 9)[4:-4]
    t9 = t[4:-4]
    cc_eq_9 = float(np.corrcoef(obs_9, meq_9)[0, 1])
    cc_xl_9 = float(np.corrcoef(obs_9, mxl_9)[0, 1])
    cc_fpr_r = float(np.corrcoef(f_pr, f_xl)[0, 1])

    plt.rcdefaults()
    fig, axes = plt.subplots(
        3, 1, figsize=(15.5, 9.8), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.1, 0.95], "hspace": 0.28},
        facecolor="white",
    )

    # Panel 1: Raw SOI Col G vs Ada eq5_asym626_F9 & Excel Col T
    ax0 = axes[0]
    ax0.set_facecolor("white")
    ax0.axhline(0.0, color="#bdc3c7", lw=0.6)
    ax0.plot(t, znorm(obs), color="#2c3e50", lw=0.95, alpha=0.88, label="Observed SOI (soi_fit.xlsm Col G, z-score)")
    ax0.plot(t, znorm(m_eq), color="#d95319", lw=1.10, alpha=0.94, label=f"Ada lt.exe Z52 (asym=6.26, dLOD=0.981) [r = {cc_eq_raw:+.3f}]")
    ax0.plot(t, znorm(m_xl), color="#1f77b4", lw=0.90, ls="--", alpha=0.65, label=f"Excel soi_fit.xlsm Col T [r = {cc_xl_raw:+.3f}]")
    ax0.set_title(
        f"(A) Monthly SOI (1880–2018)  |  Ada lt.exe r = {cc_eq_raw:+.3f}  |  Excel Col T r = {cc_xl_raw:+.3f}",
        loc="left", fontsize=10.2, fontweight="bold", pad=4,
    )
    ax0.set_ylabel("SOI (z-score)", fontsize=9.8)
    ax0.legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cccccc")
    ax0.grid(True, ls=":", lw=0.6, color="#cccccc")

    # Panel 2: Mildly Filtered (9-mo MA) SOI vs Models
    ax1 = axes[1]
    ax1.set_facecolor("white")
    ax1.axhline(0.0, color="#bdc3c7", lw=0.6)
    ax1.plot(t9, znorm(obs_9), color="#2c3e50", lw=1.20, alpha=0.90, label="Observed SOI (9-mo MA, z-score)")
    ax1.plot(t9, znorm(meq_9), color="#d95319", lw=1.30, alpha=0.95, label=f"Ada lt.exe Z52 (9-mo MA) [r = {cc_eq_9:+.3f}]")
    ax1.plot(t9, znorm(mxl_9), color="#1f77b4", lw=1.05, ls="--", alpha=0.72, label=f"Excel Col T (9-mo MA) [r = {cc_xl_9:+.3f}]")
    ax1.set_title(
        f"(B) Mildly Filtered SOI (9-Month Moving Average)  |  Ada lt.exe r = {cc_eq_9:+.3f}  |  Excel Col T r = {cc_xl_9:+.3f}",
        loc="left", fontsize=10.2, fontweight="bold", pad=4,
    )
    ax1.set_ylabel("SOI 9-mo (z)", fontsize=9.8)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cccccc")
    ax1.grid(True, ls=":", lw=0.6, color="#cccccc")

    # Panel 3: Aligned Bottom Manifolds
    ax2 = axes[2]
    ax2.set_facecolor("white")
    ax2.axhline(0.0, color="#bdc3c7", lw=0.6)
    ax2.plot(t, znorm(f_xl), color="#2c3e50", lw=1.25, label="Excel Col R Manifold (DiffEq, z-score)")
    ax2.plot(t, znorm(f_pr), color="#1f77b4", lw=1.10, alpha=0.88,
             label=f"Ada Dec2026/soi Projected Manifold (IMPULSE_BG+SIN_POW) [r vs Col R = {cc_fpr_r:+.3f}]")
    ax2.plot(t, znorm(f_eq), color="#d95319", lw=1.00, ls="--", alpha=0.80,
             label="Ada Z52 (asym=6.26) Manifold F_LTE(t) [z]")
    ax2.set_title(
        f"(C) Aligned Bottom Manifolds F_LTE(t)  |  Ada Projected vs. Excel Col R: r = {cc_fpr_r:+.3f}",
        loc="left", fontsize=10.2, fontweight="bold", pad=4,
    )
    ax2.set_ylabel("Manifold [z]", fontsize=9.8)
    ax2.set_xlabel("Year", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True, facecolor="white", edgecolor="#cccccc")
    ax2.grid(True, ls=":", lw=0.6, color="#cccccc")
    ax2.set_xlim(1880.0, 2019.0)
    ax2.set_xticks(np.arange(1880, 2021, 20))

    fig.suptitle("SOI (1880–2018): Ada lt.exe Fit vs. soi_fit.xlsm with Aligned Bottom Manifolds",
                 fontsize=12.8, fontweight="bold", y=0.975, color="#111111")
    fig.subplots_adjust(top=0.915, bottom=0.055, left=0.060, right=0.985)
    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
