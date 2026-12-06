#!/usr/bin/env python3
"""Render unified comparison: Excel soi_fit.xlsm (R^3 (2)) vs single Ada lt.exe run."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
XLSM_NPZ = os.path.join(BASE, "..", "soi_xlsm_equiv", "xlsm_R3_2_extracted.npz")
ADA_CSV = os.path.join(BASE, "lte_results.csv")
OUT_PNG = os.path.join(BASE, "soi_xlsm_vs_ada_fit.png")

d = np.load(XLSM_NPZ)
F_xl, G_xl, R_xl, T_xl = d["F"], d["G"], d["R"], d["T"]

res = np.loadtxt(ADA_CSV, delimiter=",")
t_a, mod_a, obs_a, man_a = res[:, 0], res[:, 1], res[:, 2], res[:, 3]

mo = np.isfinite(F_xl) & (F_xl >= 1880.0) & (F_xl <= 2025.0)
r_i = np.interp(t_a, F_xl[mo], np.where(np.isnan(R_xl[mo]), 0.0, R_xl[mo]))
t_i = np.interp(t_a, F_xl[mo], np.where(np.isnan(T_xl[mo]), 0.0, T_xl[mo]))

m_full = (t_a >= 1882.0) & (t_a <= 2018.6)
m_00 = (t_a >= 1900.0) & (t_a <= 2018.6)

cc_ada_full = np.corrcoef(mod_a[m_full], obs_a[m_full])[0, 1]
cc_xl_full = np.corrcoef(t_i[m_full], obs_a[m_full])[0, 1]
cc_ada_00 = np.corrcoef(mod_a[m_00], obs_a[m_00])[0, 1]
cc_mod_t = np.corrcoef(mod_a[m_full], t_i[m_full])[0, 1]

cc_man = np.corrcoef(man_a[m_full], r_i[m_full])[0, 1]
rms_man = np.sqrt(np.mean((man_a[m_full] - r_i[m_full]) ** 2))

# Also compute the R^3 (2) hi-order spike term directly on man_a for visualization
hi_spike = 5.601838944309798 * np.abs(np.sin(5.704247466006639 * man_a + 1.4529230572513148)) ** 239.18279372180044

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 10,
})

fig, axes = plt.subplots(3, 1, figsize=(14, 9.6), sharex=True,
                         gridspec_kw={"height_ratios": [1.35, 1.0, 0.75], "hspace": 0.28})

# Panel A: Full 1882-2018 SOI vs unified Ada lt.exe & Excel R^3 (2) Col T
ax = axes[0]
ax.plot(t_a, obs_a, color="#2c3e50", lw=1.15, alpha=0.88, label="Observed SOI (Excel R^3 (2) Col G)")
ax.plot(t_a, t_i, color="#2b6cb0", lw=1.15, ls="--", alpha=0.88,
        label=f"Excel soi_fit.xlsm R^3 (2) Col T (r = {cc_xl_full:+.4f})")
ax.plot(t_a, mod_a, color="#d95319", lw=1.25, alpha=0.92,
        label=f"Ada lt.exe unified (r = {cc_ada_full:+.4f} full, {cc_ada_00:+.4f} 1900+; r vs Col T = {cc_mod_t:+.4f})")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("SOI")
ax.set_title("A. SOI Time Series — Unified Ada lt.exe Run vs. Excel soi_fit.xlsm Sheet 'R^3 (2)' (3 Windings + Hi-Order + TRI9)",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

# Panel B: Aligned Manifold F(t) vs Excel R^3 (2) Col R
ax = axes[1]
ax.plot(t_a, r_i, color="#2b6cb0", lw=1.8, alpha=0.85, label="Excel R^3 (2) Col R (DiffEq manifold)")
ax.plot(t_a, man_a, color="#d95319", lw=1.05, ls="--", alpha=0.95,
        label=f"Ada lt.exe Manifold F(t) (r = {cc_man:+.6f}, RMS = {rms_man:.5f})")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Manifold F(t)")
ax.set_title("B. Integrated DiffEq Manifold — Same Unified Ada lt.exe Run vs. Excel R^3 (2) Col R",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

# Panel C: Residual (Obs - Model) and Hi-Order Extreme-Event Spike Term
ax = axes[2]
ax.plot(t_a, obs_a - mod_a, color="#555555", lw=0.85, alpha=0.8, label="Residual (Observed - Ada Model)")
ax.plot(t_a, hi_spike, color="#c0392b", lw=1.1, alpha=0.9, label="Hi-Order Nonlinear Spike Term B42*|sin(C42*F + D42)|^239.2")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Residual / Spike")
ax.set_xlabel("Year")
ax.set_title("C. Fit Residual and Hi-Order Extreme-Event Spike Term (79/1640 months active)",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

ax.set_xlim(1882, 2019)
fig.suptitle("Unified Analytic Ada lt.exe Replication of soi_fit.xlsm 'R^3 (2)' (TIDES=MEEUS_R3 + INPUT_FIR1/2 + IMPULSE_DC + HI_ORDER + TRI9)",
             fontsize=11.5, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.972])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
