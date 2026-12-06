#!/usr/bin/env python3
"""Render unified 3-panel comparison: Excel soi_fit.xlsm vs single Ada lt.exe run."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
XLSM_NPZ = os.path.join(BASE, "..", "soi_xlsm_equiv", "xlsm_main_extracted.npz")
ADA_CSV = os.path.join(BASE, "lte_results.csv")
OUT_PNG = os.path.join(BASE, "soi_xlsm_vs_ada_fit.png")

d = np.load(XLSM_NPZ)
F_xl, G_xl, R_xl, T_xl = d["F"], d["G"], d["R"], d["T"]

res = np.loadtxt(ADA_CSV, delimiter=",")
t_a, mod_a, obs_a, man_a = res[:, 0], res[:, 1], res[:, 2], res[:, 3]

r_i = np.interp(t_a, F_xl, np.where(np.isnan(R_xl), 0.0, R_xl))
t_i = np.interp(t_a, F_xl, np.where(np.isnan(T_xl), 0.0, T_xl))

def ma(x, w=9):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")

m_full = (t_a >= 1880.0) & (t_a <= 2018.6)
m_81 = (t_a >= 1881.0) & (t_a <= 2018.6)
m_00 = (t_a >= 1900.0) & (t_a <= 2018.6)

cc_ada_raw = np.corrcoef(mod_a[m_full], obs_a[m_full])[0, 1]
cc_xl_raw = np.corrcoef(t_i[m_full], obs_a[m_full])[0, 1]
cc_ada_00 = np.corrcoef(mod_a[m_00], obs_a[m_00])[0, 1]
cc_xl_00 = np.corrcoef(t_i[m_00], obs_a[m_00])[0, 1]
cc_mod_t = np.corrcoef(mod_a[m_81], t_i[m_81])[0, 1]

obs_9 = ma(obs_a, 9)
mod_9 = ma(mod_a, 9)
t_9 = ma(t_i, 9)
sl = slice(4, -4)
cc_ada_9 = np.corrcoef(mod_9[sl], obs_9[sl])[0, 1]
cc_xl_9 = np.corrcoef(t_9[sl], obs_9[sl])[0, 1]

cc_man_full = np.corrcoef(man_a[m_full], r_i[m_full])[0, 1]
cc_man_81 = np.corrcoef(man_a[m_81], r_i[m_81])[0, 1]
rms_man_81 = np.sqrt(np.mean((man_a[m_81] - r_i[m_81]) ** 2))

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 10,
})

fig, axes = plt.subplots(3, 1, figsize=(14, 9.6), sharex=True,
                         gridspec_kw={"height_ratios": [1.15, 1.15, 1.0], "hspace": 0.28})

# Panel A: Monthly raw SOI vs unified Ada lt.exe & Excel Col T
ax = axes[0]
ax.plot(t_a, obs_a, color="#2c3e50", lw=0.85, alpha=0.82, label="Observed SOI (Excel Col G / soi.dat)")
ax.plot(t_a, t_i, color="#2b6cb0", lw=0.95, ls="--", alpha=0.85,
        label=f"Excel soi_fit.xlsm Col T (r = {cc_xl_raw:+.3f} full, {cc_xl_00:+.3f} 1900+)")
ax.plot(t_a, mod_a, color="#d95319", lw=1.05, alpha=0.92,
        label=f"Ada lt.exe unified (r = {cc_ada_raw:+.3f} full, {cc_ada_00:+.3f} 1900+; r vs Col T = {cc_mod_t:+.3f})")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("SOI (monthly)")
ax.set_title("A. Monthly SOI — Single Unified Ada lt.exe Run vs. Excel soi_fit.xlsm",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

# Panel B: 9-month moving average
ax = axes[1]
ax.plot(t_a[sl], obs_9[sl], color="#2c3e50", lw=1.3, alpha=0.88, label="Observed SOI (9-mo MA)")
ax.plot(t_a[sl], t_9[sl], color="#2b6cb0", lw=1.2, ls="--", alpha=0.88,
        label=f"Excel Col T 9-mo MA (r = {cc_xl_9:+.3f})")
ax.plot(t_a[sl], mod_9[sl], color="#d95319", lw=1.35, alpha=0.92,
        label=f"Ada lt.exe unified 9-mo MA (r = {cc_ada_9:+.3f})")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("SOI (9-mo MA)")
ax.set_title("B. 9-Month Moving Average — Observed SOI vs. Unified Ada lt.exe & Excel Col T",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

# Panel C: Aligned Manifold F(t) vs Excel Col R
ax = axes[2]
ax.plot(t_a, r_i, color="#2b6cb0", lw=1.6, alpha=0.85, label="Excel soi_fit.xlsm Col R (DiffEq manifold)")
ax.plot(t_a, man_a, color="#d95319", lw=1.05, ls="--", alpha=0.95,
        label=f"Ada lt.exe Manifold F(t) (r = {cc_man_full:+.5f} full, {cc_man_81:+.6f} 1881+, RMS = {rms_man_81:.4f})")
ax.axhline(0, color="#888888", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Manifold F(t)")
ax.set_xlabel("Year")
ax.set_title("C. Integrated DiffEq Manifold — Same Unified Ada lt.exe Run vs. Excel Col R",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

ax.set_xlim(1880, 2019)
fig.suptitle("Unified Ada lt.exe Replication of soi_fit.xlsm (Single Run: IIR_AR2 + IMPULSE_BG + IMPULSE_SIN_POW + EXT_TIDE_FILE + LTE_LEAD=3)",
             fontsize=12, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.972])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
