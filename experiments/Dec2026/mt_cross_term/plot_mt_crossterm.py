#!/usr/bin/env python3
"""4-Panel Dashboard: Emergent ~120-yr M_t Cross-Term from (a/r)^3 x (3 sin^2(dec) - 1) on PDO."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/mt_cross_term")
D = json.loads((DIR / "mt_crossterm_results.json").read_text())

t = np.array(D["t"])
pdo = np.array(D["pdo"])
m = t >= 1882.0
tp = t[m]
pdop = pdo[m]
r_mt = np.array(D["r_mt_trop120"])[m]

def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]

def bp_gt25(y):
    y0 = y - np.mean(y)
    f = np.fft.rfftfreq(len(y0), d=1.0/12.0)
    s = np.fft.rfft(y0)
    s[(f == 0) | (f > 1.0/25.0)] = 0
    return np.fft.irfft(s, n=len(y0))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": ":",
    "grid.linewidth": 0.8,
})

C_OBS = "#1d4ed8"
C_MOD = "#dc2626"
C_R3  = "#0f766e"

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.2), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.075, wspace=0.18, hspace=0.33)

fig.suptitle(
    "Emergent ~120-Yr M_t Beat from Lunar Distance × Declination Cross-Term (a/r)³·(3sin²δ−1) on PDO",
    fontsize=14.3, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Pure Meeus Ch. 47 cross-term strobed by annual impulse comb P(t) and integrated at B8 = 0.995 (zero ad-hoc sinusoids)  |  "
    "Lifts BOTH Training & OOS Holdout on pdo.dat",
    fontsize=9.6, color="#475569", ha="left"
)

# Panel A: 200-yr DFT Spectrum of R_mt
ax = axes[0, 0]
ps = np.array(D["spec_periods"])
amps = np.array(D["spec_amps"])
amps_n = amps / np.max(amps)
ax.plot(ps, amps_n, color=C_MOD, lw=2.2, label="Pure cross-term R_mt (Tropical 365.2422 d, B8=0.995)")
ax.fill_between(ps, 0, amps_n, color=C_MOD, alpha=0.12)
ax.axvline(121.4, color="#0f172a", ls="--", lw=1.1)
ax.text(127.0, 0.45, "Emergent M_t alias\n121.4 yr (90.6% var)\n[40 cpy − 39.9917 cpy]",
        fontsize=8.6, fontweight="bold", color="#0f172a", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.95))
ax.set_xlim(20, 200)
ax.set_ylim(0, 1.08)
ax.set_xlabel("Period (years)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("Normalized Spectral Amplitude", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("A. 200-Yr Spectrum of Strobed Cross-Term Manifold R_mt (1850–2050)", fontsize=10.5, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B: >25 yr PDO arch vs Emergent M_t manifold (120-yr + 60-yr winding)
ax = axes[0, 1]
pdo_md = bp_gt25(pdop)
pdo_md_z = pdo_md / np.std(pdo_md)
rmt_mod = np.array(D["pdo_tests"]["R3_trop120"]["pred_mt"])[m]
rmt_md = bp_gt25(rmt_mod)
rmt_md_z = rmt_md / np.std(rmt_md)
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, pdo_md_z, color=C_OBS, lw=2.0, label="Observed PDO (>25 yr arch)")
ax.plot(tp, rmt_md_z, color=C_MOD, lw=2.0, label="MEEUS_R3 + X_mt (>25 yr arch, TR R = +0.885)")
ax.plot(tp, r_mt / np.std(r_mt), color="#64748b", lw=1.1, ls="--", alpha=0.75, label="Raw R_mt fundamental (~121 yr)")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-2.6, 2.8)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("Standardized Amplitude (σ)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("B. Frequency-Doubled M_t Winding Reconstructs the 60-Yr PDO Arch", fontsize=10.5, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C: PDO 12-mo — MEEUS_MAIN + X_mt(trop120)
ax = axes[1, 0]
pm_res = D["pdo_tests"]["MAIN_trop120"]
y_obs12 = ma12(pdop)
y_m12 = ma12(np.array(pm_res["pred_mt"])[m])
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, y_obs12, color=C_OBS, lw=1.35, alpha=0.90, label="Observed pdo.dat (12-mo)")
ax.plot(tp, y_m12,   color=C_MOD, lw=1.55, alpha=0.92,
        label=f"MEEUS_MAIN + X_mt (12-mo TR {pm_res['mt_12m_TR']:+.3f} / HO {pm_res['mt_12m_HO']:+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-2.3, 2.3)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("PDO Index (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title(
    f"C. MEEUS_MAIN + X_mt(121 yr)  |  Raw TR {pm_res['base_TR']:+.3f}→{pm_res['mt_TR']:+.3f}, "
    f"HO {pm_res['base_HO']:+.3f}→{pm_res['mt_HO']:+.3f} (MD>25 {pm_res['md25_mt']:+.3f})",
    fontsize=9.9, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel D: PDO 12-mo — MEEUS_R3 + X_mt(trop120)
ax = axes[1, 1]
pr_res = D["pdo_tests"]["R3_trop120"]
y_r12 = ma12(np.array(pr_res["pred_mt"])[m])
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, y_obs12, color=C_OBS, lw=1.35, alpha=0.90, label="Observed pdo.dat (12-mo)")
ax.plot(tp, y_r12,   color=C_MOD, lw=1.55, alpha=0.92,
        label=f"MEEUS_R3 + X_mt (12-mo TR {pr_res['mt_12m_TR']:+.3f} / HO {pr_res['mt_12m_HO']:+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-2.3, 2.3)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("PDO Index (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title(
    f"D. MEEUS_R3 + X_mt(121 yr) | Raw TR {pr_res['base_TR']:+.3f}→{pr_res['mt_TR']:+.3f}, "
    f"HO {pr_res['base_HO']:+.3f}→{pr_res['mt_HO']:+.3f} (MD>25 {pr_res['md25_base']:+.2f}→{pr_res['md25_mt']:+.2f})",
    fontsize=9.4, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "mt_crossterm_emergence.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
