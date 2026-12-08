#!/usr/bin/env python3
"""3-Panel Stockholm MSL Dashboard: Pure-Python LTE_MLR & WKsiBC.png Aliased-Line Reconciliation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/stockholm_lte_mlr")
D = json.loads((DIR / "stockholm_mlr_results.json").read_text())

t = np.array(D["t"])
obs = np.array(D["obs"])
fs = np.array(D["fs_grid"])
ao = np.array(D["amp_obs"])
am = np.array(D["amp_mod"])
lines = D["line_table"]

def ma12(v):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(v, (6, 5), mode="edge"), k, mode="valid")[:len(v)]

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

fig = plt.figure(figsize=(16.8, 10.2), facecolor="white")
gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1.0], left=0.055, right=0.98, top=0.895, bottom=0.075, hspace=0.35, wspace=0.18)

fig.suptitle(
    "Stockholm MSL (1889–2024.9): Pure-Python LTE_MLR Fit & WKsiBC.png Aliased-Line Reconciliation",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "All 13 WKsiBC.png aliased lines below 2.5 cpy (Draconic D, Tropical T, Perigee P, A+D, Biennial T, P14 CW) reconcile in both Observed Stockholm & LTE_MLR Model  |  "
    "1940–1970 OOS 12-mo R = +0.512",
    fontsize=9.2, color="#475569", ha="left"
)

# Panel A (Top, full-width): Log-frequency Spectrum (0.09 - 2.8 cpy) Obs vs LTE_MLR Model
axA = fig.add_subplot(gs[0, :])
sel = (fs >= 0.09) & (fs <= 2.80)
ao_n = ao[sel] / np.median(ao)
am_n = am[sel] / np.median(am)
axA.semilogx(fs[sel], ao_n, color=C_OBS, lw=1.25, alpha=0.85, label="Observed stockholm.dat (SNR vs median)")
axA.fill_between(fs[sel], 0, ao_n, color=C_OBS, alpha=0.08)
axA.semilogx(fs[sel], am_n, color=C_MOD, lw=1.30, alpha=0.88, label="Pure-Python LTE_MLR Model (Wismar .p + 5it)")

ymax = max(np.max(ao_n), np.max(am_n)) * 1.24
# Annotate all 13 WKsiBC lines below 2.5 cpy
stagger = [0.85, 0.74, 0.85, 0.74, 0.85, 0.74, 0.85, 0.74, 0.85, 0.74, 0.85, 0.74, 0.85]
for idx, row in enumerate([r for r in lines if r["f_chart"] <= 2.5]):
    fx = row["f_exact"]
    lbl = f"{row['label'].split(' ')[0]}\n{row['f_chart']:.2f}"
    col = "#0f766e" if "D" in row["label"] else ("#b45309" if "P" in row["label"] else "#475569")
    axA.axvline(fx, color=col, ls="--", lw=0.9, alpha=0.65)
    axA.text(fx, ymax * stagger[idx % len(stagger)], lbl, ha="center", va="top",
             fontsize=7.3, fontweight="bold", color=col,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

axA.set_xlim(0.095, 2.75)
axA.set_ylim(0, ymax * 1.05)
axA.set_xlabel("Frequency (cycles per year, log scale)", fontsize=9.3, fontweight="bold", color="#1e293b")
axA.set_ylabel("Spectral Amplitude (× median)", fontsize=9.3, fontweight="bold", color="#1e293b")
axA.set_title("A. Spectral Reconciliation: 13/13 WKsiBC.png Aliased Lines (<2.5 cpy) Match in Both Stockholm Obs & LTE_MLR", fontsize=10.5, fontweight="bold", loc="left", pad=7, color="#0f172a")
axA.grid(True, which="both", alpha=0.5)
axA.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

# Panel B (Bottom-Left): 1940-1970 30-Yr Contiguous Holdout
axB = fig.add_subplot(gs[1, 0])
rA = D["results"]["wisp_pol_1940_70"]
mA = (t >= 1930.0) & (t <= 1980.0)
axB.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (1940–1970)")
axB.axvline(1940.0, color="#d97706", ls="--", lw=1.0, zorder=1)
axB.axvline(1970.0, color="#d97706", ls="--", lw=1.0, zorder=1)
axB.axhline(0.0, color="#94a3b8", lw=0.7)
axB.plot(t[mA], ma12(obs)[mA], color=C_OBS, lw=1.6, label="Observed Stockholm (12-mo)")
axB.plot(t[mA], ma12(np.array(rA["mod"]))[mA], color=C_MOD, lw=1.7,
         label=f"LTE_MLR (raw TR {rA['TR']:+.3f} / HO {rA['HO']:+.3f}; 12m HO {rA['HO_12m']:+.3f})")
axB.set_xlim(1930.0, 1980.0)
axB.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_ylabel("Normalized MSL (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_title("B. Stockholm 30-Yr Holdout (1940–1970): 12-mo OOS R = +0.512", fontsize=10.3, fontweight="bold", loc="left", pad=7, color="#0f172a")
axB.grid(True)
axB.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C (Bottom-Right): 2000-2025 Forward Holdout
axC = fig.add_subplot(gs[1, 1])
rB = D["results"]["wisp_pol_2000_25"]
mB = (t >= 1980.0) & (t <= 2025.0)
axC.axvspan(2000.0, 2025.0, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2024.9)")
axC.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
axC.axhline(0.0, color="#94a3b8", lw=0.7)
axC.plot(t[mB], ma12(obs)[mB], color=C_OBS, lw=1.6, label="Observed Stockholm (12-mo)")
axC.plot(t[mB], ma12(np.array(rB["mod"]))[mB], color=C_MOD, lw=1.7,
         label=f"LTE_MLR (raw TR {rB['TR']:+.3f} / HO {rB['HO']:+.3f}; 12m TR {rB['TR_12m']:+.3f})")
axC.set_xlim(1980.0, 2025.0)
axC.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
axC.set_ylabel("Normalized MSL (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
axC.set_title("C. Stockholm Forward Holdout (2000–2024.9): raw HO = +0.148", fontsize=10.3, fontweight="bold", loc="left", pad=7, color="#0f172a")
axC.grid(True)
axC.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "stockholm_mlr_wksibc.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
