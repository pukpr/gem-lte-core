#!/usr/bin/env python3
"""Plot 2-panel head-to-head comparison: Analytic TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_meeus_r3")
D = json.loads((BASE / "benchmark_main_vs_r3.json").read_text())
OUT_PNG = BASE / "meeus_main_vs_r3_comparison.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.4,
})

fig, axes = plt.subplots(2, 1, figsize=(15.0, 8.4), gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.30})

# Panel A: Grouped Bar Chart (TR & HO Raw Monthly across enso.dat, nino34.dat, soi_R3_2.dat)
ax = axes[0]
groups = [
    "enso.dat\nTR (1882–2000)", "enso.dat\nHO (2000–2017.6)",
    "nino34.dat\nTR (1882–2000)", "nino34.dat\nHO (2000–2022)",
    "soi_R3_2.dat\nTR (1882–2000)", "soi_R3_2.dat\nHO (2000–2018.5)",
]
v_main = [
    D["ENSO_MEEUS_MAIN_NM6"]["TR_raw"], D["ENSO_MEEUS_MAIN_NM6"]["HO_raw"],
    D["N34_MEEUS_MAIN"]["TR_raw"],      D["N34_MEEUS_MAIN"]["HO_raw"],
    D["SOI_MEEUS_MAIN"]["TR_raw"],      D["SOI_MEEUS_MAIN"]["HO_raw"],
]
v_r3_raw = [
    D["ENSO_MEEUS_R3_NM6"]["TR_raw"],   D["ENSO_MEEUS_R3_NM6"]["HO_raw"],
    D["N34_MEEUS_R3_RAW"]["TR_raw"],    D["N34_MEEUS_R3_RAW"]["HO_raw"],
    np.nan, np.nan,
]
v_r3_t9 = [
    D["ENSO_MEEUS_R3_NM6"]["TR_t9"],    D["ENSO_MEEUS_R3_NM6"]["HO_t9"],
    D["N34_MEEUS_R3_T9"]["TR_raw"],     D["N34_MEEUS_R3_T9"]["HO_raw"],
    D["SOI_MEEUS_R3_T9"]["TR_raw"],     D["SOI_MEEUS_R3_T9"]["HO_raw"],
]

x = np.arange(len(groups))
w = 0.26
b1 = ax.bar(x - w, v_main, w, color="#dc2626", label="TIDES=MEEUS_MAIN (NM=6, ZERO boxcar, besk=0)")
b2 = ax.bar(x,     [0 if np.isnan(v) else v for v in v_r3_raw], w, color="#1d4ed8", alpha=0.85,
            label="TIDES=MEEUS_R3 (ZERO boxcar, besk=0)")
b3 = ax.bar(x + w, v_r3_t9, w, color="#64748b", alpha=0.85,
            label="TIDES=MEEUS_R3 (+HI_ORDER & TRI9)")

for bars, vals in [(b1, v_main), (b2, v_r3_raw), (b3, v_r3_t9)]:
    for bar, v in zip(bars, vals):
        if np.isnan(v):
            continue
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)

ax.axhline(0.70, color="#16a34a", ls="--", lw=0.9, alpha=0.8, label="R = 0.70 target")
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=8.8)
ax.set_ylim(0, 0.99)
ax.set_ylabel("Unfiltered Raw Monthly R (except gray TRI9)")
ax.set_title("A. Self-Contained Analytic TIDES=MEEUS_MAIN vs. TIDES=MEEUS_R3 Across All 3 ENSO Benchmarks",
             loc="left", fontweight="bold", fontsize=10.2)
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=7.9)

# Panel B: Unfiltered Raw Monthly nino34.dat (Blue) vs Analytic TIDES=MEEUS_MAIN (Red)
ax = axes[1]
arr = np.loadtxt(BASE / "BM_N34_MEEUS_MAIN/lte_results.csv", delimiter=",")
t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
m_tr = (t >= 1882.0) & (t < 2000.0)
sc = np.std(obs[m_tr]) / np.std(mod[m_tr])
mod_s = (mod - np.mean(mod[m_tr])) * sc + np.mean(obs[m_tr])

ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.50, label="Holdout (2000–2022)")
ax.plot(t, obs, color="#1d4ed8", lw=1.10, alpha=0.90, label="Observed nino34.dat (UNFILTERED raw monthly)")
ax.plot(t, mod_s, color="#dc2626", lw=1.10, alpha=0.90, label="Analytic TIDES=MEEUS_MAIN (NM=6, ZERO boxcar, besk=0)")
ax.axhline(0, color="#666666", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(1882.0, 2022.5)
ax.set_ylim(-2.8, 3.6)
ax.set_xlabel("Year")
ax.set_ylabel("NINO3.4 SST Anom (°C)")
r_n34 = D["N34_MEEUS_MAIN"]
ax.set_title("B. Zero-Shot Analytic TIDES=MEEUS_MAIN on UNFILTERED nino34.dat (1882–2022) — TR Raw = +0.708 (1950–2000: +0.800!)",
             loc="left", fontweight="bold", fontsize=10.2)
infoB = (
    f"TR (1882–2000) raw: {r_n34['TR_raw']:+.4f} | 1950–2000 raw: {r_n34['TR50_raw']:+.4f}\n"
    f"HO (2000–2022) raw: {r_n34['HO_raw']:+.4f} | DTW±3m: {r_n34['HO_dtw3']:+.4f}"
)
ax.text(0.992, 0.94, infoB, transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=7.9)

fig.suptitle("Self-Contained Analytic Ada Comparison: TIDES=MEEUS_MAIN vs. TIDES=MEEUS_R3 (Zero Lookup Table, besk=0)",
             fontsize=11.8, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
plt.close(fig)
print(f"Saved {OUT_PNG}")
