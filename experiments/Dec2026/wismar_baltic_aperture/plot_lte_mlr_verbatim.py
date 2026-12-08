#!/usr/bin/env python3
"""4-Panel Pure-Python Verbatim LTE_MLR.py Duplication Dashboard: Wismar, Warnemunde, & baltic.dat."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/wismar_baltic_aperture")
D = json.loads((DIR / "lte_mlr_verbatim_results.json").read_text())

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

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.2), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.075, wspace=0.18, hspace=0.33)

fig.suptitle(
    "Pure-Python Verbatim LTE_MLR.py Duplication (Gist 0b7ac85f): Wismar, Warnemünde, & baltic.dat",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Exact LTE_MLR.py + sinusoidal_regression.py (H=1..16, DeltaTime=+3.417 yr, Hold=0.00149, Draconic 27.2122d #1)  |  "
    "Blue = Observed (12-mo), Red = Model (12-mo)",
    fontsize=9.5, color="#475569", ha="left"
)

def plot_panel(ax, rec, t_lo, t_hi, title, ylabel, shade_lo=None, shade_hi=None):
    t = np.array(rec["t"])
    o = ma12(np.array(rec["obs"]))
    m = ma12(np.array(rec["mod"]))
    sel = (t >= t_lo) & (t <= t_hi)
    if shade_lo is not None:
        ax.axvspan(shade_lo, shade_hi, color="#fef3c7", alpha=0.55, zorder=0, label=f"OOS Holdout ({int(shade_lo)}–{int(shade_hi)})")
        ax.axvline(shade_lo, color="#d97706", ls="--", lw=1.0, zorder=1)
        ax.axvline(shade_hi, color="#d97706", ls="--", lw=1.0, zorder=1)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t[sel], o[sel], color=C_OBS, lw=1.6, alpha=0.90, label="Observed (12-mo)")
    ax.plot(t[sel], m[sel], color=C_MOD, lw=1.7, alpha=0.92,
            label=f"LTE_MLR H=16 (raw TR {rec['TR']:+.3f} / HO {rec['HO']:+.3f}; 12m HO {rec['HO_12m']:+.3f})")
    ax.set_xlim(t_lo, t_hi)
    ax.set_ylabel(ylabel, fontsize=9.3, fontweight="bold", color="#1e293b")
    ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

plot_panel(
    axes[0, 0], D["wismar_2000_25_H16"], 1980.0, 2024.0,
    "A. Wismar (8d.dat, 8d.dat.p): 2000–2023 Forward OOS (raw +0.734, 12m +0.856)",
    "Normalized MSL (12-mo)", 2000.0, 2024.0
)
plot_panel(
    axes[0, 1], D["wismar_1940_70_H16"], 1930.0, 1980.0,
    "B. Wismar (8d.dat, 8d.dat.p): 1940–1970 30-Yr Holdout (raw +0.363, 12m +0.463)",
    "Normalized MSL (12-mo)", 1940.0, 1970.0
)
plot_panel(
    axes[1, 0], D["warne_2000_25_H16"], 1980.0, 2024.0,
    "C. Warnemünde (warne.dat.p): 2000–2023 Forward OOS (raw +0.515, 12m +0.768)",
    "Normalized MSL (12-mo)", 2000.0, 2024.0
)
axes[1, 0].set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")

plot_panel(
    axes[1, 1], D["baltic_wisp_pol_1940_70"], 1930.0, 1980.0,
    "D. baltic.dat (Wismar .p + 10it Polish): 1940–1970 Holdout (raw +0.330, 12m +0.424)",
    "Normalized MSL (12-mo)", 1940.0, 1970.0
)
axes[1, 1].set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")

out_png = DIR / "lte_mlr_verbatim_wismar_baltic.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
