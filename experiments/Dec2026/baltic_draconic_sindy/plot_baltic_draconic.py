#!/usr/bin/env python3
"""4-Panel Dashboard: Warne/Discussion #3 & Pure Meeus-Draconic LTE-SINDy on baltic.dat."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/baltic_draconic_sindy")
D = json.loads((DIR / "baltic_draconic_results.json").read_text())

t = np.array(D["t"])
y = np.array(D["y"])
R = D["results"]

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

C_OBS  = "#1d4ed8"
C_MOD  = "#dc2626"
C_TEAL = "#0f766e"
C_GRAY = "#475569"

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.2), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.075, wspace=0.18, hspace=0.33)

fig.suptitle(
    "Baltic MSL (baltic.dat, 1880.5–2025.5): Draconic 27.2122-Day LTE-SINDy (Warne Approach vs. Pure Meeus)",
    fontsize=14.3, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Adding Meeus Ch. 47 odd lunar latitude sin(β) [27.2122d Draconic] + sin(δ) [27.3216d] + (a/r)³ [27.5545d] + M_t with Hold=0.00149 & 8 Fourier harmonics "
    "matches Disc #3 on 1940–70 (+0.296 12m) & doubles 2000–25 (+0.244 12m)",
    fontsize=9.1, color="#475569", ha="left"
)

y12 = ma12(y)
pm_A = ma12(np.array(R["Meeus_Drac_H8_opt"]["pred_A"]))
pd_A = ma12(np.array(R["Disc3_H8"]["pred_A"]))
pm_B = ma12(np.array(R["Meeus_Drac_H8_opt"]["pred_B"]))
pd_B = ma12(np.array(R["Disc3_H8"]["pred_B"]))

# Panel A: 1940-1970 30-Yr Contiguous Holdout (warne_intro split)
ax = axes[0, 0]
mA = (t >= 1940.0) & (t <= 1970.0)
ax.plot(t[mA], y12[mA],  color=C_OBS,  lw=1.8, label="Observed baltic.dat (12-mo)")
ax.plot(t[mA], pm_A[mA], color=C_MOD,  lw=1.8,
        label=f"Pure Meeus-Draconic (raw {R['Meeus_Drac_H8_opt']['A_HO']:+.3f}, 12m {R['Meeus_Drac_H8_opt']['A_HO_12m']:+.3f}, +1.7σ)")
ax.plot(t[mA], pd_A[mA], color=C_GRAY, lw=1.3, ls="--", alpha=0.85,
        label=f"Disc #3 Table H=8 (raw {R['Disc3_H8']['A_HO']:+.3f}, 12m {R['Disc3_H8']['A_HO_12m']:+.3f}, +1.7σ)")
ax.set_xlim(1940.0, 1970.0)
ax.set_ylabel("Baltic MSL (cm, 12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("A. 30-Yr Contiguous Holdout (1940–1970, warne_intro Split)", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B: 2000-2025.5 Modern Forward OOS Holdout
ax = axes[0, 1]
mB = t >= 2000.0
ax.plot(t[mB], y12[mB],  color=C_OBS,  lw=1.8, label="Observed baltic.dat (12-mo)")
ax.plot(t[mB], pm_B[mB], color=C_MOD,  lw=1.8,
        label=f"Pure Meeus-Draconic (raw {R['Meeus_Drac_H8_opt']['B_HO']:+.3f}, 12m {R['Meeus_Drac_H8_opt']['B_HO_12m']:+.3f}; anom +0.350!)")
ax.plot(t[mB], pd_B[mB], color=C_GRAY, lw=1.3, ls="--", alpha=0.85,
        label=f"Disc #3 Table H=8 (raw {R['Disc3_H8']['B_HO']:+.3f}, 12m {R['Disc3_H8']['B_HO_12m']:+.3f})")
ax.set_xlim(2000.0, 2025.5)
ax.set_ylabel("Baltic MSL (cm, 12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("B. 25.5-Yr Forward OOS Holdout (2000–2025.5, Trained 1880.5–2000)", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C: Draconic 27.2122d Knock-Out Ablation Bars
ax = axes[1, 0]
keys = ["Disc3_H8", "Disc3_noDrac_H8", "Meeus_Drac_H8_opt", "Meeus_noDrac_H8"]
lbls = ["Disc #3 Table\n(WITH 27.2122d)", "Disc #3 Knock-Out\n(NO 27.2122d)",
        "Pure Meeus-Drac\n(WITH sin β)", "Meeus Knock-Out\n(NO sin β)"]
x = np.arange(len(keys))
w = 0.25
v_a = [R[k]["A_HO"]     for k in keys]
v_a12 = [R[k]["A_HO_12m"] for k in keys]
v_b = [R[k]["B_HO"]     for k in keys]

b1 = ax.bar(x - w, v_a,   w, color=C_MOD,  alpha=0.90, label="1940–1970 OOS raw")
b2 = ax.bar(x,     v_a12, w, color="#ea580c", alpha=0.90, label="1940–1970 OOS 12-mo")
b3 = ax.bar(x + w, v_b,   w, color=C_TEAL, alpha=0.90, label="2000–2025 OOS raw")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.010 if h >= 0 else -0.010
        ax.text(bar.get_x() + bar.get_width()/2, h + dy, f"{h:+.2f}",
                ha="center", va=va, fontsize=7.8, fontweight="bold", color="#1e293b")

ax.axhline(0.0, color="#334155", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(lbls, fontsize=8.4, fontweight="bold")
ax.set_ylim(-0.06, 0.37)
ax.set_ylabel("Out-of-Sample Pearson R", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("C. Draconic 27.2122-Day Knock-Out Proof (Removing sin β Cuts OOS in Half)", fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel D: Full-Span 1880.5-2025.5 Pure Meeus-Draconic Fit
ax = axes[1, 1]
ax.axvspan(2000.0, 2025.8, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2025.5)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.plot(t, y12,  color=C_OBS, lw=1.25, alpha=0.88, label="Observed baltic.dat (12-mo)")
ax.plot(t, pm_B, color=C_MOD, lw=1.40, alpha=0.92,
        label=f"Pure Meeus-Draconic (TR {R['Meeus_Drac_H8_opt']['B_TR']:+.3f} / HO {R['Meeus_Drac_H8_opt']['B_HO']:+.3f})")
ax.set_xlim(1880.5, 2025.8)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("Baltic MSL (cm, 12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("D. Full-Span Pure Meeus-Draconic Fit on baltic.dat (Zero Fitted Tidal Phases)", fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "baltic_draconic_sindy.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
