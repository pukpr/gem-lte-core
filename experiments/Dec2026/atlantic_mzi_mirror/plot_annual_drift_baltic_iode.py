#!/usr/bin/env python3
"""Plot near-annual spectral split, 40-yr phase drift & MZI mirror symmetry for Baltic & IODE."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
D = json.loads(open(os.path.join(BASE, "annual_drift_baltic_iode.json")).read())
OUT_PNG = os.path.join(BASE, "annual_drift_baltic_iode.png")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.4,
})

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), gridspec_kw={"hspace": 0.35, "wspace": 0.22})

# Panel A: Near-annual zoom (0.94 - 1.06 cpy) for Baltic & Stockholm
ax = axes[0, 0]
fz = np.array(D["BALTIC_3PT_NA"]["f_zoom"])
ax.plot(fz, D["BALTIC_3PT_NA"]["snr_zoom"], color="#d95319", lw=1.3, label="baltic_3pt_na.dat (peak 0.9928 cpy, 138x)")
ax.plot(fz, D["STOCKHOLM"]["snr_zoom"], color="#2b6cb0", lw=1.1, ls="--", alpha=0.9, label="stockholm.dat (peak 0.9928 cpy, 155x)")
ax.axvline(1.0000, color="#444444", lw=0.9, ls=":", label="Exact 1.000 cpy")
ax.axvline(0.9928, color="#b91c1c", lw=0.9, ls="--", alpha=0.8)
ax.axvline(1.0084, color="#b91c1c", lw=0.8, ls=":", alpha=0.7)
ax.annotate("0.9928 cpy\n(1 − 1/139y)\n155× SNR", (0.9928, 155), xytext=(-72, -32),
            textcoords="offset points", fontsize=8.0, color="#b91c1c", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.8))
ax.annotate("1.0084 cpy\n(upper twin)", (1.0084, 42), xytext=(12, 16),
            textcoords="offset points", fontsize=7.8, color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.7))
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(0.94, 1.06)
ax.set_xlabel("Frequency (cpy)")
ax.set_ylabel("Normalized PSD (SNR)")
ax.set_title("A. Baltic & Stockholm: 0.9928 ↔ 1.0084 cpy (~135-yr Sidebands)",
             loc="left", fontweight="bold", fontsize=9.6)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

# Panel B: Near-annual zoom (0.94 - 1.06 cpy) for IODE & NINO3.4
ax = axes[0, 1]
ax.plot(fz, D["IODE"]["snr_zoom"], color="#16a34a", lw=1.35, label="iode.dat (peak 1.0010 cpy, 240x; MZI +9.43σ!)")
ax.plot(fz, D["NINO34_REF"]["snr_zoom"], color="#6b7280", lw=1.0, ls="--", alpha=0.85, label="nino34.dat (peak 1.0014 cpy, 54x)")
ax.axvline(1.0000, color="#444444", lw=0.9, ls=":")
ax.axvline(1.0 - 0.05376, color="#2b6cb0", lw=0.85, ls="--", alpha=0.8)
ax.axvline(1.0 + 0.05376, color="#2b6cb0", lw=0.85, ls="--", alpha=0.8)
ax.annotate("1.0010 cpy\n(240×)", (1.0010, 240), xytext=(30, -34),
            textcoords="offset points", fontsize=8.0, color="#15803d", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.8))
ax.annotate("1 − 1/18.6y\n(83×)", (0.9484, 83), xytext=(6, 18),
            textcoords="offset points", fontsize=7.8, color="#1e40af", fontweight="bold")
ax.annotate("1 + 1/18.6y\n(105×)", (1.0536, 105), xytext=(-52, 14),
            textcoords="offset points", fontsize=7.8, color="#1e40af", fontweight="bold")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(0.94, 1.06)
ax.set_ylim(-5, 278)
ax.set_xlabel("Frequency (cpy)")
ax.set_ylabel("Normalized PSD (SNR)")
ax.set_title("B. IODE: 1.0010 cpy Carrier + 18.6-yr Nodal Mirror Twins",
             loc="left", fontweight="bold", fontsize=9.6)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

# Panel C: 40-yr sliding annual phase drift (days)
ax = axes[1, 0]
for nm, col, ls in [
    ("BALTIC_3PT_NA", "#d95319", "-"),
    ("STOCKHOLM",     "#2b6cb0", "--"),
    ("IODE",          "#16a34a", "-."),
    ("NINO34_REF",    "#6b7280", ":"),
]:
    ax.plot(D[nm]["centers"], D[nm]["ph1_drift_days"], color=col, ls=ls, lw=1.45,
            label=f"{nm} ({D[nm]['drift_days_per_century']:+.0f} d/cent)")
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("40-Year Window Center Year")
ax.set_ylabel("Unwrapped Annual Phase Shift (days)")
ax.set_title("C. Sliding 40-yr Annual Phase Drift (Baltic +265 d/cent)",
             loc="left", fontweight="bold", fontsize=9.6)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

# Panel D: Coherent MZI Z-score comparison (f0=1.0 vs Best dY vs Drift-implied dY)
ax = axes[1, 1]
names = ["BALTIC_3PT_NA", "STOCKHOLM", "IODE", "NINO34_REF"]
x = np.arange(len(names))
w = 0.25
z_1  = [D[nm]["full_1cpy"]["Z_c"] for nm in names]
z_b  = [D[nm]["best_dY_scan"]["Z_c"] for nm in names]
z_dr = [D[nm]["at_drift_dY"]["Z_c"] for nm in names]

b1 = ax.bar(x - w, z_1,  w, color="#2c3e50", label="At exact 1.000 cpy (ΔY = 0)")
b2 = ax.bar(x,     z_b,  w, color="#d95319", label="At optimal ΔY ∈ [−0.45, 0] d")
b3 = ax.bar(x + w, z_dr, w, color="#2b6cb0", alpha=0.8, label="At drift-implied ΔY (degrades MZI!)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.12 if h >= 0 else -0.15
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + dy, f"{h:+.1f}",
                ha="center", va=va, fontsize=7.2, color="#222222")
ax.axhline(0, color="#444444", lw=0.8)
ax.axhline(2.0, color="#16a34a", lw=0.8, ls="--", alpha=0.7, label="2σ threshold")
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["baltic_3pt_na", "stockholm", "iode", "nino34"], fontsize=9.0)
ax.set_ylim(-1.6, 10.6)
ax.set_ylabel("Coherent MZI Mirror Z-score (σ)")
ax.set_title("D. Coherent MZI Mirror Z-Score — Locked Near 1.000 cpy",
             loc="left", fontweight="bold", fontsize=9.6)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

fig.suptitle("Near-Annual Spectral Split & Phase Drift Audit: Baltic MSL vs. IODE (+9.43σ MZI Mirror)",
             fontsize=12.0, fontweight="bold", y=0.988)
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
