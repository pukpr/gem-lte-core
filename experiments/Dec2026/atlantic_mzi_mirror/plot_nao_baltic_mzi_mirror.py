#!/usr/bin/env python3
"""Plot Mach-Zehnder folded mirror symmetry & YEAR perturbation resonance for NAO & Baltic MSL."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
WH = json.loads(open(os.path.join(BASE, "whitened_mzi_mirror_scan.json")).read())
ADA = json.loads(open(os.path.join(BASE, "ada_year_perturbation_scan.json")).read())
OUT_PNG = os.path.join(BASE, "nao_baltic_mzi_mirror.png")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.4,
})

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.22})

# Panel A: Baltic_3pt_na folded mirror spectrum (1 - df vs 1 + df)
ax = axes[0, 0]
b = WH["BALTIC_3PT_NA"]
df = np.array(b["df_grid"])
ax.plot(df, b["sm0"], color="#2c3e50", lw=1.0, alpha=0.88, label="Lower sideband (1 − Δf)")
ax.plot(df, b["sp0"], color="#d95319", lw=1.0, alpha=0.88, label="Upper mirror (1 + Δf)")
for f0, lbl in [(0.318, "3.15y"), (0.414, "2.41y\nDrac"), (0.515, "1.95y\nBien"), (0.777, "1.29y"), (0.843, "CW\n1.19y")]:
    ax.axvline(f0, color="#2b6cb0", lw=0.8, ls=":", alpha=0.75)
    ax.text(f0, 0.92, lbl, ha="center", va="top", fontsize=7.5, color="#1e40af", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8))
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(0.05, 0.88)
ax.set_ylim(-1.1, 1.05)
ax.set_xlabel("Sideband offset Δf from 1.0 cpy (cpy)")
ax.set_ylabel("Whitened log-SNR (decades)")
ax.set_title(f"A. baltic_3pt_na.dat Folded Mirror (C_wh={b['c0']:+.3f}, {b['Z_c0']:+.2f}σ; Strobe=Feb)",
             loc="left", fontweight="bold", fontsize=10.0)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

# Panel B: NAO folded mirror spectrum (1 - df vs 1 + df)
ax = axes[0, 1]
n = WH["NAO"]
dfn = np.array(n["df_grid"])
ax.plot(dfn, n["sm0"], color="#2c3e50", lw=1.0, alpha=0.88, label="Lower sideband (1 − Δf)")
ax.plot(dfn, n["sp0"], color="#d95319", lw=1.0, alpha=0.88, label="Upper mirror (1 + Δf)")
for f0, lbl in [(0.127, "7.9y"), (0.217, "4.6y"), (0.517, "1.93y\nBien"), (0.615, "1.63y")]:
    ax.axvline(f0, color="#2b6cb0", lw=0.8, ls=":", alpha=0.75)
    ax.text(f0, 0.92, lbl, ha="center", va="top", fontsize=7.5, color="#1e40af", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8))
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(0.05, 0.88)
ax.set_ylim(-1.1, 1.05)
ax.set_xlabel("Sideband offset Δf from 1.0 cpy (cpy)")
ax.set_ylabel("Whitened log-SNR (decades)")
ax.set_title(f"B. nao.dat Folded Mirror (C_wh={n['c0']:+.3f}, {n['Z_c0']:+.2f}σ; upper band smoothed)",
             loc="left", fontweight="bold", fontsize=10.0)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

# Panel C: Spectral YEAR perturbation resonance (C_wh Z-score vs dY)
ax = axes[1, 0]
for nm, col, ls in [
    ("BALTIC_3PT_NA", "#d95319", "-"),
    ("STOCKHOLM",     "#2b6cb0", "--"),
    ("NINO34_REF",    "#16a34a", "-."),
    ("NAO",           "#6b7280", ":"),
]:
    d = WH[nm]
    z_sc = (np.array(d["c_scan"]) - d["c_mu"]) / d["c_sd"]
    ax.plot(d["dY_scan"], z_sc, color=col, ls=ls, lw=1.4,
            label=f"{nm} (peak {d['best_Z_c']:+.2f}σ at dY={d['best_c_dY']:+.2f}d)")
ax.axvline(0.0, color="#444444", lw=0.8, ls="--", alpha=0.7)
ax.axhline(0.0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(-2.0, 2.0)
ax.set_xlabel("YEAR Perturbation ΔY (days relative to 365.24219 d)")
ax.set_ylabel("Coherent MZI Mirror Z-score (σ)")
ax.set_title("C. Spectral Coherent MZI Resonance vs. YEAR Perturbation ΔY",
             loc="left", fontweight="bold", fontsize=10.0)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

# Panel D: Ada lt.exe YEAR perturbation scan on NAO & baltic_3pt_na.dat
ax = axes[1, 1]
ys = [r["YEAR"] for r in ADA]
ax.plot(ys, [r["BAL_TR"] for r in ADA], "o--", color="#2c3e50", lw=1.2, ms=5, label="baltic_3pt_na Train r (1880–2000)")
ax.plot(ys, [r["BAL_HO"] for r in ADA], "s-",  color="#d95319", lw=1.6, ms=6.5, label="baltic_3pt_na Holdout r (2000–2023)")
ax.plot(ys, [r["NAO_HO"] for r in ADA], "^-.", color="#2b6cb0", lw=1.2, ms=5.5, label="nao.dat Holdout r (2000–2023)")
ax.axvline(-0.04, color="#d95319", lw=1.0, ls=":", alpha=0.85)
ax.axvline(0.00405, color="#16a34a", lw=0.9, ls="--", alpha=0.75, label="Pacific EQ5 YEAR (+0.00405 d)")
ax.annotate("Baltic Peak:\nHO = +0.280\nat ΔY = -0.04 d", (-0.04, 0.280), xytext=(-95, -24),
            textcoords="offset points", fontsize=8.3, color="#b91c1c", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("lt.exe YEAR Perturbation ΔY (days)")
ax.set_ylabel("Raw Monthly Correlation r")
ax.set_title("D. Ada lt.exe YEAR Resonance on baltic_3pt_na.dat & nao.dat (Sharp Peak at ΔY = −0.04 d)",
             loc="left", fontweight="bold", fontsize=10.0)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1)

fig.suptitle("Mach–Zehnder Folded Mirror Symmetry About Annual & YEAR Perturbation Study: NAO vs. Baltic MSL",
             fontsize=12.0, fontweight="bold", y=0.988)
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
