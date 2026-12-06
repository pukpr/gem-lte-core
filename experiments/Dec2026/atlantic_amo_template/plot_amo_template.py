#!/usr/bin/env python3
"""Plot AMO-templated Bessel-free MEEUS_R3 + Mt 3-leg Atlantic holdout (AMO, NAO, Baltic MSL)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.loads(open(os.path.join(BASE, "amo_template_results.json")).read())
OUT_PNG = os.path.join(BASE, "atlantic_amo_template_summary.png")

best_dir = os.path.join(BASE, "T2_MEEUS_R3_Mt_AMO_LeanCW")
legs = [
    ("AMO",       "AMO (Multidecadal Template)"),
    ("NAO",       "NAO"),
    ("BALTIC_NA", "Baltic MSL (baltic_3pt_na)"),
]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "font.size": 9.5,
})

fig, axes = plt.subplots(4, 1, figsize=(14, 10.2), sharex=True,
                         gridspec_kw={"height_ratios": [1.05, 1.0, 1.0, 0.9], "hspace": 0.30})

t_man, f_man = None, None
for idx, (key, label) in enumerate(legs):
    a = np.loadtxt(os.path.join(best_dir, f"lte_results.{idx+1}.csv"), delimiter=",")
    t, mod, obs, man = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    if t_man is None:
        t_man, f_man = t, man
    st = RES["T2_MEEUS_R3_Mt_AMO"]["lean_cw"][key]
    ax = axes[idx]
    ax.axvspan(2000.0, 2022.6, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2022.5)")
    ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
    ax.plot(t, obs, color="#2c3e50", lw=0.72, alpha=0.75, label="Observed")
    ax.plot(t, mod, color="#d95319", lw=1.15, alpha=0.92, label="T2: AMO-Templated MEEUS_R3 + Mt + Native CW (besk = 0)")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel(key)
    ax.set_title(
        f"{chr(65+idx)}. {label}  |  Train 1880–2000: r = {st['TR']:+.3f}   |   Holdout 2000–2022.5: r = {st['HO']:+.3f} (9-mo: {st['HO_9mo']:+.3f})",
        loc="left", fontweight="bold", fontsize=10.2,
    )
    if idx == 0:
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=3)

ax = axes[3]
ax.axvspan(2000.0, 2022.6, color="#fef3c7", alpha=0.55, zorder=0)
ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
ax.plot(t_man, f_man, color="#2b6cb0", lw=1.2, alpha=0.95,
        label=f"Shared AMO-Templated Bessel-Free Manifold F(t) (besk = 0; linear 3-yr AMO HO = {RES['T2_MEEUS_R3_Mt_AMO']['template']['amo_lin_ho_3yr']:+.3f})")
ax.axhline(0, color="#888888", lw=0.5, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_ylabel("Manifold F(t)")
ax.set_xlabel("Year")
ax.set_xlim(1880, 2022.6)
ax.set_title("D. Shared Bessel-Free AMO-Templated Manifold F(t) (MEEUS_R3 + Aliased Mt 9.133 d, besk = 0)",
             loc="left", fontweight="bold", fontsize=10.2)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6)

fig.suptitle("AMO-Templated Bessel-Free MEEUS_R3 + Mt on 3-Leg Atlantic (Mean 3-Leg HO = +0.185; NAO+Baltic HO = +0.131 vs. +0.036 dLOD Post-Bessel)",
             fontsize=11.3, fontweight="bold", y=0.992)
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
