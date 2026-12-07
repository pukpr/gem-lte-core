#!/usr/bin/env python3
"""Plot 4-panel IODE Detrended & Fast-Term Reappraisal Summary."""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/iode_reappraisal")
DIAG = json.loads((BASE / "iode_diagnostic.json").read_text())
VERIFY = json.loads((BASE / "iode_lead_verify.json").read_text())
OUT_PNG = BASE / "iode_reappraisal_summary.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.3,
})

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.22})

# Panel A: Trend Illusion in Prior Models vs Reappraised Zero-Shot MEEUS_R3 (Lead -3)
ax = axes[0, 0]
cats = ["TR Raw", "TR Detr", "TR HP<3y", "HO00 Detr", "HO00 HP<3y"]
pm_warm = DIAG["prior_models"]["MEEUS_R3_WARM_HO2000 (leg5)"]
pm_tri9 = DIAG["prior_models"]["MEEUS_R3_REFINE_TRI9_HO2000 (leg5)"]
l_m3 = VERIFY["lead_scan"]["-3"]
l_m5 = VERIFY["variants"]["OPT_ZS_TRI9"]

v_prior = [pm_warm["TR_raw"], pm_warm["TR_detr"], pm_warm["TR_hp3"], pm_warm["HO2000_detr"], pm_warm["HO2000_hp3"]]
v_lead3 = [np.nan, l_m3["TR_detr"], l_m3["TR_hp3"], l_m3["HO_detr"], l_m3["HO_hp3"]]
v_lead5 = [np.nan, l_m5["TR_detr"], l_m5["TR_hp3"], l_m5["HO_detr"], l_m5["HO_hp3"]]

x = np.arange(len(cats))
w = 0.26
b1 = ax.bar(x - w, [0 if np.isnan(v) else v for v in v_prior], w, color="#6b7280", label="Prior 5-Leg MEEUS_R3 (Lead 0, TREND=T)")
b2 = ax.bar(x,     [0 if np.isnan(v) else v for v in v_lead3], w, color="#2b6cb0", label="Zero-Shot MEEUS_R3 (Lead −3 mo, Detr)")
b3 = ax.bar(x + w, [0 if np.isnan(v) else v for v in v_lead5], w, color="#d95319", label="Zero-Shot MEEUS_R3 TRI9 (Lead −5 mo, Detr)")
ax.axhline(0.5531, color="#b91c1c", ls="--", lw=0.9, label="Pure linear trend R = +0.553")
for bars, vals in [(b1, v_prior), (b2, v_lead3), (b3, v_lead5)]:
    for bar, v in zip(bars, vals):
        if np.isnan(v):
            continue
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=8.6)
ax.set_ylim(0, 0.65)
ax.set_ylabel("Correlation (R)")
ax.set_title("A. Trend Illusion vs. Fast-Term (<3 yr) Skill Recovery", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

# Panel B: Zero-Shot LTE_LEAD Sweep (-7 to +1 months) on Detrended IODE
ax = axes[0, 1]
leads = [-7, -6, -5, -4, -3, -2, -1, 0, 1]
tr_d  = [VERIFY["lead_scan"][str(l)]["TR_detr"] for l in leads]
tr_h3 = [VERIFY["lead_scan"][str(l)]["TR_hp3"]  for l in leads]
ho_d  = [VERIFY["lead_scan"][str(l)]["HO_detr"] for l in leads]
ho_h3 = [VERIFY["lead_scan"][str(l)]["HO_hp3"]  for l in leads]

ax.plot(leads, tr_d,  "-o", color="#2c3e50", lw=1.5, ms=4.5, label="TR Detr (1880–2000)")
ax.plot(leads, tr_h3, "--s", color="#d95319", lw=1.5, ms=4.5, label="TR HP<3yr (fast erratic)")
ax.plot(leads, ho_d,  "-^", color="#2b6cb0", lw=1.6, ms=5.0, label="HO Detr (2000–2022)")
ax.plot(leads, ho_h3, ":d", color="#16a34a", lw=1.5, ms=4.8, label="HO HP<3yr (fast erratic)")
ax.axvline(0, color="#888888", lw=0.8, ls=":")
ax.axvspan(-5.2, -2.8, color="#fef3c7", alpha=0.45, label="3–5 mo Capacitor Lag Band")
ax.axhline(0, color="#444444", lw=0.6)
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("LTE_LEAD (months; negative = IODE lags SOI manifold)")
ax.set_ylabel("Correlation (R)")
ax.set_ylim(-0.05, 0.44)
ax.set_title("B. Zero-Shot MEEUS_R3 LTE_LEAD Sweep (besk=0, TREND=FALSE)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

# Panel C: Holdout 2000-2022 Detrended Time Series (Obs vs Lead 0 vs Lead -3)
ax = axes[1, 0]
a0 = np.loadtxt(BASE / "LEAD_scan_p0/lte_results.csv", delimiter=",")
a3 = np.loadtxt(BASE / "LEAD_scan_m3/lte_results.csv", delimiter=",")
t = a3[:, 0]; obs = a3[:, 2]; m0 = a0[:, 1]; m3 = a3[:, 1]
mh = (t >= 2000.0) & (t <= 2022.0)
# Scale models to obs std on train for visual comparison
mt = (t >= 1880.0) & (t < 2000.0)
s0 = np.std(obs[mt]) / (np.std(m0[mt]) + 1e-12)
s3 = np.std(obs[mt]) / (np.std(m3[mt]) + 1e-12)
ax.plot(t[mh], obs[mh], color="#2c3e50", lw=1.4, label="Observed IODE (detrended)")
ax.plot(t[mh], m0[mh]*s0, color="#9ca3af", lw=0.95, ls="--", alpha=0.85,
        label=f"MEEUS_R3 Lead 0 (HO={VERIFY['lead_scan']['0']['HO_detr']:+.2f}, HP3={VERIFY['lead_scan']['0']['HO_hp3']:+.2f})")
ax.plot(t[mh], m3[mh]*s3, color="#d95319", lw=1.25, alpha=0.92,
        label=f"MEEUS_R3 Lead −3 (HO={VERIFY['lead_scan']['-3']['HO_detr']:+.2f}, HP3={VERIFY['lead_scan']['-3']['HO_hp3']:+.2f})")
ax.axhline(0, color="#666666", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(2000, 2022)
ax.set_xlabel("Year")
ax.set_ylabel("Detrended IODE (°C)")
ax.set_title("C. Holdout 2000–2022: Lead −3 Locks Fast Erratic Spikes", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

# Panel D: Holdout 1960-1970 Time Series (Zero-Shot MEEUS_R3 Lead -5 vs Obs)
ax = axes[1, 1]
a60 = np.loadtxt(BASE / "OPT_HO1960_ZS/lte_results.csv", delimiter=",")
t6 = a60[:, 0]; obs6 = a60[:, 2]; m6 = a60[:, 1]
mh6 = (t6 >= 1960.0) & (t6 <= 1970.0)
mt6 = ~mh6
s6 = np.std(obs6[mt6]) / (np.std(m6[mt6]) + 1e-12)
v6 = VERIFY["variants"]["OPT_HO1960_ZS"]
ax.plot(t6[mh6], obs6[mh6], color="#2c3e50", lw=1.45, label="Observed IODE (detrended)")
ax.plot(t6[mh6], m6[mh6]*s6, color="#d95319", lw=1.35,
        label=f"Zero-Shot MEEUS_R3 Lead −5 (HO={v6['HO_detr']:+.3f}, HP3={v6['HO_hp3']:+.3f})")
ax.axhline(0, color="#666666", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(1960, 1970)
ax.set_xlabel("Year")
ax.set_ylabel("Detrended IODE (°C)")
ax.set_title("D. Holdout 1960–1970: +0.480 Detr / +0.458 HP<3y (vs dLOD +0.224)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

fig.suptitle("IODE Reappraisal: Removing Secular Trend & Recovering Fast Erratic Variance via 3–5 mo Lag",
             fontsize=11.8, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.962])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
