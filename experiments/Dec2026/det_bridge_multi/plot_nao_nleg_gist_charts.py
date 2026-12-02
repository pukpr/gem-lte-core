#!/usr/bin/env python3
"""Generate publication-grade stacked plots for the NAO N-Leg Rolling TVT Gist:
  1. nao6_stacked_6legs_1960_1970.png: 6-panel stacked observed vs. model curves for all 6 legs
     of the seed-clean 1960-1970 sealed-test NAO6 run (with Test & Val windows shaded).
  2. nao6_stitched_oos_1880_2020.png: 3-panel stacked 140-year stitched out-of-sample predictions
     on nao.dat comparing N=1 vs N=3 vs N=6 across all 14 rolling 10-year sealed test decades.
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_gist")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi")
DIR_1 = BASE / "nao_rolling10_tvt"
DIR_N = BASE / "nao_nleg_rolling10_tvt"

# ==============================================================================
# CHART 1: 6-Panel Stacked Time Series of NAO6 (1960-1970 Sealed Test Run)
# ==============================================================================
LEG_LABELS = [
    ("Leg 1: NAO (Primary Index)", "1960–70 Sealed Test"),
    ("Leg 2: NAO Gibraltar (Jones)", "1960–70 Sealed Test"),
    ("Leg 3: Azores–Reykjavik Dipole", "1960–70 Sealed Test"),
    ("Leg 4: Azores SLP (South Pole)", "1960–70 Sealed Test"),
    ("Leg 5: Gibraltar SLP (South Pole)", "1960–70 Sealed Test"),
    ("Leg 6: Reykjavik SLP (North Pole)", "1960–70 Sealed Test"),
]

d6_1960 = DIR_N / "NAO6_1960_modest"
plt.rcParams.update({"font.size": 8.8, "figure.dpi": 170})
fig, axes = plt.subplots(6, 1, figsize=(14.2, 11.4), sharex=True, gridspec_kw={"hspace": 0.24})
fig.suptitle("6-Leg NAO Dipole Family Co-Fit (1960–1970 Sealed Test, 1970–1980 Validation Excluded)",
             fontweight="bold", fontsize=12.0, y=0.995)

for i, (ax, (lbl, _)) in enumerate(zip(axes, LEG_LABELS), 1):
    a = np.loadtxt(d6_1960 / f"lte_results.{i}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2024.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 1960.0) | (t > 1980.0)
    te = (t >= 1960.0) & (t < 1970.0)
    va = (t >= 1970.0) & (t < 1980.0)
    r_tr = float(np.corrcoef(o[tr], m[tr])[0, 1])
    r_te = float(np.corrcoef(o[te], m[te])[0, 1])
    r_va = float(np.corrcoef(o[va], m[va])[0, 1])

    # Standardize for clean visual comparison across different units
    mu, sd = float(np.mean(o)), float(np.std(o))
    oz = (o - mu) / sd
    mz = (m - float(np.mean(m))) / float(np.std(m))

    ax.axvspan(1960.0, 1970.0, color="#e74c3c", alpha=0.14, label="Sealed Test (1960–70)" if i == 1 else None)
    ax.axvspan(1970.0, 1980.0, color="#3498db", alpha=0.10, label="Validation (1970–80)" if i == 1 else None)
    ax.plot(t, oz, color="#1f2d3d", lw=1.05, alpha=0.88, label="Observed (z-score)" if i == 1 else None)
    ax.plot(t, mz, color="#e6550d", lw=1.15, alpha=0.92, label="LTE 6-Leg Model" if i == 1 else None)
    ax.set_ylabel("z-score", fontsize=8.0)
    ax.set_title(f"{lbl}   |   Train r = {r_tr:+.3f}   |   Sealed Test (1960–70) r = {r_te:+.3f}   |   Val (1970–80) r = {r_va:+.3f}",
                 loc="left", fontsize=8.8, fontweight="bold", pad=3)
    ax.grid(ls=":", alpha=0.35)
    ax.set_xlim(1880, 2023.5)
    if i == 1:
        ax.legend(loc="upper right", ncol=4, fontsize=7.8, framealpha=0.95)

axes[-1].set_xlabel("Year", fontsize=9.5)
out1 = DIR_N / "nao6_stacked_6legs_1960_1970.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)

# ==============================================================================
# CHART 2: 3-Panel Stacked 140-Year Stitched Strictly Out-of-Sample Predictions
# ==============================================================================
res_n = json.loads((DIR_N / "nao_nleg_rolling10_tvt.json").read_text())
DECADES = list(range(1880, 2020, 10))


def stitch_oos(mode):
    ts, os_, ms = [], [], []
    for y in DECADES:
        if mode == "N1_tvt":
            row = next(r for r in res_n["NAO1"] if r["te_s"] == y)
            l3 = row["tvt_ltep3"]
            csv_p = DIR_1 / f"d_{y}_s_{l3:.2f}" / "lte_results.csv"
        elif mode == "N3_tvt":
            row = next(r for r in res_n["NAO3"] if r["te_s"] == y)
            l3 = row["tvt_ltep3"]
            csv_p = DIR_N / f"NAO3_{y}_s_{l3:.2f}" / "lte_results.1.csv"
        elif mode == "N6_mod":
            csv_p = DIR_N / f"NAO6_{y}_modest" / "lte_results.1.csv"
        elif mode == "N6_tvt":
            row = next(r for r in res_n["NAO6"] if r["te_s"] == y)
            l3 = row["tvt_ltep3"]
            csv_p = DIR_N / f"NAO6_{y}_s_{l3:.2f}" / "lte_results.1.csv"
        a = np.loadtxt(csv_p, delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= float(y)) & (a[:, 0] < float(y + 10))
        t_d, m_d, o_d = a[ok, 0], a[ok, 1], a[ok, 2]
        # Scale model to observed std within training (already in obs units)
        ts.append(t_d); os_.append(o_d); ms.append(m_d)
    t_all = np.concatenate(ts); o_all = np.concatenate(os_); m_all = np.concatenate(ms)
    r_all = float(np.corrcoef(o_all, m_all)[0, 1])
    return t_all, o_all, m_all, r_all


t1, o1, m1, r1 = stitch_oos("N1_tvt")
t3, o3, m3, r3 = stitch_oos("N3_tvt")
t6m, o6m, m6m, r6m = stitch_oos("N6_mod")
t6t, o6t, m6t, r6t = stitch_oos("N6_tvt")

print(f"140-Year Stitched Strictly OOS Correlation on nao.dat:")
print(f"  N=1 TVT:    r = {r1:+.4f}")
print(f"  N=3 TVT:    r = {r3:+.4f}")
print(f"  N=6 Modest: r = {r6m:+.4f}")
print(f"  N=6 TVT:    r = {r6t:+.4f}")

fig, axes = plt.subplots(3, 1, figsize=(14.4, 8.6), sharex=True, gridspec_kw={"hspace": 0.28})
fig.suptitle("140 Years of Stitched Strictly Out-of-Sample Predictions on `nao.dat` (1880–2020, 14 Sealed Decades)",
             fontweight="bold", fontsize=11.8, y=0.99)

panels = [
    (axes[0], t1, o1, m1, r1, "#f39c12", "A. Single-Leg Baseline (N = 1, TVT)", "12/14 decades > 0; fails 1900–10 & 1970–80"),
    (axes[1], t3, o3, m3, r3, "#e6550d", "B. 3-Variant NAO Co-Fit (N = 3: NAO + Gibraltar + Azores–Reykjavik, TVT)", "13/14 decades > 0; 1970–80 cured"),
    (axes[2], t6t, o6t, m6t, r6t, "#8e44ad", "C. 6-Leg NAO Dipole Family (N = 6: 3 Indices + 3 Station Poles, TVT)", "14/14 decades > 0 (zero negative decades!)"),
]

for idx, (ax, tt, oo, mm, rr, col, title, note) in enumerate(panels):
    # Shade the two formerly-poor N=1 decades (1900-1910, 1970-1980)
    ax.axvspan(1900, 1910, color="#e74c3c", alpha=0.10, label="Formerly poor N=1 decades" if idx == 0 else None)
    ax.axvspan(1970, 1980, color="#e74c3c", alpha=0.10)
    for y in DECADES:
        ax.axvline(y, color="#bdc3c7", lw=0.6, ls=":")
    ax.plot(tt, oo, color="#1f2d3d", lw=1.05, alpha=0.85, label="Observed `nao.dat`" if idx == 0 else None)
    ax.plot(tt, mm, color=col, lw=1.20, alpha=0.92, label="Stitched Sealed-Test Forecast" if idx == 0 else None)
    ax.set_title(f"{title}   |   140-yr Stitched OOS r = {rr:+.3f}   ({note})",
                 loc="left", fontsize=9.0, fontweight="bold", pad=4)
    ax.set_ylabel("NAO Index")
    ax.set_xlim(1880, 2020)
    ax.grid(axis="y", ls=":", alpha=0.35)
    if idx == 0:
        ax.legend(loc="upper right", ncol=3, fontsize=8.0, framealpha=0.95)

axes[-1].set_xlabel("Year (dashed verticals = 10-year sealed test boundaries)", fontsize=9.5)
out2 = DIR_N / "nao6_stitched_oos_1880_2020.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)
