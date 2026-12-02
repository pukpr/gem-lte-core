#!/usr/bin/env python3
"""Generate publication-grade stacked & summary plots for the Baltic N-Leg Rolling TVT Gist:
  1. bal4_stacked_4legs_1960_1970.png: 4-panel stacked observed vs. model curves for all 4 pure MSL legs
     (Baltic_3pt_na, Stockholm, Helsinki, Warnemunde) on the seed-clean 1960-1970 sealed test run.
  2. bal4_stitched_oos_1880_2020.png: 3-panel stacked 140-year stitched strictly out-of-sample forecasts
     on baltic_3pt_na.dat comparing BAL1 vs BAL4 (Pure MSL) vs BAL4+NAO (showing why NAO is excluded).
  3. baltic_nleg_rolling10_summary.png: Clean 2-panel 14-decade bar chart (Modest & TVT Early-Stop)
     comparing BAL1 vs BAL4 (Pure MSL winner) vs BAL4+NAO.
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_bal_gist")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_B = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi/baltic_nleg_rolling10_tvt")
res = json.loads((DIR_B / "baltic_nleg_rolling10_tvt.json").read_text())
DECADES = list(range(1880, 2020, 10))

# ==============================================================================
# CHART 1: 4-Panel Stacked Time Series of BAL4 Pure MSL (1960-1970 Sealed Test)
# ==============================================================================
LEG_LABELS = [
    "Leg 1: Baltic 3-Point Basin Index (baltic_3pt_na.dat)",
    "Leg 2: Stockholm #78 Tide Gauge (stockholm.dat)",
    "Leg 3: Helsinki #14 Tide Gauge (helsinki.dat)",
    "Leg 4: Warnemünde #11 Tide Gauge (warnemunde.dat)",
]

d4_1960 = DIR_B / "BAL4_1960_modest"
plt.rcParams.update({"font.size": 8.9, "figure.dpi": 170})
fig, axes = plt.subplots(4, 1, figsize=(14.2, 8.8), sharex=True, gridspec_kw={"hspace": 0.25})
fig.suptitle("4-Leg Pure Baltic MSL Co-Fit (BAL4: 1960–1970 Sealed Test, 1970–1980 Validation Excluded)",
             fontweight="bold", fontsize=11.8, y=0.99)

for i, (ax, lbl) in enumerate(zip(axes, LEG_LABELS), 1):
    a = np.loadtxt(d4_1960 / f"lte_results.{i}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 1960.0) | (t > 1980.0)
    te = (t >= 1960.0) & (t < 1970.0)
    va = (t >= 1970.0) & (t < 1980.0)
    r_tr = float(np.corrcoef(o[tr], m[tr])[0, 1])
    r_te = float(np.corrcoef(o[te], m[te])[0, 1])
    r_va = float(np.corrcoef(o[va], m[va])[0, 1])

    oz = (o - np.mean(o)) / np.std(o)
    mz = (m - np.mean(m)) / np.std(m)

    ax.axvspan(1960.0, 1970.0, color="#e74c3c", alpha=0.14, label="Sealed Test (1960–70)" if i == 1 else None)
    ax.axvspan(1970.0, 1980.0, color="#3498db", alpha=0.10, label="Validation (1970–80)" if i == 1 else None)
    ax.plot(t, oz, color="#1f2d3d", lw=1.05, alpha=0.88, label="Observed (z-score)" if i == 1 else None)
    ax.plot(t, mz, color="#e6550d", lw=1.18, alpha=0.92, label="LTE 4-Leg MSL Model" if i == 1 else None)
    ax.set_ylabel("z-score", fontsize=8.2)
    ax.set_title(f"{lbl}   |   Train r = {r_tr:+.3f}   |   Sealed Test (1960–70) r = {r_te:+.3f}   |   Val (1970–80) r = {r_va:+.3f}",
                 loc="left", fontsize=8.8, fontweight="bold", pad=3)
    ax.grid(ls=":", alpha=0.35)
    ax.set_xlim(1880, 2025)
    if i == 1:
        ax.legend(loc="upper right", ncol=4, fontsize=7.8, framealpha=0.95)

axes[-1].set_xlabel("Year", fontsize=9.5)
out1 = DIR_B / "bal4_stacked_4legs_1960_1970.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)

# ==============================================================================
# CHART 2: 3-Panel Stacked 140-Year Stitched Strictly Out-of-Sample Forecasts
# ==============================================================================
def stitch_oos(cfg, kind):
    ts, os_, ms = [], [], []
    nlegs = 1 if cfg == "BAL1" else (4 if cfg == "BAL4" else 5)
    csv_name = "lte_results.csv" if nlegs == 1 else "lte_results.1.csv"
    for y in DECADES:
        row = next(r for r in res[cfg] if r["te_s"] == y)
        if kind == "modest":
            p = DIR_B / f"{cfg}_{y}_modest" / csv_name
        elif kind == "es":
            if row["es_src"] == "polish":
                p = DIR_B / f"{cfg}_{y}_polish" / csv_name
            else:
                p = DIR_B / f"{cfg}_{y}_s_{row['tvt_ltep3']:.2f}" / csv_name
        elif kind == "blend":
            pm = DIR_B / f"{cfg}_{y}_modest" / csv_name
            pe = DIR_B / (f"{cfg}_{y}_polish" if row["es_src"] == "polish" else f"{cfg}_{y}_s_{row['tvt_ltep3']:.2f}") / csv_name
            am = np.loadtxt(pm, delimiter=","); ae = np.loadtxt(pe, delimiter=",")
            ok = (am[:, 2] != 0.0) & (am[:, 0] >= float(y)) & (am[:, 0] < float(y + 10))
            ts.append(am[ok, 0]); os_.append(am[ok, 2]); ms.append(0.65 * am[ok, 1] + 0.35 * ae[ok, 1])
            continue
        a = np.loadtxt(p, delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= float(y)) & (a[:, 0] < float(y + 10))
        ts.append(a[ok, 0]); os_.append(a[ok, 2]); ms.append(a[ok, 1])
    t_all = np.concatenate(ts); o_all = np.concatenate(os_); m_all = np.concatenate(ms)
    mk90 = t_all >= 1890.0
    return t_all, o_all, m_all, float(np.corrcoef(o_all[mk90], m_all[mk90])[0, 1])


t1, o1, m1, r1 = stitch_oos("BAL1", "modest")
t4, o4, m4, r4 = stitch_oos("BAL4", "modest")
t4b, o4b, m4b, r4b = stitch_oos("BAL4", "blend")
t5, o5, m5, r5 = stitch_oos("BAL4_NAO", "modest")
_, _, _, r1e = stitch_oos("BAL1", "es")
_, _, _, r4e = stitch_oos("BAL4", "es")
_, _, _, r5e = stitch_oos("BAL4_NAO", "es")

print("140-Year Stitched Strictly OOS Correlation on baltic_3pt_na.dat:")
print(f"  BAL1 Modest:     r = {r1:+.4f}  | BAL1 TVT-ES:     r = {r1e:+.4f}")
print(f"  BAL4 MSL Modest: r = {r4:+.4f}  | BAL4 MSL TVT-ES: r = {r4e:+.4f}  | BAL4 65/35 Blend: r = {r4b:+.4f}")
print(f"  BAL4+NAO Modest: r = {r5:+.4f}  | BAL4+NAO TVT-ES: r = {r5e:+.4f}")

fig, axes = plt.subplots(3, 1, figsize=(14.4, 8.6), sharex=True, gridspec_kw={"hspace": 0.28})
fig.suptitle("140 Years of Stitched Strictly Out-of-Sample Predictions on `baltic_3pt_na.dat` (1880–2020, 14 Sealed Decades)",
             fontweight="bold", fontsize=11.6, y=0.99)

panels = [
    (axes[0], t1, o1, m1, r1, "#7f8c8d", "A. Single-Leg Baseline (BAL1: baltic_3pt_na alone, Modest)", "10/14 decades > 0; Mean Decade r = +0.071"),
    (axes[1], t4, o4, m4, r4, "#2980b9", "B. 4-Leg Pure MSL Winner (BAL4: Baltic + Stockholm + Helsinki + Warnemünde)", "12/14 decades > 0; Mean Decade r = +0.221 (3.1× BAL1!)"),
    (axes[2], t5, o5, m5, r5, "#c0392b", "C. Adding NAO Hurts Hold-Out (BAL4 + NAO, 5-Leg — Rejected)", "6/14 decades > 0; Mean Decade r = +0.015"),
]

for idx, (ax, tt, oo, mm, rr, col, title, note) in enumerate(panels):
    for y in DECADES:
        ax.axvline(y, color="#bdc3c7", lw=0.6, ls=":")
    ax.plot(tt, oo, color="#1f2d3d", lw=1.00, alpha=0.82, label="Observed `baltic_3pt_na.dat`" if idx == 0 else None)
    ax.plot(tt, mm, color=col, lw=1.22, alpha=0.92, label="Stitched Sealed-Test Forecast" if idx == 0 else None)
    ax.set_title(f"{title}   |   1890–2020 Stitched OOS r = {rr:+.3f}   ({note})",
                 loc="left", fontsize=8.9, fontweight="bold", pad=4)
    ax.set_ylabel("MSL Anomaly [mm]")
    ax.set_xlim(1890, 2020)
    ax.set_ylim(-260, 290)
    ax.grid(axis="y", ls=":", alpha=0.35)
    if idx == 0:
        ax.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.95)

axes[-1].set_xlabel("Year (dashed verticals = 10-year sealed test boundaries)", fontsize=9.5)
out2 = DIR_B / "bal4_stitched_oos_1880_2020.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)

# ==============================================================================
# CHART 3: Clean 2-Panel Decade-by-Decade Summary (Modest vs TVT Early-Stop)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.8, 7.8), gridspec_kw={"hspace": 0.34})
xs = np.arange(len(DECADES)); w = 0.26
decs = [r["decade"] for r in res["BAL1"]]

m1 = np.mean([r["modest_test"] for r in res["BAL1"]]); p1 = sum(r["modest_test"] > 0 for r in res["BAL1"])
m4 = np.mean([r["modest_test"] for r in res["BAL4"]]); p4 = sum(r["modest_test"] > 0 for r in res["BAL4"])
m5 = np.mean([r["modest_test"] for r in res["BAL4_NAO"]]); p5 = sum(r["modest_test"] > 0 for r in res["BAL4_NAO"])
ax1.bar(xs - w, [r["modest_test"] for r in res["BAL1"]], w, color="#95a5a6", label=f"BAL1 Alone (Mean={m1:+.3f}, {p1}/14)")
ax1.bar(xs,     [r["modest_test"] for r in res["BAL4"]], w, color="#2980b9", label=f"BAL4 Pure MSL Winner (Mean={m4:+.3f}, {p4}/14)")
ax1.bar(xs + w, [r["modest_test"] for r in res["BAL4_NAO"]], w, color="#c0392b", alpha=0.82, label=f"BAL4+NAO Rejected (Mean={m5:+.3f}, {p5}/14)")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs); ax1.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax1.set_ylabel("Sealed 10-Yr Test $r$")
ax1.set_ylim(-0.48, 0.72)
ax1.set_title("A. Modest (W5, NM=2, TR ≈ 0.64) Rolling 10-Year Sealed Test: Pure MSL BAL4 Beats BAL1 & BAL4+NAO", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

e1 = np.mean([r["es_test"] for r in res["BAL1"]]); pe1 = sum(r["es_test"] > 0 for r in res["BAL1"])
e4 = np.mean([r["es_test"] for r in res["BAL4"]]); pe4 = sum(r["es_test"] > 0 for r in res["BAL4"])
e5 = np.mean([r["es_test"] for r in res["BAL4_NAO"]]); pe5 = sum(r["es_test"] > 0 for r in res["BAL4_NAO"])
ax2.bar(xs - w, [r["es_test"] for r in res["BAL1"]], w, color="#f39c12", label=f"BAL1 TVT Early-Stop (Mean={e1:+.3f}, {pe1}/14)")
ax2.bar(xs,     [r["es_test"] for r in res["BAL4"]], w, color="#e6550d", label=f"BAL4 Pure MSL TVT Early-Stop (Mean={e4:+.3f}, {pe4}/14)")
ax2.bar(xs + w, [r["es_test"] for r in res["BAL4_NAO"]], w, color="#27ae60", alpha=0.82, label=f"BAL4+NAO TVT Early-Stop (Mean={e5:+.3f}, {pe5}/14)")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(xs); ax2.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax2.set_ylabel("Sealed 10-Yr Test $r$")
ax2.set_ylim(-0.48, 0.72)
ax2.set_title("B. High-Winding TVT Early-Stopped (W10, NM=3) Rolling 10-Year Sealed Test: BAL4 Still Beats BAL1 & BAL4+NAO", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

out3 = DIR_B / "baltic_nleg_rolling10_summary.png"
fig.savefig(out3, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out3)
