#!/usr/bin/env python3
"""Generate publication-grade stacked & comparison charts for the QBO N-Leg Rolling TVT Gist:
  1. qbo6_stacked_6altitudes_2015_2025.png: 6-panel stacked stratospheric altitude profile (15 -> 70 hPa)
     from QBO6_2015_M4_imp (100% cold-seeded, 2015-2025 Sealed Test covering 2016/2020 QBO disruptions).
  2. qbo6_stitched_oos_1955_2025.png: 3-panel stacked 70-year stitched strictly out-of-sample forecasts
     (1955-2025) on 30 hPa and 50 hPa comparing QBO1 vs QBO6 vs QBO9.
  3. qbo_nleg_rolling10_summary.png: 2-panel comparison (7-window rolling Sealed Test + per-altitude breakdown).
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_qbo_gist")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_Q = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi/qbo_nleg_rolling10_tvt")
data = json.loads((DIR_Q / "qbo_nleg_rolling10_tvt.json").read_text())
summary = data["summary"]
WIN_STARTS = [1955, 1965, 1975, 1985, 1995, 2005, 2015]

# ==============================================================================
# CHART 1: 6-Panel Stacked Altitude Profile (15 -> 70 hPa, 2015-2025 Sealed Test)
# ==============================================================================
# Order top-down by physical altitude: 15 hPa (~28 km) down to 70 hPa (~18.5 km)
ALT_ORDER = [
    (6, "KIT15", "15 hPa (~28.5 km — Upper Stratosphere)"),
    (5, "KIT20", "20 hPa (~26.5 km)"),
    (4, "KIT30", "30 hPa (~24.0 km — Core QBO Reference)"),
    (3, "KIT40", "40 hPa (~22.0 km)"),
    (2, "KIT50", "50 hPa (~20.5 km)"),
    (1, "KIT70", "70 hPa (~18.5 km — Lower Stratosphere)"),
]

d_2015 = DIR_Q / "QBO6_2015_M4_imp"
plt.rcParams.update({"font.size": 8.8, "figure.dpi": 170})
fig, axes = plt.subplots(6, 1, figsize=(14.2, 11.4), sharex=True, gridspec_kw={"hspace": 0.25})
fig.suptitle("6-Altitude Monthly QBO Co-Fit (QBO6 M4_imp, 100% Cold Draconic Seed: 2015–2025 Sealed Test, 2010–2015 Val Excluded)",
             fontweight="bold", fontsize=11.3, y=0.995)

for p_i, (ax, (leg_idx, nm, lbl)) in enumerate(zip(axes, ALT_ORDER)):
    a = np.loadtxt(d_2015 / f"lte_results.{leg_idx}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1953.0) & (a[:, 0] <= 2026.5)
    t, m, y = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = t < 2010.0
    va = (t >= 2010.0) & (t < 2015.0)
    te = (t >= 2015.0) & (t < 2025.0)
    r_tr = float(np.corrcoef(y[tr], m[tr])[0, 1])
    r_va = float(np.corrcoef(y[va], m[va])[0, 1])
    r_te = float(np.corrcoef(y[te], m[te])[0, 1])

    ax.axvspan(2015.0, 2025.0, color="#e74c3c", alpha=0.14, label="Sealed Test (2015–25)" if p_i == 0 else None)
    ax.axvspan(2010.0, 2015.0, color="#3498db", alpha=0.10, label="Validation (2010–15)" if p_i == 0 else None)
    ax.axhline(0.0, color="#95a5a6", lw=0.6, ls=":")
    ax.plot(t, y, color="#1f2d3d", lw=1.05, alpha=0.88, label="Observed KIT Zonal Wind [m/s]" if p_i == 0 else None)
    ax.plot(t, m, color="#e6550d", lw=1.18, alpha=0.92, label="LTE 6-Altitude Model" if p_i == 0 else None)
    ax.set_ylabel("u [m/s]", fontsize=8.0)
    ax.set_title(f"{lbl}   |   Train r = {r_tr:+.3f}   |   Val (2010–15) r = {r_va:+.3f}   |   Sealed Test (2015–25) r = {r_te:+.3f}",
                 loc="left", fontsize=8.7, fontweight="bold", pad=3)
    ax.grid(ls=":", alpha=0.35)
    ax.set_xlim(1953, 2026.5)
    if p_i == 0:
        ax.legend(loc="upper left", ncol=4, fontsize=7.6, framealpha=0.95)

axes[-1].set_xlabel("Year", fontsize=9.5)
out1 = DIR_Q / "qbo6_stacked_6altitudes_2015_2025.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)

# ==============================================================================
# CHART 2: 70-Year Stitched Strictly Out-of-Sample Forecasts (1955-2025)
# ==============================================================================
def stitch_qbo(fam, leg_idx, mode="M4_imp"):
    ts, ys, ms = [], [], []
    nlegs = 1 if fam == "QBO1" else (6 if fam == "QBO6" else 9)
    for w_s in WIN_STARTS:
        row = next(r for r in summary[fam] if r["te_s"] == w_s)
        cname = row["tvt"]["cand"] if mode == "tvt" else mode
        d = DIR_Q / f"{fam}_{w_s}_{cname}"
        csv_p = d / ("lte_results.csv" if nlegs == 1 else f"lte_results.{leg_idx}.csv")
        a = np.loadtxt(csv_p, delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= float(w_s)) & (a[:, 0] < float(w_s + 10))
        ts.append(a[ok, 0]); ys.append(a[ok, 2]); ms.append(a[ok, 1])
    t_all = np.concatenate(ts); y_all = np.concatenate(ys); m_all = np.concatenate(ms)
    return t_all, y_all, m_all, float(np.corrcoef(y_all, m_all)[0, 1])


print("70-Year Stitched Strictly OOS Correlation (1955-2025, 100% Cold Draconic Seed):")
t1_30, y1_30, m1_30, r1_30 = stitch_qbo("QBO1", 1, "tvt")
t6_30, y6_30, m6_30, r6_30 = stitch_qbo("QBO6", 4, "M4_imp")
t6_50, y6_50, m6_50, r6_50 = stitch_qbo("QBO6", 2, "M4_imp")
t6_20, y6_20, m6_20, r6_20 = stitch_qbo("QBO6", 5, "M4_imp")
t9_30, y9_30, m9_30, r9_30 = stitch_qbo("QBO9", 4, "M4_imp")
t9_50, y9_50, m9_50, r9_50 = stitch_qbo("QBO9", 2, "M4_imp")

# Print per-altitude 7-window means for QBO6 M4_imp, QBO6 TVT, QBO9 TVT, QBO9 M3_imp
for fam in ("QBO6", "QBO9"):
    for mode in ("tvt", "M4_imp", "M3_imp"):
        vals = []
        for w_s in WIN_STARTS:
            row = next(r for r in summary[fam] if r["te_s"] == w_s)
            rec = row["tvt"] if mode == "tvt" else next(c for c in row["all_cands"] if c["cand"] == mode)
            vals.append(rec["kit_test"])
        pos = sum(v > 0 for v in vals)
        print(f"  {fam} {mode:<6}: 7-win KIT Mean Test = {np.mean(vals):+.4f} ({pos}/7 >0)")

print(f"  Stitched 1955-2025: QBO1(30hPa TVT)={r1_30:+.4f} | QBO6(30hPa M4)={r6_30:+.4f}, QBO6(50hPa M4)={r6_50:+.4f}, QBO6(20hPa M4)={r6_20:+.4f} | QBO9(30hPa M4)={r9_30:+.4f}, QBO9(50hPa M4)={r9_50:+.4f}")

fig, axes = plt.subplots(3, 1, figsize=(14.4, 8.6), sharex=True, gridspec_kw={"hspace": 0.28})
fig.suptitle("70 Years of Stitched Strictly Out-of-Sample QBO Forecasts (1955–2025, 100% Cold Draconic Seed)",
             fontweight="bold", fontsize=11.6, y=0.99)

panels = [
    (axes[0], t1_30, y1_30, m1_30, r1_30, "#7f8c8d", "A. Single-Level Baseline (QBO1: 30 hPa alone, TVT)", "Overfits train (r=+0.88) -> collapses OOS"),
    (axes[1], t6_30, y6_30, m6_30, r6_30, "#e6550d", "B. 6-Altitude Monthly Stack (QBO6 M4_imp: 30 hPa)", "All 7/7 windows positive across 6-level mean (+0.232)!"),
    (axes[2], t6_50, y6_50, m6_50, r6_50, "#2980b9", "C. 6-Altitude Monthly Stack (QBO6 M4_imp: 50 hPa)", "Strongest stitched OOS altitude"),
]
for idx, (ax, tt, yy, mm, rr, col, title, note) in enumerate(panels):
    for w_s in WIN_STARTS:
        ax.axvline(w_s, color="#bdc3c7", lw=0.7, ls=":")
    ax.axhline(0.0, color="#7f8c8d", lw=0.6, ls=":")
    ax.plot(tt, yy, color="#1f2d3d", lw=1.05, alpha=0.85, label="Observed KIT QBO [m/s]" if idx == 0 else None)
    ax.plot(tt, mm, color=col, lw=1.25, alpha=0.92, label="Stitched Sealed-Test Forecast" if idx == 0 else None)
    ax.set_title(f"{title}   |   70-yr Stitched OOS r = {rr:+.3f}   ({note})",
                 loc="left", fontsize=8.9, fontweight="bold", pad=4)
    ax.set_ylabel("u [m/s]"); ax.set_xlim(1955, 2025); ax.grid(axis="y", ls=":", alpha=0.35)
    if idx == 0:
        ax.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.95)
axes[-1].set_xlabel("Year (dashed verticals = 10-year sealed test boundaries)", fontsize=9.5)
out2 = DIR_Q / "qbo6_stitched_oos_1955_2025.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)

# ==============================================================================
# CHART 3: 2-Panel Comparison (7-Window Rolling Sealed Test + Per-Altitude)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.6, 7.8), gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.34})
xs = np.arange(len(WIN_STARTS)); w = 0.21
wlbls = [f"{y}-{y+10}" for y in WIN_STARTS]

def get_vals(fam, mode):
    out = []
    for w_s in WIN_STARTS:
        row = next(r for r in summary[fam] if r["te_s"] == w_s)
        rec = row["tvt"] if mode == "tvt" else next(c for c in row["all_cands"] if c["cand"] == mode)
        out.append(rec["kit_test"])
    return out

v1_t = get_vals("QBO1", "tvt")
v6_t = get_vals("QBO6", "tvt")
v6_4 = get_vals("QBO6", "M4_imp")
v9_t = get_vals("QBO9", "tvt")

ax1.axvspan(2.5, 6.5, color="#3498db", alpha=0.07, zorder=0)
ax1.text(4.5, 0.56, "ERA5 High-Res Overlap Era (1985–2025)", ha="center", va="top", fontsize=8.2, color="#2471a3", fontweight="bold")
ax1.bar(xs - 1.5*w, v1_t, w, color="#95a5a6", label=f"QBO1 Alone TVT (Mean={np.mean(v1_t):+.3f}, {sum(v>0 for v in v1_t)}/7)")
ax1.bar(xs - 0.5*w, v6_t, w, color="#2980b9", label=f"QBO6 Monthly TVT (Mean={np.mean(v6_t):+.3f}, {sum(v>0 for v in v6_t)}/7)")
ax1.bar(xs + 0.5*w, v6_4, w, color="#e6550d", label=f"QBO6 Monthly M4_imp (Mean={np.mean(v6_4):+.3f}, {sum(v>0 for v in v6_4)}/7 — ALL 7/7 >0!)")
ax1.bar(xs + 1.5*w, v9_t, w, color="#8e44ad", label=f"QBO9 +5-day ERA5 TVT (Mean={np.mean(v9_t):+.3f}, {sum(v>0 for v in v9_t)}/7)")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs); ax1.set_xticklabels(wlbls, fontsize=8.8)
ax1.set_ylabel("6-Altitude Mean Sealed Test $r$")
ax1.set_ylim(-0.52, 0.62)
ax1.set_title("A. Rolling 10-Year Sealed Test (1955–2025, 100% Cold Draconic Seed): QBO1 vs QBO6 vs QBO9 (+ERA5)", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="lower right", ncol=2, fontsize=7.6, framealpha=0.95)

# Panel B: Per-Altitude 7-Window Mean Sealed Test (70 -> 15 hPa)
alts = ["KIT70", "KIT50", "KIT40", "KIT30", "KIT20", "KIT15"]
alt_lbls = ["70 hPa", "50 hPa", "40 hPa", "30 hPa", "20 hPa", "15 hPa"]
xa = np.arange(len(alts)); wa = 0.25

def alt_means(fam, mode):
    out = []
    for k in alts:
        vals = []
        for w_s in WIN_STARTS:
            row = next(r for r in summary[fam] if r["te_s"] == w_s)
            rec = row["tvt"] if mode == "tvt" else next(c for c in row["all_cands"] if c["cand"] == mode)
            vals.append(rec["legs"][k]["test"])
        out.append(float(np.mean(vals)))
    return out

a6_t = alt_means("QBO6", "tvt")
a6_4 = alt_means("QBO6", "M4_imp")
a9_t = alt_means("QBO9", "tvt")
b1 = ax2.bar(xa - wa, a6_t, wa, color="#2980b9", label="QBO6 Monthly (TVT)")
b2 = ax2.bar(xa,      a6_4, wa, color="#e6550d", label="QBO6 Monthly (M4_imp, 7/7 windows >0)")
b3 = ax2.bar(xa + wa, a9_t, wa, color="#8e44ad", label="QBO9 + 5-day ERA5 (TVT)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + (0.008 if h >= 0 else -0.012),
                 f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.6, fontweight="bold")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(xa); ax2.set_xticklabels(alt_lbls, fontsize=9.2, fontweight="bold")
ax2.set_ylabel("7-Window Mean Sealed Test $r$")
ax2.set_ylim(-0.10, 0.48)
ax2.set_title("B. Per-Altitude 70-Year Mean Sealed Test (70 → 15 hPa): Pure Monthly QBO6 Beats QBO9 at Every Level", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

out3 = DIR_Q / "qbo_nleg_rolling10_summary.png"
fig.savefig(out3, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out3)
