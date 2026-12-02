#!/usr/bin/env python3
"""Generate publication-grade stacked & comparison charts for the AMO + TNA Rolling TVT Gist:
  1. amo_tna_nao_stacked_3legs_1960_1970.png: 3-panel stacked observed vs. model curves for AMO, TNA, NAO
     (AMO_TNA_NAO Modest winner, 1960-1970 Sealed Test & 1970-1980 Val excluded).
  2. amo_tna_stitched_oos_1890_2020.png: 2-panel stacked 130-year stitched strictly out-of-sample
     forecasts on AMO and TNA (restoring the 65-yr multidecadal wave that 10-yr windows subtract out!).
  3. amo_tna_rolling10_summary.png: 2-panel comparison (14-decade Modest & TVT-ES + 130-yr stitched bar).
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_amo_gist")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_A = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi/amo_tna_rolling10_tvt")
res = json.loads((DIR_A / "amo_tna_rolling10_tvt.json").read_text())
DECADES = list(range(1880, 2020, 10))

# ==============================================================================
# CHART 1: 3-Panel Stacked Time Series of AMO_TNA_NAO (1960-1970 Sealed Test)
# ==============================================================================
d60 = DIR_A / "AMO_TNA_NAO_1960_modest"
LEG_LABELS = [
    "Leg 1: AMO (Atlantic Multidecadal Oscillation, amo.dat)",
    "Leg 2: TNA (Tropical North Atlantic SST, tna.dat)",
    "Leg 3: NAO (North Atlantic Oscillation Support Leg, nao.dat)",
]

plt.rcParams.update({"font.size": 8.9, "figure.dpi": 170})
fig, axes = plt.subplots(3, 1, figsize=(14.2, 7.6), sharex=True, gridspec_kw={"hspace": 0.26})
fig.suptitle("3-Leg Atlantic Co-Fit (AMO + TNA + NAO, Modest W5/NM2: 1960–1970 Sealed Test, 1970–1980 Val Excluded)",
             fontweight="bold", fontsize=11.5, y=0.99)

for i, (ax, lbl) in enumerate(zip(axes, LEG_LABELS), 1):
    a = np.loadtxt(d60 / f"lte_results.{i}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2024.0)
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
    ax.plot(t, mz, color="#e6550d", lw=1.20, alpha=0.92, label="LTE 3-Leg Model" if i == 1 else None)
    ax.set_ylabel("z-score", fontsize=8.2)
    ax.set_title(f"{lbl}   |   Train r = {r_tr:+.3f}   |   10-yr Test (1960–70) r = {r_te:+.3f}   |   Val (1970–80) r = {r_va:+.3f}",
                 loc="left", fontsize=8.8, fontweight="bold", pad=3)
    ax.grid(ls=":", alpha=0.35)
    ax.set_xlim(1880, 2024)
    if i == 1:
        ax.legend(loc="upper right", ncol=4, fontsize=7.8, framealpha=0.95)

axes[-1].set_xlabel("Year", fontsize=9.5)
out1 = DIR_A / "amo_tna_nao_stacked_3legs_1960_1970.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)

# ==============================================================================
# CHART 2: 2-Panel Stacked 130-Year Stitched Strictly OOS Forecasts (AMO & TNA)
# ==============================================================================
def stitch_leg(cfg, leg_idx, kind="modest"):
    ts, os_, ms = [], [], []
    for y in DECADES:
        row = next(r for r in res[cfg] if r["te_s"] == y)
        if kind == "modest":
            p = DIR_A / f"{cfg}_{y}_modest" / f"lte_results.{leg_idx}.csv"
        else:
            dname = f"{cfg}_{y}_polish" if row["es_src"] == "polish" else f"{cfg}_{y}_s_{row['tvt_ltep3']:.2f}"
            p = DIR_A / dname / f"lte_results.{leg_idx}.csv"
        a = np.loadtxt(p, delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= float(y)) & (a[:, 0] < float(y + 10))
        ts.append(a[ok, 0]); os_.append(a[ok, 2]); ms.append(a[ok, 1])
    t_all = np.concatenate(ts); o_all = np.concatenate(os_); m_all = np.concatenate(ms)
    mk90 = t_all >= 1890.0
    return t_all, o_all, m_all, float(np.corrcoef(o_all[mk90], m_all[mk90])[0, 1])


stitched = {}
print("1890-2020 Stitched Strictly OOS Correlation (Multidecadal + Interannual Combined):")
for cfg in ("AMO_TNA2", "AMO_TNA_NAO", "AMO_TNA_VAR"):
    for kind in ("modest", "es"):
        ta, oa, ma, ra = stitch_leg(cfg, 1, kind)
        tt, ot, mt, rt = stitch_leg(cfg, 2, kind)
        stitched[(cfg, kind)] = (ta, oa, ma, ra, tt, ot, mt, rt)
        print(f"  {cfg:<12} {kind:<6}: AMO stitched r = {ra:+.4f} | TNA stitched r = {rt:+.4f} | Mean = {0.5*(ra+rt):+.4f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.4, 7.6), sharex=True, gridspec_kw={"hspace": 0.28})
fig.suptitle("130 Years of Stitched Strictly Out-of-Sample Forecasts on `amo.dat` & `tna.dat` (1890–2020, Sealed Decades)",
             fontweight="bold", fontsize=11.5, y=0.99)

ta2, oa2, ma2, ra2, tt2, ot2, mt2, rt2 = stitched[("AMO_TNA2", "modest")]
tan, oan, man, ran, ttn, otn, mtn, rtn = stitched[("AMO_TNA_NAO", "modest")]
tav, oav, mav, rav, ttv, otv, mtv, rtv = stitched[("AMO_TNA_VAR", "modest")]

for y in DECADES:
    ax1.axvline(y, color="#bdc3c7", lw=0.6, ls=":")
    ax2.axvline(y, color="#bdc3c7", lw=0.6, ls=":")

ax1.plot(tan, oan, color="#1f2d3d", lw=1.15, alpha=0.88, label="Observed `amo.dat`")
ax1.plot(ta2, ma2, color="#95a5a6", lw=1.05, ls="--", alpha=0.85, label=f"AMO+TNA 2-Leg (r = {ra2:+.3f})")
ax1.plot(tan, man, color="#e6550d", lw=1.25, alpha=0.92, label=f"AMO+TNA+NAO 3-Leg (r = {ran:+.3f})")
ax1.plot(tav, mav, color="#2980b9", lw=1.20, alpha=0.90, label=f"AMO+TNA+4 Variants 6-Leg (r = {rav:+.3f})")
ax1.set_title(f"A. AMO (`amo.dat`) — Stitched 1890–2020 Strictly OOS: 2-Leg {ra2:+.3f} | +NAO {ran:+.3f} | +4 AMO Variants {rav:+.3f}",
              loc="left", fontsize=9.0, fontweight="bold", pad=4)
ax1.set_ylabel("AMO Index"); ax1.set_ylim(-6.5, 6.5); ax1.grid(axis="y", ls=":", alpha=0.35)
ax1.legend(loc="upper left", ncol=4, fontsize=7.9, framealpha=0.95)

ax2.plot(ttn, otn, color="#1f2d3d", lw=1.15, alpha=0.88, label="Observed `tna.dat`")
ax2.plot(tt2, mt2, color="#95a5a6", lw=1.05, ls="--", alpha=0.85, label=f"AMO+TNA 2-Leg (r = {rt2:+.3f})")
ax2.plot(ttn, mtn, color="#e6550d", lw=1.25, alpha=0.92, label=f"AMO+TNA+NAO 3-Leg (r = {rtn:+.3f})")
ax2.plot(ttv, mtv, color="#2980b9", lw=1.20, alpha=0.90, label=f"AMO+TNA+4 Variants 6-Leg (r = {rtv:+.3f})")
ax2.set_title(f"B. TNA (`tna.dat`) — Stitched 1890–2020 Strictly OOS: 2-Leg {rt2:+.3f} | +NAO {rtn:+.3f} | +4 AMO Variants {rtv:+.3f}",
              loc="left", fontsize=9.0, fontweight="bold", pad=4)
ax2.set_ylabel("TNA [°C]"); ax2.set_xlim(1890, 2020); ax2.set_ylim(-1.4, 1.5); ax2.grid(axis="y", ls=":", alpha=0.35)
ax2.legend(loc="upper left", ncol=4, fontsize=7.9, framealpha=0.95)
ax2.set_xlabel("Year (dashed verticals = 10-year sealed test boundaries)", fontsize=9.5)

out2 = DIR_A / "amo_tna_stitched_oos_1890_2020.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)

# ==============================================================================
# CHART 3: 2-Panel Comparison (14-Decade 10-Yr Mean vs 130-Yr Stitched OOS)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.6, 7.6), gridspec_kw={"height_ratios": [1.25, 0.95], "hspace": 0.34})
xs = np.arange(len(DECADES)); w = 0.27
decs = [r["decade"] for r in res["AMO_TNA2"]]

m2 = np.mean([r["modest"]["at_test"] for r in res["AMO_TNA2"]]); p2 = sum(r["modest"]["at_test"] > 0 for r in res["AMO_TNA2"])
mn = np.mean([r["modest"]["at_test"] for r in res["AMO_TNA_NAO"]]); pn = sum(r["modest"]["at_test"] > 0 for r in res["AMO_TNA_NAO"])
mv = np.mean([r["modest"]["at_test"] for r in res["AMO_TNA_VAR"]]); pv = sum(r["modest"]["at_test"] > 0 for r in res["AMO_TNA_VAR"])

ax1.bar(xs - w, [r["modest"]["at_test"] for r in res["AMO_TNA2"]],    w, color="#95a5a6", label=f"AMO+TNA 2-Leg Modest (Mean={m2:+.3f}, {p2}/14)")
ax1.bar(xs,     [r["modest"]["at_test"] for r in res["AMO_TNA_NAO"]], w, color="#e6550d", label=f"AMO+TNA+NAO 3-Leg Modest (Mean={mn:+.3f}, {pn}/14 — Best 10-yr!)")
ax1.bar(xs + w, [r["modest"]["at_test"] for r in res["AMO_TNA_VAR"]], w, color="#2980b9", label=f"AMO+TNA+4 Variants 6-Leg Modest (Mean={mv:+.3f}, {pv}/14)")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs); ax1.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax1.set_ylabel("Within-Decade 10-Yr Test $r$")
ax1.set_ylim(-0.48, 0.65)
ax1.set_title("A. Within-Decade 10-Year Sealed Test (Interannual Wiggles Only; 65-yr Wave Subtracted Out)", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper center", ncol=3, fontsize=7.9, framealpha=0.95)

# Panel B: 130-Year Stitched Strictly OOS Bar Chart (AMO, TNA, Mean)
cats = ["AMO (1890–2020 Stitched)", "TNA (1890–2020 Stitched)", "AMO+TNA Mean (Stitched)"]
xc = np.arange(len(cats)); wc = 0.24
v2 = [ra2, rt2, 0.5 * (ra2 + rt2)]
vn = [ran, rtn, 0.5 * (ran + rtn)]
vv = [rav, rtv, 0.5 * (rav + rtv)]
b1 = ax2.bar(xc - wc, v2, wc, color="#95a5a6", label="AMO+TNA 2-Leg (Modest)")
b2 = ax2.bar(xc,      vn, wc, color="#e6550d", label="AMO+TNA+NAO 3-Leg (Modest)")
b3 = ax2.bar(xc + wc, vv, wc, color="#2980b9", label="AMO+TNA+4 AMO Variants 6-Leg (Modest)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + (0.012 if h >= 0 else -0.014),
                 f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8.0, fontweight="bold")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(xc); ax2.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
ax2.set_ylabel("130-Yr Stitched OOS $r$")
ax2.set_ylim(-0.15, max(v2 + vn + vv) + 0.14)
ax2.set_title("B. 130-Year Stitched Strictly OOS Correlation (Multidecadal 65-Yr Wave + Interannual Combined)", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper right", fontsize=8.1, framealpha=0.95)

out3 = DIR_A / "amo_tna_rolling10_summary.png"
fig.savefig(out3, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out3)
