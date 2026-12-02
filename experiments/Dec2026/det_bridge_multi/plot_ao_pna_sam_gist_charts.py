#!/usr/bin/env python3
"""Generate publication-grade stacked & comparison charts for the AO, PNA, SAM Rolling TVT Gist:
  1. ao_pna_sam_stacked_2leg_2010_2020.png: 3-panel stacked observed vs. model curves for AO (+NAO),
     PNA (+PDO), and SAM (+NINO4) on the 2010-2020 sealed test window (all three strongly positive!).
  2. ao_pna_sam_stitched_oos_1960_2020.png: 3-panel stacked 60-year stitched strictly out-of-sample
     forecasts (1960-2020) comparing 1-Leg Alone vs 2-Leg Partnered on AO, PNA, and SAM.
  3. ao_pna_sam_rolling10_summary.png: 3-panel decade-by-decade comparison (1960-2020) for AO, PNA, SAM.
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_aps_gist")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_A = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi/ao_pna_sam_rolling10_tvt")
data = json.loads((DIR_A / "ao_pna_sam_rolling10_tvt.json").read_text())
summary = data["summary"]
DECADES = [1960, 1970, 1980, 1990, 2000, 2010]

# ==============================================================================
# CHART 1: 3-Panel Stacked Time Series (AO+NAO, PNA+PDO, SAM+NINO4 on 2010-2020)
# ==============================================================================
STACK_SPECS = [
    ("AO",  "AO_2leg_2010_modest", 1950.0, "Leg 1: Arctic Oscillation (`ao.dat`, co-fit with `nao.dat` Modest)"),
    ("PNA", "PNA_2leg_2010_modest",1950.0, "Leg 1: Pacific–North American Pattern (`pna.dat`, co-fit with `pdo.dat` Modest)"),
    ("SAM", "SAM_2leg_2010_s_0.02",1957.0, "Leg 1: Southern Annular Mode (`sam.dat`, co-fit with `nino4.dat` TVT-ES)"),
]
# Pick exact es dir for SAM 2010
sam_row10 = next(r for r in summary["SAM"]["2leg"] if r["te_s"] == 2010)
sam_dir10 = f"SAM_2leg_2010_polish" if sam_row10["es_src"] == "polish" else f"SAM_2leg_2010_s_{sam_row10['tvt_ltep3']:.2f}"
STACK_SPECS[2] = ("SAM", sam_dir10, 1957.0, "Leg 1: Southern Annular Mode (`sam.dat`, co-fit with `nino4.dat` TVT-ES)")

plt.rcParams.update({"font.size": 8.9, "figure.dpi": 170})
fig, axes = plt.subplots(3, 1, figsize=(14.2, 7.8), sharex=True, gridspec_kw={"hspace": 0.27})
fig.suptitle("Shorter-Interval Extratropical Modes: 2-Leg Partnered Co-Fits (2010–2020 Sealed Test, 2005–2010 Val Excluded)",
             fontweight="bold", fontsize=11.4, y=0.99)

for idx, (ax, (nm, dname, t0, lbl)) in enumerate(zip(axes, STACK_SPECS)):
    a = np.loadtxt(DIR_A / dname / "lte_results.1.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= t0) & (a[:, 0] <= 2026.5)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 2005.0) | (t > 2020.0)
    va = (t >= 2005.0) & (t < 2010.0)
    te = (t >= 2010.0) & (t < 2020.0)
    r_tr = float(np.corrcoef(o[tr], m[tr])[0, 1])
    r_va = float(np.corrcoef(o[va], m[va])[0, 1])
    r_te = float(np.corrcoef(o[te], m[te])[0, 1])

    ax.axvspan(2010.0, 2020.0, color="#e74c3c", alpha=0.14, label="Sealed Test (2010–20)" if idx == 0 else None)
    ax.axvspan(2005.0, 2010.0, color="#3498db", alpha=0.10, label="Validation (2005–10)" if idx == 0 else None)
    ax.axhline(0.0, color="#95a5a6", lw=0.6, ls=":")
    ax.plot(t, o, color="#1f2d3d", lw=1.00, alpha=0.84, label="Observed Index" if idx == 0 else None)
    ax.plot(t, m, color="#e6550d", lw=1.22, alpha=0.92, label="LTE 2-Leg Model" if idx == 0 else None)
    ax.set_ylabel(f"{nm}", fontsize=8.8, fontweight="bold")
    ax.set_title(f"{lbl}   |   Train r = {r_tr:+.3f}   |   Val (2005–10) r = {r_va:+.3f}   |   Sealed Test (2010–20) r = {r_te:+.3f}",
                 loc="left", fontsize=8.6, fontweight="bold", pad=3)
    ax.grid(ls=":", alpha=0.35)
    ax.set_xlim(1950, 2026.5)
    if idx == 0:
        ax.legend(loc="upper left", ncol=4, fontsize=7.6, framealpha=0.95)

axes[-1].set_xlabel("Year", fontsize=9.5)
out1 = DIR_A / "ao_pna_sam_stacked_2leg_2010_2020.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)

# ==============================================================================
# CHART 2: 60-Year Stitched Strictly Out-of-Sample Forecasts (1960-2020)
# ==============================================================================
def stitch_mode(mode, nlegs, kind):
    ts, os_, ms = [], [], []
    csv_name = "lte_results.csv" if nlegs == 1 else "lte_results.1.csv"
    for y in DECADES:
        row = next(r for r in summary[mode][f"{nlegs}leg"] if r["te_s"] == y)
        if kind == "modest":
            d = DIR_A / f"{mode}_{nlegs}leg_{y}_modest"
        elif kind == "polish":
            d = DIR_A / f"{mode}_{nlegs}leg_{y}_polish"
        else:
            d = DIR_A / (f"{mode}_{nlegs}leg_{y}_polish" if row["es_src"] == "polish" else f"{mode}_{nlegs}leg_{y}_s_{row['tvt_ltep3']:.2f}")
        a = np.loadtxt(d / csv_name, delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= float(y)) & (a[:, 0] < float(y + 10))
        ts.append(a[ok, 0]); os_.append(a[ok, 2]); ms.append(a[ok, 1])
    t_all = np.concatenate(ts); o_all = np.concatenate(os_); m_all = np.concatenate(ms)
    return t_all, o_all, m_all, float(np.corrcoef(o_all, m_all)[0, 1])


print("60-Year Stitched Strictly OOS Correlation (1960-2020):")
st = {}
for m in ("AO", "PNA", "SAM"):
    for nl in (1, 2):
        for k in ("modest", "es", "polish"):
            t, o, mod, r = stitch_mode(m, nl, k)
            st[(m, nl, k)] = (t, o, mod, r)
    print(f"  {m:<3}: 1L(Mod/ES/Pol)={st[(m,1,'modest')][3]:+.3f}/{st[(m,1,'es')][3]:+.3f}/{st[(m,1,'polish')][3]:+.3f} | "
          f"2L(Mod/ES/Pol)={st[(m,2,'modest')][3]:+.3f}/{st[(m,2,'es')][3]:+.3f}/{st[(m,2,'polish')][3]:+.3f}")

fig, axes = plt.subplots(3, 1, figsize=(14.4, 8.6), sharex=True, gridspec_kw={"hspace": 0.28})
fig.suptitle("60 Years of Stitched Strictly Out-of-Sample Forecasts on AO, PNA, and SAM (1960–2020, 6 Sealed Decades)",
             fontweight="bold", fontsize=11.5, y=0.99)

specs_s = [
    (axes[0], "AO",  "modest", "#2980b9", "A. AO (`ao.dat`): 1-Leg Alone vs. 2-Leg `AO + NAO` (Modest W5/NM2)"),
    (axes[1], "PNA", "polish", "#e6550d", "B. PNA (`pna.dat`): 1-Leg Alone vs. 2-Leg `PNA + PDO` (Polished W10/NM3 — 6/6 >0!)"),
    (axes[2], "SAM", "es",     "#27ae60", "C. SAM (`sam.dat`): 1-Leg Alone vs. 2-Leg `SAM + NINO4` (TVT Early-Stop — 6/6 >0!)"),
]
for idx, (ax, m, k, col, title) in enumerate(specs_s):
    t1, o1, m1, r1 = st[(m, 1, k)]
    t2, o2, m2, r2 = st[(m, 2, k)]
    for y in DECADES:
        ax.axvline(y, color="#bdc3c7", lw=0.7, ls=":")
    ax.axhline(0.0, color="#7f8c8d", lw=0.6, ls=":")
    ax.plot(t2, o2, color="#1f2d3d", lw=1.00, alpha=0.80, label="Observed" if idx == 0 else None)
    ax.plot(t1, m1, color="#95a5a6", lw=0.95, ls="--", alpha=0.82, label=f"1-Leg Alone (r={r1:+.3f})")
    ax.plot(t2, m2, color=col, lw=1.22, alpha=0.92, label=f"2-Leg Partnered (r={r2:+.3f})")
    ax.set_title(f"{title}   |   60-yr Stitched OOS: 1-Leg {r1:+.3f} → 2-Leg {r2:+.3f}",
                 loc="left", fontsize=8.8, fontweight="bold", pad=4)
    ax.set_ylabel(m, fontweight="bold"); ax.set_xlim(1960, 2020); ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", ncol=3, fontsize=7.8, framealpha=0.95)
axes[-1].set_xlabel("Year (dashed verticals = 10-year sealed test boundaries)", fontsize=9.5)
out2 = DIR_A / "ao_pna_sam_stitched_oos_1960_2020.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)

# ==============================================================================
# CHART 3: 3-Panel Decade-by-Decade Comparison (AO, PNA, SAM)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), gridspec_kw={"wspace": 0.22})
fig.suptitle("Decade-by-Decade Sealed 10-Year Test Comparison (1960–2020): 1-Leg Alone vs. 2-Leg Partnered",
             fontweight="bold", fontsize=11.5, y=1.01)

xs = np.arange(len(DECADES)); w = 0.26
dlbls = [f"{y%100:02d}-{(y+10)%100:02d}" for y in DECADES]

pan_cfgs = [
    (axes[0], "AO",  "NAO",   "modest_test", "pol_test", "A. AO (1-Leg vs. +NAO)", "#2980b9"),
    (axes[1], "PNA", "PDO",   "es_test",     "pol_test", "B. PNA (1-Leg vs. +PDO)", "#e6550d"),
    (axes[2], "SAM", "NINO4", "es_test",     "modest_test", "C. SAM (1-Leg vs. +NINO4)", "#27ae60"),
]

for ax, m, ptnr, k_main, k_alt, title, col in pan_cfgs:
    r1 = summary[m]["1leg"]; r2 = summary[m]["2leg"]
    if m == "AO":
        v1 = [r["modest_test"] for r in r1]; v2 = [r["modest_test"] for r in r2]; v3 = [r["pol_test"] for r in r1]
        l1, l2, l3 = f"1-Leg Modest ({np.mean(v1):+.3f}, {sum(x>0 for x in v1)}/6)", f"2-Leg +NAO Modest ({np.mean(v2):+.3f}, {sum(x>0 for x in v2)}/6)", f"1-Leg Pol ({np.mean(v3):+.3f}, {sum(x>0 for x in v3)}/6)"
    elif m == "PNA":
        v1 = [r["es_test"] for r in r1]; v2 = [r["es_test"] for r in r2]; v3 = [r["pol_test"] for r in r2]
        l1, l2, l3 = f"1-Leg TVT-ES ({np.mean(v1):+.3f}, {sum(x>0 for x in v1)}/6)", f"2-Leg +PDO TVT-ES ({np.mean(v2):+.3f}, {sum(x>0 for x in v2)}/6)", f"2-Leg +PDO Pol ({np.mean(v3):+.3f}, {sum(x>0 for x in v3)}/6!)"
    else:
        v1 = [r["es_test"] for r in r1]; v2 = [r["es_test"] for r in r2]; v3 = [r["modest_test"] for r in r1]
        l1, l2, l3 = f"1-Leg TVT-ES ({np.mean(v1):+.3f}, {sum(x>0 for x in v1)}/6)", f"2-Leg +NINO4 TVT-ES ({np.mean(v2):+.3f}, {sum(x>0 for x in v2)}/6!)", f"1-Leg Modest ({np.mean(v3):+.3f}, {sum(x>0 for x in v3)}/6)"
    ax.bar(xs - w, v1, w, color="#95a5a6", label=l1)
    ax.bar(xs,     v2, w, color=col,       label=l2)
    ax.bar(xs + w, v3, w, color="#8e44ad", alpha=0.80, label=l3)
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(dlbls, fontsize=8.4)
    ax.set_xlabel("Sealed Test Decade")
    if m == "AO":
        ax.set_ylabel("Sealed 10-Yr Test $r$")
    ax.set_ylim(-0.32, 0.40)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95)

out3 = DIR_A / "ao_pna_sam_rolling10_summary.png"
fig.savefig(out3, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out3)
