#!/usr/bin/env python3
"""Compare 100% Cold-Seeded Tier 1 Replication vs Warm-Seeded Benchmarks across all 14 decades
(NAO6, PAC5+IODE, BAL4) and generate a 2x2 publication-grade summary figure.
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cold_t1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
COLD_DIR = ROOT / "cold_seed_tier1"
WARM_DIR = ROOT / "det_bridge_multi"

cold = json.loads((COLD_DIR / "cold_seed_tier1.json").read_text())["summary"]
warm_nao = json.loads((WARM_DIR / "nao_nleg_rolling10_tvt/nao_nleg_rolling10_tvt.json").read_text())["NAO6"]
warm_pac = json.loads((WARM_DIR / "pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json").read_text())["PAC5_IODE"]
warm_bal = json.loads((WARM_DIR / "baltic_nleg_rolling10_tvt/baltic_nleg_rolling10_tvt.json").read_text())["BAL4"]

# Compute stitched 1890-2020 strictly OOS r for each family's best fixed cold sheet
def stitched_oos(fam, sheet_name, leg=1):
    ts_all, m_all, o_all = [], [], []
    for y in range(1890, 2020, 10):
        d = COLD_DIR / f"cold_{fam}_{y}_{sheet_name}"
        a = np.loadtxt(d / f"lte_results.{leg}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= y) & (a[:, 0] < y + 10)
        ts_all.append(a[ok, 0]); m_all.append(a[ok, 1]); o_all.append(a[ok, 2])
    m = np.concatenate(m_all); o = np.concatenate(o_all)
    return float(np.corrcoef(o, m)[0, 1])

# Print PAC5_IODE per-leg cold L2_020 breakdown
print("=== PAC5_IODE Cold-Seed (L2_020) Per-Leg 14-Decade Mean TE10 ===")
pac_names = ["NINO4", "NINO34", "NINO3", "NINO12", "PDO", "IODE"]
for i, nm in enumerate(pac_names):
    vals = [r["sheets"]["L2_020"]["per_leg_te10"][i] for r in cold["PAC5_IODE"]]
    st = stitched_oos("PAC5_IODE", "L2_020", i + 1)
    print(f"  {nm:<8}: Mean TE10 = {np.mean(vals):+.4f} ({sum(v>0 for v in vals):2d}/14 >0) | Stitched 1890-2020 OOS = {st:+.4f}")

st_nao = stitched_oos("NAO6", "L1_005", 1)
st_bal = stitched_oos("BAL4", "L3_030", 1)
print(f"\nStitched 1890-2020 Strictly OOS (Cold Fixed Sheet):")
print(f"  NAO6 (L1_005, Leg 1 NAO):      {st_nao:+.4f}")
print(f"  PAC5+IODE (L2_020, Leg 1 N4):  {stitched_oos('PAC5_IODE', 'L2_020', 1):+.4f}")
print(f"  BAL4 (L3_030, Leg 1 Baltic):   {st_bal:+.4f}")

# Build 2x2 plot: Top-Left summary bar comparison, other 3 panels decade-by-decade Cold vs Warm for NAO6, PAC5+IODE, BAL4
plt.rcParams.update({"font.size": 8.8, "figure.dpi": 170})
fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), gridspec_kw={"hspace": 0.36, "wspace": 0.22})
fig.suptitle(
    "100% Cold-Seeded Tier 1 Replication (`cold_dlod_z52.p`, Zero Climate Leakage, dLOD = +0.976–0.980) vs. Warm-Seed Benchmarks",
    fontweight="bold", fontsize=11.4, y=0.985,
)

# Panel A: Summary Comparison (Warm Modest vs Cold Best Fixed Sheet vs Cold TVT vs Cold EX20)
ax = axes[0, 0]
fams = ["NAO6\n(Leg 1 NAO)", "PAC5+IODE\n(6-Leg Mean)", "BAL4\n(Leg 1 Baltic)"]
def pac_warm_te(r):
    m = r["modest"]
    if "mean_test" in m:
        return m["mean_test"]
    return float(np.mean([v["test"] for v in m.values() if isinstance(v, dict) and "test" in v]))

warm_te = [
    np.mean([r["modest_test"] for r in warm_nao]),
    np.mean([pac_warm_te(r) for r in warm_pac]),
    np.mean([r["modest_test"] for r in warm_bal]),
]
cold_best_te = [
    np.mean([r["sheets"]["L1_005"]["te10"] for r in cold["NAO6"]]),
    np.mean([r["sheets"]["L2_020"]["te10"] for r in cold["PAC5_IODE"]]),
    np.mean([r["sheets"]["L3_030"]["te10"] for r in cold["BAL4"]]),
]
cold_best_ex = [
    np.mean([r["sheets"]["L1_005"]["ex20"] for r in cold["NAO6"]]),
    np.mean([r["sheets"]["L2_020"]["ex20"] for r in cold["PAC5_IODE"]]),
    np.mean([r["sheets"]["L3_030"]["ex20"] for r in cold["BAL4"]]),
]
cold_tvt_te = [
    np.mean([r["tvt"]["te10"] for r in cold["NAO6"]]),
    np.mean([r["tvt"]["te10"] for r in cold["PAC5_IODE"]]),
    np.mean([r["tvt"]["te10"] for r in cold["BAL4"]]),
]
xs = np.arange(3); w = 0.20
ax.bar(xs - 1.5*w, warm_te,      w, color="#95a5a6", label="Warm-Seed Modest TE10")
ax.bar(xs - 0.5*w, cold_best_te, w, color="#2980b9", label="Cold-Seed Best Fixed TE10")
ax.bar(xs + 0.5*w, cold_best_ex, w, color="#27ae60", label="Cold-Seed Best Fixed EX20")
ax.bar(xs + 1.5*w, cold_tvt_te,  w, color="#e67e22", label="Cold-Seed TVT Val-Sel TE10")
for i in range(3):
    ax.text(xs[i] - 0.5*w, cold_best_te[i] + 0.008, f"{cold_best_te[i]:+.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#1a5276")
    ax.text(xs[i] - 1.5*w, warm_te[i] + 0.008, f"{warm_te[i]:+.3f}", ha="center", fontsize=7.6, color="#555555")
ax.axhline(0.0, color="#222222", lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels(fams, fontweight="bold")
ax.set_ylabel("14-Decade Mean OOS Correlation $r$")
ax.set_title("A. Warm-Seed vs. 100% Cold-Seed Summary (1880–2020)", fontweight="bold")
ax.set_ylim(-0.02, 0.44)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

# Panels B, C, D: Per-decade Cold vs Warm for NAO6, PAC5+IODE, BAL4
decs = [r["decade"] for r in cold["NAO6"]]
xd = np.arange(len(decs)); wd = 0.36
panels = [
    (axes[0, 1], "B. `NAO6` (Leg 1 `nao.dat`) — Warm vs. Cold `L1_005`",
     [r["modest_test"] for r in warm_nao],
     [r["sheets"]["L1_005"]["te10"] for r in cold["NAO6"]],
     f"Warm Modest ({warm_te[0]:+.3f}, {sum(r['modest_test']>0 for r in warm_nao)}/14)", "Cold L1_005 (+0.091, 9/14)"),
    (axes[1, 0], "C. `PAC5+IODE` (6-Leg Mean) — Warm vs. Cold `L2_020`",
     [pac_warm_te(r) for r in warm_pac],
     [r["sheets"]["L2_020"]["te10"] for r in cold["PAC5_IODE"]],
     f"Warm Modest ({warm_te[1]:+.3f}, {sum(pac_warm_te(r)>0 for r in warm_pac)}/14)", "Cold L2_020 (+0.167, 12/14)"),
    (axes[1, 1], "D. `BAL4` (Leg 1 `baltic_3pt_na`) — Warm vs. Cold `L3_030`",
     [r["modest_test"] for r in warm_bal],
     [r["sheets"]["L3_030"]["te10"] for r in cold["BAL4"]],
     "Warm Modest (+0.221, 12/14)", "Cold L3_030 (+0.047, 9/14)"),
]
for ax, title, wv, cv, wlbl, clbl in panels:
    ax.bar(xd - wd/2, wv, wd, color="#bdc3c7", label=wlbl)
    ax.bar(xd + wd/2, cv, wd, color="#2980b9", label=clbl)
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xd); ax.set_xticklabels(decs, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Sealed 10-Yr Test $r$")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(-0.45, 0.78)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

out_png = COLD_DIR / "cold_seed_tier1_comparison.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)
