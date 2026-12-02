#!/usr/bin/env python3
"""100% Deterministic (Zero-RNG, Zero-MCMC) Bridge from Modest (W5, NM=2, MAXH=30)
to High-Winding (W10, NM=3, MAXH=45) on baltic_3pt_na.dat (leak-free 1960-1970 HO):
  Stage 1: Blind 1D deterministic scan of ltep[2] in [-0.32, +0.32] (step 0.02, parallelized across 8 cores)
           using ONLY deterministic harmonic screening (REFINE_HARM_SCREEN=TRUE, REFINE_ITERS=1) + closed-form OLS.
           Starts STRICTLY from Modest (W5, NM=2) parameters + uniform harm=[4,8,12,...,40] (ZERO peeking at High-W!).
  Stage 2: Deterministic Levenberg-Marquardt polish (REFINE_ROUNDS=3, REFINE_ITERS=8, TIMEOUT=0)
           from the #1 winning sheet (selected strictly by training CC).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_dbridge")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL_SRC = ROOT / "Dec2026/baltic_gauges4"
STO_DIR = ROOT / "Dec2026/stockholm_raw"
MODEST_DIR = STO_DIR / "guided_2leg/ho_60_70"
WORK = STO_DIR / "det_bridge"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BALTIC_NA = ROOT / "Dec2026/data/baltic_3pt_na.dat"

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
(WORK / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

# Load STRICTLY the Modest (W5, NM=2, MAXH=30) root & leg1 params!
p_mod_root = json.loads((MODEST_DIR / "lt.exe.p").read_text())
p_mod_1    = json.loads((MODEST_DIR / "lt.exe.p.1").read_text())

RESP_1LEG_W10 = """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1 1 1 1 1 1 1 1 1 1"
NM                             3
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           1
LEG_WINDINGS                   FALSE
TIDES                          POLY
POLY_TIER                      Z52
CLIMATE_INDEX                  baltic_3pt_na.dat
"""

UNIFORM_HARM = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]


def make_seed_p(ltep2_val):
    p = json.loads(json.dumps(p_mod_root))
    # Copy leg-1 modest scalars into root (1-leg run)
    for k, v in p_mod_1.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_mod_1["ltep"][0]), float(p_mod_1["ltep"][1]), float(ltep2_val)]
    p["harm"] = list(UNIFORM_HARM)
    return p


def eval_sheet(ltep2_val):
    tag = f"s_{ltep2_val:+.3f}".replace("+", "p").replace("-", "m")
    d = WORK / tag
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_SRC / "dlod_ref.dat", d / "dlod_ref.dat")
    shutil.copy2(BALTIC_NA.resolve(), d / "baltic_3pt_na.dat")
    (d / "lt.exe.resp").write_text(RESP_1LEG_W10)
    (d / "lt.exe.p").write_text(json.dumps(make_seed_p(ltep2_val), indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "1", "REFINE_ITERS": "2",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    a = np.loadtxt(d / "lte_results.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 1960.0) | (t > 1970.0)
    ho = (t >= 1960.0) & (t <= 1970.0)
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    p_out = json.loads((d / "lt.exe.p").read_text())
    return {
        "ltep2_init": round(float(ltep2_val), 3),
        "ltep2_out":  round(float(p_out["ltep"][2]), 4),
        "tr":   round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        "ho":   round(float(np.corrcoef(o[ho], m[ho])[0, 1]), 4),
        "dlod": round(float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1]), 4),
        "tag":  tag,
    }


t_start = time.time()
GRID = [round(x, 3) for x in np.arange(-0.32, 0.321, 0.02) if abs(x) >= 0.015]
print(f"=== STAGE 1: DETERMINISTIC 1D ltep[2] SHEET SCAN ({len(GRID)} sheets, 8 parallel workers, BLIND from Modest W5/NM2) ===", flush=True)
rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(eval_sheet, GRID):
        rows.append(r)
rows.sort(key=lambda r: r["ltep2_init"])
t_s1 = time.time() - t_start
print(f"  Stage 1 finished in {t_s1:.1f}s!", flush=True)
for r in rows:
    mark = " <<<" if r["tr"] == max(x["tr"] for x in rows) else ""
    print(f"  ltep2={r['ltep2_init']:+.2f} -> {r['ltep2_out']:+.4f} | TR={r['tr']:+.4f} | HO(60-70)={r['ho']:+.4f} | dLOD={r['dlod']:+.4f}{mark}")

# Pick top 2 distinct sheets strictly by TR (zero peeking at HO!)
by_tr = sorted(rows, key=lambda r: r["tr"], reverse=True)
best = by_tr[0]
print(f"\n=== STAGE 2: DETERMINISTIC LM POLISH ON WINNING SHEET (ltep2_init={best['ltep2_init']:+.2f}, TR={best['tr']:+.4f}) ===", flush=True)
t_s2_start = time.time()
dp = WORK / "polish_best"
dp.mkdir(parents=True)
(dp / "lt.exe").symlink_to(ENSO_OPT)
shutil.copy2(BAL_SRC / "dlod_ref.dat", dp / "dlod_ref.dat")
shutil.copy2(BALTIC_NA.resolve(), dp / "baltic_3pt_na.dat")
(dp / "lt.exe.resp").write_text(RESP_1LEG_W10)
shutil.copy2(WORK / best["tag"] / "lt.exe.p", dp / "lt.exe.p")

env_p = os.environ.copy()
env_p.update({
    "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
    "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
    "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
    "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
    "NUMBER_OF_PROCESSORS": "8", "TIMEOUT": "0",
    "REFINE": "TRUE", "REFINE_ROUNDS": "4", "REFINE_ITERS": "10",
    "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
})
subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=dp, env=env_p,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
env_pe = env_p.copy()
env_pe["REFINE"] = "FALSE"
env_pe["TEST_ONLY"] = "TRUE"
subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=dp, env=env_pe,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
t_s2 = time.time() - t_s2_start
t_tot = time.time() - t_start

a = np.loadtxt(dp / "lte_results.csv", delimiter=",")
ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
tr = (t < 1960.0) | (t > 1970.0)
ho = (t >= 1960.0) & (t <= 1970.0)
dl = np.loadtxt(dp / "dlod_compare.csv", delimiter=",", skiprows=1)
dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
p_fin = json.loads((dp / "lt.exe.p").read_text())

fin = {
    "tr": round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
    "ho": round(float(np.corrcoef(o[ho], m[ho])[0, 1]), 4),
    "dlod": round(float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1]), 4),
    "ltep": [round(float(x), 4) for x in p_fin["ltep"]],
    "harm": [int(round(float(x))) for x in p_fin["harm"]],
    "annF": round(float(p_fin.get("annF", 1.0)), 6),
    "t_stage1_s": round(t_s1, 1),
    "t_stage2_s": round(t_s2, 1),
    "t_total_s":  round(t_tot, 1),
}
print(f"  Stage 2 finished in {t_s2:.1f}s | TOTAL WALL TIME = {t_tot:.1f}s (100% deterministic, 0 RNG)!", flush=True)
print(f"  FINAL BLIND BRIDGE: TR={fin['tr']:+.4f} | HO(60-70)={fin['ho']:+.4f} | dLOD={fin['dlod']:+.4f} | annF={fin['annF']}")
print(f"  ltep = {fin['ltep']}")
print(f"  harm = {sorted(fin['harm'])}")

# Also check 40/60 blend with Modest!
am = np.loadtxt(MODEST_DIR / "lte_results.1.csv", delimiter=",")
okm = (am[:, 2] != 0.0) & (am[:, 0] >= 1880.0) & (am[:, 0] <= 2025.0)
m_mod = am[okm, 1]
m_bld = 0.4 * m_mod + 0.6 * m
print(f"  40% Modest + 60% Deterministic-Bridge Blend: TR={np.corrcoef(o[tr],m_bld[tr])[0,1]:+.4f} | HO(60-70)={np.corrcoef(o[ho],m_bld[ho])[0,1]:+.4f}")

# Plot the 1D ltep[2] Phase-Sheet Landscape
plt.rcParams.update({"font.size": 9.3, "figure.dpi": 170})
fig, ax = plt.subplots(figsize=(11.5, 4.6))
xs = [r["ltep2_init"] for r in rows]
ax.plot(xs, [r["tr"] for r in rows], "o-", color="#1f77b4", lw=1.9, ms=4.5, label="Stage 1 Training CC (1-round screen, 0 RNG)")
ax.plot(xs, [r["ho"] for r in rows], "s--", color="#e6550d", lw=1.6, ms=4.0, label="Stage 1 Leak-Free 1960–70 HO CC")
ax.axhline(0.5303, color="#7f8c8d", ls=":", lw=1.3, label="Modest Seed (W5, NM=2) TR = +0.530")
ax.scatter([best["ltep2_init"]], [fin["tr"]], color="#27ae60", s=110, marker="*", zorder=8,
           label=f"Stage 2 Polished ({fin['t_total_s']:.0f}s total): TR={fin['tr']:+.3f}, HO={fin['ho']:+.3f}")
ax.axvline(best["ltep2_init"], color="#27ae60", ls="--", lw=1.0, alpha=0.7)
ax.axhline(0.0, color="#222222", lw=0.7)
ax.set_xlabel("Initial 3rd-Mode Winding Strength $\\mathrm{ltep}_3$ (Deterministic 1D Sheet Scan)")
ax.set_ylabel("Correlation $r$ on `baltic_3pt_na.dat`")
ax.set_title(f"100% Deterministic Modest $\\rightarrow$ High-Winding Bridge ({fin['t_total_s']:.0f}s wall time, Zero MCMC)", fontweight="bold")
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="lower right", fontsize=8.3, framealpha=0.94)

out_png = STO_DIR / "deterministic_winding_bridge.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)

(STO_DIR / "deterministic_winding_bridge.json").write_text(json.dumps({
    "scan": rows, "best_stage1": best, "final_polished": fin,
}, indent=2) + "\n")
