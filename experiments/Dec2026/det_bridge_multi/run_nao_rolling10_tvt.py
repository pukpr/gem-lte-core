#!/usr/bin/env python3
"""Rolling 10-Year Sealed-Test TVT Audit for NAO (1880-2020, 14 non-overlapping decades):
For each decade Test = [T_s, T_s+10]:
  - Excludes a 20-year contiguous block (Test 10y + adjacent Val 10y) from training!
    (For 1880..2000: Excl=[T_s, T_s+20], Test=[T_s, T_s+10], Val=[T_s+10, T_s+20];
     For 2010-2020:  Excl=[2000, 2020],  Val=[2000, 2010],   Test=[2010, 2020].)
  - Fits Modest (W5, NM=2, MAXH=30) strictly on Train (~123y).
  - Scans 10 positive ltep3 sheets in [0.02..0.20] (W10, NM=3, MAXH=45), selects winning sheet
    STRICTLY by Val CC (zero peeking at Sealed Test!), and evaluates Sealed Test CC.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nao_r10")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_NAO = (ROOT / "Dec2026/data/nao.dat").resolve()
OUT_DIR = ROOT / "Dec2026/det_bridge_multi/nao_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
SEED_ROOT = ROOT / "Dec2026/baltic_070_poly_mathieu/lt.exe.p"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_seed_base = json.loads(SEED_ROOT.read_text())
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [round(x, 2) for x in np.arange(0.02, 0.201, 0.02)]  # 10 sheets

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def make_resp(modest=True):
    maxh = 30 if modest else 45
    nh = '"1 1 1 1 1"' if modest else '"1 1 1 1 1 1 1 1 1 1"'
    nm = 2 if modest else 3
    return f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {maxh}
NH                             {nh}
NM                             {nm}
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
CLIMATE_INDEX                  nao.dat
"""


def run_one(d, excl_s, excl_e, rounds, iters):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def score_nao(d, te_s, te_e, va_s, va_e, ex_s, ex_e):
    a = np.loadtxt(d / "lte_results.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2024.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < ex_s) | (t > ex_e)
    va = (t >= va_s) & (t < va_e)
    te = (t >= te_s) & (t < te_e)
    return (
        round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
        round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
    )


def setup_1leg(d, p_obj, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    shutil.copy2(DATA_NAO, d / "nao.dat")
    (d / "lt.exe.resp").write_text(make_resp(modest=modest))
    (d / "lt.exe.p").write_text(json.dumps(p_obj, indent=2) + "\n")


def process_decade(dec):
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    lbl = f"{te_s}-{te_e}"
    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"d_{te_s}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_1leg(dm, p_m, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6)
    m_tr, m_va, m_te = score_nao(dm, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 10-sheet TVT scan (W10, NM=3, MAXH=45) starting blind from Modest fit
    p_m_fit = json.loads((dm / "lt.exe.p").read_text())
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"d_{te_s}_s_{l3:.2f}"
        p_h = json.loads(json.dumps(p_m_fit))
        p_h["ltep"] = [float(p_m_fit["ltep"][0]), float(p_m_fit["ltep"][1]), float(l3)]
        p_h["harm"] = list(HI_HARM)
        setup_1leg(ds, p_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        s_tr, s_va, s_te = score_nao(ds, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({"ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te})

    # Select strictly by Val CC (zero peeking at Sealed Test!)
    best_val = max(sheets, key=lambda x: x["val"])
    best_tr  = max(sheets, key=lambda x: x["tr"])
    oracle_te = max(sheets, key=lambda x: x["test"])
    return {
        "decade": lbl, "te_s": te_s, "te_e": te_e, "va_s": va_s, "va_e": va_e,
        "modest_tr": m_tr, "modest_val": m_va, "modest_test": m_te,
        "tvt_ltep3": best_val["ltep3"], "tvt_tr": best_val["tr"],
        "tvt_val": best_val["val"], "tvt_test": best_val["test"],
        "trsel_test": best_tr["test"], "oracle_test": oracle_te["test"],
        "mean_sheet_test": round(float(np.mean([x["test"] for x in sheets])), 4),
    }


t_start = time.time()
print("=== ROLLING 10-YEAR SEALED-TEST TVT AUDIT FOR NAO (1880-2020, 14 DECADES, 8 PARALLEL WORKERS) ===", flush=True)
rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(process_decade, DECADES):
        rows.append(r)
rows.sort(key=lambda r: r["te_s"])
dt = time.time() - t_start

print(f"\nFinished all 14 decades in {dt:.1f}s!\n")
print(f"{'Test Decade':<11} | {'Val Window':<10} | {'Modest Test':>11} | {'TVT Test':>8} | {'TVT Val':>7} | {'ltep3':>5} | {'Sheet Mean':>10} | {'Status'}")
print("-" * 88)
for r in rows:
    st = "POOR" if (r["modest_test"] < 0.05 and r["tvt_test"] < 0.05) else ("STRONG" if max(r["modest_test"], r["tvt_test"]) >= 0.25 else "MIXED")
    print(f"{r['decade']:<11} | {r['va_s']}-{r['va_e']:<5} | {r['modest_test']:+11.4f} | {r['tvt_test']:+8.4f} | {r['tvt_val']:+7.4f} | {r['tvt_ltep3']:5.2f} | {r['mean_sheet_test']:+10.4f} | {st}")

m_mean = float(np.mean([r["modest_test"] for r in rows]))
t_mean = float(np.mean([r["tvt_test"]    for r in rows]))
s_mean = float(np.mean([r["mean_sheet_test"] for r in rows]))
m_pos  = sum(1 for r in rows if r["modest_test"] > 0.0)
t_pos  = sum(1 for r in rows if r["tvt_test"] > 0.0)
print("-" * 88)
print(f"MEAN ACROSS 14 DECADES: Modest Test={m_mean:+.4f} ({m_pos}/14 >0) | TVT Test={t_mean:+.4f} ({t_pos}/14 >0) | 10-Sheet Ensemble={s_mean:+.4f}")

# 2-Panel Publication Figure
nao_raw = np.loadtxt(DATA_NAO)
t_n, v_n = nao_raw[:, 0], nao_raw[:, 1]
# 24-month rolling mean of NAO to show multidecadal regime shifts
k24 = np.ones(24) / 24.0
v_sm = np.convolve(v_n, k24, mode="same")

plt.rcParams.update({"font.size": 9.2, "figure.dpi": 170})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 7.6), gridspec_kw={"height_ratios": [1.35, 0.9], "hspace": 0.30})

xs = np.arange(len(rows))
w = 0.27
ax1.bar(xs - w, [r["modest_test"] for r in rows], w, color="#3498db", label=f"Modest (W5/NM2) Sealed Test (Mean={m_mean:+.3f}, {m_pos}/14 >0)")
ax1.bar(xs,     [r["tvt_test"]    for r in rows], w, color="#e6550d", label=f"TVT-Selected (W10/NM3) Sealed Test (Mean={t_mean:+.3f}, {t_pos}/14 >0)")
ax1.bar(xs + w, [r["mean_sheet_test"] for r in rows], w, color="#2ecc71", alpha=0.85, label=f"10-Sheet Ensemble Mean (Mean={s_mean:+.3f})")

for i, r in enumerate(rows):
    if r["modest_test"] < 0.05 and r["tvt_test"] < 0.05:
        ax1.axvspan(i - 0.46, i + 0.46, color="#e74c3c", alpha=0.12, zorder=0)
        ax1.text(i, -0.44, "POOR", ha="center", va="top", fontsize=7.2, color="#c0392b", fontweight="bold")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs)
ax1.set_xticklabels([r["decade"] for r in rows], rotation=30, ha="right", fontsize=8.4)
ax1.set_ylabel("Sealed 10-Yr Test Correlation $r$")
ax1.set_ylim(-0.52, 0.65)
ax1.set_title("A. Rolling 10-Year Sealed-Test TVT Audit for NAO (1880–2020, 14 Decades — Shaded = Poor Windows)", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper right", fontsize=8.1, framealpha=0.95)

# Panel B: NAO Time Series (24-mo smoothed) with Poor Decades Shaded
ax2.plot(t_n, v_sm, color="#1f2d3d", lw=1.4, label="NAO (24-month rolling mean)")
ax2.axhline(np.mean(v_n), color="#7f8c8d", ls=":", lw=1.0)
for r in rows:
    if r["modest_test"] < 0.05 and r["tvt_test"] < 0.05:
        ax2.axvspan(r["te_s"], r["te_e"], color="#e74c3c", alpha=0.18)
ax2.set_xlim(1880, 2023)
ax2.set_xlabel("Year")
ax2.set_ylabel("NAO Index (24-mo mean)")
ax2.set_title("B. NAO Index Regimes vs. Poor Sealed-Test Decades (Red Shading)", fontweight="bold")
ax2.grid(ls=":", alpha=0.4)
ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

out_png = OUT_DIR / "nao_rolling10_tvt.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)

out_json = OUT_DIR / "nao_rolling10_tvt.json"
out_json.write_text(json.dumps({
    "wall_time_s": round(dt, 1),
    "summary": {"modest_mean": round(m_mean, 4), "tvt_mean": round(t_mean, 4),
                "ensemble_mean": round(s_mean, 4), "modest_pos": m_pos, "tvt_pos": t_pos},
    "decades": rows,
}, indent=2) + "\n")
print("Saved:", out_json)
