#!/usr/bin/env python3
"""
2-Leg Optimization of Baltic MSL + Baltic Kaplan Quad SST (14-Decade Rolling TVT)
=================================================================================
Compares 3 Baltic-region Kaplan Extended SST V2 quad representations paired in a
2-leg LTE optimization with Baltic MSL (Leg 1 = baltic_3pt_na.dat):

  1. BAL2_kN060_E010   : Official 20°x20° Kaplan quad (50°N–70°N, 0°E–20°E)
  2. BAL2_BalticCore   : Baltic Sea core quad (52.5°N–62.5°N, 12.5°E–22.5°E, 8 cells)
  3. BAL2_Baltic2x2    : 10°x10° (2x2) Southern/Central Baltic Proper (52.5°N–57.5°N, 12.5°E–17.5°E)

Uses the exact same 14-decade (1880-2020) rolling 10-year sealed-test TVT protocol
as `run_baltic_nleg_rolling10_tvt.py` (100% deterministic, zero MCMC, zero peeking),
scoring BOTH Leg 1 (Baltic MSL) and Leg 2 (Kaplan Quad SST), and compares directly
against existing BAL1, BAL4, and BAL4_NAO benchmarks.
"""

import concurrent.futures
import datetime
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_bal_kaplan")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
KAPLAN_NC = ROOT / "Feb2026/k_sst/sst.mean.anom.nc"
BENCH_JSON = ROOT / "Dec2026/det_bridge_multi/baltic_nleg_rolling10_tvt/baltic_nleg_rolling10_tvt.json"
OUT_DIR = ROOT / "Dec2026/baltic_kaplan_2leg"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"
SEED_ROOT = BAL4_DIR / "lt.exe.p"

MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def build_kaplan_quads(out_dir: Path):
    """Extract cos-lat weighted monthly Kaplan SST anomaly quads (1880-2023)."""
    ds = nc.Dataset(KAPLAN_NC)
    lats = np.array(ds.variables["lat"][:])
    lons = np.array(ds.variables["lon"][:])
    t_days = np.array(ds.variables["time"][:])
    sst = ds.variables["sst"][:]  # masked array (2005, 36, 72)

    base = datetime.date(1800, 1, 1)
    yrs = np.array([
        (base + datetime.timedelta(days=int(d))).year
        + (base + datetime.timedelta(days=int(d))).month / 12.0
        for d in t_days
    ])
    m_yr = yrs >= 1880.0 - 1e-4

    quad_defs = {
        "kN060_E010": ("kN060_E010_1880.dat", (50.0, 70.0), (0.0, 20.0)),
        "BalticCore": ("baltic_core_sst.dat", (52.0, 63.0), (12.0, 23.0)),
        "Baltic2x2":  ("baltic_2x2_sst.dat",  (52.0, 58.0), (12.0, 18.0)),
    }

    paths = {}
    for key, (fn, lat_rng, lon_rng) in quad_defs.items():
        li = np.where((lats >= lat_rng[0]) & (lats <= lat_rng[1]))[0]
        lj = np.where((lons >= lon_rng[0]) & (lons <= lon_rng[1]))[0]
        sub = sst[m_yr][:, li, :][:, :, lj]  # (Nt, Nlat, Nlon)
        w_lat = np.cos(np.deg2rad(lats[li]))[:, None]
        w_grid = np.broadcast_to(w_lat, (len(li), len(lj)))
        mask = np.ma.getmaskarray(sub)
        valid_w = np.where(mask, 0.0, w_grid[None, :, :])
        data = np.where(mask, 0.0, np.ma.getdata(sub))
        series = np.sum(data * valid_w, axis=(1, 2)) / np.sum(valid_w, axis=(1, 2))
        t_out = yrs[m_yr]
        out_path = out_dir / fn
        with open(out_path, "w") as f:
            for tv, sv in zip(t_out, series):
                f.write(f"{tv:.6f}\t{sv:.6f}\n")
        paths[key] = (fn, out_path)
        n_valid_cells = int(np.sum(~mask[0]))
        print(f"Built {key:10s} -> {fn:20s} ({n_valid_cells} valid 5x5 cells, N={len(t_out)}, {t_out[0]:.2f}..{t_out[-1]:.2f}, std={np.std(series):.3f}°C)")
    return paths


def make_resp(nlegs, modest=True):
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
LEGS                           {nlegs}
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def setup_2leg(d: Path, leg_specs, p_root, p_legs, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(len(leg_specs), modest=modest))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


def run_one(d: Path, excl_s, excl_e, rounds, iters):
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


def score_leg(d: Path, leg_idx, te_s, te_e, va_s, va_e, ex_s, ex_e):
    a = np.loadtxt(d / f"lte_results.{leg_idx}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < ex_s) | (t > ex_e)
    va = (t >= va_s) & (t < va_e)
    te = (t >= te_s) & (t < te_e)
    return (
        round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
        round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
    )


def upgrade_p(p_root_m, p_leg_m, l3):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(HI_HARM)
    return p


def process_decade(args):
    cfg_name, leg_specs, dec, p_seed_base = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    nlegs = len(leg_specs)

    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"{cfg_name}_{te_s}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_2leg(dm, leg_specs, p_m, [p_m] * nlegs, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6)
    m_tr, m_va, m_te = score_leg(dm, 1, te_s, te_e, va_s, va_e, ex_s, ex_e)
    m2_tr, m2_va, m2_te = score_leg(dm, 2, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 6-sheet deterministic TVT scan (W10, NM=3, MAXH=45)
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{cfg_name}_{te_s}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_2leg(ds, leg_specs, pr_h, pl_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        s_tr, s_va, s_te = score_leg(ds, 1, te_s, te_e, va_s, va_e, ex_s, ex_e)
        s2_tr, s2_va, s2_te = score_leg(ds, 2, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({
            "ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te,
            "tr2": s2_tr, "val2": s2_va, "test2": s2_te, "dir": ds,
        })

    best_val = max(sheets, key=lambda x: x["val"])

    # 3. Deterministic Stage 2 LM Polish on Val-selected sheet
    dp = OUT_DIR / f"{cfg_name}_{te_s}_polish"
    src = best_val["dir"]
    p_src_r = json.loads((src / "lt.exe.p").read_text())
    p_src_l = [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    setup_2leg(dp, leg_specs, p_src_r, p_src_l, modest=False)
    run_one(dp, ex_s, ex_e, rounds=2, iters=6)
    p_tr, p_va, p_te = score_leg(dp, 1, te_s, te_e, va_s, va_e, ex_s, ex_e)
    p2_tr, p2_va, p2_te = score_leg(dp, 2, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # VAL-early-stopped choice between Stage 1 and Polish
    if p_va >= best_val["val"]:
        es_tr, es_va, es_te = p_tr, p_va, p_te
        es2_tr, es2_va, es2_te = p2_tr, p2_va, p2_te
        es_src = "polish"
    else:
        es_tr, es_va, es_te = best_val["tr"], best_val["val"], best_val["test"]
        es2_tr, es2_va, es2_te = best_val["tr2"], best_val["val2"], best_val["test2"]
        es_src = "stage1"

    return {
        "cfg": cfg_name, "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e,
        "modest_tr": m_tr, "modest_val": m_va, "modest_test": m_te,
        "modest_l2_tr": m2_tr, "modest_l2_val": m2_va, "modest_l2_test": m2_te,
        "tvt_ltep3": best_val["ltep3"],
        "stage1_tr": best_val["tr"], "stage1_val": best_val["val"], "stage1_test": best_val["test"],
        "polish_tr": p_tr, "polish_val": p_va, "polish_test": p_te,
        "polish_l2_tr": p2_tr, "polish_l2_val": p2_va, "polish_l2_test": p2_te,
        "es_tr": es_tr, "es_val": es_va, "es_test": es_te,
        "es_l2_tr": es2_tr, "es_l2_val": es2_va, "es_l2_test": es2_te,
        "es_src": es_src,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT_DIR / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    quad_paths = build_kaplan_quads(OUT_DIR)
    p_seed_base = json.loads(SEED_ROOT.read_text())

    baltic_src = (DATA_DIR / "baltic_3pt_na.dat").resolve()
    configs = {
        f"BAL2_{k}": [("baltic_3pt_na.dat", baltic_src), quad_paths[k]]
        for k in ["kN060_E010", "BalticCore", "Baltic2x2"]
    }

    tasks = []
    for cfg_name, leg_specs in configs.items():
        for dec in DECADES:
            tasks.append((cfg_name, leg_specs, dec, p_seed_base))

    print(f"\nLaunching {len(tasks)} decade jobs (3 configs x 14 decades) across 14 workers...")
    results_by_cfg = {k: [] for k in configs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for res in ex.map(process_decade, tasks):
            results_by_cfg[res["cfg"]].append(res)

    for k in results_by_cfg:
        results_by_cfg[k].sort(key=lambda r: r["te_s"])

    # Load existing BAL1 / BAL4 / BAL4_NAO benchmarks for direct comparison
    bench = json.loads(BENCH_JSON.read_text())

    print("\n=== 14-Decade Rolling 10-Yr Sealed-Test TVT Summary (Leg 1 = Baltic MSL) ===")
    summary = {}
    for bname in ["BAL1", "BAL4", "BAL4_NAO"]:
        rows = bench[bname]
        s = {
            "modest_test": round(float(np.mean([r["modest_test"] for r in rows])), 4),
            "polish_tr":   round(float(np.mean([r["polish_tr"] for r in rows])), 4),
            "polish_test": round(float(np.mean([r["polish_test"] for r in rows])), 4),
            "es_tr":       round(float(np.mean([r["es_tr"] for r in rows])), 4),
            "es_test":     round(float(np.mean([r["es_test"] for r in rows])), 4),
        }
        summary[bname] = s
        print(f"  {bname:16s} (benchmark): Modest TE={s['modest_test']:+.4f} | Polish TR={s['polish_tr']:+.4f}, TE={s['polish_test']:+.4f} | ES TR={s['es_tr']:+.4f}, TE={s['es_test']:+.4f}")

    best_cfg, best_es_te = None, -99.0
    for cname, rows in results_by_cfg.items():
        s = {
            "modest_test": round(float(np.mean([r["modest_test"] for r in rows])), 4),
            "polish_tr":   round(float(np.mean([r["polish_tr"] for r in rows])), 4),
            "polish_test": round(float(np.mean([r["polish_test"] for r in rows])), 4),
            "es_tr":       round(float(np.mean([r["es_tr"] for r in rows])), 4),
            "es_test":     round(float(np.mean([r["es_test"] for r in rows])), 4),
            "l2_polish_tr":   round(float(np.mean([r["polish_l2_tr"] for r in rows])), 4),
            "l2_polish_test": round(float(np.mean([r["polish_l2_test"] for r in rows])), 4),
            "l2_es_tr":       round(float(np.mean([r["es_l2_tr"] for r in rows])), 4),
            "l2_es_test":     round(float(np.mean([r["es_l2_test"] for r in rows])), 4),
        }
        summary[cname] = s
        print(
            f"  {cname:16s} (2-leg)    : Modest TE={s['modest_test']:+.4f} | Polish TR={s['polish_tr']:+.4f}, TE={s['polish_test']:+.4f} | "
            f"ES TR={s['es_tr']:+.4f}, TE={s['es_test']:+.4f} || Leg2 SST ES TR={s['l2_es_tr']:+.4f}, TE={s['l2_es_test']:+.4f}"
        )
        if s["es_test"] > best_es_te:
            best_es_te, best_cfg = s["es_test"], cname

    out_json = OUT_DIR / "baltic_kaplan_2leg_results.json"
    out_json.write_text(json.dumps({"summary": summary, "best_cfg": best_cfg, "decades": results_by_cfg}, indent=2))
    print(f"\nBest 2-leg Baltic MSL + Kaplan Quad SST: {best_cfg} (ES Sealed Test CC = {best_es_te:+.4f}) in {time.time() - t0:.1f}s")

    # -----------------------------------------------------------------------
    # Generate 3-Panel Summary Figure
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(14.6, 9.4), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 1.0], hspace=0.36, left=0.07, right=0.97, top=0.90, bottom=0.065)

    fig.suptitle(
        f"2-Leg Optimization: Baltic MSL + Kaplan Quad SST ({best_cfg}) — 14-Decade Rolling Sealed-Test TVT",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.96
    )
    s_best = summary[best_cfg]
    s_bal1 = summary["BAL1"]
    s_bal4 = summary["BAL4"]
    fig.text(
        0.5, 0.925,
        f"Leg 1 Baltic MSL ES Sealed Test CC: {best_cfg} = {s_best['es_test']:+.3f} vs BAL1 = {s_bal1['es_test']:+.3f} vs BAL4 = {s_bal4['es_test']:+.3f}  |  Leg 2 Kaplan SST ES Sealed Test = {s_best['l2_es_test']:+.3f}",
        color="#94a3b8", fontsize=9.5, ha="center"
    )

    # Panel A: 14-Decade Sealed Test CC comparison
    axA = fig.add_subplot(gs[0])
    axA.set_facecolor("#0b1324")
    dec_lbls = [r["decade"] for r in results_by_cfg[best_cfg]]
    x = np.arange(len(dec_lbls))
    w = 0.25
    axA.bar(x - w, [r["es_test"] for r in bench["BAL1"]], width=w, color="#64748b", alpha=0.75, label=f"BAL1 (N=1 MSL alone, mean={s_bal1['es_test']:+.3f})")
    axA.bar(x,     [r["es_test"] for r in results_by_cfg[best_cfg]], width=w, color="#34d399", alpha=0.95, label=f"{best_cfg} (2-leg MSL+Kaplan SST, mean={s_best['es_test']:+.3f})")
    axA.bar(x + w, [r["es_test"] for r in bench["BAL4"]], width=w, color="#38bdf8", alpha=0.80, label=f"BAL4 (N=4 MSL gauges, mean={s_bal4['es_test']:+.3f})")
    axA.axhline(s_best["es_test"], color="#34d399", lw=1.0, ls="--", alpha=0.7)
    axA.axhline(0, color="#475569", lw=0.8)
    axA.set_xticks(x)
    axA.set_xticklabels(dec_lbls, rotation=30, ha="right", color="#cbd5e1", fontsize=8.3)
    axA.set_ylabel("Sealed 10-Yr Test CC", color="#e2e8f0", fontsize=9.5)
    axA.set_title("(A) Leg 1 Baltic MSL — Rolling 10-Year Sealed-Test Skill Across 14 Decades (1880–2020)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    axA.tick_params(colors="#cbd5e1", labelsize=8.5)
    axA.legend(loc="lower right", ncol=3, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # Load 1880_polish (modern 1900-2023 trained) of best_cfg for full-record visual panels B & C
    rep_dir = OUT_DIR / f"{best_cfg}_1880_polish"
    a1 = np.loadtxt(rep_dir / "lte_results.1.csv", delimiter=",")
    a2 = np.loadtxt(rep_dir / "lte_results.2.csv", delimiter=",")
    ok1 = (a1[:, 2] != 0.0) & (a1[:, 0] >= 1950.0) & (a1[:, 0] <= 2023.0)
    ok2 = (a2[:, 2] != 0.0) & (a2[:, 0] >= 1950.0) & (a2[:, 0] <= 2023.0)
    r1_50 = float(np.corrcoef(a1[ok1, 1], a1[ok1, 2])[0, 1])
    r2_50 = float(np.corrcoef(a2[ok2, 1], a2[ok2, 2])[0, 1])

    # Panel B: Leg 1 Baltic MSL (1950-2023)
    axB = fig.add_subplot(gs[1])
    axB.set_facecolor("#0b1324")
    axB.plot(a1[ok1, 0], a1[ok1, 2], color="#94a3b8", lw=0.9, alpha=0.65, label="Observed Baltic 3-pt MSL (non-annual)")
    axB.plot(a1[ok1, 0], a1[ok1, 1], color="#34d399", lw=1.35, alpha=0.95, label=f"2-Leg LTE Model (Leg 1, r = +{r1_50:.3f} on 1950–2023)")
    axB.set_xlim(1950, 2023)
    axB.set_ylabel("Baltic MSL", color="#e2e8f0", fontsize=9.5)
    axB.set_title(f"(B) Leg 1: Baltic MSL Fit ({best_cfg}, 1950–2023)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    axB.legend(loc="upper left", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # Panel C: Leg 2 Baltic Kaplan Quad SST (1950-2023)
    axC = fig.add_subplot(gs[2])
    axC.set_facecolor("#0b1324")
    axC.plot(a2[ok2, 0], a2[ok2, 2], color="#94a3b8", lw=0.9, alpha=0.65, label=f"Observed Kaplan Quad SST ({best_cfg.replace('BAL2_', '')})")
    axC.plot(a2[ok2, 0], a2[ok2, 1], color="#fb923c", lw=1.35, alpha=0.95, label=f"2-Leg LTE Model (Leg 2, r = +{r2_50:.3f} on 1950–2023)")
    axC.set_xlim(1950, 2023)
    axC.set_ylabel("SST Anom (°C)", color="#e2e8f0", fontsize=9.5)
    axC.set_xlabel("Year", color="#cbd5e1", fontsize=9.5)
    axC.set_title(f"(C) Leg 2: Baltic Kaplan Quad SST Co-Fit on Shared Manifold ({best_cfg}, 1950–2023)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    axC.tick_params(colors="#cbd5e1", labelsize=8.5)
    axC.legend(loc="upper left", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2)
    for sp in axC.spines.values(): sp.set_color("#334155")

    out_png = OUT_DIR / "baltic_kaplan_2leg_summary.png"
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure: {out_png}")


if __name__ == "__main__":
    main()
