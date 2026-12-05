#!/usr/bin/env python3
"""
3-Leg North Atlantic Kaplan Tripole Quad Rolling 10-Yr Sealed TVT (#1 & #2)
===========================================================================
Replaces the latitude-smeared AMO (0°N–70°N) index with three latitude-resolved
North Atlantic Kaplan Extended SST V2 quads (1880–2023, 100% coverage):
  - Leg 1: SPG  (Subpolar Gyre:           50°N–65°N, 40°W–20°W, 12 cells)
  - Leg 2: GULF (Mid-Lat / Gulf Stream:   30°N–45°N, 65°W–40°W, 15 cells)
  - Leg 3: TROP (Tropical North Atlantic: 10°N–25°N, 55°W–20°W, 21 cells)

Compares three configurations across all 14 decades (1880–2020):
  1. NATL3_ACCEL   (#1) : Standard TREND=TRUE, ACCEL=TRUE (baseline Tripole)
  2. NATL3_NOACCEL (#2a): Linear trend only (TREND=TRUE, ACCEL=FALSE)
  3. NATL3_HP15    (#2b): High-pass filtered < 15 yr (isolates interannual/tidal
                          wave modes from >15 yr multidecadal/aerosol arch)

Then computes 200-surrogate FFT phase-randomized Z-scores on strictly stitched
10-year sealed OOS (1880–2020) for every leg & config and generates a 4-panel
comparison figure against the original AMO_TNA2 benchmark.
"""

import concurrent.futures
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.signal import butter, filtfilt

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_natl3")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
KAPLAN_NC = ROOT / "Feb2026/k_sst/sst.mean.anom.nc"
OUT_DIR = ROOT / "Dec2026/natl_tripole_kaplan_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
SEED_ROOT = ROOT / "Dec2026/baltic_070_poly_mathieu/lt.exe.p"

sys.path.insert(0, str(ROOT / "Dec2026/baltic_kaplan_2leg"))
import audit_stitched_oos_morphology as morph

MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.08, 0.14, 0.20]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))

LEG_NAMES = ["SPG (50–65°N)", "GULF (30–45°N)", "TROP (10–25°N)"]
RNG = np.random.default_rng(2026)


def highpass_15yr(x):
    b, a = butter(3, (1.0 / 15.0) / 6.0, btype="high")
    return filtfilt(b, a, x)


def build_natl_quads(out_dir: Path):
    ds = nc.Dataset(KAPLAN_NC)
    lats = np.array(ds.variables["lat"][:])
    lons = np.array(ds.variables["lon"][:])
    t_days = np.array(ds.variables["time"][:])
    sst = ds.variables["sst"][:]

    base = datetime.date(1800, 1, 1)
    yrs = np.array([
        (base + datetime.timedelta(days=int(d))).year
        + (base + datetime.timedelta(days=int(d))).month / 12.0
        for d in t_days
    ])
    m_yr = yrs >= 1880.0 - 1e-4

    quad_defs = [
        ("SPG",  "natl_spg.dat",  (50.0, 65.0), (320.0, 340.0)),
        ("GULF", "natl_gulf.dat", (30.0, 45.0), (295.0, 320.0)),
        ("TROP", "natl_trop.dat", (10.0, 25.0), (305.0, 340.0)),
    ]

    raw_specs = []
    hp_specs = []
    for tag, fn, lat_r, lon_r in quad_defs:
        li = np.where((lats >= lat_r[0]) & (lats <= lat_r[1]))[0]
        lj = np.where((lons >= lon_r[0]) & (lons <= lon_r[1]))[0]
        sub = sst[m_yr][:, li, :][:, :, lj]
        w_lat = np.cos(np.deg2rad(lats[li]))[:, None]
        w_grid = np.broadcast_to(w_lat, (len(li), len(lj)))
        mask = np.ma.getmaskarray(sub)
        valid_w = np.where(mask, 0.0, w_grid[None, :, :])
        data = np.where(mask, 0.0, np.ma.getdata(sub))
        series = np.sum(data * valid_w, axis=(1, 2)) / np.sum(valid_w, axis=(1, 2))
        t_out = yrs[m_yr]

        p_raw = out_dir / fn
        with open(p_raw, "w") as f:
            for tv, sv in zip(t_out, series):
                f.write(f"{tv:.6f}\t{sv:.6f}\n")
        raw_specs.append((fn, p_raw))

        # High-pass < 15 yr (computed cleanly on full 1856-2023 then sliced >= 1880 to avoid edge artifacts)
        sub_all = sst[:, li, :][:, :, lj]
        mask_all = np.ma.getmaskarray(sub_all)
        vw_all = np.where(mask_all, 0.0, w_grid[None, :, :])
        d_all = np.where(mask_all, 0.0, np.ma.getdata(sub_all))
        s_all = np.sum(d_all * vw_all, axis=(1, 2)) / np.sum(vw_all, axis=(1, 2))
        s_hp = highpass_15yr(s_all)[m_yr]
        fn_hp = fn.replace(".dat", "_hp15.dat")
        p_hp = out_dir / fn_hp
        with open(p_hp, "w") as f:
            for tv, sv in zip(t_out, s_hp):
                f.write(f"{tv:.6f}\t{sv:.6f}\n")
        hp_specs.append((fn_hp, p_hp))
        print(f"Built {tag:4s}: raw std={np.std(series):.3f}°C, HP<15yr std={np.std(s_hp):.3f}°C (N={len(t_out)})")

    return raw_specs, hp_specs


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


def setup_3leg(d: Path, leg_specs, p_root, p_legs, modest=True):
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


def run_one(d: Path, excl_s, excl_e, rounds, iters, trend_flag, accel_flag):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": trend_flag, "ACCEL": accel_flag, "F9": "0",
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


def score_3legs(d: Path, te_s, te_e, va_s, va_e, ex_s, ex_e):
    trs, vas, tes = [], [], []
    for leg in (1, 2, 3):
        a = np.loadtxt(d / f"lte_results.{leg}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
    return trs, vas, tes


def upgrade_p(p_root_m, p_leg_m, l3):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(HI_HARM)
    return p


def process_decade(args):
    cfg_name, leg_specs, trend_flag, accel_flag, dec, p_seed_base = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec

    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"{cfg_name}_{te_s}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_3leg(dm, leg_specs, p_m, [p_m] * 3, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6, trend_flag=trend_flag, accel_flag=accel_flag)
    m_tr, m_va, m_te = score_3legs(dm, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 4-sheet deterministic TVT scan
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in (1, 2, 3)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{cfg_name}_{te_s}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_3leg(ds, leg_specs, pr_h, pl_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2, trend_flag=trend_flag, accel_flag=accel_flag)
        s_tr, s_va, s_te = score_3legs(ds, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({"ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te, "mean_val": float(np.mean(s_va)), "dir": ds})

    best_val = max(sheets, key=lambda x: x["mean_val"])

    # 3. Stage-2 LM Polish
    dp = OUT_DIR / f"{cfg_name}_{te_s}_polish"
    src = best_val["dir"]
    p_src_r = json.loads((src / "lt.exe.p").read_text())
    p_src_l = [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in (1, 2, 3)]
    setup_3leg(dp, leg_specs, p_src_r, p_src_l, modest=False)
    run_one(dp, ex_s, ex_e, rounds=2, iters=6, trend_flag=trend_flag, accel_flag=accel_flag)
    p_tr, p_va, p_te = score_3legs(dp, te_s, te_e, va_s, va_e, ex_s, ex_e)

    es_src = "polish" if float(np.mean(p_va)) >= best_val["mean_val"] else "stage1"
    return {
        "cfg": cfg_name, "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e,
        "tvt_ltep3": best_val["ltep3"], "es_src": es_src,
        "modest": {"tr": m_tr, "val": m_va, "test": m_te},
        "s1": {"tr": best_val["tr"], "val": best_val["val"], "test": best_val["test"]},
        "polish": {"tr": p_tr, "val": p_va, "test": p_te},
    }


def z_and_p(obs_val, null_arr):
    arr = np.array(null_arr, dtype=float)
    mu, sd = float(np.mean(arr)), float(np.std(arr) + 1e-12)
    z = (obs_val - mu) / sd
    p = float((np.sum(arr >= obs_val) + 1) / (len(arr) + 1))
    return {"obs": round(float(obs_val), 4), "null_mean": round(mu, 4), "null_sd": round(sd, 4), "z": round(float(z), 2), "p": round(p, 4)}


def audit_stitched(rows, cfg_name, leg_idx, mode="es", n_surr=200):
    ts, ms, os_ = [], [], []
    for r in rows:
        te_s, te_e = r["te_s"], r["te_e"]
        if mode == "modest":
            d_use = OUT_DIR / f"{cfg_name}_{te_s}_modest"
        else:
            d_use = OUT_DIR / (f"{cfg_name}_{te_s}_polish" if r["es_src"] == "polish" else f"{cfg_name}_{te_s}_s_{r['tvt_ltep3']:.2f}")
        a = np.loadtxt(d_use / f"lte_results.{leg_idx}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= te_s) & (a[:, 0] < te_e)
        ts.append(a[ok, 0]); ms.append(a[ok, 1]); os_.append(a[ok, 2])
    t = np.concatenate(ts); m = np.concatenate(ms); o = np.concatenate(os_)
    o_dt = morph.zscore(morph.detrend_lin(t, o))
    m_dt = morph.zscore(morph.detrend_lin(t, m))
    r_raw = float(np.corrcoef(morph.zscore(o), morph.zscore(m))[0, 1])
    r_dt = float(np.corrcoef(o_dt, m_dt)[0, 1])
    _, dtw2, _, _ = morph.constrained_dtw(o_dt, m_dt, window=2)
    ph_o, _ = morph.to_phonemes(o_dt, smooth_win=3)
    ph_m, _ = morph.to_phonemes(m_dt, smooth_win=3)
    ph2 = morph.phoneme_similarity(ph_o, ph_m, window=2)

    null_r, null_dtw, null_ph = [], [], []
    for _ in range(n_surr):
        s_m = morph.fft_phase_surrogate(m_dt, RNG)
        null_r.append(float(np.corrcoef(o_dt, s_m)[0, 1]))
        _, dr, _, _ = morph.constrained_dtw(o_dt, s_m, window=2)
        null_dtw.append(dr)
        ph_s, _ = morph.to_phonemes(s_m, smooth_win=3)
        null_ph.append(morph.phoneme_similarity(ph_o, ph_s, window=2))

    return {
        "r_raw": round(r_raw, 4),
        "pearson_dt": z_and_p(r_dt, null_r),
        "dtw_w2": z_and_p(dtw2, null_dtw),
        "phoneme_w2": z_and_p(ph2, null_ph),
        "t": t, "m_dt": m_dt, "o_dt": o_dt,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT_DIR / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    raw_specs, hp_specs = build_natl_quads(OUT_DIR)
    p_seed_base = json.loads(SEED_ROOT.read_text())

    cfg_defs = [
        ("NATL3_ACCEL",   raw_specs, "TRUE",  "TRUE"),
        ("NATL3_NOACCEL", raw_specs, "TRUE",  "FALSE"),
        ("NATL3_HP15",    hp_specs,  "FALSE", "FALSE"),
    ]

    tasks = []
    for cname, specs, tf, af in cfg_defs:
        for dec in DECADES:
            tasks.append((cname, specs, tf, af, dec, p_seed_base))

    print(f"\nLaunching {len(tasks)} decade jobs (3 configs x 14 decades) across 14 workers...")
    results_by_cfg = {c[0]: [] for c in cfg_defs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for res in ex.map(process_decade, tasks):
            results_by_cfg[res["cfg"]].append(res)

    for k in results_by_cfg:
        results_by_cfg[k].sort(key=lambda r: r["te_s"])

    print(f"\nAll 42 decade jobs finished in {time.time() - t0:.1f}s. Computing 200-surrogate Z-scores...")
    z_summary = {}
    plot_cache = {}
    for cname, _, _, _ in cfg_defs:
        rows = results_by_cfg[cname]
        z_summary[cname] = {}
        print(f"\n=== {cname} (Strictly Stitched 10-Yr Sealed OOS, 1880–2020, 200 FFT Nulls) ===")
        for leg_idx, lname in enumerate(LEG_NAMES, 1):
            st_es = audit_stitched(rows, cname, leg_idx, mode="es", n_surr=200)
            st_md = audit_stitched(rows, cname, leg_idx, mode="modest", n_surr=200)
            plot_cache[(cname, leg_idx)] = (st_es["t"], st_es["m_dt"], st_es["o_dt"])
            z_summary[cname][lname] = {
                "es": {k: st_es[k] for k in ("r_raw", "pearson_dt", "dtw_w2", "phoneme_w2")},
                "modest": {k: st_md[k] for k in ("r_raw", "pearson_dt", "dtw_w2", "phoneme_w2")},
            }
            print(
                f"  {lname:16s} | ES: r_dt={st_es['pearson_dt']['obs']:+.3f} (Z={st_es['pearson_dt']['z']:+5.2f}σ, p={st_es['pearson_dt']['p']:.3f}) | "
                f"DTW2 Z={st_es['dtw_w2']['z']:+5.2f}σ | Phon2 Z={st_es['phoneme_w2']['z']:+5.2f}σ || "
                f"Modest: r_dt={st_md['pearson_dt']['obs']:+.3f} (Z={st_md['pearson_dt']['z']:+5.2f}σ, Phon2 Z={st_md['phoneme_w2']['z']:+5.2f}σ)"
            )

    out_json = OUT_DIR / "natl_tripole_kaplan_results.json"
    out_json.write_text(json.dumps({"z_summary": z_summary, "decades": results_by_cfg}, indent=2))
    print(f"\nSaved JSON: {out_json}")

    # -----------------------------------------------------------------------
    # 4-Panel Summary Figure
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(15.2, 9.6), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.20, left=0.07, right=0.97, top=0.89, bottom=0.075)
    fig.suptitle(
        "North Atlantic 3-Leg Kaplan Tripole (SPG + Gulf Stream + Tropical) — Rolling 10-Yr Sealed OOS Z-Scores (1880–2020)",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.922,
        "Comparing Standard (ACCEL=TRUE) vs. Linear-Only (ACCEL=FALSE) vs. High-Pass < 15 yr (HP15) vs. Smeared AMO (0–70°N, Z = +0.42σ)",
        color="#94a3b8", fontsize=9.4, ha="center"
    )

    # Panel A: Grouped Detrended Pearson r Z-scores across 3 Legs x 3 Configs
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor("#0b1324")
    x = np.arange(3)
    w = 0.25
    for off, cname, col, lbl in [
        (-w, "NATL3_ACCEL",   "#64748b", "NATL3 ACCEL=TRUE (#1)"),
        (0,  "NATL3_NOACCEL", "#38bdf8", "NATL3 ACCEL=FALSE (#2a)"),
        (w,  "NATL3_HP15",    "#34d399", "NATL3 HP<15yr (#2b)"),
    ]:
        zs = [z_summary[cname][ln]["es"]["pearson_dt"]["z"] for ln in LEG_NAMES]
        axA.bar(x + off, zs, width=w, color=col, alpha=0.92, label=lbl)
        for i, zv in enumerate(zs):
            axA.text(i + off, zv + 0.10 if zv >= 0 else zv - 0.28, f"{zv:+.1f}σ", color="#f8fafc", fontsize=7.4, ha="center", fontweight="bold")
    axA.axhline(1.96, color="#facc15", lw=1.0, ls="--", alpha=0.85, label="p = 0.025 (Z = 1.96σ)")
    axA.axhline(0.42, color="#f87171", lw=1.0, ls=":", alpha=0.85, label="Old AMO (0–70°N) Z = +0.42σ")
    axA.axhline(0, color="#475569", lw=0.8)
    axA.set_xticks(x)
    axA.set_xticklabels(LEG_NAMES, color="#f8fafc", fontsize=9.0, fontweight="bold")
    axA.set_ylabel("Detrended OOS Pearson Z-Score (σ)", color="#e2e8f0", fontsize=9.2)
    axA.set_title("(A) Detrended Pearson r Z-Scores (VAL-ES, 200 FFT Nulls)", color="#f8fafc", fontsize=10.3, fontweight="bold", pad=5)
    axA.tick_params(colors="#cbd5e1", labelsize=8.5)
    axA.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # Panel B: 5-State Phoneme NW (±2 mo) Z-scores across 3 Legs x 3 Configs
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor("#0b1324")
    for off, cname, col, lbl in [
        (-w, "NATL3_ACCEL",   "#64748b", "NATL3 ACCEL=TRUE (#1)"),
        (0,  "NATL3_NOACCEL", "#38bdf8", "NATL3 ACCEL=FALSE (#2a)"),
        (w,  "NATL3_HP15",    "#fb923c", "NATL3 HP<15yr (#2b)"),
    ]:
        zs = [z_summary[cname][ln]["es"]["phoneme_w2"]["z"] for ln in LEG_NAMES]
        axB.bar(x + off, zs, width=w, color=col, alpha=0.92, label=lbl)
        for i, zv in enumerate(zs):
            axB.text(i + off, zv + 0.10 if zv >= 0 else zv - 0.28, f"{zv:+.1f}σ", color="#f8fafc", fontsize=7.4, ha="center", fontweight="bold")
    axB.axhline(1.96, color="#facc15", lw=1.0, ls="--", alpha=0.85, label="p = 0.025 (Z = 1.96σ)")
    axB.axhline(0.06, color="#f87171", lw=1.0, ls=":", alpha=0.85, label="Old AMO Phoneme Z = +0.06σ")
    axB.axhline(0, color="#475569", lw=0.8)
    axB.set_xticks(x)
    axB.set_xticklabels(LEG_NAMES, color="#f8fafc", fontsize=9.0, fontweight="bold")
    axB.set_ylabel("5-State Phoneme NW Z-Score (σ)", color="#e2e8f0", fontsize=9.2)
    axB.set_title("(B) 5-State Phoneme NW (±2 mo) Z-Scores (VAL-ES)", color="#f8fafc", fontsize=10.3, fontweight="bold", pad=5)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    axB.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # Pick the single best (config, leg) pair by pearson_dt Z for Panels C & D time-series preview
    best_pair = max(
        [(c, i + 1, ln, z_summary[c][ln]["es"]["pearson_dt"]["z"]) for c, _, _, _ in cfg_defs for i, ln in enumerate(LEG_NAMES)],
        key=lambda item: item[3]
    )
    best_cfg_name = best_pair[0]

    # Panel C: Best config — Leg 1 Subpolar Gyre (1950–2020 stitched OOS)
    axC = fig.add_subplot(gs[1, 0])
    axC.set_facecolor("#0b1324")
    tc, mc, oc = plot_cache[(best_cfg_name, 1)]
    k50 = tc >= 1950.0
    for seam in range(1960, 2020, 10):
        axC.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.6)
    axC.plot(tc[k50], oc[k50], color="#94a3b8", lw=0.9, alpha=0.68, label="Observed SPG (detrended/HP)")
    axC.plot(tc[k50], mc[k50], color="#34d399", lw=1.3, alpha=0.95,
             label=f"{best_cfg_name} Stitched OOS (r={z_summary[best_cfg_name][LEG_NAMES[0]]['es']['pearson_dt']['obs']:+.3f}, Z={z_summary[best_cfg_name][LEG_NAMES[0]]['es']['pearson_dt']['z']:+.1f}σ)")
    axC.set_xlim(1950, 2020)
    axC.set_ylabel("Std. SST (σ)", color="#e2e8f0", fontsize=9.2)
    axC.set_xlabel("Year (dotted lines = 10-yr sealed-test seams)", color="#cbd5e1", fontsize=8.8)
    axC.set_title(f"(C) Leg 1 Subpolar Gyre ({best_cfg_name}, 1950–2020 Stitched OOS)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axC.tick_params(colors="#cbd5e1", labelsize=8.3)
    axC.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)
    for sp in axC.spines.values(): sp.set_color("#334155")

    # Panel D: Best config — Leg 3 Tropical North Atlantic (1950–2020 stitched OOS)
    axD = fig.add_subplot(gs[1, 1])
    axD.set_facecolor("#0b1324")
    td, md, od = plot_cache[(best_cfg_name, 3)]
    k50d = td >= 1950.0
    for seam in range(1960, 2020, 10):
        axD.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.6)
    axD.plot(td[k50d], od[k50d], color="#94a3b8", lw=0.9, alpha=0.68, label="Observed TROP (detrended/HP)")
    axD.plot(td[k50d], md[k50d], color="#fb923c", lw=1.3, alpha=0.95,
             label=f"{best_cfg_name} Stitched OOS (r={z_summary[best_cfg_name][LEG_NAMES[2]]['es']['pearson_dt']['obs']:+.3f}, Z={z_summary[best_cfg_name][LEG_NAMES[2]]['es']['pearson_dt']['z']:+.1f}σ)")
    axD.set_xlim(1950, 2020)
    axD.set_ylabel("Std. SST (σ)", color="#e2e8f0", fontsize=9.2)
    axD.set_xlabel("Year (dotted lines = 10-yr sealed-test seams)", color="#cbd5e1", fontsize=8.8)
    axD.set_title(f"(D) Leg 3 Tropical North Atlantic ({best_cfg_name}, 1950–2020 Stitched OOS)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axD.tick_params(colors="#cbd5e1", labelsize=8.3)
    axD.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)
    for sp in axD.spines.values(): sp.set_color("#334155")

    out_png = OUT_DIR / "natl_tripole_kaplan_summary.png"
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
