#!/usr/bin/env python3
"""
Overnight 89-Quad Kaplan SST Sweep using Bessel-Free Analytic TIDES=MEEUS_R3
============================================================================
Runs 3 complete 89-quad sweeps across 12 parallel workers (~6 min total):
  1. SWEEP_A_Uniform_HO2000    : All 89 quads pure TIDES=MEEUS_R3 (Train 1880-2000, HO 2000-2023)
  2. SWEEP_B_BasinAware_HO2000 : Pacific/Indian/SO = MEEUS_R3; Atlantic = AMO-templated MEEUS_R3+Mt+CW
                                 (Train 1880-2000, HO 2000-2023)
  3. SWEEP_C_Uniform_EX1950    : All 89 quads pure TIDES=MEEUS_R3 (Train 1950-2023, 70-yr OOB 1880-1949)

All sweeps use besk = 0 (NO Bessel), ACCEL = FALSE (NO runaway parabola), and 0 free tidal factors.
"""
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
EXTRAP_SRC = ROOT / "Oct2026_quad5_besk/_global_sst/extrap1880"
SOI_SEED = ROOT / "Dec2026/soi/lt.exe.p"
AMO_DIR = ROOT / "Dec2026/atlantic_amo_template/T2_MEEUS_R3_Mt_AMO_LeanCW"
DLOD3 = ROOT / "Dec2026/dlod3.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/kaplan89_meeus_r3"

N_WORKERS = 12


def parse_quad_latlon(name: str):
    # e.g. kN020_W050 -> (+20, -50)
    m = re.match(r"k([NS])(\d+)_([EW])(\d+)", name)
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lat, lon


def is_atlantic_quad(name: str) -> bool:
    lat, lon = parse_quad_latlon(name)
    # North & Tropical Atlantic (excluding Pacific W090..W170 and Indian E030..E170)
    return (lat >= -10) and (-75 <= lon <= 15)


def run_one_quad(args):
    sweep_name, qname, basin_aware, train_start, train_end = args
    sdir = OUT_DIR / sweep_name
    wd = sdir / qname
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    dat_src = EXTRAP_SRC / qname / f"{qname}.dat"
    shutil.copy2(dat_src, wd / f"{qname}.dat")

    use_atl = basin_aware and is_atlantic_quad(qname)
    if use_atl:
        shutil.copy2(AMO_DIR / "amo_O.dat", wd / "amo_O.dat")
        p = json.loads((AMO_DIR / "lt.exe.p").read_text())
        p["besk"] = 0.0
        p["ltep"] = [0.30, 0.25]
        p["harm"] = [1.0]
        p["cw1"] = 0.01
        p["cw2"] = 0.01
        (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        amo_resp = (AMO_DIR / "lt.exe.resp").read_text()
        imp_bg = re.search(r"IMPULSE_BG\s+(\S+)", amo_resp).group(1)
        imp_dc = re.search(r"IMPULSE_DC\s+(\S+)", amo_resp).group(1)
        imp_pw = re.search(r"IMPULSE_SIN_POW\s+(\S+)", amo_resp).group(1)
        resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1"
NM                             2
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
TIDES                          POLY
POLY_TIER                      Z52
EXT_TIDE_FILE                  amo_O.dat
CLIMATE_INDEX                  {qname}.dat
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.01
IIR_AR2                        TRUE
IMPULSE_BG                     {imp_bg}
IMPULSE_DC                     {imp_dc}
IMPULSE_SIN_POW                {imp_pw}
TRAIN_START                    {train_start:.1f}
TRAIN_END                      {train_end:.1f}
EXCLUDE                        FALSE
"""
        do_refine = False  # LeanCW zero-shot generalized 3x better on Atlantic!
    else:
        p = json.loads(SOI_SEED.read_text())
        p["besk"] = 0.0
        p["init"] = 0.0
        (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1"
NM                             3
YEAR                           0.00803700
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
TIDES                          MEEUS_R3
CLIMATE_INDEX                  {qname}.dat
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.002
IIR_AR2                        TRUE
IMPULSE_BG                     0.815510093711267
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
OUT_FILTER                     TRI9
TRAIN_START                    {train_start:.1f}
TRAIN_END                      {train_end:.1f}
EXCLUDE                        FALSE
"""
        do_refine = True

    (wd / "lt.exe.resp").write_text(resp)
    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "1"
    env["LOCK_BESK"] = "TRUE"

    if do_refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "12",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
    tr = (t >= train_start) & (t <= train_end)
    if train_start == 1880.0:
        ho = (t >= 2000.5)
        post = (t >= 2018.6)
    else:
        ho = (t < 1949.5)
        post = (t >= 1920.0) & (t < 1949.5)

    c_tr = float(np.corrcoef(mod[tr], obs[tr])[0, 1])
    c_ho = float(np.corrcoef(mod[ho], obs[ho])[0, 1])
    c_post = float(np.corrcoef(mod[post], obs[post])[0, 1])
    lat, lon = parse_quad_latlon(qname)
    return qname, {
        "lat": lat, "lon": lon, "atlantic_mode": use_atl,
        "TR": round(c_tr, 4), "HO": round(c_ho, 4), "POST": round(c_post, 4),
    }


def run_sweep(sweep_name, qnames, basin_aware, train_start, train_end):
    sdir = OUT_DIR / sweep_name
    sdir.mkdir(parents=True, exist_ok=True)
    if not (sdir / "dlod3.dat").exists():
        (sdir / "dlod3.dat").symlink_to(DLOD3)

    t0 = time.time()
    tasks = [(sweep_name, q, basin_aware, train_start, train_end) for q in qnames]
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for i, (qn, info) in enumerate(ex.map(run_one_quad, tasks), 1):
            res[qn] = info
            if i % 20 == 0 or i == len(qnames):
                elapsed = time.time() - t0
                print(f"  [{sweep_name}] {i:2d}/{len(qnames)} done ({elapsed:.1f}s)", flush=True)

    trs = [v["TR"] for v in res.values()]
    hos = [v["HO"] for v in res.values()]
    pos = sum(1 for x in hos if x > 0)
    print(f"==> {sweep_name}: mean TR={np.mean(trs):+.4f}, mean HO={np.mean(hos):+.4f} ({pos}/{len(hos)} positive), median HO={np.median(hos):+.4f}\n", flush=True)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    qnames = sorted(d.name for d in EXTRAP_SRC.iterdir() if d.is_dir() and d.name.startswith("k"))
    print(f"Found {len(qnames)} Kaplan SST quads; Atlantic quads={sum(is_atlantic_quad(q) for q in qnames)}", flush=True)

    all_res = {}
    all_res["SWEEP_A_Uniform_HO2000"]    = run_sweep("SWEEP_A_Uniform_HO2000",    qnames, False, 1880.0, 2000.0)
    all_res["SWEEP_B_BasinAware_HO2000"] = run_sweep("SWEEP_B_BasinAware_HO2000", qnames, True,  1880.0, 2000.0)
    all_res["SWEEP_C_Uniform_EX1950"]    = run_sweep("SWEEP_C_Uniform_EX1950",    qnames, False, 1950.0, 2023.0)

    (OUT_DIR / "kaplan89_meeus_r3_summary.json").write_text(json.dumps(all_res, indent=2))
    print("Saved kaplan89_meeus_r3_summary.json")


if __name__ == "__main__":
    main()
