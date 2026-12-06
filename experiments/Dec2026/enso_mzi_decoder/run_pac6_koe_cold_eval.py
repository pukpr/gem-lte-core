#!/usr/bin/env python3
"""
Indo-Pacific 6-Leg Cold-Start Test: Substituting Un-Smeared NPAC_KOE (30-45N, 140-180E)
for Whole-Basin Smeared PDO (20-65N)
=======================================================================================
Our North Pacific Kaplan SST decomposition showed that whole-basin PDO smears out
the 1.0 cpy mirror symmetry (Z=-0.46σ), whereas its western-boundary dynamical core
NPAC_KOE (Kuroshio-Oyashio Extension, 30-45N, 140-180E) exhibits:
  - Significant 1.0 cpy annual mirror symmetry (Z=+2.47σ)
  - Massive Pole-Tide / CW SNR (9.77x) and 6.37-yr beat SNR (11.54x)
  - Strong coupling to both PDO (r=-0.503) and NINO3.4 (r=-0.418 in 1.5-8y)

Tests 2 pure-dLOD (DLOD_REF=FALSE) cold-start 6-leg arms across all 14 decades (28 jobs):
  1. PAC6_KOE_CAL    : [NINO4, NINO34, NINO3, NINO12, NPAC_KOE, IODE], LOW_A626_CAL (CW=OFF)
  2. PAC6_KOE_CW_CAL : same 6 legs with native aliased-draconic CW (cw1=cw2=0.01) ON!

Compares head-to-head against LOW_A626_CAL with smeared PDO (TE=+0.1394, PDO_st=-0.075).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run_atlantic_mzi_cold_eval as atl

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
KOE_DAT = ROOT / "Dec2026/enso_mzi_decoder/npac_lat_bands/npac_koe.dat"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/pac6_koe_cold_eval"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/pac6_koe_cold_eval_results.json"

LEGS_KOE = [
    ("NINO4",    "nino4.dat",    (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34",   "nino34.dat",   (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",    "nino3.dat",    (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12",   "nino12.dat",   (DATA_DIR / "nino12.dat").resolve()),
    ("NPAC_KOE", "npac_koe.dat", KOE_DAT.resolve()),
    ("IODE",     "iode.dat",     (DATA_DIR / "iode.dat").resolve()),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
DECADES = [(y, y + 10, y + 10, y + 20, y, y + 20) if y < 2010 else (2010, 2020, 2000, 2010, 2000, 2020)
           for y in range(1880, 2020, 10)]


def run_job(args):
    arm_tag, cw_on, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    d = OUT_DIR / f"{arm_tag}_{te_s}"
    p = json.loads(json.dumps(cold_p))
    p["ltep"] = [0.20, -0.05]
    p["harm"] = list(MOD_HARM)
    p["asym"] = 6.26
    if cw_on:
        p["cw1"] = 0.01
        p["cw2"] = 0.01

    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(atl.make_resp(6))
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(LEGS_KOE, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "FALSE",
        "EXCLUDE": "TRUE", "TRAIN_START": f"{ex_s:.1f}", "TRAIN_END": f"{ex_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["DLOD_REF"] = "TRUE"
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    trs, vas, tes = [], [], []
    for i in range(1, 7):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    return arm_tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr_legs": trs, "te_legs": tes,
        "dlod": dlod_r, "dir": str(d),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    jobs = [(arm, cw, dec, cold_p)
            for arm, cw in [("PAC6_KOE_CAL", False), ("PAC6_KOE_CW_CAL", True)]
            for dec in DECADES]

    print(f"Launching {len(jobs)} 6-leg Indo-Pacific + NPAC_KOE pure-dLOD jobs across 14 workers...", flush=True)
    raw = {"PAC6_KOE_CAL": {}, "PAC6_KOE_CW_CAL": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for arm_tag, te_s, sc in ex.map(run_job, jobs):
            raw[arm_tag][te_s] = sc

    print(f"\nFinished {len(jobs)} jobs in {(time.time()-t0)/60:.1f} min!\n")
    print("=== 6-Leg Indo-Pacific with Un-Smeared NPAC_KOE (30-45N, 140-180E) vs. Smeared PDO ===")
    print("  Ref LOW_A626_CAL (PDO) : TR=+0.7417 TE=+0.1394 (12/14) | st=+0.1780 | PDO_st=-0.075, N34=+0.239, N4=+0.167, IODE=+0.392")
    summary = {}
    for arm_tag in ("PAC6_KOE_CAL", "PAC6_KOE_CW_CAL"):
        rows = [raw[arm_tag][d[0]] for d in DECADES]
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st_legs = {}
        for li, (lname, _, _) in enumerate(LEGS_KOE, 1):
            oo, mm = [], []
            for te_s, te_e, _, _, _, _ in DECADES:
                a = np.loadtxt(Path(raw[arm_tag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                oo.append(a[ok, 2]); mm.append(a[ok, 1])
            r_st, z_st, p_st = atl.fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=300 + li)
            st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
        st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
        leg_str = ", ".join(f"{k}={v['r']:+.3f}({v['z']:+.1f}σ)" for k, v in st_legs.items())
        print(f"  {arm_tag:18s} : TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14) "
              f"| dLOD={dl_m:.4f} | st={st_mean:+.4f} | {leg_str}")
        summary[arm_tag] = {
            "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
            "pos_decades": pos, "mean_dlod": round(dl_m, 4), "stitched_mean": st_mean,
            "stitched_per_leg": st_legs,
            "per_decade": {str(d[0]): raw[arm_tag][d[0]] for d in DECADES},
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
