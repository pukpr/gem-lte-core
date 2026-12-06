#!/usr/bin/env python3
"""
Draconic-Boosted (1.3x) + Native Pole-Tide (CW) + Winter-Strobe Cold-Start
on Mid/High-Latitude Atlantic & Baltic Families (BAL4 & NAO4)
==========================================================================
Directly tests the Y_2^1 tesseral pole-tide / draconic hypothesis:
  - cold_dlod_z52.p had cw1=0.0 (native aliased-draconic CW 0.843 cpy OFF!),
    delB=0.0 (July strobe), and axial Drac/Trop=0.723.
  - Here we test 3 cold-start arms on BAL4 (14 dec) and NAO4 (12 dec) = 78 jobs:
      1. DRAC13_CW_LOW : 1.30x draconic lpap (Drac/Trop=0.94), cw1=cw2=0.01 (CW ON!),
                         delB=-0.50 (Jan winter strobe), ltep=[0.20,-0.05], DLOD_REF=TRUE
      2. DRAC13_CW_MOD : same 1.30x draconic + CW ON + Jan strobe, ltep=[0.30, 0.25]
      3. PURE_CW_LOW   : 1.00x axial lpap + CW ON + Jan strobe, ltep=[0.20,-0.05] (control)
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_drac_cw")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import run_atlantic_mzi_cold_eval as atl

ROOT = atl.ROOT
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/draconic_cw_atlantic"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/draconic_cw_atlantic_results.json"
OUT_PNG = ROOT / "Dec2026/enso_mzi_decoder/draconic_cw_atlantic_summary.png"

DRAC_PERIODS = [27.212, 13.606, 13.633, 6793.5, 3396.7, 2190.4]

ARMS = [
    ("DRAC13_CW_LOW", 1.30, [0.20, -0.05]),
    ("DRAC13_CW_MOD", 1.30, [0.30,  0.25]),
    ("PURE_CW_LOW",   1.00, [0.20, -0.05]),
]


def boost_draconic(p_dict, scale):
    p = json.loads(json.dumps(p_dict))
    if scale != 1.0:
        for row in p["lpap"]:
            per = abs(row[0])
            if any((per < 100 and abs(per - dp) < 0.05) or (per > 100 and abs(per - dp) < 2.0) for dp in DRAC_PERIODS):
                row[1] = float(row[1]) * scale
    return p


def run_job(args):
    fam, arm_tag, drac_scale, ltep_init, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    legs = atl.FAMILIES[fam]["legs"]
    nlegs = len(legs)
    d = OUT_DIR / f"{fam}_{arm_tag}_{te_s}"

    p = boost_draconic(cold_p, drac_scale)
    p["ltep"] = list(ltep_init)
    p["harm"] = list(atl.MOD_HARM)
    p["asym"] = 1.0
    p["delB"] = -0.50   # January winter strobe (DPos2 = 0)
    p["cw1"] = 0.01     # Switch ON native aliased-draconic Chandler Wobble (0.843 cpy)!
    p["cw2"] = 0.01

    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(atl.ENSO_OPT)
    shutil.copy2(atl.DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(atl.make_resp(nlegs))
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(legs, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "TRUE",   # Keep 1.3x draconic seed (not overwritten by axial 0.723 dLOD!)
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
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    trs, vas, tes = [], [], []
    for i in range(1, nlegs + 1):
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
    return fam, arm_tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "dlod": dlod_r, "dir": str(d),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(atl.COLD_SEED.read_text())

    fams = ["BAL4", "NAO4"]
    jobs = [(fam, arm_tag, drac_scale, ltep_init, dec, cold_p)
            for fam in fams
            for arm_tag, drac_scale, ltep_init in ARMS
            for dec in atl.FAMILIES[fam]["decades"]]

    print(f"Launching {len(jobs)} Draconic-1.3x + CW + Jan-Strobe jobs on BAL4 & NAO4 across 14 workers...", flush=True)
    raw = {fam: {a[0]: {} for a in ARMS} for fam in fams}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for fam, arm_tag, te_s, sc in ex.map(run_job, jobs):
            raw[fam][arm_tag][te_s] = sc

    print(f"\nFinished {len(jobs)} jobs in {(time.time()-t0)/60:.1f} min!\n")
    print("=== Draconic-1.3x + Native CW (0.843 cpy) + Jan-Strobe Cold-Start Results ===")
    summary = {}
    for fam in fams:
        summary[fam] = {}
        decs = atl.FAMILIES[fam]["decades"]
        legs = atl.FAMILIES[fam]["legs"]
        print(f"\n--- {fam} ({len(legs)} legs, {len(decs)} decades) ---")
        for arm_tag, drac_scale, ltep_init in ARMS:
            rows = [raw[fam][arm_tag][d[0]] for d in decs]
            tr_m = float(np.mean([r["mean_tr"] for r in rows]))
            va_m = float(np.mean([r["mean_val"] for r in rows]))
            te_m = float(np.mean([r["mean_te"] for r in rows]))
            dl_m = float(np.mean([r["dlod"] for r in rows]))
            pos = sum(r["mean_te"] > 0 for r in rows)
            st_legs = {}
            for li, (lname, _, _) in enumerate(legs, 1):
                oo, mm = [], []
                for te_s, te_e, _, _, _, _ in decs:
                    a = np.loadtxt(Path(raw[fam][arm_tag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                    ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                    oo.append(a[ok, 2])
                    mm.append(a[ok, 1])
                r_st, z_st, p_st = atl.fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=200 + li)
                st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
            st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
            z_mean = round(float(np.mean([v["z"] for v in st_legs.values()])), 2)
            leg_str = ", ".join(f"{k}={v['r']:+.3f}({v['z']:+.1f}σ)" for k, v in st_legs.items())
            print(f"  {arm_tag:14s}: TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/{len(decs)}) "
                  f"| dLOD={dl_m:.4f} | st={st_mean:+.4f} (Z̄={z_mean:+.2f}σ) | {leg_str}")
            summary[fam][arm_tag] = {
                "drac_scale": drac_scale, "ltep": ltep_init,
                "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
                "pos_decades": pos, "n_decades": len(decs),
                "mean_dlod": round(dl_m, 4), "stitched_mean": st_mean, "mean_z": z_mean,
                "stitched_per_leg": st_legs,
                "per_decade": {str(d[0]): raw[fam][arm_tag][d[0]] for d in decs},
            }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
