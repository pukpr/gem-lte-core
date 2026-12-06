#!/usr/bin/env python3
"""
YEAR Fine-Tuning Check on Pure 5-Leg Equatorial Cold-Start (EQ5_A626_CAL)
=========================================================================
Tests whether fine-tuning the annual tidal/aliasing year length YEAR in
lt.exe.resp improves EQ5_A626_CAL (DLOD_REF=FALSE, asym=6.26, NO PDO) across
all 14 decades (1880-2020) in both OOS skill and folded 1.0 cpy mirror symmetry:

  - Y_TROP (0.00000) : Tropical year   (365.2422 d)
  - Y_MID1 (0.00200) : Intermediate    (365.2442 d)
  - Y_BASE (0.00405) : Current baseline (365.2463 d, already computed!)
  - Y_JUL  (0.00780) : Julian year     (365.2500 d)
  - Y_SID  (0.01417) : Sidereal year   (365.2564 d)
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
import run_eq5_pure_cold_eval as eq5
import plot_ninox_folded_mirror as pfm

ROOT = eq5.ROOT
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/eq5_year_finetune"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/eq5_year_finetune_results.json"

YEAR_GRID = [
    ("Y_TROP_0.0000", 0.00000000),
    ("Y_MID1_0.0020", 0.00200000),
    ("Y_BASE_0.0041", 0.00405305),
    ("Y_JUL_0.0078",  0.00780000),
    ("Y_SID_0.0142",  0.01417000),
]


def make_resp_year(year_val):
    return atl.make_resp(5).replace("YEAR                           0.00405305",
                                    f"YEAR                           {year_val:.8f}")


def run_job(args):
    ytag, yval, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    if ytag == "Y_BASE_0.0041":
        d = eq5.OUT_DIR / f"EQ5_A626_CAL_{te_s}"
    else:
        d = OUT_DIR / f"{ytag}_{te_s}"
        p = json.loads(json.dumps(cold_p))
        p["ltep"] = [0.20, -0.05]
        p["harm"] = list(eq5.MOD_HARM)
        p["asym"] = 6.26

        d.mkdir(parents=True, exist_ok=True)
        lt_link = d / "lt.exe"
        if not lt_link.exists():
            lt_link.symlink_to(eq5.ENSO_OPT)
        shutil.copy2(eq5.DLOD_REF, d / "dlod_ref.dat")
        (d / "lt.exe.resp").write_text(make_resp_year(yval))
        (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        for i, (_, fn, src) in enumerate(eq5.LEGS_5, 1):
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
    coh_m, r_log_dt = 0.0, 0.0
    for i in range(1, 6):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
        if i == 2:
            mod_an = pfm.prep_anom(t, m)
            _, _, _, _, _, _, _, cm, _, rl = pfm.compute_folded(t, mod_an)
            coh_m, r_log_dt = round(cm, 3), round(rl, 3)
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    return ytag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "dlod": dlod_r, "coh_m": coh_m, "r_log_mir": r_log_dt, "dir": str(d),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(eq5.COLD_SEED.read_text())

    jobs = [(ytag, yval, dec, cold_p) for ytag, yval in YEAR_GRID for dec in eq5.DECADES]
    print(f"Running YEAR fine-tuning sweep ({len(YEAR_GRID)} YEAR values x 14 decades, 56 new jobs)...", flush=True)
    raw = {yt: {} for yt, _ in YEAR_GRID}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for ytag, te_s, sc in ex.map(run_job, jobs):
            raw[ytag][te_s] = sc

    print(f"\nFinished in {(time.time()-t0)/60:.1f} min!\n")
    print("=== YEAR Fine-Tuning Sweep on EQ5_A626_CAL (14 Decades, Pure dLOD: DLOD_REF=FALSE) ===")
    summary = {}
    for ytag, yval in YEAR_GRID:
        rows = [raw[ytag][d[0]] for d in eq5.DECADES]
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        cm_m = float(np.mean([r["coh_m"] for r in rows]))
        rl_m = float(np.mean([r["r_log_mir"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st_legs = {}
        for li, (lname, _, _) in enumerate(eq5.LEGS_5, 1):
            oo, mm = [], []
            for te_s, te_e, _, _, _, _ in eq5.DECADES:
                a = np.loadtxt(Path(raw[ytag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                oo.append(a[ok, 2]); mm.append(a[ok, 1])
            r_st, z_st, p_st = atl.fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=500 + li)
            st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
        st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
        z_mean = round(float(np.mean([v["z"] for v in st_legs.values()])), 2)
        print(f"  {ytag:14s} (YEAR={yval:.5f}): TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14) "
              f"| dLOD={dl_m:.4f} | coh-={cm_m:.3f} mir_r={rl_m:+.3f} | st={st_mean:+.4f} (Z̄={z_mean:+.2f}σ) "
              f"| N34={st_legs['NINO34']['r']:+.3f}({st_legs['NINO34']['z']:+.1f}σ) IODE={st_legs['IODE']['r']:+.3f}")
        summary[ytag] = {
            "year_val": yval, "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4),
            "mean_te": round(te_m, 4), "pos_decades": pos, "mean_dlod": round(dl_m, 4),
            "mean_coh_m": round(cm_m, 3), "mean_log_mir_r": round(rl_m, 3),
            "stitched_mean": st_mean, "mean_z": z_mean, "stitched_per_leg": st_legs,
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
