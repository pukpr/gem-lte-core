#!/usr/bin/env python3
"""
Pure 5-Leg Equatorial Indo-Pacific (NINO4 + NINO3.4 + NINO3 + NINO1+2 + IODE,
NO PDO) Cold-Start Check Across All 14 Decades (1880-2020)
=============================================================================
Tests dropping unfolded mid-latitude PDO so the co-fit stays 100% inside the
mirror-symmetric equatorial regime (NINO 1.0 cpy +4.7..+6.6σ, IODE 2.0 cpy
+5.02σ, axial Y_2^0 dLOD, CW=OFF).

3 arms x 14 decades = 42 jobs across 14 CPU workers:
  1. EQ5_A626_CAL  : asym=6.26, ltep=[0.20,-0.05], DLOD_REF=FALSE (pure dLOD)
  2. EQ5_A1_090_CAL: asym=1.00, ltep=[0.30, 0.90], DLOD_REF=FALSE (mirror-preserving pure dLOD)
  3. EQ5_COLD_ANC  : asym=1.00, ltep=[0.20,-0.05], DLOD_REF=TRUE  (5-leg COLD_NEUTRAL)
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
import run_asym_overnight_sweep as aos

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/eq5_pure_cold_eval"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/eq5_pure_cold_eval_results.json"

LEGS_5 = [
    ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
    ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
DECADES = [(y, y + 10, y + 10, y + 20, y, y + 20) if y < 2010 else (2010, 2020, 2000, 2010, 2000, 2020)
           for y in range(1880, 2020, 10)]

ARMS = [
    ("EQ5_A626_CAL",   6.26, [0.20, -0.05], "FALSE"),
    ("EQ5_A1_090_CAL", 1.00, [0.30,  0.90], "FALSE"),
    ("EQ5_COLD_ANC",   1.00, [0.20, -0.05], "TRUE"),
]


def run_job(args):
    arm_tag, asym_val, ltep_init, dlod_flag, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    d = OUT_DIR / f"{arm_tag}_{te_s}"

    p = json.loads(json.dumps(cold_p))
    p["ltep"] = list(ltep_init)
    p["harm"] = list(MOD_HARM)
    p["asym"] = float(asym_val)

    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(atl.make_resp(5))
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(LEGS_5, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": dlod_flag,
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
    mir_m = 0.0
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
            mir_m = aos.comb_mirror(t, m)
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    return arm_tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr_legs": trs, "te_legs": tes,
        "dlod": dlod_r, "mir_m": mir_m, "dir": str(d),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    jobs = [(arm_tag, asym_val, ltep_init, dlod_flag, dec, cold_p)
            for arm_tag, asym_val, ltep_init, dlod_flag in ARMS
            for dec in DECADES]

    print(f"Launching {len(jobs)} Pure 5-Leg Equatorial Indo-Pacific (NO PDO) jobs across 14 workers...", flush=True)
    raw = {a[0]: {} for a in ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for arm_tag, te_s, sc in ex.map(run_job, jobs):
            raw[arm_tag][te_s] = sc

    print(f"\nFinished {len(jobs)} jobs in {(time.time()-t0)/60:.1f} min!\n")
    print("=== Pure 5-Leg Equatorial Indo-Pacific (NINO4/3.4/3/1+2 + IODE, NO PDO) ===")
    summary = {}
    for arm_tag, asym_val, ltep_init, dlod_flag in ARMS:
        rows = [raw[arm_tag][d[0]] for d in DECADES]
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        mr_m = float(np.mean([r["mir_m"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st_legs = {}
        for li, (lname, _, _) in enumerate(LEGS_5, 1):
            oo, mm = [], []
            for te_s, te_e, _, _, _, _ in DECADES:
                a = np.loadtxt(Path(raw[arm_tag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                oo.append(a[ok, 2]); mm.append(a[ok, 1])
            r_st, z_st, p_st = atl.fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=400 + li)
            st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
        st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
        z_mean = round(float(np.mean([v["z"] for v in st_legs.values()])), 2)
        leg_str = ", ".join(f"{k}={v['r']:+.3f}({v['z']:+.1f}σ)" for k, v in st_legs.items())
        print(f"  {arm_tag:15s}: TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14) "
              f"| dLOD={dl_m:.4f} r_mir={mr_m:+.3f} | st={st_mean:+.4f} (Z̄={z_mean:+.2f}σ) | {leg_str}")
        summary[arm_tag] = {
            "asym": asym_val, "ltep": ltep_init, "dlod_ref": dlod_flag,
            "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
            "pos_decades": pos, "mean_dlod": round(dl_m, 4), "mean_mir": round(mr_m, 4),
            "stitched_mean": st_mean, "mean_z": z_mean, "stitched_per_leg": st_legs,
            "per_decade": {str(d[0]): raw[arm_tag][d[0]] for d in DECADES},
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
