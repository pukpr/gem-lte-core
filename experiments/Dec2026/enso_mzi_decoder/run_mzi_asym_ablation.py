#!/usr/bin/env python3
"""
Equatorial Asymmetry (asym) + dLOD-Anchor Ablation for MZI-Seeded 6-Leg Indo-Pacific
=====================================================================================
Tests the effect of equatorial semi-annual / impulse-comb asymmetry (asym = 1.0 vs 6.26)
and dLOD rigidity (DLOD_REF=FALSE locked 1.000 vs DLOD_REF=TRUE + REFINE_ANCHOR_SEED)
on the MZI-decoded high-winding seeds ltep=[0.30, 0.90] and [0.30, 0.85] across all
14 decades (1880-2020, 20-yr contiguous [10y Sealed Test + 10y Val] holdout).

4 arms (56 jobs total):
  1. MZI_090_A1_ANC   : ltep=[0.30, 0.90], asym=1.0,  DLOD_REF=TRUE  (apples-to-apples vs COLD_NEUTRAL)
  2. MZI_090_A626_CAL : ltep=[0.30, 0.90], asym=6.26, DLOD_REF=FALSE (apples-to-apples vs P1_k2=0.90)
  3. MZI_090_A626_ANC : ltep=[0.30, 0.90], asym=6.26, DLOD_REF=TRUE  (MZI + equatorial asym + anchored dLOD)
  4. MZI_085_A626_ANC : ltep=[0.30, 0.85], asym=6.26, DLOD_REF=TRUE  (MZI/warm center + asym + anchored dLOD)
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
COLD_JSON = ROOT / "Dec2026/cold_seed_tier1/cold_seed_tier1.json"
WARM_JSON = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/mzi_asym_ablation"

LEGS_6 = [
    ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
    ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
    ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))

ARMS = [
    ("MZI_090_A1_ANC",   [0.30, 0.90], 1.0,  "TRUE"),
    ("MZI_090_A626_CAL", [0.30, 0.90], 6.26, "FALSE"),
    ("MZI_090_A626_ANC", [0.30, 0.90], 6.26, "TRUE"),
    ("MZI_085_A626_ANC", [0.30, 0.85], 6.26, "TRUE"),
]


def make_resp():
    return """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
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
LEGS                           6
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def run_job(args):
    tag, ltep_init, asym_val, dlod_ref_flag, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    p = json.loads(json.dumps(cold_p))
    p["ltep"] = list(ltep_init)
    p["harm"] = list(MOD_HARM)
    p["asym"] = float(asym_val)

    d = OUT_DIR / f"{tag}_{te_s}"
    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp())
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(LEGS_6, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": dlod_ref_flag,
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
    pf = json.loads((d / "lt.exe.p").read_text())
    return tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "dlod": dlod_r,
        "final_asym": round(float(pf.get("asym", 0.0)), 3),
        "final_ltep": [round(float(v), 4) for v in pf.get("ltep", [])],
        "dir": str(d),
    }


def stitched_legs(dirs_by_dec):
    res = {}
    for leg_i, (name, _, _) in enumerate(LEGS_6, 1):
        oo, mm = [], []
        for te_s, te_e, _, _, _, _ in DECADES:
            a = np.loadtxt(Path(dirs_by_dec[te_s]) / f"lte_results.{leg_i}.csv", delimiter=",")
            ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
            oo.append(a[ok, 2])
            mm.append(a[ok, 1])
        res[name] = round(float(np.corrcoef(np.concatenate(oo), np.concatenate(mm))[0, 1]), 4)
    return res


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    jobs = []
    for tag, ltep_init, asym_val, dlod_flag in ARMS:
        for dec in DECADES:
            jobs.append((tag, ltep_init, asym_val, dlod_flag, dec, cold_p))

    print(f"Launching {len(jobs)} equatorial asym ablation jobs across 14 workers...", flush=True)
    by_arm = {tag: {} for tag, _, _, _ in ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for tag, te_s, sc in ex.map(run_job, jobs):
            by_arm[tag][te_s] = sc

    cj = json.loads(COLD_JSON.read_text())
    cold_te = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    wj = json.loads(WARM_JSON.read_text())
    warm_te = [r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]

    print(f"\nFinished {len(jobs)} jobs in {time.time() - t0:.1f}s!\n")
    print("=== Equatorial Asymmetry (asym) + dLOD-Anchor Ablation (14 Decades, 6-Leg Sealed OOS) ===")
    print(f"  COLD_NEUTRAL (ref)  : TE={np.mean(cold_te):+.4f} ({sum(x>0 for x in cold_te)}/14, {100*np.mean(cold_te)/np.mean(warm_te):5.1f}% of warm)")
    summary = {}
    for tag, ltep_init, asym_val, dlod_flag in ARMS:
        rows = [by_arm[tag][d[0]] for d in DECADES]
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        as_m = float(np.mean([r["final_asym"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st = stitched_legs({d[0]: by_arm[tag][d[0]]["dir"] for d in DECADES})
        st_m = float(np.mean(list(st.values())))
        pct = 100.0 * te_m / float(np.mean(warm_te))
        print(f"  {tag:18s}  : TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14, {pct:5.1f}% of warm) "
              f"| dLOD={dl_m:.4f} asym={as_m:.2f} | st={st_m:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
        summary[tag] = {
            "ltep_init": ltep_init, "asym_init": asym_val, "dlod_ref": dlod_flag,
            "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
            "pos_decades": pos, "pct_of_warm": round(pct, 1),
            "mean_dlod": round(dl_m, 4), "mean_final_asym": round(as_m, 3),
            "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
            "per_decade": {str(d[0]): by_arm[tag][d[0]] for d in DECADES},
        }
    print(f"  WARM_BENCH (ref)    : TE={np.mean(warm_te):+.4f} (14/14, 100.0% of warm)")

    out_json = ROOT / "Dec2026/enso_mzi_decoder/mzi_asym_ablation_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
