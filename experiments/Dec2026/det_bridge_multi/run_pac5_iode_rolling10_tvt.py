#!/usr/bin/env python3
"""Rolling 10-Year Sealed-Test TVT Audit for Pacific 5-Leg (PAC5) vs PAC5+IODE (6-Leg) (1880-2020, 14 Decades):
  - PAC5      (N=5): nino4.dat, nino34.dat, nino3.dat, nino12.dat, pdo.dat
  - PAC5_IODE (N=6): nino4.dat, nino34.dat, nino3.dat, nino12.dat, pdo.dat, iode.dat

Each decade excludes a 20-yr contiguous [10y Sealed Test + 10y Validation] block (100% deterministic, zero MCMC).
Pipeline per decade:
  1. Modest (W5, NM=2, MAXH=30) baseline (REFINE_ANNF=TRUE, MATHIEU_ANN=TRUE)
  2. 6-sheet deterministic 1D ltep3 scan in {0.02, 0.06, 0.10, 0.14, 0.18, 0.22} (W10, NM=3, MAXH=45)
     -> select winning sheet strictly by Mean Validation CC (zero peeking at Sealed Test!)
  3. Deterministic Stage 2 LM polish (r=2, iters=6) + Validation early-stopping (r=0 vs r=2).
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
OUT_DIR = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
SEED_ROOT = ROOT / "Dec2026/ip3_z52_poly/lt.exe.p"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_seed_base = json.loads(SEED_ROOT.read_text())
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

CONFIGS = {
    "PAC5": [
        ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
        ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
        ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
        ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
        ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
    ],
    "PAC5_IODE": [
        ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
        ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
        ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
        ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
        ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
        ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
    ],
}

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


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


def setup_nleg(d, leg_specs, p_root, p_legs, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(len(leg_specs), modest=modest))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((_, fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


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


def score_all_legs(d, leg_specs, te_s, te_e, va_s, va_e, ex_s, ex_e):
    out = {}
    for i, (nm, _, _) in enumerate(leg_specs, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2024.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        out[nm] = {
            "tr":   round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
            "val":  round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
            "test": round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
        }
    pac5_names = ["NINO4", "NINO34", "NINO3", "NINO12", "PDO"]
    return {
        "legs": out,
        "mean_tr":    round(float(np.mean([out[k]["tr"]   for k in out])), 4),
        "mean_val":   round(float(np.mean([out[k]["val"]  for k in out])), 4),
        "mean_test":  round(float(np.mean([out[k]["test"] for k in out])), 4),
        "pac5_tr":    round(float(np.mean([out[k]["tr"]   for k in pac5_names])), 4),
        "pac5_val":   round(float(np.mean([out[k]["val"]  for k in pac5_names])), 4),
        "pac5_test":  round(float(np.mean([out[k]["test"] for k in pac5_names])), 4),
    }


def upgrade_p(p_root_m, p_leg_m, l3):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(HI_HARM)
    return p


def process_decade(cfg_name, leg_specs, dec):
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    nlegs = len(leg_specs)
    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"{cfg_name}_{te_s}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_nleg(dm, leg_specs, p_m, [p_m] * nlegs, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6)
    sc_mod = score_all_legs(dm, leg_specs, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 6-sheet deterministic TVT scan (W10, NM=3, MAXH=45)
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{cfg_name}_{te_s}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_nleg(ds, leg_specs, pr_h, pl_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        sc = score_all_legs(ds, leg_specs, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sc["ltep3"] = l3
        sc["dir_name"] = ds.name
        sheets.append(sc)

    best_val = max(sheets, key=lambda x: x["mean_val"])

    # 3. Deterministic Stage 2 LM Polish (r=2, iters=6) on Val-selected sheet + Val early-stopping
    dp = OUT_DIR / f"{cfg_name}_{te_s}_polish"
    src = OUT_DIR / best_val["dir_name"]
    p_src_r = json.loads((src / "lt.exe.p").read_text())
    p_src_l = [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    setup_nleg(dp, leg_specs, p_src_r, p_src_l, modest=False)
    run_one(dp, ex_s, ex_e, rounds=2, iters=6)
    sc_pol = score_all_legs(dp, leg_specs, te_s, te_e, va_s, va_e, ex_s, ex_e)

    if sc_pol["mean_val"] >= best_val["mean_val"]:
        sc_es, es_src = sc_pol, "polish"
    else:
        sc_es, es_src = best_val, "stage1"

    return {
        "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e, "va_s": va_s, "va_e": va_e,
        "tvt_ltep3": best_val["ltep3"], "es_src": es_src,
        "modest": sc_mod, "s1": best_val, "polish": sc_pol, "es": sc_es,
    }


all_res = {}
for cfg_name, leg_specs in CONFIGS.items():
    t0 = time.time()
    print(f"\n=== RUNNING {cfg_name} ({len(leg_specs)}-LEG ROLLING 10-YR TVT, 14 DECADES, 8 WORKERS) ===", flush=True)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process_decade, cfg_name, leg_specs, d) for d in DECADES]
        for f in futs:
            rows.append(f.result())
    rows.sort(key=lambda r: r["te_s"])
    dt = time.time() - t0
    print(f"  {cfg_name} finished in {dt:.1f}s:", flush=True)
    for tag in ("modest", "s1", "polish", "es"):
        p5_tr = np.mean([r[tag]["pac5_tr"]   for r in rows])
        p5_te = np.mean([r[tag]["pac5_test"] for r in rows])
        al_te = np.mean([r[tag]["mean_test"] for r in rows])
        pos5  = sum(r[tag]["pac5_test"] > 0 for r in rows)
        print(f"    {tag:<7}: PAC5 Mean TR={p5_tr:+.4f} | PAC5 Mean Test={p5_te:+.4f} ({pos5}/14 >0) | All-Leg Mean Test={al_te:+.4f}", flush=True)
    print("    Per-Leg 14-Decade Mean (Modest TR/Test | ES TR/Test):", flush=True)
    for nm, _, _ in leg_specs:
        mtr = np.mean([r["modest"]["legs"][nm]["tr"]   for r in rows])
        mte = np.mean([r["modest"]["legs"][nm]["test"] for r in rows])
        mp  = sum(r["modest"]["legs"][nm]["test"] > 0 for r in rows)
        etr = np.mean([r["es"]["legs"][nm]["tr"]   for r in rows])
        ete = np.mean([r["es"]["legs"][nm]["test"] for r in rows])
        ep  = sum(r["es"]["legs"][nm]["test"] > 0 for r in rows)
        print(f"      {nm:<7}: Modest TR={mtr:+.3f} Test={mte:+.4f} ({mp:2d}/14) | TVT-ES TR={etr:+.3f} Test={ete:+.4f} ({ep:2d}/14)", flush=True)
    all_res[cfg_name] = rows

out_json = OUT_DIR / "pac5_iode_rolling10_tvt.json"
out_json.write_text(json.dumps(all_res, indent=2) + "\n")
print("\nSaved:", out_json)
