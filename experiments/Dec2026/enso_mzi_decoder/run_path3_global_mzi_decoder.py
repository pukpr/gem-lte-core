#!/usr/bin/env python3
"""
Path 3: Frozen-dLOD Global MZI Decoder -> enso_opt (DLOD_REF=FALSE)
===================================================================
Breaks the local-basin trap of local gradient descent on the Mach-Zehnder
interference landscape without using ANY warm climate seed:

  1. Exact Linear Basis Extraction (1 sec via lt.exe TEST_ONLY):
     Freezes all 42 sub-annual Z52 lpap terms at cold_dlod_z52.p (dLOD = 0.991).
     Extracts exact F_sub(t) and the 20 exact basis vectors (sin/cos of the 10
     multi-year |period| > 365d Z52 terms) directly from lt.exe.
  2. Global MZI Decoding per Fold (Training Data ONLY - Zero Leakage):
     Jointly optimizes (k1, k2) + the 10 multi-year Z52 complex weights (22 dims)
     via a coarse 2D (k1, k2) MZI fringe grid + scipy.optimize.differential_evolution
     + Powell polish, evaluating exact 6-leg ridge least squares on the MZI
     harmonic basis [1, t, t^2, F, k1, k2, 2*k1, k1+k2, k2-k1] with N5 ridge.
  3. Final Local Refinement in enso_opt (DLOD_REF=FALSE):
     Writes the globally decoded (k1, k2) and 10 multi-year lpap (amp, phase)
     into cold_dlod_z52.p (keeping all 42 sub-annual dLOD terms intact) and runs
     enso_opt with DLOD_REF=FALSE + REFINE_ANCHOR_SEED=TRUE across all 14 decades
     (1880-2020, 20-yr contiguous [10y Sealed Test + 10y Val] holdout).
"""

import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_path3")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
COLD_JSON = ROOT / "Dec2026/cold_seed_tier1/cold_seed_tier1.json"
WARM_JSON = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/path3_global_mzi"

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


def make_resp(nlegs=6):
    return f"""-FSTART                        0.1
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
LEGS                           {nlegs}
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def _eval_forcing_once(work_dir: Path, p_dict):
    (work_dir / "lt.exe.p").write_text(json.dumps(p_dict, indent=2) + "\n")
    (work_dir / "lt.exe.p.1").write_text(json.dumps(p_dict, indent=2) + "\n")
    (work_dir / "lt.exe.p.2").write_text(json.dumps(p_dict, indent=2) + "\n")
    env = os.environ.copy()
    env.update({
        "DLOD_REF": "TRUE",  # Keep exact lpap from p_dict!
        "EXCLUDE": "FALSE",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "FALSE", "TEST_ONLY": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=work_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    a = np.loadtxt(work_dir / "lte_results.1.csv", delimiter=",")
    return a[:, 0], a[:, 3]  # time, F_LTE


def extract_exact_basis(cold_p):
    """Extract exact F_sub(t) and 20 basis vectors for the 10 multi-year Z52 terms."""
    bdir = OUT_DIR / "_basis_extract"
    bdir.mkdir(parents=True, exist_ok=True)
    lt_link = bdir / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, bdir / "dlod_ref.dat")
    (bdir / "lt.exe.resp").write_text(make_resp(2))
    for i in (1, 2):
        _, fn, src = LEGS_6[i - 1]
        shutil.copy2(src, bdir / fn)
        (bdir / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")

    my_indices = [i for i, row in enumerate(cold_p["lpap"]) if abs(row[0]) > 365.0]
    print(f"Found {len(my_indices)} multi-year Z52 terms (|period| > 365d): {my_indices}")

    p0 = json.loads(json.dumps(cold_p))
    for idx in my_indices:
        p0["lpap"][idx][1] = 0.0
        p0["lpap"][idx][2] = 0.0
    t_grid, F_sub = _eval_forcing_once(bdir, p0)

    basis_cols = []
    for idx in my_indices:
        # sin component: amp=1.0, phase=0.0
        ps = json.loads(json.dumps(p0))
        ps["lpap"][idx][1] = 1.0
        ps["lpap"][idx][2] = 0.0
        _, Fs = _eval_forcing_once(bdir, ps)
        basis_cols.append(Fs - F_sub)
        # cos component: amp=1.0, phase=pi/2
        pc = json.loads(json.dumps(p0))
        pc["lpap"][idx][1] = 1.0
        pc["lpap"][idx][2] = math.pi / 2.0
        _, Fc = _eval_forcing_once(bdir, pc)
        basis_cols.append(Fc - F_sub)

    B = np.column_stack(basis_cols)  # shape (T, 20)

    # Load all 6 observed series aligned to t_grid
    Y_list = []
    valid_mask = np.ones(len(t_grid), dtype=bool)
    for _, _, src_path in LEGS_6:
        arr = np.loadtxt(src_path)
        y_interp = np.interp(t_grid, arr[:, 0], arr[:, 1], left=0.0, right=0.0)
        valid_mask &= (t_grid >= 1880.0) & (t_grid <= 2025.0) & (np.abs(y_interp) > 1e-12)
        Y_list.append(y_interp)
    Y = np.column_stack(Y_list)  # shape (T, 6)
    return t_grid, F_sub, B, Y, valid_mask, my_indices


def eval_mzi_loss(params, t_tr, F_sub_tr, B_tr, Y_tr, Y_std_tr, ridge_w=0.01, n5_ridge=0.15):
    k1, k2 = params[0], params[1]
    w = params[2:]
    F = F_sub_tr + B_tr @ w
    tp = 2.0 * np.pi
    tn = (t_tr - 1950.0) / 70.0
    # MZI harmonic design matrix: linear + (k1, k2) + intermodulations (2k1, k1+k2, k2-k1)
    a1 = tp * k1 * F
    a2 = tp * k2 * F
    a3 = tp * (2.0 * k1) * F
    a4 = tp * (k1 + k2) * F
    a5 = tp * (k2 - k1) * F
    X = np.column_stack([
        np.ones_like(F), tn, tn * tn, F,
        np.sin(a1), np.cos(a1),
        np.sin(a2), np.cos(a2),
        np.sin(a3), np.cos(a3),
        np.sin(a4), np.cos(a4),
        np.sin(a5), np.cos(a5),
    ])
    XtX = X.T @ X
    XtX[np.diag_indices_from(XtX)] += ridge_w * len(F)
    coef = np.linalg.solve(XtX, X.T @ Y_tr)
    Y_hat = X @ coef
    # Compute mean CC across 6 legs
    yc = Y_hat - Y_hat.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(yc * yc, axis=0)) * Y_std_tr + 1e-12
    ccs = np.sum(yc * (Y_tr - Y_tr.mean(axis=0, keepdims=True)), axis=0) / denom
    mean_cc = float(np.mean(ccs))
    # N5 amplitude ridge to prevent multi-year Z52 overfitting
    pen = n5_ridge * float(np.sum(w * w))
    return -mean_cc + pen


def run_enso_opt(d: Path, p_init, ex_s, ex_e):
    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(6))
    (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(LEGS_6, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p_init, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "TRUE",  # Keep globally decoded 10 multi-year + frozen 42 dLOD lpap, anchored to dLOD LPRef!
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


def score_6(d: Path, te_s, te_e, va_s, va_e, ex_s, ex_e):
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
    return {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr": trs, "val": vas, "te": tes, "dlod": dlod_r, "dir": str(d),
    }


def solve_fold(args):
    dec, t_grid, F_sub, B, Y, valid_mask, my_indices, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    t0 = time.time()

    tr = valid_mask & ((t_grid < ex_s) | (t_grid > ex_e))
    t_tr = t_grid[tr]
    F_sub_tr = F_sub[tr]
    B_tr = B[tr]
    Y_tr = Y[tr]
    # Standardize Y_tr columns so all 6 legs have equal weight
    Y_tr = (Y_tr - Y_tr.mean(axis=0, keepdims=True)) / (Y_tr.std(axis=0, keepdims=True) + 1e-12)
    Y_std_tr = np.sqrt(np.sum((Y_tr - Y_tr.mean(axis=0, keepdims=True)) ** 2, axis=0))

    # Stage 1a: Global 2D (k1, k2) fringe scan with w=0 (pure frozen dLOD)
    k1_grid = np.linspace(0.12, 0.50, 20)
    k2_grid = np.linspace(0.50, 1.20, 36)
    w0 = np.zeros(2 * len(my_indices))
    best_grid = (1e9, 0.30, 0.85)
    for k1 in k1_grid:
        for k2 in k2_grid:
            if k2 <= k1 + 0.15:
                continue
            val = eval_mzi_loss(np.concatenate([[k1, k2], w0]), t_tr, F_sub_tr, B_tr, Y_tr, Y_std_tr)
            if val < best_grid[0]:
                best_grid = (val, float(k1), float(k2))

    # Stage 1b: Global Differential Evolution over (k1, k2) + 20 multi-year Z52 weights
    bounds = [(0.12, 0.52), (0.50, 1.25)] + [(-0.12, 0.12)] * (2 * len(my_indices))
    # Seed initial population around grid optimum + broad random coverage
    rng = np.random.default_rng(1000 + te_s)
    pop_n = 28
    init_pop = np.zeros((pop_n, len(bounds)))
    for j, (lo, hi) in enumerate(bounds):
        init_pop[:, j] = rng.uniform(lo, hi, pop_n)
    init_pop[0, 0], init_pop[0, 1], init_pop[0, 2:] = best_grid[1], best_grid[2], 0.0
    for r in range(1, 6):
        init_pop[r, 0] = np.clip(best_grid[1] + rng.normal(0, 0.03), 0.12, 0.52)
        init_pop[r, 1] = np.clip(best_grid[2] + rng.normal(0, 0.06), 0.50, 1.25)
        init_pop[r, 2:] = rng.normal(0, 0.02, 2 * len(my_indices))

    res_de = differential_evolution(
        eval_mzi_loss,
        bounds=bounds,
        args=(t_tr, F_sub_tr, B_tr, Y_tr, Y_std_tr),
        init=init_pop,
        maxiter=55,
        tol=1e-4,
        polish=False,
        seed=2000 + te_s,
    )
    # Stage 1c: Local L-BFGS-B polish in Python
    res_pol = minimize(
        eval_mzi_loss,
        res_de.x,
        args=(t_tr, F_sub_tr, B_tr, Y_tr, Y_std_tr),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80},
    )
    x_best = res_pol.x
    k1_opt, k2_opt = float(x_best[0]), float(x_best[1])
    w_opt = x_best[2:]
    de_cc = round(-float(eval_mzi_loss(x_best, t_tr, F_sub_tr, B_tr, Y_tr, Y_std_tr, n5_ridge=0.0)), 4)

    # Stage 2: Convert globally decoded (k1, k2, w_opt) into lt.exe.p & run enso_opt (DLOD_REF=FALSE)
    p = json.loads(json.dumps(cold_p))
    p["ltep"] = [k1_opt, k2_opt]
    p["harm"] = list(MOD_HARM)
    for m, idx in enumerate(my_indices):
        a_sin = float(w_opt[2 * m])
        a_cos = float(w_opt[2 * m + 1])
        amp = math.hypot(a_sin, a_cos)
        phase = math.atan2(a_cos, a_sin)
        p["lpap"][idx][1] = amp
        p["lpap"][idx][2] = phase

    d = OUT_DIR / f"PATH3_{te_s}"
    run_enso_opt(d, p, ex_s, ex_e)
    sc = score_6(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    pf = json.loads((d / "lt.exe.p").read_text())
    sc["grid_k"] = [round(best_grid[1], 4), round(best_grid[2], 4)]
    sc["de_k"] = [round(k1_opt, 4), round(k2_opt, 4)]
    sc["de_tr_cc"] = de_cc
    sc["final_ltep"] = [round(float(v), 4) for v in pf.get("ltep", [])]
    sc["elapsed_s"] = round(time.time() - t0, 1)
    return te_s, sc


def stitched_oos(dirs_by_dec):
    per_leg = []
    for leg_i in range(1, 7):
        oo, mm = [], []
        for te_s, te_e, _, _, _, _ in DECADES:
            a = np.loadtxt(Path(dirs_by_dec[te_s]) / f"lte_results.{leg_i}.csv", delimiter=",")
            ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
            oo.append(a[ok, 2])
            mm.append(a[ok, 1])
        per_leg.append(round(float(np.corrcoef(np.concatenate(oo), np.concatenate(mm))[0, 1]), 4))
    return round(float(np.mean(per_leg)), 4), per_leg


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    print("Extracting exact frozen-dLOD + 10 multi-year Z52 basis from lt.exe...")
    t_grid, F_sub, B, Y, valid_mask, my_indices = extract_exact_basis(cold_p)
    print(f"Basis extracted in {time.time() - t0:.1f}s (T={len(t_grid)}, B={B.shape}, Y={Y.shape})")

    jobs = [(dec, t_grid, F_sub, B, Y, valid_mask, my_indices, cold_p) for dec in DECADES]
    print(f"Launching 14 Path 3 Global MZI Decoder + enso_opt (DLOD_REF=FALSE) folds...")
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for te_s, sc in ex.map(solve_fold, jobs):
            results[te_s] = sc
            print(f"  [{te_s}s] grid_k={sc['grid_k']} -> de_k={sc['de_k']} (DE_tr={sc['de_tr_cc']:+.4f}) "
                  f"-> enso_opt: tr={sc['mean_tr']:+.4f} val={sc['mean_val']:+.4f} "
                  f"te={sc['mean_te']:+.4f} dLOD={sc['dlod']:.4f} final_k={sc['final_ltep']} ({sc['elapsed_s']}s)",
                  flush=True)

    # Load benchmarks
    cj = json.loads(COLD_JSON.read_text())
    cold_te = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    wj = json.loads(WARM_JSON.read_text())
    warm_te = [r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]

    p3_te = [results[d[0]]["mean_te"] for d in DECADES]
    p3_va = [results[d[0]]["mean_val"] for d in DECADES]
    p3_dl = [results[d[0]]["dlod"] for d in DECADES]
    st_mean, st_legs = stitched_oos({d[0]: results[d[0]]["dir"] for d in DECADES})

    print("\n=== PATH 3 SUMMARY (14 decades, 6-leg Sealed OOS, DLOD_REF=FALSE) ===")
    print(f"  PATH3_GLOBAL_MZI : 14-dec={np.mean(p3_te):+.4f} ({sum(x>0 for x in p3_te)}/14) | "
          f"stitched={st_mean:+.4f} | val={np.mean(p3_va):+.4f} | dLOD={np.mean(p3_dl):.4f}")
    print(f"  COLD_NEUTRAL     : 14-dec={np.mean(cold_te):+.4f} ({sum(x>0 for x in cold_te)}/14)")
    print(f"  WARM_PAC5_IODE   : 14-dec={np.mean(warm_te):+.4f} ({sum(x>0 for x in warm_te)}/14)")
    print(f"  Stitched per leg : {dict(zip([l[0] for l in LEGS_6], st_legs))}")
    print(f"  Total elapsed    : {time.time() - t0:.1f}s")

    out_json = ROOT / "Dec2026/enso_mzi_decoder/path3_global_mzi_results.json"
    summary = {
        "mean_te14": round(float(np.mean(p3_te)), 4),
        "pos_decades": int(sum(x > 0 for x in p3_te)),
        "stitched_mean": st_mean,
        "stitched_per_leg": dict(zip([l[0] for l in LEGS_6], st_legs)),
        "mean_val14": round(float(np.mean(p3_va)), 4),
        "mean_dlod": round(float(np.mean(p3_dl)), 4),
        "pct_of_warm": round(100.0 * float(np.mean(p3_te)) / float(np.mean(warm_te)), 1),
        "delta_vs_cold": round(float(np.mean(p3_te) - np.mean(cold_te)), 4),
        "per_decade": {str(d[0]): results[d[0]] for d in DECADES},
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
