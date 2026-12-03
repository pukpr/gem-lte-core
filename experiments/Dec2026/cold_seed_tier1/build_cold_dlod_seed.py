#!/usr/bin/env python3
"""Build a 100% climate-blind, solid-Earth dLOD-only Z52 cold seed (`cold_dlod_z52.p`).

Extracts the exact 42 sub-annual sin/cos basis vectors of `TIDES=POLY, POLY_TIER=Z52`
directly from `enso_opt` (`TEST_ONLY=TRUE`), solves closed-form ridge OLS strictly against
solid-Earth `dlod_ref.dat` (ZERO climate observations ever touched!), sets the 10 multi-year
nodal/perigee terms to neutral (amp=0.01, phase=0.0), and wipes ALL climate-specific scalars
to neutral constants identical across all climate families.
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
OUT_DIR = ROOT / "Dec2026/cold_seed_tier1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if not (OUT_DIR / "dlod3.dat").exists():
    (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_gauges4/dlod_ref.dat"
TMPL = json.loads((ROOT / "Dec2026/baltic_gauges4/lt.exe.p").read_text())
PERS = [r[0] for r in TMPL["lpap"]]
SUB_IDX = [j for j, P in enumerate(PERS) if abs(P) < 400.0]

RESP_TXT = """-FSTART                        0.1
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
LEGS                           1
LEG_WINDINGS                   FALSE
CLIMATE_INDEX                  dummy.dat
TIDES                          POLY
POLY_TIER                      Z52
"""

BASE_ENV = os.environ.copy()
BASE_ENV.update({
    "EXCLUDE": "FALSE", "TRAIN_START": "1880.0", "TRAIN_END": "2025.0",
    "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0", "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
    "MATHIEU_ANN": "TRUE", "REFINE": "FALSE", "TEST_ONLY": "TRUE",
    "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
})


def make_blank_p():
    p = {k: 0.0 for k, v in TMPL.items() if isinstance(v, (int, float))}
    p.update({"bg": 0.20, "impA": -1.0, "impB": -1.0, "asym": 1.0, "besk": 0.20, "annF": 1.0})
    p["lpap"] = [[P, 0.0, 0.0] for P in PERS]
    p["ltep"] = [0.05, -0.01]
    p["harm"] = [4.0, 9.0, 15.0, 21.0, 27.0]
    return p


def eval_basis(args):
    j, phase, tag = args
    d = Path(f"/tmp/cold_z52_basis/{tag}")
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    # Dummy non-constant climate file (never used for fitting, only for TEST_ONLY runner)
    ts = np.arange(1880.0, 2025.0, 1.0 / 12.0)
    np.savetxt(d / "dummy.dat", np.column_stack([ts, np.sin(2 * np.pi * ts / 3.7)]), fmt="%.6f %.6f")
    (d / "lt.exe.resp").write_text(RESP_TXT)
    p = make_blank_p()
    p["lpap"][j] = [PERS[j], 1.0, phase]
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=BASE_ENV,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    shutil.rmtree(d)
    return tag, dl[:, 2], dl[:, 1], dl[:, 0]


if __name__ == "__main__":
    t0 = time.time()
    Path("/tmp/cold_z52_basis").mkdir(parents=True, exist_ok=True)
    if not Path("/tmp/cold_z52_basis/dlod3.dat").exists():
        Path("/tmp/cold_z52_basis/dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

    jobs = []
    for j in SUB_IDX:
        jobs.append((j, 0.0, f"j{j:02d}_sin"))
        jobs.append((j, float(np.pi / 2.0), f"j{j:02d}_cos"))

    print(f"Extracting {len(jobs)} exact Z52 sub-annual basis vectors from enso_opt (14 workers)...", flush=True)
    cols = {}
    t_yr = y_obs = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for tag, mod_col, obs_col, yr_col in ex.map(eval_basis, jobs):
            cols[tag] = mod_col
            if t_yr is None:
                t_yr, y_obs = yr_col, obs_col

    ok = np.isfinite(y_obs) & (t_yr >= 1962.0)
    y = y_obs[ok] - np.mean(y_obs[ok])
    X = np.column_stack([
        cols[f"j{j:02d}_{kind}"][ok] - np.mean(cols[f"j{j:02d}_{kind}"][ok])
        for j in SUB_IDX for kind in ("sin", "cos")
    ])
    # Gentle ridge OLS strictly on solid-Earth dLOD
    beta = np.linalg.solve(X.T @ X + 1.0 * np.eye(X.shape[1]), X.T @ y)
    pred = X @ beta
    ols_cc = float(np.corrcoef(y, pred)[0, 1])
    print(f"Pure solid-Earth dLOD OLS CC = {ols_cc:+.4f} ({time.time() - t0:.1f}s)", flush=True)

    p_cold = make_blank_p()
    for j in range(len(PERS)):
        p_cold["lpap"][j] = [PERS[j], 0.01, 0.0]  # neutral for multi-year terms
    for k, j in enumerate(SUB_IDX):
        cs, cc = float(beta[2 * k]), float(beta[2 * k + 1])
        amp = float(np.hypot(cs, cc))
        phi = float(np.arctan2(cc, cs))
        p_cold["lpap"][j] = [PERS[j], amp, phi]

    out_p = OUT_DIR / "cold_dlod_z52.p"
    out_p.write_text(json.dumps(p_cold, indent=2) + "\n")

    # Verify inside enso_opt
    dv = Path("/tmp/cold_z52_basis/verify")
    if dv.exists():
        shutil.rmtree(dv)
    dv.mkdir(parents=True)
    (dv / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, dv / "dlod_ref.dat")
    ts = np.arange(1880.0, 2025.0, 1.0 / 12.0)
    np.savetxt(dv / "dummy.dat", np.column_stack([ts, np.sin(2 * np.pi * ts / 3.7)]), fmt="%.6f %.6f")
    (dv / "lt.exe.resp").write_text(RESP_TXT)
    shutil.copy2(out_p, dv / "lt.exe.p")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=dv, env=BASE_ENV,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dl = np.loadtxt(dv / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    ver_cc = float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])
    shutil.rmtree("/tmp/cold_z52_basis")
    print(f"Verified enso_opt dLOD CC = {ver_cc:+.4f}. Saved: {out_p}", flush=True)
