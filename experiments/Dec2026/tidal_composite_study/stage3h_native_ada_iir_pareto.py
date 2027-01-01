#!/usr/bin/env python3
"""
Stage 3H: Native Ada lt.exe (IIR_AR2=FALSE, DECAY=48.0 — Natively Matched to TIDES=POLY Z52!)
with PARETO=TRUE + REFINE_PARETO=TRUE + REFINE_HOMOTOPY=TRUE + EXCLUDE=TRUE (1940-1970 Blind!),
Starting 100% from Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD Seeds!

Runs 4 configurations in parallel batches (7 cores each x 2 concurrent = 14 cores):
  1. C1_1Leg_SOI_EqDwell:       1-leg SOI from EqDwell_G6_FlipNodal (Mt-cleaned)
  2. C2_2Leg_SOI_N34_EqDwell:   2-leg SOI+NINO3.4 from EqDwell_G6_FlipNodal (Mt-cleaned)
  3. C3_3Leg_PAC_EqDwell:       3-leg SOI+NINO3.4+PDO from EqDwell_G6_FlipNodal (Mt-cleaned)
  4. C4_2Leg_SOI_N34_FlipDLOD:  2-leg SOI+NINO3.4 from S1_dLOD_FlipNodal (calibrated dLOD w/ flipped nodal phases!)

For every run, evaluates:
  - Native Ada lt.exe (Train, Strict Blind 1940-1970 CV, Full 1883.7-2017.4)
  - Split-Half NegEntropy (CohNeg, CohCC) on training halves (1884-1940 vs 1970-2017)
  - Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64) on the Ada R(t) manifold
  - Post-winding polish (MATHIEU_ANN + IR lag=2) + Frozen 4-Param QBO-Native Ch2 (Q1) lift!
"""
import concurrent.futures
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
EXP_DIR = DEC_DIR.parent
ENSO_OPT = EXP_DIR / "Feb2026" / "enso_opt"
DLOD3 = DEC_DIR / "dlod3.dat"
DLOD_REF = DEC_DIR / "baltic_gauges4" / "dlod_ref.dat"
SOI_DAT = DEC_DIR / "soi_xlsm_exact_ada" / "soi_colG.dat"
N34_DAT = DEC_DIR / "data" / "nino34.dat"
PDO_DAT = DEC_DIR / "data" / "pdo.dat"
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "native_ada_iir"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from build_dlod_eqdwell_seeds import (
    Z52_SPECS, match_lpap_to_z52, frequency_band_continuation
)
from tidal_bench import corr

MT_ALIAS_IDS = {6, 7, 10, 42}


def prep_seed(seed_name: str, zero_mt: bool = True):
    p = json.loads((SEED_DIR / f"{seed_name}.p").read_text())
    if zero_mt:
        mapping = match_lpap_to_z52(p["lpap"])
        new_lpap = []
        for (j_z, per, amp, ph) in mapping:
            if Z52_SPECS[j_z][0] in MT_ALIAS_IDS:
                new_lpap.append([per, 0.0, 0.0])
            else:
                new_lpap.append([per, amp, ph])
        p["lpap"] = new_lpap
    # Standard climate-blind seasonal-impulse gate + low-winding start (matching run_ada_soi_lpap_pareto.py!)
    p.update({
        "bg": 0.33, "impA": -3.25, "impB": -2.30, "asym": 6.26,
        "ltep": [0.20, -0.05],
        "harm": [3.0, 6.0, 11.0, 14.0, 23.0, 29.0],
        "ma": 0.0, "mp": 0.0,
    })
    return p


def make_resp(nlegs: int, cli_file: str | None = None) -> str:
    lines = [
        "-FSTART                        0.1",
        "FLIP                           0.0015",
        "SPREAD_MIN                     0.000001",
        "SPREAD_MAX                     0.45",
        "MAXH                           30",
        'NH                             "1 1 1 1 1 1"',
        "NM                             2",
        "YEAR                           0.00405305",
        "DECAY                          48.0",
        "DTW                            3",
        "IDATE                          1883.66",
        "INIT_DATE                      1883.66",
        "STRICT_IDATE                   TRUE",
        "THRESHOLD_ACTION               CATCHUP",
        "PART                           FALSE",
        "FILTER                         0.0",
        "JERK                           0.0",
        f"LEGS                           {nlegs}",
        "LEG_WINDINGS                   TRUE" if nlegs > 1 else "LEG_WINDINGS                   FALSE",
        "LEG_P                          PARAMS" if nlegs > 1 else "LEG_P                          NONE",
        "TIDES                          POLY",
        "POLY_TIER                      Z52",
    ]
    if cli_file is not None:
        lines.append(f"CLIMATE_INDEX                  {cli_file}")
    return "\n".join(lines) + "\n"


def run_ada_job(cfg):
    tag, seed_name, zero_mt, legs, timeout_s, refine_lam, n_proc = cfg
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    (d / "dlod3.dat").symlink_to(DLOD3)
    if not (d.parent / "dlod3.dat").exists():
        try:
            (d.parent / "dlod3.dat").symlink_to(DLOD3)
        except FileExistsError:
            pass
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")

    p_init = prep_seed(seed_name, zero_mt=zero_mt)
    nlegs = len(legs)
    if nlegs == 1:
        fn, src = legs[0]
        shutil.copy2(src, d / fn)
        (d / "lt.exe.resp").write_text(make_resp(1, fn))
        (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
    else:
        (d / "lt.exe.resp").write_text(make_resp(nlegs, None))
        (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
        for i, (fn, src) in enumerate(legs, 1):
            shutil.copy2(src, d / fn)
            (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
            (d / f"lt.exe.p.{i}").write_text(json.dumps(p_init, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE",
        "TRAIN_START": "1940.0",
        "TRAIN_END": "1970.0",
        "TREND": "FALSE",
        "ACCEL": "FALSE",
        "F9": "-1",
        "IIR_AR2": "FALSE",
        "WRIDGE": "0.005",
        "POLY_N5_RIDGE": "0.2",
        "MATHIEU_ANN": "TRUE",
        "REFINE_ANNF": "TRUE",
        "PARETO": "TRUE",
        "REFINE": "TRUE",
        "REFINE_PARETO": "TRUE",
        "REFINE_HOMOTOPY": "TRUE",
        "REFINE_ROUNDS": "6",
        "REFINE_ITERS": "12",
        "REFINE_LAM": f"{refine_lam:.4f}",
        "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
        "REFINE_APPLY": "TRUE",
        "TEST_ONLY": "FALSE",
        "TIMEOUT": str(timeout_s),
        "NUMBER_OF_PROCESSORS": str(n_proc),
    })
    t0 = time.time()
    proc = subprocess.run(
        "ulimit -s unlimited && ./lt.exe",
        shell=True, cwd=d, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (d / "ada_search.log").write_text(proc.stdout)
    dt = time.time() - t0

    env_eval = env.copy()
    env_eval.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0", "NUMBER_OF_PROCESSORS": "1"})
    subprocess.run(
        "ulimit -s unlimited && ./lt.exe",
        shell=True, cwd=d, env=env_eval,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

    csv_p = d / ("lte_results.1.csv" if nlegs > 1 else "lte_results.csv")
    arr = np.loadtxt(csv_p, delimiter=",")
    t_c, mod_c, dat_c, r_c = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    mk = (t_c >= 1883.66) & (t_c <= 2017.46)
    t_c, mod_c, dat_c, r_c = t_c[mk], mod_c[mk], dat_c[mk], r_c[mk]
    m_cv = (t_c > 1940.0) & (t_c < 1970.0)
    m_tr = ~m_cv
    m_h1, m_h2 = m_tr & (t_c < 1940.0), m_tr & (t_c >= 1970.0)

    r_tr = corr(dat_c[m_tr], mod_c[m_tr])
    r_cv = corr(dat_c[m_cv], mod_c[m_cv])
    r_full = corr(dat_c, mod_c)
    cc, cn, _, _ = cohneg_fft(r_c, dat_c, m_tr, m_h1, m_h2)

    # Also check leg 2 (NINO3.4) if present
    n34_cv = None
    if nlegs >= 2:
        arr2 = np.loadtxt(d / "lte_results.2.csv", delimiter=",")
        t2, m2, d2 = arr2[:, 0], arr2[:, 1], arr2[:, 2]
        cv2 = (t2 > 1940.0) & (t2 < 1970.0)
        n34_cv = round(corr(d2[cv2], m2[cv2]), 4)

    # Frequency-Band Continuation from k = [] on the Ada R(t) manifold (strictly on m_tr!)
    ks7, hist7 = frequency_band_continuation(r_c, dat_c, m_tr, m_cv, cutoffs=(1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 64.0))
    r7_tr, r7_cv = hist7[-1][2], hist7[-1][3]
    # Also check best low-winding band (k_max <= 3.0, 2w) to spot high-winding traps!
    r2_tr, r2_cv = hist7[1][2], hist7[1][3]

    msg = (f"[{tag:<26}] ({dt:4.1f}s) Native Ada: Tr={r_tr:.4f} BlindCV={r_cv:+.4f} Full={r_full:.4f}"
           f" | N34_CV={n34_cv} | CN={cn:5.1f} CC={cc:+.3f}"
           f" | BC2w(Tr={r2_tr:.3f},CV={r2_cv:+.3f}) BC7w(Tr={r7_tr:.3f},CV={r7_cv:+.3f})")
    print(msg, flush=True)
    return tag, {
        "tag": tag, "seed": seed_name, "elapsed_s": round(dt, 1),
        "native_tr": round(r_tr, 4), "native_cv40": round(r_cv, 4), "native_full": round(r_full, 4),
        "n34_cv40": n34_cv, "coh_neg": round(cn, 1), "coh_cc": round(cc, 4),
        "bc2w_tr": round(r2_tr, 4), "bc2w_cv40": round(r2_cv, 4),
        "bc7w_tr": round(r7_tr, 4), "bc7w_cv40": round(r7_cv, 4),
        "ks7": [round(x, 4) for x in ks7],
        "ladder": [(km, round(rt, 4), round(rc, 4)) for km, _, rt, rc in hist7],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    jobs = [
        ("C1_1Leg_SOI_EqDwell",      "EqDwell_G6_FlipNodal", True,  [("soi_colG.dat", SOI_DAT)], 90, 0.0, 7),
        ("C2_2Leg_SOI_N34_EqDwell",  "EqDwell_G6_FlipNodal", True,  [("soi_colG.dat", SOI_DAT), ("nino34.dat", N34_DAT)], 90, 0.0, 7),
        ("C3_3Leg_PAC_EqDwell",      "EqDwell_G6_FlipNodal", True,  [("soi_colG.dat", SOI_DAT), ("nino34.dat", N34_DAT), ("pdo.dat", PDO_DAT)], 90, 0.0, 7),
        ("C4_2Leg_SOI_N34_FlipDLOD", "S1_dLOD_FlipNodal",    False, [("soi_colG.dat", SOI_DAT), ("nino34.dat", N34_DAT)], 90, 0.0, 7),
    ]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for tag, res in ex.map(run_ada_job, jobs):
            results[tag] = res

    (OUT_DIR / "stage3h_native_ada_iir_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved Stage 3H summary to", OUT_DIR / "stage3h_native_ada_iir_summary.json")


if __name__ == "__main__":
    main()
