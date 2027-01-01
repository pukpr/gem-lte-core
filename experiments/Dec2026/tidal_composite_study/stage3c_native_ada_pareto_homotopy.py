#!/usr/bin/env python3
"""
Stage 3C: Native Ada lt.exe (enso_opt) with TIDES=POLY, POLY_TIER=Z52,
PARETO=TRUE, REFINE_PARETO=TRUE, REFINE_HOMOTOPY=TRUE, IIR_AR2=TRUE,
EXCLUDE=TRUE (1940-1970 strictly held out!), starting 100% from climate-blind
dwell-adjusted, standstill-reversed dLOD (EqDwell_G6_FlipNodal, Mt-cleaned).

Runs 3 configurations (each 90s across 14 cores) and then applies
Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64) on the resulting
Ada R(t) manifold!
"""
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
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "native_ada"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from build_dlod_eqdwell_seeds import (
    Z52_SPECS, match_lpap_to_z52, frequency_band_continuation
)
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, integrate_ada_ar2, corr

N_PROC = min(14, os.cpu_count() or 4)
MT_ALIAS_IDS = {6, 7, 10, 42}  # 120-yr annual-alias artifact (Mt 9.133d, Mt_nod, 2D+Mp, Mt_2n)


def clean_seed_p(seed_name: str, zero_mt: bool = True, zero_long: bool = True):
    p = json.loads((SEED_DIR / f"{seed_name}.p").read_text())
    mapping = match_lpap_to_z52(p["lpap"])
    new_lpap = []
    for (j_z, per, amp, ph) in mapping:
        cid = Z52_SPECS[j_z][0]
        if zero_mt and cid in MT_ALIAS_IDS:
            new_lpap.append([per, 0.0, 0.0])
        elif zero_long and abs(per) > 60.0:
            new_lpap.append([per, 0.0, 0.0])
        else:
            new_lpap.append([per, amp, ph])
    p["lpap"] = new_lpap
    p["ltep"] = [0.70, 1.90]
    p["harm"] = [3.0, 6.0, 11.0, 14.0, 23.0, 29.0]
    p["bg"] = 0.33
    p["impA"] = -3.25
    p["impB"] = -2.30
    p["asym"] = 6.26
    p["ma"] = 0.010
    p["mp"] = 0.005036
    return p


def make_resp(nlegs: int, cli_file: str | None = None, nm: int = 2) -> str:
    lines = [
        "-FSTART                        0.1",
        "FLIP                           0.0015",
        "SPREAD_MIN                     0.000001",
        "SPREAD_MAX                     0.45",
        "MAXH                           30",
        'NH                             "1 1 1 1 1 1"',
        f"NM                             {nm}",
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


def run_one_ada(tag: str, p_init: dict, legs: list[tuple[str, Path]],
                timeout_s: int = 75, refine_lam: float = 0.0, use_ar2: bool = True):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    (d / "dlod3.dat").symlink_to(DLOD3)
    if not (d.parent / "dlod3.dat").exists():
        (d.parent / "dlod3.dat").symlink_to(DLOD3)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")

    nlegs = len(legs)
    if nlegs == 1:
        fn, src = legs[0]
        shutil.copy2(src, d / fn)
        (d / "lt.exe.resp").write_text(make_resp(1, fn, nm=len(p_init["ltep"])))
        (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
    else:
        (d / "lt.exe.resp").write_text(make_resp(nlegs, None, nm=len(p_init["ltep"])))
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
        "IIR_AR2": "TRUE" if use_ar2 else "FALSE",
        "LTE_LEAD": "-3",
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
        "NUMBER_OF_PROCESSORS": str(N_PROC),
    })
    t0 = time.time()
    proc = subprocess.run(
        "ulimit -s unlimited && ./lt.exe",
        shell=True, cwd=d, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (d / "ada_search.log").write_text(proc.stdout)
    dt = time.time() - t0

    # Clean TEST_ONLY dump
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

    r_ada_tr = corr(dat_c[m_tr], mod_c[m_tr])
    r_ada_cv = corr(dat_c[m_cv], mod_c[m_cv])
    r_ada_full = corr(dat_c, mod_c)
    cc, cn, _, _ = cohneg_fft(r_c, dat_c, m_tr, m_h1, m_h2)

    # Also apply Slow-to-Fast Frequency-Band Continuation on the Ada R(t) manifold!
    ks7, hist7 = frequency_band_continuation(r_c, dat_c, m_tr, m_cv)
    r7_tr, r7_cv = hist7[-1][2], hist7[-1][3]
    print(f"[{tag}] ({dt:4.1f}s) Native Ada: Tr={r_ada_tr:.4f} BlindCV={r_ada_cv:+.4f} Full={r_ada_full:.4f} | CohNeg={cn:5.1f} CC={cc:+.3f} | BandCont7w: Tr={r7_tr:.4f} BlindCV={r7_cv:+.4f}")
    return {
        "tag": tag, "elapsed_s": round(dt, 1),
        "native_tr": round(r_ada_tr, 4), "native_cv40": round(r_ada_cv, 4), "native_full": round(r_ada_full, 4),
        "coh_neg": round(cn, 1), "coh_cc": round(cc, 4),
        "bandcont7w_tr": round(r7_tr, 4), "bandcont7w_cv40": round(r7_cv, 4),
        "ks7": [round(x, 4) for x in ks7],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_eq = clean_seed_p("EqDwell_G6_FlipNodal", zero_mt=True, zero_long=True)
    p_zn = clean_seed_p("Zonal_dLOD_FlipNodal", zero_mt=True, zero_long=True)

    res = {}
    res["Ada_1Leg_EqDwell_AR2"] = run_one_ada(
        "Ada_1Leg_EqDwell_AR2", p_eq, [("soi_colG.dat", SOI_DAT)], timeout_s=75, refine_lam=0.0, use_ar2=True
    )
    res["Ada_2Leg_EqDwell_AR2"] = run_one_ada(
        "Ada_2Leg_EqDwell_AR2", p_eq, [("soi_colG.dat", SOI_DAT), ("nino34.dat", N34_DAT)], timeout_s=75, refine_lam=0.0, use_ar2=True
    )
    res["Ada_2Leg_ZonalFlip_AR2"] = run_one_ada(
        "Ada_2Leg_ZonalFlip_AR2", p_zn, [("soi_colG.dat", SOI_DAT), ("nino34.dat", N34_DAT)], timeout_s=75, refine_lam=0.0, use_ar2=True
    )
    (OUT_DIR / "native_ada_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print("\nSaved Native Ada summary to", OUT_DIR / "native_ada_summary.json")


if __name__ == "__main__":
    main()
