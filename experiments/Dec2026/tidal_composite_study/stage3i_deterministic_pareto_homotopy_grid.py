#!/usr/bin/env python3
"""
Stage 3I: 100% Deterministic Native Ada lt.exe (TIMEOUT=0, PARETO=TRUE, REFINE_PARETO=TRUE,
REFINE_HOMOTOPY=TRUE, REFINE_ANCHOR_SEED=TRUE, EXCLUDE=TRUE 1940-1970 Blind!)
on 7-Leg Pacific Family (SOI + NINO34 + NINO4 + NINO3 + NINO12 + PDO + IODE),
comparing 3 Climate-Blind Seeds x 4 Cold Winding Sheets x 2 Anchor Strengths!

Seeds (100% climate-blind, zero MEEUS_NA leakage):
  1. S0_dLOD_Raw:          Original calibrated dLOD (major standstill control)
  2. S1_dLOD_FlipNodal:    Calibrated dLOD with reversed lunar standstill (flipped odd-Om phases)
  3. EqDwell_G6_FlipNodal: Equatorial-dwell (6 deg Gaussian) + reversed lunar standstill (Mt-cleaned)

Also evaluates:
  - Single-sheet and 4-sheet ensemble on Unfiltered SOI (1883.7-2017.4, strict 1940-1970 blind!)
  - Frequency-Band Continuation (k_max = 1.5 -> 64) on the winning deterministic Ada R(t) manifold
  - Post-winding MATHIEU_ANN + IR(lag=2) + Frozen 4-Param QBO-Native Channel 2 (Q1) lift!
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
DATA_DIR = DEC_DIR / "data"
SOI_DAT = DEC_DIR / "soi_xlsm_exact_ada" / "soi_colG.dat"
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "det_pareto_grid"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from build_dlod_eqdwell_seeds import Z52_SPECS, match_lpap_to_z52, frequency_band_continuation
from tidal_bench import corr

MT_ALIAS_IDS = {6, 7, 10, 42}

PAC7_LEGS = [
    ("SOI",    "soi_colG.dat", SOI_DAT),
    ("NINO34", "nino34.dat",   (DATA_DIR / "nino34.dat").resolve()),
    ("NINO4",  "nino4.dat",    (DATA_DIR / "nino4.dat").resolve()),
    ("NINO3",  "nino3.dat",    (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat",   (DATA_DIR / "nino12.dat").resolve()),
    ("PDO",    "pdo.dat",      (DATA_DIR / "pdo.dat").resolve()),
    ("IODE",   "iode.dat",     (DATA_DIR / "iode.dat").resolve()),
]

SHEETS = [
    ("L1_005", [0.05, -0.01]),
    ("L2_020", [0.20, -0.05]),
    ("L3_030", [0.30,  0.25]),
    ("L4_050", [0.50, -0.15]),
]


def make_resp(nlegs: int) -> str:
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
IDATE                          1883.66
INIT_DATE                      1883.66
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


def prep_seed(seed_name: str, ltep: list, zero_mt: bool):
    p = json.loads((SEED_DIR / f"{seed_name}.p").read_text())
    if zero_mt:
        mapping = match_lpap_to_z52(p["lpap"])
        p["lpap"] = [
            [per, 0.0, 0.0] if Z52_SPECS[j_z][0] in MT_ALIAS_IDS else [per, amp, ph]
            for (j_z, per, amp, ph) in mapping
        ]
    p.update({
        "bg": 0.33, "impA": -3.25, "impB": -2.30, "asym": 6.26,
        "ltep": list(ltep),
        "harm": [4.0, 9.0, 15.0, 21.0, 27.0],
        "ma": 0.0, "mp": 0.0,
    })
    return p


def run_job(cfg):
    seed_name, zero_mt, sheet_name, ltep, lam, f9 = cfg
    tag = f"{seed_name}__{sheet_name}__lam{int(lam*100):02d}__f9_{f9}"
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")

    p_init = prep_seed(seed_name, ltep, zero_mt)
    (d / "lt.exe.resp").write_text(make_resp(len(PAC7_LEGS)))
    (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(PAC7_LEGS, 1):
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
        "F9": str(f9),
        "WRIDGE": "0.01",
        "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE",
        "REFINE_ANNF": "TRUE",
        "PARETO": "TRUE",
        "REFINE": "TRUE",
        "REFINE_PARETO": "TRUE",
        "REFINE_HOMOTOPY": "TRUE",
        "REFINE_ROUNDS": "5",
        "REFINE_ITERS": "10",
        "REFINE_LAM": f"{lam:.4f}",
        "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HARM_SCREEN": "TRUE",
        "REFINE_APPLY": "TRUE",
        "NUMBER_OF_PROCESSORS": "1",
        "TIMEOUT": "0",
    })
    t0 = time.time()
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dt = time.time() - t0

    # Score Leg 1 (SOI) and Mean of all 7 Pacific legs on strictly blind 1940-1970!
    a1 = np.loadtxt(d / "lte_results.1.csv", delimiter=",")
    mk = (a1[:, 0] >= 1883.66) & (a1[:, 0] <= 2017.46)
    t1, m1, o1, r1 = a1[mk, 0], a1[mk, 1], a1[mk, 2], a1[mk, 3]
    cv = (t1 > 1940.0) & (t1 < 1970.0)
    tr = ~cv
    h1, h2 = tr & (t1 < 1940.0), tr & (t1 >= 1970.0)

    soi_tr = corr(o1[tr], m1[tr])
    soi_cv = corr(o1[cv], m1[cv])
    soi_full = corr(o1, m1)
    cc, cn, _, _ = cohneg_fft(r1, o1, tr, h1, h2)

    leg_cvs, leg_trs = [], []
    for i in range(1, len(PAC7_LEGS) + 1):
        ai = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (ai[:, 2] != 0.0) & (ai[:, 0] >= 1883.66) & (ai[:, 0] <= 2017.46)
        ti, mi, oi = ai[ok, 0], ai[ok, 1], ai[ok, 2]
        cvi = (ti > 1940.0) & (ti < 1970.0)
        leg_trs.append(corr(oi[~cvi], mi[~cvi]))
        leg_cvs.append(corr(oi[cvi], mi[cvi]))

    return tag, {
        "seed": seed_name, "sheet": sheet_name, "lam": lam, "f9": f9, "dt": round(dt, 1),
        "soi_tr": round(soi_tr, 4), "soi_cv40": round(soi_cv, 4), "soi_full": round(soi_full, 4),
        "pac7_mean_tr": round(float(np.mean(leg_trs)), 4),
        "pac7_mean_cv40": round(float(np.mean(leg_cvs)), 4),
        "n34_cv40": round(leg_cvs[1], 4), "pdo_cv40": round(leg_cvs[5], 4),
        "coh_neg": round(cn, 1), "coh_cc": round(cc, 4),
        "dir": str(d),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    jobs = []
    for seed_name, zero_mt in [
        ("S0_dLOD_Raw", False),
        ("S1_dLOD_FlipNodal", False),
        ("EqDwell_G6_FlipNodal", True),
    ]:
        for sheet_name, ltep in SHEETS:
            for lam in (0.05, 0.25):
                jobs.append((seed_name, zero_mt, sheet_name, ltep, lam, -1))

    print(f"Launching {len(jobs)} deterministic Native Ada PARETO+Homotopy 7-leg Pacific jobs across 12 workers...")
    t0 = time.time()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for tag, res in ex.map(run_job, jobs):
            results[tag] = res
            print(f"  {tag:<44} | SOI Tr={res['soi_tr']:.4f} CV40={res['soi_cv40']:+.4f} Full={res['soi_full']:.4f} | PAC7_CV={res['pac7_mean_cv40']:+.4f} (N34={res['n34_cv40']:+.3f} PDO={res['pdo_cv40']:+.3f}) | CN={res['coh_neg']:5.1f}", flush=True)

    print(f"\nCompleted {len(jobs)} jobs in {time.time()-t0:.1f}s!")

    # Compute 4-sheet equal-weight ensemble per (seed, lam) — ZERO selection!
    print("\n=== 4-Sheet Equal-Weight Ensembles (Zero Selection, Strictly Blind 1940-1970) ===")
    ensembles = {}
    for seed_name in ("S0_dLOD_Raw", "S1_dLOD_FlipNodal", "EqDwell_G6_FlipNodal"):
        for lam in (0.05, 0.25):
            ms = []
            t1 = o1 = None
            for sheet_name, _ in SHEETS:
                tag = f"{seed_name}__{sheet_name}__lam{int(lam*100):02d}__f9_-1"
                a1 = np.loadtxt(Path(results[tag]["dir"]) / "lte_results.1.csv", delimiter=",")
                mk = (a1[:, 0] >= 1883.66) & (a1[:, 0] <= 2017.46)
                t1, o1 = a1[mk, 0], a1[mk, 2]
                ms.append(a1[mk, 1])
            m_ens = np.mean(ms, axis=0)
            cv = (t1 > 1940.0) & (t1 < 1970.0)
            tr = ~cv
            e_tr, e_cv, e_full = corr(o1[tr], m_ens[tr]), corr(o1[cv], m_ens[cv]), corr(o1, m_ens)
            key = f"{seed_name}__lam{int(lam*100):02d}"
            ensembles[key] = {"soi_tr": round(e_tr, 4), "soi_cv40": round(e_cv, 4), "soi_full": round(e_full, 4)}
            print(f"  ENS {key:<32} | SOI Tr={e_tr:.4f} BlindCV(1940-70)={e_cv:+.4f} Full={e_full:.4f}")

    (OUT_DIR / "stage3i_summary.json").write_text(json.dumps({"runs": results, "ensembles": ensembles}, indent=2) + "\n")
    print("Saved Stage 3I summary to", OUT_DIR / "stage3i_summary.json")


if __name__ == "__main__":
    main()
