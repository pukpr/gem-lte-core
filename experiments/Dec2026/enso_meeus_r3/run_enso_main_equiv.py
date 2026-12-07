#!/usr/bin/env python3
"""
Replicate soi_fit.xlsm `main` (R > 0.70 RAW, zero boxcar) on Dec2026/enso.dat in Ada lt.exe
===========================================================================================
Key discoveries from soi_fit.xlsm `main`:
  1. main Col G == Dec2026/enso.dat (corr = 0.9999991), shifted -2..-3 mo vs R^3 (2) Col G.
  2. main Col T = S503 (H2 = H3 = 0 -> ZERO boxcar filtering, LTE_LEAD = +3!).
  3. main uses NM = 6 high-wavenumber windings (accommodating sharp noisy excursions!)
     and B1 = B2 = 0, IMPULSE_BG = 0.85086, IMPULSE_DC = 0, IMPULSE_SIN_POW = 366.53.

Tests in Ada ./lt.exe (besk=0, TREND=FALSE, ZERO boxcar filtering):
  - M1: EXT_TIDE_FILE = main Col O, NM=6, LTE_LEAD=+3 (exact Excel main replication check)
  - M2: Analytic TIDES=MEEUS_R3, NM=6, LTE_LEAD=+3, zero-shot (R^3 (2) manifold)
  - M3: Analytic TIDES=MEEUS_R3, NM=6, LTE_LEAD=+3, REFINE=TRUE (1880-2000 train, 2000-2017.6 HO)
  - M4: Analytic TIDES=MEEUS_R3, NM=6, LTE_LEAD=+2, REFINE=TRUE
  - M5: Analytic TIDES=MEEUS_R3, NM=6, LTE_LEAD=+3, main IIR_AR2 params, REFINE=TRUE
  - M6: Analytic TIDES=MEEUS_R3, NM=6, LTE_LEAD=+3, main IIR_AR2 params + 10 rounds deep REFINE
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())
CLEAN_DAT = BASE / "enso_clean.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri3(y):
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    return np.convolve(np.pad(y, 1, mode="edge"), w, mode="valid")[:len(y)]


def run_case(name: str, tides: str, ext_file: Path, lte_lead: int,
             use_main_imp: bool, nm: int, ltep_init: list, refine: bool,
             wridge: float = 0.0, rounds: int = 8, iters: int = 15, timeout: int = 45):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(CLEAN_DAT, run_dir / CLEAN_DAT.name)
    if ext_file is not None:
        shutil.copy2(ext_file, run_dir / ext_file.name)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["init"] = 0.0
    if use_main_imp:
        p["delB"] = float(MAIN_PARAMS["impulsePhase"])
        p["asym"] = float(MAIN_PARAMS["impulseAmp"])
        p["year"] = 0.0
    p["ltep"] = [float(v) for v in ltep_init[:nm]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    if use_main_imp:
        imp_bg  = float(MAIN_PARAMS["ImpulseBG"])
        imp_dc  = 0.0
        imp_pow = float(MAIN_PARAMS["impulseWidth"])
        fir1, fir2 = 0.0, 0.0
        yr_pert = 0.00803700
    else:
        imp_bg  = 0.815510093711267
        imp_dc  = 0.006999889325622
        imp_pow = 296.0176965134756
        fir1, fir2 = -0.391193827288136, -0.197052805498931
        yr_pert = 0.00803700

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "1"',
        f"NM                             {nm}",
        f"YEAR                           {yr_pert:.8f}",
        f"DECAY                          48.0",
        f"DTW                            3",
        f"IDATE                          1880.25",
        f"INIT_DATE                      1880.25",
        f"STRICT_IDATE                   TRUE",
        f"THRESHOLD_ACTION               CATCHUP",
        f"PART                           FALSE",
        f"FILTER                         0.0",
        f"JERK                           0.0",
        f"LEGS                           1",
        f"LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  {CLEAN_DAT.name}",
        f"TIDES                          {tides}",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         {wridge:.6f}",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     {imp_bg:.12f}",
        f"IMPULSE_DC                     {imp_dc:.12f}",
        f"IMPULSE_SIN_POW                {imp_pow:.12f}",
        f"INPUT_FIR1                     {fir1:.12f}",
        f"INPUT_FIR2                     {fir2:.12f}",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    1880.2500",
        f"TRAIN_END                      2000.0000",
        f"EXCLUDE                        FALSE",
    ]
    if ext_file is not None:
        lines.append(f"EXT_TIDE_FILE                  {ext_file.name}")
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": str(timeout),
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr   = (tm >= 1880.25) & (tm < 2000.0)
    m_tr00 = (tm >= 1900.0)  & (tm < 2000.0)
    m_tr50 = (tm >= 1950.0)  & (tm < 2000.0)
    m_ho   = (tm >= 2000.0)  & (tm <= 2017.6)
    m_all  = (tm >= 1880.25) & (tm <= 2017.6)

    obs_t3 = tri3(obs); mod_t3 = tri3(mod)
    return {
        "TR80_raw": corr(obs[m_tr], mod[m_tr]),
        "TR80_t3":  corr(obs_t3[m_tr], mod_t3[m_tr]),
        "TR00_raw": corr(obs[m_tr00], mod[m_tr00]),
        "TR50_raw": corr(obs[m_tr50], mod[m_tr50]),
        "HO_raw":   corr(obs[m_ho], mod[m_ho]),
        "HO_t3":    corr(obs_t3[m_ho], mod_t3[m_ho]),
        "ALL_raw":  corr(obs[m_all], mod[m_all]),
    }


def main():
    # Write main Col O external tide file for M1 reference check
    dm = np.load(MAIN_NPZ)
    Fm, Om = dm["F"], dm["O"]
    km = np.isfinite(Fm) & np.isfinite(Om)
    ext_main_O = BASE / "main_colO.dat"
    with open(ext_main_O, "w") as fh:
        for t, o in zip(Fm[km], Om[km]):
            fh.write(f"{t:.7f}\t{o:.10f}\n")

    # Convert main's 6 winding k values (Excel sin(k*R) -> Ada sin(2*pi*k_ada*R))
    k_main_ada = [w[1] / (2.0 * math.pi) for w in MAIN_PARAMS["windings_BCD"]]
    print("Main 6 Ada wavenumbers:", [round(k, 3) for k in k_main_ada])

    # Also a 6-winding set scaled for MEEUS_R3 manifold
    k_r3_6 = [1.816, 6.443, 18.14, 22.62, 54.61, 120.0]

    cases = [
        ("M1_EXT_MAIN_O_ZS",   dict(tides="MEEUS_R3", ext_file=ext_main_O, lte_lead=3, use_main_imp=True,  nm=6, ltep_init=k_main_ada, refine=False, wridge=0.0)),
        ("M2_EXT_MAIN_O_REF",  dict(tides="MEEUS_R3", ext_file=ext_main_O, lte_lead=3, use_main_imp=True,  nm=6, ltep_init=k_main_ada, refine=True,  wridge=0.0, rounds=4, iters=10)),
        ("M3_MEEUS_L3_NM6_ZS", dict(tides="MEEUS_R3", ext_file=None,       lte_lead=3, use_main_imp=False, nm=6, ltep_init=k_r3_6,     refine=False, wridge=0.0)),
        ("M4_MEEUS_L3_NM6_R",  dict(tides="MEEUS_R3", ext_file=None,       lte_lead=3, use_main_imp=False, nm=6, ltep_init=k_r3_6,     refine=True,  wridge=0.0, rounds=8, iters=15)),
        ("M5_MEEUS_L2_NM6_R",  dict(tides="MEEUS_R3", ext_file=None,       lte_lead=2, use_main_imp=False, nm=6, ltep_init=k_r3_6,     refine=True,  wridge=0.0, rounds=8, iters=15)),
        ("M6_MEEUS_MAINIMP_R", dict(tides="MEEUS_R3", ext_file=None,       lte_lead=3, use_main_imp=True,  nm=6, ltep_init=k_main_ada, refine=True,  wridge=0.0, rounds=10, iters=15)),
    ]

    hdr = f"{'Case':20s} | {'TR80_raw':>8s} {'TR80_t3':>8s} {'TR00_raw':>8s} {'TR50_raw':>8s} | {'HO_raw':>8s} {'HO_t3':>8s} | {'ALL_raw':>8s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    res = {}
    for nm, kw in cases:
        r = run_case(nm, **kw)
        res[nm] = r
        print(f"{nm:20s} | {r['TR80_raw']:+8.4f} {r['TR80_t3']:+8.4f} {r['TR00_raw']:+8.4f} {r['TR50_raw']:+8.4f} | "
              f"{r['HO_raw']:+8.4f} {r['HO_t3']:+8.4f} | {r['ALL_raw']:+8.4f}")

    out_path = BASE / "enso_main_equiv_results.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
