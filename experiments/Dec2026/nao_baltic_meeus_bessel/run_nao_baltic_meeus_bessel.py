#!/usr/bin/env python3
"""
Post-Bessel Manifold Test for TIDES=MEEUS_R3 on NAO + Baltic MSL (baltic_3pt_na.dat)
====================================================================================
Tests whether TIDES=MEEUS_R3 supports the same post-Bessel manifold (besk ~ 0.20,
standard impulse + Coulomb IIR + NM=3 + NH="1 1 1 1 1 1 1" + native CW) used in
the dLOD NAO/Baltic experiments, comparing:
  1. D1_dLOD_Z52_PostBessel_Full   (1880-2025 full fit)
  2. M1_MEEUS_R3_PostBessel_Full   (1880-2025 full fit, besk active)
  3. M3_MEEUS_R3_NoBessel_Full     (1880-2025 full fit, besk=0 ablation)
  4. D2_dLOD_Z52_PostBessel_HO2000 (Train 1880-2000 -> Holdout 2000-2025)
  5. M2_MEEUS_R3_PostBessel_HO2000 (Train 1880-2000 -> Holdout 2000-2025)
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
SRC_NB = ROOT / "Dec2026/nao_baltic"
DLOD3 = ROOT / "Dec2026/dlod3.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/nao_baltic_meeus_bessel"

LEGS = [
    ("NAO",       ROOT / "Dec2026/data/nao.dat",           "nao.dat"),
    ("BALTIC_NA", ROOT / "Dec2026/data/baltic_3pt_na.dat", "baltic_3pt_na.dat"),
]


def run_case(tag: str, tides_mode: str, holdout_2000: bool, zero_besk: bool = False, timeout: int = 25):
    wd = OUT_DIR / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    for idx, (_, src, fname) in enumerate(LEGS, 1):
        shutil.copy2(src, wd / fname)
        (wd / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {fname}\n")

    p = json.loads((SRC_NB / "lt.exe.p").read_text())
    if zero_besk:
        p["besk"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for idx in [1, 2]:
        pi = json.loads((SRC_NB / f"lt.exe.p.{idx}").read_text())
        if zero_besk:
            pi["besk"] = 0.0
        (wd / f"lt.exe.p.{idx}").write_text(json.dumps(pi, indent=2) + "\n")

    tides_lines = (
        "TIDES                          MEEUS_R3\n"
        if tides_mode == "MEEUS_R3"
        else "TIDES                          POLY\nPOLY_TIER                      Z52\n"
    )
    ho_lines = (
        "TRAIN_START                    1880.0\nTRAIN_END                      2000.0\nEXCLUDE                        FALSE\n"
        if holdout_2000 else ""
    )

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1 1 1"
NM                             3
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
LEGS                           2
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
{tides_lines}DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             1
WRIDGE                         0.002
{ho_lines}"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "NUMBER_OF_PROCESSORS": "4",
        "MATHIEU_ANN": "TRUE",
        "REFINE": "TRUE",
        "REFINE_ROUNDS": "4",
        "REFINE_ITERS": "10",
        "REFINE_LAM": "0.02",
        "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
        "TEST_ONLY": "FALSE",
        "TIMEOUT": str(timeout),
    })
    if zero_besk:
        env["LOCK_BESK"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    # Deterministic evaluation pass
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    p_fin = json.loads((wd / "lt.exe.p").read_text())
    out = {"besk": round(float(p_fin["besk"]), 5), "per_leg": {}}
    for idx, (name, _, _) in enumerate(LEGS, 1):
        a = np.loadtxt(wd / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
        m_tr = t < 2000.0
        m_ho = t >= 2000.0
        k9 = np.ones(9) / 9.0
        c_full = float(np.corrcoef(mod, obs)[0, 1])
        c_tr = float(np.corrcoef(mod[m_tr], obs[m_tr])[0, 1])
        c_ho = float(np.corrcoef(mod[m_ho], obs[m_ho])[0, 1])
        c_ho9 = float(np.corrcoef(np.convolve(mod[m_ho], k9, "valid"), np.convolve(obs[m_ho], k9, "valid"))[0, 1])
        out["per_leg"][name] = {
            "Full": round(c_full, 4), "TR": round(c_tr, 4),
            "HO": round(c_ho, 4), "HO_9mo": round(c_ho9, 4),
        }
    out["mean_Full"] = round(float(np.mean([v["Full"] for v in out["per_leg"].values()])), 4)
    out["mean_TR"]   = round(float(np.mean([v["TR"] for v in out["per_leg"].values()])), 4)
    out["mean_HO"]   = round(float(np.mean([v["HO"] for v in out["per_leg"].values()])), 4)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    cases = [
        ("D1_dLOD_Z52_PostBessel_Full",   "POLY",     False, False, 25),
        ("M1_MEEUS_R3_PostBessel_Full",   "MEEUS_R3", False, False, 25),
        ("M3_MEEUS_R3_NoBessel_Full",     "MEEUS_R3", False, True,  25),
        ("D2_dLOD_Z52_PostBessel_HO2000", "POLY",     True,  False, 25),
        ("M2_MEEUS_R3_PostBessel_HO2000", "MEEUS_R3", True,  False, 25),
    ]
    results = {}
    print(f"{'Case':32s} | {'besk':>7s} | {'NAO Full/TR/HO':>22s} | {'BAL Full/TR/HO':>22s} | {'Mean TR/HO':>14s}")
    print("-" * 108)
    for tag, tm, ho, zb, to in cases:
        r = run_case(tag, tm, ho, zb, to)
        results[tag] = r
        n = r["per_leg"]["NAO"]
        b = r["per_leg"]["BALTIC_NA"]
        print(f"{tag:32s} | {r['besk']:7.4f} | {n['Full']:+.3f}/{n['TR']:+.3f}/{n['HO']:+.3f}   | {b['Full']:+.3f}/{b['TR']:+.3f}/{b['HO']:+.3f}   | {r['mean_TR']:+.3f}/{r['mean_HO']:+.3f}", flush=True)

    (OUT_DIR / "nao_baltic_meeus_bessel_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved nao_baltic_meeus_bessel_results.json")


if __name__ == "__main__":
    main()
