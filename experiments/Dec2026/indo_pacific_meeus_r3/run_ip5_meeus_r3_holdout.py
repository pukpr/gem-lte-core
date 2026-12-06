#!/usr/bin/env python3
"""
5-Leg Indo-Pacific (NINO4, NINO3.4, NINO3, NINO1+2, IODE) Holdout Evaluation
of Analytic TIDES=MEEUS_R3 (No Bessel, Warm-Started from soi_fit.xlsm R^3 (2))
vs. dLOD-Calibrated Z52 Baseline (EQ5_A626_CAL).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
SOI_DIR = ROOT / "Dec2026/soi"
EQ5_SRC = ROOT / "Dec2026/enso_mzi_decoder/eq5_pure_cold_eval/EQ5_A626_CAL_2000"
EQ5_1960 = ROOT / "Dec2026/enso_mzi_decoder/eq5_pure_cold_eval/EQ5_A626_CAL_1960"
OUT_DIR = ROOT / "Dec2026/indo_pacific_meeus_r3"
ENSO_OPT = ROOT / "Feb2026/enso_opt"

LEGS = [
    ("NINO4", "nino4.dat"),
    ("NINO3.4", "nino34.dat"),
    ("NINO3", "nino3.dat"),
    ("NINO1+2", "nino12.dat"),
    ("IODE", "iode.dat"),
]


def setup_run_dir(run_dir: Path, out_filter: str, train_start: float, train_end: float, exclude: bool):
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    for _, fname in LEGS:
        shutil.copy2(EQ5_SRC / fname, run_dir / fname)

    # Warm-start .p from Dec2026/soi (R^3 (2)), besk = 0.0
    p_base = json.loads((SOI_DIR / "lt.exe.p").read_text())
    p_base["besk"] = 0.0
    p_base["init"] = 0.0
    (run_dir / "lt.exe.p").write_text(json.dumps(p_base, indent=2) + "\n")
    for idx in range(1, 6):
        (run_dir / f"lt.exe.p.{idx}").write_text(json.dumps(p_base, indent=2) + "\n")
        (run_dir / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {LEGS[idx-1][1]}\n")

    resp_lines = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1"
NM                             3
YEAR                           0.00803700
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           5
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          MEEUS_R3
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.002
IIR_AR2                        TRUE
IMPULSE_BG                     0.815510093711267
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
TRAIN_START                    {train_start:.4f}
TRAIN_END                      {train_end:.4f}
EXCLUDE                        {"TRUE" if exclude else "FALSE"}
"""
    if out_filter:
        resp_lines += f"OUT_FILTER                     {out_filter}\n"
    (run_dir / "lt.exe.resp").write_text(resp_lines)


def run_lt(run_dir: Path, refine: bool, timeout: int = 25):
    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE",
            "REFINE_ROUNDS": "4",
            "REFINE_ITERS": "10",
            "REFINE_LAM": "0.02",
            "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE",
            "TEST_ONLY": "FALSE",
            "TIMEOUT": str(timeout),
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    # Final deterministic TEST_ONLY pass to write lte_results.1..5.csv
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def eval_run(run_dir: Path, ho_start: float, ho_end: float, buffer_yr: float = 0.0):
    per_leg = {}
    tr_list, te_list, te9_list = [], [], []
    for idx, (name, _) in enumerate(LEGS, 1):
        a = np.loadtxt(run_dir / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs, man = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        te_mask = (t >= ho_start + buffer_yr) & (t <= ho_end - buffer_yr)
        tr_mask = (t < ho_start) | (t > ho_end)
        cc_tr = float(np.corrcoef(mod[tr_mask], obs[tr_mask])[0, 1])
        cc_te = float(np.corrcoef(mod[te_mask], obs[te_mask])[0, 1])
        # 9-mo MA inside holdout only (zero leakage)
        if te_mask.sum() >= 12:
            k = np.ones(9) / 9.0
            m9 = np.convolve(mod[te_mask], k, mode="valid")
            o9 = np.convolve(obs[te_mask], k, mode="valid")
            cc_te9 = float(np.corrcoef(m9, o9)[0, 1])
        else:
            cc_te9 = float("nan")
        per_leg[name] = {"TR": round(cc_tr, 4), "TE": round(cc_te, 4), "TE_9mo": round(cc_te9, 4)}
        tr_list.append(cc_tr)
        te_list.append(cc_te)
        te9_list.append(cc_te9)
    return {
        "mean_TR": round(float(np.mean(tr_list)), 4),
        "mean_TE": round(float(np.mean(te_list)), 4),
        "mean_TE_9mo": round(float(np.mean(te9_list)), 4),
        "per_leg": per_leg,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT_DIR / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    results = {}

    configs = [
        # Forward holdout: train 1880-2000, test 2000-2022 (22-yr future OOS!)
        ("MEEUS_R3_WARM_HO2000",        "",     1880.0, 2000.0, False, False, 2000.0, 2022.5, 0.0),
        ("MEEUS_R3_REFINE_HO2000",      "",     1880.0, 2000.0, False, True,  2000.0, 2022.5, 0.0),
        ("MEEUS_R3_REFINE_TRI9_HO2000", "TRI9", 1880.0, 2000.0, False, True,  2000.0, 2022.5, 0.5),
        # Interior holdout: exclude 1960-1970 (exact match to EQ5_A626_CAL_1960!)
        ("MEEUS_R3_WARM_HO1960",        "",     1960.0, 1970.0, True,  False, 1960.0, 1970.0, 0.0),
        ("MEEUS_R3_REFINE_HO1960",      "",     1960.0, 1970.0, True,  True,  1960.0, 1970.0, 0.0),
        ("MEEUS_R3_REFINE_TRI9_HO1960", "TRI9", 1960.0, 1970.0, True,  True,  1960.0, 1970.0, 0.5),
    ]

    for tag, flt, ts, te, excl, ref, hs, he, buf in configs:
        rdir = OUT_DIR / tag
        print(f"Running {tag} (out_filter={flt!r}, refine={ref})...", flush=True)
        setup_run_dir(rdir, flt, ts, te, excl)
        run_lt(rdir, refine=ref, timeout=20)
        res = eval_run(rdir, hs, he, buf)
        results[tag] = res
        print(f"  -> TR={res['mean_TR']:+.4f}  TE={res['mean_TE']:+.4f}  TE_9mo={res['mean_TE_9mo']:+.4f}  per_leg={ {k: v['TE'] for k, v in res['per_leg'].items()} }", flush=True)

    # Also evaluate EQ5_A626_CAL_1960 and EQ5_A626_CAL_2000 (2000-2010) on the exact same metrics!
    results["EQ5_A626_CAL_HO1960"] = eval_run(EQ5_1960, 1960.0, 1970.0, 0.0)
    results["EQ5_A626_CAL_HO2000_2010"] = eval_run(EQ5_SRC, 2000.0, 2010.0, 0.0)
    print(f"Baseline EQ5_A626_CAL_1960:      TR={results['EQ5_A626_CAL_HO1960']['mean_TR']:+.4f}  TE={results['EQ5_A626_CAL_HO1960']['mean_TE']:+.4f}  TE_9mo={results['EQ5_A626_CAL_HO1960']['mean_TE_9mo']:+.4f}")
    print(f"Baseline EQ5_A626_CAL_2000-2010: TR={results['EQ5_A626_CAL_HO2000_2010']['mean_TR']:+.4f}  TE={results['EQ5_A626_CAL_HO2000_2010']['mean_TE']:+.4f}  TE_9mo={results['EQ5_A626_CAL_HO2000_2010']['mean_TE_9mo']:+.4f}")

    (OUT_DIR / "ip5_meeus_r3_holdout_results.json").write_text(json.dumps(results, indent=2))
    print("Saved ip5_meeus_r3_holdout_results.json")


if __name__ == "__main__":
    main()
