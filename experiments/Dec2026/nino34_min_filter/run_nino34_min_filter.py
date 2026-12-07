#!/usr/bin/env python3
"""
NINO3.4 Minimal-Filtering Study under Analytic TIDES=MEEUS_R3 (besk=0)
======================================================================
Finds the minimal smoothing/filtering needed to achieve R > 0.70 on Training
(1880-2000) while preserving strong Holdout (2000-2022) and highlighting
impulse-driven ENSO excursions.

Tests:
  1. Zero-shot SOI MEEUS_R3 (besk=0, with & without HI_ORDER impulse term)
  2. Ada REFINE=TRUE on NINO3.4 (1880-2000 train, besk=0, TREND=FALSE,
     comparing 1-harmonic vs 5-harmonic vs HI_ORDER, and OUT_FILTER=none vs TRI9)
  3. Minimal centered moving-average / triangular filter sweep (1, 3, 5, 7, 9-mo, TRI9)
     applied identically to Obs & Model (or minimal Obs smoothing) to identify the
     exact smallest filter crossing TR R > 0.70!
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/nino34_min_filter"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
NINO34_SRC = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000/nino34.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma_filter(y, k):
    if k <= 1:
        return y.copy()
    pad = k // 2
    yp = np.pad(y, pad, mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")[:len(y)]


def tri_filter(y, k):
    """Symmetric triangular filter of width k (odd: 3=[1,2,1]/4, 5=[1,2,3,2,1]/9, etc.)."""
    if k <= 1:
        return y.copy()
    half = k // 2
    w = np.concatenate([np.arange(1, half + 2), np.arange(half, 0, -1)]).astype(float)
    w /= w.sum()
    yp = np.pad(y, half, mode="edge")
    return np.convolve(yp, w, mode="valid")[:len(y)]


def tri9_filter(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    yp = np.pad(y, 4, mode="edge")
    return np.convolve(yp, w, mode="valid")


def run_nino34(name: str, refine: bool = False, hi_order: bool = True,
               out_filter: str = "", nh: str = "1", harm=None, nm: int = 3,
               wridge: float = 0.002, lte_lead: int = 0, rounds: int = 6, iters: int = 12):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(NINO34_SRC, run_dir / "nino34.dat")

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["init"] = 0.0
    if harm is not None:
        p["harm"] = [float(h) for h in harm]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "{nh}"',
        f"NM                             {nm}",
        f"YEAR                           0.00803700",
        f"DECAY                          48.0",
        f"DTW                            3",
        f"IDATE                          1880.0",
        f"INIT_DATE                      1880.0",
        f"STRICT_IDATE                   TRUE",
        f"THRESHOLD_ACTION               CATCHUP",
        f"PART                           FALSE",
        f"FILTER                         0.0",
        f"JERK                           0.0",
        f"LEGS                           1",
        f"LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  nino34.dat",
        f"TIDES                          MEEUS_R3",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         {wridge:.5f}",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     0.815510093711267",
        f"IMPULSE_DC                     0.006999889325622",
        f"IMPULSE_SIN_POW                296.0176965134756",
        f"INPUT_FIR1                     -0.391193827288136",
        f"INPUT_FIR2                     -0.197052805498931",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    1880.0000",
        f"TRAIN_END                      2000.0000",
        f"EXCLUDE                        FALSE",
    ]
    if hi_order:
        lines += [
            f"HI_ORDER_AMP                   5.601838944309798",
            f"HI_ORDER_K                     0.907859180834375",
            f"HI_ORDER_PHASE                 1.452923057251315",
            f"HI_ORDER_POW                   239.182793721800437",
        ]
    if out_filter:
        lines.append(f"OUT_FILTER                     {out_filter}")
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "35",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr  = (tm >= 1880.0) & (tm < 2000.0)
    m_ho  = (tm >= 2000.0) & (tm <= 2022.5)
    m_b18 = (tm >= 2018.6) & (tm <= 2022.5)

    filters = [
        ("Raw_1mo",  lambda x: x),
        ("Tri_3mo",  lambda x: tri_filter(x, 3)),
        ("MA_3mo",   lambda x: ma_filter(x, 3)),
        ("Tri_5mo",  lambda x: tri_filter(x, 5)),
        ("MA_5mo",   lambda x: ma_filter(x, 5)),
        ("Tri_7mo",  lambda x: tri_filter(x, 7)),
        ("TRI9",     tri9_filter),
        ("MA_9mo",   lambda x: ma_filter(x, 9)),
    ]
    fres = {}
    for fname, fn in filters:
        of = fn(obs)
        mf = fn(mod) if not out_filter else mod
        fres[fname] = {
            "TR": corr(of[m_tr], mf[m_tr]),
            "HO": corr(of[m_ho], mf[m_ho]),
            "B18": corr(of[m_b18], mf[m_b18]),
        }
    return fres


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    dlod_link = BASE / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    configs = [
        ("N0_ZS_RAW",       dict(refine=False, hi_order=False, out_filter="")),
        ("N1_ZS_HIORD",     dict(refine=False, hi_order=True,  out_filter="")),
        ("N2_ZS_HIORD_T9",  dict(refine=False, hi_order=True,  out_filter="TRI9")),
        ("N3_REF_HIORD",    dict(refine=True,  hi_order=True,  out_filter="", wridge=0.002)),
        ("N4_REF_HIORD_T9", dict(refine=True,  hi_order=True,  out_filter="TRI9", wridge=0.002)),
        ("N5_REF_H5_HIORD", dict(refine=True,  hi_order=True,  out_filter="", nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.002)),
        ("N6_REF_H5_T9",    dict(refine=True,  hi_order=True,  out_filter="TRI9", nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.002)),
    ]

    all_res = {}
    print(f"{'Config':17s} | {'Raw1 TR/HO':>13s} | {'Tri3 TR/HO':>13s} | {'MA3  TR/HO':>13s} | {'Tri5 TR/HO':>13s} | {'MA5  TR/HO':>13s} | {'TRI9 TR/HO':>13s} | {'MA9  TR/HO':>13s}")
    print("-" * 124)
    for nm, kw in configs:
        fr = run_nino34(nm, **kw)
        all_res[nm] = fr
        cols = [f"{fr[k]['TR']:+.3f}/{fr[k]['HO']:+.3f}" for k in ["Raw_1mo", "Tri_3mo", "MA_3mo", "Tri_5mo", "MA_5mo", "TRI9", "MA_9mo"]]
        print(f"{nm:17s} | " + " | ".join(cols))

    out_path = BASE / "nino34_min_filter_results.json"
    out_path.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
