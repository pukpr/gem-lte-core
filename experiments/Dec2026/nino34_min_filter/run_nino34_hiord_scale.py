#!/usr/bin/env python3
"""
NINO3.4 Properly-Scaled HI_ORDER + Refinement + Minimal Filter Sweep
====================================================================
1. Sweeps HI_ORDER_AMP at NINO3.4's natural scale (-1.2 .. +1.2, since
   std(NINO3.4)=0.88 vs std(SOI)=10.5 -> 5.60 * 0.88/10.5 = 0.47!).
2. Refines TIDES=MEEUS_R3 (besk=0, TREND=FALSE) directly on NINO3.4 (1880-2000)
   with properly scaled HI_ORDER_AMP, testing 1-mo raw, Tri3, MA3, Tri5, MA5,
   Tri7, TRI9, MA9, MA11, MA13 to find the EXACT minimal filter crossing TR R > 0.70!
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


def run_case(name: str, hi_amp: float = 0.0, refine: bool = False,
             out_filter: str = "", nh: str = "1", harm=None, nm: int = 3,
             wridge: float = 0.0005, train_start: float = 1880.0, train_end: float = 2000.0,
             rounds: int = 6, iters: int = 12, timeout: int = 35):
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
        f"LTE_LEAD                       0",
        f"TRAIN_START                    {train_start:.4f}",
        f"TRAIN_END                      {train_end:.4f}",
        f"EXCLUDE                        FALSE",
    ]
    if abs(hi_amp) > 1e-9:
        lines += [
            f"HI_ORDER_AMP                   {hi_amp:.8f}",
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
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": str(timeout),
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr   = (tm >= 1880.0) & (tm < 2000.0)
    m_tr50 = (tm >= 1950.0) & (tm < 2000.0)
    m_ho   = (tm >= 2000.0) & (tm <= 2022.5)
    m_b18  = (tm >= 2018.6) & (tm <= 2022.5)

    filters = [
        ("Raw_1mo",  lambda x: x),
        ("Tri_3mo",  lambda x: tri_filter(x, 3)),
        ("MA_3mo",   lambda x: ma_filter(x, 3)),
        ("Tri_5mo",  lambda x: tri_filter(x, 5)),
        ("MA_5mo",   lambda x: ma_filter(x, 5)),
        ("Tri_7mo",  lambda x: tri_filter(x, 7)),
        ("TRI9",     tri9_filter),
        ("MA_9mo",   lambda x: ma_filter(x, 9)),
        ("MA_11mo",  lambda x: ma_filter(x, 11)),
    ]
    out = {}
    for fname, fn in filters:
        of = fn(obs)
        mf = fn(mod) if not out_filter else mod
        out[fname] = {
            "TR": corr(of[m_tr], mf[m_tr]),
            "TR50": corr(of[m_tr50], mf[m_tr50]),
            "HO": corr(of[m_ho], mf[m_ho]),
            "B18": corr(of[m_b18], mf[m_b18]),
        }
    return out


def main():
    print("=== 1. ZERO-SHOT HI_ORDER_AMP SCALE SWEEP ON NINO3.4 (besk=0, TRI9) ===")
    hdr = f"{'Case':20s} | {'Raw1 TR/HO':>13s} | {'Tri3 TR/HO':>13s} | {'Tri5 TR/HO':>13s} | {'TRI9 TR/HO':>13s} | {'TR50 TRI9':>9s} | {'B18 TRI9':>8s}"
    print(hdr)
    print("-" * len(hdr))
    scan = {}
    best_amp, best_tr = 0.0, -9.0
    for amp in [-1.5, -1.0, -0.6, -0.4, -0.2, 0.0, +0.2, +0.4, +0.6, +1.0, +1.5]:
        nm = f"HIAMP_{amp:+.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
        r = run_case(nm, hi_amp=amp, refine=False, out_filter="TRI9")
        scan[f"{amp:+.1f}"] = r
        print(f"{nm:20s} | {r['Raw_1mo']['TR']:+.3f}/{r['Raw_1mo']['HO']:+.3f} | "
              f"{r['Tri_3mo']['TR']:+.3f}/{r['Tri_3mo']['HO']:+.3f} | "
              f"{r['Tri_5mo']['TR']:+.3f}/{r['Tri_5mo']['HO']:+.3f} | "
              f"{r['TRI9']['TR']:+.3f}/{r['TRI9']['HO']:+.3f} | "
              f"{r['TRI9']['TR50']:+9.4f} | {r['TRI9']['B18']:+8.4f}")
        if r["TRI9"]["TR"] > best_tr:
            best_tr = r["TRI9"]["TR"]; best_amp = amp

    print(f"\n>>> Best zero-shot HI_ORDER_AMP = {best_amp:+.2f} (TR TRI9 = {best_tr:+.4f})")

    print("\n=== 2. DIRECT ADA REFINE ON NINO3.4 (besk=0, TREND=FALSE, 1880-2000) ===")
    print(hdr)
    print("-" * len(hdr))
    refs = {}
    ref_cfgs = [
        ("R1_REF_NOHI_RAW",    dict(hi_amp=0.0,      refine=True, out_filter="",     wridge=0.0005)),
        ("R2_REF_NOHI_T9",     dict(hi_amp=0.0,      refine=True, out_filter="TRI9", wridge=0.0005)),
        ("R3_REF_BESTHI_RAW",  dict(hi_amp=best_amp, refine=True, out_filter="",     wridge=0.0005)),
        ("R4_REF_BESTHI_T9",   dict(hi_amp=best_amp, refine=True, out_filter="TRI9", wridge=0.0005)),
        ("R5_REF_H5_BESTHI",   dict(hi_amp=best_amp, refine=True, out_filter="",     nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.0005)),
        ("R6_REF_H10_NOHI",    dict(hi_amp=0.0,      refine=True, out_filter="",     nh="1 1 1 1 1 1 1 1 1 1", harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], wridge=0.001)),
    ]
    for nm, kw in ref_cfgs:
        r = run_case(nm, **kw)
        refs[nm] = r
        print(f"{nm:20s} | {r['Raw_1mo']['TR']:+.3f}/{r['Raw_1mo']['HO']:+.3f} | "
              f"{r['Tri_3mo']['TR']:+.3f}/{r['Tri_3mo']['HO']:+.3f} | "
              f"{r['Tri_5mo']['TR']:+.3f}/{r['Tri_5mo']['HO']:+.3f} | "
              f"{r['TRI9']['TR']:+.3f}/{r['TRI9']['HO']:+.3f} | "
              f"{r['TRI9']['TR50']:+9.4f} | {r['TRI9']['B18']:+8.4f}")

    out_path = BASE / "nino34_hiord_scale_results.json"
    out_path.write_text(json.dumps({"best_amp": best_amp, "scan": scan, "refs": refs}, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
