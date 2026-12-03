#!/usr/bin/env python3
"""Deeper Baltic High-Winding Generalization & Phase-Interference Study on `baltic_3pt_na.dat` (BAL4).

100% deterministic (zero MCMC), 14 rolling 10-year sealed-test decades (1880-2020),
each excluding a contiguous 20-year block [ex_s, ex_e] on all 4 Baltic MSL legs:
  Leg 1: baltic_3pt_na.dat
  Leg 2: stockholm.dat
  Leg 3: helsinki.dat
  Leg 4: warnemunde.dat

Reports BOTH:
  - TE10: 10-yr sealed test window [te_s, te_e)
  - EX20: full symmetric 20-yr excluded block [ex_s, ex_e)

Experiments:
  A. Negative ltep3 sheet scan {-0.02, -0.06, -0.10, -0.14, -0.18, -0.20, -0.22}
     (mirroring the existing positive scan + testing the baltic_gauges4 -0.20 sheet).
  B. Winding-ceiling MAXH sweep at fixed ltep3 = -0.20 (NM=3, W10):
     MAXH in {10, 16, 24, 32, 45} -> max|k| in {2.0, 3.2, 4.8, 6.4, 9.0}.
  C. Stage-2 Polish Collapse Ablation on ltep3 = -0.20 (r=2, iters=6):
     - base_pol:       WRIDGE=0.01, REFINE_ANNF=TRUE,  REFINE_HARM_SCREEN=TRUE,  REFINE_LAM=0.05
     - no_annf:        WRIDGE=0.01, REFINE_ANNF=FALSE, REFINE_HARM_SCREEN=TRUE,  REFINE_LAM=0.05
     - no_harm:        WRIDGE=0.01, REFINE_ANNF=TRUE,  REFINE_HARM_SCREEN=FALSE, REFINE_LAM=0.05
     - wridge_005:     WRIDGE=0.05, REFINE_ANNF=FALSE, REFINE_HARM_SCREEN=FALSE, REFINE_LAM=0.05
     - wridge_020:     WRIDGE=0.20, REFINE_ANNF=FALSE, REFINE_HARM_SCREEN=FALSE, REFINE_LAM=0.05
     - damped_lam050:  WRIDGE=0.05, REFINE_ANNF=FALSE, REFINE_HARM_SCREEN=FALSE, REFINE_LAM=0.50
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
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
PREV_DIR = ROOT / "Dec2026/det_bridge_multi/baltic_nleg_rolling10_tvt"
OUT_DIR = ROOT / "Dec2026/baltic_phase_interference"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"

OUT_DIR.mkdir(parents=True, exist_ok=True)
if not (OUT_DIR / "dlod3.dat").exists():
    (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

LEG_SPECS = [
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
    ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
    ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))

NEG_GRID = [-0.02, -0.06, -0.10, -0.14, -0.18, -0.20, -0.22]
POS_GRID = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

MAXH_HARMS = {
    10: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    16: [2.0, 3.0, 5.0, 6.0, 8.0, 9.0, 11.0, 12.0, 14.0, 16.0],
    24: [2.0, 4.0, 7.0, 9.0, 12.0, 14.0, 17.0, 19.0, 22.0, 24.0],
    32: [3.0, 6.0, 9.0, 12.0, 16.0, 19.0, 22.0, 25.0, 28.0, 32.0],
    45: [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0],
}

POLISH_VARIANTS = [
    ("base_pol",      {"WRIDGE": "0.01", "REFINE_ANNF": "TRUE",  "REFINE_HARM_SCREEN": "TRUE",  "REFINE_LAM": "0.05"}),
    ("no_annf",       {"WRIDGE": "0.01", "REFINE_ANNF": "FALSE", "REFINE_HARM_SCREEN": "TRUE",  "REFINE_LAM": "0.05"}),
    ("no_harm",       {"WRIDGE": "0.01", "REFINE_ANNF": "TRUE",  "REFINE_HARM_SCREEN": "FALSE", "REFINE_LAM": "0.05"}),
    ("wridge_005",    {"WRIDGE": "0.05", "REFINE_ANNF": "FALSE", "REFINE_HARM_SCREEN": "FALSE", "REFINE_LAM": "0.05"}),
    ("wridge_020",    {"WRIDGE": "0.20", "REFINE_ANNF": "FALSE", "REFINE_HARM_SCREEN": "FALSE", "REFINE_LAM": "0.05"}),
    ("damped_lam050", {"WRIDGE": "0.05", "REFINE_ANNF": "FALSE", "REFINE_HARM_SCREEN": "FALSE", "REFINE_LAM": "0.50"}),
]


def make_resp(maxh=45):
    return f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {maxh}
NH                             "1 1 1 1 1 1 1 1 1 1"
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
LEGS                           4
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def setup_nleg(d, p_root, p_legs, maxh=45):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(maxh=maxh))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((fn, src), pl) in enumerate(zip(LEG_SPECS, p_legs), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


def run_one(d, excl_s, excl_e, rounds, iters, extra_env=None):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    if extra_env:
        env.update(extra_env)
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def upgrade_p(p_root_m, p_leg_m, l3, harms):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(harms)
    return p


def score_dir(d, te_s, te_e, va_s, va_e, ex_s, ex_e):
    a = np.loadtxt(d / "lte_results.1.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < ex_s) | (t > ex_e)
    va = (t >= va_s) & (t < va_e)
    te = (t >= te_s) & (t < te_e)
    ex = (t >= ex_s) & (t < ex_e)
    w = json.loads((d / "lt.exe.windings.1.json").read_text())
    mk = max(abs(row[0]) for row in w["k_amp_phase"])
    # Fast band (>0.91/yr) correlation in EX20
    dt = float(np.median(np.diff(t)))
    X_o = np.fft.rfft(o - o.mean()); X_m = np.fft.rfft(m - m.mean())
    freqs = np.fft.rfftfreq(len(o), d=dt)
    fmask = freqs >= 0.91
    of = np.fft.irfft(X_o * fmask, n=len(o))
    mf = np.fft.irfft(X_m * fmask, n=len(m))
    return {
        "tr": round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        "va": round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
        "te10": round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
        "ex20": round(float(np.corrcoef(o[ex], m[ex])[0, 1]), 4),
        "fast_ex20": round(float(np.corrcoef(of[ex], mf[ex])[0, 1]), 4),
        "max_k": round(float(mk), 3),
    }


def load_modest_params(yr):
    dm = PREV_DIR / f"BAL4_{yr}_modest"
    pr = json.loads((dm / "lt.exe.p").read_text())
    pls = [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in range(1, 5)]
    return pr, pls


def is_done(d):
    csv_p = d / "lte_results.1.csv"
    w_p = d / "lt.exe.windings.1.json"
    return csv_p.exists() and w_p.exists() and csv_p.stat().st_size > 50000


def worker_neg(args):
    dec, l3 = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    d = OUT_DIR / f"neg_{te_s}_s_{l3:+.2f}"
    if not is_done(d):
        pr_m, pl_ms = load_modest_params(te_s)
        pr_h = upgrade_p(pr_m, pl_ms[0], l3, MAXH_HARMS[45])
        pl_h = [upgrade_p(pr_m, pl, l3, MAXH_HARMS[45]) for pl in pl_ms]
        setup_nleg(d, pr_h, pl_h, maxh=45)
        run_one(d, ex_s, ex_e, rounds=1, iters=2)
    res = score_dir(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    res.update({"decade": f"{te_s}-{te_e}", "te_s": te_s, "ltep3": l3})
    return res


def worker_maxh(args):
    dec, maxh = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    l3 = -0.20
    d = OUT_DIR / f"maxh_{te_s}_H{maxh}"
    if not is_done(d):
        pr_m, pl_ms = load_modest_params(te_s)
        pr_h = upgrade_p(pr_m, pl_ms[0], l3, MAXH_HARMS[maxh])
        pl_h = [upgrade_p(pr_m, pl, l3, MAXH_HARMS[maxh]) for pl in pl_ms]
        setup_nleg(d, pr_h, pl_h, maxh=maxh)
        run_one(d, ex_s, ex_e, rounds=1, iters=2)
    res = score_dir(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    res.update({"decade": f"{te_s}-{te_e}", "te_s": te_s, "maxh": maxh})
    return res


def worker_polish(args):
    dec, vname, extra_env = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    d = OUT_DIR / f"pol_{te_s}_{vname}"
    if not is_done(d):
        src = OUT_DIR / f"neg_{te_s}_s_-0.20"
        pr = json.loads((src / "lt.exe.p").read_text())
        pls = [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in range(1, 5)]
        setup_nleg(d, pr, pls, maxh=45)
        run_one(d, ex_s, ex_e, rounds=2, iters=6, extra_env=extra_env)
    res = score_dir(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    res.update({"decade": f"{te_s}-{te_e}", "te_s": te_s, "variant": vname})
    return res


if __name__ == "__main__":
    t0 = time.time()
    print("=== EXP A: Negative ltep3 Sheet Scan (14 decades x 7 sheets = 98 runs, 8 workers) ===", flush=True)
    jobs_a = [(dec, l3) for dec in DECADES for l3 in NEG_GRID]
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        res_a = list(ex.map(worker_neg, jobs_a))
    print(f"  Exp A finished in {time.time() - t0:.1f}s", flush=True)

    print(f"\n{'ltep3':>7} | {'max|k|':>6} | {'TR':>7} | {'TE10':>7} {'(>0)':>5} | {'EX20':>7} {'(>0)':>5} | {'FastEX':>7}")
    print("-" * 72)
    for l3 in NEG_GRID:
        sub = [r for r in res_a if r["ltep3"] == l3]
        print(f"{l3:+7.2f} | {np.mean([r['max_k'] for r in sub]):6.2f} | "
              f"{np.mean([r['tr'] for r in sub]):+7.4f} | "
              f"{np.mean([r['te10'] for r in sub]):+7.4f} {sum(r['te10']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['ex20'] for r in sub]):+7.4f} {sum(r['ex20']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['fast_ex20'] for r in sub]):+7.4f}")

    t1 = time.time()
    print("\n=== EXP B: MAXH Winding Ceiling Sweep at ltep3=-0.20 (14 x 5 = 70 runs, 8 workers) ===", flush=True)
    jobs_b = [(dec, mh) for dec in DECADES for mh in [10, 16, 24, 32, 45]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        res_b = list(ex.map(worker_maxh, jobs_b))
    print(f"  Exp B finished in {time.time() - t1:.1f}s", flush=True)

    print(f"\n{'MAXH':>7} | {'max|k|':>6} | {'TR':>7} | {'TE10':>7} {'(>0)':>5} | {'EX20':>7} {'(>0)':>5} | {'FastEX':>7}")
    print("-" * 72)
    for mh in [10, 16, 24, 32, 45]:
        sub = [r for r in res_b if r["maxh"] == mh]
        print(f"{mh:7d} | {np.mean([r['max_k'] for r in sub]):6.2f} | "
              f"{np.mean([r['tr'] for r in sub]):+7.4f} | "
              f"{np.mean([r['te10'] for r in sub]):+7.4f} {sum(r['te10']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['ex20'] for r in sub]):+7.4f} {sum(r['ex20']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['fast_ex20'] for r in sub]):+7.4f}")

    t2 = time.time()
    print("\n=== EXP C: Stage-2 Polish Ablation on ltep3=-0.20 (14 x 6 = 84 runs, 8 workers) ===", flush=True)
    jobs_c = [(dec, vn, ee) for dec in DECADES for vn, ee in POLISH_VARIANTS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        res_c = list(ex.map(worker_polish, jobs_c))
    print(f"  Exp C finished in {time.time() - t2:.1f}s", flush=True)

    print(f"\n{'Variant':<15} | {'max|k|':>6} | {'TR':>7} | {'TE10':>7} {'(>0)':>5} | {'EX20':>7} {'(>0)':>5} | {'FastEX':>7}")
    print("-" * 80)
    # Include Stage1 -0.20 baseline
    s1_20 = [r for r in res_a if r["ltep3"] == -0.20]
    print(f"{'stage1_-0.20':<15} | {np.mean([r['max_k'] for r in s1_20]):6.2f} | "
          f"{np.mean([r['tr'] for r in s1_20]):+7.4f} | "
          f"{np.mean([r['te10'] for r in s1_20]):+7.4f} {sum(r['te10']>0 for r in s1_20):2d}/14 | "
          f"{np.mean([r['ex20'] for r in s1_20]):+7.4f} {sum(r['ex20']>0 for r in s1_20):2d}/14 | "
          f"{np.mean([r['fast_ex20'] for r in s1_20]):+7.4f}")
    for vn, _ in POLISH_VARIANTS:
        sub = [r for r in res_c if r["variant"] == vn]
        print(f"{vn:<15} | {np.mean([r['max_k'] for r in sub]):6.2f} | "
              f"{np.mean([r['tr'] for r in sub]):+7.4f} | "
              f"{np.mean([r['te10'] for r in sub]):+7.4f} {sum(r['te10']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['ex20'] for r in sub]):+7.4f} {sum(r['ex20']>0 for r in sub):2d}/14 | "
              f"{np.mean([r['fast_ex20'] for r in sub]):+7.4f}")

    out_json = OUT_DIR / "baltic_phase_study.json"
    out_json.write_text(json.dumps({"exp_a_neg": res_a, "exp_b_maxh": res_b, "exp_c_polish": res_c}, indent=2) + "\n")
    print(f"\nTotal time: {time.time() - t0:.1f}s. Saved: {out_json}", flush=True)
