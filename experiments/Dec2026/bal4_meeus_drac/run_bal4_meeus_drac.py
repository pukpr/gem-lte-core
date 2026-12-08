#!/usr/bin/env python3
"""
2-Stage Homotopy -> REFINE Benchmark on 4-Leg Baltic MSL (BAL4) using TIDES=MEEUS_DRAC
======================================================================================
Anchored directly to the pure-Python LTE_MLR.py springboard:
  - Stage 1 (1D Winding & Harmonic Homotopy): NM=1, WRIDGE=0.02 (Sobolev P=2), besk=0,
    scan ltep1 across [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] cycles at H=4, H=8, H=16.
  - Stage 2 (Multi-Leg REFINE=TRUE Polish on BAL4): polish from winning Stage 1 basin
    with MATHIEU_ANN=TRUE, comparing IR=0 vs IR=-0.90 across BOTH:
      * Split A: 1940-1970 30-yr contiguous holdout (warne_intro / LTE_MLR standard)
      * Split B: 2000-2025 25-yr modern forward holdout
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/bal4_meeus_drac"
OUT_DIR.mkdir(parents=True, exist_ok=True)
dlod_link = OUT_DIR / "dlod3.dat"
if not dlod_link.exists():
    dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())

BAL4_LEGS = [
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
    ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
    ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def run_ada_bal4(tag, ltep1, n_harm, split, refine=False, ir_val=0.0, wridge=0.02, mathieu=False):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    p = json.loads(json.dumps(SEED_P))
    p["besk"] = 0.0
    p["IR"] = float(ir_val)
    p["bg"] = 0.0
    p["delB"] = 0.1667       # February winter strobe (Wismar Imp_Stride=2)
    p["asym"] = 10.0         # sharp annual strobe amplitude
    p["ma"] = 0.001491725    # Wismar Hold = 0.0014917 (tau ~ 56 yr!)
    p["mp"] = 0.0
    p["init"] = 0.0
    p["ltep"] = [float(ltep1)]
    p["harm"] = [float(h) for h in range(1, n_harm + 1)]

    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (fn, src) in enumerate(BAL4_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    if split == "1940_1970":
        excl, tr_s, tr_e = "TRUE", "1940.0", "1970.0"
    else:
        excl, tr_s, tr_e = "FALSE", "1880.0", "2000.0"

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {max(30, n_harm * 2)}
NH                             "{nh_str}"
NM                             1
YEAR                           0.00732710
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
TIDES                          MEEUS_DRAC
DLOD_REF                       FALSE
IIR_AR2                        TRUE
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     0.0
INPUT_FIR2                     0.0
TREND                          TRUE
ACCEL                          FALSE
F9                             -1
WRIDGE                         {wridge:.6f}
WRIDGE_P                       2.0
"""
    (d / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "TRUE" if mathieu else "FALSE",
        "REFINE_ANNF": "TRUE" if mathieu else "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    if refine:
        env_e = env.copy()
        env_e["REFINE"] = "FALSE"
        env_e["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    leg1 = None
    for i, (fn, _) in enumerate(BAL4_LEGS, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2026.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        if split == "1940_1970":
            m_tr = (t < 1940.0) | (t >= 1970.0)
            m_ho = (t >= 1940.0) & (t < 1970.0)
        else:
            m_tr = t < 2000.0
            m_ho = t >= 2000.0
        legs_out[fn] = {
            "TR": corr(o[m_tr], m[m_tr]),
            "HO": corr(o[m_ho], m[m_ho]),
            "TR_12m": corr(ma12(o)[m_tr], ma12(m)[m_tr]),
            "HO_12m": corr(ma12(o)[m_ho], ma12(m)[m_ho]),
        }
        if i == 1:
            leg1 = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}

    return {
        "tag": tag, "ltep1": ltep1, "n_harm": n_harm, "split": split,
        "refine": refine, "ir": ir_val, "mathieu": mathieu,
        "bal_TR": legs_out["baltic_3pt_na.dat"]["TR"],
        "bal_HO": legs_out["baltic_3pt_na.dat"]["HO"],
        "bal_TR_12m": legs_out["baltic_3pt_na.dat"]["TR_12m"],
        "bal_HO_12m": legs_out["baltic_3pt_na.dat"]["HO_12m"],
        "mean4_TR": float(np.mean([v["TR"] for v in legs_out.values()])),
        "mean4_HO": float(np.mean([v["HO"] for v in legs_out.values()])),
        "legs": legs_out, "leg1": leg1,
    }


def main():
    print("=== STAGE 1: 1D WINDING & HARMONIC HOMOTOPY ON BAL4 (TIDES=MEEUS_DRAC, NM=1, besk=0) ===")
    scan_specs = []
    for n_h in [4, 8, 16]:
        for k_cyc in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
            scan_specs.append((f"S1_H{n_h}_k{k_cyc:.2f}_2000", k_cyc, n_h, "2000_2025", False, 0.0, 0.02, False))

    stage1 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_ada_bal4, *sp) for sp in scan_specs]
        for fut in futs:
            r = fut.result()
            stage1.append(r)
            print(f"  {r['tag']:<22s} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} (12m {r['bal_HO_12m']:+.3f}) "
                  f"| 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f}")

    # Pick best Stage 1 (k, H) strictly by 4-Leg TR (no peeking at HO!) among H=8 & H=16
    best_h8  = max([r for r in stage1 if r["n_harm"] == 8],  key=lambda x: x["mean4_TR"])
    best_h16 = max([r for r in stage1 if r["n_harm"] == 16], key=lambda x: x["mean4_TR"])
    print(f"\n  Stage 1 TR-selected winners (zero HO peeking): H=8 -> k={best_h8['ltep1']}, H=16 -> k={best_h16['ltep1']}")

    # Stage 2: Multi-leg REFINE=TRUE on BAL4 across BOTH 1940-1970 and 2000-2025 splits!
    print("\n=== STAGE 2: MULTI-LEG REFINE=TRUE ON BAL4 (1940-1970 & 2000-2025 HOLDOUTS) ===")
    s2_specs = [
        # (tag, ltep1, n_harm, split, refine, ir_val, wridge, mathieu)
        ("S2_H8_1940_IR0",       best_h8["ltep1"],  8,  "1940_1970", True,  0.00, 0.02, True),
        ("S2_H8_1940_IRm090",    best_h8["ltep1"],  8,  "1940_1970", True, -0.90, 0.02, True),
        ("S2_H8_2000_IR0",       best_h8["ltep1"],  8,  "2000_2025", True,  0.00, 0.02, True),
        ("S2_H8_2000_IRm090",    best_h8["ltep1"],  8,  "2000_2025", True, -0.90, 0.02, True),
        ("S2_H16_1940_IR0",      best_h16["ltep1"], 16, "1940_1970", True,  0.00, 0.05, True),
        ("S2_H16_1940_IRm090",   best_h16["ltep1"], 16, "1940_1970", True, -0.90, 0.05, True),
        ("S2_H16_2000_IR0",      best_h16["ltep1"], 16, "2000_2025", True,  0.00, 0.05, True),
        ("S2_H16_2000_IRm090",   best_h16["ltep1"], 16, "2000_2025", True, -0.90, 0.05, True),
    ]
    stage2 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda sp: run_ada_bal4(*sp), s2_specs):
            stage2.append(r)
            print(f"  {r['tag']:<22s} | [{r['split']}] baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} (12m {r['bal_HO_12m']:+.3f}) "
                  f"| 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f}")

    # Strip bulky leg1 from stage1 to keep JSON compact
    s1_compact = [{k: v for k, v in r.items() if k != "leg1"} for r in stage1]
    out_path = OUT_DIR / "bal4_meeus_drac_results.json"
    out_path.write_text(json.dumps({"stage1": s1_compact, "stage2": stage2}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
