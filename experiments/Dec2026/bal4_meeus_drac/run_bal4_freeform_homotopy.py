#!/usr/bin/env python3
"""
BAL4 Free-Form LPAP ("Just Enough LTE Modulation") Homotopy -> REFINE Benchmark
===============================================================================
Directly springs off the pure-Python LTE_MLR.py (warne.dat.p) results:
  - Uses lt.exe with free-form lpap (DLOD_REF TRUE, TIDES DEFAULT), clean 1st-order
    Hold integrator (IIR_AR2 FALSE, besk=0, F9=0, IMPULSE_BG=0, IMPULSE_SIN_POW=296),
    and NM=1 single-mode harmonic ladder H=1..N.
  - Stage 1: Harmonic & winding homotopy (H = 1, 2, 4, 6, 8, 12, 16; ltep1 sweep)
    on all 4 Baltic MSL gauges (BAL4) across both 1940-1970 and 2000-2025 holdouts.
  - Stage 2: Multi-leg BAL4 REFINE=TRUE polish at the "just enough LTE" plateau
    (H = 4, 6, 8; with and without Sobolev WRIDGE and MATHIEU_ANN=TRUE).
  - Always logs exact side-by-side comparison against the pure-Python LTE_MLR.py
    springboard (Full LTE+Aliased and LTE-only).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/bal4_meeus_drac"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())
WARNE = json.loads((ROOT / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())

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


def build_warne_lp52():
    """Map warne.dat.p's 18 exact-match Draconic-led constituents onto lt.exe's 52-slot LP table."""
    lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    dt = float(WARNE["DeltaTime"])
    yr = float(WARNE["Year"])
    used = set()
    for per, amp, ph in zip(WARNE["Periods"], WARNE["PeriodsAmp"], WARNE["PeriodsPhase"]):
        P = float(per)
        diffs = [abs(abs(row[0]) - P) / P for row in lp52]
        j = int(np.argmin(diffs))
        if diffs[j] < 0.0005 and j not in used:
            used.add(j)
            P_lt = lp52[j][0]
            t_mid = 1950.0
            ph_w_mid = 2.0 * np.pi * (t_mid + dt) * yr / P + float(ph)
            if P_lt > 0:
                ph_lt = (ph_w_mid - 2.0 * np.pi * t_mid * yr / P_lt + np.pi) % (2.0 * np.pi) - np.pi
                lp52[j][1] = float(amp)
                lp52[j][2] = ph_lt
            else:
                ph_lt = (-(ph_w_mid - 2.0 * np.pi * t_mid * yr / abs(P_lt)) + np.pi) % (2.0 * np.pi) - np.pi
                lp52[j][1] = -float(amp)
                lp52[j][2] = ph_lt
    return lp52


WARNE_LP52 = build_warne_lp52()
# Exact phase-scaled winding matching warne.dat.p LTE_Freq = 129.4543 rad / (2*pi) * (0.04327/0.04179)
K_SPRINGBOARD = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)


def run_ada_bal4(tag, ltep1, n_harm, split, refine=False, wridge=0.0, mathieu=False, refine_rounds=2, refine_iters=8):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    p = json.loads(json.dumps(SEED_P))
    for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
              "sem1", "sem2", "cw1", "cw2", "IR", "mp", "mb", "besk", "shfT", "year"]:
        p[k] = 0.0
    p["delB"] = 0.0833333333                                  # peak at 0.583333 (Imp_Stride=8)
    p["asym"] = float(WARNE["Hold"]) * float(WARNE["Imp_Amp"])  # 0.29451
    p["ma"]   = float(WARNE["Hold"])                          # 0.0014924
    p["init"] = float(WARNE["Initial"])                       # 0.06701
    p["lpap"] = WARNE_LP52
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
MAXH                           {max(32, n_harm * 2)}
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
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
INPUT_FIR1                     0.0
INPUT_FIR2                     0.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {max(1.0, float(ltep1 * n_harm / 2.0)):.3f}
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
        "REFINE_ROUNDS": str(refine_rounds), "REFINE_ITERS": str(refine_iters),
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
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
        "refine": refine, "wridge": wridge, "mathieu": mathieu,
        "bal_TR": legs_out["baltic_3pt_na.dat"]["TR"],
        "bal_HO": legs_out["baltic_3pt_na.dat"]["HO"],
        "bal_TR_12m": legs_out["baltic_3pt_na.dat"]["TR_12m"],
        "bal_HO_12m": legs_out["baltic_3pt_na.dat"]["HO_12m"],
        "mean4_TR": float(np.mean([v["TR"] for v in legs_out.values()])),
        "mean4_HO": float(np.mean([v["HO"] for v in legs_out.values()])),
        "mean4_HO_12m": float(np.mean([v["HO_12m"] for v in legs_out.values()])),
        "legs": legs_out, "leg1": leg1,
    }


def compute_mlr_springboard():
    """Compute exact pure-Python LTE_MLR.py springboard curves on baltic_3pt_na.dat for direct plotting."""
    sys.path.insert(0, str(ROOT / "Dec2026/wismar_baltic_aperture"))
    import LTE_MLR as m
    p = json.loads(json.dumps(WARNE))
    p["Harmonics"] = list(range(1, 17))
    d = np.loadtxt(DATA_DIR / "baltic_3pt_na.dat")
    t, y = d[:, 0], d[:, 1]
    out = {}
    for split, tl, th, excl in [("1940_1970", 1940.0, 1970.0, True), ("2000_2025", 1800.0, 2000.0, False)]:
        mk = m.build_mask(t, tl, th, excl)
        ho = ~mk
        mod_full, _, D_t = m.run_loop_time_series(t, y, m.model_step_algorithm, p, mk)
        mod_lte8 = m.fit_sinusoidal_regression(
            D_t[mk], y[mk], N_list=list(range(1, 9)), k=p["LTE_Freq"],
            intercept=True, add_linear_x=True, ridge=None
        )["predict"](D_t)
        out[split] = {
            "full_TR": corr(y[mk], mod_full[mk]),
            "full_HO": corr(y[ho], mod_full[ho]),
            "full_HO_12m": corr(ma12(y)[ho], ma12(mod_full)[ho]),
            "lte8_TR": corr(y[mk], mod_lte8[mk]),
            "lte8_HO": corr(y[ho], mod_lte8[ho]),
            "lte8_HO_12m": corr(ma12(y)[ho], ma12(mod_lte8)[ho]),
            "t": t.tolist(), "obs": y.tolist(), "mod_full": mod_full.tolist(), "mod_lte8": mod_lte8.tolist(),
        }
    return out


def main():
    print(f"Springboard K_SPRINGBOARD = {K_SPRINGBOARD:.4f} cycles (18-line free-form WARNE LPAP)")
    mlr_ref = compute_mlr_springboard()
    for sp in ["1940_1970", "2000_2025"]:
        r = mlr_ref[sp]
        print(f"  [MLR Springboard {sp}] Full H16: HO={r['full_HO']:+.3f} (12m {r['full_HO_12m']:+.3f}) | LTE-only H8: HO={r['lte8_HO']:+.3f} (12m {r['lte8_HO_12m']:+.3f})")

    print("\n=== STAGE 1: HARMONIC LADDER HOMOTOPY ON BAL4 (FREE-FORM LPAP, NM=1, besk=0, F9=0) ===")
    s1_specs = []
    for sp in ["1940_1970", "2000_2025"]:
        for nh in [1, 2, 4, 6, 8, 12, 16]:
            s1_specs.append((f"FF_S1_H{nh}_{sp}", K_SPRINGBOARD, nh, sp, False, 0.0, False, 1, 1))

    stage1 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(lambda s: run_ada_bal4(*s), s1_specs):
            stage1.append(r)
            print(f"  {r['tag']:<22s} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} (12m {r['bal_HO_12m']:+.3f}) "
                  f"| 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f} (12m {r['mean4_HO_12m']:+.3f})")

    print("\n=== STAGE 2: MULTI-LEG BAL4 REFINE=TRUE AT 'JUST ENOUGH LTE' PLATEAU (H=4, 6, 8) ===")
    s2_specs = [
        # (tag, ltep1, n_harm, split, refine, wridge, mathieu, rounds, iters)
        ("FF_S2_H4_1940",      K_SPRINGBOARD, 4, "1940_1970", True, 0.000, False, 2, 8),
        ("FF_S2_H6_1940",      K_SPRINGBOARD, 6, "1940_1970", True, 0.000, False, 2, 8),
        ("FF_S2_H8_1940",      K_SPRINGBOARD, 8, "1940_1970", True, 0.002, False, 2, 8),
        ("FF_S2_H6_1940_M",    K_SPRINGBOARD, 6, "1940_1970", True, 0.000, True,  2, 8),
        ("FF_S2_H4_2000",      K_SPRINGBOARD, 4, "2000_2025", True, 0.000, False, 2, 8),
        ("FF_S2_H6_2000",      K_SPRINGBOARD, 6, "2000_2025", True, 0.000, False, 2, 8),
        ("FF_S2_H8_2000",      K_SPRINGBOARD, 8, "2000_2025", True, 0.002, False, 2, 8),
        ("FF_S2_H6_2000_M",    K_SPRINGBOARD, 6, "2000_2025", True, 0.000, True,  2, 8),
    ]
    stage2 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda s: run_ada_bal4(*s), s2_specs):
            stage2.append(r)
            print(f"  {r['tag']:<22s} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} (12m {r['bal_HO_12m']:+.3f}) "
                  f"| 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f} (12m {r['mean4_HO_12m']:+.3f})")

    s1_compact = [{k: v for k, v in r.items() if k != "leg1"} for r in stage1]
    out_path = OUT_DIR / "bal4_freeform_homotopy_results.json"
    out_path.write_text(json.dumps({
        "k_springboard": K_SPRINGBOARD,
        "mlr_springboard": mlr_ref,
        "stage1": s1_compact,
        "stage2": stage2,
    }, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
