#!/usr/bin/env python3
"""
BAL4 Staged Winding-Ladder Homotopy (TR -> 0.70+ while Tracking Manifold Sensitivity)
====================================================================================
Starts from the winning free-form Draconic-led LPAP manifold (FF_S2_H6: 4-Leg TR ~ +0.53,
HO ~ +0.26 on BOTH 1940-1970 and 2000-2025 at full monthly resolution) and climbs the
winding ladder step-by-step via seeded homotopy + Sobolev WRIDGE + REFINE_ANCHOR_SEED:
  Rung 1: NM=1, H=1..6   (baseline from FF_S2_H6)
  Rung 2: NM=1, H=1..12  (seeded from Rung 1, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  Rung 3: NM=1, H=1..16  (seeded from Rung 2, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  Rung 4: NM=2, H=1..12  (2nd winding mode seeded from Rung 1, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  Rung 5: NM=2, H=1..16  (2nd winding mode seeded from Rung 4, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  Rung 6: NM=2, H=1..20  (high-winding test toward TR > 0.70, WRIDGE=0.003, ANCHOR_SEED=TRUE)
Evaluated at FULL MONTHLY RESOLUTION across all 4 Baltic gauges (BAL4) on BOTH
1940-1970 and 2000-2025 holdouts.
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
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"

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


def run_rung(tag, seed_dir, split, nm, n_harm, wridge=0.005, anchor_seed=True,
             harm_screen=False, k2_ratio=1.618, rounds=2, iters=8):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    # Load polished seed lt.exe.p and per-leg lt.exe.p.{i}
    p_base = json.loads((seed_dir / "lt.exe.p").read_text())

    def adapt_p(p_in):
        p = json.loads(json.dumps(p_in))
        lt = list(p["ltep"])
        if nm == 1:
            p["ltep"] = [lt[0]]
        else:
            k1 = lt[0]
            k2 = lt[1] if len(lt) >= 2 else (k1 * k2_ratio)
            p["ltep"] = [k1, k2]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
        return p

    (d / "lt.exe.p").write_text(json.dumps(adapt_p(p_base), indent=2) + "\n")
    for i, (fn, src) in enumerate(BAL4_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        leg_seed = seed_dir / f"lt.exe.p.{i}"
        p_leg = json.loads(leg_seed.read_text()) if leg_seed.exists() else p_base
        (d / f"lt.exe.p.{i}").write_text(json.dumps(adapt_p(p_leg), indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    if split == "1940_1970":
        excl, tr_s, tr_e = "TRUE", "1940.0", "1970.0"
    else:
        excl, tr_s, tr_e = "FALSE", "1880.0", "2000.0"

    k_scale = max(1.0, abs(float(p_base["ltep"][0])) * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {max(48, n_harm * 2)}
NH                             "{nh_str}"
NM                             {nm}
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
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (d / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.08",
        "REFINE_ANCHOR_SEED": "TRUE" if anchor_seed else "FALSE",
        "REFINE_HARM_SCREEN": "TRUE" if harm_screen else "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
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
        legs_out[fn] = {"TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho])}
        if i == 1:
            leg1 = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}

    return {
        "tag": tag, "split": split, "nm": nm, "n_harm": n_harm,
        "wridge": wridge, "anchor_seed": anchor_seed,
        "bal_TR": legs_out["baltic_3pt_na.dat"]["TR"],
        "bal_HO": legs_out["baltic_3pt_na.dat"]["HO"],
        "mean4_TR": float(np.mean([v["TR"] for v in legs_out.values()])),
        "mean4_HO": float(np.mean([v["HO"] for v in legs_out.values()])),
        "legs": legs_out, "leg1": leg1,
    }


def run_split_ladder(split):
    seed_h6 = OUT_DIR / ("FF_S2_H6_1940" if split == "1940_1970" else "FF_S2_H6_2000")
    res = []
    # Rung 2: NM=1, H=1..12 seeded from H=6
    r2 = run_rung(f"WL_NM1_H12_{split}", seed_h6, split, nm=1, n_harm=12, wridge=0.005, anchor_seed=True)
    res.append(r2)
    print(f"  {r2['tag']:<24s} | baltic_3pt TR={r2['bal_TR']:+.3f} HO={r2['bal_HO']:+.3f} | 4-Leg TR/HO={r2['mean4_TR']:+.3f}/{r2['mean4_HO']:+.3f}", flush=True)

    # Rung 3: NM=1, H=1..16 seeded from Rung 2
    r3 = run_rung(f"WL_NM1_H16_{split}", OUT_DIR / r2["tag"], split, nm=1, n_harm=16, wridge=0.005, anchor_seed=True)
    res.append(r3)
    print(f"  {r3['tag']:<24s} | baltic_3pt TR={r3['bal_TR']:+.3f} HO={r3['bal_HO']:+.3f} | 4-Leg TR/HO={r3['mean4_TR']:+.3f}/{r3['mean4_HO']:+.3f}", flush=True)

    # Rung 4: NM=2, H=1..12 seeded from H=6 (adding 2nd winding mode)
    r4 = run_rung(f"WL_NM2_H12_{split}", seed_h6, split, nm=2, n_harm=12, wridge=0.005, anchor_seed=True, k2_ratio=1.618)
    res.append(r4)
    print(f"  {r4['tag']:<24s} | baltic_3pt TR={r4['bal_TR']:+.3f} HO={r4['bal_HO']:+.3f} | 4-Leg TR/HO={r4['mean4_TR']:+.3f}/{r4['mean4_HO']:+.3f}", flush=True)

    # Rung 5: NM=2, H=1..16 seeded from Rung 4
    r5 = run_rung(f"WL_NM2_H16_{split}", OUT_DIR / r4["tag"], split, nm=2, n_harm=16, wridge=0.004, anchor_seed=True)
    res.append(r5)
    print(f"  {r5['tag']:<24s} | baltic_3pt TR={r5['bal_TR']:+.3f} HO={r5['bal_HO']:+.3f} | 4-Leg TR/HO={r5['mean4_TR']:+.3f}/{r5['mean4_HO']:+.3f}", flush=True)

    # Rung 6: NM=2, H=1..20 seeded from Rung 5 (pushing toward TR > 0.70!)
    r6 = run_rung(f"WL_NM2_H20_{split}", OUT_DIR / r5["tag"], split, nm=2, n_harm=20, wridge=0.003, anchor_seed=True)
    res.append(r6)
    print(f"  {r6['tag']:<24s} | baltic_3pt TR={r6['bal_TR']:+.3f} HO={r6['bal_HO']:+.3f} | 4-Leg TR/HO={r6['mean4_TR']:+.3f}/{r6['mean4_HO']:+.3f}", flush=True)
    return res


def main():
    print("=== BAL4 STAGED WINDING-LADDER HOMOTOPY (FULL MONTHLY RESOLUTION) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run_split_ladder, "1940_1970")
        f2 = ex.submit(run_split_ladder, "2000_2025")
        all_res = f1.result() + f2.result()

    out_path = OUT_DIR / "bal4_winding_ladder_results.json"
    out_path.write_text(json.dumps({"rungs": all_res}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
