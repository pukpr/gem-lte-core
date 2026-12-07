#!/usr/bin/env python3
"""
4-Leg Baltic MSL (BAL4) Reconciliation: Archived Z52 vs. Bessel-Free TIDES=MEEUS_MAIN & MEEUS_R3
with Arch-Cancelling IR (Train 1880-2000 -> Strictly OOS Holdout 2000-2020).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/bal4_meeus_reconcile"
OUT_DIR.mkdir(parents=True, exist_ok=True)
dlod_link = OUT_DIR / "dlod3.dat"
if not dlod_link.exists():
    dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

BAL4_LEGS = [
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
    ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
    ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def run_case(spec):
    name, tides, besk, ir_val, use_ar2, extra_resp = spec
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")

    p = json.loads(json.dumps(SEED_P))
    p["besk"] = float(besk)
    p["IR"] = float(ir_val)
    p["ltep"] = [float(SEED_P["ltep"][0]), float(SEED_P["ltep"][1])]
    p["harm"] = list(MOD_HARM)
    if tides == "MEEUS_MAIN":
        p["bg"] = float(MAIN_PARAMS["ImpulseBG"])
        p["ma"] = 1.0 - float(MAIN_PARAMS["integration_B8"])
        p["mp"] = float(MAIN_PARAMS["integration_C8"])
        p["init"] = 0.285217144096765
    elif tides == "MEEUS_R3":
        p["bg"] = 0.815510093711267
        p["init"] = 0.0

    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (fn, src) in enumerate(BAL4_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    tides_block = f"TIDES                          {tides}\n"
    if tides == "POLY":
        tides_block += "POLY_TIER                      Z52\n"
    else:
        tides_block += "DLOD_REF                       FALSE\n"
    if use_ar2:
        tides_block += "IIR_AR2                        TRUE\n"

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
NM                             2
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
{tides_block}{extra_resp}"""
    (d / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1880.0", "TRAIN_END": "2000.0",
        "TREND": "TRUE", "ACCEL": "FALSE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "2", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    leg_scores = {}
    leg1_series = None
    for i, (fn, _) in enumerate(BAL4_LEGS, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = t < 2000.0
        ho = (t >= 2000.0) & (t < 2020.0)
        ho_all = t >= 2000.0
        leg_scores[fn] = {
            "TR": corr(o[tr], m[tr]),
            "HO_2000_2020": corr(o[ho], m[ho]),
            "HO_12m": corr(ma12(o)[ho], ma12(m)[ho]),
            "HO_all": corr(o[ho_all], m[ho_all]),
        }
        if i == 1:
            leg1_series = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}

    mean_tr = float(np.mean([v["TR"] for v in leg_scores.values()]))
    mean_ho = float(np.mean([v["HO_2000_2020"] for v in leg_scores.values()]))
    return {
        "name": name, "tides": tides, "besk": besk, "ir": ir_val,
        "bal_TR": leg_scores["baltic_3pt_na.dat"]["TR"],
        "bal_HO": leg_scores["baltic_3pt_na.dat"]["HO_2000_2020"],
        "bal_HO_12m": leg_scores["baltic_3pt_na.dat"]["HO_12m"],
        "mean4_TR": mean_tr, "mean4_HO": mean_ho,
        "legs": leg_scores, "leg1": leg1_series,
    }


def main():
    base_ir = float(SEED_P.get("IR", -0.0734))
    r3_extra = """IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
"""
    main_extra = f"""IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {float(MAIN_PARAMS['impulseWidth']):.12f}
INPUT_FIR1                     0.0
INPUT_FIR2                     0.0
"""
    cases = [
        ("B1_Z52_Archived_Besk020",    "POLY",       float(SEED_P.get("besk", 0.20)), base_ir, False, ""),
        ("B2_MEEUS_MAIN_Besk0_IRbase", "MEEUS_MAIN", 0.0000, base_ir, True, main_extra),
        ("B3_MEEUS_MAIN_Besk0_IRm050", "MEEUS_MAIN", 0.0000, -0.5000, True, main_extra),
        ("B4_MEEUS_MAIN_Besk0_IRm090", "MEEUS_MAIN", 0.0000, -0.9000, True, main_extra),
        ("B5_MEEUS_R3_Besk0_IRbase",   "MEEUS_R3",   0.0000, base_ir, True, r3_extra),
        ("B6_MEEUS_R3_Besk0_IRm090",   "MEEUS_R3",   0.0000, -0.9000, True, r3_extra),
    ]

    print(f"=== 4-LEG BAL4 RECONCILIATION: ARCHIVED Z52 vs. MEEUS_MAIN & MEEUS_R3 (Train 1880-2000 -> HO 2000-2020) ===")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_case, cases):
            results.append(res)
            print(f"  {res['name']:<28s} | baltic_3pt TR={res['bal_TR']:+.4f}, HO={res['bal_HO']:+.4f} (12m {res['bal_HO_12m']:+.4f}) "
                  f"| 4-Leg Mean TR={res['mean4_TR']:+.4f}, HO={res['mean4_HO']:+.4f}")

    out_path = OUT_DIR / "bal4_meeus_reconcile.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
