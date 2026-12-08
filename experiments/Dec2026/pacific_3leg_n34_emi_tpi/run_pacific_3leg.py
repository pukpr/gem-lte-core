#!/usr/bin/env python3
"""
3-Leg Pacific Co-Fit: nino34.dat + emi.dat + tpi.dat
====================================================
Tests two clean Even-Parity equatorial manifolds (0 free tidal parameters
MEEUS_R3 with SOI_SEED front-end, and pure-algebraic EQ8 warm-seeded LPAP)
across three validation protocols:
  - 1880-2000 Train -> 2000-2018/2024 Forward Holdout
  - 1940-1970 Excluded Mid-Century Holdout
  - 1950-2000 Train -> 70-yr Backward OOB (1880-1949) + Forward HO (2000-2018/24)
Plus 1-leg individual MEEUS_R3 baselines on 1880-2000 -> 2000-2018/24 to
measure whether 3-leg co-fitting lifts out-of-sample skill.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/pacific_3leg_n34_emi_tpi"
ENSO_OPT = EXP / "Feb2026/enso_opt"
DATA_DIR = EXP / "Dec2026/data"

EQ8_P = json.loads((EXP / "Dec2026/bal4_meeus_drac/NINO_EQ8_WS_NM1_H6/lt.exe.p").read_text())
M3_P = json.loads((EXP / "Dec2026/kaplan89_meeus_r3/SWEEP_D_Clean1950_2000/kN000_W130/lt.exe.p").read_text())

LEGS_3 = [("nino34", "nino34.dat"), ("emi", "emi.dat"), ("tpi", "tpi.dat")]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def run_job(spec):
    tag, family, legs, nm, n_harm, wridge, exclude, t_start, t_end, rounds, iters = spec
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    for i, (lname, fname) in enumerate(legs, start=1):
        shutil.copy2(DATA_DIR / fname, wd / fname)
        if len(legs) > 1:
            (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fname}\n")

    if family == "M3":
        p = json.loads(json.dumps(M3_P))
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
        p["besk"] = 0.0
        nh_str = " ".join(["1"] * n_harm)
        resp_extra = f"""TIDES                          MEEUS_R3
DLOD_REF                       FALSE
IIR_AR2                        TRUE
YEAR                           0.00803700
IMPULSE_BG                     0.815510093711267
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
OUT_FILTER                     NONE
"""
    else:
        p = json.loads(json.dumps(EQ8_P))
        k1 = float(p["ltep"][0])
        p["ltep"] = [k1] if nm == 1 else [k1, k1 * 1.6180339]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
        p["besk"] = 0.0
        p["IR"] = 0.0
        nh_str = " ".join(["1"] * n_harm)
        resp_extra = """TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
YEAR                           0.00000000
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
"""

    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    leg_line = f"CLIMATE_INDEX                  {legs[0][1]}\n" if len(legs) == 1 else "LEG_WINDINGS                   FALSE\n"
    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           32
NH                             "{nh_str}"
NM                             {nm}
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           {len(legs)}
{leg_line}{resp_extra}TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge}
"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE" if exclude else "FALSE",
        "TRAIN_START": f"{t_start:.1f}",
        "TRAIN_END": f"{t_end:.1f}",
        "MATHIEU_ANN": "TRUE",
        "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "2",
        "TIMEOUT": "0",
        "REFINE": "TRUE",
        "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    out_legs = {}
    for i, (lname, _) in enumerate(legs, start=1):
        csv = wd / (f"lte_results.{i}.csv" if len(legs) > 1 else "lte_results.csv")
        a = np.loadtxt(csv, delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        if exclude:
            m_ho = (t >= t_start) & (t < t_end)
            m_tr = ~m_ho
            metrics = {
                "TR": round(corr(o[m_tr], m[m_tr]), 4),
                "HO": round(corr(o[m_ho], m[m_ho]), 4),
                "HO_detr": round(detrend_corr(t[m_ho], o[m_ho], m[m_ho]), 4),
                "Full": round(corr(o, m), 4),
            }
        elif t_start > 1900.0:
            m_tr = (t >= t_start) & (t < t_end)
            m_bk = t < t_start
            m_fw = t >= t_end
            metrics = {
                "TR": round(corr(o[m_tr], m[m_tr]), 4),
                "Back_OOB": round(corr(o[m_bk], m[m_bk]), 4),
                "HO": round(corr(o[m_fw], m[m_fw]), 4),
                "HO_detr": round(detrend_corr(t[m_fw], o[m_fw], m[m_fw]), 4),
                "Full": round(corr(o, m), 4),
            }
        else:
            m_tr = (t >= t_start) & (t < t_end)
            m_ho = t >= t_end
            metrics = {
                "TR": round(corr(o[m_tr], m[m_tr]), 4),
                "HO": round(corr(o[m_ho], m[m_ho]), 4),
                "HO_detr": round(detrend_corr(t[m_ho], o[m_ho], m[m_ho]), 4),
                "Full": round(corr(o, m), 4),
            }
        metrics["t"] = t.tolist()
        metrics["obs"] = o.tolist()
        metrics["mod"] = m.tolist()
        out_legs[lname] = metrics

    mean_tr = float(np.mean([v["TR"] for v in out_legs.values()]))
    mean_ho = float(np.mean([v["HO"] for v in out_legs.values()]))
    return {
        "tag": tag, "family": family, "n_legs": len(legs), "nm": nm, "n_harm": n_harm,
        "exclude": exclude, "t_start": t_start, "t_end": t_end,
        "mean_TR": round(mean_tr, 4), "mean_HO": round(mean_ho, 4),
        "legs": out_legs,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")

    specs = [
        # 3-leg MEEUS_R3 (0 free tidal params, SOI_SEED front-end)
        ("P3_M3_H1_2000",  "M3",  LEGS_3, 3, 1, 0.002, False, 1880.0, 2000.0, 3, 12),
        ("P3_M3_H4_2000",  "M3",  LEGS_3, 3, 4, 0.005, False, 1880.0, 2000.0, 3, 12),
        ("P3_M3_H4_1940",  "M3",  LEGS_3, 3, 4, 0.005, True,  1940.0, 1970.0, 3, 12),
        ("P3_M3_H4_5000",  "M3",  LEGS_3, 3, 4, 0.005, False, 1950.0, 2000.0, 3, 12),
        # 3-leg EQ8 pure algebraic (zero IIR, besk=0)
        ("P3_EQ8_H6_2000", "EQ8", LEGS_3, 1, 6, 0.005, False, 1880.0, 2000.0, 3, 12),
        ("P3_EQ8_H6_1940", "EQ8", LEGS_3, 1, 6, 0.005, True,  1940.0, 1970.0, 3, 12),
        # 1-leg individual MEEUS_R3 baselines (same H=4, 1880-2000 -> 2000-2018/24)
        ("P1_N34_M3_H4",   "M3",  [("nino34", "nino34.dat")], 3, 4, 0.005, False, 1880.0, 2000.0, 3, 12),
        ("P1_EMI_M3_H4",   "M3",  [("emi", "emi.dat")],       3, 4, 0.005, False, 1880.0, 2000.0, 3, 12),
        ("P1_TPI_M3_H4",   "M3",  [("tpi", "tpi.dat")],       3, 4, 0.005, False, 1880.0, 2000.0, 3, 12),
    ]
    print("=== 3-LEG PACIFIC CO-FIT: nino34 + emi + tpi ===", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for r in ex.map(run_job, specs):
            results.append(r)
            leg_str = "  ".join(
                f"{k}: TR={v['TR']:+.3f}/HO={v['HO']:+.3f}" + (f"/Bk={v['Back_OOB']:+.3f}" if "Back_OOB" in v else "")
                for k, v in r["legs"].items()
            )
            print(f"  {r['tag']:<16s} | mean TR={r['mean_TR']:+.3f} HO={r['mean_HO']:+.3f} | {leg_str}", flush=True)

    out_json = OUT / "pacific_3leg_results.json"
    out_json.write_text(json.dumps({"runs": results}, indent=2))
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
