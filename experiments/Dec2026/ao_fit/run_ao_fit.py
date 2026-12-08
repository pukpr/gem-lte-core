#!/usr/bin/env python3
"""
Arctic Oscillation (ao.dat, 1950-2026.6) Model Fit Using Baltic & NAO Seeds
===========================================================================
Full monthly resolution (F9=0, besk=0, IIR_AR2=FALSE, DLOD_REF=TRUE, YEAR=365.2450 d)
across BOTH:
  - Split A: 2000-2026.6 Forward Holdout (Train 1950-2000, 50 yr -> Test 26.6 yr)
  - Split B: 1975-1995 Contiguous Mid-Span Holdout (Train 1950-75 + 1995-2026.6 -> Test 20 yr)

Compares 5 seeds/configurations head-to-head:
  1. Baltic Draconic WARNE_18 Zero-Shot (H=1 & H=1..6, zero polish)
  2. Baltic FF_S2_H6 Seed -> Single-leg AO REFINE (H=4 & H=6, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  3. NAO NAOBAL_H6 Seed   -> Single-leg AO REFINE (H=4 & H=6, WRIDGE=0.005, ANCHOR_SEED=TRUE)
  4. Joint 3-Leg High-Latitude Ensemble (AO + Baltic + NAO, LEGS=3, LEG_P=PARAMS, H=4 & H=6)
  5. Even-Parity TIDES=MEEUS_R3 Control on AO (testing parity_lines prediction: p_odd=0.000 vs p_even=0.954)
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/ao_fit"
OUT.mkdir(parents=True, exist_ok=True)
dl = OUT / "dlod3.dat"
if not dl.exists():
    dl.symlink_to(EXP / "Dec2026/dlod3.dat")

ENSO_OPT = EXP / "Feb2026/enso_opt"
DATA = EXP / "Dec2026/data"
AO_DAT = (DATA / "ao.dat").resolve()
BAL_DAT = (DATA / "baltic_3pt_na.dat").resolve()
NAO_DAT = (DATA / "nao.dat").resolve()

BAL_SEED_P = json.loads((EXP / "Dec2026/bal4_meeus_drac/FF_S2_H6_2000/lt.exe.p").read_text())
NAO_SEED_P = json.loads((EXP / "Dec2026/nao_baltic_amo_tna/NAOBAL_H6_IR0_2000/lt.exe.p").read_text())
SOI_SEED_P = json.loads((EXP / "Dec2026/soi/lt.exe.p").read_text())
WARNE = json.loads((EXP / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450
K_SPRING = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def prep_seed_p(seed_p, n_harm, tides_mode="DEFAULT"):
    p = json.loads(json.dumps(seed_p))
    if tides_mode == "MEEUS_R3":
        p["besk"] = 0.0
        p["IR"] = 0.0
        p["ltep"] = [0.25]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
    else:
        p["besk"] = 0.0
        p["IR"] = 0.0
        p["ltep"] = [float(p["ltep"][0])]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
    return p


def run_ao_single(tag, seed_p, n_harm, split, refine=True, wridge=0.005, tides_mode="DEFAULT", anchor=True):
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(AO_DAT, wd / "ao.dat")

    p = prep_seed_p(seed_p, n_harm, tides_mode=tides_mode)
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = 0.0 if tides_mode == "MEEUS_R3" else (OPT_YEAR - ADA_YEAR_BASE)
    k_scale = max(1.0, abs(float(p["ltep"][0])) * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  ao.dat
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1950.0
INIT_DATE                      1950.0
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          {tides_mode}
DLOD_REF                       {"FALSE" if tides_mode == "MEEUS_R3" else "TRUE"}
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {"0.0" if tides_mode == "MEEUS_R3" else "296.0"}
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (wd / "lt.exe.resp").write_text(resp)

    if split == "2000_2026":
        excl, tr_s, tr_e = "FALSE", "1950.0", "2000.0"
    else:
        excl, tr_s, tr_e = "TRUE", "1975.0", "1995.0"

    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.06",
        "REFINE_ANCHOR_SEED": "TRUE" if anchor else "FALSE",
        "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    if refine:
        env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    m_tr = (t < 2000.0) if split == "2000_2026" else ((t < 1975.0) | (t >= 1995.0))
    m_ho = ~m_tr
    return {
        "tag": tag, "split": split, "n_harm": n_harm, "refine": refine, "tides": tides_mode,
        "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
        "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
    }


def run_ao_3leg(tag, seed_p, n_harm, split, wridge=0.005):
    """Joint 3-Leg High-Latitude Annular Ensemble: AO + Baltic + NAO (1950-2026 common window)."""
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    p = prep_seed_p(seed_p, n_harm, tides_mode="DEFAULT")
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    # Trim Baltic & NAO to 1950+ so all 3 legs share the exact 1950-2026 high-latitude window
    legs3 = [("ao.dat", AO_DAT), ("baltic_3pt_na.dat", BAL_DAT), ("nao.dat", NAO_DAT)]
    for i, (fn, src) in enumerate(legs3, 1):
        arr = np.loadtxt(src)
        arr = arr[arr[:, 0] >= 1950.0]
        np.savetxt(wd / fn, arr, fmt="%.6f %.6f")
        (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (wd / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = OPT_YEAR - ADA_YEAR_BASE
    k_scale = max(1.0, abs(float(p["ltep"][0])) * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1950.0
INIT_DATE                      1950.0
STRICT_IDATE                   TRUE
LEGS                           3
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (wd / "lt.exe.resp").write_text(resp)

    if split == "2000_2026":
        excl, tr_s, tr_e = "FALSE", "1950.0", "2000.0"
    else:
        excl, tr_s, tr_e = "TRUE", "1975.0", "1995.0"

    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.06",
        "REFINE_ANCHOR_SEED": "TRUE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    ao_ser = None
    for i, (fn, _) in enumerate(legs3, 1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        m_tr = (t < 2000.0) if split == "2000_2026" else ((t < 1975.0) | (t >= 1995.0))
        m_ho = ~m_tr
        legs_out[fn] = {"TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho])}
        if i == 1:
            ao_ser = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}
    return {
        "tag": tag, "split": split, "n_harm": n_harm,
        "TR": legs_out["ao.dat"]["TR"], "HO": legs_out["ao.dat"]["HO"],
        "legs": legs_out, **ao_ser,
    }


def main():
    print("=== AO (ao.dat, 1950-2026.6) FIT USING BALTIC & NAO SEEDS (FULL MONTHLY RESOLUTION) ===", flush=True)
    single_specs = [
        # (tag, seed_p, n_harm, split, refine, wridge, tides_mode, anchor)
        ("AO_BAL_Z_H1_2000",   BAL_SEED_P, 1, "2000_2026", False, 0.000, "DEFAULT",  True),
        ("AO_BAL_Z_H6_2000",   BAL_SEED_P, 6, "2000_2026", False, 0.000, "DEFAULT",  True),
        ("AO_BAL_REF_H4_2000", BAL_SEED_P, 4, "2000_2026", True,  0.005, "DEFAULT",  True),
        ("AO_BAL_REF_H6_2000", BAL_SEED_P, 6, "2000_2026", True,  0.005, "DEFAULT",  True),
        ("AO_NAO_Z_H1_2000",   NAO_SEED_P, 1, "2000_2026", False, 0.000, "DEFAULT",  True),
        ("AO_NAO_REF_H4_2000", NAO_SEED_P, 4, "2000_2026", True,  0.005, "DEFAULT",  True),
        ("AO_NAO_REF_H6_2000", NAO_SEED_P, 6, "2000_2026", True,  0.005, "DEFAULT",  True),
        ("AO_EVEN_M3_2000",    SOI_SEED_P, 4, "2000_2026", True,  0.005, "MEEUS_R3", False),
        ("AO_BAL_Z_H1_1975",   BAL_SEED_P, 1, "1975_1995", False, 0.000, "DEFAULT",  True),
        ("AO_BAL_REF_H6_1975", BAL_SEED_P, 6, "1975_1995", True,  0.005, "DEFAULT",  True),
        ("AO_NAO_REF_H6_1975", NAO_SEED_P, 6, "1975_1995", True,  0.005, "DEFAULT",  True),
        ("AO_EVEN_M3_1975",    SOI_SEED_P, 4, "1975_1995", True,  0.005, "MEEUS_R3", False),
    ]
    res_single = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(lambda s: run_ao_single(*s), single_specs):
            res_single.append(r)
            print(f"  {r['tag']:<22s} | [{r['split']}] AO TR={r['TR']:+.3f} HO={r['HO']:+.3f}", flush=True)

    print("\n=== JOINT 3-LEG HIGH-LATITUDE ANNULAR ENSEMBLE (AO + BALTIC + NAO) ===", flush=True)
    leg3_specs = [
        ("AO3_BAL_H4_2000", BAL_SEED_P, 4, "2000_2026", 0.005),
        ("AO3_BAL_H6_2000", BAL_SEED_P, 6, "2000_2026", 0.005),
        ("AO3_NAO_H6_2000", NAO_SEED_P, 6, "2000_2026", 0.005),
        ("AO3_BAL_H6_1975", BAL_SEED_P, 6, "1975_1995", 0.005),
        ("AO3_NAO_H6_1975", NAO_SEED_P, 6, "1975_1995", 0.005),
    ]
    res_3leg = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda s: run_ao_3leg(*s), leg3_specs):
            res_3leg.append(r)
            lg = r["legs"]
            print(f"  {r['tag']:<20s} | [{r['split']}] AO TR/HO={lg['ao.dat']['TR']:+.3f}/{lg['ao.dat']['HO']:+.3f} "
                  f"| BAL HO={lg['baltic_3pt_na.dat']['HO']:+.3f} | NAO HO={lg['nao.dat']['HO']:+.3f}", flush=True)

    out_path = OUT / "ao_fit_results.json"
    out_path.write_text(json.dumps({"single": res_single, "joint3": res_3leg}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
