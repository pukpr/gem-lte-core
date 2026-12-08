#!/usr/bin/env python3
"""
NAO Warm-Seed & Joint 4-Leg North Atlantic Arc (ATL4: NAO, Baltic, AMO, TNA)
============================================================================
Full monthly resolution (F9=0, besk=0, IIR_AR2=FALSE) across full 1880-2025 span,
evaluated on BOTH 1940-1970 contiguous holdout and 2000-2025 forward holdout:
  Stage 1: Baltic Draconic WARNE_18 (YEAR=365.2450 d) as a warm seed on nao.dat
           (zero-shot H=1, 4, 6, 8 + REFINE H=6, comparing IR=0.0 vs IR=-0.90).
  Stage 2: Joint 4-Leg ATL4 (nao.dat, baltic_3pt_na.dat, amo.dat, tna.dat) with
           LEG_WINDINGS=TRUE, LEG_P=PARAMS (NAO gets IR=-0.90, Baltic/AMO/TNA get IR=0.0):
           - ATL4 Free-Form Draconic (WARNE_18, YEAR=365.2450 d, H=1..6, REFINE)
           - ATL4 Free-Form Draconic + M_t 66-yr AMO Arch (hybrid low-freq + Draconic)
           - ATL4 Native MEEUS_MAIN (NM=1 H=6, init=0.285217, NAO IR=-0.90) for direct contrast!
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/nao_baltic_amo_tna"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())
WARNE = json.loads((ROOT / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450   # Pinned optimal annual clock from H1<->H2 stationarity audit!
K_SPRING = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)

ATL4_LEGS = [
    ("nao.dat",           (DATA_DIR / "nao.dat").resolve()),
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("amo.dat",           (DATA_DIR / "amo.dat").resolve()),
    ("tna.dat",           (DATA_DIR / "tna.dat").resolve()),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def wrap_pi(x):
    return float((x + np.pi) % (2.0 * np.pi) - np.pi)


def build_warne_lp52(year_len=OPT_YEAR):
    lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    dt = float(WARNE["DeltaTime"])
    yr0 = float(WARNE["Year"])
    used = set()
    for per, amp, ph in zip(WARNE["Periods"], WARNE["PeriodsAmp"], WARNE["PeriodsPhase"]):
        P = float(per)
        diffs = [abs(abs(row[0]) - P) / P for row in lp52]
        j = int(np.argmin(diffs))
        if diffs[j] < 0.0005 and j not in used:
            used.add(j)
            P_lt = lp52[j][0]
            t_mid = 1953.0
            ph_w_mid = 2.0 * np.pi * (t_mid + dt) * yr0 / P + float(ph)
            if P_lt > 0:
                ph_lt = wrap_pi(ph_w_mid - 2.0 * np.pi * t_mid * year_len / P_lt)
                lp52[j][1] = float(amp); lp52[j][2] = ph_lt
            else:
                ph_lt = wrap_pi(-(ph_w_mid - 2.0 * np.pi * t_mid * year_len / abs(P_lt)))
                lp52[j][1] = -float(amp); lp52[j][2] = ph_lt
    return lp52


WARNE_LP52 = build_warne_lp52(OPT_YEAR)


def make_clean_p(n_harm, ltep1, ir_val=0.0, tides_mode="DEFAULT", init_val=None):
    p = json.loads(json.dumps(SEED_P))
    for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
              "sem1", "sem2", "cw1", "cw2", "mp", "mb", "besk", "shfT", "year"]:
        p[k] = 0.0
    p["IR"] = float(ir_val)
    if tides_mode == "MEEUS_MAIN":
        p["delB"] = 0.0833333333
        p["asym"] = 1.0
        p["ma"] = 0.005   # ~16 yr ocean-atmosphere memory for MEEUS_MAIN
        p["init"] = 0.285217144096765 if init_val is None else float(init_val)
        p["ltep"] = [float(ltep1)]
    else:
        p["delB"] = 0.0833333333
        p["asym"] = float(WARNE["Hold"]) * float(WARNE["Imp_Amp"])
        p["ma"] = float(WARNE["Hold"])
        p["init"] = float(WARNE["Initial"]) if init_val is None else float(init_val)
        p["lpap"] = WARNE_LP52
        p["ltep"] = [float(ltep1)]
    p["harm"] = [float(h) for h in range(1, n_harm + 1)]
    return p


def run_nao_single(tag, n_harm, split, ir_val=0.0, refine=False, wridge=0.0, tides_mode="DEFAULT"):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(ATL4_LEGS[0][1], d / "nao.dat")

    ltep1 = 0.45 if tides_mode == "MEEUS_MAIN" else K_SPRING
    p = make_clean_p(n_harm, ltep1, ir_val=ir_val, tides_mode=tides_mode)
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = 0.0 if tides_mode == "MEEUS_MAIN" else (OPT_YEAR - ADA_YEAR_BASE)
    k_scale = max(1.0, ltep1 * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  nao.dat
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1882.0
INIT_DATE                      1882.0
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          {tides_mode}
DLOD_REF                       {"FALSE" if tides_mode == "MEEUS_MAIN" else "TRUE"}
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {"0.0" if tides_mode == "MEEUS_MAIN" else "296.0"}
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (d / "lt.exe.resp").write_text(resp)

    excl, tr_s, tr_e = ("TRUE", "1940.0", "1970.0") if split == "1940_1970" else ("FALSE", "1882.0", "2000.0")
    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "TRUE" if wridge > 0 else "FALSE",
        "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    if refine:
        env_e = env.copy()
        env_e["REFINE"] = "FALSE"
        env_e["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(d / "lte_results.csv", delimiter=",")
    ok = (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    m_tr = ((t < 1940.0) | (t >= 1970.0)) if split == "1940_1970" else (t < 2000.0)
    m_ho = ~m_tr
    return {
        "tag": tag, "split": split, "n_harm": n_harm, "ir": ir_val, "refine": refine,
        "tides": tides_mode, "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
    }


def run_atl4(tag, n_harm, split, nao_ir=-0.90, wridge=0.002, tides_mode="DEFAULT", refine=True):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    ltep1 = 0.45 if tides_mode == "MEEUS_MAIN" else K_SPRING
    p_base = make_clean_p(n_harm, ltep1, ir_val=0.0, tides_mode=tides_mode)
    (d / "lt.exe.p").write_text(json.dumps(p_base, indent=2) + "\n")

    leg_irs = [nao_ir, 0.0, 0.0, 0.0]  # NAO gets IR=-0.90 (cancels 66-yr arch); Baltic/AMO/TNA keep IR=0
    for i, ((fn, src), ir_i) in enumerate(zip(ATL4_LEGS, leg_irs), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        p_i = make_clean_p(n_harm, ltep1, ir_val=ir_i, tides_mode=tides_mode)
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p_i, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = 0.0 if tides_mode == "MEEUS_MAIN" else (OPT_YEAR - ADA_YEAR_BASE)
    k_scale = max(1.0, ltep1 * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1882.0
INIT_DATE                      1882.0
STRICT_IDATE                   TRUE
LEGS                           4
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          {tides_mode}
DLOD_REF                       {"FALSE" if tides_mode == "MEEUS_MAIN" else "TRUE"}
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {"0.0" if tides_mode == "MEEUS_MAIN" else "296.0"}
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (d / "lt.exe.resp").write_text(resp)

    excl, tr_s, tr_e = ("TRUE", "1940.0", "1970.0") if split == "1940_1970" else ("FALSE", "1882.0", "2000.0")
    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.05",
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
    series_out = {}
    for i, (fn, _) in enumerate(ATL4_LEGS, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        m_tr = ((t < 1940.0) | (t >= 1970.0)) if split == "1940_1970" else (t < 2000.0)
        m_ho = ~m_tr
        legs_out[fn] = {"TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho])}
        series_out[fn] = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}

    return {
        "tag": tag, "split": split, "n_harm": n_harm, "nao_ir": nao_ir, "tides": tides_mode,
        "mean4_TR": float(np.mean([v["TR"] for v in legs_out.values()])),
        "mean4_HO": float(np.mean([v["HO"] for v in legs_out.values()])),
        "legs": legs_out, "series": series_out,
    }


def main():
    print("=== STAGE 1: BALTIC DRACONIC WARM SEED ON NAO (FULL MONTHLY RESOLUTION) ===", flush=True)
    s1_specs = [
        ("NAO_Z_H1_IR0_2000",     1, "2000_2025",  0.00, False, 0.0,   "DEFAULT"),
        ("NAO_Z_H1_IRm90_2000",   1, "2000_2025", -0.90, False, 0.0,   "DEFAULT"),
        ("NAO_Z_H6_IR0_2000",     6, "2000_2025",  0.00, False, 0.0,   "DEFAULT"),
        ("NAO_Z_H6_IRm90_2000",   6, "2000_2025", -0.90, False, 0.0,   "DEFAULT"),
        ("NAO_R_H6_IR0_2000",     6, "2000_2025",  0.00, True,  0.002, "DEFAULT"),
        ("NAO_R_H6_IRm90_2000",   6, "2000_2025", -0.90, True,  0.002, "DEFAULT"),
        ("NAO_R_H6_IR0_1940",     6, "1940_1970",  0.00, True,  0.002, "DEFAULT"),
        ("NAO_R_H6_IRm90_1940",   6, "1940_1970", -0.90, True,  0.002, "DEFAULT"),
        ("NAO_MM_H6_IRm90_2000",  6, "2000_2025", -0.90, True,  0.002, "MEEUS_MAIN"),
    ]
    stage1 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(lambda s: run_nao_single(*s), s1_specs):
            stage1.append(r)
            print(f"  {r['tag']:<24s} | [{r['split']}] TR={r['TR']:+.3f} HO={r['HO']:+.3f}", flush=True)

    print("\n=== STAGE 2: JOINT 4-LEG ATL4 (NAO, BALTIC, AMO, TNA) REFINE ===", flush=True)
    s2_specs = [
        ("ATL4_DRAC_H6_IR0_2000",    6, "2000_2025",  0.00, 0.002, "DEFAULT",    True),
        ("ATL4_DRAC_H6_IRm90_2000",  6, "2000_2025", -0.90, 0.002, "DEFAULT",    True),
        ("ATL4_DRAC_H6_IRm90_1940",  6, "1940_1970", -0.90, 0.002, "DEFAULT",    True),
        ("ATL4_MM_H6_IRm90_2000",    6, "2000_2025", -0.90, 0.002, "MEEUS_MAIN", True),
        ("ATL4_MM_H6_IRm90_1940",    6, "1940_1970", -0.90, 0.002, "MEEUS_MAIN", True),
    ]
    stage2 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda s: run_atl4(*s), s2_specs):
            stage2.append(r)
            lg = r["legs"]
            print(f"  {r['tag']:<26s} | 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f} | "
                  f"NAO {lg['nao.dat']['HO']:+.3f}, BAL {lg['baltic_3pt_na.dat']['HO']:+.3f}, "
                  f"AMO {lg['amo.dat']['HO']:+.3f}, TNA {lg['tna.dat']['HO']:+.3f}", flush=True)

    out_path = OUT_DIR / "nao_atl4_results.json"
    out_path.write_text(json.dumps({"stage1": stage1, "stage2": stage2}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
