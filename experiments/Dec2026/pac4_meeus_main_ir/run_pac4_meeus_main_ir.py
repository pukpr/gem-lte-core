#!/usr/bin/env python3
"""
4-Leg Raw Pacific Optimization (NINO4, NINO3.4, NINO3, NINO1+2) under Analytic TIDES=MEEUS_MAIN
===============================================================================================
Signal-vs-Noise Investigation:
  - Uses UNFILTERED raw monthly NINO4, NINO3.4, NINO3, NINO1+2 (1882.0-2023.0, zero boxcar!)
  - Evaluates 4-leg zero-shot & refined MEEUS_MAIN (NM=2 54-DOF vs NM=6 66-DOF, besk=0, TREND=FALSE)
  - Sweeps per-leg IR (LEG_IR in [-0.50 .. +0.50]) and IR_SIDE (0, +1, -1) specifically on
    NINO3 and NINO1+2 to determine whether IR extracts genuine signal or fits noise!
  - Reports Raw 1-mo, Tri3, HP<3yr, HP<1yr, DTW+-3m, and Blind post-2018.6 on TR & HO.
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/pac4_meeus_main_ir"
SRC_DIR = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

LEGS = [
    ("NINO4",   "nino4_1882.dat"),
    ("NINO3.4", "nino34_1882.dat"),
    ("NINO3",   "nino3_1882.dat"),
    ("NINO1+2", "nino12_1882.dat"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri3(y):
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    return np.convolve(np.pad(y, 1, mode="edge"), w, mode="valid")[:len(y)]


def highpass(y, cutoff_yr, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="high")
    return filtfilt(b, a, y)


def dtw_band_corr(x, y, w=3):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    xz = (x - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y - np.mean(y)) / (np.std(y) + 1e-12)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        for j in range(max(0, i - w), min(n - 1, i + w) + 1):
            if i == 0 and j == 0: continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF; bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best: best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best: best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best: best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best; bt[i, j] = bdir
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0: break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1]), float(np.mean(np.abs(pi - pj)))


def eval_csv(csv_path: Path):
    arr = np.loadtxt(csv_path, delimiter=",")
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr   = (t >= 1882.0) & (t < 2000.0)
    m_tr50 = (t >= 1950.0) & (t < 2000.0)
    m_ho   = (t >= 2000.0) & (t <= 2023.0)
    m_b18  = (t >= 2018.6) & (t <= 2023.0)

    obs_t3  = tri3(obs);  mod_t3  = tri3(mod)
    obs_hp3 = highpass(obs, 3.0); mod_hp3 = highpass(mod, 3.0)
    obs_hp1 = highpass(obs, 1.0); mod_hp1 = highpass(mod, 1.0)
    ho_dtw, ho_lag = dtw_band_corr(obs[m_ho], mod[m_ho], w=3)

    return {
        "TR_raw":  corr(obs[m_tr], mod[m_tr]),
        "TR_t3":   corr(obs_t3[m_tr], mod_t3[m_tr]),
        "TR50_raw": corr(obs[m_tr50], mod[m_tr50]),
        "TR_hp3":  corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "TR_hp1":  corr(obs_hp1[m_tr], mod_hp1[m_tr]),
        "HO_raw":  corr(obs[m_ho], mod[m_ho]),
        "HO_t3":   corr(obs_t3[m_ho], mod_t3[m_ho]),
        "HO_hp3":  corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_hp1":  corr(obs_hp1[m_ho], mod_hp1[m_ho]),
        "HO_dtw3": ho_dtw, "HO_lag": ho_lag,
        "B18_raw": corr(obs[m_b18], mod[m_b18]),
    }


def run_pac4(name: str, nm: int, ltep: list, r0: float, refine: bool = False,
             leg_irs=None, ir_side: int = 0, wridge: float = 0.0005):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["IR"] = 0.0
    p["ma"] = 1.0 - float(MAIN_PARAMS["integration_B8"])
    p["mp"] = float(MAIN_PARAMS["integration_C8"])
    p["init"] = float(r0)
    p["delB"] = float(MAIN_PARAMS["impulsePhase"])
    p["asym"] = float(MAIN_PARAMS["impulseAmp"])
    p["ltep"] = [float(v) for v in ltep[:nm]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    for idx, (leg_nm, fname) in enumerate(LEGS, 1):
        shutil.copy2(BASE / fname, run_dir / fname)
        p_leg = dict(p)
        if leg_irs and leg_nm in leg_irs:
            p_leg["IR"] = float(leg_irs[leg_nm])
        (run_dir / f"lt.exe.p.{idx}").write_text(json.dumps(p_leg, indent=2) + "\n")
        leg_resp = f"CLIMATE_INDEX                  {fname}\n"
        if leg_irs and leg_nm in leg_irs and abs(leg_irs[leg_nm]) > 1e-9:
            leg_resp += f"LEG_IR                         {leg_irs[leg_nm]:.6f}\n"
        (run_dir / f"lt.exe.resp.{idx}").write_text(leg_resp)

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1"
NM                             {nm}
YEAR                           0.00803700
DECAY                          48.0
DTW                            3
IDATE                          1882.0000
INIT_DATE                      1882.0000
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           4
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          MEEUS_MAIN
DLOD_REF                       FALSE
TREND                          FALSE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
IR_SIDE                        {ir_side}
IIR_AR2                        TRUE
IMPULSE_BG                     {float(MAIN_PARAMS['ImpulseBG']):.12f}
IMPULSE_DC                     0.000000000000
IMPULSE_SIN_POW                {float(MAIN_PARAMS['impulseWidth']):.12f}
INPUT_FIR1                     0.000000000000
INPUT_FIR2                     0.000000000000
LTE_LEAD                       0
TRAIN_START                    1882.0000
TRAIN_END                      2000.0000
EXCLUDE                        FALSE
"""
    (run_dir / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": "4", "REFINE_ITERS": "10",
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "35",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    per_leg = {}
    for idx, (leg_nm, _) in enumerate(LEGS, 1):
        per_leg[leg_nm] = eval_csv(run_dir / f"lte_results.{idx}.csv")
    return per_leg


def run_single_ir(name: str, fname: str, nm: int, ltep: list, r0: float,
                  ir_val: float, ir_side: int = 0, ir_lag: int = 12):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BASE / fname, run_dir / fname)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["IR"] = float(ir_val)
    p["ma"] = 1.0 - float(MAIN_PARAMS["integration_B8"])
    p["mp"] = float(MAIN_PARAMS["integration_C8"])
    p["init"] = float(r0)
    p["delB"] = float(MAIN_PARAMS["impulsePhase"])
    p["asym"] = float(MAIN_PARAMS["impulseAmp"])
    p["ltep"] = [float(v) for v in ltep[:nm]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1"
NM                             {nm}
YEAR                           0.00803700
DECAY                          48.0
DTW                            3
IDATE                          1882.0000
INIT_DATE                      1882.0000
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           1
LEG_WINDINGS                   FALSE
CLIMATE_INDEX                  {fname}
TIDES                          MEEUS_MAIN
DLOD_REF                       FALSE
TREND                          FALSE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.000000
IR_SIDE                        {ir_side}
IR_LAG                         {ir_lag}
IIR_AR2                        TRUE
IMPULSE_BG                     {float(MAIN_PARAMS['ImpulseBG']):.12f}
IMPULSE_DC                     0.000000000000
IMPULSE_SIN_POW                {float(MAIN_PARAMS['impulseWidth']):.12f}
INPUT_FIR1                     0.000000000000
INPUT_FIR2                     0.000000000000
LTE_LEAD                       0
TRAIN_START                    1882.0000
TRAIN_END                      2000.0000
EXCLUDE                        FALSE
"""
    (run_dir / "lt.exe.resp").write_text(resp)
    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "4", "REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)
    return eval_csv(run_dir / "lte_results.csv")


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    dlod_link = BASE / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    # Prepare 1882.0..2023.0 raw unfiltered datasets for all 4 legs
    for orig, (_, dst_nm) in zip(["nino4.dat", "nino34.dat", "nino3.dat", "nino12.dat"], LEGS):
        a = np.loadtxt(SRC_DIR / orig)
        a = a[(a[:, 0] >= 1882.0 - 1e-6) & (a[:, 0] <= 2023.0 + 1e-6)]
        np.savetxt(BASE / dst_nm, a, fmt="%.6f\t%.6f")

    dm = np.load(MAIN_NPZ)
    Fm, Rm = dm["F"], dm["R"]
    km = np.isfinite(Fm) & np.isfinite(Rm) & (Fm >= 1882.0) & (Fm <= 2017.6)
    r0 = float(Rm[km][0])
    k_main = [w[1] / (2.0 * math.pi) for w in MAIN_PARAMS["windings_BCD"]]

    results = {"pac4": {}, "ir_sweep": {}}

    print("=== 1. 4-LEG RAW PACIFIC OPTIMIZATION (TIDES=MEEUS_MAIN, ZERO BOXCAR, besk=0) ===")
    for nm_cfg, nm_val, do_ref in [
        ("P4_ZS_NM2",  2, False),
        ("P4_ZS_NM6",  6, False),
        ("P4_REF_NM2", 2, True),
        ("P4_REF_NM6", 6, True),
    ]:
        pl = run_pac4(nm_cfg, nm_val, k_main, r0, refine=do_ref)
        results["pac4"][nm_cfg] = pl
        tr_m = np.mean([pl[k]["TR_raw"] for k, _ in LEGS])
        ho_m = np.mean([pl[k]["HO_raw"] for k, _ in LEGS])
        ho_d = np.mean([pl[k]["HO_dtw3"] for k, _ in LEGS])
        print(f"\n  [{nm_cfg}] Mean TR_raw={tr_m:+.4f} | Mean HO_raw={ho_m:+.4f} | Mean HO_DTW3={ho_d:+.4f}")
        for lnm, _ in LEGS:
            v = pl[lnm]
            print(f"    {lnm:8s}: TR={v['TR_raw']:+.4f} (t3 {v['TR_t3']:+.4f}, 50s {v['TR50_raw']:+.4f}, hp3 {v['TR_hp3']:+.4f}, hp1 {v['TR_hp1']:+.4f}) | "
                  f"HO={v['HO_raw']:+.4f} (t3 {v['HO_t3']:+.4f}, hp3 {v['HO_hp3']:+.4f}, hp1 {v['HO_hp1']:+.4f}, DTW3 {v['HO_dtw3']:+.4f}, B18 {v['B18_raw']:+.3f})")

    print("\n=== 2. IR SIGNAL-VS-NOISE SWEEP ON NINO3 & NINO1+2 (NM=2 54-DOF MEEUS_MAIN, ZERO BOXCAR) ===")
    for leg_nm, fname in [("NINO3", "nino3_1882.dat"), ("NINO1+2", "nino12_1882.dat")]:
        print(f"\n  --- {leg_nm} ---")
        print(f"  {'IR Config':20s} | {'TR_raw':>7s} {'TR_hp3':>7s} {'TR_hp1':>7s} | {'HO_raw':>7s} {'HO_t3':>7s} {'HO_hp3':>7s} {'HO_hp1':>7s} {'HO_DTW3':>7s}")
        print("  " + "-" * 88)
        sw = {}
        for ir_v, ir_s, ir_l, tag in [
            (-0.50, 0, 12, "IR=-0.50 (sym)"),
            (-0.35, 0, 12, "IR=-0.35 (sym)"),
            (-0.20, 0, 12, "IR=-0.20 (sym)"),
            ( 0.00, 0, 12, "IR= 0.00 (base)"),
            (+0.20, 0, 12, "IR=+0.20 (sym)"),
            (+0.35, 0, 12, "IR=+0.35 (sym)"),
            (+0.50, 0, 12, "IR=+0.50 (sym)"),
            (-0.35, +1, 12, "IR=-0.35 (warm+)"),
            (-0.35, -1, 12, "IR=-0.35 (cold-)"),
            (+0.35, +1, 12, "IR=+0.35 (warm+)"),
            (-0.35,  0,  6, "IR=-0.35 (lag6)"),
        ]:
            safe = f"IR_{leg_nm.replace('+','')}_{ir_v:+.2f}_s{ir_s}_l{ir_l}".replace("+","p").replace("-","m").replace(".","d")
            v = run_single_ir(safe, fname, 2, k_main, r0, ir_v, ir_side=ir_s, ir_lag=ir_l)
            sw[tag] = v
            print(f"  {tag:20s} | {v['TR_raw']:+7.4f} {v['TR_hp3']:+7.4f} {v['TR_hp1']:+7.4f} | "
                  f"{v['HO_raw']:+7.4f} {v['HO_t3']:+7.4f} {v['HO_hp3']:+7.4f} {v['HO_hp1']:+7.4f} {v['HO_dtw3']:+7.4f}")
        results["ir_sweep"][leg_nm] = sw

    out_path = BASE / "pac4_meeus_main_ir_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
