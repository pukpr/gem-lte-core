#!/usr/bin/env python3
"""
Head-to-Head Benchmark: Analytic TIDES=MEEUS_MAIN vs. Analytic TIDES=MEEUS_R3
=============================================================================
100% self-contained in Ada (ZERO EXT_TIDE_FILE, ZERO Bessel besk=0, TREND=FALSE,
ZERO IR, ZERO boxcar filtering unless noted).

Tests:
  A. Verify 100% self-contained TIDES=MEEUS_MAIN vs Excel `main` Col R & Col T.
  B. Head-to-head on Dec2026/enso.dat (1882-2000 TR / 2000-2017.6 HO, raw 1-mo):
       - MEEUS_MAIN (NM=6, Lead +3, main AR2)
       - MEEUS_R3   (NM=3, Lead +3, R^3 AR2)
       - MEEUS_R3   (NM=6 greedy-opt on 1882-2000, Lead +3, R^3 AR2)
       - MEEUS_R3   (NM=6 greedy-opt on 1882-2000, Lead +3, main near-cons AR2 + REFINE)
       - MEEUS_R3   (NM=6 greedy-opt + HI_ORDER=+1.5, Lead +3)
  C. Cross-index generalization check (zero-shot, besk=0, TREND=FALSE):
       - MEEUS_MAIN vs MEEUS_R3 on nino34.dat (1882-2000 TR / 2000-2022 HO)
       - MEEUS_MAIN vs MEEUS_R3 on soi_R3_2.dat (1882-2000 TR / 2000-2018.5 HO)
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

ENSO_1882 = BASE / "M1_EXACT_MAIN/enso_1882.dat"
NINO34_SRC = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000/nino34.dat"
SOI_SRC = ROOT / "Dec2026/soi/soi_R3_2.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri3(y):
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    return np.convolve(np.pad(y, 1, mode="edge"), w, mode="valid")[:len(y)]


def tri9(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    return np.convolve(np.pad(y, 4, mode="edge"), w, mode="valid")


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


def run_ada(name: str, data_path: Path, tides: str, lte_lead: int, nm: int, ltep: list,
            ma: float, mp: float, init_val: float, delB: float, asym: float,
            imp_bg: float, imp_dc: float, imp_pow: float, fir1: float, fir2: float,
            hi_amp: float = 0.0, out_filter: str = "", refine: bool = False,
            idate: float = 1882.0, wridge: float = 0.0):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    fname = data_path.name
    shutil.copy2(data_path, run_dir / fname)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["IR"] = 0.0
    p["ma"] = float(ma)
    p["mp"] = float(mp)
    p["init"] = float(init_val)
    p["delB"] = float(delB)
    p["asym"] = float(asym)
    p["ltep"] = [float(v) for v in ltep[:nm]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "1"',
        f"NM                             {nm}",
        f"YEAR                           0.00803700",
        f"DECAY                          48.0",
        f"DTW                            3",
        f"IDATE                          {idate:.4f}",
        f"INIT_DATE                      {idate:.4f}",
        f"STRICT_IDATE                   TRUE",
        f"THRESHOLD_ACTION               CATCHUP",
        f"PART                           FALSE",
        f"FILTER                         0.0",
        f"JERK                           0.0",
        f"LEGS                           1",
        f"LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  {fname}",
        f"TIDES                          {tides}",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         {wridge:.6f}",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     {imp_bg:.12f}",
        f"IMPULSE_DC                     {imp_dc:.12f}",
        f"IMPULSE_SIN_POW                {imp_pow:.12f}",
        f"INPUT_FIR1                     {fir1:.12f}",
        f"INPUT_FIR2                     {fir2:.12f}",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    {idate:.4f}",
        f"TRAIN_END                      2000.0000",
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
            "REFINE": "TRUE", "REFINE_ROUNDS": "6", "REFINE_ITERS": "12",
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "35",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)
    return np.loadtxt(run_dir / "lte_results.csv", delimiter=",")


def greedy_nm6(t, obs, F0, lead=3, n_target=6):
    idx = np.clip(np.arange(len(F0)) + lead, 0, len(F0) - 1)
    F = F0[idx]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    k_grid = np.concatenate([np.linspace(0.5, 45.0, 450), np.linspace(46.0, 380.0, 670)])

    def design(ks):
        cols = [np.ones_like(F), F]
        for k in ks:
            ang = 2.0 * np.pi * k * F
            cols.append(np.sin(ang)); cols.append(np.cos(ang))
        return np.column_stack(cols)

    ks = []
    for _ in range(n_target):
        best_k, best_r = None, -1.0
        for kc in k_grid:
            if any(abs(kc - k0) < 0.35 for k0 in ks):
                continue
            X = design(ks + [kc])
            w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
            r = corr(obs[m_tr], X[m_tr] @ w)
            if r > best_r:
                best_r = r; best_k = kc
        ks.append(float(best_k))
        def resid(kvec):
            X = design(kvec)
            w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
            return obs[m_tr] - X[m_tr] @ w
        opt = least_squares(resid, ks, bounds=(0.2, 420.0), max_nfev=60)
        ks = list(opt.x)
    return ks


def eval_row(label, arr, t_tr0=1882.0, t_ho1=2017.6):
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr   = (t >= t_tr0) & (t < 2000.0)
    m_tr50 = (t >= 1950.0) & (t < 2000.0)
    m_ho   = (t >= 2000.0) & (t <= t_ho1)
    ho_dtw, ho_lag = dtw_band_corr(obs[m_ho], mod[m_ho], w=3)
    res = {
        "TR_raw": corr(obs[m_tr], mod[m_tr]),
        "TR_t3":  corr(tri3(obs)[m_tr], tri3(mod)[m_tr]),
        "TR_t9":  corr(tri9(obs)[m_tr], tri9(mod)[m_tr]),
        "TR50_raw": corr(obs[m_tr50], mod[m_tr50]),
        "HO_raw": corr(obs[m_ho], mod[m_ho]),
        "HO_t3":  corr(tri3(obs)[m_ho], tri3(mod)[m_ho]),
        "HO_t9":  corr(tri9(obs)[m_ho], tri9(mod)[m_ho]),
        "HO_dtw3": ho_dtw, "HO_lag": ho_lag,
    }
    print(f"  {label:32s} | TR={res['TR_raw']:+.4f} (t3 {res['TR_t3']:+.4f}, 50s {res['TR50_raw']:+.4f}) | "
          f"HO={res['HO_raw']:+.4f} (t3 {res['HO_t3']:+.4f}, DTW3 {res['HO_dtw3']:+.4f})")
    return res


def main():
    dm = np.load(MAIN_NPZ)
    Fm, Rm, Tm = dm["F"], dm["R"], dm["T"]
    km = np.isfinite(Fm) & np.isfinite(Rm) & (Fm >= 1882.0) & (Fm <= 2017.6)
    r0_main = float(Rm[km][0])

    k_main = [w[1] / (2.0 * math.pi) for w in MAIN_PARAMS["windings_BCD"]]
    ma_main = 1.0 - float(MAIN_PARAMS["integration_B8"])
    mp_main = float(MAIN_PARAMS["integration_C8"])
    main_kw = dict(ma=ma_main, mp=mp_main, init_val=r0_main,
                   delB=float(MAIN_PARAMS["impulsePhase"]), asym=float(MAIN_PARAMS["impulseAmp"]),
                   imp_bg=float(MAIN_PARAMS["ImpulseBG"]), imp_dc=0.0,
                   imp_pow=float(MAIN_PARAMS["impulseWidth"]), fir1=0.0, fir2=0.0)
    r3_kw = dict(ma=0.0182646280934098, mp=0.0, init_val=0.0,
                 delB=0.871649227409906, asym=6.56642696658348,
                 imp_bg=0.815510093711267, imp_dc=0.006999889325622,
                 imp_pow=296.0176965134756, fir1=-0.391193827288136, fir2=-0.197052805498931)
    k_r3 = [1.81571836166875, 22.6228872109348, 6.44275142042885]

    out = {}
    print("=== A. VERIFY 100% SELF-CONTAINED ANALYTIC TIDES=MEEUS_MAIN (ZERO EXT FILE) ===")
    arr_mm = run_ada("BM_MEEUS_MAIN_ENSO", ENSO_1882, "MEEUS_MAIN", 3, 6, k_main, **main_kw)
    ri = np.interp(arr_mm[:, 0], Fm[km], Rm[km])
    ti = np.interp(arr_mm[:, 0], Fm[np.isfinite(Fm)&np.isfinite(Tm)&(Fm>=1882.0)], Tm[np.isfinite(Fm)&np.isfinite(Tm)&(Fm>=1882.0)])
    print(f"  corr(Ada MEEUS_MAIN F, Excel main Col R)   = {corr(arr_mm[:,3], ri):+.6f}")
    print(f"  corr(Ada MEEUS_MAIN Mod, Excel main Col T) = {corr(arr_mm[:,1], ti):+.6f}")
    out["ENSO_MEEUS_MAIN_NM6"] = eval_row("MEEUS_MAIN (NM=6, Lead +3)", arr_mm)

    print("\n=== B. HEAD-TO-HEAD ON Dec2026/enso.dat (1882-2000 TR / 2000-2017.6 HO, ZERO BOXCAR) ===")
    arr_r3_3 = run_ada("BM_MEEUS_R3_NM3", ENSO_1882, "MEEUS_R3", 3, 3, k_r3, **r3_kw)
    out["ENSO_MEEUS_R3_NM3"] = eval_row("MEEUS_R3 (NM=3, R^3 AR2)", arr_r3_3)

    # Greedy NM=6 on MEEUS_R3 (R^3 AR2) strictly on 1882-2000
    ks_r3_6 = greedy_nm6(arr_r3_3[:, 0], arr_r3_3[:, 2], arr_r3_3[:, 3], lead=3, n_target=6)
    arr_r3_6 = run_ada("BM_MEEUS_R3_NM6", ENSO_1882, "MEEUS_R3", 3, 6, ks_r3_6, **r3_kw)
    out["ENSO_MEEUS_R3_NM6"] = eval_row("MEEUS_R3 (NM=6 opt, R^3 AR2)", arr_r3_6)

    # Also test MEEUS_R3 with main's near-conservative AR(2) + greedy NM=6 + REFINE
    arr_r3_m0 = run_ada("BM_MEEUS_R3_MAINAR2_0", ENSO_1882, "MEEUS_R3", 3, 3, k_r3, **{**main_kw, "init_val": 0.0})
    ks_r3_m6 = greedy_nm6(arr_r3_m0[:, 0], arr_r3_m0[:, 2], arr_r3_m0[:, 3], lead=3, n_target=6)
    arr_r3_m6 = run_ada("BM_MEEUS_R3_MAINAR2_6", ENSO_1882, "MEEUS_R3", 3, 6, ks_r3_m6, **{**main_kw, "init_val": 0.0})
    out["ENSO_MEEUS_R3_MAINAR2_NM6"] = eval_row("MEEUS_R3 (NM=6 opt, main AR2)", arr_r3_m6)

    arr_r3_m6_ref = run_ada("BM_MEEUS_R3_MAINAR2_6R", ENSO_1882, "MEEUS_R3", 3, 6, ks_r3_m6,
                            **{**main_kw, "init_val": 0.0}, refine=True)
    out["ENSO_MEEUS_R3_MAINAR2_NM6_REF"] = eval_row("MEEUS_R3 (NM=6, main AR2, REF)", arr_r3_m6_ref)

    arr_r3_6_ref = run_ada("BM_MEEUS_R3_NM6_REF", ENSO_1882, "MEEUS_R3", 3, 6, ks_r3_6, **r3_kw, refine=True)
    out["ENSO_MEEUS_R3_NM6_REF"] = eval_row("MEEUS_R3 (NM=6, R^3 AR2, REF)", arr_r3_6_ref)

    print("\n=== C. CROSS-INDEX GENERALIZATION: nino34.dat (1882-2022) & soi_R3_2.dat (1882-2018.5) ===")
    # Prepare nino34 >= 1882.0
    n34 = np.loadtxt(NINO34_SRC)
    n34_82 = BASE / "nino34_1882.dat"
    np.savetxt(n34_82, n34[n34[:, 0] >= 1882.0 - 1e-6], fmt="%.6f\t%.6f")

    arr_n34_mm = run_ada("BM_N34_MEEUS_MAIN", n34_82, "MEEUS_MAIN", 0, 6, k_main, **main_kw)
    out["N34_MEEUS_MAIN"] = eval_row("NINO3.4 <- MEEUS_MAIN (raw)", arr_n34_mm, t_ho1=2022.5)
    arr_n34_r3 = run_ada("BM_N34_MEEUS_R3", n34_82, "MEEUS_R3", 0, 3, k_r3, **r3_kw, hi_amp=1.0, out_filter="TRI9")
    out["N34_MEEUS_R3_T9"] = eval_row("NINO3.4 <- MEEUS_R3 (HI+1, T9)", arr_n34_r3, t_ho1=2022.5)
    arr_n34_r3_raw = run_ada("BM_N34_MEEUS_R3_RAW", n34_82, "MEEUS_R3", 0, 3, k_r3, **r3_kw)
    out["N34_MEEUS_R3_RAW"] = eval_row("NINO3.4 <- MEEUS_R3 (raw)", arr_n34_r3_raw, t_ho1=2022.5)

    arr_soi_mm = run_ada("BM_SOI_MEEUS_MAIN", SOI_SRC, "MEEUS_MAIN", 0, 6, k_main, **main_kw)
    out["SOI_MEEUS_MAIN"] = eval_row("SOI <- MEEUS_MAIN (raw)", arr_soi_mm, t_ho1=2018.6)
    arr_soi_r3 = run_ada("BM_SOI_MEEUS_R3", SOI_SRC, "MEEUS_R3", 0, 3, k_r3, **r3_kw, hi_amp=5.601838944309798, out_filter="TRI9")
    out["SOI_MEEUS_R3_T9"] = eval_row("SOI <- MEEUS_R3 (HI+5.6, T9)", arr_soi_r3, t_ho1=2018.6)

    (BASE / "benchmark_main_vs_r3.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {BASE / 'benchmark_main_vs_r3.json'}")


if __name__ == "__main__":
    main()
