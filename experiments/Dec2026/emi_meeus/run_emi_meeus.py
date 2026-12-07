#!/usr/bin/env python3
"""
Fit emi.dat (ENSO Modoki Index, 1880.0-2018.83) using TIDES=MEEUS_MAIN and TIDES=MEEUS_R3.
Tests:
  1. Zero-shot (OLS-only on 1880-2000, holdout 2000-2018.83) for NM=2 & NM=6, TREND=FALSE/TRUE.
  2. Winding-refined (LM polish of windings on 1880-2000, strictly OOS 2000-2018.83) for NM=2 & NM=6.
  3. 14-fold rolling OOS cross-validation (1880-2018.83) + circular-shift Z-scores for both models.
  4. Saves full time-series and metrics to emi_meeus_results.json.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/emi_meeus"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMI_DAT = ROOT / "Dec2026/data/emi.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

# Ensure ../dlod3.dat exists relative to run subdirs
dlod_link = OUT_DIR / "dlod3.dat"
if not dlod_link.exists():
    dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri3(y):
    return np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")[:len(y)]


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


def circ_shift_z(x, y, n_null=120):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    r0 = corr(xv, yv)
    n = len(xv)
    max_yr = n // 12
    shifts = [12 * k for k in range(2, max(3, max_yr - 1))]
    if len(shifts) > n_null:
        idxs = np.linspace(0, len(shifts) - 1, n_null).astype(int)
        shifts = [shifts[i] for i in idxs]
    nulls = [corr(xv, np.roll(yv, s)) for s in shifts]
    mu = float(np.mean(nulls)); sd = float(np.std(nulls) + 1e-9)
    return r0, mu, sd, (r0 - mu) / sd


def run_ada_emi(tag, tides, nm, trend=False, refine=False, lead=0):
    run_dir = OUT_DIR / tag
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(EMI_DAT, run_dir / "emi.dat")

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["IR"] = 0.0
    p["init"] = 0.0

    if tides == "MEEUS_MAIN":
        p["init"] = 0.285217144096765
        p["bg"] = float(MAIN_PARAMS["ImpulseBG"])
        p["delB"] = float(MAIN_PARAMS["impulsePhase"])
        p["asym"] = float(MAIN_PARAMS["impulseAmp"])
        p["ma"] = 1.0 - float(MAIN_PARAMS["integration_B8"])
        p["mp"] = float(MAIN_PARAMS["integration_C8"])
        k_rad_all = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"]]
        p["ltep"] = [k / (2.0 * np.pi) for k in k_rad_all[:nm]]
        extra_resp = f"""IIR_AR2                        TRUE
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {float(MAIN_PARAMS['impulseWidth']):.12f}
INPUT_FIR1                     0.0
INPUT_FIR2                     0.0
"""
    else:  # MEEUS_R3
        p["bg"] = 0.815510093711267
        r3_all = [
            1.81571836166875,
            6.44275142042885,
            19.1669207407755,
            45.5078807027693,
            114.234946476251,
            234.782466694127,
        ]
        p["ltep"] = r3_all[:nm]
        extra_resp = """IIR_AR2                        TRUE
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
"""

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
CLIMATE_INDEX                  emi.dat
TIDES                          {tides}
DLOD_REF                       FALSE
TREND                          {"TRUE" if trend else "FALSE"}
ACCEL                          FALSE
F9                             -1
WRIDGE                         0.000000
LTE_LEAD                       {lead}
TRAIN_START                    1882.0000
TRAIN_END                      2000.0000
EXCLUDE                        FALSE
{extra_resp}"""
    (run_dir / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "NUMBER_OF_PROCESSORS": "4",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "TIMEOUT": "45" if refine else "0",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=90)

    # Read output: lte_results.csv (col0=t, col1=mod, col2=obs, col3=F)
    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    t = arr[:, 0]
    mod = arr[:, 1]
    obs = arr[:, 2]
    F = arr[:, 3]
    return t, obs, mod, F


def fit_ols(t, obs, F, k_rad_list, m_tr, trend=False):
    cols = [np.ones(len(t)), F]
    if trend:
        cols.append((t - 1950.0) / 100.0)
    for k in k_rad_list:
        cols.append(np.sin(k * F))
        cols.append(np.cos(k * F))
    X = np.column_stack(cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
    return X @ w, w


def refine_windings_lm(t, obs, F, k_init_rad, m_tr, trend=False):
    def res(kv):
        pred, _ = fit_ols(t, obs, F, kv, m_tr, trend=trend)
        return obs[m_tr] - pred[m_tr]
    lo = [max(0.5, 0.3 * k) for k in k_init_rad]
    hi = [max(k + 5.0, 2.5 * k) for k in k_init_rad]
    o = least_squares(res, k_init_rad, bounds=(lo, hi), max_nfev=120, ftol=1e-6, xtol=1e-6)
    pred, w = fit_ols(t, obs, F, o.x, m_tr, trend=trend)
    return o.x, pred, w


def rolling_cv(t, obs, F, k_rad_list, trend=False):
    # 13 folds: 1882-1892, 1892-1902, ..., 2002-2019 (covering 1882-2018.83)
    edges = list(range(1882, 2012, 10)) + [2019]
    oos = np.full(len(t), np.nan)
    folds = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        m_val = (t >= y0) & (t < y1)
        m_tr = ~m_val
        pred, _ = fit_ols(t, obs, F, k_rad_list, m_tr, trend=trend)
        oos[m_val] = pred[m_val]
        r_f = corr(obs[m_val], pred[m_val])
        folds.append({"decade": f"{y0}-{y1}", "r": r_f})
    m_v = np.isfinite(oos)
    r_raw, mu, sd, z = circ_shift_z(obs[m_v], oos[m_v])
    r_t3 = corr(tri3(obs[m_v]), tri3(oos[m_v]))
    r_dtw, _ = dtw_band_corr(obs[m_v], oos[m_v], w=3)
    pos = sum(1 for f in folds if f["r"] > 0)
    return {
        "folds": folds,
        "oos_series": oos,
        "OOS_raw": r_raw,
        "OOS_tri3": r_t3,
        "OOS_DTW3": r_dtw,
        "null_mu": mu,
        "null_sd": sd,
        "Z_circ": z,
        "pos_folds": pos,
        "n_folds": len(folds),
    }


def main():
    print("=== FITTING emi.dat (1880.0-2018.83) WITH TIDES=MEEUS_MAIN & TIDES=MEEUS_R3 ===")
    results = {}

    # 1. Extract exact Ada manifolds F for MEEUS_MAIN and MEEUS_R3 (and verify zero-shot Ada parity)
    t_m, obs, mod_m2_ada, F_main = run_ada_emi("ada_main_nm2", "MEEUS_MAIN", nm=2, trend=False)
    t_r, _,   mod_r2_ada, F_r3   = run_ada_emi("ada_r3_nm2",   "MEEUS_R3",   nm=2, trend=False)
    assert np.allclose(t_m, t_r, atol=1e-4)
    t = t_m
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = (t >= 2000.0)

    # Check linear trend in emi.dat
    slope = np.polyfit(t, obs, 1)[0]
    r_tr_lin = corr(t, obs)
    print(f"emi.dat: N={len(t)} ({t[0]:.2f}-{t[-1]:.2f}), linear trend={slope*100:+.4f}/century (R={r_tr_lin:+.3f}, R^2={r_tr_lin**2*100:.1f}%)")

    k_main_6 = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"]]
    k_main_2 = k_main_6[:2]
    k_r3_6 = [2.0 * np.pi * x for x in [1.81571836166875, 6.44275142042885, 19.1669207407755,
                                         45.5078807027693, 114.234946476251, 234.782466694127]]
    k_r3_2 = k_r3_6[:2]

    # Verify OLS parity vs Ada
    pred_m2_py, _ = fit_ols(t, obs, F_main, k_main_2, m_tr, trend=False)
    pred_r2_py, _ = fit_ols(t, obs, F_r3,   k_r3_2,   m_tr, trend=False)
    print(f"Parity vs Ada: MEEUS_MAIN R={corr(mod_m2_ada, pred_m2_py):+.9f} | MEEUS_R3 R={corr(mod_r2_ada, pred_r2_py):+.9f}\n")

    configs = [
        ("MEEUS_MAIN_NM2_noTrend", F_main, k_main_2, False, 54),
        ("MEEUS_MAIN_NM2_Trend",   F_main, k_main_2, True,  55),
        ("MEEUS_MAIN_NM6_noTrend", F_main, k_main_6, False, 66),
        ("MEEUS_MAIN_NM6_Trend",   F_main, k_main_6, True,  67),
        ("MEEUS_R3_NM2_noTrend",   F_r3,   k_r3_2,   False, 53),
        ("MEEUS_R3_NM2_Trend",     F_r3,   k_r3_2,   True,  54),
        ("MEEUS_R3_NM6_noTrend",   F_r3,   k_r3_6,   False, 62),
        ("MEEUS_R3_NM6_Trend",     F_r3,   k_r3_6,   True,  63),
    ]

    print(f"{'Config':<25s} | {'DOF':>3s} | {'TR raw':>7s} | {'HO raw':>7s} | {'HO Tri3':>7s} | {'HO DTW3':>7s} | {'HO Z':>6s}")
    print("-" * 82)
    for name, Fv, ks, trnd, dof in configs:
        pred, _ = fit_ols(t, obs, Fv, ks, m_tr, trend=trnd)
        r_tr = corr(obs[m_tr], pred[m_tr])
        r_ho, _, _, z_ho = circ_shift_z(obs[m_ho], pred[m_ho])
        r_ho_t3 = corr(tri3(obs[m_ho]), tri3(pred[m_ho]))
        r_ho_dtw, _ = dtw_band_corr(obs[m_ho], pred[m_ho], w=3)
        print(f"{name:<25s} | {dof:3d} | {r_tr:+7.4f} | {r_ho:+7.4f} | {r_ho_t3:+7.4f} | {r_ho_dtw:+7.4f} | {z_ho:+5.1f}σ")
        results[name] = {
            "dof": dof, "TR_raw": r_tr, "HO_raw": r_ho, "HO_tri3": r_ho_t3,
            "HO_DTW3": r_ho_dtw, "HO_Z": z_ho, "k_rad": list(ks),
            "pred": pred.tolist(),
        }

    # Test winding refinement (LM on 1880-2000) for NM=2 (both noTrend and Trend)
    print("\n--- WINDING-REFINED LM ON 1880-2000 (STRICTLY OOS 2000-2018.83) ---")
    for name, Fv, ks, trnd, dof in [
        ("MEEUS_MAIN_NM2_noTrend_ref", F_main, k_main_2, False, 54),
        ("MEEUS_MAIN_NM2_Trend_ref",   F_main, k_main_2, True,  55),
        ("MEEUS_R3_NM2_noTrend_ref",   F_r3,   k_r3_2,   False, 53),
        ("MEEUS_R3_NM2_Trend_ref",     F_r3,   k_r3_2,   True,  54),
    ]:
        k_opt, pred, _ = refine_windings_lm(t, obs, Fv, ks, m_tr, trend=trnd)
        r_tr = corr(obs[m_tr], pred[m_tr])
        r_ho, _, _, z_ho = circ_shift_z(obs[m_ho], pred[m_ho])
        r_ho_t3 = corr(tri3(obs[m_ho]), tri3(pred[m_ho]))
        r_ho_dtw, _ = dtw_band_corr(obs[m_ho], pred[m_ho], w=3)
        print(f"{name:<26s} | k={np.round(k_opt,2)} | TR={r_tr:+.4f} | HO={r_ho:+.4f} (Tri3 {r_ho_t3:+.4f}, DTW3 {r_ho_dtw:+.4f}, Z={z_ho:+.1f}σ)")
        results[name] = {
            "dof": dof, "TR_raw": r_tr, "HO_raw": r_ho, "HO_tri3": r_ho_t3,
            "HO_DTW3": r_ho_dtw, "HO_Z": z_ho, "k_rad": [float(x) for x in k_opt],
            "pred": pred.tolist(),
        }

    # Test LTE_LEAD sweep (-6..+6 months) on NM=2 noTrend for both models
    print("\n--- PHASE LEAD/LAG SWEEP (months) ON NM=2 (TREND=FALSE) ---")
    for lbl, Fv, ks in [("MEEUS_MAIN", F_main, k_main_2), ("MEEUS_R3", F_r3, k_r3_2)]:
        best = []
        for lag in [-6, -3, -2, -1, 0, 1, 2, 3, 6]:
            Fs = np.roll(Fv, lag)
            if lag > 0: Fs[:lag] = Fv[0]
            elif lag < 0: Fs[lag:] = Fv[-1]
            pred, _ = fit_ols(t, obs, Fs, ks, m_tr, trend=False)
            best.append(f"{lag:+d}m:{corr(obs[m_tr],pred[m_tr]):+.3f}/{corr(obs[m_ho],pred[m_ho]):+.3f}")
        print(f"  {lbl:<10s}: " + "  ".join(best))

    # 14-fold Rolling OOS Cross-Validation (1880-2018.83)
    print("\n=== 14-FOLD ROLLING 10-YEAR OOS CV (1880-2018.83, NM=2, TREND=FALSE & TRUE) ===")
    cv_summary = {}
    for name, Fv, ks, trnd in [
        ("MEEUS_MAIN_NM2_noTrend", F_main, k_main_2, False),
        ("MEEUS_MAIN_NM2_Trend",   F_main, k_main_2, True),
        ("MEEUS_R3_NM2_noTrend",   F_r3,   k_r3_2,   False),
        ("MEEUS_R3_NM2_Trend",     F_r3,   k_r3_2,   True),
    ]:
        cv = rolling_cv(t, obs, Fv, ks, trend=trnd)
        print(f"  {name:<24s}: OOS_139y raw={cv['OOS_raw']:+.4f} (Tri3 {cv['OOS_tri3']:+.4f}, DTW3 {cv['OOS_DTW3']:+.4f}) "
              f"| Z={cv['Z_circ']:+.1f}σ | pos {cv['pos_folds']}/{cv['n_folds']}")
        cv_summary[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cv.items()}

    out = {
        "t": t.tolist(),
        "obs": obs.tolist(),
        "trend_per_century": float(slope * 100),
        "trend_r": float(r_tr_lin),
        "fits": results,
        "rolling_cv": cv_summary,
    }
    out_path = OUT_DIR / "emi_meeus_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
