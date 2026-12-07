#!/usr/bin/env python3
"""
Fit pdo.dat (1882-2022) with TIDES=MEEUS_MAIN and TIDES=MEEUS_R3, and perform a
quantitative spectral & mechanism ablation to determine what is needed to reach TR R > 0.70.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/pdo_meeus"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDO_DAT = ROOT / "Dec2026/data/pdo.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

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


def ma_n(y, n):
    if n <= 1:
        return y.copy()
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")[:len(y)]


def leaky_int(x, tau_mo):
    if tau_mo <= 0:
        return x.copy()
    a = np.exp(-1.0 / tau_mo)
    y = np.zeros_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = a * y[i - 1] + (1.0 - a) * x[i]
    return y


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


def bandpass_fft(y, dt, p_lo=None, p_hi=None):
    """Zero-phase FFT bandpass for periods in [p_lo, p_hi] years (None = unbounded)."""
    y0 = y - np.mean(y)
    n = len(y0)
    freqs = np.fft.rfftfreq(n, d=dt)
    spec = np.fft.rfft(y0)
    mask = np.ones_like(freqs, dtype=bool)
    mask[0] = False
    if p_lo is not None:
        mask &= freqs <= (1.0 / p_lo)
    if p_hi is not None:
        mask &= freqs >= (1.0 / p_hi)
    return np.fft.irfft(spec * mask, n=n)


def run_ada_pdo(tag, tides, nm=2, trend=False):
    run_dir = OUT_DIR / tag
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(PDO_DAT, run_dir / "pdo.dat")

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["IR"] = 0.0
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
    else:
        p["init"] = 0.0
        p["bg"] = 0.815510093711267
        r3_all = [1.81571836166875, 6.44275142042885, 19.1669207407755,
                  45.5078807027693, 114.234946476251, 234.782466694127]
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
CLIMATE_INDEX                  pdo.dat
TIDES                          {tides}
DLOD_REF                       FALSE
TREND                          {"TRUE" if trend else "FALSE"}
ACCEL                          FALSE
F9                             -1
WRIDGE                         0.000000
LTE_LEAD                       0
TRAIN_START                    1882.0000
TRAIN_END                      2000.0000
EXCLUDE                        FALSE
{extra_resp}"""
    (run_dir / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "4", "REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    return arr[:, 0], arr[:, 2], arr[:, 1], arr[:, 3]  # t, obs, mod, F


def fit_ols(t, obs, F, k_rad_list, m_tr, trend=False, extra_cols=None):
    cols = [np.ones(len(t)), F]
    if trend:
        cols.append((t - 1950.0) / 100.0)
    for k in k_rad_list:
        cols.append(np.sin(k * F))
        cols.append(np.cos(k * F))
    if extra_cols is not None:
        for c in extra_cols:
            cols.append(c)
    X = np.column_stack(cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
    return X @ w, w


def refine_windings_lm(t, obs, F, k_init_rad, m_tr, trend=False):
    def res(kv):
        pred, _ = fit_ols(t, obs, F, kv, m_tr, trend=trend)
        return obs[m_tr] - pred[m_tr]
    lo = [max(0.2, 0.25 * k) for k in k_init_rad]
    hi = [max(k + 5.0, 2.5 * k) for k in k_init_rad]
    o = least_squares(res, k_init_rad, bounds=(lo, hi), max_nfev=120, ftol=1e-6, xtol=1e-6)
    pred, w = fit_ols(t, obs, F, o.x, m_tr, trend=trend)
    return o.x, pred, w


def rolling_cv(t, obs, F, k_rad_list, trend=False):
    edges = list(range(1882, 2022, 10)) + [2023]
    oos = np.full(len(t), np.nan)
    folds = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        m_val = (t >= y0) & (t < y1)
        m_tr = (t >= 1882.0) & (~m_val)
        pred, _ = fit_ols(t, obs, F, k_rad_list, m_tr, trend=trend)
        oos[m_val] = pred[m_val]
        folds.append({"decade": f"{y0}-{y1}", "r": corr(obs[m_val], pred[m_val])})
    m_v = np.isfinite(oos)
    r_raw, mu, sd, z = circ_shift_z(obs[m_v], oos[m_v])
    r_t3 = corr(tri3(obs[m_v]), tri3(oos[m_v]))
    r_dtw, _ = dtw_band_corr(obs[m_v], oos[m_v], w=3)
    return {
        "folds": folds,
        "OOS_raw": r_raw, "OOS_tri3": r_t3, "OOS_DTW3": r_dtw,
        "Z_circ": z, "pos_folds": sum(1 for f in folds if f["r"] > 0), "n_folds": len(folds),
    }


def main():
    print("=== FITTING pdo.dat (1882-2022) WITH TIDES=MEEUS_MAIN & TIDES=MEEUS_R3 ===")
    t_m, obs, mod_m2_ada, F_main = run_ada_pdo("ada_main_nm2", "MEEUS_MAIN", nm=2, trend=False)
    t_r, _,   mod_r2_ada, F_r3   = run_ada_pdo("ada_r3_nm2",   "MEEUS_R3",   nm=2, trend=False)
    assert np.allclose(t_m, t_r, atol=1e-4)
    t = t_m
    m_all = t >= 1882.0
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = (t >= 2000.0)

    k_main_6 = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"]]
    k_main_2 = k_main_6[:2]
    k_r3_6 = [2.0 * np.pi * x for x in [1.81571836166875, 6.44275142042885, 19.1669207407755,
                                         45.5078807027693, 114.234946476251, 234.782466694127]]
    k_r3_2 = k_r3_6[:2]

    # 1. Baseline zero-shot & refined fits
    fits = {}
    print(f"\n{'Config':<26s} | {'DOF':>3s} | {'TR raw':>7s} | {'HO raw':>7s} | {'HO Tri3':>7s} | {'HO DTW3':>7s} | {'HO Z':>6s}")
    print("-" * 84)
    for name, Fv, ks, trnd, dof in [
        ("MEEUS_MAIN_NM2_noTrend", F_main, k_main_2, False, 54),
        ("MEEUS_MAIN_NM2_Trend",   F_main, k_main_2, True,  55),
        ("MEEUS_MAIN_NM6_noTrend", F_main, k_main_6, False, 66),
        ("MEEUS_MAIN_NM6_Trend",   F_main, k_main_6, True,  67),
        ("MEEUS_R3_NM2_noTrend",   F_r3,   k_r3_2,   False, 53),
        ("MEEUS_R3_NM2_Trend",     F_r3,   k_r3_2,   True,  54),
        ("MEEUS_R3_NM6_noTrend",   F_r3,   k_r3_6,   False, 62),
        ("MEEUS_R3_NM6_Trend",     F_r3,   k_r3_6,   True,  63),
    ]:
        pred, _ = fit_ols(t, obs, Fv, ks, m_tr, trend=trnd)
        r_tr = corr(obs[m_tr], pred[m_tr])
        r_ho, _, _, z_ho = circ_shift_z(obs[m_ho], pred[m_ho])
        r_ho_t3 = corr(tri3(obs[m_ho]), tri3(pred[m_ho]))
        r_ho_dtw, _ = dtw_band_corr(obs[m_ho], pred[m_ho], w=3)
        print(f"{name:<26s} | {dof:3d} | {r_tr:+7.4f} | {r_ho:+7.4f} | {r_ho_t3:+7.4f} | {r_ho_dtw:+7.4f} | {z_ho:+5.1f}σ")
        fits[name] = {
            "dof": dof, "TR_raw": r_tr, "HO_raw": r_ho, "HO_tri3": r_ho_t3,
            "HO_DTW3": r_ho_dtw, "HO_Z": z_ho, "pred": pred.tolist(),
        }

    # LM winding refinement
    print("\n--- WINDING-REFINED LM ON 1882-2000 (OOS 2000-2022) ---")
    for name, Fv, ks, trnd, dof in [
        ("MEEUS_MAIN_NM2_ref", F_main, k_main_2, False, 54),
        ("MEEUS_MAIN_NM6_ref", F_main, k_main_6, False, 66),
        ("MEEUS_R3_NM2_ref",   F_r3,   k_r3_2,   False, 53),
        ("MEEUS_R3_NM6_ref",   F_r3,   k_r3_6,   False, 62),
    ]:
        k_opt, pred, _ = refine_windings_lm(t, obs, Fv, ks, m_tr, trend=trnd)
        r_tr = corr(obs[m_tr], pred[m_tr])
        r_ho, _, _, z_ho = circ_shift_z(obs[m_ho], pred[m_ho])
        r_ho_dtw, _ = dtw_band_corr(obs[m_ho], pred[m_ho], w=3)
        print(f"{name:<22s} | TR={r_tr:+.4f} | HO={r_ho:+.4f} (DTW3 {r_ho_dtw:+.4f}, Z={z_ho:+.1f}σ)")
        fits[name] = {"dof": dof, "TR_raw": r_tr, "HO_raw": r_ho, "HO_DTW3": r_ho_dtw, "HO_Z": z_ho}

    # 14-fold rolling OOS CV
    print("\n=== 14-FOLD ROLLING 10-YEAR OOS CV (1882-2022, NM=2, TREND=FALSE) ===")
    cv_res = {}
    for name, Fv, ks in [
        ("MEEUS_MAIN_NM2", F_main, k_main_2),
        ("MEEUS_R3_NM2",   F_r3,   k_r3_2),
    ]:
        cv = rolling_cv(t, obs, Fv, ks, trend=False)
        print(f"  {name:<16s}: OOS_140y raw={cv['OOS_raw']:+.4f} (Tri3 {cv['OOS_tri3']:+.4f}, DTW3 {cv['OOS_DTW3']:+.4f}) "
              f"| Z={cv['Z_circ']:+.1f}σ | pos {cv['pos_folds']}/{cv['n_folds']}")
        cv_res[name] = cv

    # 2. SPECTRAL VARIANCE BUDGET OF pdo.dat (1882-2000) & BAND-BY-BAND MODEL SKILL
    print("\n=== SPECTRAL VARIANCE BUDGET OF pdo.dat (1882-2000) ===")
    obs_tr = obs[m_tr]
    pm_tr = np.array(fits["MEEUS_MAIN_NM2_noTrend"]["pred"])[m_tr]
    pr_tr = np.array(fits["MEEUS_R3_NM2_noTrend"]["pred"])[m_tr]
    var_tot = np.var(obs_tr)
    bands = [
        ("Weather (<1.5 yr)",    None, 1.5),
        ("ENSO (1.5-8 yr)",      1.5,  8.0),
        ("Decadal (8-25 yr)",    8.0, 25.0),
        ("Multidecadal (>25 yr)", 25.0, None),
    ]
    budget = {}
    print(f"  {'Band':<24s} | {'Var%':>6s} | {'MAIN R':>7s} | {'R3 R':>7s} | {'MAIN ExpVar%':>12s}")
    print("  " + "-" * 68)
    for bname, p_lo, p_hi in bands:
        yo = bandpass_fft(obs_tr, 1.0 / 12.0, p_lo, p_hi)
        ym = bandpass_fft(pm_tr,  1.0 / 12.0, p_lo, p_hi)
        yr = bandpass_fft(pr_tr,  1.0 / 12.0, p_lo, p_hi)
        vf = 100.0 * np.var(yo) / var_tot
        rm = corr(yo, ym)
        rr = corr(yo, yr)
        ev = vf * (rm ** 2)
        print(f"  {bname:<24s} | {vf:5.1f}% | {rm:+7.4f} | {rr:+7.4f} | {ev:11.2f}%")
        budget[bname] = {"var_pct": vf, "main_r": rm, "r3_r": rr, "main_exp_var_pct": ev}

    # 3. MECHANISM ABLATIONS: WHAT IS NEEDED TO REACH TR R > 0.70?
    print("\n=== MECHANISM ABLATIONS: PATH TO TRAINING R > 0.70 ON pdo.dat ===")
    ablations = []

    def eval_ablation(label, pred_m, pred_r, target_obs=obs):
        tr_m = corr(target_obs[m_tr], pred_m[m_tr])
        ho_m = corr(target_obs[m_ho], pred_m[m_ho])
        tr_r = corr(target_obs[m_tr], pred_r[m_tr])
        ho_r = corr(target_obs[m_ho], pred_r[m_ho])
        print(f"  {label:<44s} | MAIN TR/HO {tr_m:+.3f}/{ho_m:+.3f} | R3 TR/HO {tr_r:+.3f}/{ho_r:+.3f}")
        ablations.append({"label": label, "main_TR": tr_m, "main_HO": ho_m, "r3_TR": tr_r, "r3_HO": ho_r})

    # Step 0: Raw NM=2 baseline
    pm0 = np.array(fits["MEEUS_MAIN_NM2_noTrend"]["pred"])
    pr0 = np.array(fits["MEEUS_R3_NM2_noTrend"]["pred"])
    eval_ablation("0. Baseline NM=2 (raw monthly pdo.dat)", pm0, pr0)

    # Step 1: Atmospheric bridge / ocean reddening (leaky integrator on model output, tau=12 mo)
    pm_red = leaky_int(pm0, 12.0)
    pr_red = leaky_int(pr0, 12.0)
    eval_ablation("1. + Ocean memory (12-mo AR1 reddening)", pm_red, pr_red)

    # Step 2: 2-timescale manifold: fast ENSO + slow North Pacific integrator (tau=18m, 60m, 180m)
    def build_2ts(Fv, ks):
        extra = [
            leaky_int(Fv, 12.0), leaky_int(Fv, 60.0), leaky_int(Fv, 180.0),
            leaky_int(np.sin(ks[0] * Fv), 12.0), leaky_int(np.cos(ks[0] * Fv), 12.0),
            leaky_int(np.sin(ks[1] * Fv), 12.0), leaky_int(np.cos(ks[1] * Fv), 12.0),
        ]
        pred, _ = fit_ols(t, obs, Fv, ks, m_tr, trend=False, extra_cols=extra)
        return pred
    pm_2ts = build_2ts(F_main, k_main_2)
    pr_2ts = build_2ts(F_r3,   k_r3_2)
    eval_ablation("2. + 2-Timescale Manifold (fast + slow IIR)", pm_2ts, pr_2ts)

    # Step 3: + Multidecadal lunar/oceanic arch (18.6y nodal + 55-65y Mt/bi-decadal beat)
    md_cols = []
    for per in [60.0, 30.0, 18.613, 20.0]:
        w = 2.0 * np.pi / per
        md_cols.extend([np.sin(w * t), np.cos(w * t)])
    pm_md, _ = fit_ols(t, obs, F_main, k_main_2, m_tr, trend=False, extra_cols=md_cols)
    pr_md, _ = fit_ols(t, obs, F_r3,   k_r3_2,   m_tr, trend=False, extra_cols=md_cols)
    eval_ablation("3. + Multidecadal Arch (60,30,20,18.6 yr)", pm_md, pr_md)

    # Step 4: Combined 2-timescale + Multidecadal Arch (raw monthly target)
    def build_comb(Fv, ks):
        extra = md_cols + [
            leaky_int(np.sin(ks[0] * Fv), 12.0), leaky_int(np.cos(ks[0] * Fv), 12.0),
            leaky_int(np.sin(ks[1] * Fv), 12.0), leaky_int(np.cos(ks[1] * Fv), 12.0),
        ]
        pred, _ = fit_ols(t, obs, Fv, ks, m_tr, trend=False, extra_cols=extra)
        return pred
    pm_c = build_comb(F_main, k_main_2)
    pr_c = build_comb(F_r3,   k_r3_2)
    eval_ablation("4. Combined (2-TS + Multidec Arch, raw mo)", pm_c, pr_c)

    # Step 5: Same Combined model evaluated on 12-mo smoothed PDO (removing Aleutian Low weather!)
    obs_12 = ma_n(obs, 12)
    eval_ablation("5. Combined vs 12-mo smoothed PDO", ma_n(pm_c, 12), ma_n(pr_c, 12), target_obs=obs_12)

    # Step 6: Same Combined model evaluated on 36-mo smoothed PDO (decadal-multidecadal signal)
    obs_36 = ma_n(obs, 36)
    eval_ablation("6. Combined vs 36-mo smoothed PDO", ma_n(pm_c, 36), ma_n(pr_c, 36), target_obs=obs_36)

    # Step 7: Check NM=12 random/harmonic winding overfit test (can raw monthly reach 0.7 with NM=20?)
    rng = np.random.default_rng(7)
    k_20_m = list(k_main_6) + list(np.linspace(5.0, 250.0, 14))
    k_20_r = list(k_r3_6) + list(np.linspace(3.0, 150.0, 14))
    pm_20, _ = fit_ols(t, obs, F_main, k_20_m, m_tr, trend=False)
    pr_20, _ = fit_ols(t, obs, F_r3,   k_20_r, m_tr, trend=False)
    eval_ablation("7. Brute-force NM=20 windings (raw mo)", pm_20, pr_20)

    out = {
        "t": t.tolist(),
        "obs": obs.tolist(),
        "fits": fits,
        "rolling_cv": cv_res,
        "spectral_budget": budget,
        "ablations": ablations,
        "pred_combined_main": pm_c.tolist(),
        "pred_combined_r3": pr_c.tolist(),
    }
    out_path = OUT_DIR / "pdo_meeus_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
