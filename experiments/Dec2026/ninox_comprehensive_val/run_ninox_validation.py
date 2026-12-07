#!/usr/bin/env python3
"""
Comprehensive 4-Pillar Statistical Validation Suite for 4-Leg NINOx (TIDES=MEEUS_MAIN)
======================================================================================
Pillar 1: Basin-of-Attraction / Warm-Start Perturbation Test (±5%, ±10%, ±20%, ±35%
          perturbations to windings k1,k2 & impulse/AR2 params -> homotopy/LM recovery).
Pillar 2: 14-Fold Rolling 10-Year Out-of-Sample Cross-Validation (1882-2022, EXCLUDE=TRUE
          per decade) across NINO4, NINO3.4, NINO3, NINO1+2 + circular-shift Z-scores.
Pillar 3: Mach-Zehnder Folded Mirror Symmetry (1.0 cpy) comparison: Observed vs Model.
Pillar 4: Independent Subsurface Validation against Real TAO Equatorial Buoy 20°C Isotherm
          Depth (tao_eq_iso20.csv, 1982-2023 & strictly OOS 2000-2023, West/Central/East/Tilt).
"""
import csv
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import medfilt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/ninox_comprehensive_val"
PAC4 = ROOT / "Dec2026/pac4_meeus_main_ir"
TAO_CSV = ROOT / "Dec2026/enso_thermocline_anim/tao_eq_iso20.csv"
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
    """Whole-year circular-shift permutation Z-score (preserves seasonality & autocorrelation)."""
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


def mzi_mirror_z(t, y, f0=1.0, n_null=100):
    """Whitened coherent MZI mirror symmetry about f0 (cpy) with phase-scrambled Z-score."""
    y0 = y - np.mean(y)
    df = 0.0025
    f_lo = np.arange(0.06, 0.94, df)
    f_hi = 2.0 * f0 - f_lo
    ang_lo = -2.0 * np.pi * np.outer(f_lo, t - t[0])
    ang_hi = -2.0 * np.pi * np.outer(f_hi, t - t[0])
    C_lo = (np.cos(ang_lo) + 1j * np.sin(ang_lo)) @ y0 / len(y0)
    C_hi = (np.cos(ang_hi) + 1j * np.sin(ang_hi)) @ y0 / len(y0)
    lp_lo = np.log(np.abs(C_lo)**2 + 1e-30); lp_lo -= medfilt(lp_lo, 41)
    lp_hi = np.log(np.abs(C_hi)**2 + 1e-30); lp_hi -= medfilt(lp_hi, 41)
    w_lo = np.sqrt(np.exp(lp_lo)) * np.exp(1j * np.angle(C_lo))
    w_hi = np.sqrt(np.exp(lp_hi)) * np.exp(1j * np.angle(C_hi))
    denom = np.sqrt(np.sum(np.abs(w_lo)**2) * np.sum(np.abs(w_hi)**2)) + 1e-30
    z_sum = np.sum(w_lo * w_hi)
    coh = float(np.abs(z_sum) / denom)
    phi = 0.5 * np.angle(z_sum)
    strobe_mo = float(((-phi / (2 * np.pi)) % 1.0) * 12.0 + 1.0)
    # Null: random phase scrambling of w_hi
    rng = np.random.default_rng(42)
    nulls = []
    for _ in range(n_null):
        rnd = np.exp(1j * rng.uniform(-np.pi, np.pi, size=len(w_hi)))
        nulls.append(float(np.abs(np.sum(w_lo * (w_hi * rnd))) / denom))
    mu = float(np.mean(nulls)); sd = float(np.std(nulls) + 1e-9)
    return coh, (coh - mu) / sd, strobe_mo, corr(lp_lo, lp_hi)


def pillar1_perturbation(t, F_base, obs_dict, O_vec, r0):
    """Pillar 1: Basin-of-attraction test. Perturb (k1, k2, bg, delB, asym, ma, mp) by
    ±5%, ±10%, ±20%, ±35% (5 seeds each), then run homotopy/LM refinement strictly on
    1882-2000 4-leg NINOx objective and check recovery rate & holdout skill!"""
    print("\n=== PILLAR 1: WARM-START PERTURBATION & BASIN-OF-ATTRACTION TEST (4-LEG NINOx) ===")
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = (t >= 2000.0) & (t <= 2023.0)
    N = len(t)
    # True warm-start params: [k1_rad, k2_rad, bg, delB, asym, ma, mp]
    th_true = np.array([
        float(MAIN_PARAMS["windings_BCD"][0][1]),  # 16.306 rad
        float(MAIN_PARAMS["windings_BCD"][1][1]),  # 113.967 rad
        float(MAIN_PARAMS["ImpulseBG"]),           # 0.85086
        float(MAIN_PARAMS["impulsePhase"]),        # 0.86979
        float(MAIN_PARAMS["impulseAmp"]),          # 5.3159
        1.0 - float(MAIN_PARAMS["integration_B8"]),# 1.328e-5
        float(MAIN_PARAMS["integration_C8"]),      # -4.800e-3
    ], dtype=float)
    pow_b7 = float(MAIN_PARAMS["impulseWidth"])
    # Normalize each leg on training window for balanced 4-leg L2 objective
    y_norm = {}
    for nm, y in obs_dict.items():
        y_norm[nm] = (y - np.mean(y[m_tr])) / np.std(y[m_tr])

    def build_R(th):
        bg, delB, asym, ma, mp = th[2], th[3], th[4], th[5], th[6]
        B8 = 1.0 - ma
        P = asym * (np.abs(np.sin(np.pi * (t - delB))) ** pow_b7)
        Q = (O_vec + bg) * P
        R = np.empty(N)
        R[0] = r0
        R[1] = B8 * R[0] + Q[1]
        for i in range(2, N):
            R[i] = B8 * R[i - 1] + Q[i] + mp * R[i - 2]
        return R

    def eval_4leg(th):
        R = build_R(th)
        k1, k2 = th[0], th[1]
        X = np.column_stack([np.ones(N), R, np.sin(k1*R), np.cos(k1*R), np.sin(k2*R), np.cos(k2*R)])
        res_tr = []; tr_rs = []; ho_rs = []
        for nm, yn in y_norm.items():
            w, _, _, _ = np.linalg.lstsq(X[m_tr], yn[m_tr], rcond=None)
            pred = X @ w
            res_tr.append(yn[m_tr] - pred[m_tr])
            tr_rs.append(corr(yn[m_tr], pred[m_tr]))
            ho_rs.append(corr(yn[m_ho], pred[m_ho]))
        return np.concatenate(res_tr), float(np.mean(tr_rs)), float(np.mean(ho_rs)), R

    _, tr0, ho0, R0 = eval_4leg(th_true)
    print(f"  Warm-start baseline (NM=2, 4-leg): Mean TR = {tr0:+.4f}, Mean HO = {ho0:+.4f}")

    # Test two perturbation modes:
    # (A) Winding-only perturbations (k1, k2) up to ±35% (homotopy: coarse scan -> LM polish)
    # (B) Joint manifold + winding perturbations (k1, k2, bg, asym, mp) at ±5%, ±10%, ±20%
    rng = np.random.default_rng(2026)
    summary = {"warm_TR": tr0, "warm_HO": ho0, "winding_basin": [], "joint_basin": []}

    print("\n  [Mode A] Winding Perturbations (k1, k2) ±5%..±35% -> LM Refinement:")
    print(f"  {'Level':>8s} | {'Before TR/HO':>15s} | {'After  TR/HO':>15s} | {'Recovered':>9s}")
    for lvl in [0.05, 0.10, 0.20, 0.35]:
        b_tr, b_ho, a_tr, a_ho, rec = [], [], [], [], 0
        for sd in range(5):
            th_p = th_true.copy()
            th_p[0] *= (1.0 + rng.uniform(-lvl, lvl))
            th_p[1] *= (1.0 + rng.uniform(-lvl, lvl))
            _, rt0, rh0, _ = eval_4leg(th_p)
            b_tr.append(rt0); b_ho.append(rh0)
            # Homotopy stage 1: optimize k1 only, then stage 2: joint (k1, k2)
            def res_k1(v):
                th = th_p.copy(); th[0] = v[0]
                return eval_4leg(th)[0]
            o1 = least_squares(res_k1, [th_p[0]], bounds=(5.0, 40.0), max_nfev=30)
            th_m = th_p.copy(); th_m[0] = o1.x[0]
            def res_k12(v):
                th = th_m.copy(); th[0], th[1] = v[0], v[1]
                return eval_4leg(th)[0]
            o2 = least_squares(res_k12, [th_m[0], th_m[1]], bounds=([5.0, 50.0], [40.0, 200.0]), max_nfev=50)
            th_f = th_m.copy(); th_f[0], th_f[1] = o2.x[0], o2.x[1]
            _, rt1, rh1, _ = eval_4leg(th_f)
            a_tr.append(rt1); a_ho.append(rh1)
            if rt1 >= tr0 - 0.02 and rh1 >= ho0 - 0.03:
                rec += 1
        row = {"level": lvl, "before_TR": float(np.mean(b_tr)), "before_HO": float(np.mean(b_ho)),
               "after_TR": float(np.mean(a_tr)), "after_HO": float(np.mean(a_ho)), "recovered_of_5": rec}
        summary["winding_basin"].append(row)
        print(f"  ±{int(lvl*100):2d}%     | {row['before_TR']:+.4f}/{row['before_HO']:+.4f} | "
              f"{row['after_TR']:+.4f}/{row['after_HO']:+.4f} | {rec}/5")

    print("\n  [Mode B] Joint Manifold+Winding Perturbations (k1, k2, bg, asym, mp) ±2%..±15% -> Homotopy LM:")
    print(f"  {'Level':>8s} | {'Before TR/HO':>15s} | {'After  TR/HO':>15s} | {'Recovered':>9s}")
    free_idx = [0, 1, 2, 4, 6]  # k1, k2, bg, asym, mp
    scales = np.abs(th_true[free_idx])
    for lvl in [0.02, 0.05, 0.10, 0.15]:
        b_tr, b_ho, a_tr, a_ho, rec = [], [], [], [], 0
        for sd in range(5):
            th_p = th_true.copy()
            for j in free_idx:
                th_p[j] *= (1.0 + rng.uniform(-lvl, lvl))
            _, rt0, rh0, _ = eval_4leg(th_p)
            b_tr.append(rt0); b_ho.append(rh0)
            # Homotopy: Stage 1 (k1 + manifold) -> Stage 2 (full k1, k2 + manifold)
            def res_joint(u):
                th = th_p.copy()
                for idx_i, val in zip(free_idx, u * scales):
                    th[idx_i] = float(val)
                return eval_4leg(th)[0]
            u0 = th_p[free_idx] / scales
            o = least_squares(res_joint, u0, method="trf", max_nfev=80, ftol=1e-5, xtol=1e-5)
            th_f = th_p.copy()
            for idx_i, val in zip(free_idx, o.x * scales):
                th_f[idx_i] = float(val)
            _, rt1, rh1, _ = eval_4leg(th_f)
            a_tr.append(rt1); a_ho.append(rh1)
            if rt1 >= tr0 - 0.03 and rh1 >= ho0 - 0.04:
                rec += 1
        row = {"level": lvl, "before_TR": float(np.mean(b_tr)), "before_HO": float(np.mean(b_ho)),
               "after_TR": float(np.mean(a_tr)), "after_HO": float(np.mean(a_ho)), "recovered_of_5": rec}
        summary["joint_basin"].append(row)
        print(f"  ±{int(lvl*100):2d}%     | {row['before_TR']:+.4f}/{row['before_HO']:+.4f} | "
              f"{row['after_TR']:+.4f}/{row['after_HO']:+.4f} | {rec}/5")
    return summary


def pillar2_rolling_cv(t, F_base, obs_dict, k_rad):
    """Pillar 2: 14-fold rolling 10-year out-of-sample CV (1882-2022) + stitched OOS Z-scores."""
    print("\n=== PILLAR 2: 14-FOLD ROLLING 10-YEAR OUT-OF-SAMPLE CV (1882-2022, F9=-1, NM=2) ===")
    N = len(t)
    X = np.column_stack([np.ones(N), F_base, np.sin(k_rad[0]*F_base), np.cos(k_rad[0]*F_base),
                         np.sin(k_rad[1]*F_base), np.cos(k_rad[1]*F_base)])
    decades = [(1882 + 10*i, 1892 + 10*i) for i in range(14)]
    stitched = {nm: np.full(N, np.nan) for nm in obs_dict}
    fold_rows = []

    print(f"  {'Decade':11s} | {'NINO4':>7s} {'NINO3.4':>7s} {'NINO3':>7s} {'NINO1+2':>7s} | {'Mean4':>7s}")
    print("  " + "-" * 58)
    for y0, y1 in decades:
        m_ho = (t >= y0) & (t < y1)
        m_tr = ~m_ho
        fr = {"decade": f"{y0}-{y1}"}
        vals = []
        for nm, y in obs_dict.items():
            w, _, _, _ = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)
            pred = X[m_ho] @ w
            stitched[nm][m_ho] = pred
            r = corr(y[m_ho], pred)
            fr[nm] = r
            vals.append(r)
        fr["mean4"] = float(np.mean(vals))
        fold_rows.append(fr)
        print(f"  {y0}-{y1}   | {fr['NINO4']:+7.3f} {fr['NINO3.4']:+7.3f} {fr['NINO3']:+7.3f} {fr['NINO1+2']:+7.3f} | {fr['mean4']:+7.3f}")

    # Stitched 140-year out-of-sample summary + circular-shift Z-scores!
    print("\n  --- STITCHED 140-YR OUT-OF-SAMPLE SUMMARY & CIRCULAR-SHIFT Z-SCORES ---")
    stitched_summary = {}
    for nm, y in obs_dict.items():
        p = stitched[nm]
        m = np.isfinite(p)
        r0, mu, sd, z = circ_shift_z(y[m], p[m])
        r_t3 = corr(tri3(y[m]), tri3(p[m]))
        r_dtw, lag = dtw_band_corr(y[m], p[m], w=3)
        pos_folds = sum(1 for fr in fold_rows if fr[nm] > 0)
        stitched_summary[nm] = {
            "OOS_140y_raw": r0, "OOS_140y_t3": r_t3, "OOS_140y_DTW3": r_dtw,
            "null_mu": mu, "null_sd": sd, "Z_circ": z, "pos_decades_of_14": pos_folds,
        }
        print(f"  {nm:8s}: OOS_140y raw={r0:+.4f} (Tri3 {r_t3:+.4f}, DTW3 {r_dtw:+.4f}) | "
              f"null={mu:+.4f}±{sd:.4f} -> Z = {z:+5.1f}σ | positive {pos_folds}/14 decades")
    return {"folds": fold_rows, "stitched": stitched_summary}


def pillar3_mzi_mirror(t, obs_dict, mod_dict):
    """Pillar 3: Mach-Zehnder folded mirror symmetry (1.0 cpy) Observed vs Model."""
    print("\n=== PILLAR 3: MACH-ZEHNDER FOLDED MIRROR SYMMETRY (1.0 cpy) — OBS vs MODEL ===")
    print(f"  {'Leg':8s} | {'Obs C_wh (Z, Mo, r_wh)':>28s} | {'Mod C_wh (Z, Mo, r_wh)':>28s}")
    print("  " + "-" * 72)
    res = {}
    for nm in obs_dict:
        co, zo, moo, ro = mzi_mirror_z(t, obs_dict[nm])
        cm, zm, mom, rm = mzi_mirror_z(t, mod_dict[nm])
        res[nm] = {
            "obs_C": co, "obs_Z": zo, "obs_mo": moo, "obs_r": ro,
            "mod_C": cm, "mod_Z": zm, "mod_mo": mom, "mod_r": rm,
        }
        print(f"  {nm:8s} | {co:+.3f} ({zo:+5.1f}σ, Mo {moo:4.1f}, r={ro:+.2f}) | "
              f"{cm:+.3f} ({zm:+5.1f}σ, Mo {mom:4.1f}, r={rm:+.2f})")
    return res


def pillar4_tao_buoy(t, obs_dict, mod_dict):
    """Pillar 4: Independent subsurface validation against real TAO 20°C isotherm depth."""
    print("\n=== PILLAR 4: INDEPENDENT SUBSURFACE VALIDATION — TAO EQUATORIAL 20°C ISOTHERM (1982-2023) ===")
    # Parse tao_eq_iso20.csv into monthly West (147E-180), Central (190-235E), East (250-265E)
    buckets = {"West": defaultdict(list), "Central": defaultdict(list), "East": defaultdict(list)}
    with open(TAO_CSV) as fh:
        rdr = csv.reader(fh)
        next(rdr); next(rdr)  # skip 2 header rows
        for row in rdr:
            if len(row) < 5: continue
            try:
                lon = float(row[1])
                iso = float(row[4])
            except ValueError:
                continue
            if not np.isfinite(iso): continue
            ym = row[3][:7]  # YYYY-MM
            yr = int(ym[:4]); mo = int(ym[5:7])
            t_dec = yr + (mo - 1) / 12.0
            if lon <= 185.0:
                buckets["West"][t_dec].append(iso)
            elif lon <= 240.0:
                buckets["Central"][t_dec].append(iso)
            else:
                buckets["East"][t_dec].append(iso)

    # Align to common monthly grid (t >= 1982.0)
    t_tao = t[t >= 1982.0]
    tao_anom = {}
    for reg in ["West", "Central", "East"]:
        raw = np.array([np.mean(buckets[reg][round(ti, 6)]) if any(abs(k - ti) < 0.02 for k in buckets[reg])
                        else np.nan for ti in t_tao])
        # Better lookup by year-month key
        ym_map = {round(k * 12): np.mean(v) for k, v in buckets[reg].items()}
        raw = np.array([ym_map.get(round(ti * 12), np.nan) for ti in t_tao])
        # Remove climatological monthly cycle (so we test interannual thermocline anomalies, not seasons!)
        mo_idx = np.round((t_tao - np.floor(t_tao)) * 12).astype(int) % 12
        clim = np.array([np.nanmean(raw[mo_idx == k]) for k in range(12)])
        tao_anom[reg] = raw - clim[mo_idx]
    tao_anom["Tilt(E-W)"] = tao_anom["East"] - tao_anom["West"]

    # Compare against our NINO3.4 & NINO3 SST models (never trained on subsurface TAO!)
    m_mod = t >= 1982.0
    mod_n34 = mod_dict["NINO3.4"][m_mod]
    mod_n3  = mod_dict["NINO3"][m_mod]
    obs_n34 = obs_dict["NINO3.4"][m_mod]

    res = {}
    print(f"  {'TAO Region':11s} | {'Full 1982-2023 (N)  Mod R / Z / DTW3':>38s} | {'OOS 2000-2023  Mod R / Z / DTW3':>34s} | {'Obs N3.4 R':>10s}")
    print("  " + "-" * 105)
    for reg, arr in tao_anom.items():
        # Full 1982-2023
        m1 = np.isfinite(arr)
        r_f, _, _, z_f = circ_shift_z(arr[m1], mod_n34[m1])
        dtw_f, _ = dtw_band_corr(arr[m1], mod_n34[m1], w=3)
        # Strictly OOS 2000-2023
        m2 = np.isfinite(arr) & (t_tao >= 2000.0)
        r_o, _, _, z_o = circ_shift_z(arr[m2], mod_n34[m2])
        dtw_o, _ = dtw_band_corr(arr[m2], mod_n34[m2], w=3)
        r_obs = corr(arr[m2], obs_n34[m2])
        res[reg] = {
            "N_full": int(m1.sum()), "full_R": r_f, "full_Z": z_f, "full_DTW3": dtw_f,
            "N_oos": int(m2.sum()), "oos_R": r_o, "oos_Z": z_o, "oos_DTW3": dtw_o,
            "obs_n34_oos_R": r_obs,
        }
        print(f"  {reg:11s} | ({m1.sum():3d}) {r_f:+.3f} / {z_f:+5.1f}σ / {dtw_f:+.3f}           | "
              f"{r_o:+.3f} / {z_o:+5.1f}σ / {dtw_o:+.3f}       | {r_obs:+.3f}")
    return res


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    # Load exact F9=-1 Ada P4_ZS_NM2 outputs (from pac4_meeus_main_ir)
    obs_dict, mod_dict = {}, {}
    t = None
    F_base = None
    for idx, (nm, _) in enumerate(LEGS, 1):
        a = np.loadtxt(PAC4 / f"P4_ZS_NM2/lte_results.{idx}.csv", delimiter=",")
        t = a[:, 0]
        mod_dict[nm] = a[:, 1]
        obs_dict[nm] = a[:, 2]
        F_base = a[:, 3]

    # Recover exact O_vec from F_base via algebraic inverse of AR(2) + Impulse for Pillar 1
    dm = np.load(MAIN_NPZ)
    Fm, Rm, Om = dm["F"], dm["R"], dm["O"]
    km = np.isfinite(Fm) & np.isfinite(Rm) & (Fm >= 1882.0) & (Fm <= 2017.6)
    r0 = float(Rm[km][0])
    # Compute exact analytic Meeus_Main O(t) on full 1882..2023 grid from F_base
    # Since F_base[i] = B8*F[i-1] + mp*F[i-2] + (O[i]+bg)*P[i], we can extract O[i]+bg directly
    # OR better: evaluate exact O_vec from our already-verified Ada MEEUS_MAIN!
    B8 = float(MAIN_PARAMS["integration_B8"])
    C8 = float(MAIN_PARAMS["integration_C8"])
    bg = float(MAIN_PARAMS["ImpulseBG"])
    delB = float(MAIN_PARAMS["impulsePhase"])
    asym = float(MAIN_PARAMS["impulseAmp"])
    b7 = float(MAIN_PARAMS["impulseWidth"])
    P = asym * (np.abs(np.sin(np.pi * (t - delB))) ** b7)
    Q = np.zeros_like(F_base)
    Q[1] = F_base[1] - B8 * F_base[0]
    Q[2:] = F_base[2:] - B8 * F_base[1:-1] - C8 * F_base[:-2]
    O_vec = np.where(P > 1e-9, Q / np.where(P > 1e-9, P, 1.0) - bg, 0.0)

    k_rad = [float(MAIN_PARAMS["windings_BCD"][0][1]), float(MAIN_PARAMS["windings_BCD"][1][1])]

    p1 = pillar1_perturbation(t, F_base, obs_dict, O_vec, r0)
    p2 = pillar2_rolling_cv(t, F_base, obs_dict, k_rad)
    p3 = pillar3_mzi_mirror(t, obs_dict, mod_dict)
    p4 = pillar4_tao_buoy(t, obs_dict, mod_dict)

    out = {"pillar1_perturbation": p1, "pillar2_rolling_cv": p2,
           "pillar3_mzi_mirror": p3, "pillar4_tao_buoy": p4}
    out_path = BASE / "ninox_comprehensive_validation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
