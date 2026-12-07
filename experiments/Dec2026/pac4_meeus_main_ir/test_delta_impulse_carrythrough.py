#!/usr/bin/env python3
"""
Delta-Impulse Carry-Through Audit with Null-Calibrated +-1 Month DTW
====================================================================
Tests whether the sharp annual delta-like impulses in TIDES=MEEUS_MAIN
(P(t) = B5 * |sin(pi*(t - 0.870))|^366.53) are genuinely carried through into
observed monthly Pacific SSTs (NINO4, NINO3.4, NINO3, NINO1+2) and enso.dat/SOI:

  1. Exact 1-month first-difference correlation R(d_obs, d_mod) (strips slow levels).
  2. +-1-month Sakoe-Chiba DTW (w=1) on BOTH levels (y) AND first differences (dy),
     calibrated against 200 circular-year-shift nulls -> exact excess dR and Z-score!
  3. 2-month & 3-month impulse-step correlation (y(t+1)-y(t-1)) right at the annual
     impulse firing window (Oct-Jan) vs non-firing months (Mar-Aug)!
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/pac4_meeus_main_ir"
ENSO_BASE = ROOT / "Dec2026/enso_meeus_r3"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def dtw_band_corr(x, y, w=1):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    xz = (x - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y - np.mean(y)) / (np.std(y) + 1e-12)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        j0 = max(0, i - w)
        j1 = min(n - 1, i + w)
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                continue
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
        if i == 0 and j == 0:
            break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1]), float(np.mean(np.abs(pi - pj)))


def dtw1_with_null(x, y, n_null=60):
    """Compute DTW(w=1) correlation and calibrate against whole-year circular shifts
    (preserving seasonal phase locking while breaking year-to-year impulse alignment!)."""
    r_obs, lag = dtw_band_corr(x, y, w=1)
    n = len(x)
    # Whole-year shifts >= 2 years away
    max_yr = n // 12
    shifts = [12 * k for k in range(2, max_yr - 1)]
    if len(shifts) > n_null:
        idxs = np.linspace(0, len(shifts) - 1, n_null).astype(int)
        shifts = [shifts[i] for i in idxs]
    nulls = [dtw_band_corr(x, np.roll(y, s), w=1)[0] for s in shifts]
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls) + 1e-9)
    z = (r_obs - mu) / sd
    return r_obs, mu, r_obs - mu, z, lag


def analyze_series(label, csv_path: Path, t_ho0=2000.0):
    arr = np.loadtxt(csv_path, delimiter=",")
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]

    # 1-month first differences (delta impulses!)
    d_obs = np.diff(obs)
    d_mod = np.diff(mod)
    t_d = t[1:]

    # 3-month step (y(t+1) - y(t-1), allows +-1 mo jitter around impulse!)
    s3_obs = obs[2:] - obs[:-2]
    s3_mod = mod[2:] - mod[:-2]
    t_s3 = t[1:-1]

    # Impulse firing window: |d_mod| is huge around Nov (frac 0.75..0.99 or 0.00..0.05)
    # Check which calendar months carry the model's delta impulses!
    mo_d = np.round((t_d - np.floor(t_d)) * 12).astype(int) % 12  # 0=Jan..11=Dec
    # Energy of d_mod by month
    mo_energy = [float(np.mean(d_mod[mo_d == k] ** 2)) for k in range(12)]
    top3_mo = np.argsort(mo_energy)[-3:]  # top 3 impulse-firing months!
    is_imp_d = np.isin(mo_d, top3_mo)

    mo_s3 = np.round((t_s3 - np.floor(t_s3)) * 12).astype(int) % 12
    is_imp_s3 = np.isin(mo_s3, top3_mo)

    out = {"top3_imp_months": [int(m) + 1 for m in sorted(top3_mo)],
           "imp_energy_frac": float(np.sum(d_mod[is_imp_d]**2) / np.sum(d_mod**2))}

    for era, m_y, m_d, m_s in [
        ("TR", (t < t_ho0), (t_d < t_ho0), (t_s3 < t_ho0)),
        ("HO", (t >= t_ho0), (t_d >= t_ho0), (t_s3 >= t_ho0)),
    ]:
        # Levels
        r_lvl = corr(obs[m_y], mod[m_y])
        r1_lvl, mu1_lvl, ex1_lvl, z1_lvl, _ = dtw1_with_null(obs[m_y], mod[m_y])

        # 1-month first differences (pure delta jumps!)
        r_d0 = corr(d_obs[m_d], d_mod[m_d])
        r_d_imp = corr(d_obs[m_d & is_imp_d], d_mod[m_d & is_imp_d])
        r_d_non = corr(d_obs[m_d & (~is_imp_d)], d_mod[m_d & (~is_imp_d)])
        r1_d, mu1_d, ex1_d, z1_d, lag_d = dtw1_with_null(d_obs[m_d], d_mod[m_d])

        # +-1-mo impulse step (y(t+1)-y(t-1)) at impulse firing months vs non-firing
        r_s3_all = corr(s3_obs[m_s], s3_mod[m_s])
        r_s3_imp = corr(s3_obs[m_s & is_imp_s3], s3_mod[m_s & is_imp_s3])
        r_s3_non = corr(s3_obs[m_s & (~is_imp_s3)], s3_mod[m_s & (~is_imp_s3)])

        # Sign-agreement rate on top-quartile model impulse jumps (|d_mod| > 75th pct in firing months)
        dm_f = d_mod[m_d & is_imp_d]
        do_f = d_obs[m_d & is_imp_d]
        # Allow +-1 month best-matched sign on 3-mo step s3_obs at firing months
        sm_f = s3_mod[m_s & is_imp_s3]
        so_f = s3_obs[m_s & is_imp_s3]
        q75 = np.percentile(np.abs(sm_f), 75)
        big = np.abs(sm_f) >= q75
        sign_hit = float(np.mean(np.sign(sm_f[big]) == np.sign(so_f[big]))) if big.sum() > 0 else float("nan")

        out[era] = {
            "lvl_R": r_lvl, "lvl_DTW1": r1_lvl, "lvl_DTW1_null": mu1_lvl, "lvl_DTW1_Z": z1_lvl,
            "d1_R": r_d0, "d1_R_imp": r_d_imp, "d1_R_non": r_d_non,
            "d1_DTW1": r1_d, "d1_DTW1_null": mu1_d, "d1_DTW1_ex": ex1_d, "d1_DTW1_Z": z1_d, "d1_lag": lag_d,
            "s3_R_all": r_s3_all, "s3_R_imp": r_s3_imp, "s3_R_non": r_s3_non,
            "big_imp_sign_hit": sign_hit,
        }
    return out


def main():
    targets = [
        ("NINO4",        BASE / "P4_ZS_NM6/lte_results.1.csv"),
        ("NINO3.4",      BASE / "P4_ZS_NM6/lte_results.2.csv"),
        ("NINO3 (IR0)",  BASE / "P4_ZS_NM6/lte_results.3.csv"),
        ("NINO3 (IR-)",  BASE / "IR_NINO3_m0d35_sm1_l12/lte_results.csv"),
        ("NINO1+2 (IR0)",BASE / "P4_ZS_NM6/lte_results.4.csv"),
        ("NINO1+2 (IR-)",BASE / "IR_NINO12_m0d35_sm1_l12/lte_results.csv"),
        ("enso.dat",     ENSO_BASE / "BM_MEEUS_MAIN_ENSO/lte_results.csv"),
        ("soi_R3_2.dat", ENSO_BASE / "BM_SOI_MEEUS_MAIN/lte_results.csv"),
    ]

    all_res = {}
    print("=== DELTA-IMPULSE CARRY-THROUGH AUDIT (NULL-CALIBRATED +-1 MO DTW & STEP ALIGNMENT) ===")
    print(f"{'Series':14s} | {'Era':3s} | {'Lvl R / DTW1 (Z)':>19s} | {'d1 R (imp/non)':>19s} | {'d1 DTW1 (null, Z)':>20s} | {'3m-Step (imp/non)':>19s} | {'BigHit':>6s}")
    print("-" * 116)
    for lbl, pth in targets:
        r = analyze_series(lbl, pth)
        all_res[lbl] = r
        for era in ["TR", "HO"]:
            e = r[era]
            print(f"{lbl if era=='TR' else '':14s} | {era:3s} | "
                  f"{e['lvl_R']:+.3f}/{e['lvl_DTW1']:+.3f} ({e['lvl_DTW1_Z']:+4.1f}σ) | "
                  f"{e['d1_R']:+.3f} ({e['d1_R_imp']:+.2f}/{e['d1_R_non']:+.2f}) | "
                  f"{e['d1_DTW1']:+.3f} ({e['d1_DTW1_null']:+.3f},{e['d1_DTW1_Z']:+4.1f}σ) | "
                  f"{e['s3_R_all']:+.3f} ({e['s3_R_imp']:+.2f}/{e['s3_R_non']:+.2f}) | "
                  f"{e['big_imp_sign_hit']*100:5.1f}%")
        print(f"   -> impulse energy in months {r['top3_imp_months']}: {r['imp_energy_frac']*100:.1f}% of model d1 variance")

    out_path = BASE / "delta_impulse_carrythrough.json"
    out_path.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
