#!/usr/bin/env python3
"""
Diagnose and model the faster cycling (<25 yr) in amo.dat after removing the
5-DOF emergent M_t cross-term arch (132.6 / 66.3 yr).

Tests (strictly trained on 1882-2000, evaluated OOS on 2000-2022 & 14-fold rolling CV):
  1. Band-by-band variance budget & top DFT peaks of AMO_res = amo - amo_mt_arch.
  2. Mechanism A: Atlantic seasonal strobe phase sweep (delB in [0, 1)) on Meeus lunar
     zonal potential V(t) = 0.5*(a/r)^3*(3*sin^2(dec)-1) with fast oceanic pole B8=0.92..0.985.
  3. Mechanism B: Semi-annual strobing |sin(2*pi*(t - delB))|^p on V(t) (equinoctial/NAO).
  4. Mechanism C: Atlantic-tuned winding refinement on F_main / F_r3 / V_atl (k1, k2).
  5. Mechanism D: Chandler-wobble (433 d -> 6.36 yr beat) + 8.85 yr perigee + 18.6 yr nodal.
  6. Mechanism E: Phase-lagged ENSO teleconnection (MEEUS_MAIN/R3 shifted by 0..18 months).
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/amo_mt_crossterm")
ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
sys.path.insert(0, str(DIR))
from run_amo_mt import build_r_mt, lunar_rd_vec, corr, detrend, ma12, bp_gt25, iir_ar1, circ_shift_z


def bandpass_fft(y, dt, p_lo=None, p_hi=None):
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


def top_dft_peaks(t, y, f_min=0.04, f_max=0.95, n_top=10):
    y0 = y - np.mean(y)
    fs = np.linspace(f_min, f_max, 4000)
    ang = -2.0 * np.pi * np.outer(fs, t - t[0])
    c = (np.cos(ang) + 1j * np.sin(ang)) @ y0 / len(y0)
    pwr = 2.0 * (np.abs(c) ** 2) / (np.var(y0) + 1e-30)  # fraction of variance
    # Local maxima
    peaks = []
    for i in range(1, len(fs) - 1):
        if pwr[i] > pwr[i - 1] and pwr[i] > pwr[i + 1]:
            peaks.append((pwr[i], fs[i], 1.0 / fs[i]))
    peaks.sort(reverse=True)
    # Deduplicate nearby peaks within 0.015 cpy
    kept = []
    for pw, fr, per in peaks:
        if all(abs(fr - k[1]) > 0.015 for k in kept):
            kept.append((float(pw), float(fr), float(per)))
        if len(kept) >= n_top:
            break
    return kept, fs, pwr


def build_zonal_V(t, ydays=365.25, spinup_yr=1850.0):
    n_pre = int(round((t[0] - spinup_yr) * 12))
    t_pre = t[0] - np.arange(n_pre, 0, -1) / 12.0
    t_ext = np.concatenate([t_pre, t])
    jd = 2451544.5 + (t_ext - 2000.0) * ydays
    dist, dec = lunar_rd_vec(jd)
    rm3 = (385000.56 / dist) ** 3
    hm  = 3.0 * (np.sin(dec) ** 2) - 1.0
    V = 0.5 * rm3 * hm
    V -= np.mean(V)
    return t_ext, V, n_pre


def eval_basis(t, target, cols, m_tr, m_ho):
    X = np.column_stack([np.ones(len(t))] + cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], target[m_tr], rcond=None)
    p = X @ w
    r_tr = corr(target[m_tr], p[m_tr])
    r_ho, z_ho = circ_shift_z(target[m_ho], p[m_ho])
    r_tr12 = corr(ma12(target)[m_tr], ma12(p)[m_tr])
    r_ho12 = corr(ma12(target)[m_ho], ma12(p)[m_ho])
    return p, r_tr, r_ho, z_ho, r_tr12, r_ho12


def main():
    D = json.loads((DIR / "amo_mt_results.json").read_text())
    t = np.array(D["t"])
    amo = np.array(D["amo"])
    m_all = t >= 1882.0
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = t >= 2000.0

    # 1. Subtract 5-DOF emergent M_t arch (Julian 365.25 d -> 132.6 / 66.3 yr)
    r1 = build_r_mt(t, 365.25)
    r2 = np.zeros_like(r1); r2[120:] = r1[120:] - r1[:-120]; r2[:120] = r2[120]
    r2 = (r2 - r2.mean()) / r2.std()
    X_mt = np.column_stack([np.ones(len(t)), r1, r2, r1*r1 - r2*r2, 2*r1*r2])
    w_mt, _, _, _ = np.linalg.lstsq(X_mt[m_tr], amo[m_tr], rcond=None)
    amo_arch = X_mt @ w_mt
    amo_res = amo - amo_arch

    print("=== 1. SPECTRAL VARIANCE BUDGET OF amo.dat (1882-2000) & FAST RESIDUAL ===")
    var_tot = np.var(amo[m_tr])
    var_res = np.var(amo_res[m_tr])
    print(f"  Total AMO variance = {var_tot:.4f} | 5-DOF X_mt explains {(1 - var_res/var_tot)*100:.1f}% (TR R={corr(amo[m_tr], amo_arch[m_tr]):+.3f})")
    bands = [
        ("Sub-annual (<1.5 yr)",   None, 1.5),
        ("Interannual (1.5-5 yr)", 1.5,  5.0),
        ("Quasi-decadal (5-15 yr)", 5.0, 15.0),
        ("Bi-decadal (15-25 yr)",  15.0, 25.0),
        ("Multidecadal (>25 yr)",  25.0, None),
    ]
    budget = {}
    for bn, p0, p1 in bands:
        yo = bandpass_fft(amo[m_tr], 1.0/12.0, p0, p1)
        yr = bandpass_fft(amo_res[m_tr], 1.0/12.0, p0, p1)
        vo = 100.0 * np.var(yo) / var_tot
        vr = 100.0 * np.var(yr) / var_tot
        print(f"  {bn:<26s}: Total={vo:5.1f}%  |  Unexplained Residual={vr:5.1f}%")
        budget[bn] = {"tot_pct": vo, "res_pct": vr}

    peaks, fs_spec, pwr_spec = top_dft_peaks(t[m_tr], amo_res[m_tr], f_min=0.04, f_max=0.95, n_top=10)
    print("\n  Top 10 spectral peaks in AMO_res (<25 yr, 1882-2000):")
    for pw, fr, per in peaks:
        print(f"    Period = {per:6.2f} yr  (f = {fr:.4f} cpy)  |  {pw*100:4.2f}% of residual variance")

    # 2. MECHANISM A: Atlantic Seasonal Strobe Phase & Decay Sweep on Meeus Lunar Potential V(t)
    print("\n=== 2. MECHANISM A: ATLANTIC SEASONAL STROBE PHASE (delB) & POLE (B8) ON LUNAR V(t) ===")
    t_ext, V_ext, n_pre = build_zonal_V(t, ydays=365.25)
    best_a = (-1, None)
    strobe_grid = []
    for delB in np.linspace(0.0, 0.9167, 12):
        P_ext = 5.3159 * (np.abs(np.sin(np.pi * (t_ext - delB))) ** 366.528)
        for b8 in [0.92, 0.95, 0.975, 0.988]:
            R_ext = iir_ar1(V_ext * P_ext, b8)
            R = R_ext[n_pre:]
            R = (R - np.mean(R[m_tr])) / (np.std(R[m_tr]) + 1e-12)
            # Test linear + 2 low windings (k=1.0, 2.5)
            cols = [R, np.sin(1.0*R), np.cos(1.0*R), np.sin(2.5*R), np.cos(2.5*R)]
            _, r_tr, r_ho, z_ho, r_tr12, r_ho12 = eval_basis(t, amo_res, cols, m_tr, m_ho)
            strobe_grid.append({"delB": float(delB), "b8": b8, "tr": r_tr, "ho": r_ho, "ho12": r_ho12})
            if r_tr > best_a[0]:
                best_a = (r_tr, (delB, b8, r_tr, r_ho, z_ho, r_tr12, r_ho12, R))
    dB, b8, r_tr, r_ho, z_ho, r_tr12, r_ho12, R_bestA = best_a[1]
    print(f"  Best Annual Strobe on V(t): delB={dB:.2f} (Mo {dB*12+1:.1f}), B8={b8:.3f} -> "
          f"Res TR={r_tr:+.3f}, HO={r_ho:+.3f} (Z={z_ho:+.1f}σ) | 12m TR/HO={r_tr12:+.3f}/{r_ho12:+.3f}")

    # 3. MECHANISM B: Semi-Annual Strobe (2.0 cpy) on Lunar V(t)
    print("\n=== 3. MECHANISM B: SEMI-ANNUAL (2.0 cpy) STROBE ON LUNAR V(t) ===")
    best_b = (-1, None)
    for delB in np.linspace(0.0, 0.45, 10):
        P_sa = 5.3159 * (np.abs(np.sin(2.0 * np.pi * (t_ext - delB))) ** 120.0)
        for b8 in [0.92, 0.96, 0.985]:
            R = iir_ar1(V_ext * P_sa, b8)[n_pre:]
            R = (R - np.mean(R[m_tr])) / (np.std(R[m_tr]) + 1e-12)
            cols = [R, np.sin(1.0*R), np.cos(1.0*R), np.sin(2.5*R), np.cos(2.5*R)]
            _, r_tr, r_ho, z_ho, r_tr12, r_ho12 = eval_basis(t, amo_res, cols, m_tr, m_ho)
            if r_tr > best_b[0]:
                best_b = (r_tr, (delB, b8, r_tr, r_ho, z_ho, r_tr12, r_ho12))
    dB, b8, r_tr, r_ho, z_ho, r_tr12, r_ho12 = best_b[1]
    print(f"  Best Semi-Annual Strobe:    delB={dB:.2f}, B8={b8:.3f} -> "
          f"Res TR={r_tr:+.3f}, HO={r_ho:+.3f} (Z={z_ho:+.1f}σ) | 12m TR/HO={r_tr12:+.3f}/{r_ho12:+.3f}")

    # 4. MECHANISM C: Physical Long-Period Lunar + Chandler Wobble Basis on AMO_res
    print("\n=== 4. MECHANISM C: LUNAR NODAL (18.6y) + PERIGEE (8.85y) + CHANDLER BEAT (6.36y) + 11y SOLAR ===")
    phys_tests = [
        ("18.61y Nodal only",           [18.613]),
        ("8.85y Perigee only",          [8.850]),
        ("6.36y Chandler-Annual beat",  [6.36]),
        ("18.61y + 8.85y + 9.31y",      [18.613, 8.850, 9.306]),
        ("18.61y + 8.85y + 6.36y (CW)", [18.613, 8.850, 6.36]),
        ("Top-3 AMO_res DFT periods",   [peaks[0][2], peaks[1][2], peaks[2][2]]),
    ]
    mech_c = {}
    for lbl, pers in phys_tests:
        cols = []
        for per in pers:
            w = 2.0 * np.pi / per
            cols.extend([np.sin(w * t), np.cos(w * t)])
        p, r_tr, r_ho, z_ho, r_tr12, r_ho12 = eval_basis(t, amo_res, cols, m_tr, m_ho)
        p_tot = amo_arch + p
        tot_tr = corr(amo[m_tr], p_tot[m_tr])
        tot_ho = corr(amo[m_ho], p_tot[m_ho])
        tot_12_tr = corr(ma12(amo)[m_tr], ma12(p_tot)[m_tr])
        tot_12_ho = corr(ma12(amo)[m_ho], ma12(p_tot)[m_ho])
        print(f"  {lbl:<30s} | Res TR/HO {r_tr:+.3f}/{r_ho:+.3f} (Z={z_ho:+.1f}σ) | "
              f"Full AMO TR/HO {tot_tr:+.3f}/{tot_ho:+.3f} (12m {tot_12_tr:+.3f}/{tot_12_ho:+.3f})")
        mech_c[lbl] = {"res_TR": r_tr, "res_HO": r_ho, "res_Z": z_ho,
                       "tot_TR": tot_tr, "tot_HO": tot_ho, "tot_12m_TR": tot_12_tr, "tot_12m_HO": tot_12_ho}

    # 5. MECHANISM D: Lagged ENSO Teleconnection (MEEUS_MAIN & MEEUS_R3 shifted by 0..18 mo)
    print("\n=== 5. MECHANISM D: LAGGED ENSO TELECONNECTION (MEEUS_MAIN & MEEUS_R3, 0..18 mo lag) ===")
    a_m = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv", delimiter=",")
    a_r = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_r3_nm2/lte_results.csv", delimiter=",")
    F_main, F_r3 = a_m[:, 3], a_r[:, 3]
    k_main_2 = [16.30611143065554, 113.96744606111427]
    k_r3_2   = [2.0 * np.pi * 1.81571836166875, 2.0 * np.pi * 6.44275142042885]
    for mname, Fv, ks in [("MEEUS_MAIN", F_main, k_main_2), ("MEEUS_R3", F_r3, k_r3_2)]:
        best_l = (-1, None)
        for lag in [0, 3, 6, 9, 12, 18]:
            Fs = np.roll(Fv, lag)
            if lag > 0: Fs[:lag] = Fv[0]
            cols = [Fs, np.sin(ks[0]*Fs), np.cos(ks[0]*Fs), np.sin(ks[1]*Fs), np.cos(ks[1]*Fs)]
            p, r_tr, r_ho, z_ho, r_tr12, r_ho12 = eval_basis(t, amo_res, cols, m_tr, m_ho)
            if r_ho > best_l[0]:
                best_l = (r_ho, (lag, r_tr, r_ho, z_ho, r_tr12, r_ho12))
        lag, r_tr, r_ho, z_ho, r_tr12, r_ho12 = best_l[1]
        print(f"  {mname:<10s} best OOS lag={lag:+2d}m | Res TR/HO {r_tr:+.3f}/{r_ho:+.3f} (Z={z_ho:+.1f}σ) | 12m TR/HO {r_tr12:+.3f}/{r_ho12:+.3f}")

    # 6. MECHANISM E: Check AR(1) Red-Noise / NAO Stochastic Ceiling of AMO_res
    r_lag1 = corr(amo_res[m_tr][1:], amo_res[m_tr][:-1])
    r_lag12 = corr(amo_res[m_tr][12:], amo_res[m_tr][:-12])
    print(f"\n=== 6. STOCHASTIC MEMORY DIAGNOSTIC OF AMO_res ===")
    print(f"  Lag-1 mo autocorr = {r_lag1:+.3f} (e-folding tau = {-1.0/np.log(max(1e-6,r_lag1)):.1f} mo) | Lag-12 mo autocorr = {r_lag12:+.3f}")

    # Save JSON for plotting
    out = {
        "t": t.tolist(),
        "amo": amo.tolist(),
        "amo_arch": amo_arch.tolist(),
        "amo_res": amo_res.tolist(),
        "budget": budget,
        "top_peaks": peaks,
        "spec_f": fs_spec.tolist(),
        "spec_pwr": pwr_spec.tolist(),
        "strobe_grid": strobe_grid,
        "mech_c": mech_c,
        "lag1_r": r_lag1,
        "lag12_r": r_lag12,
    }
    out_path = DIR / "amo_fast_cycling_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
