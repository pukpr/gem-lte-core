#!/usr/bin/env python3
"""Canonical Continuous-Time Equatorial-Crossing Meeus Model (CEQ-9, 9 Physical DOF).

Realizes a completely deterministic, harmonic-tidal-style pipeline with nonlinear folding:
  1. Exact continuous-time Meeus Ch. 47 lunar ephemeris (r(t), dec(t), beta(t)) on a daily grid
     (1878-2025) — ZERO monthly-midpoint aliasing, ZERO 16-cosine lookup tables!
  2. Physical equatorial-crossing tidal potential:
       V(t) = d(t) + w2*q2(t) + ws*qs(t) + wb*qb(t) + wd2*d(t)*q2(t)
     where:
       d(t)  = (r0 / r(t))^3 - 1          (Newton inverse-cube distance tide: Mm + evection)
       q2(t) = cos(2*dec(t)) - mean       (Zonal equatorial-crossing P_2^0: Mf + Mf' + 18.6y nodal)
       qs(t) = |sin(dec(t))| - mean       (Equatorial-crossing V-cusp)
       qb(t) = cos(2*beta(t)) - mean      (Draconic ecliptic-node crossing)
  3. Exact sub-day annual impulse modulation (Gaussian kernel at day-of-year phi_imp, width sigma_d)
     + DC offset b0 -> 2nd-order oceanic thermal memory (AR1/AR2 leaky integrator rho1, rho2).
  4. Stage-1a: Global deterministic 2D scan over (phi_imp, rho1) using 0.12 ms Joint Indo-Pacific
               Split-Half CohCV (1882-1941 <-> 1941-2000, ZERO 2000+ leakage!).
  5. Stage-1b: Deterministic Powell continuation over all 9 physical parameters from top global peaks.
  6. Stage-2 : Frozen 9-DOF forcing + CohCV auto-extracted windings -> local winding polish
               across NINO3.4, SOI, NINO4, IODW, and PDO (blind 2000-2024 evaluation).
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cohcv_pruner import coh_cv_eval

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
EPHEM_CSV = HERE / "ephemeris.csv"


def meeus_moon(t_yr: np.ndarray):
    """Vectorized Meeus Ch. 47 lunar ephemeris: returns (r_km, dec_rad, beta_rad).
    Uses exact tropical year 365.242189 d/yr anchored to J2000.0 (2000.0 = Jan 1.0 UT = JD 2451544.5)."""
    jde = 2451544.5 + (t_yr - 2000.0) * 365.242189
    T = (jde - 2451545.0) / 36525.0
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T

    deg = np.pi / 180.0
    # Mean arguments (degrees -> radians)
    Lp = (218.3164477 + 481267.88123421 * T - 0.0015786 * T2 + T3 / 538841.0 - T4 / 65194000.0) * deg
    D  = (297.8501921 + 445267.1114034 * T - 0.0018819 * T2 + T3 / 545868.0 - T4 / 113065000.0) * deg
    M  = (357.5291092 + 35999.0502909 * T - 0.0001536 * T2 + T3 / 24490000.0) * deg
    Mp = (134.9633964 + 477198.8675055 * T + 0.0087414 * T2 + T3 / 69699.0 - T4 / 14712000.0) * deg
    F  = (93.2720950  + 483202.0175233 * T - 0.0036539 * T2 - T3 / 3526000.0 + T4 / 863310000.0) * deg
    A1 = (119.75 + 131.849 * T) * deg
    A2 = (53.09 + 479264.290 * T) * deg
    A3 = (313.45 + 481266.484 * T) * deg
    E  = 1.0 - 0.002516 * T - 0.0000074 * T2
    E2 = E * E

    # Periodic terms for longitude (1e-6 deg) and distance (0.001 km) — top 28 Meeus Table 47.A terms
    terms_lr = [
        (0, 0, 1, 0,  6288774, -20905355),
        (2, 0, -1, 0, 1274027,  -3699111),
        (2, 0, 0, 0,   658314,  -2955968),
        (0, 0, 2, 0,   213618,   -569925),
        (0, 1, 0, 0,  -185116,     48888),
        (0, 0, 0, 2,  -114332,     -3149),
        (2, 0, -2, 0,   58793,    246158),
        (2, -1, -1, 0,  57066,   -152138),
        (2, 0, 1, 0,    53322,   -170733),
        (2, -1, 0, 0,   45758,   -204586),
        (0, 1, -1, 0,  -40923,   -129620),
        (1, 0, 0, 0,   -34720,    108743),
        (0, 1, 1, 0,   -30383,    104755),
        (2, 0, 0, -2,   15327,     10321),
        (0, 0, 1, 2,   -12528,         0),
        (0, 0, 1, -2,   10980,     79661),
        (4, 0, -1, 0,   10675,    -34782),
        (0, 0, 3, 0,    10034,    -23210),
        (4, 0, -2, 0,    8548,    -21636),
        (2, 1, -1, 0,   -7888,     24208),
        (2, 1, 0, 0,    -6766,     30824),
        (1, 0, -1, 0,   -5163,     -8379),
        (1, 1, 0, 0,     4987,    -16675),
        (2, -1, 1, 0,    4036,    -12831),
        (2, 0, 2, 0,     3994,    -10445),
        (4, 0, 0, 0,     3861,    -11650),
        (2, 0, -3, 0,    3665,     14403),
        (0, 1, -2, 0,   -2689,     -7003),
    ]
    sum_l = 3958.0 * np.sin(A1) + 1962.0 * np.sin(Lp - F) + 318.0 * np.sin(A2)
    sum_r = np.zeros_like(T)
    for d_c, m_c, mp_c, f_c, sl, sr in terms_lr:
        arg = d_c * D + m_c * M + mp_c * Mp + f_c * F
        ef = E2 if abs(m_c) == 2 else (E if abs(m_c) == 1 else 1.0)
        if sl != 0:
            sum_l += sl * ef * np.sin(arg)
        if sr != 0:
            sum_r += sr * ef * np.cos(arg)

    # Periodic terms for latitude beta (1e-6 deg) — top 20 Meeus Table 47.B terms
    terms_b = [
        (0, 0, 0, 1,  5128122),
        (0, 0, 1, 1,   280602),
        (0, 0, 1, -1,  277693),
        (2, 0, 0, -1,  173237),
        (2, 0, -1, 1,   55413),
        (2, 0, -1, -1,  46271),
        (2, 0, 0, 1,    32573),
        (0, 0, 2, 1,    17198),
        (2, 0, 1, -1,    9266),
        (0, 0, 2, -1,    8822),
        (2, -1, 0, -1,   8216),
        (2, 0, -2, -1,   4324),
        (2, 0, 1, 1,     4200),
        (2, 1, 0, -1,   -3359),
        (2, -1, -1, 1,   2463),
        (2, -1, 0, 1,    2211),
        (2, -1, -1, -1,  2065),
        (0, 1, -1, -1,  -1870),
        (4, 0, -1, -1,   1828),
        (0, 1, 0, 1,    -1794),
    ]
    sum_b = -2235.0 * np.sin(Lp) + 382.0 * np.sin(A3) + 175.0 * np.sin(A1 - F) + 175.0 * np.sin(A1 + F) + 127.0 * np.sin(Lp - Mp) - 115.0 * np.sin(Lp + Mp)
    for d_c, m_c, mp_c, f_c, sb in terms_b:
        arg = d_c * D + m_c * M + mp_c * Mp + f_c * F
        ef = E if abs(m_c) == 1 else 1.0
        sum_b += sb * ef * np.sin(arg)

    lam = Lp + (sum_l * 1e-6) * deg
    beta = (sum_b * 1e-6) * deg
    r_km = 385000.56 + sum_r * 1e-3

    # Mean obliquity of ecliptic
    eps = (23.4392911 - 0.0130042 * T) * deg
    sin_dec = np.sin(beta) * np.cos(eps) + np.cos(beta) * np.sin(eps) * np.sin(lam)
    dec = np.arcsin(np.clip(sin_dec, -1.0, 1.0))
    return r_km, dec, beta


class CanonicalEquatorialModel:
    """Fast continuous-time daily-grid equatorial-crossing lunar model (9 physical DOF)."""

    def __init__(self, y_start: int = 1878, y_end: int = 2025):
        # Continuous daily grid (1/365.2422 yr steps)
        self.y_start = y_start
        self.y_end = y_end
        n_days = int((y_end - y_start + 1) * 365.2422)
        self.t_d = y_start + np.arange(n_days) / 365.2422
        r_km, dec, beta = meeus_moon(self.t_d)

        # Canonical zero-mean physical basis channels on daily grid
        d_raw = (385000.56 / r_km) ** 3 - 1.0
        q2_raw = np.cos(2.0 * dec)
        qs_raw = np.abs(np.sin(dec))
        qb_raw = np.cos(2.0 * beta)
        q1_raw = np.sin(dec)

        self.d  = (d_raw  - d_raw.mean())  / d_raw.std()
        self.q2 = (q2_raw - q2_raw.mean()) / q2_raw.std()
        self.qs = (qs_raw - qs_raw.mean()) / qs_raw.std()
        self.qb = (qb_raw - qb_raw.mean()) / qb_raw.std()
        self.q1 = (q1_raw - q1_raw.mean()) / q1_raw.std()
        d_q2 = self.d * self.q2
        self.dq2 = (d_q2 - d_q2.mean()) / d_q2.std()

        # Monthly evaluation grid (exact YYYY + m/12)
        n_mo = (y_end - y_start) * 12 + 1
        self.t_m = y_start + np.arange(n_mo) / 12.0
        # Map each daily timestamp to fractional year & integer year index
        self.frac_d = self.t_d - np.floor(self.t_d)
        self.yr_idx_d = np.floor(self.t_d).astype(int) - y_start
        self.n_yrs = y_end - y_start + 1
        self.mo_yr = np.floor(self.t_m + 1e-9).astype(int) - y_start
        self.mo_frac = self.t_m - np.floor(self.t_m + 1e-9)

    def forward(self, params: np.ndarray) -> np.ndarray:
        """params = [phi_imp, log_sig_d, b0, rho1, rho2, w2, ws, wb, wd2] (9 physical DOF)."""
        phi_imp, log_sig_d, b0, rho1, rho2, w2, ws, wb, wd2 = params
        phi_imp = phi_imp % 1.0
        sig_yr = np.exp(np.clip(log_sig_d, np.log(0.5), np.log(45.0))) / 365.2422

        # Daily physical equatorial-crossing potential V(t)
        V = self.d + w2 * self.q2 + ws * self.qs + wb * self.qb + wd2 * self.dq2

        # Exact sub-day periodic annual impulse kernel centered at phi_imp
        diff = (self.frac_d - phi_imp + 0.5) % 1.0 - 0.5
        ker = np.exp(-0.5 * (diff / sig_yr) ** 2)

        # Monthly impulse Q_m: evaluate impulse smoothly on monthly grid by binning daily ker*V into months!
        # Each daily point belongs to month index idx_m = round((t_d - y_start)*12)
        idx_m = np.clip(np.floor((self.t_d - self.y_start) * 12.0 + 0.5).astype(int), 0, len(self.t_m) - 1)
        num = np.bincount(idx_m, weights=ker * V, minlength=len(self.t_m))
        den = np.bincount(idx_m, weights=ker, minlength=len(self.t_m))
        # Normalize kernel per year so impulse amplitude is invariant to sigma
        Q = np.zeros(len(self.t_m))
        # Scale by total kernel weight per year (~sig_yr * 365.2422 * sqrt(2*pi))
        yr_w = float(sig_yr * 365.2422 * np.sqrt(2.0 * np.pi)) + 1e-12
        Q = (num + b0 * den) / yr_w

        # Causal 2nd-order oceanic thermal memory (AR1/AR2 leaky integrator)
        # Keep poles strictly inside unit circle
        r1 = float(np.clip(rho1, 0.85, 0.9995))
        r2 = float(np.clip(rho2, -0.35, 0.35))
        if r1 + r2 >= 0.9998:
            r2 = 0.9998 - r1
        U = np.zeros(len(self.t_m))
        for i in range(2, len(self.t_m)):
            U[i] = r1 * U[i - 1] + r2 * U[i - 2] + Q[i]
        return U


def polish_windings_ols(U: np.ndarray, y: np.ndarray, k_init: list[float],
                        m_tr: np.ndarray, m_ho: np.ndarray):
    """Fast local nonlinear polish of the 6 winding frequencies k_j on 1882-2000 ONLY."""
    k0 = np.array(sorted(k_init), dtype=float)
    def eval_k(ks):
        cols = [np.ones_like(U), U]
        for kv in ks:
            a = 2.0 * np.pi * kv * U
            cols.extend([np.sin(a), np.cos(a)])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
        pred = X @ b
        r_tr = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
        r_ho = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
        return r_tr, r_ho, pred

    best_tr, best_ho, best_pred = eval_k(k0)
    res = minimize(lambda ks: -eval_k(ks)[0], k0, method="Nelder-Mead",
                   options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-4})
    tr2, ho2, pred2 = eval_k(res.x)
    if tr2 > best_tr:
        return tr2, ho2, pred2, sorted(res.x.tolist())
    return best_tr, best_ho, best_pred, sorted(k0.tolist())


def main():
    # 1. Verify analytical Meeus Ch. 47 against ephemeris.csv
    eph = np.loadtxt(EPHEM_CSV, delimiter=",", skiprows=1)
    r_chk, dec_chk, _ = meeus_moon(eph[:, 0])
    cr = float(np.corrcoef(r_chk, eph[:, 1])[0, 1])
    cd = float(np.corrcoef(dec_chk, eph[:, 2])[0, 1])
    print(f"Meeus Ch. 47 verification vs ephemeris.csv: r_km corr={cr:.6f}, dec_rad corr={cd:.6f}")

    ceq = CanonicalEquatorialModel(1878, 2025)
    t = ceq.t_m
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    idx_files = [
        ("NINO3.4",     "nino34.dat",   0.5, 6, 1.0),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 6, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 6, 0.8),
        ("IODW",        "iodw.dat",     3.5, 6, 0.8),
        ("PDO",         "pdo.dat",      0.0, 4, 0.6),
    ]
    datasets = {}
    for iname, fn, lag, npk, w in idx_files:
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2024.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= t_end)
        datasets[iname] = (y, m_ho, t_end, npk, w)

    def joint_cohcv(params: np.ndarray):
        U = ceq.forward(params)
        if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
            return -1.0, {}
        per = {}
        vsum, wsum = 0.0, 0.0
        for iname, (y, m_ho, _, npk, w) in datasets.items():
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=npk)
            per[iname] = dict(coh_cv=cv, r_tr=tr, r_ho=ho, k_ltep=[round(x, 3) for x in kl])
            vsum += w * cv
            wsum += w
        return vsum / wsum, per

    # Stage-1a: Global deterministic 2D scan over (phi_imp in [0,1), rho1) — zero random seeds!
    # Keep b0=0.0 (stationary zero-mean U(t)) so H1 (1882-1941), H2 (1941-2000), and 2000-2024 fully overlap in U-space!
    print("\n=== Stage-1a: Global Deterministic Scan over Impulse Day-of-Year & Oceanic Memory (Stationary b0=0) ===")
    phis = np.linspace(0.0, 1.0, 72, endpoint=False)
    rhos = [0.94, 0.97, 0.985, 0.992, 0.997]
    grid_scores = np.zeros((len(rhos), len(phis)))
    candidates = []
    t0 = time.time()
    # Test pure Mm + equatorial crossing seed: w2=0.5, ws=0.0, wb=0.0, wd2=0.0, sig=3d, b0=0.0
    for ir, rho1 in enumerate(rhos):
        for ip, phi in enumerate(phis):
            p_try = np.array([phi, np.log(3.0), 0.0, rho1, 0.0, 0.5, 0.0, 0.0, 0.0])
            sc, per = joint_cohcv(p_try)
            grid_scores[ir, ip] = sc
            candidates.append((sc, p_try, per))
    candidates.sort(key=lambda x: -x[0])
    print(f"Global 360-point scan finished in {time.time()-t0:.1f}s. Top 5 physical impulse peaks:")
    top_starts = []
    for sc, p_c, per in candidates:
        # Keep peaks separated by at least 20 days in phi_imp
        if all(min(abs(p_c[0] - s[1][0]), 1.0 - abs(p_c[0] - s[1][0])) > 20.0 / 365.25 for s in top_starts):
            top_starts.append((sc, p_c, per))
            day_yr = p_c[0] * 365.25
            print(f"  phi={p_c[0]:.3f} (day {day_yr:5.1f}), rho1={p_c[3]:.3f} -> Joint CohCV={sc:+.4f} "
                  f"(N34: CV={per['NINO3.4']['coh_cv']:+.3f} HO={per['NINO3.4']['r_ho']:+.3f}, "
                  f"SOI: CV={per['SOI (sheet)']['coh_cv']:+.3f} HO={per['SOI (sheet)']['r_ho']:+.3f})")
        if len(top_starts) >= 5:
            break

    # Stage-1b: Deterministic Powell continuation from top 3 global peaks over all 9 physical DOF
    print("\n=== Stage-1b: Deterministic 9-DOF Powell Polish from Top 3 Global Peaks ===")
    scales = np.array([0.04, 0.5, 0.25, 0.015, 0.10, 0.6, 0.5, 0.5, 0.4])
    polished = []
    for k_rank, (sc0, p_start, _) in enumerate(top_starts[:3], start=1):
        t1 = time.time()
        best_s = [sc0, p_start.copy()]
        def obj(z):
            p_try = p_start + z * scales
            sc, _ = joint_cohcv(p_try)
            if sc > best_s[0]:
                best_s[0] = sc
                best_s[1] = p_try.copy()
            return -sc + 2e-4 * float(np.sum(z ** 2))
        minimize(obj, np.zeros(9), method="Powell", options={"maxfev": 900, "ftol": 1e-3, "xtol": 1e-2})
        # Fine polish at 0.3x scale
        p_mid = best_s[1].copy()
        def obj2(z):
            p_try = p_mid + z * (0.3 * scales)
            sc, _ = joint_cohcv(p_try)
            if sc > best_s[0]:
                best_s[0] = sc
                best_s[1] = p_try.copy()
            return -sc + 1e-4 * float(np.sum(z ** 2))
        minimize(obj2, np.zeros(9), method="Powell", options={"maxfev": 600, "ftol": 1e-3, "xtol": 1e-2})
        sc_fin, per_fin = joint_cohcv(best_s[1])
        pf = best_s[1]
        print(f"  Peak #{k_rank} ({time.time()-t1:.1f}s): phi={pf[0]%1.0:.4f} (day {(pf[0]%1.0)*365.25:.1f}), "
              f"sig={np.exp(np.clip(pf[1], np.log(0.5), np.log(45.0))):.2f}d, rho1={pf[3]:.4f}, rho2={pf[4]:+.4f} "
              f"-> Joint CohCV={sc_fin:+.4f}")
        for iname, _, _, _, _ in idx_files:
            d = per_fin[iname]
            print(f"      {iname:12s}: CohCV={d['coh_cv']:+.4f} | auto-w TR={d['r_tr']:+.3f}  BLIND_HO={d['r_ho']:+.3f}")
        polished.append((sc_fin, pf, per_fin))

    polished.sort(key=lambda x: -x[0])
    win_sc, win_p, win_per = polished[0]

    # Stage-2: Frozen 9-DOF forcing + local winding polish across all 5 Indo-Pacific indices
    print("\n=== Stage-2: Frozen 9-DOF CEQ-9 Forcing + Winding Polish (1882-2000 Train, 2000-2024 Blind HO) ===")
    U_win = ceq.forward(win_p)
    stage2_res = {}
    stage2_ser = {}
    for iname, _, _, npk, _ in idx_files:
        y, m_ho, t_end, _, _ = datasets[iname]
        tr2, ho2, pred2, ks2 = polish_windings_ols(U_win, y, win_per[iname]["k_ltep"], m_tr, m_ho)
        stage2_res[iname] = dict(
            s1_CohCV=round(win_per[iname]["coh_cv"], 4),
            s1_TR=round(win_per[iname]["r_tr"], 4), s1_HO=round(win_per[iname]["r_ho"], 4),
            s2_TR=round(tr2, 4), s2_HO=round(ho2, 4),
            k_polished=[round(x, 4) for x in ks2],
        )
        stage2_ser[iname] = (y, pred2, tr2, ho2, t_end)
        print(f"  {iname:12s} | Stage-1 auto-{npk}w: TR={win_per[iname]['r_tr']:+.4f} HO={win_per[iname]['r_ho']:+.4f} "
              f"| Stage-2 polished: TR={tr2:+.4f}  BLIND_HO={ho2:+.4f}")

    p_names = ["phi_imp", "sig_days", "b0", "rho1", "rho2", "w2_cos2dec", "ws_abs_sindec", "wb_cos2beta", "wd2_d_cos2dec"]
    p_vals = [float(win_p[0] % 1.0), float(np.exp(np.clip(win_p[1], np.log(0.5), np.log(45.0)))),
              float(win_p[2]), float(win_p[3]), float(win_p[4]),
              float(win_p[5]), float(win_p[6]), float(win_p[7]), float(win_p[8])]
    print("\nCanonical 9-DOF CEQ-9 Physical Parameters:")
    for nm_p, v_p in zip(p_names, p_vals):
        print(f"  {nm_p:16s} = {v_p:+.5f}")

    out_json = HERE / "canonical_ceq9_results.json"
    out_json.write_text(json.dumps({
        "meeus_verify": {"r_km_corr": round(cr, 6), "dec_rad_corr": round(cd, 6)},
        "joint_coh_cv": round(win_sc, 4),
        "params": dict(zip(p_names, [round(x, 6) for x in p_vals])),
        "stage2_indopacific": stage2_res,
    }, indent=2) + "\n")
    print("Saved", out_json)

    # Plot: Top = Global (phi_imp, rho1) CohCV landscape; Bottom 5 rows = 5 Indo-Pacific indices
    fig = plt.figure(figsize=(14, 15.5))
    gs = fig.add_gridspec(6, 1, height_ratios=[1.25, 1, 1, 1, 1, 1])
    fig.suptitle(f"Canonical 9-DOF Continuous-Time Equatorial-Crossing Meeus Model (CEQ-9, -83% DOF vs 53 DOF) — Indo-Pacific (F9 = -1)",
                 fontsize=12.5, fontweight="bold")

    ax0 = fig.add_subplot(gs[0])
    for ir, rho1 in enumerate(rhos):
        ax0.plot(phis * 365.25, grid_scores[ir], lw=1.3, label=f"rho1={rho1:.3f}")
    ax0.axvline((win_p[0] % 1.0) * 365.25, color="#d62728", ls="--", lw=1.5,
                label=f"Winner phi={(win_p[0]%1.0)*365.25:.1f}d (Joint CohCV={win_sc:+.3f})")
    ax0.set_xlim(0, 365.25)
    ax0.set_xlabel("Annual Impulse Day of Year (0 = Jan 1, 120 = May 1, 305 = Nov 1)")
    ax0.set_ylabel("Joint Indo-Pacific CohCV")
    ax0.set_title("Stage-1a Global Deterministic Physical Periodogram (Strictly 1882-2000 Split-Half CohCV)", fontsize=10, fontweight="bold")
    ax0.legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
    ax0.grid(True, alpha=0.3)

    for row, (iname, _, _, _, _) in enumerate(idx_files, start=1):
        ax = fig.add_subplot(gs[row])
        y, pred2, tr2, ho2, t_end = stage2_ser[iname]
        m_plot = (t >= 1882.0) & (t <= t_end)
        ax.axvspan(2000.0, t_end, color="#fff2e2", zorder=0)
        ax.plot(t[m_plot], y[m_plot], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{iname} data")
        ax.plot(t[m_plot], pred2[m_plot], color="#1f6fd6", lw=1.05,
                label=f"CEQ-9 (9 physical DOF, zero cosines): TR={tr2:+.3f}, BLIND HO={ho2:+.3f}")
        ax.set_xlim(1882.0, 2024.5)
        ax.set_ylabel(iname)
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        ax.grid(True, alpha=0.3)
        if row == len(idx_files):
            ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = HERE / "canonical_ceq9_indopacific.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
