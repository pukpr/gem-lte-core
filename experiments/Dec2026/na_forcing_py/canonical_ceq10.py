#!/usr/bin/env python3
"""Canonical 10-DOF Continuous-Time Semi-Annual Equatorial-Crossing Meeus Model (CEQ-10).

Upgrades CEQ-9 with:
  1. Exact J2000 Julian-day clock (jde = 2451544.5 + (t - 2000.0)*365.25 -> corr = 0.999999 vs ephemeris.csv).
  2. Physical semi-annual equatorial-crossing impulse gate with spring/fall asymmetry:
       K(t) = (1 + asym)*G(t - phi) + (1 - asym)*G(t - (phi + 0.5))
     spanning pure 1x/yr (asym = +-1) to symmetric 2x/yr equinox crossing (asym = 0).
  3. Broad-plateau stability objective (0.5*CohCV(phi) + 0.25*CohCV(phi-3d) + 0.25*CohCV(phi+3d))
     strictly inside 1882-2000 (ZERO 2000+ leakage!) to reject fragile 1-day spikes.
  4. Total = 10 physical DOF (-81% vs 53-DOF SOI_SHEET), ZERO cosine lookup tables!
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
from canonical_equatorial_meeus import polish_windings_ols

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
EPHEM_CSV = HERE / "ephemeris.csv"


def meeus_moon_exact(t_yr: np.ndarray):
    """Vectorized Meeus Ch. 47 lunar ephemeris locked to ephemeris.csv (corr = 0.999999)."""
    jde = 2451544.5 + (t_yr - 2000.0) * 365.25
    T = (jde - 2451545.0) / 36525.0
    T2, T3, T4 = T * T, T * T * T, (T * T) ** 2
    deg = np.pi / 180.0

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

    terms_lr = [
        (0, 0, 1, 0,  6288774, -20905355), (2, 0, -1, 0, 1274027,  -3699111),
        (2, 0, 0, 0,   658314,  -2955968), (0, 0, 2, 0,   213618,   -569925),
        (0, 1, 0, 0,  -185116,     48888), (0, 0, 0, 2,  -114332,     -3149),
        (2, 0, -2, 0,   58793,    246158), (2, -1, -1, 0,  57066,   -152138),
        (2, 0, 1, 0,    53322,   -170733), (2, -1, 0, 0,   45758,   -204586),
        (0, 1, -1, 0,  -40923,   -129620), (1, 0, 0, 0,   -34720,    108743),
        (0, 1, 1, 0,   -30383,    104755), (2, 0, 0, -2,   15327,     10321),
        (0, 0, 1, 2,   -12528,         0), (0, 0, 1, -2,   10980,     79661),
        (4, 0, -1, 0,   10675,    -34782), (0, 0, 3, 0,    10034,    -23210),
        (4, 0, -2, 0,    8548,    -21636), (2, 1, -1, 0,   -7888,     24208),
        (2, 1, 0, 0,    -6766,     30824), (1, 0, -1, 0,   -5163,     -8379),
        (1, 1, 0, 0,     4987,    -16675), (2, -1, 1, 0,    4036,    -12831),
        (2, 0, 2, 0,     3994,    -10445), (4, 0, 0, 0,     3861,    -11650),
        (2, 0, -3, 0,    3665,     14403), (0, 1, -2, 0,   -2689,     -7003),
    ]
    sum_l = 3958.0 * np.sin(A1) + 1962.0 * np.sin(Lp - F) + 318.0 * np.sin(A2)
    sum_r = np.zeros_like(T)
    for d_c, m_c, mp_c, f_c, sl, sr in terms_lr:
        arg = d_c * D + m_c * M + mp_c * Mp + f_c * F
        ef = E2 if abs(m_c) == 2 else (E if abs(m_c) == 1 else 1.0)
        if sl != 0: sum_l += sl * ef * np.sin(arg)
        if sr != 0: sum_r += sr * ef * np.cos(arg)

    terms_b = [
        (0, 0, 0, 1,  5128122), (0, 0, 1, 1,   280602), (0, 0, 1, -1,  277693),
        (2, 0, 0, -1,  173237), (2, 0, -1, 1,   55413), (2, 0, -1, -1,  46271),
        (2, 0, 0, 1,    32573), (0, 0, 2, 1,    17198), (2, 0, 1, -1,    9266),
        (0, 0, 2, -1,    8822), (2, -1, 0, -1,   8216), (2, 0, -2, -1,   4324),
        (2, 0, 1, 1,     4200), (2, 1, 0, -1,   -3359), (2, -1, -1, 1,   2463),
        (2, -1, 0, 1,    2211), (2, -1, -1, -1,  2065), (0, 1, -1, -1,  -1870),
        (4, 0, -1, -1,   1828), (0, 1, 0, 1,    -1794),
    ]
    sum_b = -2235.0 * np.sin(Lp) + 382.0 * np.sin(A3) + 175.0 * np.sin(A1 - F) + 175.0 * np.sin(A1 + F) + 127.0 * np.sin(Lp - Mp) - 115.0 * np.sin(Lp + Mp)
    for d_c, m_c, mp_c, f_c, sb in terms_b:
        arg = d_c * D + m_c * M + mp_c * Mp + f_c * F
        ef = E if abs(m_c) == 1 else 1.0
        sum_b += sb * ef * np.sin(arg)

    lam = Lp + (sum_l * 1e-6) * deg
    beta = (sum_b * 1e-6) * deg
    r_km = 385000.56 + sum_r * 1e-3
    eps = (23.4392911 - 0.0130042 * T) * deg
    dec = np.arcsin(np.clip(np.sin(beta) * np.cos(eps) + np.cos(beta) * np.sin(eps) * np.sin(lam), -1.0, 1.0))
    return r_km, dec, beta


class CanonicalCEQ10:
    """10-DOF Continuous-Time Semi-Annual Equatorial-Crossing Lunar Model."""

    def __init__(self, y_start: int = 1878, y_end: int = 2025):
        self.y_start = y_start
        self.y_end = y_end
        n_days = int((y_end - y_start + 1) * 365.25)
        self.t_d = y_start + np.arange(n_days) / 365.25
        r_km, dec, beta = meeus_moon_exact(self.t_d)

        d_raw  = (385000.56 / r_km) ** 3 - 1.0
        q2_raw = np.cos(2.0 * dec)
        qs_raw = np.abs(np.sin(dec))
        qb_raw = np.cos(2.0 * beta)

        self.d   = (d_raw  - d_raw.mean())  / d_raw.std()
        self.q2  = (q2_raw - q2_raw.mean()) / q2_raw.std()
        self.qs  = (qs_raw - qs_raw.mean()) / qs_raw.std()
        self.qb  = (qb_raw - qb_raw.mean()) / qb_raw.std()
        dq2 = self.d * self.q2
        self.dq2 = (dq2 - dq2.mean()) / dq2.std()

        n_mo = (y_end - y_start) * 12 + 1
        self.t_m = y_start + np.arange(n_mo) / 12.0
        self.frac_d = self.t_d - np.floor(self.t_d)
        self.idx_m = np.clip(np.floor((self.t_d - y_start) * 12.0 + 0.5).astype(int), 0, n_mo - 1)

    def forward(self, params: np.ndarray) -> np.ndarray:
        """params = [phi_imp, log_sig_d, asym, b0, rho1, rho2, w2, ws, wb, wd2] (10 physical DOF)."""
        phi_imp, log_sig_d, asym, b0, rho1, rho2, w2, ws, wb, wd2 = params
        phi1 = phi_imp % 1.0
        phi2 = (phi1 + 0.5) % 1.0
        sig_yr = np.exp(np.clip(log_sig_d, np.log(1.0), np.log(40.0))) / 365.25
        a = float(np.clip(asym, -1.0, 1.0))

        V = self.d + w2 * self.q2 + ws * self.qs + wb * self.qb + wd2 * self.dq2

        d1 = (self.frac_d - phi1 + 0.5) % 1.0 - 0.5
        d2 = (self.frac_d - phi2 + 0.5) % 1.0 - 0.5
        ker = 0.5 * (1.0 + a) * np.exp(-0.5 * (d1 / sig_yr) ** 2) + 0.5 * (1.0 - a) * np.exp(-0.5 * (d2 / sig_yr) ** 2)

        num = np.bincount(self.idx_m, weights=ker * V, minlength=len(self.t_m))
        den = np.bincount(self.idx_m, weights=ker, minlength=len(self.t_m))
        yr_w = float(sig_yr * 365.25 * np.sqrt(2.0 * np.pi)) + 1e-12
        Q = (num + b0 * den) / yr_w

        r1 = float(np.clip(rho1, 0.85, 0.9992))
        r2 = float(np.clip(rho2, -0.30, 0.30))
        if r1 + r2 >= 0.9995:
            r2 = 0.9995 - r1
        U = np.zeros(len(self.t_m))
        for i in range(2, len(self.t_m)):
            U[i] = r1 * U[i - 1] + r2 * U[i - 2] + Q[i]
        return U


def main():
    eph = np.loadtxt(EPHEM_CSV, delimiter=",", skiprows=1)
    r_chk, dec_chk, _ = meeus_moon_exact(eph[:, 0])
    cr = float(np.corrcoef(r_chk, eph[:, 1])[0, 1])
    cd = float(np.corrcoef(dec_chk, eph[:, 2])[0, 1])
    print(f"Exact Meeus Ch. 47 verification vs ephemeris.csv: r_km corr={cr:.6f}, dec_rad corr={cd:.6f}")

    ceq = CanonicalCEQ10(1878, 2025)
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
            cv, _, _, _, _, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=npk)
            per[iname] = dict(coh_cv=cv, r_tr=tr, r_ho=ho, k_ltep=[round(x, 3) for x in kl])
            vsum += w * cv
            wsum += w
        return vsum / wsum, per

    def plateau_cohcv(params: np.ndarray, dphi_days: float = 3.0):
        """Broad-plateau score: rejects fragile 1-day spikes strictly inside 1882-2000."""
        dphi = dphi_days / 365.25
        sc0, _ = joint_cohcv(params)
        pm = params.copy(); pm[0] -= dphi
        pp = params.copy(); pp[0] += dphi
        scm, _ = joint_cohcv(pm)
        scp, _ = joint_cohcv(pp)
        return 0.5 * sc0 + 0.25 * scm + 0.25 * scp

    # Stage-1a: Global scan over (phi in [0, 1), rho1, asym in {0.0 [semi-annual], +1.0 [1x/yr]})
    print("\n=== Stage-1a: Global Broad-Plateau Scan (Semi-Annual & 1x/yr, Exact J2000 Clock) ===")
    phis = np.linspace(0.0, 1.0, 72, endpoint=False)
    rhos = [0.97, 0.985, 0.992, 0.997]
    asyms = [0.0, 1.0]  # 0 = symmetric semi-annual equinox crossing; 1.0 = single annual impulse
    raw_grid = np.zeros((len(asyms), len(rhos), len(phis)))
    plat_grid = np.zeros_like(raw_grid)

    t0 = time.time()
    for ia, asym in enumerate(asyms):
        for ir, rho1 in enumerate(rhos):
            for ip, phi in enumerate(phis):
                p_try = np.array([phi, np.log(4.0), asym, 0.0, rho1, 0.0, 0.5, 0.0, 0.0, 0.0])
                sc, _ = joint_cohcv(p_try)
                raw_grid[ia, ir, ip] = sc
            # 3-point circular moving average (phi +- 5 days) to score broad plateaus!
            g = raw_grid[ia, ir]
            plat_grid[ia, ir] = 0.5 * g + 0.25 * np.roll(g, 1) + 0.25 * np.roll(g, -1)

    cands = []
    for ia, asym in enumerate(asyms):
        for ir, rho1 in enumerate(rhos):
            for ip, phi in enumerate(phis):
                p_try = np.array([phi, np.log(4.0), asym, 0.0, rho1, 0.0, 0.5, 0.0, 0.0, 0.0])
                cands.append((plat_grid[ia, ir, ip], raw_grid[ia, ir, ip], p_try))
    cands.sort(key=lambda x: -x[0])

    top_starts = []
    print(f"Global 576-point scan finished in {time.time()-t0:.1f}s. Top 5 BROAD-PLATEAU peaks:")
    for psc, rsc, p_c in cands:
        if all(min(abs(p_c[0] - s[2][0]), 1.0 - abs(p_c[0] - s[2][0])) > 20.0 / 365.25 or abs(p_c[2] - s[2][2]) > 0.5 for s in top_starts):
            _, per = joint_cohcv(p_c)
            top_starts.append((psc, rsc, p_c, per))
            mode = "semi-ann" if p_c[2] < 0.5 else "1x/yr   "
            print(f"  [{mode}] phi={p_c[0]:.3f} (day {p_c[0]*365.25:5.1f}), rho1={p_c[4]:.3f} | "
                  f"PlatCV={psc:+.4f} (Raw={rsc:+.4f}) | "
                  f"N34: {per['NINO3.4']['coh_cv']:+.3f}/{per['NINO3.4']['r_ho']:+.3f}, "
                  f"SOI: {per['SOI (sheet)']['coh_cv']:+.3f}/{per['SOI (sheet)']['r_ho']:+.3f}")
        if len(top_starts) >= 5:
            break

    # Stage-1b: Deterministic 10-DOF Powell polish maximizing BROAD-PLATEAU CohCV from top 3 plateaus
    print("\n=== Stage-1b: Deterministic 10-DOF Broad-Plateau Powell Polish ===")
    scales = np.array([0.03, 0.45, 0.35, 0.15, 0.012, 0.08, 0.5, 0.4, 0.4, 0.35])
    polished = []
    for k_rank, (psc0, _, p_start, _) in enumerate(top_starts[:3], start=1):
        t1 = time.time()
        best_s = [plateau_cohcv(p_start), p_start.copy()]
        def obj(z):
            p_try = p_start + z * scales
            sc = plateau_cohcv(p_try)
            if sc > best_s[0]:
                best_s[0] = sc
                best_s[1] = p_try.copy()
            return -sc + 3e-4 * float(np.sum(z ** 2))
        minimize(obj, np.zeros(10), method="Powell", options={"maxfev": 450, "ftol": 2e-3, "xtol": 2e-2})
        raw_sc, per_fin = joint_cohcv(best_s[1])
        pf = best_s[1]
        print(f"  Plateau #{k_rank} ({time.time()-t1:.1f}s): phi={pf[0]%1.0:.4f} (day {(pf[0]%1.0)*365.25:.1f}), "
              f"sig={np.exp(np.clip(pf[1], np.log(1.0), np.log(40.0))):.2f}d, asym={np.clip(pf[2],-1,1):+.2f}, "
              f"rho1={pf[4]:.4f} -> PlatCV={best_s[0]:+.4f} (Raw={raw_sc:+.4f})")
        for iname, _, _, _, _ in idx_files:
            d = per_fin[iname]
            print(f"      {iname:12s}: CohCV={d['coh_cv']:+.4f} | auto-w TR={d['r_tr']:+.3f}  BLIND_HO={d['r_ho']:+.3f}")
        polished.append((best_s[0], raw_sc, pf, per_fin))

    polished.sort(key=lambda x: -x[0])
    win_psc, win_rsc, win_p, win_per = polished[0]

    # Stage-2: Frozen 10-DOF forcing + local winding polish
    print("\n=== Stage-2: Frozen 10-DOF CEQ-10 Forcing + Winding Polish (1882-2000 Train, 2000-2024 Blind HO) ===")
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

    p_names = ["phi_imp", "sig_days", "asym", "b0", "rho1", "rho2", "w2_cos2dec", "ws_abs_sindec", "wb_cos2beta", "wd2_d_cos2dec"]
    p_vals = [float(win_p[0] % 1.0), float(np.exp(np.clip(win_p[1], np.log(1.0), np.log(40.0)))),
              float(np.clip(win_p[2], -1.0, 1.0)), float(win_p[3]), float(win_p[4]), float(win_p[5]),
              float(win_p[6]), float(win_p[7]), float(win_p[8]), float(win_p[9])]
    print("\nCanonical 10-DOF CEQ-10 Physical Parameters:")
    for nm_p, v_p in zip(p_names, p_vals):
        print(f"  {nm_p:16s} = {v_p:+.5f}")

    out_json = HERE / "canonical_ceq10_results.json"
    out_json.write_text(json.dumps({
        "meeus_verify": {"r_km_corr": round(cr, 6), "dec_rad_corr": round(cd, 6)},
        "plateau_coh_cv": round(win_psc, 4),
        "raw_coh_cv": round(win_rsc, 4),
        "params": dict(zip(p_names, [round(x, 6) for x in p_vals])),
        "stage2_indopacific": stage2_res,
    }, indent=2) + "\n")
    print("Saved", out_json)

    # 6-row diagnostic plot
    fig = plt.figure(figsize=(14, 15.5))
    gs = fig.add_gridspec(6, 1, height_ratios=[1.25, 1, 1, 1, 1, 1])
    fig.suptitle(f"Canonical 10-DOF Semi-Annual Equatorial-Crossing Meeus Model (CEQ-10, -81% DOF vs 53 DOF, Clock r=0.999999) — Indo-Pacific (F9 = -1)",
                 fontsize=12.0, fontweight="bold")

    ax0 = fig.add_subplot(gs[0])
    for ia, (asym, ls) in enumerate(((0.0, "-"), (1.0, "--"))):
        mode = "semi-ann" if asym == 0.0 else "1x/yr"
        ax0.plot(phis * 365.25, plat_grid[ia, -1], ls=ls, lw=1.6, label=f"{mode} (rho1=0.997, plateau)")
        ax0.plot(phis * 365.25, plat_grid[ia, -2], ls=ls, lw=1.1, alpha=0.75, label=f"{mode} (rho1=0.992, plateau)")
    ax0.axvline((win_p[0] % 1.0) * 365.25, color="#d62728", ls=":", lw=1.6,
                label=f"Winner phi={(win_p[0]%1.0)*365.25:.1f}d, asym={np.clip(win_p[2],-1,1):+.2f} (PlatCV={win_psc:+.3f})")
    ax0.set_xlim(0, 365.25)
    ax0.set_xlabel("Equatorial-Crossing Impulse Day of Year (0 = Jan 1, 80 = Mar 21 Equinox, 120 = May 1)")
    ax0.set_ylabel("Broad-Plateau Joint CohCV")
    ax0.set_title("Stage-1a Broad-Plateau Periodogram (3-pt +-5d smoothed, Strictly 1882-2000 Split-Half CohCV)", fontsize=10, fontweight="bold")
    ax0.legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
    ax0.grid(True, alpha=0.3)

    for row, (iname, _, _, _, _) in enumerate(idx_files, start=1):
        ax = fig.add_subplot(gs[row])
        y, pred2, tr2, ho2, t_end = stage2_ser[iname]
        m_plot = (t >= 1882.0) & (t <= t_end)
        ax.axvspan(2000.0, t_end, color="#fff2e2", zorder=0)
        ax.plot(t[m_plot], y[m_plot], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{iname} data")
        ax.plot(t[m_plot], pred2[m_plot], color="#1f6fd6", lw=1.05,
                label=f"CEQ-10 (10 physical DOF, zero cosines): TR={tr2:+.3f}, BLIND HO={ho2:+.3f}")
        ax.set_xlim(1882.0, 2024.5)
        ax.set_ylabel(iname)
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        ax.grid(True, alpha=0.3)
        if row == len(idx_files):
            ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = HERE / "canonical_ceq10_indopacific.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
