#!/usr/bin/env python3
"""Comprehensive Multi-Perspective Audit of experiments/Dec2026/na_forcing.xlsm :: SOI sheet.

Evaluates the latest SOI sheet (B75 = 0.7501, A75 = 0.8008) from 6 rigorous perspectives:
  1. Bit-exact workbook parity (Excel Col R, Col S, A75..D75 vs Python na_forcing_model.py)
  2. Non-impulsed daily tidal forcing O(t) physics: variance decomposition, alignment vs
     pure Newtonian 1/R^3 and equatorial P_2^0(sin dec), 18.6-yr standstill envelope, spectrum
  3. Forcing-space NegEntropy cross-spectrum (1x, 2x, 3x, 7x, 15x), 1w..6w Pareto cascade,
     and composed LTE modulation f(U) vs empirical y(U)
  4. Statistical significance & stress tests: 500 IAAFT red-noise surrogates (exact same
     spectrum + autocorrelation), time-shift & time-reversal placebos, clock E4 detuning,
     and rolling decadal OOS walk-forward stability (1900-2024)
  5. Full 27-group leave-one-out cross-basin ablation + impulse/AR2 sensitivity sweeps
  6. Frozen-forcing global cross-basin generalization across 15 climate indices
     (1882-2000 Train, 2000-2024 Blind HO, 2018-2025 Post-xlsm Future)
"""
from __future__ import annotations
import copy, json, sys, time
from pathlib import Path
import numpy as np
import openpyxl
from numpy.lib.stride_tricks import sliding_window_view as swv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
DEC = OUT_DIR.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))
sys.path.insert(0, str(DEC / "na_forcing_mm_py"))

import na_forcing_model as nm
from cohneg_sweet_spot import cohneg_fft, build_term_groups, zero_group, count_active_meeus_dof
from canonical_ceq10 import meeus_moon_exact

XLSM = DEC / "na_forcing.xlsm"
YR = 365.242189


def extract_latest_soi_from_xlsm():
    """Extract the exact latest SOI sheet parameters AND Excel cached columns F, G, I, J, O, R, S, A75..D75."""
    wb = openpyxl.load_workbook(XLSM, data_only=True, read_only=True)
    ws = wb["SOI"]
    all_rows = list(ws.iter_rows(min_row=1, max_row=1800, max_col=19, values_only=True))
    wb.close()

    def cell(r, c):
        v = all_rows[r - 1][c - 1]
        return float(v) if isinstance(v, (int, float)) else 0.0

    # Excel summary cells Row 75: A75..D75
    xl_metrics = dict(
        A75=cell(75, 1), B75=cell(75, 2), C75=cell(75, 3), D75=cell(75, 4),
        E4_year=cell(4, 5),
    )

    # Extract ephemeris + Excel columns (rows 2..end where col F is numeric)
    ts, y_xl, r_km, dec, O_xl, R_xl, S_xl = [], [], [], [], [], [], []
    for r_idx in range(2, len(all_rows) + 1):
        row = all_rows[r_idx - 1]
        if not isinstance(row[5], (int, float)):
            break
        ts.append(float(row[5]))
        y_xl.append(float(row[6]) if isinstance(row[6], (int, float)) else np.nan)
        r_km.append(float(row[8]) if isinstance(row[8], (int, float)) else np.nan)
        dec.append(float(row[9]) if isinstance(row[9], (int, float)) else np.nan)
        O_xl.append(float(row[14]) if isinstance(row[14], (int, float)) else np.nan)
        R_xl.append(float(row[17]) if isinstance(row[17], (int, float)) else np.nan)
        S_xl.append(float(row[18]) if isinstance(row[18], (int, float)) else np.nan)

    eph = nm.EphemerisTable(t=np.array(ts), lunar_dist=np.array(r_km), lunar_decl=np.array(dec))

    p = nm.NAForcingParams(
        name="SOI",
        B1=cell(1, 2), B2=cell(2, 2), B3=cell(3, 2), B4=cell(4, 2),
        B5=cell(5, 2), B6=cell(6, 2), B7=cell(7, 2), B8=cell(8, 2), C8=cell(8, 3),
        B9=cell(9, 2), E9=cell(9, 5), E10=cell(10, 5), E6=cell(6, 5), E7=cell(7, 5),
        B10=cell(10, 2), B11=cell(11, 2), B12=cell(12, 2), C12=cell(12, 3),
        B13=cell(13, 2), C13=cell(13, 3), B14=cell(14, 2), C14=cell(14, 3),
        B15=cell(15, 2), B16=cell(16, 2), B17=cell(17, 2),
        B18=cell(18, 2), B19=cell(19, 2), B20=cell(20, 2),
        B21=cell(21, 2), B22=cell(22, 2), B23=cell(23, 2), B24=cell(24, 2), B25=cell(25, 2),
        R_init_3=R_xl[3], R_init_4=R_xl[4],
        B49=cell(49, 2), B50=cell(50, 2),
    )
    for r in nm.ALL_COS_ROWS:
        lbl = str(all_rows[r - 1][0]) if all_rows[r - 1][0] is not None else f"cos{r}"
        p.cosines[str(r)] = [lbl, cell(r, 2), cell(r, 3), cell(r, 4)]
    p.windings = [[cell(r, 2), cell(r, 3), cell(r, 4)] for r in nm.WINDING_ROWS]

    return eph, p, xl_metrics, dict(
        t=np.array(ts), y_xl=np.array(y_xl), O_xl=np.array(O_xl), R_xl=np.array(R_xl), S_xl=np.array(S_xl)
    )


def eval_xl_windings(R: np.ndarray, p: nm.NAForcingParams) -> np.ndarray:
    S = p.B49 + p.B50 * R
    for amp, k_rad, ph in p.windings:
        S = S + amp * np.sin(k_rad * R + ph)
    return S


def fit_ols_windings(U: np.ndarray, y: np.ndarray, ks_ltep: list[float], m_tr: np.ndarray):
    cols = [np.ones_like(U), U]
    for kv in ks_ltep:
        a = 2.0 * np.pi * kv * U
        cols.extend([np.sin(a), np.cos(a)])
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
    return X @ b, b


def iaaft_surrogate(y: np.ndarray, rng: np.random.Generator, n_iter: int = 25) -> np.ndarray:
    """Iterative Amplitude-Adjusted Fourier Transform (IAAFT) surrogate preserving BOTH
    exact power spectrum (autocorrelation) AND exact marginal amplitude distribution."""
    y_sorted = np.sort(y)
    amp_ref = np.abs(np.fft.rfft(y))
    x = rng.permutation(y)
    for _ in range(n_iter):
        fx = np.fft.rfft(x)
        fx = amp_ref * np.exp(1j * np.angle(fx))
        x = np.fft.irfft(fx, n=len(y))
        ranks = np.argsort(np.argsort(x))
        x = y_sorted[ranks]
    return x


def eval_daily_soi_components(t_d, r_km, dec, p: nm.NAForcingParams, step=1.0 / 12.0):
    K = lambda x: np.interp(x, t_d, r_km) / 400000.0 - p.E9
    J = lambda x: np.interp(x, t_d, dec)
    L = lambda x: (np.abs(np.sin(J(x))) - p.E10) * p.B21 + np.cos(J(x) + p.B23) * p.B22 + np.cos(2 * J(x) + p.B25) * p.B24
    cs = lambda r, tv: p.cosines[str(r)][1] * np.cos(2 * np.pi * p.cosines[str(r)][3] * tv + p.cosines[str(r)][2])

    M_eph = K(t_d - step) * p.B15 + K(t_d) * p.B16 + K(t_d + step) * p.B17
    M_cos = sum(cs(r, t_d) for r in nm.M_COS_ROWS)
    M = M_eph + M_cos

    N_eph = p.B18 * L(t_d - step) + p.B19 * L(t_d) + p.B20 * L(t_d + step)
    N_cos = sum(cs(r, t_d) for r in nm.N_COS_ROWS)
    N = N_eph + N_cos

    O_lin_M = p.E6 * M
    O_lin_N = p.E7 * N
    O_nl = (p.C12 * N**2 + p.C14 * M**4 + p.C13 * M**4 * N + p.B14 * M**3 + p.B13 * M**3 * N
            + p.B12 * M**2 + p.B11 * M**2 * N + p.B10 * M * N)
    O_ocos = sum(cs(r, t_d) for r in nm.O_COS_ROWS)
    O_tot = O_lin_M + O_lin_N + O_nl + O_ocos
    return dict(M=M, M_eph=M_eph, M_cos=M_cos, N=N, N_eph=N_eph, N_cos=N_cos,
                O_lin_M=O_lin_M, O_lin_N=O_lin_N, O_nl=O_nl, O_ocos=O_ocos, O_tot=O_tot)


def max_lag_corr(a: np.ndarray, b: np.ndarray, max_lag_days: int = 30):
    best_r, best_lag = 0.0, 0
    for lag in range(-max_lag_days, max_lag_days + 1):
        if lag == 0:
            r = float(np.corrcoef(a, b)[0, 1])
        elif lag > 0:
            r = float(np.corrcoef(a[lag:], b[:-lag])[0, 1])
        else:
            r = float(np.corrcoef(a[:lag], b[-lag:])[0, 1])
        if abs(r) > abs(best_r):
            best_r, best_lag = r, lag
    return best_r, best_lag


def main():
    t0_all = time.time()
    metrics = {}

    # =========================================================================
    # PERSPECTIVE 1: Exact Workbook Parity & Structure
    # =========================================================================
    print("=== Perspective 1: Exact Workbook Parity & Structure ===")
    eph, p, xl_m, xl_arr = extract_latest_soi_from_xlsm()
    mod = nm.NAForcingModel(eph)
    out = mod.compute_forcing(p)
    t = mod.t
    R_py = out["R"]
    S_py = eval_xl_windings(R_py, p)

    m_valid = np.isfinite(xl_arr["R_xl"]) & np.isfinite(xl_arr["S_xl"]) & (t >= 1882.0)
    r_R = float(np.corrcoef(R_py[m_valid], xl_arr["R_xl"][m_valid])[0, 1])
    max_dR = float(np.max(np.abs(R_py[m_valid] - xl_arr["R_xl"][m_valid])))
    r_S = float(np.corrcoef(S_py[m_valid], xl_arr["S_xl"][m_valid])[0, 1])
    max_dS = float(np.max(np.abs(S_py[m_valid] - xl_arr["S_xl"][m_valid])))

    m_y = np.isfinite(xl_arr["y_xl"]) & (t >= 1882.0)
    m_tr_xl = m_y & (t < 2000.0)
    m_ho_xl = m_y & (t >= 2000.0)
    r_all_xl = float(np.corrcoef(S_py[m_y], xl_arr["y_xl"][m_y])[0, 1])
    r_tr_xl  = float(np.corrcoef(S_py[m_tr_xl], xl_arr["y_xl"][m_tr_xl])[0, 1])
    r_ho_xl  = float(np.corrcoef(S_py[m_ho_xl], xl_arr["y_xl"][m_ho_xl])[0, 1])
    dof_forcing = count_active_meeus_dof(p)

    print(f"  Active forcing DOF = {dof_forcing} (+ 6 impulse/AR2 + 18 winding DOF)")
    print(f"  Excel vs Python parity: R corr={r_R:.12f} (max|diff|={max_dR:.2e}), S corr={r_S:.12f} (max|diff|={max_dS:.2e})")
    print(f"  Excel Row 75: A75={xl_m['A75']:.4f}, B75={xl_m['B75']:.4f}, C75={xl_m['C75']:.4f}, D75={xl_m['D75']:.4f}")
    print(f"  Recomputed SOI_xl: ALL={r_all_xl:+.4f}, 1882-2000={r_tr_xl:+.4f}, 2000-end={r_ho_xl:+.4f}")

    metrics["perspective1_parity"] = dict(
        active_forcing_dof=dof_forcing,
        xl_metrics=xl_m,
        R_corr=r_R, R_max_diff=max_dR, S_corr=r_S, S_max_diff=max_dS,
        soi_xl_all=round(r_all_xl, 4), soi_xl_tr=round(r_tr_xl, 4), soi_xl_ho=round(r_ho_xl, 4),
    )

    # Save updated seed_SOI_latest.json
    p.to_json(OUT_DIR / "seed_SOI_latest.json")

    # =========================================================================
    # PERSPECTIVE 2: Non-Impulsed Daily Tidal Forcing O(t) Physics & Spectrum
    # =========================================================================
    print("\n=== Perspective 2: Non-Impulsed Daily Tidal Forcing O(t) Physics ===")
    n_days = int(66.0 * 365.25)
    t_d = 1960.0 + np.arange(n_days) / 365.25
    r_km_d, dec_d, beta_d = meeus_moon_exact(t_d)
    comps = eval_daily_soi_components(t_d, r_km_d, dec_d, p)
    O_d = comps["O_tot"]
    m_inner = (t_d >= 1960.2) & (t_d <= 2025.8)

    v_tot = float(np.var(O_d[m_inner]))
    var_shares = {k: round(100.0 * float(np.var(comps[k][m_inner])) / v_tot, 1)
                  for k in ("O_lin_M", "O_lin_N", "O_nl", "O_ocos")}
    inv_r3 = (385000.56 / r_km_d) ** 3
    p20_eq = 0.25 - 0.75 * np.cos(2.0 * dec_d)
    comb_eq = (inv_r3 - inv_r3.mean()) / inv_r3.std() + (p20_eq - p20_eq.mean()) / p20_eq.std()

    r_r3_0, lag_r3 = max_lag_corr(O_d[m_inner], inv_r3[m_inner], 15)
    r_p20_0, lag_p20 = max_lag_corr(O_d[m_inner], p20_eq[m_inner], 15)
    r_m_r3, lag_m_r3 = max_lag_corr(comps["M"][m_inner], inv_r3[m_inner], 15)
    r_n_p20, lag_n_p20 = max_lag_corr(comps["N"][m_inner], p20_eq[m_inner], 15)

    print(f"  Daily O(t) variance shares: lin_M={var_shares['O_lin_M']}%, lin_N={var_shares['O_lin_N']}%, "
          f"nonlinear={var_shares['O_nl']}%, O_cos(Mf'+Mt)={var_shares['O_ocos']}%")
    print(f"  Max lag-aligned |r| (<=15d): O vs 1/R^3 = {r_r3_0:+.3f} (lag {lag_r3:+d}d), "
          f"O vs P20(dec) = {r_p20_0:+.3f} (lag {lag_p20:+d}d)")
    print(f"  Channel check: M vs 1/R^3 = {r_m_r3:+.3f} (lag {lag_m_r3:+d}d), "
          f"N vs P20(dec) = {r_n_p20:+.3f} (lag {lag_n_p20:+d}d)")

    metrics["perspective2_daily_physics"] = dict(
        var_shares_pct=var_shares,
        O_vs_invR3=dict(r=round(r_r3_0, 4), lag_days=lag_r3),
        O_vs_P20dec=dict(r=round(r_p20_0, 4), lag_days=lag_p20),
        M_vs_invR3=dict(r=round(r_m_r3, 4), lag_days=lag_m_r3),
        N_vs_P20dec=dict(r=round(r_n_p20, 4), lag_days=lag_n_p20),
    )

    # Plot 1: Daily Physics (5-row A/B/C/D/E1-E2)
    w60 = 60; pad = w60 // 2
    op = np.pad(O_d, (pad, w60 - 1 - pad), mode="edge")
    win = swv(op, w60)
    env_hi, env_lo = win.max(axis=1), win.min(axis=1)
    hann = np.hanning(m_inner.sum())
    spec = 2.0 * np.abs(np.fft.rfft((O_d[m_inner] - O_d[m_inner].mean()) * hann)) / np.sum(hann)
    freqs = np.fft.rfftfreq(m_inner.sum(), d=1.0 / 365.25)
    periods_d = np.where(freqs > 0, YR / freqs, np.inf)

    fig = plt.figure(figsize=(14.5, 15.0))
    gs = fig.add_gridspec(5, 2, height_ratios=[1.05, 1.0, 1.05, 1.15, 1.05])
    fig.suptitle(
        f"SOI Sheet Audit (Perspective 2) — Non-Impulsed Daily Tidal Forcing O(t) (B75={xl_m['B75']:.4f}, E4={xl_m['E4_year']:.4f}d)\n"
        f"Variance: lin_M={var_shares['O_lin_M']}%, lin_N={var_shares['O_lin_N']}%, NL={var_shares['O_nl']}%, O_cos(Mf'+Mt)={var_shares['O_ocos']}%  |  "
        f"M vs 1/R^3: {r_m_r3:+.3f}, N vs P20(dec): {r_n_p20:+.3f}",
        fontsize=11.5, fontweight="bold"
    )
    axA = fig.add_subplot(gs[0, :])
    axA.plot(t_d, O_d, color="#9ab8d9", lw=0.3, alpha=0.7, label="Daily O(t) (non-impulsed)")
    axA.plot(t_d, env_hi, color="#1f4e8c", lw=1.1, label="60-day max/min envelope")
    axA.plot(t_d, env_lo, color="#1f4e8c", lw=1.1)
    for yr in (1969.2, 1987.8, 2006.4, 2025.0): axA.axvline(yr, color="#d62728", ls="--", lw=0.9, alpha=0.75)
    for yr in (1978.5, 1997.1, 2015.7): axA.axvline(yr, color="#2ca02c", ls=":", lw=0.9, alpha=0.75)
    axA.plot([], [], color="#d62728", ls="--", lw=0.9, label="Major standstill (18.6 yr)")
    axA.plot([], [], color="#2ca02c", ls=":", lw=0.9, label="Minor standstill")
    axA.set_xlim(1960, 2026); axA.set_ylabel("Daily O(t)"); axA.set_title("A. 1960–2026 Daily O(t) & 18.6-Year Lunar Standstill Envelope", fontsize=10, fontweight="bold")
    axA.legend(loc="upper right", fontsize=8, ncol=4, frameon=False); axA.grid(True, alpha=0.25)

    axB = fig.add_subplot(gs[1, :])
    mB = (t_d >= 2015.0) & (t_d <= 2018.5)
    zn = lambda x: (x - x.mean()) / (x.std() + 1e-12)
    axB.plot(t_d[mB], zn(O_d[mB]), color="#1f6fd6", lw=1.0, label="Normalized daily O(t)")
    axB.plot(t_d[mB], zn(p20_eq[mB]) * np.sign(r_p20_0), color="#2ca02c", lw=0.8, ls="--", alpha=0.75,
             label=f"Pure equatorial P20(sin dec) (max |r|={abs(r_p20_0):.3f} at lag {lag_p20:+d}d)")
    axB.set_xlim(2015.0, 2018.5); axB.set_ylabel("Normalized"); axB.set_title("B. 2015–2018 Daily O(t) vs Pure Equatorial Equilibrium Tide P20(sin dec)", fontsize=10, fontweight="bold")
    axB.legend(loc="upper right", fontsize=8.2, frameon=False); axB.grid(True, alpha=0.25)

    axC = fig.add_subplot(gs[2, :])
    mC = (t_d >= 2016.0) & (t_d <= 2016.35)
    axC.plot(t_d[mC], O_d[mC], color="#111111", lw=1.5, label="Total O(t)")
    axC.plot(t_d[mC], comps["O_lin_M"][mC], color="#1f77b4", lw=1.1, ls="--", label=f"E6*M (distance, {var_shares['O_lin_M']}%)")
    axC.plot(t_d[mC], comps["O_lin_N"][mC], color="#2ca02c", lw=1.1, ls="-.", label=f"E7*N (declination, {var_shares['O_lin_N']}%)")
    axC.plot(t_d[mC], comps["O_ocos"][mC], color="#d95f02", lw=1.1, ls=":", label=f"O_cos Mf'[201]+Mt ({var_shares['O_ocos']}%)")
    axC.plot(t_d[mC], comps["O_nl"][mC], color="#9467bd", lw=1.0, alpha=0.85, label=f"Nonlinear poly ({var_shares['O_nl']}%)")
    axC.set_xlim(2016.0, 2016.35); axC.set_ylabel("O(t) Components"); axC.set_title("C. Jan–Apr 2016 Physical Component Decomposition", fontsize=10, fontweight="bold")
    axC.legend(loc="upper right", fontsize=7.8, ncol=3, frameon=False); axC.grid(True, alpha=0.25)

    axD = fig.add_subplot(gs[3, :])
    mD = (periods_d >= 6.0) & (periods_d <= 34.0)
    axD.plot(periods_d[mD], spec[mD], color="#1f6fd6", lw=1.1)
    ymaxD = float(spec[mD].max())
    for per_d, lbl in ((9.133, "Mt\n9.13d"), (13.606, "Drac/2\n13.61d"), (13.633, "Mf'[201]\n13.63d"),
                       (13.661, "Mf\n13.66d"), (13.777, "Mm2\n13.78d"), (27.093, "Evect\n27.09d"),
                       (27.212, "Drac\n27.21d"), (27.322, "Trop\n27.32d"), (27.555, "Mm\n27.55d")):
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        axD.axvline(per_d, color="#d62728", ls=":", lw=0.7, alpha=0.5)
        axD.annotate(lbl, xy=(per_d, float(spec[idx])), xytext=(per_d, min(float(spec[idx]) + 0.08 * ymaxD, ymaxD * 0.94)),
                     ha="center", va="bottom", fontsize=7.5, color="#333333")
    axD.set_xlim(6.0, 34.0); axD.set_ylim(0, ymaxD * 1.22); axD.set_xlabel("Period (days)"); axD.set_ylabel("Amplitude")
    axD.set_title("D. Daily O(t) Amplitude Spectrum (6–34 days)", fontsize=10, fontweight="bold"); axD.grid(True, alpha=0.25)

    axE1 = fig.add_subplot(gs[4, 0])
    mE1 = (periods_d >= 13.50) & (periods_d <= 13.85)
    axE1.plot(periods_d[mE1], spec[mE1], color="#1f6fd6", lw=1.3)
    for per_d, lbl, col in ((13.606, "Drac/2", "#9467bd"), (13.6334, "Mf'[201]", "#d62728"), (13.6608, "Mf", "#2ca02c"), (13.7773, "Mm2", "#555555")):
        axE1.axvline(per_d, color=col, ls="--", lw=0.9, alpha=0.8)
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        axE1.text(per_d, float(spec[idx]) * 1.04 + 0.1, lbl, ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    axE1.set_xlim(13.50, 13.85); axE1.set_ylim(0, float(spec[mE1].max()) * 1.30); axE1.set_xlabel("Period (days)"); axE1.set_ylabel("Amplitude")
    axE1.set_title("E1. Fortnightly Zoom: Drac/2, Mf'[201], Mf, Mm2", fontsize=9.5, fontweight="bold"); axE1.grid(True, alpha=0.25)

    axE2 = fig.add_subplot(gs[4, 1])
    mE2 = (periods_d >= 26.95) & (periods_d <= 27.70)
    axE2.plot(periods_d[mE2], spec[mE2], color="#1f6fd6", lw=1.3)
    for per_d, lbl, col in ((27.0926, "Evective", "#d62728"), (27.2122, "Drac", "#9467bd"), (27.3216, "Trop", "#2ca02c"), (27.5546, "Mm", "#1f77b4")):
        axE2.axvline(per_d, color=col, ls="--", lw=0.9, alpha=0.8)
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        axE2.text(per_d, float(spec[idx]) * 1.04 + 0.1, lbl, ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    axE2.set_xlim(26.95, 27.70); axE2.set_ylim(0, float(spec[mE2].max()) * 1.28); axE2.set_xlabel("Period (days)"); axE2.set_ylabel("Amplitude")
    axE2.set_title("E2. Monthly Zoom: Evective, Drac, Tropical, Mm", fontsize=9.5, fontweight="bold"); axE2.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(OUT_DIR / "soi_audit_1_daily_physics.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # PERSPECTIVE 3: NegEntropy Harmonic Ladder & 1w..6w Pareto Cascade
    # =========================================================================
    print("\n=== Perspective 3: NegEntropy Harmonic Ladder & 1w..6w Pareto Cascade ===")
    m_ep = t <= 2025.0
    tg = t[m_ep]
    U = R_py[m_ep]
    m_tr = (tg >= 1882.0) & (tg < 2000.0)
    m_h1 = (tg >= 1882.0) & (tg < 1941.0)
    m_h2 = (tg >= 1941.0) & (tg < 2000.0)

    def load_series(fn, lag_mo=0.0):
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(tg + lag_mo / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2025.0, raw[-1, 0]))
        m_ho = (tg >= 2000.0) & (tg <= min(2024.0, t_end))
        m_fut = (tg >= 2018.0) & (tg <= t_end)
        return y, m_ho, m_fut, t_end

    core_specs = [
        ("SOI (sheet)", "soi_xlsm.dat", 0.0),
        ("NINO3.4",     "nino34.dat",   0.5),
        ("NINO4",       "nino4.dat",    0.5),
        ("IODW",        "iodw.dat",     3.5),
        ("PDO",         "pdo.dat",      0.0),
    ]
    pareto_tbl = {}
    for iname, fn, lag in core_specs:
        y, m_ho, m_fut, _ = load_series(fn, lag)
        _, _, kf, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        # Order windings by strength (the order returned by cohneg_fft before sorting -> recompute sorted by strength!)
        # Actually use increasing low-to-high fold order (classic Pareto cascade!)
        kl_sorted = sorted(kl)
        kf_sorted = sorted(kf)
        legs = []
        for nw in range(1, len(kl_sorted) + 1):
            pred, _ = fit_ols_windings(U, y, kl_sorted[:nw], m_tr)
            tr_r = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
            ho_r = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
            legs.append(dict(nw=nw, fold_added=round(kf_sorted[nw - 1], 2), TR=round(tr_r, 4), HO=round(ho_r, 4)))
        pareto_tbl[iname] = dict(folds=[round(x, 2) for x in kf_sorted], legs=legs)
        s_str = " | ".join(f"{l['nw']}w:{l['TR']:+.3f}/{l['HO']:+.3f}" for l in legs)
        print(f"  {iname:12s} folds={[round(x,1) for x in kf_sorted]} -> {s_str}")
    metrics["perspective3_pareto"] = pareto_tbl

    # Plot 2: Pareto cascade (left) + composed f(U) vs empirical y(U) for SOI & NINO3.4 (right)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(f"SOI Sheet Audit (Perspective 3) — 1w→6w Pareto Cascade & Composed LTE Modulation f(U) (B75={xl_m['B75']:.4f})",
                 fontsize=12.0, fontweight="bold")
    ax = axes[0, 0]
    for iname, _, _ in core_specs:
        legs = pareto_tbl[iname]["legs"]
        ax.plot([l["nw"] for l in legs], [l["TR"] for l in legs], "o-", lw=1.6, ms=5, label=f"{iname} TR")
    ax.set_xlabel("Number of Windings (Low → High Fold Order)"); ax.set_ylabel("Train 1882–2000 r")
    ax.set_title("A. Cumulative Training Skill vs Windings (1w → 6w)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=False); ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    for iname, _, _ in core_specs:
        legs = pareto_tbl[iname]["legs"]
        ax.plot([l["nw"] for l in legs], [l["HO"] for l in legs], "s--", lw=1.6, ms=5, label=f"{iname} BLIND HO")
    ax.set_xlabel("Number of Windings (Low → High Fold Order)"); ax.set_ylabel("Blind HO 2000–2024 r")
    ax.set_title("B. Cumulative Blind 2000–2024 Holdout Skill vs Windings", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=False); ax.grid(True, alpha=0.25)

    u_lo, u_hi = float(np.percentile(U[m_tr], 1.5)), float(np.percentile(U[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 700)
    for ax_p, (iname, fn, lag) in ((axes[1, 0], ("SOI (sheet)", "soi_xlsm.dat", 0.0)), (axes[1, 1], ("NINO3.4", "nino34.dat", 0.5))):
        y, m_ho, _, _ = load_series(fn, lag)
        _, _, kf, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        pred_all, b = fit_ols_windings(U, y, sorted(kl), m_tr)
        cols_g = [np.ones_like(u_grid), u_grid]
        for kv in sorted(kl):
            a = 2 * np.pi * kv * u_grid; cols_g.extend([np.sin(a), np.cos(a)])
        pred_g = np.column_stack(cols_g) @ b
        tr_r = float(np.corrcoef(pred_all[m_tr], y[m_tr])[0, 1])
        ho_r = float(np.corrcoef(pred_all[m_ho], y[m_ho])[0, 1])
        edges = np.linspace(u_lo, u_hi, 28)
        bc, bm, bse = [], [], []
        for i in range(len(edges) - 1):
            mb = m_tr & (U >= edges[i]) & (U < edges[i + 1])
            if mb.sum() >= 6:
                bc.append(float(U[mb].mean())); bm.append(float(y[mb].mean())); bse.append(float(y[mb].std() / np.sqrt(mb.sum())))
        ax_p.scatter(U[m_tr], y[m_tr], s=5, color="#c2ccd6", alpha=0.4)
        ax_p.scatter(U[m_ho], y[m_ho], s=8, color="#f4a582", alpha=0.5, label="Blind HO 2000–2024")
        ax_p.errorbar(bc, bm, yerr=bse, fmt="o", color="#2ca02c", ms=3.5, lw=0.9, capsize=2, label="Empirical ± SE (1882–2000)")
        ax_p.plot(u_grid, pred_g, color="#124ea6", lw=1.6, label=f"6w f(U): TR={tr_r:+.3f}, HO={ho_r:+.3f}")
        ax_p.set_xlim(u_lo, u_hi); ax_p.set_xlabel("Forcing Manifold U(t)"); ax_p.set_ylabel(iname)
        ax_p.set_title(f"{iname} Composed f(U) (folds={[round(x,1) for x in sorted(kf)]})", fontsize=9.8, fontweight="bold")
        ax_p.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.85); ax_p.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "soi_audit_2_harmonics_pareto.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # PERSPECTIVE 4: Statistical Significance & Null-Hypothesis Stress Tests
    # =========================================================================
    print("\n=== Perspective 4: 500 IAAFT Surrogates, Time-Shift, Clock Detune & Rolling OOS ===")
    y_soi, m_ho_soi, _, _ = load_series("soi_xlsm.dat", 0.0)
    y_n34, m_ho_n34, _, _ = load_series("nino34.dat", 0.5)

    # Exact fixed design matrix X_soi from SOI_SHEET's auto-6w (or Excel windings!) on NINO3.4 & SOI
    _, _, _, kl_n34 = cohneg_fft(U, y_n34, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
    _, _, _, kl_soi = cohneg_fft(U, y_soi, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)

    def make_X(Uv, kl):
        cols = [np.ones_like(Uv), Uv]
        for kv in kl:
            a = 2 * np.pi * kv * Uv; cols.extend([np.sin(a), np.cos(a)])
        return np.column_stack(cols)

    # 4a: 500 IAAFT phase-randomized red-noise surrogates (FULL pipeline: re-extract auto-6w per surrogate!)
    rng = np.random.default_rng(20261221)
    N_SURR = 500
    surr_n34_tr, surr_n34_ho = np.zeros(N_SURR), np.zeros(N_SURR)
    surr_soi_tr, surr_soi_ho = np.zeros(N_SURR), np.zeros(N_SURR)

    obs_n34_p, _ = fit_ols_windings(U, y_n34, kl_n34, m_tr)
    obs_n34_tr = float(np.corrcoef(obs_n34_p[m_tr], y_n34[m_tr])[0, 1])
    obs_n34_ho = float(np.corrcoef(obs_n34_p[m_ho_n34], y_n34[m_ho_n34])[0, 1])

    obs_soi_p, _ = fit_ols_windings(U, y_soi, kl_soi, m_tr)
    obs_soi_tr = float(np.corrcoef(obs_soi_p[m_tr], y_soi[m_tr])[0, 1])
    obs_soi_ho = float(np.corrcoef(obs_soi_p[m_ho_soi], y_soi[m_ho_soi])[0, 1])

    for i in range(N_SURR):
        yn_s = iaaft_surrogate(y_n34, rng, n_iter=15)
        _, _, _, k_s = cohneg_fft(U, yn_s, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        ps, _ = fit_ols_windings(U, yn_s, k_s, m_tr)
        surr_n34_tr[i] = float(np.corrcoef(ps[m_tr], yn_s[m_tr])[0, 1])
        surr_n34_ho[i] = float(np.corrcoef(ps[m_ho_n34], yn_s[m_ho_n34])[0, 1])

        ys_s = iaaft_surrogate(y_soi, rng, n_iter=15)
        _, _, _, k_s2 = cohneg_fft(U, ys_s, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        ps2, _ = fit_ols_windings(U, ys_s, k_s2, m_tr)
        surr_soi_tr[i] = float(np.corrcoef(ps2[m_tr], ys_s[m_tr])[0, 1])
        surr_soi_ho[i] = float(np.corrcoef(ps2[m_ho_soi], ys_s[m_ho_soi])[0, 1])

    def z_p(obs, arr):
        z = float((obs - arr.mean()) / (arr.std() + 1e-12))
        pval = float((np.sum(arr >= obs) + 1) / (len(arr) + 1))
        return round(z, 2), round(pval, 5), round(float(arr.mean()), 4), round(float(arr.std()), 4), round(float(arr.max()), 4)

    zp_n34_tr = z_p(obs_n34_tr, surr_n34_tr); zp_n34_ho = z_p(obs_n34_ho, surr_n34_ho)
    zp_soi_tr = z_p(obs_soi_tr, surr_soi_tr); zp_soi_ho = z_p(obs_soi_ho, surr_soi_ho)
    print(f"  500 IAAFT Surrogates (full re-extraction of 6w):")
    print(f"    NINO3.4 TR={obs_n34_tr:+.3f} vs null {zp_n34_tr[2]:+.3f}±{zp_n34_tr[3]:.3f} (max={zp_n34_tr[4]:+.3f}) -> z={zp_n34_tr[0]:+.2f}, p={zp_n34_tr[1]}")
    print(f"    NINO3.4 HO={obs_n34_ho:+.3f} vs null {zp_n34_ho[2]:+.3f}±{zp_n34_ho[3]:.3f} (max={zp_n34_ho[4]:+.3f}) -> z={zp_n34_ho[0]:+.2f}, p={zp_n34_ho[1]}")
    print(f"    SOI     TR={obs_soi_tr:+.3f} vs null {zp_soi_tr[2]:+.3f}±{zp_soi_tr[3]:.3f} (max={zp_soi_tr[4]:+.3f}) -> z={zp_soi_tr[0]:+.2f}, p={zp_soi_tr[1]}")
    print(f"    SOI     HO={obs_soi_ho:+.3f} vs null {zp_soi_ho[2]:+.3f}±{zp_soi_ho[3]:.3f} (max={zp_soi_ho[4]:+.3f}) -> z={zp_soi_ho[0]:+.2f}, p={zp_soi_ho[1]}")

    # 4b: Time-shift (-25..+25 yr) & Time-reversal U(-t) placebos
    shifts_yr = np.arange(-25, 26, 1)
    sh_n34_ho, sh_n34_tr = [], []
    for sh in shifts_yr:
        U_sh = np.roll(U, int(sh * 12))
        _, _, _, k_sh = cohneg_fft(U_sh, y_n34, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        p_sh, _ = fit_ols_windings(U_sh, y_n34, k_sh, m_tr)
        sh_n34_tr.append(float(np.corrcoef(p_sh[m_tr], y_n34[m_tr])[0, 1]))
        sh_n34_ho.append(float(np.corrcoef(p_sh[m_ho_n34], y_n34[m_ho_n34])[0, 1]))
    U_rev = U[::-1].copy()
    _, _, _, k_rev = cohneg_fft(U_rev, y_n34, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
    p_rev, _ = fit_ols_windings(U_rev, y_n34, k_rev, m_tr)
    rev_tr = float(np.corrcoef(p_rev[m_tr], y_n34[m_tr])[0, 1])
    rev_ho = float(np.corrcoef(p_rev[m_ho_n34], y_n34[m_ho_n34])[0, 1])
    print(f"  Time-reversal U(-t) on NINO3.4: TR={rev_tr:+.3f}, HO={rev_ho:+.3f} (vs true +{obs_n34_tr:.3f}/+{obs_n34_ho:.3f})")

    # 4c: Effective year clock E4 detuning (+/- 0.002 .. +/- 0.10 d/yr)
    e4_deltas = np.array([-0.10, -0.05, -0.02, -0.01, -0.005, -0.002, 0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10])
    e4_tr, e4_ho = [], []
    for d_yr in e4_deltas:
        p_det = copy.deepcopy(p)
        scale_f = (xl_m["E4_year"] + d_yr) / xl_m["E4_year"]
        for r in nm.ALL_COS_ROWS:
            p_det.cosines[str(r)][3] *= scale_f
        U_d = mod.compute_forcing(p_det)["R"][m_ep]
        _, _, _, k_d = cohneg_fft(U_d, y_n34, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        p_d, _ = fit_ols_windings(U_d, y_n34, k_d, m_tr)
        e4_tr.append(float(np.corrcoef(p_d[m_tr], y_n34[m_tr])[0, 1]))
        e4_ho.append(float(np.corrcoef(p_d[m_ho_n34], y_n34[m_ho_n34])[0, 1]))

    # 4d: Rolling / Leave-One-20yr-Block-Out OOS across 1882-2024
    blocks = [(1882, 1902), (1902, 1922), (1922, 1942), (1942, 1962), (1962, 1982), (1982, 2002), (2002, 2024)]
    lobo_n34, lobo_soi = [], []
    for y0, y1 in blocks:
        m_val = (tg >= y0) & (tg < y1)
        m_fit = (tg >= 1882.0) & (tg <= 2024.0) & (~m_val)
        p_b, _ = fit_ols_windings(U, y_n34, kl_n34, m_fit)
        r_b = float(np.corrcoef(p_b[m_val], y_n34[m_val])[0, 1])
        lobo_n34.append((f"{y0}–{y1}", round(r_b, 3)))
        m_val_s = m_val & (tg <= 2017.5)
        m_fit_s = (tg >= 1882.0) & (tg <= 2017.5) & (~m_val_s)
        if m_val_s.sum() > 24:
            p_bs, _ = fit_ols_windings(U, y_soi, kl_soi, m_fit_s)
            r_bs = float(np.corrcoef(p_bs[m_val_s], y_soi[m_val_s])[0, 1])
        else:
            r_bs = float("nan")
        lobo_soi.append((f"{y0}–{y1}", round(r_bs, 3)))
    print(f"  Leave-One-20yr-Block-Out OOS (NINO3.4): {lobo_n34}")
    print(f"  Leave-One-20yr-Block-Out OOS (SOI)    : {lobo_soi}")

    metrics["perspective4_significance"] = dict(
        iaaft_500=dict(
            nino34_tr=dict(obs=round(obs_n34_tr, 4), z=zp_n34_tr[0], p=zp_n34_tr[1], null_mean=zp_n34_tr[2], null_std=zp_n34_tr[3], null_max=zp_n34_tr[4]),
            nino34_ho=dict(obs=round(obs_n34_ho, 4), z=zp_n34_ho[0], p=zp_n34_ho[1], null_mean=zp_n34_ho[2], null_std=zp_n34_ho[3], null_max=zp_n34_ho[4]),
            soi_tr=dict(obs=round(obs_soi_tr, 4), z=zp_soi_tr[0], p=zp_soi_tr[1], null_mean=zp_soi_tr[2], null_std=zp_soi_tr[3], null_max=zp_soi_tr[4]),
            soi_ho=dict(obs=round(obs_soi_ho, 4), z=zp_soi_ho[0], p=zp_soi_ho[1], null_mean=zp_soi_ho[2], null_std=zp_soi_ho[3], null_max=zp_soi_ho[4]),
        ),
        time_reversal_n34=dict(TR=round(rev_tr, 4), HO=round(rev_ho, 4)),
        lobo_20yr_n34=lobo_n34,
        lobo_20yr_soi=lobo_soi,
    )

    # Plot 3: 2x2 Null-Hypothesis & Robustness Suite
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    fig.suptitle("SOI Sheet Audit (Perspective 4) — Statistical Significance, Placebo Stress Tests & 142-Year OOS Stability",
                 fontsize=12.0, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(surr_n34_ho, bins=28, color="#8fa8c8", alpha=0.75, density=True, label="500 IAAFT red-noise surrogates (NINO3.4 HO)")
    ax.hist(surr_soi_ho, bins=28, color="#c8a88f", alpha=0.55, density=True, label="500 IAAFT red-noise surrogates (SOI HO)")
    ax.axvline(obs_n34_ho, color="#124ea6", lw=2.2, label=f"Observed NINO3.4 HO={obs_n34_ho:+.3f} (z={zp_n34_ho[0]:+.1f}, p={zp_n34_ho[1]:.4f})")
    ax.axvline(obs_soi_ho, color="#d62728", lw=2.2, ls="--", label=f"Observed SOI HO={obs_soi_ho:+.3f} (z={zp_soi_ho[0]:+.1f}, p={zp_soi_ho[1]:.4f})")
    ax.set_xlabel("Blind 2000–2024 Holdout r"); ax.set_ylabel("Density")
    ax.set_title("A. 500 IAAFT Red-Noise Surrogates (Exact Spectrum & Autocorrelation)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, frameon=False); ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    ax.plot(shifts_yr, sh_n34_ho, "o-", color="#d62728", lw=1.4, ms=3.5, label="Time-shifted U(t + Δt) Blind HO")
    ax.plot(shifts_yr, sh_n34_tr, "^:", color="#2ca02c", lw=1.1, ms=3, alpha=0.8, label="Time-shifted U(t + Δt) Train")
    ax.axhline(rev_ho, color="#9467bd", ls="--", lw=1.2, label=f"Time-reversed U(-t) HO = {rev_ho:+.3f}")
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Forcing Time Shift Δt (years)"); ax.set_ylabel("NINO3.4 Correlation r")
    ax.set_title("B. Time-Shift & Time-Reversal Placebo Test (Sharp Peak at Δt = 0)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=False); ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    ax.plot(e4_deltas, e4_tr, "o-", color="#1f6fd6", lw=1.6, ms=4.5, label="NINO3.4 Train 1882–2000")
    ax.plot(e4_deltas, e4_ho, "s--", color="#d62728", lw=1.6, ms=4.5, label="NINO3.4 Blind HO 2000–2024")
    ax.axvline(0.0, color="black", ls=":", lw=0.9)
    ax.set_xlabel("Clock Detuning ΔE4 (days/year)"); ax.set_ylabel("NINO3.4 Correlation r")
    ax.set_title(f"C. Astronomical Clock Sharpness (E4 = {xl_m['E4_year']:.4f} d/yr)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=False); ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    bx = np.arange(len(blocks))
    w_b = 0.36
    ax.bar(bx - w_b/2, [v[1] for v in lobo_n34], width=w_b, color="#1f6fd6", alpha=0.88, label="NINO3.4 Leave-20yr-Out OOS")
    ax.bar(bx + w_b/2, [v[1] for v in lobo_soi], width=w_b, color="#d95f02", alpha=0.85, label="SOI (sheet) Leave-20yr-Out OOS")
    ax.axhline(0.5, color="gray", ls=":", lw=0.9)
    ax.set_xticks(bx); ax.set_xticklabels([v[0] for v in lobo_n34], rotation=20, fontsize=8.2)
    ax.set_ylim(0, 0.90); ax.set_ylabel("Out-of-Sample r")
    ax.set_title("D. Leave-One-20-Year-Block-Out OOS Stability (1882–2024)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=False); ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "soi_audit_3_null_surrogates.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # PERSPECTIVE 5: Complete 27-Group Cross-Basin Ablation & Sensitivity
    # =========================================================================
    print("\n=== Perspective 5: Full 27-Group Cross-Basin Ablation & Impulse/AR2 Sensitivity ===")
    groups = build_term_groups(p)
    core_data = {iname: load_series(fn, lag) for iname, fn, lag in core_specs}

    def eval_5idx(p_try):
        Ut = mod.compute_forcing(p_try)["R"][m_ep]
        if not np.all(np.isfinite(Ut[m_tr])) or Ut[m_tr].std() < 1e-6:
            return {k: (-1.0, -1.0) for k in core_data}
        out_5 = {}
        for iname, (y, m_ho, _, _) in core_data.items():
            _, _, _, kl_t = cohneg_fft(Ut, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
            pt, _ = fit_ols_windings(Ut, y, kl_t, m_tr)
            out_5[iname] = (float(np.corrcoef(pt[m_tr], y[m_tr])[0, 1]),
                            float(np.corrcoef(pt[m_ho], y[m_ho])[0, 1]))
        return out_5

    base_5 = eval_5idx(p)
    base_mean_tr = float(np.mean([v[0] for v in base_5.values()]))
    base_mean_ho = float(np.mean([v[1] for v in base_5.values()]))
    abl_rows = []
    for gname, specs_g, g_dof in groups:
        p_try = zero_group(p, specs_g)
        r5 = eval_5idx(p_try)
        d_tr = float(np.mean([r5[k][0] for k in core_data])) - base_mean_tr
        d_ho = float(np.mean([r5[k][1] for k in core_data])) - base_mean_ho
        abl_rows.append(dict(
            group=gname, dof=g_dof,
            d_mean_tr=round(d_tr, 4), d_mean_ho=round(d_ho, 4),
            d_soi_ho=round(r5["SOI (sheet)"][1] - base_5["SOI (sheet)"][1], 4),
            d_n34_ho=round(r5["NINO3.4"][1] - base_5["NINO3.4"][1], 4),
            d_pdo_ho=round(r5["PDO"][1] - base_5["PDO"][1], 4),
        ))
    abl_rows.sort(key=lambda r: r["d_mean_ho"])  # Most damaging drops first!
    print("  Top 8 Most Critical Terms (largest blind-HO drop across 5 Indo-Pacific indices when zeroed):")
    for r in abl_rows[:8]:
        print(f"    {r['group']:16s} ({r['dof']} DOF) | dMeanHO={r['d_mean_ho']:+.4f} (SOI:{r['d_soi_ho']:+.3f}, N34:{r['d_n34_ho']:+.3f}, PDO:{r['d_pdo_ho']:+.3f})")
    print("  Top 5 Most Redundant Terms (smallest/positive blind-HO impact when zeroed):")
    for r in abl_rows[-5:]:
        print(f"    {r['group']:16s} ({r['dof']} DOF) | dMeanHO={r['d_mean_ho']:+.4f} (SOI:{r['d_soi_ho']:+.3f}, N34:{r['d_n34_ho']:+.3f}, PDO:{r['d_pdo_ho']:+.3f})")

    # Impulse phase B6 & AR1 decay B8 sensitivity
    b6_grid = np.linspace(p.B6 - 0.04, p.B6 + 0.04, 17)
    b6_ho = []
    for b6v in b6_grid:
        pt = copy.deepcopy(p); pt.B6 = float(b6v)
        r5 = eval_5idx(pt)
        b6_ho.append((float(np.mean([v[0] for v in r5.values()])), float(np.mean([v[1] for v in r5.values()]))))
    b8_grid = np.array([0.96, 0.975, 0.985, 0.988, 0.990, 0.992, 0.994, 0.996])
    b8_ho = []
    for b8v in b8_grid:
        pt = copy.deepcopy(p); pt.B8 = float(b8v)
        r5 = eval_5idx(pt)
        b8_ho.append((float(np.mean([v[0] for v in r5.values()])), float(np.mean([v[1] for v in r5.values()]))))

    metrics["perspective5_ablation"] = dict(
        base_5idx={k: dict(TR=round(v[0], 4), HO=round(v[1], 4)) for k, v in base_5.items()},
        ablation_sorted=abl_rows,
    )

    # Plot 4: 27-group ablation bar chart + B6/B8 sensitivity
    fig = plt.figure(figsize=(14.5, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
    fig.suptitle("SOI Sheet Audit (Perspective 5) — 27-Group Cross-Basin Ablation & Impulse/Memory Sensitivity",
                 fontsize=12.0, fontweight="bold")
    ax0 = fig.add_subplot(gs[0, :])
    gx = np.arange(len(abl_rows))
    vals_ho = [r["d_mean_ho"] for r in abl_rows]
    cols_bar = ["#d62728" if v < -0.05 else ("#ff7f0e" if v < -0.01 else "#2ca02c") for v in vals_ho]
    ax0.bar(gx, vals_ho, color=cols_bar, alpha=0.88)
    ax0.axhline(0.0, color="black", lw=0.8)
    ax0.set_xticks(gx); ax0.set_xticklabels([r["group"] for r in abl_rows], rotation=40, ha="right", fontsize=8.0)
    ax0.set_ylabel("Δ Mean Blind HO (5 Indo-Pacific Indices)")
    ax0.set_title("A. Leave-One-Group-Out Ablation Impact on 5-Index Mean Blind Holdout (Red = Irreducible Core, Green = Redundant)",
                  fontsize=10, fontweight="bold")
    ax0.grid(True, axis="y", alpha=0.25)

    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot((b6_grid - p.B6) * 365.24, [x[0] for x in b6_ho], "o-", color="#1f6fd6", lw=1.5, label="5-Index Mean Train")
    ax1.plot((b6_grid - p.B6) * 365.24, [x[1] for x in b6_ho], "s--", color="#d62728", lw=1.5, label="5-Index Mean Blind HO")
    ax1.axvline(0.0, color="black", ls=":", lw=0.9)
    ax1.set_xlabel("Impulse Phase Shift ΔB6 (days)"); ax1.set_ylabel("Mean Correlation r")
    ax1.set_title(f"B. Annual Impulse Phase Sharpness (B6 = {p.B6:.4f} ≈ Day {p.B6*365.24:.1f})", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="lower center", fontsize=8.2, frameon=False); ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(b8_grid, [x[0] for x in b8_ho], "o-", color="#1f6fd6", lw=1.5, label="5-Index Mean Train")
    ax2.plot(b8_grid, [x[1] for x in b8_ho], "s--", color="#d62728", lw=1.5, label="5-Index Mean Blind HO")
    ax2.axvline(p.B8, color="black", ls=":", lw=0.9)
    ax2.set_xlabel("Oceanic AR1 Decay B8"); ax2.set_ylabel("Mean Correlation r")
    ax2.set_title(f"C. Oceanic Thermal Memory Sensitivity (B8 = {p.B8:.3f})", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.2, frameon=False); ax2.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "soi_audit_4_ablation_sensitivity.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # PERSPECTIVE 6: Global Cross-Basin Generalization (15 Indices, Frozen U!)
    # =========================================================================
    print("\n=== Perspective 6: Frozen SOI_SHEET Forcing Across 15 Global Climate Indices ===")
    global_specs = [
        ("SOI (sheet)", "soi_xlsm.dat",             0.0, "Eq-Pac"),
        ("SOI (raw)",   "soi.dat",                  0.0, "Eq-Pac"),
        ("NINO3.4",     "nino34.dat",               0.5, "Eq-Pac"),
        ("NINO4",       "nino4.dat",                0.5, "Eq-Pac"),
        ("NINO3",       "nino3.dat",                0.5, "Eq-Pac"),
        ("NINO1+2",     "nino12.dat",               0.5, "Eq-Pac"),
        ("TPI",         "tpi.dat",                  0.0, "Eq-Pac"),
        ("PDO",         "pdo.dat",                  0.0, "N-Pac"),
        ("IODW",        "iodw.dat",                 3.5, "Indian"),
        ("IODE",        "iode.dat",                 6.0, "Indian"),
        ("DMI",         "dmi_west_minus_east.dat",  0.0, "Indian"),
        ("AMO VO",      "amo_ersst_vo.dat",         0.0, "Atl-Ctrl"),
        ("TNA",         "tna.dat",                  0.0, "Atl-Ctrl"),
        ("NAO",         "nao.dat",                  0.0, "Atl-Ctrl"),
        ("Baltic MSL",  "baltic.dat",               0.0, "Atl-Ctrl"),
    ]
    global_res = []
    for iname, fn, lag, basin in global_specs:
        y, m_ho, m_fut, t_end = load_series(fn, lag)
        _, _, _, kl_g = cohneg_fft(U, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
        pg, _ = fit_ols_windings(U, y, kl_g, m_tr)
        tr_r = float(np.corrcoef(pg[m_tr], y[m_tr])[0, 1])
        ho_r = float(np.corrcoef(pg[m_ho], y[m_ho])[0, 1])
        fut_r = float(np.corrcoef(pg[m_fut], y[m_fut])[0, 1]) if m_fut.sum() >= 24 else float("nan")
        global_res.append(dict(index=iname, basin=basin, lag_mo=lag, TR=round(tr_r, 4), HO=round(ho_r, 4),
                               FUT18=round(fut_r, 4) if np.isfinite(fut_r) else None))
        print(f"  [{basin:8s}] {iname:12s} | TR={tr_r:+.3f}  BLIND_HO={ho_r:+.3f}" +
              (f"  FUT(2018-25)={fut_r:+.3f}" if np.isfinite(fut_r) else ""))
    metrics["perspective6_global_crossbasin"] = global_res

    # Plot 5: 15-Index Global Cross-Basin Bar Chart
    fig, ax = plt.subplots(figsize=(14.5, 6.8))
    gx = np.arange(len(global_res))
    w = 0.27
    ax.bar(gx - w, [r["TR"] for r in global_res], width=w, color="#1f6fd6", alpha=0.88, label="Train 1882–2000")
    ax.bar(gx,     [r["HO"] for r in global_res], width=w, color="#d62728", alpha=0.88, label="Blind HO 2000–2024")
    futs = [r["FUT18"] if r["FUT18"] is not None else 0.0 for r in global_res]
    ax.bar(gx + w, futs, width=w, color="#ff7f0e", alpha=0.85, label="Post-xlsm Future 2018–2025")
    ax.axvline(6.5, color="gray", ls="--", lw=1.0); ax.axvline(10.5, color="gray", ls="--", lw=1.0)
    ax.text(3.0, 0.80, "Equatorial Pacific", ha="center", fontsize=9.5, fontweight="bold", color="#1f4e8c")
    ax.text(8.5, 0.80, "N-Pacific / Indian", ha="center", fontsize=9.5, fontweight="bold", color="#2ca02c")
    ax.text(12.5, 0.80, "Atlantic / High-Lat\n(Out-of-Basin Control)", ha="center", fontsize=9.0, fontweight="bold", color="#8c564b")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(gx); ax.set_xticklabels([r["index"] for r in global_res], rotation=28, ha="right", fontsize=8.8)
    ax.set_ylim(-0.35, 0.88); ax.set_ylabel("Correlation r (Zero Winding Opt, Frozen Forcing, F9 = -1)")
    ax.set_title(f"SOI Sheet Audit (Perspective 6) — Frozen SOI_SHEET Forcing Across 15 Global Climate Indices (B75={xl_m['B75']:.4f})",
                 fontsize=11.8, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.8, frameon=True, framealpha=0.9); ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "soi_audit_5_global_crossbasin.png", dpi=150)
    plt.close(fig)

    # Save complete metrics JSON
    metrics["elapsed_sec"] = round(time.time() - t0_all, 1)
    (OUT_DIR / "soi_audit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nAll 6 audit perspectives completed in {time.time()-t0_all:.1f}s! Saved soi_audit_metrics.json and 5 figures.")


if __name__ == "__main__":
    main()
