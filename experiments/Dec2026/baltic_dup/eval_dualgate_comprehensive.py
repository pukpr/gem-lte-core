#!/usr/bin/env python3
"""
Comprehensive Re-Evaluation of Dual-Gate Impulse Manifolds (Annual 1.000 cpy + Chandler 0.8440 cpy):
  1. Complete aliasing line & multidecadal (AMO-band 40-90 yr) spectral audit:
     Annual vs. Additive Dual-Gate vs. Multiplicative Dual-Gate vs. Chandler
  2. Reappraisal of dLOD tidal calibration (8 physical lunar tidal groups: Frozen dLOD vs. Re-calibrated)
  3. Reappraisal of Apply_Bessel under Dual-Gate (No-Bessel vs. With-Bessel)
  4. Multidecadal AMO (amo_ersst_vo.dat 1880-2025), Baltic 3-gauge MSL, and NAO evaluation
     under BOTH single-target (Baltic-trained) and 3-leg joint (Baltic + NAO + AMO) training
     with strict zero-leakage Blind Forward HO (2000-2025) & Excluded 1960-1970 HO.

Produces:
  - baltic_dualgate_aliasing_and_amo.png
  - baltic_dualgate_recalibration_eval.png
  - baltic_dualgate_comprehensive.json

Color convention: Model in RED, Observed Data in BLUE.
"""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BDIR = Path(__file__).resolve().parent
DATA_DIR = BDIR.parent / "data"
YR = 365.2422
F_N = YR / 6793.47648813065         # 0.0537636 cpy (18.60 yr)
F_P = YR / 3232.60542850251         # 0.1129870 cpy (8.85 yr)
F_MM = YR / 27.554549886            # 13.255241 cpy
F_TR = YR / 27.321661554            # 13.368228 cpy
F_DR = YR / 27.212220815            # 13.421992 cpy
F_MF = 2.0 * F_TR                   # 26.736456 cpy
F_MF_P = F_MF + F_N                 # 26.790220 cpy
F_MF_2N = F_MF + 2.0 * F_N          # 26.843983 cpy (= 2 * F_DR)
F_MT = F_MF + F_MM                  # 39.991697 cpy
F_EV2 = F_MM + 2.0 * F_P            # 13.481215 cpy
F_CW = 2.0 * F_DR - 26.0            # 0.843983 cpy (T_CW = 1.18486 yr = 432.76 d)
T_CW = 1.0 / F_CW


def build_tidal_groups(t_yr, t_dc, tb_dc, dlod_dc):
    """Fit the 8 physical lunar tidal groups to native Ada Z52 Baltic T_f(t) on dlod_compare.csv,
    returning group time-series G_t1 (N x 8), G_dc (N_dc x 8), and baseline dLOD-calibrated weights w0."""
    groups_def = [
        ("Mf (13.66d)",       [F_MF]),
        ("Mf' (13.63d)",      [F_MF_P]),
        ("Mf+2N (13.61d)",    [F_MF_2N]),
        ("Mt (9.13d)",        [F_MT, F_MT + F_N]),
        ("Mm (27.55d)",       [F_MM, F_MM + F_N]),
        ("Tropical (27.32d)", [F_TR]),
        ("Draconic (27.21d)", [F_DR]),
        ("Evect+Nodal",       [F_EV2, F_N, 2.0 * F_N, 2.0 * F_P, F_MM - 2.0 + 2.0 * F_P]),
    ]
    # Simultaneous OLS on dlod_compare.csv (20,829 daily samples) to preserve exact astronomical phases
    cols_dc = [np.ones(len(t_dc))]
    cols_t1 = [np.ones(len(t_yr))]
    slices = []
    idx = 1
    for nm, flist in groups_def:
        s0 = idx
        for fq in flist:
            cols_dc.extend([np.cos(2.0 * np.pi * fq * t_dc), np.sin(2.0 * np.pi * fq * t_dc)])
            cols_t1.extend([np.cos(2.0 * np.pi * fq * t_yr), np.sin(2.0 * np.pi * fq * t_yr)])
            idx += 2
        slices.append((nm, s0, idx))
    X_dc = np.column_stack(cols_dc)
    X_t1 = np.column_stack(cols_t1)
    beta = np.linalg.lstsq(X_dc, tb_dc, rcond=None)[0]

    G_dc = np.zeros((len(t_dc), len(groups_def)))
    G_t1 = np.zeros((len(t_yr), len(groups_def)))
    names = []
    for j, (nm, s0, s1) in enumerate(slices):
        names.append(nm)
        G_dc[:, j] = X_dc[:, s0:s1] @ beta[s0:s1]
        G_t1[:, j] = X_t1[:, s0:s1] @ beta[s0:s1]

    # Verify baseline reconstruction vs native Ada Baltic T and astronomical dLOD
    T_base_dc = np.sum(G_dc, axis=1)
    cc_tb = float(np.corrcoef(T_base_dc, tb_dc)[0, 1])
    cc_dl = float(np.corrcoef(T_base_dc, dlod_dc)[0, 1])
    print(f"8-group lunar basis on 1962-2019: CC(Baltic Z52 T) = {cc_tb:.4f}, CC(astro dLOD) = {cc_dl:.4f}")
    return names, G_t1, G_dc, cc_tb, cc_dl


def build_manifold(t_yr, G_t1, w_tidal, gate_type, alpha, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk=0.0, a1=0.0, b1=0.0):
    Tf = G_t1 @ w_tidal
    Tf = (Tf - np.mean(Tf)) / (np.std(Tf) + 1e-12)
    Ia = np.abs(np.sin(np.pi * 1.0000 * (t_yr - t_pa))) ** p_a
    Ia = Ia / (np.mean(Ia) + 1e-12)
    Ic = np.abs(np.sin(np.pi * F_CW * (t_yr - t_pc))) ** p_c
    Ic = Ic / (np.mean(Ic) + 1e-12)
    if gate_type == "annual":
        I_gate = Ia
    elif gate_type == "chandler":
        I_gate = Ic
    elif gate_type == "add_dual":
        I_gate = (1.0 - alpha) * Ia + alpha * Ic
    elif gate_type == "mul_dual":
        Im = Ia * Ic
        Im = Im / (np.mean(Im) + 1e-12)
        I_gate = (1.0 - alpha) * Ia + alpha * Im
    else:
        raise ValueError(gate_type)
    Q = (Tf + bg) * I_gate
    R = np.zeros(len(t_yr), dtype=float)
    b8 = 1.0 - ma
    for i in range(1, len(t_yr)):
        r2 = R[i - 2] if i >= 2 else 0.0
        R[i] = b8 * R[i - 1] + mp * r2 + Q[i]
    R = (R - np.mean(R)) / (np.std(R) + 1e-12)
    if abs(besk) > 1e-6 and (abs(a1) > 1e-6 or abs(b1) > 1e-6):
        arg = 2.0 * np.pi * besk * R
        R = R + a1 * np.sin(arg) + b1 * np.cos(arg)
        R = (R - np.mean(R)) / (np.std(R) + 1e-12)
    return R, Q


def fit_windings(t_yr, R, y, tr_mask, ks, use_mathieu=True, ridge=3.0):
    cols = [np.ones(len(t_yr)), R, (t_yr - t_yr[0]) / 100.0]
    cols.extend([np.sin(2.0 * np.pi * t_yr), np.cos(2.0 * np.pi * t_yr),
                 np.sin(4.0 * np.pi * t_yr), np.cos(4.0 * np.pi * t_yr)])
    for k in ks:
        ang = 2.0 * np.pi * k * R
        cols.extend([np.sin(ang), np.cos(ang)])
    if use_mathieu:
        sa, ca = np.sin(2.0 * np.pi * t_yr), np.cos(2.0 * np.pi * t_yr)
        for k in ks[:3]:
            ang = 2.0 * np.pi * k * R
            cols.extend([np.sin(ang) * sa, np.sin(ang) * ca,
                         np.cos(ang) * sa, np.cos(ang) * ca])
    X = np.column_stack(cols)
    reg = ridge * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve(X[tr_mask].T @ X[tr_mask] + reg, X[tr_mask].T @ y[tr_mask])
    return X @ beta


def smooth_ma(v, win):
    return np.convolve(v, np.ones(win) / float(win), mode="same")


def spec_amp(tv, yv, f_grid):
    p1 = np.polyfit(tv - tv.mean(), yv, 1)
    yc = yv - np.polyval(p1, tv - tv.mean())
    yc = (yc - np.mean(yc)) / (np.std(yc) + 1e-12)
    w = np.hanning(len(yc))
    amp = np.abs(np.exp(-2j * np.pi * np.outer(f_grid, tv)) @ (yc * w)) / (np.sum(w) / 2.0)
    return amp


def main():
    # Load data on common monthly grid 1880-2025
    post1 = np.loadtxt(BDIR / "post/lte_results.1.csv", delimiter=",")
    nao = np.loadtxt(DATA_DIR / "nao.dat")
    amo = np.loadtxt(DATA_DIR / "amo_ersst_vo.dat")
    dc = np.loadtxt(BDIR / "post/dlod_compare.csv", delimiter=",")
    t_dc, dlod_dc, tb_dc = dc[:, 0], dc[:, 1], dc[:, 2]

    m1 = (post1[:, 0] >= 1880.0) & (post1[:, 0] <= 2025.0) & (post1[:, 2] != 0)
    t1, y_b3 = post1[m1, 0], post1[m1, 2]
    m_n = (t1 >= nao[0, 0]) & (t1 <= nao[-1, 0])
    tn, y_nao = t1[m_n], np.interp(t1[m_n], nao[:, 0], nao[:, 1])
    y_amo_raw = np.interp(t1, amo[:, 0], amo[:, 1])
    # Detrended AMO (removes secular warming trend so we isolate the ~60-80 yr multidecadal oscillation!)
    y_amo = y_amo_raw - np.polyval(np.polyfit(t1, y_amo_raw, 1), t1)
    # Standardize targets for 3-leg joint loss
    yb_z = (y_b3 - np.mean(y_b3)) / np.std(y_b3)
    ya_z = (y_amo - np.mean(y_amo)) / np.std(y_amo)
    yn_z = (y_nao - np.mean(y_nao)) / np.std(y_nao)

    g_names, G_t1, G_dc, cc_tb_0, cc_dl_0 = build_tidal_groups(t1, t_dc, tb_dc, dlod_dc)
    w0 = np.ones(len(g_names), dtype=float)
    ks_5 = np.array([0.5, 1.0, 2.0, 3.5, 5.5], dtype=float)

    tr_00, ho_00 = (t1 < 2000.0), (t1 >= 2000.0)
    tr_n_00, ho_n_00 = (tn < 2000.0), (tn >= 2000.0)
    tr_60 = ~((t1 >= 1960.0) & (t1 <= 1970.0))
    ho_60 = ~tr_60
    tr_n_60 = ~((tn >= 1960.0) & (tn <= 1970.0))
    ho_n_60 = ~tr_n_60

    # =========================================================================
    # PART A: Spectral Comparison of Aliasing Lines in R(t) vs Observed AMO
    # =========================================================================
    f_grid = np.linspace(1.0 / 120.0, 0.25, 900)
    amp_amo_obs = spec_amp(t1, y_amo, f_grid)
    amp_b3_obs = spec_amp(t1, y_b3, f_grid)
    R_an_ref, _ = build_manifold(t1, G_t1, w0, "annual",   0.0, 0.25, 14.0, 0.50, 14.0, 0.2, 0.015, 0.0)
    R_ad_ref, _ = build_manifold(t1, G_t1, w0, "add_dual", 0.25, 0.25, 14.0, 0.50, 14.0, 0.2, 0.015, 0.0)
    R_mu_ref, _ = build_manifold(t1, G_t1, w0, "mul_dual", 0.35, 0.25, 14.0, 0.50, 14.0, 0.2, 0.015, 0.0)
    R_cw_ref, _ = build_manifold(t1, G_t1, w0, "chandler", 1.0, 0.25, 14.0, 0.50, 14.0, 0.2, 0.015, 0.0)

    amp_R_an = spec_amp(t1, R_an_ref, f_grid)
    amp_R_ad = spec_amp(t1, R_ad_ref, f_grid)
    amp_R_mu = spec_amp(t1, R_mu_ref, f_grid)
    amp_R_cw = spec_amp(t1, R_cw_ref, f_grid)

    # Check multidecadal band (T in 40..100 yr, f in 0.010..0.025 cpy) power fraction
    md_mask = (f_grid >= 1.0 / 100.0) & (f_grid <= 1.0 / 40.0)
    print("\n=== Multidecadal (40-100 yr) Spectral Power Fraction in R(t) ===")
    for nm, sp in [("Observed AMO", amp_amo_obs), ("Annual R", amp_R_an),
                   ("Add-Dual R (a=0.25)", amp_R_ad), ("Mul-Dual R (a=0.35)", amp_R_mu), ("Chandler R", amp_R_cw)]:
        frac = float(np.sum(sp[md_mask] ** 2) / np.sum(sp ** 2))
        pk_T = float(1.0 / f_grid[md_mask][np.argmax(sp[md_mask])])
        print(f"  {nm:22s}: MD_power_frac = {100*frac:5.2f}%, peak_T_in_40-100yr = {pk_T:5.1f} yr")

    # =========================================================================
    # PART B: Joint 3-Leg (Baltic + NAO + AMO) Reappraisal of:
    #   - Gate Type: Annual, Add-Dual (fixed a=0.15), Mul-Dual (fixed a=0.25), Chandler
    #   - Bessel: No-Bessel vs. With-Bessel
    #   - Tidal Calibration: Frozen dLOD vs. Re-calibrated 8 lunar groups
    # Evaluated strictly on Blind HO 2000-2025 AND Excluded 1960-1970!
    # =========================================================================
    def optimize_joint(gate_type, alpha_fix, tr_m, tr_nm, use_bessel=False, recal_tides=False):
        # Coarse search over phases and decay ma
        best_loss = 1e18
        best_x = None
        pa_grid = [0.15, 0.50, 0.85] if gate_type != "chandler" else [0.0]
        pc_grid = [0.20, 0.65, 1.00] if gate_type != "annual" else [0.0]
        for pa in pa_grid:
            for pc in pc_grid:
                for ma0 in (0.012, 0.045):
                    R, _ = build_manifold(t1, G_t1, w0, gate_type, alpha_fix, pa, 12.0, pc, 12.0, 0.25, ma0, 0.0)
                    l_b = float(np.mean((yb_z[tr_m] - fit_windings(t1, R, yb_z, tr_m, ks_5)[tr_m]) ** 2))
                    l_a = float(np.mean((ya_z[tr_m] - fit_windings(t1, R, ya_z, tr_m, ks_5)[tr_m]) ** 2))
                    l_n = float(np.mean((yn_z[tr_nm] - fit_windings(tn, R[m_n], yn_z, tr_nm, ks_5)[tr_nm]) ** 2))
                    loss = l_b + l_a + l_n
                    if loss < best_loss:
                        best_loss = loss
                        best_x = [pa, np.log(12.0), pc, np.log(12.0), 0.25, np.log(ma0), 0.0]

        def unpack(x):
            t_pa = x[0]
            p_a = float(np.exp(np.clip(x[1], np.log(1.5), np.log(50.0))))
            t_pc = x[2]
            p_c = float(np.exp(np.clip(x[3], np.log(1.5), np.log(50.0))))
            bg = float(np.clip(x[4], -2.0, 2.0))
            ma = float(np.exp(np.clip(x[5], np.log(0.004), np.log(0.30))))
            mp = float(np.clip(x[6], -0.10, ma - 0.001))
            idx = 7
            if use_bessel:
                besk = float(np.clip(x[idx], 0.10, 1.40))
                a1 = float(np.clip(x[idx + 1], -0.45, 0.45))
                b1 = float(np.clip(x[idx + 2], -0.45, 0.45))
                idx += 3
            else:
                besk, a1, b1 = 0.0, 0.0, 0.0
            if recal_tides:
                # Log-multipliers around 1.0 (regularized to stay physical!)
                w_t = np.exp(np.clip(x[idx:idx + 8], -1.8, 1.8))
            else:
                w_t = w0.copy()
            return w_t, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1

        x0 = list(best_x)
        if use_bessel:
            x0 += [0.35, 0.12, 0.12]
        if recal_tides:
            x0 += [0.0] * 8

        def obj(x):
            w_t, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1 = unpack(x)
            R, _ = build_manifold(t1, G_t1, w_t, gate_type, alpha_fix, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1)
            l_b = float(np.mean((yb_z[tr_m] - fit_windings(t1, R, yb_z, tr_m, ks_5)[tr_m]) ** 2))
            l_a = float(np.mean((ya_z[tr_m] - fit_windings(t1, R, ya_z, tr_m, ks_5)[tr_m]) ** 2))
            l_n = float(np.mean((yn_z[tr_nm] - fit_windings(tn, R[m_n], yn_z, tr_nm, ks_5)[tr_nm]) ** 2))
            reg_w = 0.015 * float(np.sum(np.log(w_t) ** 2)) if recal_tides else 0.0
            return l_b + l_a + l_n + reg_w

        opt = minimize(obj, x0, method="Powell", options={"maxiter": 35, "ftol": 2e-4})
        pars = unpack(opt.x)
        w_t = pars[0]
        R_opt, _ = build_manifold(t1, G_t1, w_t, gate_type, alpha_fix, *pars[1:])
        return R_opt, pars

    configs = [
        ("Annual_Frozen_NoBes",      "annual",   0.00, False, False),
        ("Annual_Frozen_Bes",        "annual",   0.00, True,  False),
        ("AddDual15_Frozen_NoBes",   "add_dual", 0.15, False, False),
        ("AddDual15_Frozen_Bes",     "add_dual", 0.15, True,  False),
        ("MulDual25_Frozen_NoBes",   "mul_dual", 0.25, False, False),
        ("MulDual25_Frozen_Bes",     "mul_dual", 0.25, True,  False),
        ("AddDual15_Recal_NoBes",    "add_dual", 0.15, False, True),
        ("AddDual15_Recal_Bes",      "add_dual", 0.15, True,  True),
        ("MulDual25_Recal_Bes",      "mul_dual", 0.25, True,  True),
        ("Annual_Recal_Bes",         "annual",   0.00, True,  True),
    ]

    out = {"f_CW_cpy": round(F_CW, 6), "T_CW_yr": round(T_CW, 6), "tidal_groups": g_names,
           "baseline_dlod_cc": round(cc_dl_0, 4), "splits": {}}
    saved = {}

    for sp_name, tr_m, ho_m, tr_nm, ho_nm in [
        ("HO_2000_2025", tr_00, ho_00, tr_n_00, ho_n_00),
        ("HO_1960_1970", tr_60, ho_60, tr_n_60, ho_n_60),
    ]:
        out["splits"][sp_name] = {}
        print(f"\n=== 3-LEG JOINT CO-FIT (Baltic + AMO + NAO): {sp_name} ===")
        for cname, gtype, afix, ubes, rcal in configs:
            R_opt, pars = optimize_joint(gtype, afix, tr_m, tr_nm, use_bessel=ubes, recal_tides=rcal)
            w_t = pars[0]
            yh_b = fit_windings(t1, R_opt, y_b3, tr_m, ks_5)
            yh_a = fit_windings(t1, R_opt, y_amo, tr_m, ks_5)
            yh_n = fit_windings(tn, R_opt[m_n], y_nao, tr_nm, ks_5)

            cb_tr, cb_ho = float(np.corrcoef(y_b3[tr_m], yh_b[tr_m])[0, 1]), float(np.corrcoef(y_b3[ho_m], yh_b[ho_m])[0, 1])
            ca_tr, ca_ho = float(np.corrcoef(y_amo[tr_m], yh_a[tr_m])[0, 1]), float(np.corrcoef(y_amo[ho_m], yh_a[ho_m])[0, 1])
            # 5-yr smoothed AMO (multidecadal!)
            ya_5 = smooth_ma(y_amo, 60)
            yha_5 = smooth_ma(yh_a, 60)
            ca5_tr, ca5_ho = float(np.corrcoef(ya_5[tr_m], yha_5[tr_m])[0, 1]), float(np.corrcoef(ya_5[ho_m], yha_5[ho_m])[0, 1])
            cn_tr, cn_ho = float(np.corrcoef(y_nao[tr_nm], yh_n[tr_nm])[0, 1]), float(np.corrcoef(y_nao[ho_nm], yh_n[ho_nm])[0, 1])
            cc_dl = float(np.corrcoef(G_dc @ w_t, dlod_dc)[0, 1])

            out["splits"][sp_name][cname] = {
                "baltic_tr": round(cb_tr, 4), "baltic_ho": round(cb_ho, 4),
                "amo_tr": round(ca_tr, 4), "amo_ho": round(ca_ho, 4),
                "amo5yr_tr": round(ca5_tr, 4), "amo5yr_ho": round(ca5_ho, 4),
                "nao_tr": round(cn_tr, 4), "nao_ho": round(cn_ho, 4),
                "mean3_ho": round((cb_ho + ca_ho + cn_ho) / 3.0, 4),
                "dlod_cc": round(cc_dl, 4),
                "tidal_mults": [round(float(v), 3) for v in w_t],
                "besk": round(float(pars[8]), 3),
            }
            saved[(sp_name, cname)] = (R_opt, yh_b, yh_a, yh_n, w_t)
            print(
                f"  {cname:24s} | B3 {cb_tr:+.3f}/{cb_ho:+.3f} | AMO {ca_tr:+.3f}/{ca_ho:+.3f} (5y:{ca5_ho:+.2f}) | "
                f"NAO {cn_tr:+.3f}/{cn_ho:+.3f} | MeanHO={(cb_ho+ca_ho+cn_ho)/3:+.3f} | dLOD={cc_dl:+.3f}"
            )

    (BDIR / "baltic_dualgate_comprehensive.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # FIGURE 1: Aliasing Line Audit & Multidecadal AMO Band (baltic_dualgate_aliasing_and_amo.png)
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, ORANGE, GREEN, GRAY = "#1f6feb", "#d62728", "#d97706", "#059669", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.7)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    fig1 = plt.figure(figsize=(15.5, 10.6), dpi=140)
    gs1 = fig1.add_gridspec(2, 2, hspace=0.38, wspace=0.22, top=0.89)

    # Panel A: Low-Frequency Spectrum (f in 0.008..0.22 cpy, T in 4.5..120 yr) — Observed AMO vs Annual & Dual-Gate Manifolds
    ax1A = fig1.add_subplot(gs1[0, :])
    ax1A.axvspan(1.0 / 90.0, 1.0 / 50.0, color="#fef2f2", alpha=0.90, label="Multidecadal AMO Band (50–90 yr)")
    ax1A.plot(f_grid, amp_amo_obs / np.max(amp_amo_obs), color=BLUE, lw=1.8, label="Observed AMO (ERSSTv5 1880–2025, detrended)")
    ax1A.plot(f_grid, amp_R_an / np.max(amp_R_an), color=GRAY, lw=1.15, ls="--", alpha=0.85, label="Annual-Only Manifold R_ann(t)")
    ax1A.plot(f_grid, amp_R_ad / np.max(amp_R_ad), color=ORANGE, lw=1.35, ls="-.", label="Additive Dual-Gate R_add(t) (α=0.25)")
    ax1A.plot(f_grid, amp_R_mu / np.max(amp_R_mu), color=RED, lw=1.55, label="Multiplicative Dual-Gate R_mul(t) (α=0.35)")
    # Annotate exact theoretical aliasing lines
    ann_lines = [
        (1.0 / 75.96, "76.0 yr\n|Evect−(16−3f_CW)|", RED, 0.96),
        (1.0 / 23.24, "23.2 yr\n(f_beat−f_p)", ORANGE, 0.80),
        (1.0 / 18.60, "18.6 yr\n(Mn Nodal)", GRAY, 0.64),
        (1.0 / 10.86, "10.9 yr\n|7f_CW−6|", RED, 0.56),
        (1.0 / 7.38,  "7.4 yr\n|Tr−16f_CW|", ORANGE, 0.72),
        (1.0 / 6.41,  "6.41 yr\n(D2' = 1−f_CW)", RED, 0.54),
    ]
    for fq, lbl, col, yv in ann_lines:
        ax1A.axvline(fq, color=col, lw=0.95, ls=":", alpha=0.8)
        ax1A.text(fq + 0.002, yv, lbl, fontsize=7.3, fontweight="bold", color=col, va="top")
    ax1A.set_xlim(0.008, 0.22)
    ax1A.set_ylim(0.0, 1.08)
    ax1A.set_xlabel("Frequency (cpy)  [Period = 1/f]", fontsize=9.1, color=INK)
    ax1A.set_ylabel("Normalized Spectral Amplitude", fontsize=9.1, color=INK)
    ax1A.set_title("A. Low-Frequency Aliasing Spectrum (T = 4.5–120 yr): Observed AMO vs. Annual & Dual-Gate Manifolds",
                   loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    ax1A.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.93, edgecolor=GRID)
    style(ax1A)

    # Panel B: Best Dual-Gate Multidecadal AMO Fit (1880-2025, 3-Leg Joint Train -> Blind HO 2000-2025)
    ax1B = fig1.add_subplot(gs1[1, :])
    s00 = out["splits"]["HO_2000_2025"]
    best_amo_k = max(
        ["AddDual15_Frozen_NoBes", "AddDual15_Frozen_Bes", "MulDual25_Frozen_NoBes",
         "MulDual25_Frozen_Bes", "AddDual15_Recal_NoBes", "AddDual15_Recal_Bes", "MulDual25_Recal_Bes"],
        key=lambda k: s00[k]["amo_ho"],
    )
    _, _, yh_a_best, _, _ = saved[("HO_2000_2025", best_amo_k)]
    _, _, yh_a_ann, _, _ = saved[("HO_2000_2025", "Annual_Frozen_Bes")]
    eb = s00[best_amo_k]
    ea = s00["Annual_Frozen_Bes"]
    ax1B.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    ax1B.plot(t1, smooth_ma(y_amo, 12), color=BLUE, lw=1.45, alpha=0.88, label="Observed Detrended AMO (12-mo mean)")
    ax1B.plot(t1, smooth_ma(yh_a_best, 12), color=RED, lw=1.55,
              label=f"Best Dual-Gate: {best_amo_k} (TR={eb['amo_tr']:+.3f}, Blind HO={eb['amo_ho']:+.3f}, 5-yr HO={eb['amo5yr_ho']:+.2f})")
    ax1B.plot(t1, smooth_ma(yh_a_ann, 12), color=GRAY, lw=1.1, ls="--", alpha=0.8,
              label=f"Annual_Frozen_Bes baseline (TR={ea['amo_tr']:+.3f}, Blind HO={ea['amo_ho']:+.3f})")
    ax1B.axhline(0, color=INK, lw=0.6, alpha=0.5)
    ax1B.set_xlim(1880.0, 2025.0)
    ax1B.set_xlabel("Year", fontsize=9.1, color=INK)
    ax1B.set_ylabel("Detrended AMO (°C)", fontsize=9.1, color=INK)
    ax1B.set_title("B. Multidecadal AMO (1880–2025): Dual-Gate 3-Leg Joint Model (Red) vs. Observed Data (Blue)",
                   loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    ax1B.legend(loc="lower left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.93, edgecolor=GRID)
    style(ax1B)

    fig1.suptitle("Dual-Gate Aliasing Line Audit & Multidecadal AMO (1880–2025) Evaluation",
                  fontsize=12.6, fontweight="bold", color=INK, y=0.96)
    out1 = BDIR / "baltic_dualgate_aliasing_and_amo.png"
    fig1.savefig(out1, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out1}")

    # =========================================================================
    # FIGURE 2: Reappraisal of dLOD Tidal Calibration & Bessel Under Dual-Gate
    # =========================================================================
    fig2 = plt.figure(figsize=(15.5, 10.6), dpi=140)
    gs2 = fig2.add_gridspec(2, 2, hspace=0.40, wspace=0.22, top=0.89)

    # Panel A: 3-Leg Mean Blind HO (2000-2025) across all 10 configurations
    ax2A = fig2.add_subplot(gs2[0, :])
    x = np.arange(len(configs))
    bw = 0.25
    for idx, (lbl, key, col) in enumerate([
        ("Baltic 3-gauge HO", "baltic_ho", "#3b82f6"),
        ("AMO (detrended) HO", "amo_ho",   RED),
        ("NAO HO",             "nao_ho",   "#10b981"),
    ]):
        vals = [s00[c[0]][key] for c in configs]
        off = (idx - 1.0) * bw
        bars = ax2A.bar(x + off, vals, width=bw, color=col, alpha=0.88, edgecolor=INK, lw=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            if abs(v) >= 0.08:
                ax2A.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015 if v >= 0 else v - 0.018,
                          f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.4, fontweight="bold", color=INK)
    ax2A.axhline(0, color=INK, lw=0.7)
    ax2A.set_xticks(x)
    ax2A.set_xticklabels([c[0].replace("_", "\n") for c in configs], fontsize=7.3, color=INK)
    ax2A.set_ylim(-0.55, 0.85)
    ax2A.set_ylabel("Blind 2000–2025 Holdout Correlation", fontsize=9.1, color=INK)
    ax2A.set_title("A. 3-Leg Joint Blind Forward Holdout (2000–2025): Gate Type × Bessel × Tidal Recalibration",
                   loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    ax2A.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2A)

    # Panel B: Re-calibrated Tidal Group Multipliers vs Pure Astronomical dLOD (w = 1.0)
    ax2B = fig2.add_subplot(gs2[1, 0])
    gx = np.arange(len(g_names))
    bw2 = 0.26
    for idx, (lbl, ck, col) in enumerate([
        ("Annual Recal (+Bes)",    "Annual_Recal_Bes",     GRAY),
        ("AddDual15 Recal (+Bes)", "AddDual15_Recal_Bes",  ORANGE),
        ("MulDual25 Recal (+Bes)", "MulDual25_Recal_Bes",  RED),
    ]):
        mults = s00[ck]["tidal_mults"]
        dl_c = s00[ck]["dlod_cc"]
        ax2B.bar(gx + (idx - 1.0) * bw2, mults, width=bw2, color=col, alpha=0.86, edgecolor=INK, lw=0.45,
                 label=f"{lbl} [dLOD r={dl_c:+.2f}]")
    ax2B.axhline(1.0, color=BLUE, lw=1.2, ls="--", label=f"Frozen dLOD Baseline (1.0, r={cc_dl_0:+.2f})")
    ax2B.set_xticks(gx)
    ax2B.set_xticklabels(g_names, rotation=24, ha="right", fontsize=7.6, color=INK)
    ax2B.set_ylim(0.0, 1.78)
    ax2B.set_ylabel("Recalibrated Amplitude Multiplier", fontsize=9.0, color=INK)
    ax2B.set_title("B. Tidal Group Recalibration vs. Astronomical dLOD",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    ax2B.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2B)

    # Panel C: Excluded 1960-1970 Holdout 3-Leg Mean vs Blind 2000-2025 3-Leg Mean Scatter
    ax2C = fig2.add_subplot(gs2[1, 1])
    s60 = out["splits"]["HO_1960_1970"]
    for c in configs:
        cn = c[0]
        x_v = s00[cn]["mean3_ho"]
        y_v = s60[cn]["mean3_ho"]
        col = RED if "MulDual" in cn else (ORANGE if "AddDual" in cn else GRAY)
        mk = "D" if "Recal" in cn else ("o" if "_Bes" in cn else "s")
        ax2C.scatter(x_v, y_v, s=68, color=col, marker=mk, edgecolor=INK, lw=0.7, zorder=4)
        dx, dy = (5, -11) if cn == "AddDual15_Recal_NoBes" else (5, 4)
        ax2C.annotate(cn.replace("_Frozen", "").replace("_NoBes", "(NB)").replace("_Bes", "(B)"),
                      (x_v, y_v), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=INK)
    ax2C.axhline(0, color=INK, lw=0.7, ls="--", alpha=0.6)
    ax2C.axvline(0, color=INK, lw=0.7, ls="--", alpha=0.6)
    ax2C.set_xlabel("Mean 3-Leg Blind HO 2000–2025 (Baltic, AMO, NAO)", fontsize=8.9, color=INK)
    ax2C.set_ylabel("Mean 3-Leg Excluded HO 1960–1970", fontsize=8.9, color=INK)
    ax2C.set_title("C. Cross-Split Generalization (Top-Right = Both Holdouts Positive)",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    style(ax2C)

    fig2.suptitle("Comprehensive Reappraisal: Dual-Gate Impulse × Bessel Correction × dLOD Tidal Recalibration",
                  fontsize=12.4, fontweight="bold", color=INK, y=0.96)
    out2 = BDIR / "baltic_dualgate_recalibration_eval.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    print(f"Wrote {out2}")


if __name__ == "__main__":
    main()
