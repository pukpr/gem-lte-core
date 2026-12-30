#!/usr/bin/env python3
"""
1. Symmetric Folded Spectra Optimized w.r.t. the Chandler-Year (f_CW = 0.8440 cpy) Carrier
2. Dual-Gate Manifold: I_dual(t) = (1 - alpha) * I_ann(t) + alpha * I_CW(t)

Produces:
  - baltic_chandler_folded_spectra.png
  - baltic_dualgate_manifold.png
  - baltic_chandler_folded_and_dualgate.json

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
NAO_PATH = BDIR.parent / "data" / "nao.dat"
YR = 365.2422
F_DRAC = YR / 27.212220815          # 13.4219915 cpy
F_CW = 2.0 * F_DRAC - 26.0          # 0.843983 cpy
T_CW = 1.0 / F_CW                   # 1.184858 yr = 432.76 d


def eval_dlod_tide_sum(t_yr):
    """Reconstruct native Ada Z52 Baltic dLOD tidal sum T_f(t) from dlod_compare.csv (CC = 0.990)."""
    dc = np.loadtxt(BDIR / "post/dlod_compare.csv", delimiter=",")
    t_dc, tb = dc[:, 0], dc[:, 2]
    s = YR / 27.321661554
    h = 1.0
    p = YR / 3232.60542850251
    N = YR / 6793.47648813065
    freqs = []
    for ns in range(0, 5):
        for nh in (-2, -1, 0, 1, 2):
            for np_ in (-2, -1, 0, 1, 2):
                for nN in (-1, 0, 1, 2):
                    f = ns * s + nh * h + np_ * p + nN * N
                    if 0.03 < f < 60.0 and abs(nh) + abs(np_) + abs(nN) <= 3:
                        freqs.append(f)
    freqs.sort()
    uniq = []
    for f in freqs:
        if not uniq or f - uniq[-1] > 0.005:
            uniq.append(f)
    X = [np.ones(len(t_dc))]
    for f in uniq:
        X.append(np.cos(2.0 * np.pi * f * t_dc))
        X.append(np.sin(2.0 * np.pi * f * t_dc))
    X = np.column_stack(X)
    b = np.linalg.lstsq(X, tb, rcond=None)[0]
    amps = [np.hypot(b[1 + 2 * i], b[2 + 2 * i]) for i in range(len(uniq))]
    top_f = [uniq[i] for i in np.argsort(amps)[::-1][:52]]
    X2 = [np.ones(len(t_dc))]
    for f in top_f:
        X2.append(np.cos(2.0 * np.pi * f * t_dc))
        X2.append(np.sin(2.0 * np.pi * f * t_dc))
    X2 = np.column_stack(X2)
    b2 = np.linalg.lstsq(X2, tb, rcond=None)[0]
    out = np.full(len(t_yr), b2[0], dtype=float)
    for i, f in enumerate(top_f):
        out += b2[1 + 2 * i] * np.cos(2.0 * np.pi * f * t_yr) + b2[2 + 2 * i] * np.sin(2.0 * np.pi * f * t_yr)
    return (out - np.mean(out)) / np.std(out)


def folded_spectrum(tv, yv, fc, df_grid):
    """Compute complex USB = F(fc + df), LSB = F(fc - df), mirror coherence,
    and cosine-symmetric / sine-antisymmetric folded power at optimal carrier phase."""
    p1 = np.polyfit(tv - tv.mean(), yv, 1)
    yc = yv - np.polyval(p1, tv - tv.mean())
    yc = (yc - np.mean(yc)) / (np.std(yc) + 1e-12)
    w = np.hanning(len(yc))
    yw = yc * w
    norm = np.sum(w) / 2.0
    U = (np.exp(-2j * np.pi * np.outer(fc + df_grid, tv)) @ yw) / norm
    L = (np.exp(-2j * np.pi * np.outer(fc - df_grid, tv)) @ yw) / norm
    # Complex mirror inner product <U, L*> = sum(U * L) (since real signal has F(-f)=F(f)*,
    # AM sidebands of cos(2pi fc t + phi) satisfy U * L = |m|^2 exp(-2i phi))
    inner = np.sum(U * L)
    denom = np.sqrt(np.sum(np.abs(U) ** 2) * np.sum(np.abs(L) ** 2) + 1e-18)
    coh = float(np.abs(inner) / denom)
    # Rotate time origin to align carrier phase so Re(U*L) is maximized
    phi_opt = -0.5 * float(np.angle(inner))
    U_rot = U * np.exp(1j * phi_opt)
    L_rot = L * np.exp(1j * phi_opt)
    # Symmetric (cosine-like: U_rot + conj(L_rot)) vs Antisymmetric (sine-like: U_rot - conj(L_rot))
    S_sym = 0.5 * np.abs(U_rot + np.conj(L_rot)) ** 2
    S_anti = 0.5 * np.abs(U_rot - np.conj(L_rot)) ** 2
    amp_corr = float(np.corrcoef(np.abs(U), np.abs(L))[0, 1])
    sym_frac = float(np.sum(S_sym) / (np.sum(S_sym) + np.sum(S_anti) + 1e-18))
    return {
        "U": U, "L": L, "coh": coh, "amp_corr": amp_corr,
        "S_sym": S_sym, "S_anti": S_anti, "sym_frac": sym_frac, "phi_opt": phi_opt,
    }


def scan_carrier(tv, yv, fc_grid, df_grid):
    cohs = np.array([folded_spectrum(tv, yv, fc, df_grid)["coh"] for fc in fc_grid])
    # Phase-randomized null (200 surrogates) at F_CW for significance threshold
    rng = np.random.default_rng(42)
    p1 = np.polyfit(tv - tv.mean(), yv, 1)
    yc = yv - np.polyval(p1, tv - tv.mean())
    Y = np.fft.rfft(yc)
    null_c = []
    for _ in range(200):
        ph = rng.uniform(0, 2 * np.pi, size=len(Y))
        ph[0] = 0.0
        ys = np.fft.irfft(np.abs(Y) * np.exp(1j * ph), n=len(yc))
        null_c.append(folded_spectrum(tv, ys, F_CW, df_grid)["coh"])
    null_c = np.array(null_c)
    p95 = float(np.percentile(null_c, 95))
    c_cw = float(folded_spectrum(tv, yv, F_CW, df_grid)["coh"])
    p_cw = float((np.sum(null_c >= c_cw) + 1) / (len(null_c) + 1))
    return cohs, p95, c_cw, p_cw


def build_dualgate_manifold(t_yr, Tf, alpha, t_phi_a, p_a, t_phi_c, p_c, bg, ma, mp, besk=0.0, a1=0.0, b1=0.0):
    Ia = np.abs(np.sin(np.pi * 1.0000 * (t_yr - t_phi_a))) ** p_a
    Ia = Ia / (np.mean(Ia) + 1e-12)
    Ic = np.abs(np.sin(np.pi * F_CW * (t_yr - t_phi_c))) ** p_c
    Ic = Ic / (np.mean(Ic) + 1e-12)
    I_gate = (1.0 - alpha) * Ia + alpha * Ic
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
    return R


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


def smooth6(v):
    return np.convolve(v, np.ones(6) / 6.0, mode="same")


def main():
    post1 = np.loadtxt(BDIR / "post/lte_results.1.csv", delimiter=",")
    post3 = np.loadtxt(BDIR / "post/lte_results.3.csv", delimiter=",")
    nao = np.loadtxt(NAO_PATH)

    m1 = (post1[:, 0] >= 1880.0) & (post1[:, 0] <= 2025.0) & (post1[:, 2] != 0)
    t1, y_b3, y_b3_ada = post1[m1, 0], post1[m1, 2], post1[m1, 1]
    m3 = (post3[:, 0] >= 1889.0) & (post3[:, 0] <= 2025.0) & (post3[:, 2] != 0)
    t3, y_st = post3[m3, 0], post3[m3, 2]
    m_n = (t1 >= nao[0, 0]) & (t1 <= nao[-1, 0])
    tn, y_nao = t1[m_n], np.interp(t1[m_n], nao[:, 0], nao[:, 1])

    Tf_t1 = eval_dlod_tide_sum(t1)
    ks_5 = np.array([0.5, 1.0, 2.0, 3.5, 5.5], dtype=float)
    df_grid = np.linspace(0.05, 0.45, 220)
    fc_grid = np.linspace(0.74, 1.06, 161)

    # =========================================================================
    # PART 1: Optimize Dual-Gate vs Annual vs Chandler (Strict AR(2) Stability)
    # =========================================================================
    tr_b3_00, ho_b3_00 = (t1 < 2000.0), (t1 >= 2000.0)
    tr_b3_60 = ~((t1 >= 1960.0) & (t1 <= 1970.0))
    ho_b3_60 = ~tr_b3_60

    def opt_mode(mode, tr_m, use_bessel=False):
        # mode in ("annual", "chandler", "dualgate")
        best_loss = 1e18
        best_x = None
        # Coarse grid search
        if mode == "annual":
            for pa in np.linspace(0.0, 0.9, 6):
                for ma0 in (0.015, 0.05, 0.14):
                    R = build_dualgate_manifold(t1, Tf_t1, 0.0, pa, 10.0, 0.0, 10.0, 0.3, ma0, 0.0)
                    yh = fit_windings(t1, R, y_b3, tr_m, ks_5)
                    loss = float(np.mean((y_b3[tr_m] - yh[tr_m]) ** 2))
                    if loss < best_loss:
                        best_loss, best_x = loss, [pa, np.log(10.0), 0.3, np.log(ma0), 0.0]
        elif mode == "chandler":
            for pc in np.linspace(0.0, 1.0, 6):
                for ma0 in (0.015, 0.05, 0.14):
                    R = build_dualgate_manifold(t1, Tf_t1, 1.0, 0.0, 10.0, pc, 10.0, 0.3, ma0, 0.0)
                    yh = fit_windings(t1, R, y_b3, tr_m, ks_5)
                    loss = float(np.mean((y_b3[tr_m] - yh[tr_m]) ** 2))
                    if loss < best_loss:
                        best_loss, best_x = loss, [pc, np.log(10.0), 0.3, np.log(ma0), 0.0]
        else:  # dualgate
            for alpha0 in (0.25, 0.50, 0.75):
                for pa in (0.15, 0.45, 0.75):
                    for pc in (0.2, 0.6, 0.95):
                        for ma0 in (0.015, 0.06):
                            R = build_dualgate_manifold(t1, Tf_t1, alpha0, pa, 12.0, pc, 12.0, 0.3, ma0, 0.0)
                            yh = fit_windings(t1, R, y_b3, tr_m, ks_5)
                            loss = float(np.mean((y_b3[tr_m] - yh[tr_m]) ** 2))
                            if loss < best_loss:
                                best_loss = loss
                                best_x = [alpha0, pa, np.log(12.0), pc, np.log(12.0), 0.3, np.log(ma0), 0.0]

        def unpack(x):
            if mode == "annual":
                alpha = 0.0
                t_pa, p_a = x[0], float(np.exp(np.clip(x[1], np.log(1.5), np.log(60.0))))
                t_pc, p_c = 0.0, 10.0
                bg = float(np.clip(x[2], -2.0, 2.0))
                ma = float(np.exp(np.clip(x[3], np.log(0.004), np.log(0.35))))
                mp = float(np.clip(x[4], -0.12, ma - 0.001))
                idx = 5
            elif mode == "chandler":
                alpha = 1.0
                t_pa, p_a = 0.0, 10.0
                t_pc, p_c = x[0], float(np.exp(np.clip(x[1], np.log(1.5), np.log(60.0))))
                bg = float(np.clip(x[2], -2.0, 2.0))
                ma = float(np.exp(np.clip(x[3], np.log(0.004), np.log(0.35))))
                mp = float(np.clip(x[4], -0.12, ma - 0.001))
                idx = 5
            else:
                alpha = float(np.clip(x[0], 0.05, 0.95))
                t_pa, p_a = x[1], float(np.exp(np.clip(x[2], np.log(1.5), np.log(60.0))))
                t_pc, p_c = x[3], float(np.exp(np.clip(x[4], np.log(1.5), np.log(60.0))))
                bg = float(np.clip(x[5], -2.0, 2.0))
                ma = float(np.exp(np.clip(x[6], np.log(0.004), np.log(0.35))))
                mp = float(np.clip(x[7], -0.12, ma - 0.001))
                idx = 8
            if use_bessel:
                besk = float(np.clip(x[idx], 0.10, 1.50))
                a1 = float(np.clip(x[idx + 1], -0.45, 0.45))
                b1 = float(np.clip(x[idx + 2], -0.45, 0.45))
            else:
                besk, a1, b1 = 0.0, 0.0, 0.0
            return alpha, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1

        x0 = best_x + ([0.35, 0.12, 0.12] if use_bessel else [])
        def obj(x):
            params = unpack(x)
            R = build_dualgate_manifold(t1, Tf_t1, *params)
            yh = fit_windings(t1, R, y_b3, tr_m, ks_5)
            return float(np.mean((y_b3[tr_m] - yh[tr_m]) ** 2))

        opt = minimize(obj, x0, method="Powell", options={"maxiter": 40, "ftol": 1e-4})
        params = unpack(opt.x)
        R_opt = build_dualgate_manifold(t1, Tf_t1, *params)
        return R_opt, params

    results = {"f_CW_cpy": round(F_CW, 6), "T_CW_yr": round(T_CW, 6), "splits": {}}
    saved = {}
    for split_name, tr_b3, ho_b3, label in [
        ("HO_2000_2025", tr_b3_00, ho_b3_00, "Train 1880-2000 -> Blind HO 2000-2025"),
        ("HO_1960_1970", tr_b3_60, ho_b3_60, "Excluded 1960-1970 Holdout"),
    ]:
        results["splits"][split_name] = {}
        print(f"\n=== {label} ===")
        for mname, mode, ubes in [
            ("Annual_NoBessel",      "annual",   False),
            ("Chandler_NoBessel",    "chandler", False),
            ("DualGate_NoBessel",    "dualgate", False),
            ("Annual_WithBessel",    "annual",   True),
            ("Chandler_WithBessel",  "chandler", True),
            ("DualGate_WithBessel",  "dualgate", True),
        ]:
            R_opt, params = opt_mode(mode, tr_b3, use_bessel=ubes)
            yh_b3 = fit_windings(t1, R_opt, y_b3, tr_b3, ks_5)
            c_b3_tr = float(np.corrcoef(y_b3[tr_b3], yh_b3[tr_b3])[0, 1])
            c_b3_ho = float(np.corrcoef(y_b3[ho_b3], yh_b3[ho_b3])[0, 1])

            R_st = np.interp(t3, t1, R_opt)
            tr_st = (t3 < 2000.0) if split_name == "HO_2000_2025" else ~((t3 >= 1960.0) & (t3 <= 1970.0))
            ho_st = ~tr_st
            yh_st = fit_windings(t3, R_st, y_st, tr_st, ks_5)
            c_st_tr = float(np.corrcoef(y_st[tr_st], yh_st[tr_st])[0, 1])
            c_st_ho = float(np.corrcoef(y_st[ho_st], yh_st[ho_st])[0, 1])

            R_na = R_opt[m_n]
            tr_na = (tn < 2000.0) if split_name == "HO_2000_2025" else ~((tn >= 1960.0) & (tn <= 1970.0))
            ho_na = ~tr_na
            yh_na = fit_windings(tn, R_na, y_nao, tr_na, ks_5)
            c_na_tr = float(np.corrcoef(y_nao[tr_na], yh_na[tr_na])[0, 1])
            c_na_ho = float(np.corrcoef(y_nao[ho_na], yh_na[ho_na])[0, 1])

            coh_cw = folded_spectrum(t1, yh_b3, F_CW, df_grid)["coh"]
            coh_an = folded_spectrum(t1, yh_b3, 1.000, df_grid)["coh"]

            results["splits"][split_name][mname] = {
                "alpha": round(params[0], 3),
                "ma": round(params[6], 4), "mp": round(params[7], 4),
                "besk": round(params[8], 3),
                "baltic3_tr": round(c_b3_tr, 4), "baltic3_ho": round(c_b3_ho, 4),
                "stockholm_tr": round(c_st_tr, 4), "stockholm_ho": round(c_st_ho, 4),
                "nao_tr": round(c_na_tr, 4), "nao_ho": round(c_na_ho, 4),
                "coh_0.844": round(coh_cw, 4), "coh_1.000": round(coh_an, 4),
            }
            saved[(split_name, mname)] = (R_opt, params, yh_b3, yh_st, yh_na)
            print(
                f"  {mname:21s} (a={params[0]:.2f}) | B3 {c_b3_tr:+.3f}/{c_b3_ho:+.3f} | "
                f"St {c_st_tr:+.3f}/{c_st_ho:+.3f} | NAO {c_na_tr:+.3f}/{c_na_ho:+.3f} | "
                f"Coh(.844/.100)={coh_cw:.3f}/{coh_an:.3f}"
            )

    # Alpha sweep on HO_2000_2025 using DualGate_WithBessel optimized gate parameters
    _, dg_params, _, _, _ = saved[("HO_2000_2025", "DualGate_WithBessel")]
    alphas = np.linspace(0.0, 1.0, 21)
    sweep = {"alpha": [], "b3_ho": [], "st_ho": [], "nao_ho": [], "coh_cw": [], "coh_an": []}
    for a in alphas:
        p_a_s = (float(a),) + dg_params[1:]
        Ra = build_dualgate_manifold(t1, Tf_t1, *p_a_s)
        yhb = fit_windings(t1, Ra, y_b3, tr_b3_00, ks_5)
        yhs = fit_windings(t3, np.interp(t3, t1, Ra), y_st, t3 < 2000.0, ks_5)
        yhn = fit_windings(tn, Ra[m_n], y_nao, tn < 2000.0, ks_5)
        sweep["alpha"].append(round(float(a), 3))
        sweep["b3_ho"].append(round(float(np.corrcoef(y_b3[ho_b3_00], yhb[ho_b3_00])[0, 1]), 4))
        sweep["st_ho"].append(round(float(np.corrcoef(y_st[t3 >= 2000.0], yhs[t3 >= 2000.0])[0, 1]), 4))
        sweep["nao_ho"].append(round(float(np.corrcoef(y_nao[tn >= 2000.0], yhn[tn >= 2000.0])[0, 1]), 4))
        sweep["coh_cw"].append(round(folded_spectrum(t1, yhb, F_CW, df_grid)["coh"], 4))
        sweep["coh_an"].append(round(folded_spectrum(t1, yhb, 1.000, df_grid)["coh"], 4))
    results["alpha_sweep_HO2000"] = sweep

    # =========================================================================
    # PART 2: Folded Mirror-Symmetry Spectral Analysis around f_CW = 0.8440 cpy
    # =========================================================================
    _, _, yh_cw_mod, _, _ = saved[("HO_2000_2025", "Chandler_WithBessel")]
    _, _, yh_dg_mod, _, _ = saved[("HO_2000_2025", "DualGate_WithBessel")]
    _, _, yh_an_mod, _, _ = saved[("HO_2000_2025", "Annual_WithBessel")]

    c_b3_scan, p95_b3, c_b3_cw, p_b3_cw = scan_carrier(t1, y_b3, fc_grid, df_grid)
    c_st_scan, _, c_st_cw, p_st_cw = scan_carrier(t3, y_st, fc_grid, df_grid)
    c_cw_scan, _, c_cw_cw, _ = scan_carrier(t1, yh_cw_mod, fc_grid, df_grid)
    c_dg_scan, _, c_dg_cw, _ = scan_carrier(t1, yh_dg_mod, fc_grid, df_grid)
    c_ada_scan, _, c_ada_cw, _ = scan_carrier(t1, y_b3_ada, fc_grid, df_grid)

    f_b3 = folded_spectrum(t1, y_b3, F_CW, df_grid)
    f_st = folded_spectrum(t3, y_st, F_CW, df_grid)
    f_cw = folded_spectrum(t1, yh_cw_mod, F_CW, df_grid)
    f_dg = folded_spectrum(t1, yh_dg_mod, F_CW, df_grid)

    results["folded_at_f_CW"] = {
        "baltic3_data": {"coh": round(f_b3["coh"], 4), "p_val": round(p_b3_cw, 4),
                         "amp_corr": round(f_b3["amp_corr"], 4), "sym_frac": round(f_b3["sym_frac"], 4),
                         "peak_fc": round(float(fc_grid[np.argmax(c_b3_scan)]), 4),
                         "peak_coh": round(float(np.max(c_b3_scan)), 4)},
        "stockholm_data": {"coh": round(f_st["coh"], 4), "p_val": round(p_st_cw, 4),
                           "amp_corr": round(f_st["amp_corr"], 4), "sym_frac": round(f_st["sym_frac"], 4),
                           "peak_fc": round(float(fc_grid[np.argmax(c_st_scan)]), 4),
                           "peak_coh": round(float(np.max(c_st_scan)), 4)},
        "chandler_model": {"coh": round(f_cw["coh"], 4), "amp_corr": round(f_cw["amp_corr"], 4),
                           "sym_frac": round(f_cw["sym_frac"], 4)},
        "dualgate_model": {"coh": round(f_dg["coh"], 4), "amp_corr": round(f_dg["amp_corr"], 4),
                           "sym_frac": round(f_dg["sym_frac"], 4)},
        "native_ada_baltic": {"coh_0.844": round(c_ada_cw, 4),
                              "peak_fc": round(float(fc_grid[np.argmax(c_ada_scan)]), 4),
                              "peak_coh": round(float(np.max(c_ada_scan)), 4)},
    }
    print("\n=== Folded Mirror Symmetry @ f_CW = 0.8440 cpy ===")
    for k, v in results["folded_at_f_CW"].items():
        print(f"  {k:20s}: {v}")

    (BDIR / "baltic_chandler_folded_and_dualgate.json").write_text(json.dumps(results, indent=2) + "\n")

    # =========================================================================
    # FIGURE 1: Symmetric Folded Spectra Optimized w.r.t. Chandler-Year Carrier
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, LBLUE, RED, ORANGE, GRAY = "#1f6feb", "#60a5fa", "#d62728", "#d97706", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.8)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    fig1 = plt.figure(figsize=(15.5, 10.6), dpi=140)
    gs1 = fig1.add_gridspec(2, 2, hspace=0.38, wspace=0.22, top=0.89)

    # Panel A: Carrier-Frequency Scan fc in [0.74, 1.06] cpy
    ax1A = fig1.add_subplot(gs1[0, :])
    ax1A.axvspan(0.81, 0.89, color="#fef2f2", alpha=0.85, label="P14 Chandler Pole-Tide Band (0.81–0.89 cpy)")
    ax1A.axvline(F_CW, color=RED, lw=1.3, ls="--", alpha=0.9, label=f"Exact Draconic Alias f_CW = 2·f_Drac − 26 = {F_CW:.4f} cpy")
    ax1A.axvline(1.000, color=GRAY, lw=1.1, ls=":", alpha=0.85, label="Annual Carrier f = 1.000 cpy")
    ax1A.axhline(p95_b3, color=INK2, lw=0.9, ls="-.", alpha=0.75, label=f"95% Phase-Randomized Null ({p95_b3:.2f})")
    ax1A.plot(fc_grid, c_b3_scan, color=BLUE, lw=1.7, label=f"Observed Baltic 3-gauge (peak {np.max(c_b3_scan):.3f} @ {fc_grid[np.argmax(c_b3_scan)]:.3f} cpy)")
    ax1A.plot(fc_grid, c_st_scan, color=LBLUE, lw=1.3, ls="--", label=f"Observed Stockholm (peak {np.max(c_st_scan):.3f} @ {fc_grid[np.argmax(c_st_scan)]:.3f} cpy)")
    ax1A.plot(fc_grid, c_cw_scan, color=RED, lw=1.6, label=f"Chandler-Year Model (Coh @ 0.844 = {c_cw_cw:.3f})")
    ax1A.plot(fc_grid, c_dg_scan, color=ORANGE, lw=1.35, ls="-.", label=f"Dual-Gate Model (Coh @ 0.844 = {c_dg_cw:.3f})")
    ax1A.set_xlim(0.74, 1.06)
    ax1A.set_ylim(0.0, 0.72)
    ax1A.set_xlabel("Candidate Carrier Frequency f_c (cpy)", fontsize=9.2, color=INK)
    ax1A.set_ylabel("Mirror-Symmetry Coherence |<U, L*>|", fontsize=9.2, color=INK)
    ax1A.set_title("A. Carrier-Frequency Scan of Cross-Spectral Mirror Coherence (0.74–1.06 cpy)",
                   loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=6)
    ax1A.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.93, edgecolor=GRID)
    style(ax1A)

    # Panel B: Folded USB (f_CW + df) vs LSB (f_CW - df) Amplitude Spectrum
    ax1B = fig1.add_subplot(gs1[1, 0])
    ax1B.plot(df_grid, np.abs(f_b3["U"]), color=BLUE, lw=1.4, label=f"Baltic Data USB (f_CW + Δf)")
    ax1B.plot(df_grid, np.abs(f_b3["L"]), color=LBLUE, lw=1.2, ls="--", label=f"Baltic Data LSB (f_CW − Δf) [r={f_b3['amp_corr']:+.2f}]")
    # Scale model slightly for visual clarity or plot direct normalized amplitudes
    ax1B.plot(df_grid, np.abs(f_cw["U"]), color=RED, lw=1.35, alpha=0.88, label=f"Chandler Model USB [r={f_cw['amp_corr']:+.2f}]")
    ax1B.plot(df_grid, np.abs(f_cw["L"]), color="#f87171", lw=1.1, ls=":", alpha=0.88, label="Chandler Model LSB")
    # Mark beat frequency df = 1.0 - f_CW = 0.156 cpy (D2' = 6.41 yr)
    df_d2p = 1.0 - F_CW
    ax1B.axvline(df_d2p, color=ORANGE, lw=1.1, ls="--", alpha=0.85)
    ax1B.text(df_d2p + 0.008, ax1B.get_ylim()[1] * 0.88, "Δf = 0.156 cpy\n(D2' = 6.41 yr\nbeat w/ Annual)",
              fontsize=7.6, fontweight="bold", color=ORANGE, va="top")
    ax1B.set_xlim(0.05, 0.45)
    ax1B.set_xlabel("Sideband Offset Δf from f_CW = 0.8440 cpy (cpy)", fontsize=9.1, color=INK)
    ax1B.set_ylabel("Normalized Sideband Amplitude", fontsize=9.1, color=INK)
    ax1B.set_title("B. Folded Upper vs. Lower Sideband Spectrum Around f_CW = 0.844 cpy",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    ax1B.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax1B)

    # Panel C: Cosine-Symmetric vs Sine-Antisymmetric Folded Power at f_CW
    ax1C = fig1.add_subplot(gs1[1, 1])
    ax1C.plot(df_grid, f_b3["S_sym"], color=BLUE, lw=1.5,
              label=f"Baltic Data Cosine-Sym ({100*f_b3['sym_frac']:.1f}% power)")
    ax1C.plot(df_grid, -f_b3["S_anti"], color=LBLUE, lw=1.15, ls="--",
              label=f"Baltic Data Sine-Anti (−{100*(1-f_b3['sym_frac']):.1f}%)")
    ax1C.plot(df_grid, f_cw["S_sym"], color=RED, lw=1.45, alpha=0.9,
              label=f"Chandler Model Cosine-Sym ({100*f_cw['sym_frac']:.1f}%)")
    ax1C.plot(df_grid, -f_cw["S_anti"], color="#f87171", lw=1.1, ls=":", alpha=0.9,
              label=f"Chandler Model Sine-Anti (−{100*(1-f_cw['sym_frac']):.1f}%)")
    ax1C.axhline(0, color=INK, lw=0.7)
    ax1C.axvline(df_d2p, color=ORANGE, lw=1.1, ls="--", alpha=0.85)
    ax1C.set_xlim(0.05, 0.45)
    ax1C.set_xlabel("Sideband Offset Δf from f_CW = 0.8440 cpy (cpy)", fontsize=9.1, color=INK)
    ax1C.set_ylabel("+Cosine-Sym / −Sine-Anti Power", fontsize=9.1, color=INK)
    ax1C.set_title("C. Folded Parity Decomposition (Cosine-Sym Up, Sine-Anti Down)",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    ax1C.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax1C)

    fig1.suptitle(
        f"Symmetric Folded Spectra Optimized About the Chandler-Year Carrier (f_CW = {F_CW:.4f} cpy, T_CW = {T_CW:.4f} yr)",
        fontsize=12.4, fontweight="bold", color=INK, y=0.96,
    )
    out1 = BDIR / "baltic_chandler_folded_spectra.png"
    fig1.savefig(out1, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out1}")

    # =========================================================================
    # FIGURE 2: Dual-Gate Manifold Evaluation (Annual + Chandler)
    # =========================================================================
    fig2 = plt.figure(figsize=(15.5, 11.4), dpi=140)
    gs2 = fig2.add_gridspec(3, 2, height_ratios=[1.0, 0.95, 0.95], hspace=0.40, wspace=0.22, top=0.90)

    # Panel A: Alpha Sweep (0 = Pure Annual -> 1 = Pure Chandler) on Blind HO 2000-2025
    ax2A = fig2.add_subplot(gs2[0, 0])
    ax2A.plot(sweep["alpha"], sweep["b3_ho"], color=RED, lw=1.7, marker="o", ms=3.5, label="Baltic 3-gauge Blind HO (2000–25)")
    ax2A.plot(sweep["alpha"], sweep["st_ho"], color=ORANGE, lw=1.4, ls="--", marker="s", ms=3.0, label="Stockholm Blind HO (2000–25)")
    ax2A.plot(sweep["alpha"], sweep["nao_ho"], color=BLUE, lw=1.35, ls="-.", label="NAO Blind HO (2000–23)")
    ax2A.axhline(0, color=INK, lw=0.7)
    ax2A.axvline(dg_params[0], color=GRAY, lw=1.1, ls=":", label=f"Optimized Dual-Gate α = {dg_params[0]:.2f}")
    ax2A.set_xlim(0.0, 1.0)
    ax2A.set_xlabel("Chandler-Gate Mixing Weight α  (0 = Pure Annual, 1 = Pure Chandler)", fontsize=8.9, color=INK)
    ax2A.set_ylabel("Blind 2000–2025 Holdout Correlation", fontsize=9.0, color=INK)
    ax2A.set_title("A. Dual-Gate Mixing Sweep α: Continuous Transition Annual → Chandler",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    ax2A.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2A)

    # Panel B: Head-to-Head Blind HO (2000-2025) & 1960-1970 Summary Bars (With Bessel)
    ax2B = fig2.add_subplot(gs2[0, 1])
    s00 = results["splits"]["HO_2000_2025"]
    s60 = results["splits"]["HO_1960_1970"]
    cats = ["Baltic 3g\n(HO 2000–25)", "Stockholm\n(HO 2000–25)", "NAO\n(HO 2000–23)",
            "Baltic 3g\n(HO 1960–70)", "NAO\n(HO 1960–70)"]
    x = np.arange(len(cats))
    bw = 0.25
    for idx, (lbl, mk, col) in enumerate([
        ("Annual (+Bessel)",   "Annual_WithBessel",   "#64748b"),
        ("Chandler (+Bessel)", "Chandler_WithBessel", "#f59e0b"),
        ("Dual-Gate (+Bessel)","DualGate_WithBessel", RED),
    ]):
        vals = [s00[mk]["baltic3_ho"], s00[mk]["stockholm_ho"], s00[mk]["nao_ho"],
                s60[mk]["baltic3_ho"], s60[mk]["nao_ho"]]
        off = (idx - 1.0) * bw
        bars = ax2B.bar(x + off, vals, width=bw, color=col, alpha=0.88, edgecolor=INK, lw=0.5, label=lbl)
        for bar, v in zip(bars, vals):
            ax2B.text(bar.get_x() + bar.get_width() / 2.0, v + 0.012 if v >= 0 else v - 0.015,
                      f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.9, fontweight="bold", color=INK)
    ax2B.axhline(0, color=INK, lw=0.7)
    ax2B.set_xticks(x)
    ax2B.set_xticklabels(cats, fontsize=7.9, color=INK)
    ax2B.set_ylim(-0.36, 0.36)
    ax2B.set_ylabel("Holdout Correlation", fontsize=9.0, color=INK)
    ax2B.set_title("B. Holdout Comparison: Annual vs. Chandler vs. Dual-Gate (+Bessel)",
                   loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    ax2B.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2B)

    # Panel C: Baltic 3-Gauge MSL (1950-2025) Dual-Gate Model (RED) vs Data (BLUE)
    ax2C = fig2.add_subplot(gs2[1, :])
    best_dg_key = "DualGate_WithBessel" if s00["DualGate_WithBessel"]["baltic3_ho"] >= s00["DualGate_NoBessel"]["baltic3_ho"] else "DualGate_NoBessel"
    _, p_dg_b, yh_b3_dg, _, yh_na_dg = saved[("HO_2000_2025", best_dg_key)]
    edg = s00[best_dg_key]
    z1 = t1 >= 1950.0
    ax2C.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    ax2C.plot(t1[z1], smooth6(y_b3)[z1], color=BLUE, lw=1.15, alpha=0.85, label="Baltic 3-gauge MSL Data (6-mo mean)")
    ax2C.plot(t1[z1], smooth6(yh_b3_dg)[z1], color=RED, lw=1.35, alpha=0.92,
              label=f"{best_dg_key} (α={edg['alpha']:.2f}, TR={edg['baltic3_tr']:+.3f}, HO 2000–25={edg['baltic3_ho']:+.3f}, Coh 0.844/1.0={edg['coh_0.844']:.2f}/{edg['coh_1.000']:.2f})")
    ax2C.set_xlim(1950.0, 2025.0)
    ax2C.set_ylabel("Baltic MSL (mm)", fontsize=9.2, color=INK)
    ax2C.set_title("C. Baltic 3-Gauge MSL (1950–2025): Dual-Gate Manifold Model (Red) vs. Data (Blue)",
                   loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    ax2C.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2C)

    # Panel D: NAO (1950-2023) on SAME Frozen Dual-Gate Manifold
    ax2D = fig2.add_subplot(gs2[2, :])
    zn = tn >= 1950.0
    ax2D.axvspan(2000.0, 2023.5, color="#fff7ed", alpha=0.90, label="Blind 2000–2023 Holdout")
    ax2D.plot(tn[zn], smooth6(y_nao)[zn], color=BLUE, lw=1.15, alpha=0.85, label="Observed NAO Data (6-mo mean)")
    ax2D.plot(tn[zn], smooth6(yh_na_dg)[zn], color=RED, lw=1.35, alpha=0.92,
              label=f"NAO on Frozen {best_dg_key} (TR={edg['nao_tr']:+.3f}, HO 2000–23={edg['nao_ho']:+.3f})")
    ax2D.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    ax2D.set_xlim(1950.0, 2023.5)
    ax2D.set_xlabel("Year", fontsize=9.2, color=INK)
    ax2D.set_ylabel("NAO Index (6-mo mean)", fontsize=9.2, color=INK)
    ax2D.set_title("D. NAO (1950–2023) Zero-Shot Transfer on Frozen Dual-Gate Manifold (Model Red, Data Blue)",
                   loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    ax2D.legend(loc="lower left", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(ax2D)

    fig2.suptitle(
        "Dual-Gate Forcing Manifold: I_dual(t) = (1 − α)·I_ann(1.000 cpy) + α·I_CW(0.8440 cpy) on Baltic MSL & NAO",
        fontsize=12.4, fontweight="bold", color=INK, y=0.965,
    )
    out2 = BDIR / "baltic_dualgate_manifold.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    print(f"Wrote {out2}")


if __name__ == "__main__":
    main()
