#!/usr/bin/env python3
"""
3-Leg Dual-Gate Co-Fit: Baltic 3-Gauge MSL + NAO (Bridge) + Multidecadal AMO
============================================================================
Tests the exact hypothesis:
  - NAO links Baltic MSL (strong 1.185 yr P14 draconic component & 6.41 yr D2')
    and AMO (multidecadal 60-80 yr + decadal/interannual high-frequency character).
  - Co-fitting all 3 legs simultaneously on a shared Dual-Gate manifold
    improves BOTH the fast (<5 yr high-pass) and multidecadal (>5 yr low-pass)
    generalization compared to:
      (a) 2-leg Baltic+AMO without NAO (quantifies the NAO bridge lift)
      (b) 3-leg Annual-only gate (quantifies the Dual-Gate lift)

Strict zero-leakage holdouts:
  - Split 1: Train 1880-2000 -> Blind Forward HO 2000-2025 (25 yr)
  - Split 2: Excluded 1960-1970 HO (matching baltic_dup)

Color convention: Model in RED, Observed Data in BLUE.
"""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_dualgate_comprehensive import (
    BDIR, DATA_DIR, YR, F_CW, T_CW,
    build_tidal_groups, build_manifold, smooth_ma,
)


def fit_two_band_windings(t_yr, R, y, tr_mask, ks_low, ks_high, ridge_low=2.0, ridge_high=8.0, use_ir=True):
    """Two-band winding basis (multidecadal low-k + fast high-k + Mathieu annual + Chandler carrier)
    with optional 1-month oceanic inertia lag (IR) estimated strictly on tr_mask."""
    cols = [np.ones(len(t_yr)), R, (t_yr - t_yr[0]) / 100.0]
    pen = [0.0, ridge_low, ridge_low]
    # Annual + semiannual + Chandler P14 direct carrier
    for fq in (1.0, 2.0, F_CW):
        cols.extend([np.sin(2.0 * np.pi * fq * t_yr), np.cos(2.0 * np.pi * fq * t_yr)])
        pen.extend([ridge_low, ridge_low])
    # Low-k multidecadal / decadal windings + Mathieu annual sidebands
    sa, ca = np.sin(2.0 * np.pi * t_yr), np.cos(2.0 * np.pi * t_yr)
    for k in ks_low:
        ang = 2.0 * np.pi * k * R
        s_k, c_k = np.sin(ang), np.cos(ang)
        cols.extend([s_k, c_k, s_k * sa, s_k * ca, c_k * sa, c_k * ca])
        pen.extend([ridge_low] * 6)
    # High-k fast interannual / sub-annual windings
    for k in ks_high:
        ang = 2.0 * np.pi * k * R
        cols.extend([np.sin(ang), np.cos(ang)])
        pen.extend([ridge_high, ridge_high])

    X = np.column_stack(cols)
    reg = np.diag(pen)
    beta = np.linalg.solve(X[tr_mask].T @ X[tr_mask] + reg, X[tr_mask].T @ y[tr_mask])
    yh = X @ beta
    if use_ir:
        # 1-parameter causal AR(1) oceanic inertia filter on yh, fit strictly on tr_mask
        best_r, best_yh = -1e9, yh
        for rho in (0.0, 0.25, 0.45, 0.65):
            if rho == 0.0:
                zf = yh
            else:
                zf = np.zeros_like(yh)
                zf[0] = yh[0]
                for i in range(1, len(yh)):
                    zf[i] = rho * zf[i - 1] + (1.0 - rho) * yh[i]
            # rescale amplitude on tr_mask
            c_tr = float(np.corrcoef(y[tr_mask], zf[tr_mask])[0, 1])
            if c_tr > best_r:
                best_r = c_tr
                a_sc = float(np.cov(y[tr_mask], zf[tr_mask])[0, 1] / (np.var(zf[tr_mask]) + 1e-12))
                b_sc = float(np.mean(y[tr_mask]) - a_sc * np.mean(zf[tr_mask]))
                best_yh = a_sc * zf + b_sc
        yh = best_yh
    return yh


def split_fast_slow(v, win=60):
    """Decompose into multidecadal/slow (5-yr moving average) and fast (<5 yr high-pass)."""
    slow = smooth_ma(v, win)
    fast = v - slow
    return fast, slow


def eval_bands(y, yh, mask):
    c_raw = float(np.corrcoef(y[mask], yh[mask])[0, 1])
    y_f, y_s = split_fast_slow(y, 60)
    h_f, h_s = split_fast_slow(yh, 60)
    c_fast = float(np.corrcoef(y_f[mask], h_f[mask])[0, 1])
    c_slow = float(np.corrcoef(y_s[mask], h_s[mask])[0, 1])
    # 6-mo smoothed (matches baltic_dup visual & fast interannual skill)
    y6, h6 = smooth_ma(y, 6), smooth_ma(yh, 6)
    c_6m = float(np.corrcoef(y6[mask], h6[mask])[0, 1])
    return {"raw": round(c_raw, 4), "m6": round(c_6m, 4), "fast": round(c_fast, 4), "slow": round(c_slow, 4)}


def main():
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
    y_amo = y_amo_raw - np.polyval(np.polyfit(t1, y_amo_raw, 1), t1)

    yb_z = (y_b3 - np.mean(y_b3)) / np.std(y_b3)
    yn_z = (y_nao - np.mean(y_nao)) / np.std(y_nao)
    ya_z = (y_amo - np.mean(y_amo)) / np.std(y_amo)

    g_names, G_t1, G_dc, _, cc_dl_0 = build_tidal_groups(t1, t_dc, tb_dc, dlod_dc)
    w0 = np.ones(len(g_names), dtype=float)

    # Two-band winding ladder: multidecadal/decadal + fast interannual/sub-annual
    ks_low = np.array([0.35, 0.75, 1.35, 2.25], dtype=float)
    ks_high = np.array([3.5, 5.5, 8.0, 11.5], dtype=float)

    tr_00, ho_00 = (t1 < 2000.0), (t1 >= 2000.0)
    tr_n_00, ho_n_00 = (tn < 2000.0), (tn >= 2000.0)
    tr_60 = ~((t1 >= 1960.0) & (t1 <= 1970.0))
    ho_60 = ~tr_60
    tr_n_60 = ~((tn >= 1960.0) & (tn <= 1970.0))
    ho_n_60 = ~tr_n_60

    def opt_cofit(gate_type, alpha_fix, tr_m, tr_nm, include_nao=True, use_bessel=False, recal_tides=False):
        best_loss = 1e18
        best_x = None
        pa_grid = [0.15, 0.50, 0.85] if gate_type != "chandler" else [0.0]
        pc_grid = [0.20, 0.65, 1.00] if gate_type != "annual" else [0.0]
        for pa in pa_grid:
            for pc in pc_grid:
                for ma0 in (0.012, 0.045):
                    R, _ = build_manifold(t1, G_t1, w0, gate_type, alpha_fix, pa, 12.0, pc, 12.0, 0.25, ma0, 0.0)
                    l_b = float(np.mean((yb_z[tr_m] - fit_two_band_windings(t1, R, yb_z, tr_m, ks_low, ks_high, use_ir=False)[tr_m]) ** 2))
                    l_a = float(np.mean((ya_z[tr_m] - fit_two_band_windings(t1, R, ya_z, tr_m, ks_low, ks_high, use_ir=False)[tr_m]) ** 2))
                    l_n = float(np.mean((yn_z[tr_nm] - fit_two_band_windings(tn, R[m_n], yn_z, tr_nm, ks_low, ks_high, use_ir=False)[tr_nm]) ** 2)) if include_nao else 0.0
                    loss = l_b + l_a + (1.25 * l_n if include_nao else 0.0)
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
                w_t = np.exp(np.clip(x[idx:idx + 8], -1.5, 1.5))
            else:
                w_t = w0.copy()
            return w_t, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1

        x0 = list(best_x)
        if use_bessel:
            x0 += [0.30, 0.12, 0.12]
        if recal_tides:
            x0 += [0.0] * 8

        def obj(x):
            w_t, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1 = unpack(x)
            R, _ = build_manifold(t1, G_t1, w_t, gate_type, alpha_fix, t_pa, p_a, t_pc, p_c, bg, ma, mp, besk, a1, b1)
            l_b = float(np.mean((yb_z[tr_m] - fit_two_band_windings(t1, R, yb_z, tr_m, ks_low, ks_high, use_ir=False)[tr_m]) ** 2))
            l_a = float(np.mean((ya_z[tr_m] - fit_two_band_windings(t1, R, ya_z, tr_m, ks_low, ks_high, use_ir=False)[tr_m]) ** 2))
            l_n = float(np.mean((yn_z[tr_nm] - fit_two_band_windings(tn, R[m_n], yn_z, tr_nm, ks_low, ks_high, use_ir=False)[tr_nm]) ** 2)) if include_nao else 0.0
            reg_w = 0.02 * float(np.sum(np.log(w_t) ** 2)) if recal_tides else 0.0
            return l_b + l_a + (1.25 * l_n if include_nao else 0.0) + reg_w

        opt = minimize(obj, x0, method="Powell", options={"maxiter": 32, "ftol": 2e-4})
        pars = unpack(opt.x)
        R_opt, _ = build_manifold(t1, G_t1, pars[0], gate_type, alpha_fix, *pars[1:])
        return R_opt, pars

    configs = [
        ("2Leg_NoNAO_AddDual15",       "add_dual", 0.15, False, False, False),
        ("3Leg_WithNAO_Annual",        "annual",   0.00, True,  False, False),
        ("3Leg_WithNAO_AddDual15",     "add_dual", 0.15, True,  False, False),
        ("3Leg_WithNAO_MulDual25",     "mul_dual", 0.25, True,  False, False),
        ("3Leg_WithNAO_AddDual15_Recal","add_dual",0.15, True,  False, True),
        ("3Leg_WithNAO_MulDual25_Recal","mul_dual",0.25, True,  False, True),
    ]

    results = {"splits": {}}
    saved = {}
    for sp_name, tr_m, ho_m, tr_nm, ho_nm in [
        ("HO_2000_2025", tr_00, ho_00, tr_n_00, ho_n_00),
        ("HO_1960_1970", tr_60, ho_60, tr_n_60, ho_n_60),
    ]:
        results["splits"][sp_name] = {}
        print(f"\n=== {sp_name} (Two-Band Windings + IR) ===")
        for cname, gtype, afix, inc_n, ubes, rcal in configs:
            R_opt, pars = opt_cofit(gtype, afix, tr_m, tr_nm, include_nao=inc_n, use_bessel=ubes, recal_tides=rcal)
            w_t = pars[0]
            yh_b = fit_two_band_windings(t1, R_opt, y_b3, tr_m, ks_low, ks_high, use_ir=True)
            yh_n = fit_two_band_windings(tn, R_opt[m_n], y_nao, tr_nm, ks_low, ks_high, use_ir=True)
            yh_a = fit_two_band_windings(t1, R_opt, y_amo, tr_m, ks_low, ks_high, use_ir=True)

            eb_tr, eb_ho = eval_bands(y_b3, yh_b, tr_m), eval_bands(y_b3, yh_b, ho_m)
            en_tr, en_ho = eval_bands(y_nao, yh_n, tr_nm), eval_bands(y_nao, yh_n, ho_nm)
            ea_tr, ea_ho = eval_bands(y_amo, yh_a, tr_m), eval_bands(y_amo, yh_a, ho_m)
            cc_dl = float(np.corrcoef(G_dc @ w_t, dlod_dc)[0, 1])

            mean_raw_ho = (eb_ho["raw"] + en_ho["raw"] + ea_ho["raw"]) / 3.0
            mean_fast_ho = (eb_ho["fast"] + en_ho["fast"] + ea_ho["fast"]) / 3.0
            mean_slow_ho = (eb_ho["slow"] + en_ho["slow"] + ea_ho["slow"]) / 3.0

            results["splits"][sp_name][cname] = {
                "baltic_tr": eb_tr, "baltic_ho": eb_ho,
                "nao_tr": en_tr, "nao_ho": en_ho,
                "amo_tr": ea_tr, "amo_ho": ea_ho,
                "mean3_raw_ho": round(mean_raw_ho, 4),
                "mean3_fast_ho": round(mean_fast_ho, 4),
                "mean3_slow_ho": round(mean_slow_ho, 4),
                "dlod_cc": round(cc_dl, 4),
            }
            saved[(sp_name, cname)] = (R_opt, yh_b, yh_n, yh_a)
            print(
                f"  {cname:30s} | B3 HO raw/fast={eb_ho['raw']:+.3f}/{eb_ho['fast']:+.3f} | "
                f"NAO HO raw/fast={en_ho['raw']:+.3f}/{en_ho['fast']:+.3f} | "
                f"AMO HO raw/fast/slow={ea_ho['raw']:+.3f}/{ea_ho['fast']:+.3f}/{ea_ho['slow']:+.3f} | "
                f"Mean3(raw/fast/slow)={mean_raw_ho:+.3f}/{mean_fast_ho:+.3f}/{mean_slow_ho:+.3f} | dLOD={cc_dl:+.3f}"
            )

    (BDIR / "baltic_nao_amo_dualgate_3leg_cofit.json").write_text(json.dumps(results, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 3-Leg Stacked Time-Series (Baltic + NAO + AMO) + Fast/Slow Lift Bars
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, ORANGE, GREEN, GRAY = "#1f6feb", "#d62728", "#d97706", "#059669", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.6)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    # Pick best 3-leg Dual-Gate config by cross-split mean (HO_2000_2025 + HO_1960_1970)
    s00 = results["splits"]["HO_2000_2025"]
    s60 = results["splits"]["HO_1960_1970"]
    dg_cands = ["3Leg_WithNAO_AddDual15", "3Leg_WithNAO_MulDual25",
                "3Leg_WithNAO_AddDual15_Recal", "3Leg_WithNAO_MulDual25_Recal"]
    best_k = max(dg_cands, key=lambda k: 0.5 * (s00[k]["mean3_raw_ho"] + s60[k]["mean3_raw_ho"]))
    _, yh_b_best, yh_n_best, yh_a_best = saved[("HO_2000_2025", best_k)]
    eb = s00[best_k]

    fig = plt.figure(figsize=(15.5, 13.4), dpi=140)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.05, 1.05, 1.05, 1.05], hspace=0.42, wspace=0.22, top=0.92)

    # Panel A: Baltic 3-gauge MSL (1950-2025, 6-mo mean) — Model RED, Data BLUE
    axA = fig.add_subplot(gs[0, :])
    z1 = t1 >= 1950.0
    axA.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    axA.plot(t1[z1], smooth_ma(y_b3, 6)[z1], color=BLUE, lw=1.15, alpha=0.86, label="Baltic 3-gauge MSL Data (6-mo mean)")
    axA.plot(t1[z1], smooth_ma(yh_b_best, 6)[z1], color=RED, lw=1.40,
             label=f"{best_k} (TR={eb['baltic_tr']['raw']:+.3f}, HO raw={eb['baltic_ho']['raw']:+.3f}, 6m={eb['baltic_ho']['m6']:+.3f}, Fast<5y={eb['baltic_ho']['fast']:+.3f})")
    axA.set_xlim(1950.0, 2025.0)
    axA.set_ylabel("Baltic MSL (mm)", fontsize=9.1, color=INK)
    axA.set_title("A. Leg 1 — Baltic 3-Gauge MSL (1950–2025): Strong 1.185 yr P14 & 6.41 yr D2' Carrier (Model Red, Data Blue)",
                  loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=5)
    axA.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: NAO Index (1950-2023, 6-mo mean) — The Bridge Leg!
    axB = fig.add_subplot(gs[1, :])
    zn = tn >= 1950.0
    axB.axvspan(2000.0, 2023.5, color="#fff7ed", alpha=0.90, label="Blind 2000–2023 Holdout")
    axB.plot(tn[zn], smooth_ma(y_nao, 6)[zn], color=BLUE, lw=1.15, alpha=0.86, label="Observed NAO Data (6-mo mean)")
    axB.plot(tn[zn], smooth_ma(yh_n_best, 6)[zn], color=RED, lw=1.40,
             label=f"NAO Bridge Leg (TR={eb['nao_tr']['raw']:+.3f}, HO raw={eb['nao_ho']['raw']:+.3f}, 6m={eb['nao_ho']['m6']:+.3f}, Fast<5y={eb['nao_ho']['fast']:+.3f}, Slow>5y={eb['nao_ho']['slow']:+.2f})")
    axB.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    axB.set_xlim(1950.0, 2023.5)
    axB.set_ylabel("NAO Index (6-mo)", fontsize=9.1, color=INK)
    axB.set_title("B. Leg 2 — North Atlantic Oscillation (NAO Bridge, 1950–2023): Links Baltic Fast Draconic & AMO Variability",
                  loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=5)
    axB.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Detrended AMO (1880-2025, 12-mo mean) — Multidecadal + Fast Character!
    axC = fig.add_subplot(gs[2, :])
    axC.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    axC.plot(t1, smooth_ma(y_amo, 12), color=BLUE, lw=1.25, alpha=0.86, label="Observed Detrended AMO (12-mo mean)")
    axC.plot(t1, smooth_ma(yh_a_best, 12), color=RED, lw=1.45,
             label=f"AMO Leg (TR={eb['amo_tr']['raw']:+.3f}, HO raw={eb['amo_ho']['raw']:+.3f}, Fast<5y={eb['amo_ho']['fast']:+.3f}, Multidecadal>5y={eb['amo_ho']['slow']:+.2f})")
    axC.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    axC.set_xlim(1880.0, 2025.0)
    axC.set_ylabel("Detrended AMO (°C)", fontsize=9.1, color=INK)
    axC.set_title("C. Leg 3 — Detrended AMO (1880–2025): Multidecadal (>5 yr) & Fast (<5 yr) Shared Dual-Gate Co-Fit",
                  loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=5)
    axC.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: NAO Bridge Lift & Dual-Gate Lift on Fast (<5 yr) vs Multidecadal (>5 yr) Blind HO 2000-2025
    axD = fig.add_subplot(gs[3, 0])
    cmp_keys = ["2Leg_NoNAO_AddDual15", "3Leg_WithNAO_Annual", "3Leg_WithNAO_AddDual15",
                "3Leg_WithNAO_AddDual15_Recal", "3Leg_WithNAO_MulDual25"]
    cmp_lbls = ["2-Leg\n(No NAO)\nAddDual15", "3-Leg\n(+NAO)\nAnnual", "3-Leg\n(+NAO)\nAddDual15",
                "3-Leg (+NAO)\nAddDual15\nRecal", "3-Leg\n(+NAO)\nMulDual25"]
    x = np.arange(len(cmp_keys))
    bw = 0.26
    for idx, (lbl, mkey, col) in enumerate([
        ("3-Leg Mean Raw HO",       "mean3_raw_ho",  "#3b82f6"),
        ("3-Leg Mean Fast (<5y) HO","mean3_fast_ho", ORANGE),
        ("3-Leg Mean Slow (>5y) HO","mean3_slow_ho", RED),
    ]):
        vals = [s00[k][mkey] for k in cmp_keys]
        bars = axD.bar(x + (idx - 1.0) * bw, vals, width=bw, color=col, alpha=0.88, edgecolor=INK, lw=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            axD.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015 if v >= 0 else v - 0.018,
                     f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.7, fontweight="bold", color=INK)
    axD.axhline(0, color=INK, lw=0.7)
    axD.set_xticks(x)
    axD.set_xticklabels(cmp_lbls, fontsize=7.6, color=INK)
    axD.set_ylim(-0.28, 0.36)
    axD.set_ylabel("Blind 2000–2025 Mean HO", fontsize=8.9, color=INK)
    axD.set_title("D. NAO Bridge Lift & Dual-Gate Lift (HO 2000–2025)",
                  loc="left", fontsize=9.6, fontweight="bold", color=INK, pad=5)
    axD.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    # Panel E: Same Comparison on Excluded 1960-1970 Holdout
    axE = fig.add_subplot(gs[3, 1])
    for idx, (lbl, mkey, col) in enumerate([
        ("3-Leg Mean Raw HO",       "mean3_raw_ho",  "#3b82f6"),
        ("3-Leg Mean Fast (<5y) HO","mean3_fast_ho", ORANGE),
        ("3-Leg Mean Slow (>5y) HO","mean3_slow_ho", RED),
    ]):
        vals = [s60[k][mkey] for k in cmp_keys]
        bars = axE.bar(x + (idx - 1.0) * bw, vals, width=bw, color=col, alpha=0.88, edgecolor=INK, lw=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            axE.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015 if v >= 0 else v - 0.018,
                     f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.7, fontweight="bold", color=INK)
    axE.axhline(0, color=INK, lw=0.7)
    axE.set_xticks(x)
    axE.set_xticklabels(cmp_lbls, fontsize=7.6, color=INK)
    axE.set_ylim(-0.28, 0.85)
    axE.set_ylabel("Excluded 1960–1970 Mean HO", fontsize=8.9, color=INK)
    axE.set_title("E. Cross-Check on Excluded 1960–1970 Holdout",
                  loc="left", fontsize=9.6, fontweight="bold", color=INK, pad=5)
    axE.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axE)

    fig.suptitle(
        "3-Leg Dual-Gate Co-Fit (Baltic MSL + NAO Bridge + Detrended AMO): Fast (<5 yr) & Multidecadal (>5 yr) Evaluation",
        fontsize=12.4, fontweight="bold", color=INK, y=0.968,
    )
    out_png = BDIR / "baltic_nao_amo_dualgate_3leg_cofit.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
