#!/usr/bin/env python3
"""
1. CW1/CW2 Bleed-Through Audit (Direct f_CW = 0.8440 cpy sinusoid vs. R-space windings)
2. NegEntropy Tidal-Factor Optimization + Homotopic 10-Winding Refinement on Dual-Gate (AddDual15)
   across 3-Leg (Baltic 3-gauge MSL + NAO + Detrended AMO).

Stages evaluated strictly on Train 1880-2000 -> Blind HO 2000-2025 (and Excluded 1960-1970):
  - Stage 0: Fixed 8 windings, Frozen dLOD (previous baseline, Baltic TR ~ 0.34)
  - Stage 1: NegEntropy-optimized tidal factors + top-10 R-space scalogram windings (no homotopy)
  - Stage 2: Homotopic refinement (ridge 4.0 -> 1.0 -> 0.15) of top-10 windings + tidal factors
  - Stage 2 (-CW): Exact same Stage 2 with cw1/cw2 removed (measures CW bleed-through!)
  - Native Ada baltic_dup reference (1960-70 holdout, TR = +0.755)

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


def cw_bleed_audit(t_yr, y, tr_mask, ho_mask, label=""):
    """Exact OLS projection onto direct CW1*sin + CW2*cos at f_CW = 0.8440 cpy."""
    X = np.column_stack([np.ones(len(t_yr)), np.sin(2.0 * np.pi * F_CW * t_yr), np.cos(2.0 * np.pi * F_CW * t_yr)])
    b = np.linalg.lstsq(X[tr_mask], y[tr_mask], rcond=None)[0]
    y_cw = X @ b
    amp = float(np.hypot(b[1], b[2]))
    r_tr = float(np.corrcoef(y[tr_mask], y_cw[tr_mask])[0, 1])
    r_ho = float(np.corrcoef(y[ho_mask], y_cw[ho_mask])[0, 1])
    var_frac_tr = float(np.var(y_cw[tr_mask]) / (np.var(y[tr_mask]) + 1e-12))
    return {"label": label, "cw1": round(float(b[1]), 4), "cw2": round(float(b[2]), 4),
            "amp": round(amp, 4), "r_tr": round(r_tr, 4), "r_ho": round(r_ho, 4),
            "var_pct_tr": round(100.0 * var_frac_tr, 2)}


def r_space_spectrum(R_tr, y_tr, k_grid):
    """Normalized Lomb-like projection power of y_tr onto cos/sin(2*pi*k*R_tr)."""
    yc = y_tr - np.mean(y_tr)
    yc = yc / (np.std(yc) + 1e-12)
    ang = 2.0 * np.pi * np.outer(k_grid, R_tr)
    C = np.cos(ang)
    S = np.sin(ang)
    p = (C @ yc) ** 2 + (S @ yc) ** 2
    p = p / (len(yc) ** 2)
    return p


def negentropy_score(R_tr, y_tr, k_grid):
    """Spectral NegEntropy H_max - H(p) + harmonic-lock bonus (peaks at k and 2k)."""
    p = r_space_spectrum(R_tr, y_tr, k_grid)
    ps = p / (np.sum(p) + 1e-15)
    H = -float(np.sum(ps * np.log(ps + 1e-15)))
    H_max = float(np.log(len(k_grid)))
    negent = H_max - H
    # Harmonic lock: inner product of normalized spectrum with its 2x-frequency stretched version
    p_2k = np.interp(2.0 * k_grid, k_grid, ps, left=0.0, right=0.0)
    harm_bonus = 2.5 * float(np.sum(np.sqrt(ps * p_2k)))
    return negent + harm_bonus, p


def pick_top_k_peaks(k_grid, p, n_peaks=10, min_sep=0.35):
    """Greedy non-maximum suppression peak picker on R-space spectrum."""
    order = np.argsort(p)[::-1]
    chosen = []
    for idx in order:
        kv = float(k_grid[idx])
        if all(abs(kv - c) >= min_sep for c in chosen):
            chosen.append(kv)
            if len(chosen) >= n_peaks:
                break
    return np.array(sorted(chosen), dtype=float)


def fit_k_windings(t_yr, R, y, tr_mask, ks, ridge=0.5, include_cw=True, use_mathieu=True):
    """Fit exact 10-winding + annual/semiannual + optional CW1/CW2 regression on tr_mask."""
    cols = [np.ones(len(t_yr)), R, (t_yr - t_yr[0]) / 100.0, ((t_yr - t_yr[0]) / 100.0) ** 2]
    pen = [0.0, ridge * 0.2, ridge * 0.2, ridge * 0.2]
    # Annual + semiannual
    for fq in (1.0, 2.0):
        cols.extend([np.sin(2.0 * np.pi * fq * t_yr), np.cos(2.0 * np.pi * fq * t_yr)])
        pen.extend([ridge * 0.2, ridge * 0.2])
    # Optional direct CW1/CW2 (exact native Ada definition!)
    cw_idx = None
    if include_cw:
        cw_idx = len(cols)
        cols.extend([np.sin(2.0 * np.pi * F_CW * t_yr), np.cos(2.0 * np.pi * F_CW * t_yr)])
        pen.extend([ridge * 0.2, ridge * 0.2])
    # Windings
    sa, ca = np.sin(2.0 * np.pi * t_yr), np.cos(2.0 * np.pi * t_yr)
    for j, k in enumerate(ks):
        ang = 2.0 * np.pi * k * R
        s_k, c_k = np.sin(ang), np.cos(ang)
        cols.extend([s_k, c_k])
        pen.extend([ridge, ridge])
        if use_mathieu and j < 4:
            cols.extend([s_k * sa, s_k * ca, c_k * sa, c_k * ca])
            pen.extend([ridge * 1.5] * 4)

    X = np.column_stack(cols)
    reg = np.diag(pen)
    beta = np.linalg.solve(X[tr_mask].T @ X[tr_mask] + reg, X[tr_mask].T @ y[tr_mask])
    yh = X @ beta
    cw_coeffs = (float(beta[cw_idx]), float(beta[cw_idx + 1])) if cw_idx is not None else (0.0, 0.0)
    return yh, cw_coeffs


def homotopic_refine_ks(t_yr, R, y, tr_mask, ks_init, ridge_sched=(4.0, 1.0, 0.25), include_cw=True):
    """Homotopic refinement of winding frequencies ks from high-ridge smooth basin to sharp spikes."""
    ks = ks_init.copy()
    for r_val in ridge_sched:
        def loss_k(k_vec):
            k_clip = np.clip(k_vec, 0.08, 18.0)
            yh, _ = fit_k_windings(t_yr, R, y, tr_mask, k_clip, ridge=r_val, include_cw=include_cw)
            return float(np.mean((y[tr_mask] - yh[tr_mask]) ** 2))
        opt = minimize(loss_k, ks, method="Powell", options={"maxiter": 12, "ftol": 5e-4})
        ks = np.clip(opt.x, 0.08, 18.0)
    yh, cw_c = fit_k_windings(t_yr, R, y, tr_mask, ks, ridge=ridge_sched[-1], include_cw=include_cw)
    return ks, yh, cw_c


def main():
    post1 = np.loadtxt(BDIR / "post/lte_results.1.csv", delimiter=",")
    nao = np.loadtxt(DATA_DIR / "nao.dat")
    amo = np.loadtxt(DATA_DIR / "amo_ersst_vo.dat")
    dc = np.loadtxt(BDIR / "post/dlod_compare.csv", delimiter=",")
    t_dc, dlod_dc, tb_dc = dc[:, 0], dc[:, 1], dc[:, 2]

    m1 = (post1[:, 0] >= 1880.0) & (post1[:, 0] <= 2025.0) & (post1[:, 2] != 0)
    t1, y_b3, y_b3_ada = post1[m1, 0], post1[m1, 2], post1[m1, 1]
    m_n = (t1 >= nao[0, 0]) & (t1 <= nao[-1, 0])
    tn, y_nao = t1[m_n], np.interp(t1[m_n], nao[:, 0], nao[:, 1])
    y_amo_raw = np.interp(t1, amo[:, 0], amo[:, 1])
    y_amo = y_amo_raw - np.polyval(np.polyfit(t1, y_amo_raw, 1), t1)

    g_names, G_t1, G_dc, _, cc_dl_0 = build_tidal_groups(t1, t_dc, tb_dc, dlod_dc)
    w0 = np.ones(len(g_names), dtype=float)
    k_grid = np.linspace(0.15, 16.0, 500)

    tr_00, ho_00 = (t1 < 2000.0), (t1 >= 2000.0)
    tr_n_00, ho_n_00 = (tn < 2000.0), (tn >= 2000.0)
    tr_60 = ~((t1 >= 1960.0) & (t1 <= 1970.0))
    ho_60 = ~tr_60
    tr_n_60 = ~((tn >= 1960.0) & (tn <= 1970.0))
    ho_n_60 = ~tr_n_60

    # =========================================================================
    # PART 1: Direct CW1/CW2 Bleed-Through Audit
    # =========================================================================
    print("\n=== 1. DIRECT CW1/CW2 (f_CW = 0.8440 cpy) BLEED-THROUGH AUDIT (Train 1880-2000 -> HO 2000-2025) ===")
    cw_audits = [
        cw_bleed_audit(t1, y_b3, tr_00, ho_00, "Observed Baltic 3-gauge (mm)"),
        cw_bleed_audit(t1, y_b3_ada, tr_00, ho_00, "Native Ada baltic_dup Model (mm)"),
        cw_bleed_audit(tn, y_nao, tr_n_00, ho_n_00, "Observed NAO"),
        cw_bleed_audit(t1, y_amo, tr_00, ho_00, "Observed Detrended AMO (°C)"),
    ]
    for a in cw_audits:
        print(f"  {a['label']:34s}: amp={a['amp']:6.3f} (cw1={a['cw1']:+6.3f}, cw2={a['cw2']:+6.3f}) | "
              f"Var={a['var_pct_tr']:4.2f}% | r TR/HO={a['r_tr']:+.3f}/{a['r_ho']:+.3f}")

    # =========================================================================
    # PART 2: NegEntropy Tidal-Factor Optimization + Homotopic 10-Winding Refinement
    # =========================================================================
    def run_pipeline(tr_m, ho_m, tr_nm, ho_nm, split_label):
        print(f"\n=== 2. NEGENTROPY + HOMOTOPIC REFINEMENT PIPELINE: {split_label} ===")
        # Stage 0: Baseline AddDual15 Frozen dLOD, fixed 8 windings (matches prior run)
        ks_fixed8 = np.array([0.35, 0.75, 1.35, 2.25, 3.5, 5.5, 8.0, 11.5])
        R0, _ = build_manifold(t1, G_t1, w0, "add_dual", 0.15, 0.50, 12.0, 0.65, 12.0, 0.25, 0.015, 0.0)
        yb0, cw0_b = fit_k_windings(t1, R0, y_b3, tr_m, ks_fixed8, ridge=2.0, include_cw=True)
        yn0, _ = fit_k_windings(tn, R0[m_n], y_nao, tr_nm, ks_fixed8, ridge=2.0, include_cw=True)
        ya0, _ = fit_k_windings(t1, R0, y_amo, tr_m, ks_fixed8, ridge=2.0, include_cw=True)

        # Stage 1: NegEntropy optimization of Dual-Gate + 8 Lunar Tidal Group Weights (strictly on Train!)
        def unpack_ne(x):
            alpha = float(np.clip(x[0], 0.05, 0.45))
            t_pa = x[1]
            t_pc = x[2]
            ma = float(np.exp(np.clip(x[3], np.log(0.004), np.log(0.12))))
            bg = float(np.clip(x[4], -1.5, 1.5))
            w_t = np.exp(np.clip(x[5:13], -1.2, 1.2))
            return alpha, t_pa, t_pc, ma, bg, w_t

        def ne_obj(x):
            alpha, t_pa, t_pc, ma, bg, w_t = unpack_ne(x)
            R, _ = build_manifold(t1, G_t1, w_t, "add_dual", alpha, t_pa, 14.0, t_pc, 14.0, bg, ma, 0.0)
            s_b, _ = negentropy_score(R[tr_m], y_b3[tr_m], k_grid)
            s_n, _ = negentropy_score(R[m_n][tr_nm], y_nao[tr_nm], k_grid)
            s_a, _ = negentropy_score(R[tr_m], y_amo[tr_m], k_grid)
            reg_w = 0.08 * float(np.sum(np.log(w_t) ** 2))
            return -(s_b + 0.8 * s_n + 0.8 * s_a) + reg_w

        x0_ne = [0.15, 0.50, 0.65, np.log(0.015), 0.25] + [0.0] * 8
        ne_init = -ne_obj(x0_ne)
        opt_ne = minimize(ne_obj, x0_ne, method="Powell", options={"maxiter": 25, "ftol": 1e-3})
        ne_final = -opt_ne.fun
        alpha_ne, t_pa_ne, t_pc_ne, ma_ne, bg_ne, w_ne = unpack_ne(opt_ne.x)
        R_ne, _ = build_manifold(t1, G_t1, w_ne, "add_dual", alpha_ne, t_pa_ne, 14.0, t_pc_ne, 14.0, bg_ne, ma_ne, 0.0)
        cc_dl_ne = float(np.corrcoef(G_dc @ w_ne, dlod_dc)[0, 1])

        # Peak-pick top-10 windings per leg on R_ne (Train only!)
        _, p_b_ne = negentropy_score(R_ne[tr_m], y_b3[tr_m], k_grid)
        _, p_n_ne = negentropy_score(R_ne[m_n][tr_nm], y_nao[tr_nm], k_grid)
        _, p_a_ne = negentropy_score(R_ne[tr_m], y_amo[tr_m], k_grid)
        ks_b_ne = pick_top_k_peaks(k_grid, p_b_ne, n_peaks=10, min_sep=0.40)
        ks_n_ne = pick_top_k_peaks(k_grid, p_n_ne, n_peaks=10, min_sep=0.40)
        ks_a_ne = pick_top_k_peaks(k_grid, p_a_ne, n_peaks=10, min_sep=0.40)

        yb1, cw1_b = fit_k_windings(t1, R_ne, y_b3, tr_m, ks_b_ne, ridge=0.5, include_cw=True)
        yn1, _ = fit_k_windings(tn, R_ne[m_n], y_nao, tr_nm, ks_n_ne, ridge=0.5, include_cw=True)
        ya1, _ = fit_k_windings(t1, R_ne, y_amo, tr_m, ks_a_ne, ridge=0.5, include_cw=True)

        # Stage 2: Homotopic Winding Refinement (ridge 4.0 -> 1.0 -> 0.20) on R_ne
        ks_b_h, yb2, cw2_b = homotopic_refine_ks(t1, R_ne, y_b3, tr_m, ks_b_ne, (4.0, 1.0, 0.20), include_cw=True)
        ks_n_h, yn2, cw2_n = homotopic_refine_ks(tn, R_ne[m_n], y_nao, tr_nm, ks_n_ne, (4.0, 1.0, 0.20), include_cw=True)
        ks_a_h, ya2, cw2_a = homotopic_refine_ks(t1, R_ne, y_amo, tr_m, ks_a_ne, (4.0, 1.0, 0.20), include_cw=True)

        # Stage 2 (-CW): Exact same refined windings WITH CW1/CW2 REMOVED (measures CW bleed-through!)
        yb2_nocw, _ = fit_k_windings(t1, R_ne, y_b3, tr_m, ks_b_h, ridge=0.20, include_cw=False)
        yn2_nocw, _ = fit_k_windings(tn, R_ne[m_n], y_nao, tr_nm, ks_n_h, ridge=0.20, include_cw=False)
        ya2_nocw, _ = fit_k_windings(t1, R_ne, y_amo, tr_m, ks_a_h, ridge=0.20, include_cw=False)

        # Also check Stage 2 with 6-mo smoothed Baltic (to compare directly with duplicate_4gauge.png!)
        def summ(name, yb, yn, ya, cw_b, dl_r):
            cb_tr, cb_ho = float(np.corrcoef(y_b3[tr_m], yb[tr_m])[0, 1]), float(np.corrcoef(y_b3[ho_m], yb[ho_m])[0, 1])
            cb6_tr = float(np.corrcoef(smooth_ma(y_b3, 6)[tr_m], smooth_ma(yb, 6)[tr_m])[0, 1])
            cb6_ho = float(np.corrcoef(smooth_ma(y_b3, 6)[ho_m], smooth_ma(yb, 6)[ho_m])[0, 1])
            cn_tr, cn_ho = float(np.corrcoef(y_nao[tr_nm], yn[tr_nm])[0, 1]), float(np.corrcoef(y_nao[ho_nm], yn[ho_nm])[0, 1])
            ca_tr, ca_ho = float(np.corrcoef(y_amo[tr_m], ya[tr_m])[0, 1]), float(np.corrcoef(y_amo[ho_m], ya[ho_m])[0, 1])
            print(
                f"  {name:26s} | B3 TR/HO={cb_tr:+.3f}/{cb_ho:+.3f} (6m:{cb6_tr:+.3f}/{cb6_ho:+.3f}) | "
                f"NAO={cn_tr:+.3f}/{cn_ho:+.3f} | AMO={ca_tr:+.3f}/{ca_ho:+.3f} | "
                f"CW_amp={np.hypot(*cw_b):5.2f}mm | dLOD={dl_r:+.3f}"
            )
            return {
                "b3_tr": round(cb_tr, 4), "b3_ho": round(cb_ho, 4),
                "b3_6m_tr": round(cb6_tr, 4), "b3_6m_ho": round(cb6_ho, 4),
                "nao_tr": round(cn_tr, 4), "nao_ho": round(cn_ho, 4),
                "amo_tr": round(ca_tr, 4), "amo_ho": round(ca_ho, 4),
                "cw_amp_b3": round(float(np.hypot(*cw_b)), 3),
                "dlod_cc": round(dl_r, 4),
            }

        print(f"  NegEntropy score: {ne_init:.3f} -> {ne_final:.3f} (alpha={alpha_ne:.2f}, dLOD r={cc_dl_ne:+.3f})")
        res = {
            "ne_init": round(ne_init, 4), "ne_final": round(ne_final, 4),
            "alpha_ne": round(alpha_ne, 3), "dlod_ne": round(cc_dl_ne, 4),
            "w_ne": [round(float(v), 3) for v in w_ne],
            "stages": {
                "S0_Fixed8_Baseline":   summ("S0_Fixed8_Baseline",   yb0, yn0, ya0, cw0_b, cc_dl_0),
                "S1_NegEnt_Top10":      summ("S1_NegEnt_Top10",      yb1, yn1, ya1, cw1_b, cc_dl_ne),
                "S2_Homotopy_10W_CW":   summ("S2_Homotopy_10W_CW",   yb2, yn2, ya2, cw2_b, cc_dl_ne),
                "S2_Homotopy_10W_NoCW": summ("S2_Homotopy_10W_NoCW", yb2_nocw, yn2_nocw, ya2_nocw, (0.0, 0.0), cc_dl_ne),
            },
        }
        return res, (R0, R_ne, p_b_ne, ks_b_h, yb0, yb2, yn2, ya2)

    res_00, art_00 = run_pipeline(tr_00, ho_00, tr_n_00, ho_n_00, "Train 1880-2000 -> Blind HO 2000-2025")
    res_60, art_60 = run_pipeline(tr_60, ho_60, tr_n_60, ho_n_60, "Excluded 1960-1970 Holdout")

    full_out = {"cw_bleed_audit": cw_audits, "HO_2000_2025": res_00, "HO_1960_1970": res_60, "tidal_groups": g_names}
    (BDIR / "baltic_cw_bleed_negentropy_homotopy.json").write_text(json.dumps(full_out, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 4 Panels — R-space NegEntropy Spectrum, Stage Progression TR vs HO,
    #         Baltic MSL 1950-2025 (Homotopy Model RED vs Data BLUE), and AMO/NAO
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, ORANGE, GRAY = "#1f6feb", "#d62728", "#d97706", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.7)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    R0, R_ne, p_b_ne, ks_b_h, yb0, yb2, yn2, ya2 = art_00
    _, p_b_0 = negentropy_score(R0[tr_00], y_b3[tr_00], k_grid)

    fig = plt.figure(figsize=(15.5, 11.4), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.40, wspace=0.22, top=0.90)

    # Panel A: R-Space Winding Spectrum Before (Gray) vs After NegEntropy Tidal Optimization (Red)
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(k_grid, p_b_0 / np.max(p_b_0), color=GRAY, lw=1.1, ls="--", alpha=0.85,
             label=f"Baseline R0 (NegEnt={res_00['ne_init']:.2f})")
    axA.plot(k_grid, p_b_ne / np.max(p_b_ne), color=RED, lw=1.45,
             label=f"NegEntropy-Opt R_ne (NegEnt={res_00['ne_final']:.2f}, α={res_00['alpha_ne']:.2f}, dLOD r={res_00['dlod_ne']:+.2f})")
    for kv in ks_b_h:
        axA.axvline(kv, color=ORANGE, lw=0.75, ls=":", alpha=0.75)
    axA.set_xlim(0.15, 16.0)
    axA.set_xlabel("Manifold Winding Frequency k (cycles / σ_R)", fontsize=9.0, color=INK)
    axA.set_ylabel("Normalized R-Space Power", fontsize=9.0, color=INK)
    axA.set_title("A. NegEntropy Tidal Optimization Sharpens R-Space Winding Spikes",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axA.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: Stage Progression (TR vs Blind HO 2000-2025) & CW1/CW2 Ablation
    axB = fig.add_subplot(gs[0, 1])
    st_keys = ["S0_Fixed8_Baseline", "S1_NegEnt_Top10", "S2_Homotopy_10W_CW", "S2_Homotopy_10W_NoCW"]
    st_lbls = ["S0: Fixed 8W\nBaseline", "S1: NegEnt\nTop-10W", "S2: Homotopy\n10W (+CW)", "S2: Homotopy\n10W (−CW)"]
    x = np.arange(len(st_keys))
    bw = 0.25
    st00 = res_00["stages"]
    for idx, (lbl, mkey, col) in enumerate([
        ("Baltic TR (raw)",      "b3_tr",    "#3b82f6"),
        ("Baltic TR (6-mo)",     "b3_6m_tr", "#1d4ed8"),
        ("Baltic Blind HO (raw)","b3_ho",    RED),
    ]):
        vals = [st00[k][mkey] for k in st_keys]
        bars = axB.bar(x + (idx - 1.0) * bw, vals, width=bw, color=col, alpha=0.88, edgecolor=INK, lw=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            axB.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015 if v >= 0 else v - 0.02,
                     f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.9, fontweight="bold", color=INK)
    axB.axhline(0, color=INK, lw=0.7)
    axB.set_xticks(x)
    axB.set_xticklabels(st_lbls, fontsize=7.8, color=INK)
    axB.set_ylim(-0.22, 0.78)
    axB.set_ylabel("Baltic 3-Gauge Correlation", fontsize=9.0, color=INK)
    axB.set_title("B. Stage Lift (TR vs. Blind HO 2000–25) & CW1/CW2 Ablation",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axB.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Baltic 3-Gauge MSL (1950-2025, 6-mo mean) — S2 Homotopy Model (RED) vs Data (BLUE)
    axC = fig.add_subplot(gs[1, :])
    z1 = t1 >= 1950.0
    s2 = st00["S2_Homotopy_10W_CW"]
    axC.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    axC.plot(t1[z1], smooth_ma(y_b3, 6)[z1], color=BLUE, lw=1.15, alpha=0.86, label="Baltic 3-gauge MSL Data (6-mo mean)")
    axC.plot(t1[z1], smooth_ma(yb2, 6)[z1], color=RED, lw=1.40,
             label=f"S2 NegEnt+Homotopy 10W (TR raw={s2['b3_tr']:+.3f}, 6m={s2['b3_6m_tr']:+.3f}, Blind HO raw={s2['b3_ho']:+.3f}, CW amp={s2['cw_amp_b3']:.1f} mm)")
    axC.set_xlim(1950.0, 2025.0)
    axC.set_ylabel("Baltic MSL (mm)", fontsize=9.1, color=INK)
    axC.set_title("C. Baltic 3-Gauge MSL (1950–2025): NegEntropy + Homotopic 10-Winding Model (Red) vs. Data (Blue)",
                  loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    axC.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: Detrended AMO (1880-2025, 12-mo mean) on SAME NegEntropy+Homotopy Manifold
    axD = fig.add_subplot(gs[2, :])
    axD.axvspan(2000.0, 2025.0, color="#fff7ed", alpha=0.90, label="Blind 2000–2025 Holdout")
    axD.plot(t1, smooth_ma(y_amo, 12), color=BLUE, lw=1.25, alpha=0.86, label="Observed Detrended AMO (12-mo mean)")
    axD.plot(t1, smooth_ma(ya2, 12), color=RED, lw=1.45,
             label=f"AMO on Same NegEnt+Homotopy Manifold (TR={s2['amo_tr']:+.3f}, Blind HO={s2['amo_ho']:+.3f}; NAO TR/HO={s2['nao_tr']:+.3f}/{s2['nao_ho']:+.3f})")
    axD.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    axD.set_xlim(1880.0, 2025.0)
    axD.set_xlabel("Year", fontsize=9.1, color=INK)
    axD.set_ylabel("Detrended AMO (°C)", fontsize=9.1, color=INK)
    axD.set_title("D. Detrended AMO (1880–2025) on Same NegEntropy + Homotopic Dual-Gate Manifold (Model Red, Data Blue)",
                  loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    axD.legend(loc="lower left", ncol=2, fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    fig.suptitle("CW1/CW2 Bleed-Through Audit, NegEntropy Tidal-Factor Screen & Homotopic 10-Winding Refinement",
                 fontsize=12.4, fontweight="bold", color=INK, y=0.965)
    out_png = BDIR / "baltic_cw_bleed_negentropy_homotopy.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
