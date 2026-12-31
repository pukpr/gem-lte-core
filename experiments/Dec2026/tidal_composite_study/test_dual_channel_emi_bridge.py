#!/usr/bin/env python3
"""
Dual-Channel Post-FM Test on EMI (ENSO Modoki Index): Bridging SOI and PDO
with Non-Stationary Early-vs-Late Noise Audit & WLS
==========================================================================
Evaluates Channel 1 (Exact Ada Mf R_SOI) + Channel 2 (MLR Draconic D_MLR, +5 DOF)
on unfiltered EMI (1883.7-2018.8, N=1622 months), explicitly addressing non-stationary
early-vs-late noise via:
  1. Era-by-era skill & noise audit: Early (1883.7-1940), Mid/CV (1940-1970), Late (1970-2018.8)
  2. Standard OLS vs Heteroscedastic WLS (down-weighting noisy early pre-1950 era)
  3. Late-Trained (1950-2018.8) -> Blind Early/Mid Hold-Out vs Standard 1940-1970 Blind Hold-Out
  4. 50 PSD-matched Surrogate Null Controls (D_null) for Channel-2 significance on EMI
  5. 3-Index Pacific Bridge (SOI -> EMI -> PDO): Channel-2 variance share & 100% blind
     waveform transfer from the SOI+PDO shared Channel-2 vector onto EMI!
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, integrate_mlr_leaky, build_winding_X
)
from test_dual_channel_soi_pdo_cofit import make_surrogate, lowpass_10yr

OUT_JSON = STUDY_DIR / "dual_channel_emi_bridge.json"
OUT_PNG = STUDY_DIR / "dual_channel_emi_bridge.png"
EMI_DAT = DEC_DIR / "all_index_cw/runs/emi_slow_non_w0_2010/emi.dat"


def fit_wls(X, y, w, ridge=1e-6):
    sw = np.sqrt(w)[:, None]
    Xw = X * sw
    yw = y * np.sqrt(w)
    return np.linalg.solve(Xw.T @ Xw + ridge * np.eye(X.shape[1]), Xw.T @ yw)


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    D_mlr_g = integrate_mlr_leaky(t_g, ep["O_Drac_MLR"], imp_stride=3, scale_to_mlr=True)
    k_mlr_base = 134.62 / (2.0 * np.pi)

    def build_ch2_X(D, harms=(1, 3)):
        cols = [D]
        for h in harms:
            cols.append(np.sin(2.0 * np.pi * h * k_mlr_base * D))
            cols.append(np.cos(2.0 * np.pi * h * k_mlr_base * D))
        return np.column_stack(cols)

    # Load unfiltered EMI (1883.7 - 2018.8)
    emi_raw = np.loadtxt(EMI_DAT)
    m_emi = (emi_raw[:, 0] >= 1883.66) & (emi_raw[:, 0] <= 2018.85)
    t_e = emi_raw[m_emi, 0]
    y_e = emi_raw[m_emi, 1]
    y_e = (y_e - np.mean(y_e)) / np.std(y_e)

    # Era masks
    m_early = t_e < 1940.0
    m_cv40  = (t_e >= 1940.0) & (t_e < 1970.0)
    m_late  = t_e >= 1970.0
    m_tr40  = ~m_cv40
    m_post50 = t_e >= 1950.0
    m_pre50  = ~m_post50

    R_e = np.interp(t_e, t_g, R_ada_g)
    D_e = np.interp(t_e, t_g, D_mlr_g)
    X1_e = build_winding_X(R_e, ada_k7)
    # Add MATHIEU_ANN + IR(lag=2) using training-only base for strict CV honesty
    b1_tr = np.linalg.lstsq(X1_e[m_tr40], y_e[m_tr40], rcond=None)[0]
    m1_tr = X1_e @ b1_tr
    m1_lag2 = np.r_[m1_tr[:2], m1_tr[:-2]]
    X1_math = np.column_stack([X1_e, m1_tr * np.cos(2 * np.pi * t_e), m1_tr * np.sin(2 * np.pi * t_e), m1_lag2])
    X2_e = build_ch2_X(D_e, (1, 3))
    X_dual = np.column_stack([X1_math, X2_e])

    # Non-stationary noise diagnostic: rolling/era variance & high-freq noise of EMI
    dy_e = np.diff(y_e, prepend=y_e[0])
    print("=== 1. EMI NON-STATIONARY NOISE DIAGNOSTIC (EARLY vs MID vs LATE) ===")
    for lbl, mk in [("Early (1883.7-1940)", m_early), ("Mid   (1940-1970)  ", m_cv40), ("Late  (1970-2018.8)", m_late)]:
        print(f"  {lbl}: N={mk.sum():3d} | std(EMI)={np.std(y_e[mk]):.3f} | std(ΔEMI 1-mo)={np.std(dy_e[mk]):.3f}")

    # Smooth heteroscedastic WLS weights (ramping cleanly from 0.25 pre-1920 -> 1.0 post-1960)
    w_wls = 0.25 + 0.75 / (1.0 + np.exp(-(t_e - 1945.0) / 12.0))

    def eval_reg(X, weights=None, tr_mask=m_tr40, cv_mask=m_cv40):
        w = np.ones_like(y_e) if weights is None else weights
        ba = fit_wls(X, y_e, w)
        pa = X @ ba
        bt = fit_wls(X[tr_mask], y_e[tr_mask], w[tr_mask])
        pt = X @ bt
        return {
            "full_r": round(corr(y_e, pa), 4),
            "early_r": round(corr(y_e[m_early], pa[m_early]), 4),
            "mid_r": round(corr(y_e[m_cv40], pa[m_cv40]), 4),
            "late_r": round(corr(y_e[m_late], pa[m_late]), 4),
            "tr_r": round(corr(y_e[tr_mask], pt[tr_mask]), 4),
            "cv_r": round(corr(y_e[cv_mask], pt[cv_mask]), 4),
            "late_cv_r": round(corr(y_e[m_late], pt[m_late]), 4),
            "lp10_r": round(corr(lowpass_10yr(y_e), lowpass_10yr(pa)), 4),
            "pa": pa, "pt": pt, "ba": ba, "bt": bt,
        }

    r_c1_ols   = eval_reg(X1_math, None)
    r_c2_ols   = eval_reg(np.column_stack([np.ones_like(y_e), X2_e]), None)
    r_du_ols   = eval_reg(X_dual, None)
    r_c1_wls   = eval_reg(X1_math, w_wls)
    r_du_wls   = eval_reg(X_dual, w_wls)
    # Late-trained (1950-2018.8 only!) -> Blind Pre-1950 & 1940-1970 evaluation
    r_c1_late  = eval_reg(X1_math, None, tr_mask=m_post50, cv_mask=m_pre50)
    r_du_late  = eval_reg(X_dual,  None, tr_mask=m_post50, cv_mask=m_pre50)

    print("\n=== 2. DUAL-CHANNEL EMI PERFORMANCE (OLS vs HETEROSCEDASTIC WLS vs LATE-TRAINED) ===")
    print(f"{'EMI Model & Weighting':42s} | {'Full':>6s} | {'Early':>6s} {'Mid40':>6s} {'Late70':>6s} | {'BlindCV':>7s} {'ΔCV':>7s} | {'>10y':>6s}")
    print("-" * 102)
    for lbl, rec, base_cv in [
        ("OLS: Ch1 Only (Exact Ada Mf + Math/IR)",  r_c1_ols,  r_c1_ols["cv_r"]),
        ("OLS: Ch2 Only (MLR Draconic H=[1,3])",    r_c2_ols,  r_c1_ols["cv_r"]),
        ("OLS: DUAL Ch1 + Ch2 (+5 DOF)",            r_du_ols,  r_c1_ols["cv_r"]),
        ("WLS: Ch1 Only (down-weight pre-1950)",    r_c1_wls,  r_c1_wls["cv_r"]),
        ("WLS: DUAL Ch1 + Ch2 (+5 DOF)",            r_du_wls,  r_c1_wls["cv_r"]),
        ("Late-Train (1950+): Ch1 -> Blind Pre50",  r_c1_late, r_c1_late["cv_r"]),
        ("Late-Train (1950+): DUAL -> Blind Pre50", r_du_late, r_c1_late["cv_r"]),
    ]:
        dcv = rec["cv_r"] - base_cv
        print(f"{lbl:42s} | {rec['full_r']:6.4f} | {rec['early_r']:6.4f} {rec['mid_r']:6.4f} {rec['late_r']:6.4f} | {rec['cv_r']:7.4f} {dcv:+7.4f} | {rec['lp10_r']:6.4f}")

    # Residual RMS by era (shows non-stationary noise directly!)
    e_du = y_e - r_du_wls["pa"]
    print("\n  Residual std(EMI - Dual_WLS) by era:")
    print(f"    Early (1883-1940): {np.std(e_du[m_early]):.3f} | Mid (1940-70): {np.std(e_du[m_cv40]):.3f} | Late (1970-2018): {np.std(e_du[m_late]):.3f}")

    # Channel-2 variance share on EMI (full and late modern era!)
    n1 = X1_math.shape[1]
    comp1 = X1_math @ r_du_wls["ba"][:n1]
    comp2 = X2_e @ r_du_wls["ba"][n1:]
    var_ch2_all = float(np.var(comp2) / (np.var(comp1) + np.var(comp2)))
    var_ch2_late = float(np.var(comp2[m_late]) / (np.var(comp1[m_late]) + np.var(comp2[m_late])))
    var_ch2_lp = float(np.var(lowpass_10yr(comp2)) / (np.var(lowpass_10yr(comp1)) + np.var(lowpass_10yr(comp2))))

    # Surrogate Null Test (50 phase-randomized D_null manifolds) on BOTH WLS CV40 and Late-era skill!
    null_dcv_ols, null_dcv_wls, null_dlate = [], [], []
    for s_i in range(50):
        D_null_g = make_surrogate(D_mlr_g, seed=2000 + s_i)
        X_null = build_ch2_X(np.interp(t_e, t_g, D_null_g), (1, 3))
        rn_o = eval_reg(np.column_stack([X1_math, X_null]), None)
        rn_w = eval_reg(np.column_stack([X1_math, X_null]), w_wls)
        null_dcv_ols.append(rn_o["cv_r"] - r_c1_ols["cv_r"])
        null_dcv_wls.append(rn_w["cv_r"] - r_c1_wls["cv_r"])
        null_dlate.append(rn_w["late_r"] - r_c1_wls["late_r"])

    dcv_ols = r_du_ols["cv_r"] - r_c1_ols["cv_r"]
    dcv_wls = r_du_wls["cv_r"] - r_c1_wls["cv_r"]
    dlate_wls = r_du_wls["late_r"] - r_c1_wls["late_r"]
    p_cv_ols = float(np.mean(np.array(null_dcv_ols) >= dcv_ols))
    p_cv_wls = float(np.mean(np.array(null_dcv_wls) >= dcv_wls))
    p_late   = float(np.mean(np.array(null_dlate) >= dlate_wls))

    print(f"\n  -> EMI Ch2 variance share: {100*var_ch2_all:.1f}% full, {100*var_ch2_late:.1f}% late (1970+), {100*var_ch2_lp:.1f}% multidecadal (>10y)")
    print(f"  -> Surrogate Null (50 D_null): OLS ΔCV40={dcv_ols:+.4f} (p={p_cv_ols:.3f}) | WLS ΔCV40={dcv_wls:+.4f} (p={p_cv_wls:.3f}) | Late Δr={dlate_wls:+.4f} (p={p_late:.3f})")

    # =========================================================================
    # 3. 3-INDEX PACIFIC BRIDGE (SOI <-> EMI <-> PDO) CHANNEL-2 WAVEFORM ALIGNMENT
    # =========================================================================
    def get_ch2_vec(name, t_lo, t_hi):
        ti, yi = idxs[name]["t"], idxs[name]["y"]
        mk = (ti >= t_lo) & (ti <= t_hi)
        ti, yi = ti[mk], yi[mk]
        tr = ~((ti > 1940.0) & (ti < 1970.0))
        Ri = np.interp(ti, t_g, R_ada_g)
        Di = np.interp(ti, t_g, D_mlr_g)
        X1 = build_winding_X(Ri, ada_k7)
        b1 = np.linalg.lstsq(X1[tr], yi[tr], rcond=None)[0]
        m1 = X1 @ b1
        X1m = np.column_stack([X1, m1 * np.cos(2 * np.pi * ti), m1 * np.sin(2 * np.pi * ti), np.r_[m1[:2], m1[:-2]]])
        bm = np.linalg.lstsq(X1m[tr], yi[tr], rcond=None)[0]
        resid = yi - X1m @ bm
        X2 = build_ch2_X(Di, (1, 3))
        b2 = np.linalg.lstsq(X2[tr], resid[tr], rcond=None)[0]
        return b2

    b2_SOI = get_ch2_vec("SOI", 1883.66, 2017.46)
    b2_PDO = get_ch2_vec("PDO", 1900.0, 2024.0)
    # EMI Channel-2 vector fitted on WLS training set (~1940-70)
    e_emi_c1 = y_e - r_c1_wls["pt"]
    b2_EMI = fit_wls(X2_e[m_tr40], e_emi_c1[m_tr40], w_wls[m_tr40])

    # Evaluate waveforms on EMI's time grid
    w_SOI = X2_e @ b2_SOI
    w_PDO = X2_e @ b2_PDO
    w_EMI = X2_e @ b2_EMI
    r_ES = corr(w_EMI, w_SOI)
    r_EP = corr(w_EMI, w_PDO)
    r_SP = corr(w_SOI, w_PDO)

    # 100% blind transfer of SOI+PDO average Ch2 waveform (+1 scalar) onto EMI!
    w_SP_avg = 0.5 * ((w_SOI / np.std(w_SOI)) + (w_PDO / np.std(w_PDO)))
    r_emi_blind_sp = eval_reg(np.column_stack([X1_math, w_SP_avg]), w_wls)
    r_emi_blind_sp_ols = eval_reg(np.column_stack([X1_math, w_SP_avg]), None)

    print("\n=== 3. 3-INDEX PACIFIC BRIDGE (SOI <-> EMI <-> PDO) ===")
    print(f"  Ch2 Waveform Alignment on D_MLR: r(EMI, SOI) = {r_ES:+.4f} | r(EMI, PDO) = {r_EP:+.4f} | r(SOI, PDO) = {r_SP:+.4f}")
    print(f"  Ch2 Variance Share Progression : SOI = 5.1%  -->  EMI = {100*var_ch2_all:.1f}% (Late {100*var_ch2_late:.1f}%)  -->  PDO = 35.3%")
    print(f"  100% Blind SOI+PDO Ch2 -> EMI (+1 scalar, WLS): Full={r_emi_blind_sp['full_r']:.4f}, Late={r_emi_blind_sp['late_r']:.4f}, Blind CV40={r_emi_blind_sp['cv_r']:.4f} (Δ={r_emi_blind_sp['cv_r']-r_c1_wls['cv_r']:+.4f})")
    print(f"  100% Blind SOI+PDO Ch2 -> EMI (+1 scalar, OLS): Full={r_emi_blind_sp_ols['full_r']:.4f}, Late={r_emi_blind_sp_ols['late_r']:.4f}, Blind CV40={r_emi_blind_sp_ols['cv_r']:.4f} (Δ={r_emi_blind_sp_ols['cv_r']-r_c1_ols['cv_r']:+.4f})")

    summary = {
        "era_noise": {
            "early_std": round(float(np.std(y_e[m_early])), 4),
            "mid_std": round(float(np.std(y_e[m_cv40])), 4),
            "late_std": round(float(np.std(y_e[m_late])), 4),
            "resid_early_std": round(float(np.std(e_du[m_early])), 4),
            "resid_mid_std": round(float(np.std(e_du[m_cv40])), 4),
            "resid_late_std": round(float(np.std(e_du[m_late])), 4),
        },
        "models": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("pa", "pt", "ba", "bt")}
            for k, v in [
                ("ols_ch1", r_c1_ols), ("ols_ch2", r_c2_ols), ("ols_dual", r_du_ols),
                ("wls_ch1", r_c1_wls), ("wls_dual", r_du_wls),
                ("late_ch1", r_c1_late), ("late_dual", r_du_late),
                ("blind_sp_to_emi_wls", r_emi_blind_sp), ("blind_sp_to_emi_ols", r_emi_blind_sp_ols),
            ]
        },
        "ch2_var_share": {
            "full": round(var_ch2_all, 4), "late_1970plus": round(var_ch2_late, 4), "gt10yr": round(var_ch2_lp, 4)
        },
        "surrogate_null": {
            "ols_dcv40": round(dcv_ols, 4), "ols_p": round(p_cv_ols, 4),
            "wls_dcv40": round(dcv_wls, 4), "wls_p": round(p_cv_wls, 4),
            "late_dr": round(dlate_wls, 4), "late_p": round(p_late, 4),
        },
        "bridge_waveform_corr": {
            "emi_vs_soi": round(r_ES, 4), "emi_vs_pdo": round(r_EP, 4), "soi_vs_pdo": round(r_SP, 4)
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2018.8 Interval!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.2], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Dual-Channel Post-FM Model on EMI (ENSO Modoki): Bridging SOI & PDO Under Non-Stationary Early Noise",
        fontsize=12.6, fontweight="bold"
    )

    # Panel A: Era-by-Era Skill (Early vs Mid Blind CV vs Late Modern) — Ch1 vs Dual WLS vs Blind SOI+PDO Transfer
    axA = fig.add_subplot(gs[0, 0])
    eras = ["Early\n(1883–1940)", "Blind CV\n(1940–1970)", "Late Modern\n(1970–2018)", "Full Span\n(1883–2018)"]
    xA = np.arange(len(eras))
    w = 0.25
    v_c1 = [r_c1_wls["early_r"], r_c1_wls["cv_r"], r_c1_wls["late_r"], r_c1_wls["full_r"]]
    v_du = [r_du_wls["early_r"], r_du_wls["cv_r"], r_du_wls["late_r"], r_du_wls["full_r"]]
    v_sp = [r_emi_blind_sp["early_r"], r_emi_blind_sp["cv_r"], r_emi_blind_sp["late_r"], r_emi_blind_sp["full_r"]]
    for oi, (vals, col, lbl) in enumerate([
        (v_c1, "#1f5aa6", "Ch1 Only (Exact Ada Mf, WLS)"),
        (v_du, "#d62728", "Dual Ch1 + Ch2 (+D_MLR, WLS)"),
        (v_sp, "#2ca02c", "Blind SOI+PDO Ch2 Transfer (+1 scalar)"),
    ]):
        bars = axA.bar(xA + (oi - 1) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.2)
    axA.set_xticks(xA)
    axA.set_xticklabels(eras, fontsize=8.3)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(0.0, 0.85)
    axA.set_title("A. EMI Era-by-Era Skill (Early Noise vs. Modern Era) & Dual-Channel Lift", fontsize=9.7, loc="left")
    axA.legend(loc="upper left", fontsize=7.3, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: 3-Index Bridge — Channel-2 Waveforms on D_MLR (SOI vs EMI vs PDO)
    axB = fig.add_subplot(gs[0, 1])
    z = lambda v: (v - np.mean(v)) / np.std(v)
    axB.plot(t_e, z(w_SOI), color="#1f5aa6", lw=1.0, alpha=0.75, label="Ch2 Waveform from SOI")
    axB.plot(t_e, z(w_PDO), color="#2ca02c", lw=1.0, alpha=0.75, ls=":", label=f"Ch2 Waveform from PDO (r_SOI={r_SP:+.2f})")
    axB.plot(t_e, z(w_EMI), color="#d62728", lw=1.15, alpha=0.92,
             label=f"Ch2 Waveform from EMI (r_SOI={r_ES:+.2f}, r_PDO={r_EP:+.2f})")
    axB.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35)
    axB.set_xlim(1883.7, 2018.8)
    axB.set_ylabel("Normalized Ch2 Signal (z)")
    axB.set_title(f"B. Pacific Bridge on D_MLR: Ch2 Variance Share SOI 5% → EMI {100*var_ch2_all:.0f}% → PDO 35%", fontsize=9.6, loc="left")
    axB.legend(loc="upper left", fontsize=7.3, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: Non-Stationary Rolling 10-Yr Residual RMS & Rolling Correlation (Early vs Late)
    axC = fig.add_subplot(gs[1, :])
    win = 120  # 10-yr rolling window
    roll_t, roll_rms, roll_r_c1, roll_r_du = [], [], [], []
    for i in range(win // 2, len(t_e) - win // 2, 3):
        sl = slice(i - win // 2, i + win // 2)
        roll_t.append(t_e[i])
        roll_rms.append(np.std(y_e[sl] - r_du_wls["pa"][sl]))
        roll_r_c1.append(corr(y_e[sl], r_c1_wls["pa"][sl]))
        roll_r_du.append(corr(y_e[sl], r_du_wls["pa"][sl]))
    axC.plot(roll_t, roll_r_c1, color="#1f5aa6", lw=1.4, ls="--", label="10-Yr Rolling r: Ch1 Only (Exact Ada Mf)")
    axC.plot(roll_t, roll_r_du, color="#d62728", lw=2.0, label="10-Yr Rolling r: Dual Ch1 + Ch2 (WLS)")
    axC2 = axC.twinx()
    axC2.plot(roll_t, roll_rms, color="#7f7f7f", lw=1.2, alpha=0.75, label="10-Yr Rolling Residual RMS (right axis)")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axC.set_xlim(1883.7, 2018.8)
    axC.set_ylabel("10-Yr Rolling Correlation r")
    axC2.set_ylabel("Residual RMS (z)", color="#555555")
    axC.set_title("C. Non-Stationary EMI Noise & Skill Evolution (1883.7–2018.8): Rolling Correlation vs. Residual RMS", fontsize=9.8, loc="left")
    lines1, lbls1 = axC.get_legend_handles_labels()
    lines2, lbls2 = axC2.get_legend_handles_labels()
    axC.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval Unfiltered EMI (1883.7-2018.8) — Observed BLUE vs Dual Ch1+Ch2 WLS RED
    axD = fig.add_subplot(gs[2, :])
    axD.plot(t_e, y_e, color="#1f5aa6", lw=0.80, alpha=0.85, label="Observed Unfiltered EMI (z)")
    axD.plot(t_e, r_du_wls["pa"], color="#d62728", lw=1.00, alpha=0.92,
             label=f"Dual Ch1+Ch2 WLS Model: Full={r_du_wls['full_r']:.3f}, Late(1970+)={r_du_wls['late_r']:.3f}, Blind CV(1940–70)={r_du_wls['cv_r']:.3f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axD.set_xlim(1883.7, 2018.8)
    axD.set_xlabel("Year")
    axD.set_ylabel("EMI (z)")
    axD.set_title("D. Full-Interval Unfiltered EMI (1883.7–2018.8): Observed (BLUE) vs. Dual-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
