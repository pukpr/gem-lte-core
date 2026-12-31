#!/usr/bin/env python3
"""
Residual Spectral Decomposition & Refinement Path Audit on Exact Ada SOI (0.750 & 0.768)
========================================================================================
Inspects the exact residuals e_0750(t) (baseline 7-winding Exact Ada) and e_0768(t)
(+ MATHIEU_ANN + IR=-0.20, lag=2) across 1883.7-2017.4 (N=1606) to test 6 candidate
refinement paths — scoring EVERY path on BOTH Full r and Strict Blind 1940-1970 CV:
  1. Temporal PSD vs AR(1) red-noise null (checking QBO 2.37y, TBO 2.0y, Chandler 1.185y,
     annual sidebands, nodal 18.6y/9.3y, solar 11y)
  2. Post-winding causal FIR/oceanic-memory kernel h(tau)*M(t-tau) (tau=0..9)
  3. Post-winding ENSO skewness / Volterra nonlinearity (M^2, M^3, M*M(t-lag))
  4. Manifold-velocity / recharge-discharge hysteresis (dR/dt, M*dR/dt, sign(dR/dt))
  5. Orthogonal 2nd tidal channel (MLR Draconic-monthly manifold D_MLR)
  6. Unmodeled R-space winding spectrum k in [0.1, 80] cyc/R (with split-half & CV40 check)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, integrate_mlr_leaky, build_winding_X
)

OUT_JSON = STUDY_DIR / "audit_soi_residual_paths.json"
OUT_PNG = STUDY_DIR / "audit_soi_residual_paths.png"


def eval_feature_addition(base_X, extra_X, y, tr, cv, ridge=1e-6):
    X = np.column_stack([base_X, extra_X]) if extra_X is not None else base_X
    XtX_a = X.T @ X + ridge * np.eye(X.shape[1])
    b_a = np.linalg.solve(XtX_a, X.T @ y)
    p_a = X @ b_a

    XtX_t = X[tr].T @ X[tr] + ridge * np.eye(X.shape[1])
    b_t = np.linalg.solve(XtX_t, X[tr].T @ y[tr])
    p_t = X @ b_t
    return {
        "full_r": round(corr(y, p_a), 4),
        "sse": round(float(np.sum((y - p_a) ** 2)), 1),
        "tr_r": round(corr(y[tr], p_t[tr]), 4),
        "cv40_r": round(corr(y[cv], p_t[cv]), 4),
        "p_all": p_a,
        "p_tr": p_t,
    }


def main():
    arr = np.loadtxt(ADA_DIR / "lte_results.csv", delimiter=",")
    t_all, m_all, g_all, f_all = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    ms = (t_all > 1883.66) & (t_all < 2017.46)
    idx = np.where(ms)[0]
    t, y, m0 = t_all[ms], g_all[ms], m_all[ms]
    R = f_all[idx - 3]
    dR = f_all[idx - 3] - f_all[idx - 4]  # backward 1-mo manifold velocity
    dR_ann = f_all[idx - 3] - f_all[np.maximum(idx - 15, 0)]  # 12-mo manifold trend

    cv = (t > 1940.0) & (t < 1970.0)
    tr = ~cv

    ada_w = json.loads((ADA_DIR / "lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # Base 0: Exact Ada 7-winding design matrix (16 cols -> 0.7501)
    X_0750 = build_winding_X(R, ada_k7)
    r0 = eval_feature_addition(X_0750, None, y, tr, cv)
    e0 = y - r0["p_all"]

    # Base 1: Exact Ada + MATHIEU_ANN + IR=-0.20, lag=2 (0.7680!)
    # Construct exact M_base(t), M_base(t-2), and Mathieu annual modulation
    R_full_lag3 = np.zeros_like(f_all)
    R_full_lag3[3:] = f_all[:-3]
    R_full_lag3[:3] = f_all[0]
    X_full = build_winding_X(R_full_lag3, ada_k7)
    # Use training-only M_base for strict CV honesty!
    b_m_tr = np.linalg.lstsq(X_full[idx][tr], y[tr], rcond=None)[0]
    m_base_tr = X_full @ b_m_tr
    b_m_all = np.linalg.lstsq(X_full[idx], y, rcond=None)[0]
    m_base_all = X_full @ b_m_all

    # Build MATHIEU_ANN + IR_LAG=2 columns on X_0750
    c1_ann = np.cos(2.0 * np.pi * t)
    s1_ann = np.sin(2.0 * np.pi * t)
    c2_ann = np.cos(4.0 * np.pi * t)
    s2_ann = np.sin(4.0 * np.pi * t)

    def make_mathieu_ir(m_series):
        m_t = m_series[idx]
        m_lag2 = m_series[idx - 2]
        return np.column_stack([m_t * c1_ann, m_t * s1_ann, m_lag2])

    # Evaluate 0.7680 baseline honestly (using m_base_tr for CV, m_base_all for full)
    X_0768_all = np.column_stack([X_0750, make_mathieu_ir(m_base_all)])
    X_0768_tr  = np.column_stack([X_0750, make_mathieu_ir(m_base_tr)])
    b_68_a = np.linalg.lstsq(X_0768_all, y, rcond=None)[0]
    p_68_a = X_0768_all @ b_68_a
    b_68_t = np.linalg.lstsq(X_0768_tr[tr], y[tr], rcond=None)[0]
    p_68_t = X_0768_tr @ b_68_t
    e68 = y - p_68_a

    print("=== BASELINES (1883.7-2017.4, N=1606, Strict 1940-1970 Blind CV) ===")
    print(f"  B0. Exact Ada 7w (0.750)        : Full={r0['full_r']:.4f} (SSE={r0['sse']:6.1f}) | Tr={r0['tr_r']:.4f} | Blind CV40={r0['cv40_r']:.4f}")
    print(f"  B1. +MATHIEU_ANN + IR(lag=2)    : Full={corr(y, p_68_a):.4f} (SSE={np.sum(e68**2):6.1f}) | Tr={corr(y[tr], p_68_t[tr]):.4f} | Blind CV40={corr(y[cv], p_68_t[cv]):.4f}")

    # =========================================================================
    # 1. TEMPORAL SPECTRAL DECOMPOSITION OF e68(t) VS AR(1) / AR(2) RED-NOISE NULL
    # =========================================================================
    N = len(e68)
    ec = e68 - np.mean(e68)
    # Fit AR(1) and AR(2) to e68
    rho1 = float(np.corrcoef(ec[:-1], ec[1:])[0, 1])
    rho2 = float(np.corrcoef(ec[:-2], ec[2:])[0, 1])
    # Yule-Walker AR(2)
    A_yw = np.array([[1.0, rho1], [rho1, 1.0]])
    phi1, phi2 = np.linalg.solve(A_yw, np.array([rho1, rho2]))
    sig_e = float(np.std(ec[2:] - phi1 * ec[1:-1] - phi2 * ec[:-2]))
    print(f"\n=== 1. RESIDUAL e_0768 MEMORY & SPECTRAL ANATOMY ===")
    print(f"  std(e68)={np.std(ec):.4f} | AR(1) rho1={rho1:+.4f}, rho2={rho2:+.4f} | AR(2) phi1={phi1:+.4f}, phi2={phi2:+.4f} (sigma_innov={sig_e:.4f})")

    freqs = np.fft.rfftfreq(N, d=1.0 / 12.0)
    psd_e0 = (np.abs(np.fft.rfft(e0 - np.mean(e0))) ** 2) / N
    psd_e68 = (np.abs(np.fft.rfft(ec)) ** 2) / N

    # Theoretical AR(2) PSD: sigma^2 / |1 - phi1*e^{-iw} - phi2*e^{-2iw}|^2
    omega = 2.0 * np.pi * freqs / 12.0
    denom_ar2 = np.abs(1.0 - phi1 * np.exp(-1j * omega) - phi2 * np.exp(-2j * omega)) ** 2
    psd_ar2 = (sig_e ** 2) / denom_ar2
    # 95% and 99% chi2(2)/2 thresholds above AR(2) null: *2.996 (p95), *4.605 (p99), Bonferroni *ln(N/2)~6.7
    ratio_ar2 = psd_e68 / psd_ar2
    # Exclude DC
    valid_f = freqs > 0.02
    top_idx = np.argsort(ratio_ar2[valid_f])[::-1][:12]
    f_val = freqs[valid_f]
    r_val = ratio_ar2[valid_f]
    p_val = psd_e68[valid_f]

    print("  Top 12 spectral peaks of e_0768 ABOVE AR(2) red-noise null (p99=4.61, Bonf_0.05=9.7):")
    top_peaks = []
    for k_i in top_idx:
        ff = float(f_val[k_i])
        per = 1.0 / ff
        rat = float(r_val[k_i])
        # Check split-half phase consistency (1883-1950 vs 1950-2017)
        h1 = t < 1950.5
        h2 = ~h1
        c_h1 = np.dot(ec[h1], np.exp(-1j * 2 * np.pi * ff * t[h1])) / h1.sum()
        c_h2 = np.dot(ec[h2], np.exp(-1j * 2 * np.pi * ff * t[h2])) / h2.sum()
        dphi = float(np.degrees(np.angle(c_h1 * np.conj(c_h2))))
        top_peaks.append({"freq_cpy": round(ff, 4), "period_yr": round(per, 3), "ratio_ar2": round(rat, 2), "dphi_halves_deg": round(dphi, 1)})
        print(f"    f={ff:6.4f} cpy (T={per:6.3f} yr) | PSD/AR2={rat:5.2f} | half-split Δφ={dphi:+6.1f}°")

    # =========================================================================
    # 2. TEST ALL 6 REFINEMENT PATHS ON TOP OF B1 (0.7680), STRICT 1940-70 CV!
    # =========================================================================
    # Load MLR Draconic manifold D_MLR for Path 5
    ep = load_ephemeris_grid()
    D_mlr_grid = integrate_mlr_leaky(ep["t"], ep["O_Drac_MLR"], imp_stride=3, scale_to_mlr=True)
    D_mlr = np.interp(t, ep["t"], D_mlr_grid)
    k_mlr_base = 134.62 / (2.0 * np.pi)

    def test_path(name, extra_all, extra_tr):
        Xa = np.column_stack([X_0768_all, extra_all])
        Xt = np.column_stack([X_0768_tr,  extra_tr])
        ba = np.linalg.solve(Xa.T @ Xa + 1e-6 * np.eye(Xa.shape[1]), Xa.T @ y)
        pa = Xa @ ba
        bt = np.linalg.solve(Xt[tr].T @ Xt[tr] + 1e-6 * np.eye(Xt.shape[1]), Xt[tr].T @ y[tr])
        pt = Xt @ bt
        rec = {
            "name": name,
            "add_dof": extra_all.shape[1],
            "full_r": round(corr(y, pa), 4),
            "sse": round(float(np.sum((y - pa) ** 2)), 1),
            "tr_r": round(corr(y[tr], pt[tr]), 4),
            "cv40_r": round(corr(y[cv], pt[cv]), 4),
            "delta_cv40": round(corr(y[cv], pt[cv]) - corr(y[cv], p_68_t[cv]), 4),
        }
        return rec, pa

    # Path 2: Causal Oceanic Memory FIR Kernel on M(t-tau), tau=1,3,4,5,6 (lag=2 already in B1)
    fir_a = np.column_stack([m_base_all[idx - lag] for lag in (1, 3, 4, 5, 6)])
    fir_t = np.column_stack([m_base_tr[idx - lag]  for lag in (1, 3, 4, 5, 6)])

    # Path 2b: Seasonal Mathieu on M(t-2) + Semiannual Mathieu (2*cpy)
    seas_a = np.column_stack([m_base_all[idx - 2] * c1_ann, m_base_all[idx - 2] * s1_ann,
                              m_base_all[idx] * c2_ann, m_base_all[idx] * s2_ann])
    seas_t = np.column_stack([m_base_tr[idx - 2] * c1_ann, m_base_tr[idx - 2] * s1_ann,
                              m_base_tr[idx] * c2_ann, m_base_tr[idx] * s2_ann])

    # Path 3: Post-Winding ENSO Skewness / Volterra Nonlinearity (M^2, M^3, M*M(t-2))
    volt_a = np.column_stack([m_base_all[idx] ** 2, m_base_all[idx] ** 3, m_base_all[idx] * m_base_all[idx - 2]])
    volt_t = np.column_stack([m_base_tr[idx] ** 2,  m_base_tr[idx] ** 3,  m_base_tr[idx] * m_base_tr[idx - 2]])

    # Path 4: Manifold-Velocity / Recharge-Discharge Hysteresis (dR, dR_ann, M*dR, M*dR_ann)
    hyst_a = np.column_stack([dR, dR_ann, m_base_all[idx] * dR, m_base_all[idx] * dR_ann])
    hyst_t = np.column_stack([dR, dR_ann, m_base_tr[idx] * dR,  m_base_tr[idx] * dR_ann])

    # Path 5: Orthogonal 2nd Tidal Channel (MLR Draconic-Monthly D_MLR, 1st & 3rd harmonics)
    drac_X = np.column_stack([D_mlr, np.sin(2 * np.pi * k_mlr_base * D_mlr), np.cos(2 * np.pi * k_mlr_base * D_mlr),
                              np.sin(2 * np.pi * 3 * k_mlr_base * D_mlr), np.cos(2 * np.pi * 3 * k_mlr_base * D_mlr)])

    # Path 5b: Direct QBO (2.37 yr) + TBO (2.0 yr) + Chandler (1.185 yr) + Nodal (18.6 yr) temporal lines
    lines_X = np.column_stack([
        np.cos(2 * np.pi * (1.0 / 2.367) * t), np.sin(2 * np.pi * (1.0 / 2.367) * t),
        np.cos(2 * np.pi * 0.50 * t),          np.sin(2 * np.pi * 0.50 * t),
        np.cos(2 * np.pi * 0.844 * t),         np.sin(2 * np.pi * 0.844 * t),
        np.cos(2 * np.pi * 0.05376 * t),       np.sin(2 * np.pi * 0.05376 * t),
    ])

    # Path 6: Best R-space residual winding k_new selected STRICTLY on training set (~1940-1970)!
    k_grid = np.linspace(0.2, 65.0, 1200)
    r_spec_tr = np.zeros_like(k_grid)
    r_spec_cv = np.zeros_like(k_grid)
    e68_tr_vec = y[tr] - p_68_t[tr]
    e68_cv_vec = y[cv] - p_68_t[cv]
    for ki, kk in enumerate(k_grid):
        Xk = np.column_stack([np.sin(2 * np.pi * kk * R), np.cos(2 * np.pi * kk * R)])
        bk = np.linalg.lstsq(Xk[tr], e68_tr_vec, rcond=None)[0]
        r_spec_tr[ki] = corr(Xk[tr] @ bk, e68_tr_vec)
        r_spec_cv[ki] = corr(Xk[cv] @ bk, e68_cv_vec)
    k_best = float(k_grid[int(np.argmax(r_spec_tr))])
    kbest_X = np.column_stack([np.sin(2 * np.pi * k_best * R), np.cos(2 * np.pi * k_best * R)])

    # Path 7: Combined winners (FIR + Seasonal + Volterra + Hysteresis)
    comb_a = np.column_stack([fir_a, seas_a, volt_a, hyst_a])
    comb_t = np.column_stack([fir_t, seas_t, volt_t, hyst_t])

    print("\n=== 2. REFINEMENT PATH AUDIT ON TOP OF B1 (0.7680 BASELINE) ===")
    base_cv = round(corr(y[cv], p_68_t[cv]), 4)
    print(f"{'Candidate Path (+ on top of B1 0.7680)':46s} | {'+DOF':>4s} | {'Full r':>6s} {'SSE':>6s} | {'Tr r':>6s} {'CV40':>6s} {'ΔCV40':>7s}")
    print("-" * 96)
    print(f"{'B1. Baseline (+MATHIEU_ANN + IR lag=2)':46s} | {0:4d} | {corr(y, p_68_a):6.4f} {np.sum(e68**2):6.1f} | {corr(y[tr], p_68_t[tr]):6.4f} {base_cv:6.4f}  +0.000")

    path_rows = []
    for pname, ea, et in [
        ("P2a. Causal Oceanic FIR Kernel (lags 1,3..6)",  fir_a,   fir_t),
        ("P2b. Lagged + Semiannual Mathieu (4 cols)",     seas_a,  seas_t),
        ("P3.  ENSO Skewness/Volterra (M^2, M^3, M*M-2)", volt_a,  volt_t),
        ("P4.  Manifold Hysteresis (dR, dR_12m, M*dR)",   hyst_a,  hyst_t),
        ("P5a. Orthogonal 2nd Channel (MLR Draconic)",    drac_X,  drac_X),
        ("P5b. Temporal Lines (QBO, TBO, CW, 18.6y)",     lines_X, lines_X),
        (f"P6.  Best Residual Winding (k={k_best:.2f})",  kbest_X, kbest_X),
        ("P7.  Combined (FIR + Seas + Volterra + Hyst)",  comb_a,  comb_t),
    ]:
        rec, _ = test_path(pname, ea, et)
        path_rows.append(rec)
        print(f"{rec['name']:46s} | {rec['add_dof']:4d} | {rec['full_r']:6.4f} {rec['sse']:6.1f} | {rec['tr_r']:6.4f} {rec['cv40_r']:6.4f} {rec['delta_cv40']:+7.4f}")

    OUT_JSON.write_text(json.dumps({
        "b0_exact_ada": {k: v for k, v in r0.items() if k not in ("p_all", "p_tr")},
        "b1_mathieu_ir": {"full_r": round(corr(y, p_68_a), 4), "sse": round(float(np.sum(e68 ** 2)), 1),
                          "tr_r": round(corr(y[tr], p_68_t[tr]), 4), "cv40_r": base_cv},
        "residual_ar2": {"rho1": round(rho1, 4), "rho2": round(rho2, 4), "phi1": round(float(phi1), 4), "phi2": round(float(phi2), 4)},
        "top_spectral_peaks": top_peaks,
        "best_residual_k": round(k_best, 3),
        "refinement_paths": path_rows,
    }, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Diagnostic Figure ---
    fig = plt.figure(figsize=(15.5, 10.8))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.48, left=0.06, right=0.975, top=0.91, bottom=0.07)
    fig.suptitle(
        "Exact Native Ada SOI Residual Spectral Decomposition & Refinement Path Audit (e_0768 = SOI − Model)",
        fontsize=13.0, fontweight="bold"
    )

    # Panel A: Residual PSD vs AR(2) Red-Noise Null (0 - 2.5 cpy)
    axA = fig.add_subplot(gs[0, 0])
    mf = (freqs > 0.015) & (freqs <= 2.5)
    axA.semilogy(freqs[mf], psd_e0[mf], color="#999999", lw=0.8, alpha=0.65, label="e_0750 PSD (before MATHIEU+IR)")
    axA.semilogy(freqs[mf], psd_e68[mf], color="#1f5aa6", lw=1.1, label="e_0768 PSD (after MATHIEU+IR)")
    axA.semilogy(freqs[mf], psd_ar2[mf], color="#d62728", lw=1.8, label=f"AR(2) Red-Noise Null (φ₁={phi1:+.2f}, φ₂={phi2:+.2f})")
    axA.semilogy(freqs[mf], psd_ar2[mf] * 4.605, color="#d62728", lw=1.0, ls="--", label="AR(2) p=0.01 threshold (×4.61)")
    for f_mark, lbl in [(0.422, "QBO"), (0.50, "TBO"), (0.844, "CW"), (1.0, "Ann"), (2.0, "Semi")]:
        axA.axvline(f_mark, color="#444444", ls=":", lw=0.8, alpha=0.7)
        axA.text(f_mark + 0.02, axA.get_ylim()[1] * 0.55 if axA.get_ylim()[1] > 1 else 20.0, lbl, fontsize=7.2, color="#333333")
    axA.set_xlabel("Frequency (cycles/year)")
    axA.set_ylabel("Power Spectral Density")
    axA.set_title("A. Residual e_0768 Temporal PSD vs. AR(2) Red-Noise Null (0–2.5 cpy)", fontsize=9.8, loc="left")
    axA.legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    axA.grid(True, which="both", alpha=0.25)

    # Panel B: Whitened Ratio PSD(e_0768) / PSD_AR2 (0 - 6.0 cpy)
    axB = fig.add_subplot(gs[0, 1])
    mf6 = freqs > 0.015
    axB.plot(freqs[mf6], ratio_ar2[mf6], color="#1f5aa6", lw=0.85, label="PSD(e_0768) / PSD_AR2")
    axB.axhline(4.605, color="#ff7f0e", ls="--", lw=1.1, label="Pointwise p = 0.01 (×4.61)")
    axB.axhline(9.7, color="#d62728", ls="-", lw=1.2, label="Bonferroni p = 0.05 across 800 bins (×9.7)")
    axB.set_xlabel("Frequency (cycles/year)")
    axB.set_ylabel("Whitened Power Ratio")
    axB.set_xlim(0, 6.0)
    axB.set_ylim(0, max(12.0, float(np.max(ratio_ar2[mf6])) * 1.12))
    axB.set_title("B. AR(2)-Whitened Residual Spectrum (Zero Peaks Exceed Bonferroni 0.05?)", fontsize=9.8, loc="left")
    axB.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: Residual R-Space Winding Spectrum (Train vs Blind CV 1940-1970)
    axC = fig.add_subplot(gs[1, 0])
    axC.plot(k_grid, r_spec_tr, color="#ff9800", lw=1.0, alpha=0.85, label="Train Residual Winding Corr (excl. 1940–70)")
    axC.plot(k_grid, r_spec_cv, color="#1f5aa6", lw=1.0, alpha=0.85, label="Strict Blind CV 1940–70 Corr (same phase)")
    axC.axhline(0, color="#333333", lw=0.6)
    axC.set_xlabel("Manifold Winding Wavenumber k (cycles / R)")
    axC.set_ylabel("Residual Winding Correlation")
    axC.set_title(f"C. Residual e_0768 R-Space Spectrum (Peak Train k={k_best:.2f}, Blind CV={r_spec_cv[int(np.argmax(r_spec_tr))]:+.3f})", fontsize=9.8, loc="left")
    axC.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Refinement Path Audit — Δ(Blind CV 1940-70) & Full r
    axD = fig.add_subplot(gs[1, 1])
    y_pos = np.arange(len(path_rows))
    dcv = [r["delta_cv40"] for r in path_rows]
    cols = ["#2ca02c" if v > 0.002 else ("#d62728" if v < -0.002 else "#7f7f7f") for v in dcv]
    axD.barh(y_pos, dcv, color=cols, edgecolor="#333333", lw=0.5)
    axD.axvline(0, color="#333333", lw=0.8)
    axD.set_yticks(y_pos)
    axD.set_yticklabels([r["name"] for r in path_rows], fontsize=8.0)
    axD.invert_yaxis()
    for i, r in enumerate(path_rows):
        off = 0.001 if r["delta_cv40"] >= 0 else -0.001
        ha = "left" if r["delta_cv40"] >= 0 else "right"
        axD.text(r["delta_cv40"] + off, i, f"{r['delta_cv40']:+.4f} (Full={r['full_r']:.4f})", va="center", ha=ha, fontsize=7.4)
    axD.set_xlabel("Strict Blind 1940–1970 CV Gain Δr over B1 (0.7680)")
    axD.set_xlim(min(dcv) - 0.025, max(dcv) + 0.032)
    axD.set_title("D. Strict Blind 1940–1970 CV Impact of All 6 Refinement Paths", fontsize=9.8, loc="left")
    axD.grid(True, axis="x", alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
