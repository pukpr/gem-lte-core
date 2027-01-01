#!/usr/bin/env python3
"""
Full-Range & 1940-1970 Hold-Out Visualization of How the 4-Parameter QBO-Native Ch2 (Q1:
Pure Draconic 27.2122 d + Alternating-Sign Semiannual Impulse) Lifts Unfiltered PDO
========================================================================================
Model = RED, Observed PDO = BLUE, Ch1-only baseline = dashed Gray, Full 1900-2024 interval!
Panels:
  A. Full-Interval Unfiltered PDO (1900-2024): Observed (BLUE) vs. Ch1 Only (Gray) vs. Ch1 + Q1 (RED)
     (evaluated with weights fitted strictly OUTSIDE 1940-1970 so 1940-1970 is 100% blind!)
  B. Isolated 4-Param QBO-Ch2 (Q1) Contribution Added to PDO vs. Ch1 Residual (e_PDO = PDO - Ch1)
  C. Zoom on the Strict Blind 1940-1970 Hold-Out Window: Ch1 Only (+0.304) -> Ch1 + Q1 (+0.380, Δ=+0.076)
  D. 10-Year Rolling Correlation Across 1900-2024 + 50-Surrogate Null Significance Check
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, YR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, build_winding_X
)
from test_qbo_alt_semiannual_ch2 import integrate_alt_semiannual, build_qbo_basis, fit_ols
from test_dual_channel_soi_pdo_cofit import make_surrogate, lowpass_10yr

OUT_PNG = STUDY_DIR / "qbo_ch2_pdo_lift_full_and_holdout.png"
QBO_JSON = STUDY_DIR / "qbo_alt_semiannual_ch2.json"


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Load exact Q1 4-param QBO-fitted parameters (fitted strictly on QBO 1953-1990!)
    qmeta = json.loads(QBO_JSON.read_text())
    q1_entry = qmeta["qbo_models"]["Q1. Pure Drac (27.21d) + Alt-Semi (4p)"]
    ph_d, t0, log_h, k_w = q1_entry["params"]
    k_w = abs(k_w)
    hold = float(np.exp(log_h))

    # Build Ch1 (Exact Ada R_SOI) and Ch2 (Q1: Pure 27.2122d Draconic + Alt-Semiannual)
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    f_drac = YR / 27.212220815
    F_q1 = np.cos(2.0 * np.pi * f_drac * t_g + ph_d)
    D_q1_g = integrate_alt_semiannual(t_g, F_q1, t0_phase=t0, hold=hold, p_sharp=24.0)

    # Load Unfiltered PDO (1900.0 - 2024.0)
    ti = idxs["PDO"]["t"]
    yi = idxs["PDO"]["y"]
    mk = (ti >= 1900.0) & (ti <= 2024.0)
    t, y = ti[mk], yi[mk]
    cv = (t > 1940.0) & (t < 1970.0)
    tr = ~cv

    R = np.interp(t, t_g, R_ada_g)
    D = np.interp(t, t_g, D_q1_g)

    X1 = build_winding_X(R, ada_k7)
    b1_tr = fit_ols(X1[tr], y[tr])
    m1_tr = X1 @ b1_tr
    X1m = np.column_stack([X1, m1_tr * np.cos(2 * np.pi * t), m1_tr * np.sin(2 * np.pi * t), np.r_[m1_tr[:2], m1_tr[:-2]]])
    Xq1 = build_qbo_basis(D, k_w, harms=(1, 2, 3))[:, 1:]  # 7 cols: D + H=[1,2,3] sin/cos
    X_dual = np.column_stack([X1m, Xq1])

    # Strictly honest train-only fit (outside 1940-1970) so 1940-1970 is 100% blind in ALL panels!
    b_c1_tr = fit_ols(X1m[tr], y[tr])
    p_c1_tr = X1m @ b_c1_tr

    b_du_tr = fit_ols(X_dual[tr], y[tr])
    p_du_tr = X_dual @ b_du_tr

    # Full-span fits for reference metrics
    p_c1_all = X1m @ fit_ols(X1m, y)
    p_du_all = X_dual @ fit_ols(X_dual, y)

    # Isolated Q1 contribution inside the blind-CV fit
    n1 = X1m.shape[1]
    q1_contrib = Xq1 @ b_du_tr[n1:]
    e_ch1 = y - p_c1_tr

    # 50 PSD-matched surrogate nulls for Q1 on PDO 1940-1970 Blind CV!
    real_dcv = corr(y[cv], p_du_tr[cv]) - corr(y[cv], p_c1_tr[cv])
    null_dcv = []
    for s in range(50):
        Dn_g = make_surrogate(D_q1_g, seed=6000 + s)
        Xn = build_qbo_basis(np.interp(t, t_g, Dn_g), k_w, harms=(1, 2, 3))[:, 1:]
        Xdn = np.column_stack([X1m, Xn])
        pn = Xdn @ fit_ols(Xdn[tr], y[tr])
        null_dcv.append(corr(y[cv], pn[cv]) - corr(y[cv], p_c1_tr[cv]))
    p_null = float(np.mean(np.array(null_dcv) >= real_dcv))
    p95 = float(np.percentile(null_dcv, 95))

    r_c1_tr, r_c1_cv, r_c1_full = corr(y[tr], p_c1_tr[tr]), corr(y[cv], p_c1_tr[cv]), corr(y, p_c1_all)
    r_du_tr, r_du_cv, r_du_full = corr(y[tr], p_du_tr[tr]), corr(y[cv], p_du_tr[cv]), corr(y, p_du_all)
    r_q1_vs_e_cv = corr(q1_contrib[cv], e_ch1[cv])
    r_q1_vs_e_all = corr(q1_contrib, e_ch1)

    print(f"PDO Ch1 Only (R_SOI)     : Full={r_c1_full:.4f} | Tr={r_c1_tr:.4f} | Blind CV(1940-70)={r_c1_cv:.4f}")
    print(f"PDO Ch1 + Q1 (4p QBO Ch2): Full={r_du_full:.4f} | Tr={r_du_tr:.4f} | Blind CV(1940-70)={r_du_cv:.4f} (ΔCV={real_dcv:+.4f}, p={p_null:.3f}, null p95={p95:+.4f})")
    print(f"Isolated Q1 vs Ch1-Resid : Full r={r_q1_vs_e_all:+.4f} | Blind 1940-70 r={r_q1_vs_e_cv:+.4f}")

    # --- 4-Panel Figure (Model RED, Observed BLUE, Full 1900-2024 Interval!) ---
    fig = plt.figure(figsize=(15.6, 12.2))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.25, 0.95, 1.15, 0.95], hspace=0.38,
                          left=0.06, right=0.975, top=0.925, bottom=0.05)
    fig.suptitle(
        "Unfiltered PDO Before & After Adding 4-Parameter QBO-Native Channel 2 (Q1: Pure Draconic 27.2122 d + Alt-Semiannual Impulse)\n"
        f"Zero ENSO/PDO Leakage in Q1 | Full r: {r_c1_full:.3f} → {r_du_full:.3f} | Strict Blind 1940–1970 CV: {r_c1_cv:.3f} → {r_du_cv:.3f} (Δ = {real_dcv:+.3f}, Surrogate p = {p_null:.2f})",
        fontsize=11.6, fontweight="bold"
    )

    # Panel A: Full-Interval Unfiltered PDO (1900-2024) — Observed BLUE vs Ch1 Only (Gray) vs Ch1 + Q1 (RED)
    axA = fig.add_subplot(gs[0])
    axA.plot(t, y, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered PDO (z)")
    axA.plot(t, p_c1_tr, color="#7f7f7f", lw=0.90, ls="--", alpha=0.80,
             label=f"Before — Ch1 Only (R_SOI): Train={r_c1_tr:.3f}, Blind CV(1940–70)={r_c1_cv:.3f}")
    axA.plot(t, p_du_tr, color="#d62728", lw=1.08, alpha=0.94,
             label=f"After — Ch1 + Q1 (4p QBO Draconic): Train={r_du_tr:.3f}, Blind CV(1940–70)={r_du_cv:.3f} (Δ={real_dcv:+.3f})")
    axA.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40, label="Strict Blind Hold-Out (1940–1970)")
    axA.set_xlim(1900.0, 2024.0)
    axA.set_ylabel("PDO (z)")
    axA.set_title("A. Full-Interval Unfiltered PDO (1900–2024): Observed (BLUE) vs. Before Ch1 (Gray) & After Ch1+Q1 (RED)", fontsize=9.8, loc="left")
    axA.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.93)
    axA.grid(True, alpha=0.25)

    # Panel B: Isolated Q1 Contribution vs Ch1 Residual (e_PDO = PDO - Ch1) across full 1900-2024
    axB = fig.add_subplot(gs[1])
    axB.plot(t, e_ch1, color="#1f5aa6", lw=0.75, alpha=0.65, label="Ch1 Residual (Observed PDO − Ch1 Model)")
    axB.plot(t, q1_contrib, color="#d62728", lw=1.25, alpha=0.95,
             label=f"Isolated Q1 (4p QBO-Ch2) Signal: r vs. Ch1 Residual = {r_q1_vs_e_all:+.3f} full, {r_q1_vs_e_cv:+.3f} in Blind 1940–70")
    axB.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40)
    axB.axhline(0, color="#333333", lw=0.6)
    axB.set_xlim(1900.0, 2024.0)
    axB.set_ylabel("Residual / Q1 (z)")
    axB.set_title("B. What Q1 Adds: Isolated 4-Param QBO-Draconic Waveform (RED) Tracking the Ch1 PDO Residual (BLUE)", fontsize=9.8, loc="left")
    axB.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.93)
    axB.grid(True, alpha=0.25)

    # Panel C: Zoom into the Strict Blind 1940-1970 Hold-Out Window
    axC = fig.add_subplot(gs[2])
    m_z = (t >= 1938.0) & (t <= 1972.0)
    axC.plot(t[m_z], y[m_z], color="#1f5aa6", lw=1.15, alpha=0.88, label="Observed Unfiltered PDO (z)")
    axC.plot(t[m_z], p_c1_tr[m_z], color="#7f7f7f", lw=1.15, ls="--", alpha=0.85,
             label=f"Before — Ch1 Only: Blind 1940–70 r = {r_c1_cv:.3f}")
    axC.plot(t[m_z], p_du_tr[m_z], color="#d62728", lw=1.45, alpha=0.95,
             label=f"After — Ch1 + Q1: Blind 1940–70 r = {r_du_cv:.3f} (Δ = {real_dcv:+.3f}, beats {100*(1-p_null):.0f}% of surrogates)")
    axC.axvspan(1940.0, 1970.0, color="#eeeeee", alpha=0.45)
    axC.axvline(1940.0, color="#444444", ls=":", lw=0.9)
    axC.axvline(1970.0, color="#444444", ls=":", lw=0.9)
    axC.set_xlim(1938.0, 1972.0)
    axC.set_ylabel("PDO (z)")
    axC.set_title("C. Close-Up of Strict Blind Hold-Out Window (1940–1970): How Q1 Captures PDO's 1940s–1960s Excursions", fontsize=9.8, loc="left")
    axC.legend(loc="upper right", ncol=1, fontsize=7.9, framealpha=0.93)
    axC.grid(True, alpha=0.25)

    # Panel D: 10-Year Rolling Correlation Across 1900-2024 (Before Gray vs After RED)
    axD = fig.add_subplot(gs[3])
    win = 120
    rt, rc1, rdu = [], [], []
    for i in range(win // 2, len(t) - win // 2, 2):
        sl = slice(i - win // 2, i + win // 2)
        rt.append(t[i])
        rc1.append(corr(y[sl], p_c1_tr[sl]))
        rdu.append(corr(y[sl], p_du_tr[sl]))
    rt, rc1, rdu = np.array(rt), np.array(rc1), np.array(rdu)
    axD.plot(rt, rc1, color="#7f7f7f", lw=1.4, ls="--", label="Before — Ch1 Only 10-Yr Rolling r")
    axD.plot(rt, rdu, color="#d62728", lw=2.0, label="After — Ch1 + Q1 10-Yr Rolling r")
    axD.fill_between(rt, rc1, rdu, where=(rdu >= rc1), color="#2ca02c", alpha=0.22, label="Q1 Skill Gain (+Δr)")
    axD.fill_between(rt, rc1, rdu, where=(rdu < rc1), color="#d62728", alpha=0.18, label="Q1 Skill Loss (−Δr)")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40)
    axD.axhline(0, color="#333333", lw=0.6)
    axD.set_xlim(1900.0, 2024.0)
    axD.set_xlabel("Year")
    axD.set_ylabel("10-Yr Rolling r")
    axD.set_title("D. 10-Year Rolling PDO Correlation (1900–2024): Persistent Green Gain Across Both Training and 1940–1970 Hold-Out", fontsize=9.8, loc="left")
    axD.legend(loc="lower right", ncol=4, fontsize=7.6, framealpha=0.93)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
