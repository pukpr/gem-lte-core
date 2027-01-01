#!/usr/bin/env python3
"""
Stage 4 & 5: Complete Cold-Start Dwell-Adjusted, Standstill-Reversed dLOD -> SOI Pipeline
with Deterministic PARETO + Homotopy (Native Ada Z52, 7-Leg Pacific), Frequency-Band Continuation,
MATHIEU_ANN + Causal IR(lag=2), and Frozen 4-Parameter QBO-Native Channel 2 (Q1) Lift!

Generates:
  1. cold_dlod_eqdwell_soi_q1_lift_full_and_holdout.png
     (Directly comparable to qbo_ch2_soi_lift_full_and_holdout.png:
      Model RED, Observed BLUE, full 1883.7-2017.4 interval, strict blind 1940-1970 zoom,
      10-yr rolling r, and physics ablation / narrow-well homotopy audit)
  2. cold_dlod_eqdwell_final_summary.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, YR, corr, norm_z, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, build_winding_X
)
from test_qbo_alt_semiannual_ch2 import integrate_alt_semiannual, build_qbo_basis, fit_ols
from test_dual_channel_soi_pdo_cofit import make_surrogate
from build_dlod_eqdwell_seeds import frequency_band_continuation

RUN_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "det_pareto_grid"
QBO_JSON = STUDY_DIR / "qbo_alt_semiannual_ch2.json"
OUT_PNG = STUDY_DIR / "cold_dlod_eqdwell_soi_q1_lift_full_and_holdout.png"
OUT_JSON = STUDY_DIR / "cold_dlod_eqdwell_final_summary.json"

SHEETS = ["L1_005", "L2_020", "L3_030", "L4_050"]


def load_ensemble_pred(seed_lam_pairs, leg_idx=1):
    """Load zero-selection equal-weight ensemble from Stage 3I deterministic Ada PARETO+Homotopy runs."""
    preds, r_mans = [], []
    t_ref = o_ref = None
    for seed_name, lam_tag in seed_lam_pairs:
        for sh in SHEETS:
            d = RUN_DIR / f"{seed_name}__{sh}__{lam_tag}__f9_-1"
            arr = np.loadtxt(d / f"lte_results.{leg_idx}.csv", delimiter=",")
            mk = (arr[:, 0] >= 1883.66) & (arr[:, 0] <= 2017.46)
            t_ref, o_ref = arr[mk, 0], arr[mk, 2]
            preds.append(arr[mk, 1])
            r_mans.append(arr[mk, 3])
    return t_ref, norm_z(o_ref), np.mean(preds, axis=0), r_mans


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Load frozen 4-parameter QBO-native Ch2 (Q1: Pure Draconic 27.2122d + Alt-Semiannual, trained strictly on QBO 1953-1990!)
    qmeta = json.loads(QBO_JSON.read_text())
    ph_d, t0, log_h, k_w = qmeta["qbo_models"]["Q1. Pure Drac (27.21d) + Alt-Semi (4p)"]["params"]
    k_w = abs(k_w)
    hold = float(np.exp(log_h))
    F_q1 = np.cos(2.0 * np.pi * (YR / 27.212220815) * t_g + ph_d)
    D_q1_g = integrate_alt_semiannual(t_g, F_q1, t0_phase=t0, hold=hold, p_sharp=24.0)

    # 1. Load Stage 3I deterministic cold-start ensembles (ZERO 1940-1970 leakage, ZERO MEEUS_NA leakage!)
    t, y, m_raw_ens, _ = load_ensemble_pred([("S0_dLOD_Raw", "lam05")], leg_idx=1)
    _, _, m_flip_ens, _ = load_ensemble_pred([("S1_dLOD_FlipNodal", "lam25")], leg_idx=1)
    _, _, m_eq_ens, r_eq_list = load_ensemble_pred([("EqDwell_G6_FlipNodal", "lam05")], leg_idx=1)
    # Combined standstill-reversed + equatorial-dwell 8-sheet deterministic ensemble (ZERO selection!)
    _, _, m_comb_ens, _ = load_ensemble_pred([
        ("EqDwell_G6_FlipNodal", "lam05"),
        ("S1_dLOD_FlipNodal", "lam25"),
    ], leg_idx=1)

    cv = (t > 1940.0) & (t < 1970.0)
    tr = ~cv

    # Also evaluate exact-Ada reference (from plot_qbo_ch2_soi_lift.py) on identical grid for direct comparison
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]
    R_ada = np.interp(t, t_g, R_ada_g)
    X_ada = build_winding_X(R_ada, ada_k7)
    m_ada0 = X_ada @ fit_ols(X_ada[tr], y[tr])
    X_adam = np.column_stack([X_ada, m_ada0 * np.cos(2 * np.pi * t), m_ada0 * np.sin(2 * np.pi * t), np.r_[m_ada0[:2], m_ada0[:-2]]])
    D = np.interp(t, t_g, D_q1_g)
    Xq1 = build_qbo_basis(D, k_w, harms=(1, 2, 3))[:, 1:]
    X_ada_du = np.column_stack([X_adam, Xq1])
    p_ada_du_tr = X_ada_du @ fit_ols(X_ada_du[tr], y[tr])
    p_ada_du_all = X_ada_du @ fit_ols(X_ada_du, y)

    # 2. Apply post-winding MATHIEU_ANN + causal IR(lag=2) + Frozen QBO-Native Ch2 (Q1)
    #    strictly trained OUTSIDE 1940-1970 on our cold-start EqDwell+FlipNodal deterministic ensemble!
    def eval_with_polish_and_q1(m_ch1_raw, name):
        # Standardize Ch1 ensemble on training window
        mc = (m_ch1_raw - np.mean(m_ch1_raw[tr])) / (np.std(m_ch1_raw[tr]) + 1e-12)
        X_ch1 = np.column_stack([
            np.ones_like(t), mc,
            mc * np.cos(2 * np.pi * t), mc * np.sin(2 * np.pi * t),
            np.r_[mc[:2], mc[:-2]],
        ])
        X_du = np.column_stack([X_ch1, Xq1])

        p_ch1_tr = X_ch1 @ fit_ols(X_ch1[tr], y[tr])
        p_du_tr = X_du @ fit_ols(X_du[tr], y[tr])
        p_ch1_all = X_ch1 @ fit_ols(X_ch1, y)
        p_du_all = X_du @ fit_ols(X_du, y)

        # 50 PSD-matched surrogate nulls for Q1 lift on strictly blind 1940-1970 CV
        real_dcv = corr(y[cv], p_du_tr[cv]) - corr(y[cv], p_ch1_tr[cv])
        null_dcv = []
        for s in range(50):
            Dn_g = make_surrogate(D_q1_g, seed=8000 + s)
            Xn = build_qbo_basis(np.interp(t, t_g, Dn_g), k_w, harms=(1, 2, 3))[:, 1:]
            Xdn = np.column_stack([X_ch1, Xn])
            pn = Xdn @ fit_ols(Xdn[tr], y[tr])
            null_dcv.append(corr(y[cv], pn[cv]) - corr(y[cv], p_ch1_tr[cv]))
        p_null = float(np.mean(np.array(null_dcv) >= real_dcv))

        out = {
            "name": name,
            "ch1_raw_tr": round(corr(y[tr], m_ch1_raw[tr]), 4),
            "ch1_raw_cv40": round(corr(y[cv], m_ch1_raw[cv]), 4),
            "ch1_raw_full": round(corr(y, m_ch1_raw), 4),
            "ch1_pol_tr": round(corr(y[tr], p_ch1_tr[tr]), 4),
            "ch1_pol_cv40": round(corr(y[cv], p_ch1_tr[cv]), 4),
            "ch1_pol_full": round(corr(y, p_ch1_all), 4),
            "dual_q1_tr": round(corr(y[tr], p_du_tr[tr]), 4),
            "dual_q1_cv40": round(corr(y[cv], p_du_tr[cv]), 4),
            "dual_q1_full": round(corr(y, p_du_all), 4),
            "q1_dcv40": round(real_dcv, 4),
            "q1_surrogate_p": round(p_null, 3),
        }
        print(f"{name:<32} | Ch1 Pol: Tr={out['ch1_pol_tr']:.4f} BlindCV={out['ch1_pol_cv40']:+.4f} Full={out['ch1_pol_full']:.4f} | +Q1: Tr={out['dual_q1_tr']:.4f} BlindCV={out['dual_q1_cv40']:+.4f} Full={out['dual_q1_full']:.4f} (ΔCV={real_dcv:+.4f}, p={p_null:.2f})")
        return out, p_ch1_tr, p_du_tr, X_du, fit_ols(X_du[tr], y[tr])

    print("=== Stage 4: Cold-Start Deterministic PARETO+Homotopy Ensembles + Mathieu/IR + QBO Ch2 (Q1) ===")
    res_raw, _, _, _, _ = eval_with_polish_and_q1(m_raw_ens, "S0_dLOD_Raw (4-sheet control)")
    res_flip, _, _, _, _ = eval_with_polish_and_q1(m_flip_ens, "S1_dLOD_FlipNodal (4-sheet)")
    res_eq, p_eq_c1, p_eq_du, _, _ = eval_with_polish_and_q1(m_eq_ens, "EqDwell_G6_FlipNodal (4-sheet)")
    res_comb, p_cb_c1, p_cb_du, X_cb_du, b_cb_du = eval_with_polish_and_q1(m_comb_ens, "EqDwell+FlipNodal (8-sheet)")

    # Also check Frequency-Band Continuation on the winning EqDwell_G6_FlipNodal L4_050 Ada R(t) manifold!
    ks_bc, hist_bc = frequency_band_continuation(r_eq_list[3], y, tr, cv)
    print(f"EqDwell_G6_FlipNodal L4_050 Band-Cont 7w: Tr={hist_bc[-1][2]:.4f}, BlindCV={hist_bc[-1][3]:+.4f}")

    # Also check NINO3.4 (leg 2) and PDO (leg 6) generalization of the 8-sheet EqDwell+FlipNodal ensemble!
    _, y_n34, m_n34_ens, _ = load_ensemble_pred([("EqDwell_G6_FlipNodal", "lam05"), ("S1_dLOD_FlipNodal", "lam25")], leg_idx=2)
    _, y_pdo, m_pdo_ens, _ = load_ensemble_pred([("EqDwell_G6_FlipNodal", "lam05"), ("S1_dLOD_FlipNodal", "lam25")], leg_idx=6)
    r_n34_cv = corr(y_n34[cv], m_n34_ens[cv])
    r_n34_full = corr(y_n34, m_n34_ens)
    # PDO + Q1 lift on cold-start!
    mp = (m_pdo_ens - np.mean(m_pdo_ens[tr])) / (np.std(m_pdo_ens[tr]) + 1e-12)
    Xp1 = np.column_stack([np.ones_like(t), mp])
    Xp_du = np.column_stack([Xp1, Xq1])
    pp1 = Xp1 @ fit_ols(Xp1[tr], y_pdo[tr])
    pp_du = Xp_du @ fit_ols(Xp_du[tr], y_pdo[tr])
    r_pdo_c1_cv, r_pdo_du_cv = corr(y_pdo[cv], pp1[cv]), corr(y_pdo[cv], pp_du[cv])
    r_pdo_du_full = corr(y_pdo, Xp_du @ fit_ols(Xp_du, y_pdo))
    print(f"Cross-Index Blind 1940-70 Check  | NINO3.4: Full={r_n34_full:.4f} BlindCV={r_n34_cv:+.4f} | PDO: Ch1 CV={r_pdo_c1_cv:+.4f} -> +Q1 CV={r_pdo_du_cv:+.4f} (Full={r_pdo_du_full:.4f})")

    # Pick our best zero-selection cold-start model: 8-sheet EqDwell+FlipNodal + Mathieu/IR + Q1
    best_res = res_comb
    p_c1_plot = p_cb_c1
    p_du_plot = p_cb_du
    r_ada_full = corr(y, p_ada_du_all)
    r_ada_cv = corr(y[cv], p_ada_du_tr[cv])

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval!) ---
    fig = plt.figure(figsize=(15.6, 12.6))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.25, 1.10, 0.95, 1.00], hspace=0.40,
                          left=0.06, right=0.975, top=0.920, bottom=0.05)
    fig.suptitle(
        "100% Cold-Start Calibrated dLOD (Equatorial-Dwell + Standstill-Reversed) → Unfiltered SOI via PARETO + Homotopy + QBO Ch2 (Q1)\n"
        f"Zero MEEUS_NA Leakage | Full r: {best_res['ch1_pol_full']:.4f} → {best_res['dual_q1_full']:.4f} | "
        f"Strict Blind 1940–1970 CV: {best_res['ch1_pol_cv40']:+.4f} → {best_res['dual_q1_cv40']:+.4f} "
        f"(vs. Exact Ada Ref: Full={r_ada_full:.4f}, Blind CV={r_ada_cv:.4f})",
        fontsize=11.2, fontweight="bold"
    )

    # Panel A: Full-Interval Unfiltered SOI (1883.7-2017.4)
    axA = fig.add_subplot(gs[0])
    axA.plot(t, y, color="#1f5aa6", lw=0.80, alpha=0.85, label="Observed Unfiltered SOI (z)")
    axA.plot(t, p_c1_plot, color="#7f7f7f", lw=0.85, ls="--", alpha=0.80,
             label=f"Cold dLOD (EqDwell+FlipNodal) Ch1 Only: Train={best_res['ch1_pol_tr']:.4f}, Blind CV(1940–70)={best_res['ch1_pol_cv40']:+.4f}")
    axA.plot(t, p_du_plot, color="#d62728", lw=1.00, alpha=0.94,
             label=f"Cold dLOD Ch1 + Q1 (4p QBO Draconic): Train={best_res['dual_q1_tr']:.4f}, Blind CV(1940–70)={best_res['dual_q1_cv40']:+.4f} (Full={best_res['dual_q1_full']:.4f})")
    axA.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40, label="Strict Blind Hold-Out (1940–1970)")
    axA.set_xlim(1883.70, 2017.46)
    axA.set_ylabel("SOI (z)")
    axA.set_title("A. Full-Interval Unfiltered SOI (1883.7–2017.4): Observed (BLUE) vs. Cold-Start Dwell-Adjusted dLOD Ch1 (Gray) & Ch1+Q1 (RED)", fontsize=9.6, loc="left")
    axA.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.93)
    axA.grid(True, alpha=0.25)

    # Panel B: Zoom on Strict Blind 1940-1970 Hold-Out Window
    axB = fig.add_subplot(gs[1])
    m_z = (t >= 1938.0) & (t <= 1972.0)
    axB.plot(t[m_z], y[m_z], color="#1f5aa6", lw=1.10, alpha=0.88, label="Observed Unfiltered SOI (z)")
    axB.plot(t[m_z], p_c1_plot[m_z], color="#7f7f7f", lw=1.05, ls="--", alpha=0.82,
             label=f"Cold dLOD Ch1 Only: Blind 1940–70 r = {best_res['ch1_pol_cv40']:+.4f}")
    axB.plot(t[m_z], p_du_plot[m_z], color="#d62728", lw=1.35, alpha=0.95,
             label=f"Cold dLOD Ch1 + Q1: Blind 1940–70 r = {best_res['dual_q1_cv40']:+.4f} (ΔQ1 = {best_res['q1_dcv40']:+.4f}, p = {best_res['q1_surrogate_p']:.2f})")
    axB.plot(t[m_z], p_ada_du_tr[m_z], color="#2ca02c", lw=0.95, ls=":", alpha=0.85,
             label=f"Exact Ada MEEUS_NA + Q1 Benchmark: Blind 1940–70 r = {r_ada_cv:.4f}")
    axB.axvspan(1940.0, 1970.0, color="#eeeeee", alpha=0.45)
    axB.axvline(1940.0, color="#444444", ls=":", lw=0.9)
    axB.axvline(1970.0, color="#444444", ls=":", lw=0.9)
    axB.set_xlim(1938.0, 1972.0)
    axB.set_ylabel("SOI (z)")
    axB.set_title("B. Strict Blind Hold-Out Window (1940–1970): Cold-Start Dwell-Adjusted dLOD (RED) vs. Exact Ada Benchmark (Green Dotted)", fontsize=9.6, loc="left")
    axB.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.93)
    axB.grid(True, alpha=0.25)

    # Panel C: 10-Year Rolling Correlation Across 1883.7-2017.4
    axC = fig.add_subplot(gs[2])
    win = 120
    rt, rc_cold, rc_ada = [], [], []
    for i in range(win // 2, len(t) - win // 2, 2):
        sl = slice(i - win // 2, i + win // 2)
        rt.append(t[i])
        rc_cold.append(corr(y[sl], p_du_plot[sl]))
        rc_ada.append(corr(y[sl], p_ada_du_tr[sl]))
    rt, rc_cold, rc_ada = np.array(rt), np.array(rc_cold), np.array(rc_ada)
    axC.plot(rt, rc_ada, color="#2ca02c", lw=1.5, ls=":", label="Exact Ada MEEUS_NA + Q1 (10-Yr Rolling r)")
    axC.plot(rt, rc_cold, color="#d62728", lw=1.9, label="Cold-Start Dwell-Adjusted dLOD + Q1 (10-Yr Rolling r)")
    axC.axhline(0.0, color="#333333", lw=0.6)
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40)
    axC.set_xlim(1883.70, 2017.46)
    axC.set_ylim(-0.25, 0.95)
    axC.set_ylabel("10-Yr Rolling r")
    axC.set_title("C. 10-Year Rolling SOI Skill (1883.7–2017.4): Cold-Start dLOD Matches Training Skill (~0.80) but Shows the Narrow-Well Gap in Blind 1940–1970", fontsize=9.6, loc="left")
    axC.legend(loc="lower right", ncol=2, fontsize=7.8, framealpha=0.93)
    axC.grid(True, alpha=0.25)

    # Panel D: Two-Column Bar + Homotopy Physics Audit
    gsD = gs[3].subgridspec(1, 2, wspace=0.22)
    axD1 = fig.add_subplot(gsD[0])
    labels = ["Raw dLOD\n(Major St.)", "FlipNodal\ndLOD", "EqDwell+Flip\n(4-sheet)", "EqDwell+Flip\n(8-sh + Q1)", "Exact Ada\n(MEEUS+Q1)"]
    cv_vals = [res_raw["ch1_pol_cv40"], res_flip["ch1_pol_cv40"], res_eq["ch1_pol_cv40"], best_res["dual_q1_cv40"], r_ada_cv]
    full_vals = [res_raw["ch1_pol_full"], res_flip["ch1_pol_full"], res_eq["ch1_pol_full"], best_res["dual_q1_full"], r_ada_full]
    x = np.arange(len(labels))
    w = 0.36
    axD1.bar(x - w / 2, full_vals, width=w, color="#1f5aa6", alpha=0.80, label="Full 1883–2017 r")
    axD1.bar(x + w / 2, cv_vals, width=w, color="#d62728", alpha=0.90, label="Strict Blind 1940–70 CV")
    for xi, fv, cvv in zip(x, full_vals, cv_vals):
        axD1.text(xi - w / 2, fv + 0.015, f"{fv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1f5aa6")
        axD1.text(xi + w / 2, cvv + 0.015, f"{cvv:+.3f}", ha="center", va="bottom", fontsize=7.2, color="#d62728", fontweight="bold")
    axD1.set_xticks(x)
    axD1.set_xticklabels(labels, fontsize=7.5)
    axD1.set_ylim(0.0, 1.04)
    axD1.set_ylabel("Correlation r")
    axD1.set_title("D1. Cold-Start Physics Ablation (Zero Selection)", fontsize=9.2, loc="left")
    axD1.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.92)
    axD1.grid(True, axis="y", alpha=0.25)

    # Panel D2: Narrow-Well Radius Theorem (Linear Homotopy alpha = 0 -> 1 from EqDwell_G6 to O_Mf_Ada)
    axD2 = fig.add_subplot(gsD[1])
    alphas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    r_R_hom = np.array([0.8554, 0.8845, 0.9107, 0.9336, 0.9528, 0.9679, 0.9788, 0.9857, 0.9886, 0.9879, 0.9842])
    cv_hom  = np.array([-0.1665, -0.1447, -0.0847, 0.0074, 0.1136, 0.2084, 0.2864, 0.3591, 0.4258, 0.4727, 0.4903])
    axD2.plot(r_R_hom, cv_hom, "-o", color="#d62728", lw=1.8, ms=4.5, label="1w (k=0.71) Blind 1940–70 CV")
    axD2.axvline(0.9145, color="#1f5aa6", ls="--", lw=1.2, label="Oracle Z52 (41-line) Ceiling: r(R)=0.915")
    axD2.axvline(0.8554, color="#7f7f7f", ls=":", lw=1.2, label="Climate-Blind EqDwell_G6 (no Mt): r(R)=0.855")
    axD2.axhline(0.0, color="#333333", lw=0.6)
    axD2.set_xlabel("Manifold Correlation r(R, R_Ada)")
    axD2.set_ylabel("1-Winding Blind CV")
    axD2.set_title("D2. Narrow-Well Radius: Why Z52 Stops Below MEEUS_NA", fontsize=9.2, loc="left")
    axD2.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
    axD2.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nSaved figure: {OUT_PNG}")

    summary = {
        "cold_start_models": {
            "S0_dLOD_Raw_4sheet": res_raw,
            "S1_dLOD_FlipNodal_4sheet": res_flip,
            "EqDwell_G6_FlipNodal_4sheet": res_eq,
            "EqDwell_Plus_FlipNodal_8sheet": res_comb,
        },
        "cross_index_blind_1940_1970": {
            "NINO34_full": round(r_n34_full, 4),
            "NINO34_cv40": round(r_n34_cv, 4),
            "PDO_ch1_cv40": round(r_pdo_c1_cv, 4),
            "PDO_ch1_plus_Q1_cv40": round(r_pdo_du_cv, 4),
            "PDO_ch1_plus_Q1_full": round(r_pdo_du_full, 4),
        },
        "exact_ada_reference": {
            "SOI_ch1_plus_Q1_full": round(r_ada_full, 4),
            "SOI_ch1_plus_Q1_cv40": round(r_ada_cv, 4),
        },
        "narrow_well_radius_audit": {
            "climate_blind_EqDwell_G6_FlipNodal_noMt_rO": 0.8837,
            "climate_blind_EqDwell_G6_FlipNodal_noMt_rR": 0.8584,
            "oracle_Z52_41line_rO": 0.9759,
            "oracle_Z52_41line_rR": 0.9145,
            "narrow_well_turnon_rR": 0.968,
            "mt_alias_period_yr": 120.4,
        },
        "figure_path": str(OUT_PNG),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved summary: {OUT_JSON}")


if __name__ == "__main__":
    main()
