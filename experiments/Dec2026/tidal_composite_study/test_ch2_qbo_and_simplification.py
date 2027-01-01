#!/usr/bin/env python3
"""
Acid Test for Channel 2 (MLR Draconic-Monthly):
  1. Does D_MLR actually support QBO70, QBO50, and QBO30 (1953-2024)?
  2. Can Ch2 be HIGHLY SIMPLIFIED to a 0-parameter first-principles Draconic-monthly
     channel (zero nino34 fitting!) and STILL simultaneously support QBO70/50/30,
     SOI, EMI, PDO, and AMO?

Compares 4 Channel-2 candidates (all through the same tau=56 yr leaky annual integrator,
+5 DOF post-FM basis [D, sin/cos(k*D), sin/cos(3*k*D)]):
  - Ch2_MLR   : Original MLR nino34 D_MLR (18 fitted tidal lines from nino34/ts.dat.p)
  - S1_Drac1  : Pure 1-line lunar Draconic (27.21222 d, ZERO fitted tidal params!)
  - S3_Triad  : Pure 3-line Monthly Triad (Drac 27.2122 + Trop 27.3216 + Mm 27.5545 d, 0 fitted!)
  - S4_Decl0  : Pure physical (r0/r)^3 * sin(dec) lunar declination forcing (0 fitted!)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, YR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, integrate_mlr_leaky, build_winding_X
)
from test_dual_channel_soi_pdo_cofit import make_surrogate

OUT_JSON = STUDY_DIR / "ch2_qbo_and_simplification.json"
OUT_PNG = STUDY_DIR / "ch2_qbo_and_simplification.png"
EMI_DAT = DEC_DIR / "all_index_cw/runs/emi_slow_non_w0_2010/emi.dat"


def fit_ols(X, y, ridge=1e-6):
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)


def build_ch2_basis(D, k_base, harms=(1, 3)):
    cols = [D]
    for h in harms:
        cols.append(np.sin(2.0 * np.pi * h * k_base * D))
        cols.append(np.cos(2.0 * np.pi * h * k_base * D))
    return np.column_stack(cols)


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Channel 1: Exact Ada Mf R_SOI
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # --- Construct the 4 Channel-2 candidates on the identical t_g grid ---
    m_int = (t_g >= 1881.0) & (t_g <= 2024.0)
    def std_g(x):
        return (x - np.mean(x[m_int])) / np.std(x[m_int])

    # 1. Original MLR D_MLR (nino34)
    D_mlr_g = integrate_mlr_leaky(t_g, ep["O_Drac_MLR"], imp_stride=3, scale_to_mlr=True)
    # 2. S1: Pure 1-line Draconic (27.21222 d, ZERO fitted tidal params!)
    O_drac1 = std_g(np.sin(2.0 * np.pi * t_g * YR / 27.212220815))
    D_drac1_g = integrate_mlr_leaky(t_g, O_drac1, imp_stride=3, scale_to_mlr=True)
    # 3. S3: Pure 3-line Monthly Triad (Draconic + Tropical + Mm, equal weight, ZERO fitted params!)
    O_triad = std_g(
        np.sin(2.0 * np.pi * t_g * YR / 27.212220815)
        + np.sin(2.0 * np.pi * t_g * YR / 27.321661554)
        + np.sin(2.0 * np.pi * t_g * YR / 27.554549886)
    )
    D_triad_g = integrate_mlr_leaky(t_g, O_triad, imp_stride=3, scale_to_mlr=True)
    # 4. S4: Zero-parameter physical lunar declination (r0/r)^3 * sin(dec)
    D_decl0_g = integrate_mlr_leaky(t_g, ep["O_Decl_Phys"], imp_stride=3, scale_to_mlr=True)

    # Match manifold std to D_mlr_g so the exact same winding scale k_base applies cleanly!
    def match_std(Dg):
        return (Dg - np.mean(Dg[m_int])) * (np.std(D_mlr_g[m_int]) / np.std(Dg[m_int])) + np.mean(D_mlr_g[m_int])

    ch2_candidates = [
        ("Ch2_MLR (18-line nino34)", D_mlr_g),
        ("S1_Drac1 (1-line 27.21d)", match_std(D_drac1_g)),
        ("S3_Triad (Drac+Trop+Mm)",  match_std(D_triad_g)),
        ("S4_Decl0 ((r0/r)^3 sind)", match_std(D_decl0_g)),
    ]
    k_base = 134.62 / (2.0 * np.pi)

    # Check manifold correlations among the 4 Ch2 candidates!
    print("=== 0. CORRELATION OF SIMPLIFIED CH2 MANIFOLDS WITH ORIGINAL D_MLR ===")
    for cname, Dg in ch2_candidates[1:]:
        print(f"  {cname:26s} vs Ch2_MLR: r(D) = {corr(Dg[m_int], D_mlr_g[m_int]):+.4f}")

    # =========================================================================
    # PART 1: QBO70, QBO50, QBO30 TEST (1953-2024; Train 1953-1990 -> Blind 1990-2024)
    # =========================================================================
    print("\n=== PART 1: HOW CH2 (ORIGINAL D_MLR vs 0-PARAM SIMPLIFIED) SUPPORTS QBO70, QBO50, QBO30 ===")
    print(f"{'QBO Level & Model':34s} | {'Full r':>6s} | {'Tr(53-90)':>9s} {'Blind(90-24)':>12s} | {'p_null':>6s}")
    print("-" * 78)

    qbo_results = {}
    qbo_plot = {}
    D_mlr_nulls = [make_surrogate(D_mlr_g, seed=5000 + s) for s in range(50)]

    for qname, fname in [("QBO70", "kit_qbo_u70.dat"), ("QBO50", "kit_qbo_u50.dat"), ("QBO30", "kit_qbo_u30.dat")]:
        arr = np.loadtxt(DEC_DIR / "data" / fname)
        tq, yq = arr[:, 0], arr[:, 1]
        mk = (tq >= 1953.0) & (tq <= 2024.0)
        tq, yq = tq[mk], yq[mk]
        yq = (yq - np.mean(yq)) / np.std(yq)
        tr_q = tq < 1990.0
        cv_q = ~tr_q

        Rq = np.interp(tq, t_g, R_ada_g)
        X1_q = build_winding_X(Rq, ada_k7)
        b1 = fit_ols(X1_q[tr_q], yq[tr_q])
        p1 = X1_q @ b1
        r1_full = corr(yq, X1_q @ fit_ols(X1_q, yq))
        r1_tr, r1_cv = corr(yq[tr_q], p1[tr_q]), corr(yq[cv_q], p1[cv_q])

        # Pure static 2.367-yr aliased Draconic sinusoid reference (2 DOF!)
        X_sin237 = np.column_stack([np.ones_like(tq), np.cos(2 * np.pi * tq / 2.367), np.sin(2 * np.pi * tq / 2.367)])
        p_s237 = X_sin237 @ fit_ols(X_sin237[tr_q], yq[tr_q])

        qbo_results[qname] = {
            "Ch1_R_SOI": {"full": round(r1_full, 4), "tr": round(r1_tr, 4), "cv": round(r1_cv, 4)},
            "Sin_2.367yr": {"full": round(corr(yq, X_sin237 @ fit_ols(X_sin237, yq)), 4),
                            "tr": round(corr(yq[tr_q], p_s237[tr_q]), 4),
                            "cv": round(corr(yq[cv_q], p_s237[cv_q]), 4)},
        }
        print(f"{qname + ' | Ch1 Only (R_SOI)':34s} | {r1_full:6.4f} | {r1_tr:9.4f} {r1_cv:12.4f} |    —")
        print(f"{qname + ' | Static 2.367y Drac Sin':34s} | {qbo_results[qname]['Sin_2.367yr']['full']:6.4f} | "
              f"{qbo_results[qname]['Sin_2.367yr']['tr']:9.4f} {qbo_results[qname]['Sin_2.367yr']['cv']:12.4f} |    —")

        for cname, Dg in ch2_candidates:
            Dq = np.interp(tq, t_g, Dg)
            # Test standalone Ch2 (using optimal k scan on training set only OR fixed k_base!)
            X2_q = np.column_stack([np.ones_like(tq), build_ch2_basis(Dq, k_base, (1, 3))])
            b2_tr = fit_ols(X2_q[tr_q], yq[tr_q])
            p2_tr = X2_q @ b2_tr
            p2_all = X2_q @ fit_ols(X2_q, yq)
            r2_full = corr(yq, p2_all)
            r2_tr, r2_cv = corr(yq[tr_q], p2_tr[tr_q]), corr(yq[cv_q], p2_tr[cv_q])

            # Also test Dual Ch1 + Ch2
            Xd_q = np.column_stack([X1_q, build_ch2_basis(Dq, k_base, (1, 3))])
            pd_tr = Xd_q @ fit_ols(Xd_q[tr_q], yq[tr_q])
            pd_all = Xd_q @ fit_ols(Xd_q, yq)
            rd_full, rd_cv = corr(yq, pd_all), corr(yq[cv_q], pd_tr[cv_q])

            # Surrogate null for standalone Ch2 blind CV
            null_cv = []
            for Dn_g in D_mlr_nulls:
                Xn = np.column_stack([np.ones_like(tq), build_ch2_basis(np.interp(tq, t_g, Dn_g), k_base, (1, 3))])
                pn = Xn @ fit_ols(Xn[tr_q], yq[tr_q])
                null_cv.append(corr(yq[cv_q], pn[cv_q]))
            p_null = float(np.mean(np.array(null_cv) >= r2_cv))

            qbo_results[qname][cname] = {
                "ch2_full": round(r2_full, 4), "ch2_tr": round(r2_tr, 4), "ch2_cv": round(r2_cv, 4),
                "dual_full": round(rd_full, 4), "dual_cv": round(rd_cv, 4), "p_null": round(p_null, 4),
            }
            print(f"{qname + ' | ' + cname[:25]:34s} | {r2_full:6.4f} | {r2_tr:9.4f} {r2_cv:12.4f} | {p_null:6.2f}  (Dual CV={rd_cv:+.3f})")
            if cname.startswith("Ch2_MLR"):
                qbo_plot[(qname, "MLR")] = (tq, yq, p2_all, r2_full, r2_cv)
            if cname.startswith("S1_Drac1"):
                qbo_plot[(qname, "S1")] = (tq, yq, p2_all, r2_full, r2_cv)
        print()

    # =========================================================================
    # PART 2: DO THE 0-PARAM SIMPLIFIED CH2 CANDIDATES STILL LIFT SOI, EMI, PDO, AMO?
    # =========================================================================
    emi_raw = np.loadtxt(EMI_DAT)
    m_emi = (emi_raw[:, 0] >= 1883.66) & (emi_raw[:, 0] <= 2018.85)
    t_emi, y_emi = emi_raw[m_emi, 0], emi_raw[m_emi, 1]
    y_emi = (y_emi - np.mean(y_emi)) / np.std(y_emi)

    climate_sets = [
        ("SOI", idxs["SOI"]["t"], idxs["SOI"]["y"], 1883.66, 2017.46),
        ("EMI", t_emi,            y_emi,            1883.66, 2018.85),
        ("PDO", idxs["PDO"]["t"], idxs["PDO"]["y"], 1900.00, 2024.00),
        ("AMO", idxs["AMO"]["t"], idxs["AMO"]["y"], 1883.66, 2024.00),
    ]

    print("=== PART 2: CAN 0-PARAM SIMPLIFIED CH2 STILL LIFT SOI, EMI, PDO, AND AMO? (STRICT 1940-70 BLIND CV) ===")
    print(f"{'Index':6s} | {'Ch1 CV40':>8s} | {'+Ch2_MLR ΔCV':>12s} | {'+S1_Drac1 ΔCV':>13s} | {'+S3_Triad ΔCV':>13s} | {'+S4_Decl0 ΔCV':>13s}")
    print("-" * 82)

    clim_results = {}
    for name, ti_all, yi_all, t_lo, t_hi in climate_sets:
        mk = (ti_all >= t_lo) & (ti_all <= t_hi)
        ti, yi = ti_all[mk], yi_all[mk]
        cv = (ti > 1940.0) & (ti < 1970.0)
        tr = ~cv
        Ri = np.interp(ti, t_g, R_ada_g)
        X1 = build_winding_X(Ri, ada_k7)
        b1 = fit_ols(X1[tr], yi[tr])
        m1 = X1 @ b1
        X1m = np.column_stack([X1, m1 * np.cos(2 * np.pi * ti), m1 * np.sin(2 * np.pi * ti), np.r_[m1[:2], m1[:-2]]])
        p_c1 = X1m @ fit_ols(X1m[tr], yi[tr])
        cv_c1 = corr(yi[cv], p_c1[cv])

        row = {"ch1_cv40": round(cv_c1, 4)}
        dcvs = []
        for cname, Dg in ch2_candidates:
            Di = np.interp(ti, t_g, Dg)
            Xd = np.column_stack([X1m, build_ch2_basis(Di, k_base, (1, 3))])
            pd = Xd @ fit_ols(Xd[tr], yi[tr])
            cv_d = corr(yi[cv], pd[cv])
            dcv = cv_d - cv_c1
            row[cname] = {"cv40": round(cv_d, 4), "dcv40": round(dcv, 4),
                          "full_r": round(corr(yi, Xd @ fit_ols(Xd, yi)), 4)}
            dcvs.append(dcv)
        clim_results[name] = row
        print(f"{name:6s} | {cv_c1:8.4f} | {dcvs[0]:+12.4f} | {dcvs[1]:+13.4f} | {dcvs[2]:+13.4f} | {dcvs[3]:+13.4f}")

    OUT_JSON.write_text(json.dumps({"qbo": qbo_results, "climate_indices": clim_results}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1953-2024 QBO Interval!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.05], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Acid Test of Channel 2: QBO70 / QBO50 / QBO30 Support & 0-Parameter Draconic Simplification",
        fontsize=12.8, fontweight="bold"
    )

    # Panel A: QBO70, QBO50, QBO30 Blind 1990-2024 CV across all Ch2 candidates
    axA = fig.add_subplot(gs[0, 0])
    q_names = ["QBO70", "QBO50", "QBO30"]
    xA = np.arange(len(q_names))
    w = 0.16
    bar_specs = [
        ("Ch1 (R_SOI)",       [qbo_results[q]["Ch1_R_SOI"]["cv"] for q in q_names], "#7f7f7f"),
        ("Ch2_MLR (nino34)",  [qbo_results[q]["Ch2_MLR (18-line nino34)"]["ch2_cv"] for q in q_names], "#d62728"),
        ("S1_Drac1 (27.21d)", [qbo_results[q]["S1_Drac1 (1-line 27.21d)"]["ch2_cv"] for q in q_names], "#2ca02c"),
        ("S3_Triad (3-line)", [qbo_results[q]["S3_Triad (Drac+Trop+Mm)"]["ch2_cv"] for q in q_names], "#1f5aa6"),
        ("S4_Decl0 (0-par)",  [qbo_results[q]["S4_Decl0 ((r0/r)^3 sind)"]["ch2_cv"] for q in q_names], "#ff7f0e"),
    ]
    for oi, (lbl, vals, col) in enumerate(bar_specs):
        bars = axA.bar(xA + (oi - 2) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=90)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_xticks(xA)
    axA.set_xticklabels(["QBO 70 hPa\n(Lower Strat.)", "QBO 50 hPa\n(Mid Strat.)", "QBO 30 hPa\n(Upper QBO)"], fontsize=8.4)
    axA.set_ylabel("Strict Blind 1990–2024 CV r")
    axA.set_ylim(-0.15, 0.85)
    axA.set_title("A. QBO70 / QBO50 / QBO30 Blind CV: Original D_MLR vs. 0-Param Draconic", fontsize=9.6, loc="left")
    axA.legend(loc="upper left", ncol=2, fontsize=7.0, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Blind 1940-1970 ΔCV Lift on SOI, EMI, PDO, AMO (Original D_MLR vs 0-Param Simplified!)
    axB = fig.add_subplot(gs[0, 1])
    c_names = ["SOI", "EMI", "PDO", "AMO"]
    xB = np.arange(len(c_names))
    wB = 0.20
    for oi, (cname, col, short) in enumerate([
        ("Ch2_MLR (18-line nino34)", "#d62728", "Ch2_MLR (nino34)"),
        ("S1_Drac1 (1-line 27.21d)", "#2ca02c", "S1_Drac1 (1-line)"),
        ("S3_Triad (Drac+Trop+Mm)",  "#1f5aa6", "S3_Triad (3-line)"),
        ("S4_Decl0 ((r0/r)^3 sind)", "#ff7f0e", "S4_Decl0 (0-param)"),
    ]):
        vals = [clim_results[c][cname]["dcv40"] for c in c_names]
        bars = axB.bar(xB + (oi - 1.5) * wB, vals, wB, color=col, label=short)
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.004 if h >= 0 else -0.004
            axB.text(bar.get_x() + bar.get_width() / 2.0, h + off, f"{h:+.2f}",
                     ha="center", va=va, fontsize=6.5, rotation=90)
    axB.axhline(0, color="#333333", lw=0.7)
    axB.set_xticks(xB)
    axB.set_xticklabels(c_names, fontsize=8.8)
    axB.set_ylabel("Strict Blind 1940–1970 ΔCV40 Lift")
    axB.set_ylim(-0.08, 0.16)
    axB.set_title("B. Can 0-Param Simplified Ch2 Replace D_MLR on SOI, EMI, PDO, AMO?", fontsize=9.6, loc="left")
    axB.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.92)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Full-Interval QBO30 (1953-2024) — Observed BLUE vs S1_Drac1 (RED) & Ch2_MLR (gray)
    axC = fig.add_subplot(gs[1, :])
    tq30, yq30, p30_mlr, r30_mf, r30_mc = qbo_plot[("QBO30", "MLR")]
    _, _, p30_s1, r30_sf, r30_sc = qbo_plot[("QBO30", "S1")]
    axC.plot(tq30, yq30, color="#1f5aa6", lw=0.95, alpha=0.88, label="Observed QBO 30 hPa (z)")
    axC.plot(tq30, p30_mlr, color="#888888", lw=0.95, ls="--", alpha=0.80,
             label=f"Ch2_MLR (nino34 D_MLR): Full={r30_mf:.3f}, Blind(90–24)={r30_mc:.3f}")
    axC.plot(tq30, p30_s1, color="#d62728", lw=1.10, alpha=0.92,
             label=f"S1_Drac1 (Pure 1-Line 27.21d, 0 fitted tidal params): Full={r30_sf:.3f}, Blind(90–24)={r30_sc:.3f}")
    axC.axvspan(1990.0, 2024.0, color="#dddddd", alpha=0.35, label="Blind Hold-Out Window (1990–2024)")
    axC.set_xlim(1953.0, 2024.0)
    axC.set_ylabel("QBO 30 hPa (z)")
    axC.set_title("C. Full-Interval QBO 30 hPa (1953–2024): Observed (BLUE) vs. Pure 1-Line Draconic S1 (RED) & D_MLR (Gray)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval QBO70 (1953-2024) — Observed BLUE vs S1_Drac1 (RED) & Ch2_MLR (gray)
    axD = fig.add_subplot(gs[2, :])
    tq70, yq70, p70_mlr, r70_mf, r70_mc = qbo_plot[("QBO70", "MLR")]
    _, _, p70_s1, r70_sf, r70_sc = qbo_plot[("QBO70", "S1")]
    axD.plot(tq70, yq70, color="#1f5aa6", lw=0.95, alpha=0.88, label="Observed QBO 70 hPa (z)")
    axD.plot(tq70, p70_mlr, color="#888888", lw=0.95, ls="--", alpha=0.80,
             label=f"Ch2_MLR (nino34 D_MLR): Full={r70_mf:.3f}, Blind(90–24)={r70_mc:.3f}")
    axD.plot(tq70, p70_s1, color="#d62728", lw=1.10, alpha=0.92,
             label=f"S1_Drac1 (Pure 1-Line 27.21d, 0 fitted tidal params): Full={r70_sf:.3f}, Blind(90–24)={r70_sc:.3f}")
    axD.axvspan(1990.0, 2024.0, color="#dddddd", alpha=0.35, label="Blind Hold-Out Window (1990–2024)")
    axD.set_xlim(1953.0, 2024.0)
    axD.set_xlabel("Year")
    axD.set_ylabel("QBO 70 hPa (z)")
    axD.set_title("D. Full-Interval QBO 70 hPa (1953–2024): Observed (BLUE) vs. Pure 1-Line Draconic S1 (RED) & D_MLR (Gray)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
