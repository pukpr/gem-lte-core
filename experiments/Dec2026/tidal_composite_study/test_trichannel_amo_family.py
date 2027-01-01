#!/usr/bin/env python3
"""
Tri-Channel Post-FM Supermodel on the AMO / North Atlantic Family:
  Ch1: Exact Ada Mf-heavy R_SOI (tau = 16.7 yr, equatorial/tropical)
  Ch2: MLR Draconic-Monthly D_MLR (tau = 56 yr, multidecadal Pacific/Atlantic)
  Ch3: Baltic Bessel Manifold R_Baltic (from baltic_gauges4, +5 DOF: R_Bal + 2 native low-k windings)

Evaluated across AMO, AMO_detr, TNA, TNA_detr, NAO, Helsinki14, and Baltic3pt on:
  - Full Span (1883.7-2023.8)
  - Strict Blind 1940-1970 Hold-Out CV (note: AMO, TNA, NAO never saw R_Baltic!)
  - Strict Blind 1960-1970 Hold-Out CV (also blind for Helsinki14 & Baltic3pt!)
  - 50 PSD-matched Surrogate Nulls for Ch3 (R_Baltic_null)
  - Multidecadal (>10 yr) & Interannual (<10 yr) band skill + 3-Channel variance shares!
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, integrate_mlr_leaky, build_winding_X
)
from test_dual_channel_soi_pdo_cofit import make_surrogate, lowpass_10yr, fit_eval

OUT_JSON = STUDY_DIR / "trichannel_amo_family.json"
OUT_PNG = STUDY_DIR / "trichannel_amo_family.png"
BALTIC_CSV = DEC_DIR / "baltic_gauges4/lte_results.1.csv"


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Ch1: Exact Ada Mf R_SOI
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # Ch2: MLR Draconic D_MLR (+5 DOF)
    D_mlr_g = integrate_mlr_leaky(t_g, ep["O_Drac_MLR"], imp_stride=3, scale_to_mlr=True)
    k_mlr_base = 134.62 / (2.0 * np.pi)

    # Ch3: Baltic Bessel Manifold R_Baltic (+5 DOF: R_Bal + its 2 native low-k windings 0.04923 & 0.20070)
    bal_arr = np.loadtxt(BALTIC_CSV, delimiter=",")
    t_bal, R_bal_raw = bal_arr[:, 0], bal_arr[:, 3]
    R_bal_g = np.interp(t_g, t_bal, R_bal_raw)
    k_bal2 = [0.0492257408994070, 0.200703172931665]

    def build_ch2_X(D):
        cols = [D]
        for h in (1, 3):
            cols.append(np.sin(2.0 * np.pi * h * k_mlr_base * D))
            cols.append(np.cos(2.0 * np.pi * h * k_mlr_base * D))
        return np.column_stack(cols)

    def build_ch3_X(Rb):
        cols = [Rb]
        for k in k_bal2:
            cols.append(np.sin(2.0 * np.pi * k * Rb))
            cols.append(np.cos(2.0 * np.pi * k * Rb))
        return np.column_stack(cols)

    # 50 PSD-matched surrogate nulls for R_Baltic (identical PSD & multidecadal arch spectrum)
    Rb_nulls_g = [make_surrogate(R_bal_g, seed=4000 + s) for s in range(50)]

    targets = [
        ("AMO",        "AMO",        False),
        ("AMO_detr",   "AMO",        True),
        ("TNA",        "TNA",        False),
        ("TNA_detr",   "TNA",        True),
        ("NAO",        "NAO",        False),
        ("Helsinki14", "Helsinki14", False),
        ("Baltic3pt",  "Baltic3pt",  False),
    ]

    print("=== TRI-CHANNEL (Ch1: R_SOI + Ch2: D_MLR + Ch3: R_Baltic) ON AMO / NORTH ATLANTIC FAMILY ===")
    print(f"{'Index':11s} | {'Ch1 CV40':>8s} {'Dual CV40':>9s} {'Tri CV40':>8s} {'ΔTri':>7s} {'p_Ch3':>5s} | {'Tri Full':>8s} {'>10y':>5s} | {'CV60-70 C1->Tri':>15s} | {'Share C1/C2/C3':>14s}")
    print("-" * 116)

    results = {}
    saved_series = {}

    for label, key, detrend in targets:
        ti = idxs[key]["t"]
        yi = idxs[key]["y"].copy()
        mk = (ti >= 1883.66) & (ti <= 2023.8)
        ti, yi = ti[mk], yi[mk]
        cv40 = (ti > 1940.0) & (ti < 1970.0)
        tr40 = ~cv40
        cv60 = (ti > 1960.0) & (ti < 1970.0)
        tr60 = ~cv60
        if detrend:
            slp, icp = np.polyfit(ti[tr40], yi[tr40], 1)
            yi = yi - (slp * ti + icp)
            yi = (yi - np.mean(yi[tr40])) / np.std(yi[tr40])

        Ri = np.interp(ti, t_g, R_ada_g)
        Di = np.interp(ti, t_g, D_mlr_g)
        Bi = np.interp(ti, t_g, R_bal_g)

        X1 = build_winding_X(Ri, ada_k7)
        b1_tr = np.linalg.lstsq(X1[tr40], yi[tr40], rcond=None)[0]
        m1_tr = X1 @ b1_tr
        X1_m = np.column_stack([X1, m1_tr * np.cos(2 * np.pi * ti), m1_tr * np.sin(2 * np.pi * ti), np.r_[m1_tr[:2], m1_tr[:-2]]])
        X2 = build_ch2_X(Di)
        X3 = build_ch3_X(Bi)

        X_dual = np.column_stack([X1_m, X2])
        X_c13  = np.column_stack([X1_m, X3])
        X_tri  = np.column_stack([X1_m, X2, X3])

        r_c1   = fit_eval(X1_m, yi, tr40, cv40)
        r_c3   = fit_eval(np.column_stack([np.ones_like(yi), X3]), yi, tr40, cv40)
        r_dual = fit_eval(X_dual, yi, tr40, cv40)
        r_c13  = fit_eval(X_c13, yi, tr40, cv40)
        r_tri  = fit_eval(X_tri, yi, tr40, cv40)

        # Also strictly blind 1960-1970 hold-out (exact hold-out of baltic_gauges4!)
        r_c1_60  = fit_eval(X1_m, yi, tr60, cv60)
        r_tri_60 = fit_eval(X_tri, yi, tr60, cv60)

        # 50 PSD-matched surrogate nulls for Ch3 added on top of Dual (Ch1+Ch2)
        real_dcv = r_tri["cv40_r"] - r_dual["cv40_r"]
        null_dcv = []
        for Rbn_g in Rb_nulls_g:
            Xn = build_ch3_X(np.interp(ti, t_g, Rbn_g))
            rn = fit_eval(np.column_stack([X_dual, Xn]), yi, tr40, cv40)
            null_dcv.append(rn["cv40_r"] - r_dual["cv40_r"])
        p_ch3 = float(np.mean(np.array(null_dcv) >= real_dcv))

        # 3-Channel variance shares inside Tri-Channel fit
        n1, n2 = X1_m.shape[1], X2.shape[1]
        c1_sig = X1_m @ r_tri["ba"][:n1]
        c2_sig = X2   @ r_tri["ba"][n1:n1 + n2]
        c3_sig = X3   @ r_tri["ba"][n1 + n2:]
        vtot = np.var(c1_sig) + np.var(c2_sig) + np.var(c3_sig)
        sh1, sh2, sh3 = float(np.var(c1_sig) / vtot), float(np.var(c2_sig) / vtot), float(np.var(c3_sig) / vtot)

        results[label] = {
            "N": int(len(ti)),
            "ch1": {k: v for k, v in r_c1.items() if k not in ("pa", "pt", "ba", "bt")},
            "ch3_only": {k: v for k, v in r_c3.items() if k not in ("pa", "pt", "ba", "bt")},
            "dual_c12": {k: v for k, v in r_dual.items() if k not in ("pa", "pt", "ba", "bt")},
            "dual_c13": {k: v for k, v in r_c13.items() if k not in ("pa", "pt", "ba", "bt")},
            "tri_c123": {k: v for k, v in r_tri.items() if k not in ("pa", "pt", "ba", "bt")},
            "delta_tri_vs_dual_cv40": round(real_dcv, 4),
            "delta_tri_vs_ch1_cv40": round(r_tri["cv40_r"] - r_c1["cv40_r"], 4),
            "surrogate_p_ch3": round(p_ch3, 4),
            "cv60_ch1": r_c1_60["cv40_r"],
            "cv60_tri": r_tri_60["cv40_r"],
            "shares_c1_c2_c3": [round(sh1, 3), round(sh2, 3), round(sh3, 3)],
        }
        saved_series[label] = (ti, yi, r_c1, r_dual, r_tri)
        print(
            f"{label:11s} | {r_c1['cv40_r']:8.3f} {r_dual['cv40_r']:9.3f} {r_tri['cv40_r']:8.3f} "
            f"{real_dcv:+7.3f} {p_ch3:5.2f} | {r_tri['full_r']:8.3f} {r_tri['lp10_r']:5.2f} | "
            f"{r_c1_60['cv40_r']:+6.2f} -> {r_tri_60['cv40_r']:+6.2f} | "
            f"{100*sh1:2.0f}/{100*sh2:2.0f}/{100*sh3:2.0f}%"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2023.8 Intervals!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, 1.15], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Tri-Channel Post-FM Supermodel (Ch1: R_SOI + Ch2: D_MLR + Ch3: R_Baltic) on AMO / North Atlantic Family",
        fontsize=12.4, fontweight="bold"
    )

    plot_keys = ["AMO", "AMO_detr", "TNA", "TNA_detr", "NAO", "Helsinki14", "Baltic3pt"]
    xA = np.arange(len(plot_keys))
    w = 0.25

    # Panel A: Blind 1940-1970 CV Progression (Ch1 -> Dual Ch1+Ch2 -> Tri Ch1+Ch2+Ch3)
    axA = fig.add_subplot(gs[0, 0])
    for oi, (vals, col, lbl) in enumerate([
        ([results[k]["ch1"]["cv40_r"] for k in plot_keys],      "#1f5aa6", "Ch1 Only (R_SOI)"),
        ([results[k]["dual_c12"]["cv40_r"] for k in plot_keys], "#ff7f0e", "Dual (R_SOI + D_MLR)"),
        ([results[k]["tri_c123"]["cv40_r"] for k in plot_keys], "#d62728", "Tri-Channel (+R_Baltic)"),
    ]):
        bars = axA.bar(xA + (oi - 1) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.4, rotation=90)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_xticks(xA)
    axA.set_xticklabels(["AMO", "AMO\n(detr)", "TNA", "TNA\n(detr)", "NAO", "Helsinki\n#14", "Baltic\n3-pt"], fontsize=7.8)
    axA.set_ylabel("Strict Blind 1940–1970 CV r")
    axA.set_ylim(-0.20, 0.85)
    axA.set_title("A. Blind 1940–1970 CV Ladder: Ch1 → Dual (+D_MLR) → Tri (+R_Baltic)", fontsize=9.6, loc="left")
    axA.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: 3-Channel Variance Share Stacked Bar Chart (Ch1 Mf / Ch2 Draconic / Ch3 Baltic Bessel)
    axB = fig.add_subplot(gs[0, 1])
    s1 = np.array([results[k]["shares_c1_c2_c3"][0] * 100 for k in plot_keys])
    s2 = np.array([results[k]["shares_c1_c2_c3"][1] * 100 for k in plot_keys])
    s3 = np.array([results[k]["shares_c1_c2_c3"][2] * 100 for k in plot_keys])
    axB.bar(xA, s1, 0.55, color="#1f5aa6", label="Ch1: Exact Ada Mf (R_SOI)")
    axB.bar(xA, s2, 0.55, bottom=s1, color="#ff7f0e", label="Ch2: MLR Draconic (D_MLR)")
    axB.bar(xA, s3, 0.55, bottom=s1 + s2, color="#2ca02c", label="Ch3: Baltic Bessel (R_Baltic)")
    for i in range(len(plot_keys)):
        axB.text(i, 102, f"Full={results[plot_keys[i]]['tri_c123']['full_r']:.2f}", ha="center", fontsize=7.0)
    axB.set_xticks(xA)
    axB.set_xticklabels(["AMO", "AMO\n(detr)", "TNA", "TNA\n(detr)", "NAO", "Helsinki\n#14", "Baltic\n3-pt"], fontsize=7.8)
    axB.set_ylabel("Modeled Variance Share (%)")
    axB.set_ylim(0, 118)
    axB.set_title("B. 3-Channel Variance Decomposition Across the North Atlantic Family", fontsize=9.6, loc="left")
    axB.legend(loc="upper center", ncol=3, fontsize=7.0, framealpha=0.92)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Full-Interval Unfiltered AMO (1883.7-2023.8) — Observed BLUE vs Tri-Channel RED (+ Dual gray)
    axC = fig.add_subplot(gs[1, :])
    tA, yA, _, rA_du, rA_tr = saved_series["AMO"]
    axC.plot(tA, yA, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered AMO (z)")
    axC.plot(tA, rA_du["pa"], color="#888888", lw=0.80, ls="--", alpha=0.75,
             label=f"Dual (Ch1+Ch2): Full={rA_du['full_r']:.3f}, Blind CV40={rA_du['cv40_r']:.3f}, >10y={rA_du['lp10_r']:.3f}")
    axC.plot(tA, rA_tr["pa"], color="#d62728", lw=1.05, alpha=0.95,
             label=f"Tri-Channel (+R_Baltic): Full={rA_tr['full_r']:.3f}, Blind CV40={rA_tr['cv40_r']:.3f} (p={results['AMO']['surrogate_p_ch3']:.2f}), >10y={rA_tr['lp10_r']:.3f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axC.set_xlim(float(tA.min()), float(tA.max()))
    axC.set_ylabel("AMO (z)")
    axC.set_title("C. Full-Interval Unfiltered AMO (1883.7–2023.8): Observed (BLUE) vs. Tri-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval Unfiltered TNA (1883.7-2023.8) — Observed BLUE vs Tri-Channel RED (+ Dual gray)
    axD = fig.add_subplot(gs[2, :])
    tT, yT, _, rT_du, rT_tr = saved_series["TNA"]
    axD.plot(tT, yT, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered TNA (z)")
    axD.plot(tT, rT_du["pa"], color="#888888", lw=0.80, ls="--", alpha=0.75,
             label=f"Dual (Ch1+Ch2): Full={rT_du['full_r']:.3f}, Blind CV40={rT_du['cv40_r']:.3f}, >10y={rT_du['lp10_r']:.3f}")
    axD.plot(tT, rT_tr["pa"], color="#d62728", lw=1.05, alpha=0.95,
             label=f"Tri-Channel (+R_Baltic): Full={rT_tr['full_r']:.3f}, Blind CV40={rT_tr['cv40_r']:.3f} (p={results['TNA']['surrogate_p_ch3']:.2f}), >10y={rT_tr['lp10_r']:.3f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axD.set_xlim(float(tT.min()), float(tT.max()))
    axD.set_xlabel("Year")
    axD.set_ylabel("TNA (z)")
    axD.set_title("D. Full-Interval Unfiltered TNA (1883.7–2023.8): Observed (BLUE) vs. Tri-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
