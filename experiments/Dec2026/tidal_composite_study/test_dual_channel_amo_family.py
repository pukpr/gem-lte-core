#!/usr/bin/env python3
"""
Dual-Channel Post-FM Supermodel Applied to the AMO / North Atlantic Family
==========================================================================
Applies the exact same Channel 1 (Exact Ada Mf R_SOI, tau=16.7 yr) + Channel 2
(MLR Draconic-Monthly D_MLR, tau=56 yr, +5 DOF: D_MLR + H=[1,3]) to:
  1. AMO        (Atlantic Multidecadal Oscillation, raw + linear-detrended)
  2. TNA        (Tropical North Atlantic SST, raw + linear-detrended)
  3. NAO        (North Atlantic Oscillation, fast atmospheric)
  4. Helsinki14 (PSMSL #14 Baltic MSL, smooth)
  5. Baltic3pt  (Baltic 3-gauge annual-notch fast MSL)

Evaluates strict 1940-1970 blind hold-out CV, 50 PSD-matched surrogate nulls (D_null),
multidecadal (>10 yr) vs interannual (<10 yr) skill, Channel-2 variance share, and
Channel-2 waveform alignment against the Pacific (SOI+PDO) Channel-2 mode!
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, integrate_mlr_leaky, build_winding_X
)
from test_dual_channel_soi_pdo_cofit import make_surrogate, lowpass_10yr, fit_eval

OUT_JSON = STUDY_DIR / "dual_channel_amo_family.json"
OUT_PNG = STUDY_DIR / "dual_channel_amo_family.png"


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

    # Precompute 50 surrogate D_null manifolds once for fast, consistent null testing
    D_nulls_g = [make_surrogate(D_mlr_g, seed=3000 + s) for s in range(50)]

    # Reference Pacific (SOI+PDO) Channel-2 vector on D_MLR
    def get_pacific_ch2_vec(name, t_lo, t_hi):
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
        return np.linalg.lstsq(X2[tr], resid[tr], rcond=None)[0]

    b2_SOI = get_pacific_ch2_vec("SOI", 1883.66, 2017.46)
    b2_PDO = get_pacific_ch2_vec("PDO", 1900.0, 2024.0)

    # Evaluate all 5 AMO-family indices (plus linear-detrended AMO & TNA to separate secular warming!)
    targets = [
        ("AMO",        "AMO",        False),
        ("AMO_detr",   "AMO",        True),
        ("TNA",        "TNA",        False),
        ("TNA_detr",   "TNA",        True),
        ("NAO",        "NAO",        False),
        ("Helsinki14", "Helsinki14", False),
        ("Baltic3pt",  "Baltic3pt",  False),
    ]

    print("=== DUAL-CHANNEL POST-FM SUPERMODEL ON AMO / NORTH ATLANTIC FAMILY (STRICT 1940-1970 BLIND CV) ===")
    print(f"{'Index':12s} | {'N':>4s} | {'Ch1 Full/CV':>13s} | {'Ch2 Full/CV':>13s} | {'DUAL Full/CV':>13s} {'ΔCV40':>7s} {'p':>5s} | {'>10y C1->DU':>13s} | {'Ch2%':>5s} {'r_Pac':>6s}")
    print("-" * 116)

    results = {}
    saved_series = {}

    for label, key, detrend in targets:
        ti = idxs[key]["t"]
        yi = idxs[key]["y"].copy()
        mk = (ti >= 1883.66) & (ti <= 2024.0)
        ti, yi = ti[mk], yi[mk]
        cv = (ti > 1940.0) & (ti < 1970.0)
        tr = ~cv
        if detrend:
            # Fit linear secular trend strictly on training set (~1940-70)
            slp, icp = np.polyfit(ti[tr], yi[tr], 1)
            yi = yi - (slp * ti + icp)
            yi = (yi - np.mean(yi[tr])) / np.std(yi[tr])

        Ri = np.interp(ti, t_g, R_ada_g)
        Di = np.interp(ti, t_g, D_mlr_g)
        X1 = build_winding_X(Ri, ada_k7)
        b1_tr = np.linalg.lstsq(X1[tr], yi[tr], rcond=None)[0]
        m1_tr = X1 @ b1_tr
        X1_math = np.column_stack([X1, m1_tr * np.cos(2 * np.pi * ti), m1_tr * np.sin(2 * np.pi * ti), np.r_[m1_tr[:2], m1_tr[:-2]]])
        X2 = build_ch2_X(Di, (1, 3))

        r_c1 = fit_eval(X1_math, yi, tr, cv)
        r_c2 = fit_eval(np.column_stack([np.ones_like(yi), X2]), yi, tr, cv)
        r_du = fit_eval(np.column_stack([X1_math, X2]), yi, tr, cv)

        # Surrogate Null Test
        real_dcv = r_du["cv40_r"] - r_c1["cv40_r"]
        null_dcv = []
        for Dn_g in D_nulls_g:
            Xn = build_ch2_X(np.interp(ti, t_g, Dn_g), (1, 3))
            rn = fit_eval(np.column_stack([X1_math, Xn]), yi, tr, cv)
            null_dcv.append(rn["cv40_r"] - r_c1["cv40_r"])
        p_dcv = float(np.mean(np.array(null_dcv) >= real_dcv))
        p95_dcv = float(np.percentile(null_dcv, 95))

        # Variance share of Ch2 & waveform correlation against Pacific (SOI+PDO) Ch2
        n1 = X1_math.shape[1]
        comp1 = X1_math @ r_du["ba"][:n1]
        comp2 = X2 @ r_du["ba"][n1:]
        var_ch2 = float(np.var(comp2) / (np.var(comp1) + np.var(comp2)))
        var_ch2_lp = float(np.var(lowpass_10yr(comp2)) / (np.var(lowpass_10yr(comp1)) + np.var(lowpass_10yr(comp2))))

        w_pac = 0.5 * ((X2 @ b2_SOI) / np.std(X2 @ b2_SOI) + (X2 @ b2_PDO) / np.std(X2 @ b2_PDO))
        r_pac = corr(comp2, w_pac)

        # Also test 100% blind Pacific Ch2 transfer (+1 scalar) onto this Atlantic index!
        r_blind_pac = fit_eval(np.column_stack([X1_math, w_pac]), yi, tr, cv)

        results[label] = {
            "N": int(len(ti)),
            "ch1": {k: v for k, v in r_c1.items() if k not in ("pa", "pt", "ba", "bt")},
            "ch2": {k: v for k, v in r_c2.items() if k not in ("pa", "pt", "ba", "bt")},
            "dual": {k: v for k, v in r_du.items() if k not in ("pa", "pt", "ba", "bt")},
            "delta_full_r": round(r_du["full_r"] - r_c1["full_r"], 4),
            "delta_cv40": round(real_dcv, 4),
            "surrogate_p95_dcv": round(p95_dcv, 4),
            "surrogate_p_dcv": round(p_dcv, 4),
            "ch2_var_share": round(var_ch2, 4),
            "ch2_var_share_gt10yr": round(var_ch2_lp, 4),
            "ch2_corr_vs_pacific": round(r_pac, 4),
            "blind_pac_transfer_cv40": r_blind_pac["cv40_r"],
            "blind_pac_transfer_dcv40": round(r_blind_pac["cv40_r"] - r_c1["cv40_r"], 4),
        }
        saved_series[label] = (ti, yi, r_c1, r_du, comp2, w_pac)
        print(
            f"{label:12s} | {len(ti):4d} | {r_c1['full_r']:6.3f}/{r_c1['cv40_r']:6.3f} | "
            f"{r_c2['full_r']:6.3f}/{r_c2['cv40_r']:6.3f} | {r_du['full_r']:6.3f}/{r_du['cv40_r']:6.3f} "
            f"{real_dcv:+7.4f} {p_dcv:5.2f} | {r_c1['lp10_r']:5.2f}->{r_du['lp10_r']:5.2f} | "
            f"{100*var_ch2:4.1f}% {r_pac:+6.2f}"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full Intervals!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, 1.15], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Dual-Channel Post-FM Supermodel (Ch1: Exact Ada Mf + Ch2: MLR Draconic D_MLR) Applied to the AMO / North Atlantic Family",
        fontsize=12.4, fontweight="bold"
    )

    # Panel A: Full r & Blind CV40 across the AMO family (Ch1 Only vs Dual Ch1+Ch2)
    axA = fig.add_subplot(gs[0, 0])
    plot_keys = ["AMO", "AMO_detr", "TNA", "TNA_detr", "NAO", "Helsinki14", "Baltic3pt"]
    xA = np.arange(len(plot_keys))
    w = 0.20
    for oi, (vals, col, lbl) in enumerate([
        ([results[k]["ch1"]["full_r"] for k in plot_keys],  "#1f5aa6", "Ch1 Full r"),
        ([results[k]["dual"]["full_r"] for k in plot_keys], "#d62728", "Dual Full r"),
        ([results[k]["ch1"]["cv40_r"] for k in plot_keys],  "#87ceeb", "Ch1 Blind CV40"),
        ([results[k]["dual"]["cv40_r"] for k in plot_keys], "#ff7f0e", "Dual Blind CV40"),
    ]):
        bars = axA.bar(xA + (oi - 1.5) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.014, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.2, rotation=90)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_xticks(xA)
    axA.set_xticklabels(["AMO", "AMO\n(detr)", "TNA", "TNA\n(detr)", "NAO", "Helsinki\n#14", "Baltic\n3-pt"], fontsize=7.8)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(-0.25, 1.05)
    axA.set_title("A. AMO-Family Skill: Ch1 Only vs. Dual Ch1 + Ch2 (Full & Blind 1940–70 CV)", fontsize=9.6, loc="left")
    axA.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Channel-2 Variance Share & Surrogate-Null Significance (ΔCV40)
    axB = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(plot_keys))
    dcvs = [results[k]["delta_cv40"] for k in plot_keys]
    cols = ["#2ca02c" if (results[k]["surrogate_p_dcv"] <= 0.05 and results[k]["delta_cv40"] > 0)
            else ("#ff9800" if results[k]["delta_cv40"] > 0 else "#d62728") for k in plot_keys]
    axB.barh(y_pos, dcvs, color=cols, edgecolor="#333333", lw=0.5)
    axB.axvline(0, color="#333333", lw=0.8)
    axB.set_yticks(y_pos)
    axB.set_yticklabels(plot_keys, fontsize=8.3)
    axB.invert_yaxis()
    for i, k in enumerate(plot_keys):
        r = results[k]
        off = 0.008 if r["delta_cv40"] >= 0 else -0.008
        ha = "left" if r["delta_cv40"] >= 0 else "right"
        axB.text(r["delta_cv40"] + off, i, f"{r['delta_cv40']:+.3f} (p={r['surrogate_p_dcv']:.2f}, Ch2={100*r['ch2_var_share']:.0f}%)",
                 va="center", ha=ha, fontsize=7.2)
    axB.set_xlabel("Strict Blind 1940–1970 CV Lift Δr (Dual − Ch1 Only)")
    axB.set_xlim(min(dcvs) - 0.14, max(dcvs) + 0.22)
    axB.set_title("B. Blind 1940–1970 CV Lift & Channel-2 Share (Green = Beats 95% Surrogates)", fontsize=9.5, loc="left")
    axB.grid(True, axis="x", alpha=0.25)

    # Panel C: Full-Interval AMO (1883.7-2024) — Observed BLUE vs Dual Ch1+Ch2 RED (+ Ch1 gray)
    axC = fig.add_subplot(gs[1, :])
    tA, yA, rA_c1, rA_du, _, _ = saved_series["AMO"]
    axC.plot(tA, yA, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered AMO (z)")
    axC.plot(tA, rA_c1["pa"], color="#888888", lw=0.85, ls="--", alpha=0.75,
             label=f"Ch1 Only (R_SOI): Full={rA_c1['full_r']:.3f}, Blind CV={rA_c1['cv40_r']:.3f}, >10y={rA_c1['lp10_r']:.3f}")
    axC.plot(tA, rA_du["pa"], color="#d62728", lw=1.05, alpha=0.95,
             label=f"Dual Ch1+Ch2 (+D_MLR): Full={rA_du['full_r']:.3f}, Blind CV={rA_du['cv40_r']:.3f} (p={results['AMO']['surrogate_p_dcv']:.2f}), >10y={rA_du['lp10_r']:.3f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axC.set_xlim(float(tA.min()), float(tA.max()))
    axC.set_ylabel("AMO (z)")
    axC.set_title("C. Full-Interval Unfiltered AMO (1883.7–2024): Observed (BLUE) vs. Dual-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval TNA (1883.7-2024) — Observed BLUE vs Dual Ch1+Ch2 RED (+ Ch1 gray)
    axD = fig.add_subplot(gs[2, :])
    tT, yT, rT_c1, rT_du, _, _ = saved_series["TNA"]
    axD.plot(tT, yT, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered TNA (z)")
    axD.plot(tT, rT_c1["pa"], color="#888888", lw=0.85, ls="--", alpha=0.75,
             label=f"Ch1 Only (R_SOI): Full={rT_c1['full_r']:.3f}, Blind CV={rT_c1['cv40_r']:.3f}, >10y={rT_c1['lp10_r']:.3f}")
    axD.plot(tT, rT_du["pa"], color="#d62728", lw=1.05, alpha=0.95,
             label=f"Dual Ch1+Ch2 (+D_MLR): Full={rT_du['full_r']:.3f}, Blind CV={rT_du['cv40_r']:.3f} (p={results['TNA']['surrogate_p_dcv']:.2f}), >10y={rT_du['lp10_r']:.3f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axD.set_xlim(float(tT.min()), float(tT.max()))
    axD.set_xlabel("Year")
    axD.set_ylabel("TNA (z)")
    axD.set_title("D. Full-Interval Unfiltered TNA (1883.7–2024): Observed (BLUE) vs. Dual-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
