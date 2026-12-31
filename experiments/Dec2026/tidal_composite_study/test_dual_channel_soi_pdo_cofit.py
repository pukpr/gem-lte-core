#!/usr/bin/env python3
"""
Dual-Channel Post-FM Supermodel Test: Does the Orthogonal 2nd Channel (MLR Draconic D_MLR)
Emerge Even More Strongly on PDO & a Joint SOI + PDO Co-Fit?
==========================================================================================
Tests Channel 1 (Exact Ada Mf-heavy R_SOI, tau=16.7 yr) + Channel 2 (MLR Draconic-Monthly
D_MLR, tau=56 yr, +5 DOF: D_MLR + 1st & 3rd windings) on:
  1. Unfiltered SOI (1883.7-2017.4, N=1606)
  2. Unfiltered PDO (1900.0-2024.0, N=1488)
  3. Joint SOI + PDO Co-Fit (shared Channel-2 winding vector across both indices!)
  4. Multidecadal (>10 yr) vs Interannual (<10 yr) variance decomposition of Channel 1 vs Channel 2
  5. Phase-Randomized Surrogate Null Control (50 surrogates D_null with identical PSD to D_MLR)
     to verify statistical significance of the 1940-1970 Blind CV gain on BOTH SOI and PDO!
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, integrate_mlr_leaky, build_winding_X
)

OUT_JSON = STUDY_DIR / "dual_channel_soi_pdo_cofit.json"
OUT_PNG = STUDY_DIR / "dual_channel_soi_pdo_cofit.png"


def make_surrogate(x, seed):
    rng = np.random.default_rng(seed)
    mu = np.mean(x)
    F = np.fft.rfft(x - mu)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
    ph[0] = 0.0
    if len(x) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x)) + mu


def lowpass_10yr(x, dt=1.0 / 12.0):
    """Zero-phase FFT low-pass (< 0.10 cpy, periods > 10 yr) for multidecadal band check."""
    f = np.fft.rfftfreq(len(x), d=dt)
    F = np.fft.rfft(x - np.mean(x))
    F[f > 0.10] = 0.0
    return np.fft.irfft(F, n=len(x))


def fit_eval(X, y, tr, cv, ridge=1e-6):
    ba = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)
    pa = X @ ba
    bt = np.linalg.solve(X[tr].T @ X[tr] + ridge * np.eye(X.shape[1]), X[tr].T @ y[tr])
    pt = X @ bt
    lp_y = lowpass_10yr(y)
    lp_pa = lowpass_10yr(pa)
    hp_y = y - lp_y
    hp_pa = pa - lp_pa
    return {
        "full_r": round(corr(y, pa), 4),
        "r2": round(corr(y, pa) ** 2, 4),
        "tr_r": round(corr(y[tr], pt[tr]), 4),
        "cv40_r": round(corr(y[cv], pt[cv]), 4),
        "lp10_r": round(corr(lp_y, lp_pa), 4),
        "hp10_r": round(corr(hp_y, hp_pa), 4),
        "pa": pa,
        "pt": pt,
        "ba": ba,
        "bt": bt,
    }


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Channel 1: Exact Ada Mf-heavy R_SOI (lag=3)
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # Channel 2: MLR Draconic-monthly D_MLR (tau=56 yr)
    D_mlr_g = integrate_mlr_leaky(t_g, ep["O_Drac_MLR"], imp_stride=3, scale_to_mlr=True)
    k_mlr_base = 134.62 / (2.0 * np.pi)

    def build_ch2_X(D, harms=(1, 3)):
        cols = [D]
        for h in harms:
            cols.append(np.sin(2.0 * np.pi * h * k_mlr_base * D))
            cols.append(np.cos(2.0 * np.pi * h * k_mlr_base * D))
        return np.column_stack(cols)

    # Prepare SOI (1883.7-2017.4) and PDO (1900.0-2024.0)
    datasets = {}
    for name, t_lo, t_hi in [("SOI", 1883.66, 2017.46), ("PDO", 1900.0, 2024.0)]:
        ti, yi = idxs[name]["t"], idxs[name]["y"]
        m = (ti >= t_lo) & (ti <= t_hi)
        ti, yi = ti[m], yi[m]
        cv = (ti > 1940.0) & (ti < 1970.0)
        tr = ~cv
        Ri = np.interp(ti, t_g, R_ada_g)
        Di = np.interp(ti, t_g, D_mlr_g)
        X1 = build_winding_X(Ri, ada_k7)
        # Add MATHIEU_ANN + IR(lag=2) using training-only base for strict CV honesty
        b1_tr = np.linalg.lstsq(X1[tr], yi[tr], rcond=None)[0]
        m1_tr = X1 @ b1_tr
        m1_lag2_tr = np.r_[m1_tr[:2], m1_tr[:-2]]
        X1_math = np.column_stack([X1, m1_tr * np.cos(2 * np.pi * ti), m1_tr * np.sin(2 * np.pi * ti), m1_lag2_tr])

        X2_h13 = build_ch2_X(Di, (1, 3))
        X2_h135 = build_ch2_X(Di, (1, 3, 5))
        datasets[name] = {
            "t": ti, "y": yi, "tr": tr, "cv": cv, "R": Ri, "D": Di,
            "X1": X1, "X1_math": X1_math, "X2_h13": X2_h13, "X2_h135": X2_h135,
        }

    print("=== 1. STANDALONE & DUAL-CHANNEL COMPARISON: SOI vs. PDO (STRICT 1940-1970 BLIND CV) ===")
    print(f"{'Index & Model':44s} | {'DOF':>3s} | {'Full r':>6s} {'R^2':>6s} | {'Tr r':>6s} {'CV40':>6s} {'ΔCV40':>7s} | {'>10y r':>6s} {'<10y r':>6s}")
    print("-" * 108)

    res_summary = {}
    saved_models = {}
    for name in ("SOI", "PDO"):
        d = datasets[name]
        y, tr, cv = d["y"], d["tr"], d["cv"]
        r_c1 = fit_eval(d["X1_math"], y, tr, cv)
        r_c2 = fit_eval(np.column_stack([np.ones_like(y), d["X2_h13"]]), y, tr, cv)
        r_dual = fit_eval(np.column_stack([d["X1_math"], d["X2_h13"]]), y, tr, cv)
        r_dual5 = fit_eval(np.column_stack([d["X1_math"], d["X2_h135"]]), y, tr, cv)

        # Surrogate Null Test (50 phase-randomized D_null manifolds with identical PSD to D_MLR!)
        null_dcv = []
        null_dfull = []
        for s_i in range(50):
            D_null_g = make_surrogate(D_mlr_g, seed=1000 + s_i)
            D_null = np.interp(d["t"], t_g, D_null_g)
            X_null = build_ch2_X(D_null, (1, 3))
            rn = fit_eval(np.column_stack([d["X1_math"], X_null]), y, tr, cv)
            null_dcv.append(rn["cv40_r"] - r_c1["cv40_r"])
            null_dfull.append(rn["full_r"] - r_c1["full_r"])
        real_dcv = r_dual["cv40_r"] - r_c1["cv40_r"]
        p_dcv = float(np.mean(np.array(null_dcv) >= real_dcv))
        p95_dcv = float(np.percentile(null_dcv, 95))

        # Extract isolated Channel 1 and Channel 2 contributions inside the Dual fit
        n1 = d["X1_math"].shape[1]
        comp1 = d["X1_math"] @ r_dual["ba"][:n1]
        comp2 = d["X2_h13"] @ r_dual["ba"][n1:]
        var_share_ch2 = float(np.var(comp2) / (np.var(comp1) + np.var(comp2)))
        var_share_ch2_lp = float(np.var(lowpass_10yr(comp2)) / (np.var(lowpass_10yr(comp1)) + np.var(lowpass_10yr(comp2))))

        res_summary[name] = {
            "ch1_only": {k: v for k, v in r_c1.items() if k not in ("pa", "pt", "ba", "bt")},
            "ch2_only": {k: v for k, v in r_c2.items() if k not in ("pa", "pt", "ba", "bt")},
            "dual_h13": {k: v for k, v in r_dual.items() if k not in ("pa", "pt", "ba", "bt")},
            "dual_h135": {k: v for k, v in r_dual5.items() if k not in ("pa", "pt", "ba", "bt")},
            "delta_full_r": round(r_dual["full_r"] - r_c1["full_r"], 4),
            "delta_cv40": round(real_dcv, 4),
            "delta_lp10": round(r_dual["lp10_r"] - r_c1["lp10_r"], 4),
            "ch2_var_share_total": round(var_share_ch2, 4),
            "ch2_var_share_gt10yr": round(var_share_ch2_lp, 4),
            "surrogate_null_p95_dcv": round(p95_dcv, 4),
            "surrogate_p_value_dcv": round(p_dcv, 4),
        }
        saved_models[name] = (d, r_c1, r_dual, comp1, comp2)

        for lbl, rec, dof in [
            (f"{name}: Ch1 Only (Exact Ada Mf + Mathieu/IR)", r_c1, n1),
            (f"{name}: Ch2 Only (MLR Draconic H=[1,3])",      r_c2, 6),
            (f"{name}: DUAL Ch1 + Ch2 (H=[1,3], +5 DOF)",     r_dual, n1 + 5),
            (f"{name}: DUAL Ch1 + Ch2 (H=[1,3,5], +7 DOF)",   r_dual5, n1 + 7),
        ]:
            dcv = rec["cv40_r"] - r_c1["cv40_r"]
            print(f"{lbl:44s} | {dof:3d} | {rec['full_r']:6.4f} {rec['r2']:6.4f} | {rec['tr_r']:6.4f} {rec['cv40_r']:6.4f} {dcv:+7.4f} | {rec['lp10_r']:6.4f} {rec['hp10_r']:6.4f}")
        print(f"  -> {name} Ch2 variance share: {100*var_share_ch2:.1f}% total, {100*var_share_ch2_lp:.1f}% multidecadal (>10y) | Surrogate Null p95 ΔCV={p95_dcv:+.4f}, p={p_dcv:.3f}\n")

    # =========================================================================
    # 2. JOINT SOI + PDO CO-FIT: SHARED CHANNEL-2 VECTOR (1 SINGLE SHARED DIRECTION!)
    #    Tests whether the EXACT SAME Channel-2 phase/amplitude vector fitted jointly
    #    (or trained on PDO and transferred blindly to SOI, and vice-versa!) generalizes!
    # =========================================================================
    dS, dP = datasets["SOI"], datasets["PDO"]
    # Residuals of Ch1 on training set (~1940-1970)
    eS_tr = dS["y"] - saved_models["SOI"][1]["pt"]
    eP_tr = dP["y"] - saved_models["PDO"][1]["pt"]

    # Fit Channel-2 vector strictly on PDO train -> transfer BLIND to SOI (and vice versa!)
    b2_from_PDO = np.linalg.lstsq(dP["X2_h13"][dP["tr"]], eP_tr[dP["tr"]], rcond=None)[0]
    b2_from_SOI = np.linalg.lstsq(dS["X2_h13"][dS["tr"]], eS_tr[dS["tr"]], rcond=None)[0]
    # Joint pooled Channel-2 vector (fitted simultaneously on SOI_tr + PDO_tr -> 1 shared 5-vector!)
    X2_joint_tr = np.vstack([dS["X2_h13"][dS["tr"]], dP["X2_h13"][dP["tr"]]])
    e_joint_tr = np.concatenate([eS_tr[dS["tr"]], eP_tr[dP["tr"]]])
    b2_joint = np.linalg.lstsq(X2_joint_tr, e_joint_tr, rcond=None)[0]

    # Measure cosine alignment of the SOI and PDO Channel-2 residual projections!
    proj_S_on_P = dP["X2_h13"] @ b2_from_SOI
    proj_P_on_P = dP["X2_h13"] @ b2_from_PDO
    ch2_pattern_corr = corr(proj_S_on_P, proj_P_on_P)

    # Evaluate shared-vector co-fit (only 1 scalar gain per index on the shared Channel-2 waveform!)
    s_shared_SOI = dS["X2_h13"] @ b2_joint
    s_shared_PDO = dP["X2_h13"] @ b2_joint
    r_cofit_SOI = fit_eval(np.column_stack([dS["X1_math"], s_shared_SOI]), dS["y"], dS["tr"], dS["cv"])
    r_cofit_PDO = fit_eval(np.column_stack([dP["X1_math"], s_shared_PDO]), dP["y"], dP["tr"], dP["cv"])

    # Cross-index blind transfer: add PDO's frozen Ch2 waveform (1 scalar) to SOI, and SOI's to PDO!
    r_x_PtoS = fit_eval(np.column_stack([dS["X1_math"], dS["X2_h13"] @ b2_from_PDO]), dS["y"], dS["tr"], dS["cv"])
    r_x_StoP = fit_eval(np.column_stack([dP["X1_math"], dP["X2_h13"] @ b2_from_SOI]), dP["y"], dP["tr"], dP["cv"])

    print("=== 2. JOINT SOI + PDO CO-FIT & CROSS-INDEX CHANNEL-2 TRANSFER ===")
    print(f"  Channel-2 Waveform Correlation (SOI-fitted vs PDO-fitted on D_MLR): r = {ch2_pattern_corr:+.4f}")
    print(f"  Joint Shared-Ch2 Co-Fit (+1 scalar/index) -> SOI: Full={r_cofit_SOI['full_r']:.4f}, Blind CV40={r_cofit_SOI['cv40_r']:.4f} (Δ={r_cofit_SOI['cv40_r']-res_summary['SOI']['ch1_only']['cv40_r']:+.4f})")
    print(f"  Joint Shared-Ch2 Co-Fit (+1 scalar/index) -> PDO: Full={r_cofit_PDO['full_r']:.4f}, Blind CV40={r_cofit_PDO['cv40_r']:.4f} (Δ={r_cofit_PDO['cv40_r']-res_summary['PDO']['ch1_only']['cv40_r']:+.4f})")
    print(f"  Cross-Transfer (PDO Ch2 -> SOI, +1 scalar): SOI Blind CV40 = {r_x_PtoS['cv40_r']:.4f} (Δ={r_x_PtoS['cv40_r']-res_summary['SOI']['ch1_only']['cv40_r']:+.4f})")
    print(f"  Cross-Transfer (SOI Ch2 -> PDO, +1 scalar): PDO Blind CV40 = {r_x_StoP['cv40_r']:.4f} (Δ={r_x_StoP['cv40_r']-res_summary['PDO']['ch1_only']['cv40_r']:+.4f})")

    res_summary["joint_cofit"] = {
        "ch2_waveform_corr_SOI_vs_PDO": round(ch2_pattern_corr, 4),
        "shared_cofit_SOI": {k: v for k, v in r_cofit_SOI.items() if k not in ("pa", "pt", "ba", "bt")},
        "shared_cofit_PDO": {k: v for k, v in r_cofit_PDO.items() if k not in ("pa", "pt", "ba", "bt")},
        "cross_PDO_to_SOI_cv40": r_x_PtoS["cv40_r"],
        "cross_SOI_to_PDO_cv40": r_x_StoP["cv40_r"],
    }
    OUT_JSON.write_text(json.dumps(res_summary, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full Intervals!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, 1.15], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Dual-Channel Post-FM Supermodel (Ch1: Exact Ada Mf + Ch2: MLR Draconic D_MLR): SOI & PDO Co-Fit Substantiation",
        fontsize=12.6, fontweight="bold"
    )

    # Panel A: SOI vs PDO Skill Lift (Ch1 Only vs Ch2 Only vs Dual vs Joint Shared Co-Fit)
    axA = fig.add_subplot(gs[0, 0])
    cats = ["SOI\nFull r", "SOI\nBlind CV", "PDO\nFull r", "PDO\nBlind CV", "PDO\n>10yr Band"]
    xA = np.arange(len(cats))
    w = 0.25
    v_c1 = [res_summary["SOI"]["ch1_only"]["full_r"], res_summary["SOI"]["ch1_only"]["cv40_r"],
            res_summary["PDO"]["ch1_only"]["full_r"], res_summary["PDO"]["ch1_only"]["cv40_r"],
            res_summary["PDO"]["ch1_only"]["lp10_r"]]
    v_du = [res_summary["SOI"]["dual_h13"]["full_r"], res_summary["SOI"]["dual_h13"]["cv40_r"],
            res_summary["PDO"]["dual_h13"]["full_r"], res_summary["PDO"]["dual_h13"]["cv40_r"],
            res_summary["PDO"]["dual_h13"]["lp10_r"]]
    v_cf = [r_cofit_SOI["full_r"], r_cofit_SOI["cv40_r"],
            r_cofit_PDO["full_r"], r_cofit_PDO["cv40_r"], r_cofit_PDO["lp10_r"]]
    for oi, (vals, col, lbl) in enumerate([
        (v_c1, "#1f5aa6", "Ch1 Only (Exact Ada Mf + Mathieu/IR)"),
        (v_du, "#d62728", "Dual Ch1 + Ch2 (D_MLR, +5 DOF)"),
        (v_cf, "#2ca02c", "Joint Shared-Ch2 Co-Fit (+1 scalar/index)"),
    ]):
        bars = axA.bar(xA + (oi - 1) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.014, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.0)
    axA.set_xticks(xA)
    axA.set_xticklabels(cats, fontsize=8.3)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(0.0, 1.06)
    axA.set_title("A. Channel-2 Emergence: SOI vs. PDO & Shared Co-Fit Lift", fontsize=9.8, loc="left")
    axA.legend(loc="upper center", ncol=1, fontsize=7.2, framealpha=0.93)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Channel-2 Variance Share & Shared Waveform Alignment (SOI-fit vs PDO-fit on D_MLR)
    axB = fig.add_subplot(gs[0, 1])
    tP = dP["t"]
    axB.plot(tP, (proj_P_on_P - np.mean(proj_P_on_P)) / np.std(proj_P_on_P), color="#1f5aa6", lw=1.25,
             label="Ch2 Waveform Fitted on PDO Residual")
    axB.plot(tP, (proj_S_on_P - np.mean(proj_S_on_P)) / np.std(proj_S_on_P), color="#d62728", lw=1.15, ls="--",
             label=f"Ch2 Waveform Fitted on SOI Residual (r = {ch2_pattern_corr:+.3f})")
    axB.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axB.set_xlim(1900.0, 2024.0)
    axB.set_ylabel("Normalized Ch2 Signal (z)")
    axB.set_title(
        f"B. Independent Ch2 Waveforms on D_MLR: PDO vs. SOI (r={ch2_pattern_corr:+.3f}; PDO >10y Share={100*res_summary['PDO']['ch2_var_share_gt10yr']:.0f}%)",
        fontsize=9.5, loc="left"
    )
    axB.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: Full-Interval Unfiltered PDO (1900-2024) — Observed BLUE vs Dual Ch1+Ch2 RED (+ Ch1-only gray)
    axC = fig.add_subplot(gs[1, :])
    dP_m, rP_c1, rP_du, _, _ = saved_models["PDO"]
    axC.plot(dP_m["t"], dP_m["y"], color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed Unfiltered PDO (z)")
    axC.plot(dP_m["t"], rP_c1["pa"], color="#888888", lw=0.80, ls="--", alpha=0.75,
             label=f"Ch1 Only (R_SOI): Full={rP_c1['full_r']:.3f}, Blind CV={rP_c1['cv40_r']:.3f}, >10y={rP_c1['lp10_r']:.3f}")
    axC.plot(dP_m["t"], rP_du["pa"], color="#d62728", lw=1.05, alpha=0.95,
             label=f"Dual Ch1+Ch2 (+D_MLR): Full={rP_du['full_r']:.3f}, Blind CV={rP_du['cv40_r']:.3f} (p={res_summary['PDO']['surrogate_p_value_dcv']:.2f}), >10y={rP_du['lp10_r']:.3f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axC.set_xlim(1900.0, 2024.0)
    axC.set_ylabel("PDO (z)")
    axC.set_title("C. Full-Interval Unfiltered PDO (1900–2024): Observed (BLUE) vs. Dual-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval Unfiltered SOI (1883.7-2017.4) — Observed BLUE vs Dual Ch1+Ch2 RED
    axD = fig.add_subplot(gs[2, :])
    dS_m, rS_c1, rS_du, _, _ = saved_models["SOI"]
    axD.plot(dS_m["t"], dS_m["y"], color="#1f5aa6", lw=0.80, alpha=0.85, label="Observed Unfiltered SOI (z)")
    axD.plot(dS_m["t"], rS_du["pa"], color="#d62728", lw=0.95, alpha=0.92,
             label=f"Dual Ch1+Ch2 (+D_MLR): Full={rS_du['full_r']:.4f} (vs {rS_c1['full_r']:.4f}), Blind CV={rS_du['cv40_r']:.4f} (Δ={res_summary['SOI']['delta_cv40']:+.4f}, p={res_summary['SOI']['surrogate_p_value_dcv']:.2f})")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axD.set_xlim(1883.70, 2017.46)
    axD.set_xlabel("Year")
    axD.set_ylabel("SOI (z)")
    axD.set_title("D. Full-Interval Unfiltered SOI (1883.7–2017.4): Observed (BLUE) vs. Dual-Channel Supermodel (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
