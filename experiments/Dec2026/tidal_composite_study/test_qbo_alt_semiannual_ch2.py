#!/usr/bin/env python3
"""
QBO-Native Channel 2: Pure Draconic (27.2122 d) + Alternating-Sign Semiannual Impulses
=======================================================================================
Physics:
  An alternating-sign semiannual impulse (+1 at t0, -1 at t0 + 0.5 yr) has ONLY ODD
  harmonics (1, 3, 5, ..., 13, 15 cpy). Its 13th harmonic aliases the pure lunar
  Draconic month (27.2122208 d -> 13.42199 cpy) directly to:
      f_alias = 13.42199 - 13.0 = 0.42199 cpy  (T = 2.3697 yr = 28.44 mo = QBO!)
  while eliminating even-harmonic (12, 14 cpy) contamination and updating the manifold
  every 6 months instead of every 12 months!

Tests 3 ultra-simple QBO-native Channel-2 formulations (fitted ONLY on QBO30/50/70
1953-1990 Train -> strictly blind 1990-2024 Hold-Out; NEVER seeing SOI/NINO34/PDO/AMO!):
  Q1. Pure 1-Line Draconic (27.2122 d) + Alternating Semiannual Impulse + Leaky (4 params!)
  Q2. Pure Draconic + Nodal-Modulated Draconic (18.6 yr N) + Alt-Semiannual + Leaky (6 params!)
  Q3. Pure Draconic + Tropical/Mm Sideband + Alt-Semiannual + Leaky (8 params!)

Then freezes the best QBO-fitted Channel 2 and tests it 100% BLIND (zero ENSO/PDO leakage!)
as Channel 2 on top of Ch1 (R_SOI) for SOI, EMI, PDO, and AMO (1940-1970 Blind CV)!
"""
import json
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, YR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, build_winding_X
)
from test_dual_channel_soi_pdo_cofit import make_surrogate

OUT_JSON = STUDY_DIR / "qbo_alt_semiannual_ch2.json"
OUT_PNG = STUDY_DIR / "qbo_alt_semiannual_ch2.png"
EMI_DAT = DEC_DIR / "all_index_cw/runs/emi_slow_non_w0_2010/emi.dat"


def fit_ols(X, y, ridge=1e-6):
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)


def integrate_alt_semiannual(t_grid, F_vec, t0_phase=0.20, hold=0.05, p_sharp=24.0):
    """
    Smooth alternating-sign semiannual impulse integrator:
      Gate(t) = cos(2*pi*(t - t0)) * |cos(2*pi*(t - t0))|^(p_sharp - 1)
    Notice:
      - At t = t0 + n      (spring): Gate = +1
      - At t = t0 + n + 0.5 (autumn): Gate = -1
      - Purely odd-harmonic comb (1, 3, 5, ..., 13, 15 cpy) -> ZERO even harmonics!
      - Leaky AR(1) state: D[i] = (1 - hold) * D[i-1] + hold * (F[i] * Gate[i])
    """
    hold = float(np.clip(hold, 0.0005, 0.95))
    c = np.cos(2.0 * np.pi * (t_grid - t0_phase))
    gate = np.sign(c) * (np.abs(c) ** p_sharp)
    q = F_vec * gate
    D = np.zeros_like(t_grid)
    c1 = 1.0 - hold
    for i in range(1, len(t_grid)):
        D[i] = c1 * D[i - 1] + hold * q[i]
    # Normalize interior std to 1.0 for clean winding scale
    m_i = (t_grid >= 1885.0) & (t_grid <= 2024.0)
    sd = max(float(np.std(D[m_i])), 1e-12)
    return (D - float(np.mean(D[m_i]))) / sd


def build_qbo_basis(D, k_w, harms=(1, 2, 3)):
    cols = [np.ones_like(D), D]
    for h in harms:
        cols.append(np.sin(2.0 * np.pi * h * k_w * D))
        cols.append(np.cos(2.0 * np.pi * h * k_w * D))
    return np.column_stack(cols)


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]

    # Channel 1: Exact Ada Mf R_SOI
    R_ada_g = integrate_ada_ar2(t_g, ep["O_Mf_Ada_raw"], scale_to_ada=False, lag=3)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # Load QBO70, QBO50, QBO30 (1953-2024; Train 1953-1990 -> Blind 1990-2024)
    qbos = {}
    for qname, fname in [("QBO70", "kit_qbo_u70.dat"), ("QBO50", "kit_qbo_u50.dat"), ("QBO30", "kit_qbo_u30.dat")]:
        arr = np.loadtxt(DEC_DIR / "data" / fname)
        tq, yq = arr[:, 0], arr[:, 1]
        mk = (tq >= 1953.0) & (tq <= 2024.0)
        tq, yq = tq[mk], yq[mk]
        yq = (yq - np.mean(yq)) / np.std(yq)
        qbos[qname] = {"t": tq, "y": yq, "tr": tq < 1990.0, "cv": tq >= 1990.0}

    # Exact astronomical monthly frequencies (cpy)
    f_drac = YR / 27.212220815     # 13.42199 cpy -> aliases at 13.0 to 0.422 cpy (2.370 yr!)
    f_N    = 0.05376296444961146   # 18.60 yr lunar node
    f_trop = YR / 27.321661554     # 13.36823 cpy
    f_mm   = YR / 27.554549886     # 13.25524 cpy
    w_drac = 2.0 * np.pi * f_drac * t_g
    w_N    = 2.0 * np.pi * f_N * t_g
    w_trop = 2.0 * np.pi * f_trop * t_g
    w_mm   = 2.0 * np.pi * f_mm * t_g

    def score_qbo_joint(D_g, k_w, harms=(1, 2, 3), use_cv=False):
        """Mean correlation across QBO70, QBO50, QBO30 (Train 1953-90 or Blind 1990-24)."""
        ccs = {}
        for qname, q in qbos.items():
            Dq = np.interp(q["t"], t_g, D_g)
            X = build_qbo_basis(Dq, k_w, harms=harms)
            b_tr = fit_ols(X[q["tr"]], q["y"][q["tr"]])
            p_tr = X @ b_tr
            p_all = X @ fit_ols(X, q["y"])
            ccs[qname] = {
                "full": corr(q["y"], p_all),
                "tr": corr(q["y"][q["tr"]], p_tr[q["tr"]]),
                "cv": corr(q["y"][q["cv"]], p_tr[q["cv"]]),
                "p_all": p_all, "p_tr": p_tr,
            }
        mean_val = float(np.mean([ccs[q]["cv" if use_cv else "tr"] for q in ("QBO70", "QBO50", "QBO30")]))
        return mean_val, ccs

    # --- Model Q1: Pure 1-Line Draconic + Alternating Semiannual Impulse (ONLY 4 params: ph_d, t0, log_hold, k_w!) ---
    def build_Q1(p):
        ph_d, t0, log_h, k_w = p
        F = np.cos(w_drac + ph_d)
        D = integrate_alt_semiannual(t_g, F, t0_phase=t0, hold=np.exp(log_h), p_sharp=24.0)
        return D, abs(k_w)

    # --- Model Q2: Nodal-Modulated Draconic (1 + mN*cos(w_N + ph_N)) * cos(w_drac + ph_d) + Alt-Semiannual (6 params!) ---
    def build_Q2(p):
        ph_d, t0, log_h, k_w, mN, ph_N = p
        F = (1.0 + np.clip(mN, -0.8, 0.8) * np.cos(w_N + ph_N)) * np.cos(w_drac + ph_d)
        D = integrate_alt_semiannual(t_g, F, t0_phase=t0, hold=np.exp(log_h), p_sharp=24.0)
        return D, abs(k_w)

    # --- Model Q3: Draconic + Nodal + Weak Mm/Trop + Alt-Semiannual (10 params!) ---
    def build_Q3(p):
        ph_d, t0, log_h, k_w, mN, ph_N, a_tr, ph_tr, a_mm, ph_mm = p
        F = ((1.0 + np.clip(mN, -0.8, 0.8) * np.cos(w_N + ph_N)) * np.cos(w_drac + ph_d)
             + a_tr * np.cos(w_trop + ph_tr) + a_mm * np.cos(w_mm + ph_mm))
        D = integrate_alt_semiannual(t_g, F, t0_phase=t0, hold=np.exp(log_h), p_sharp=24.0)
        return D, abs(k_w)

    # Coarse grid search over (t0, log_h, k_w) for Q1 strictly on QBO Train (1953-1990!)
    best_q1_s = -1.0
    best_q1_p = None
    for t0_c in np.linspace(0.0, 0.45, 5):
        for lh_c in [-5.5, -3.5, -2.0, -0.8]:
            for kw_c in [0.15, 0.4, 0.8, 1.5]:
                D_c, kw_abs = build_Q1([0.0, t0_c, lh_c, kw_c])
                sc, _ = score_qbo_joint(D_c, kw_abs, harms=(1, 2, 3), use_cv=False)
                if sc > best_q1_s:
                    best_q1_s = sc
                    best_q1_p = [0.0, t0_c, lh_c, kw_c]

    def opt_qbo(build_fn, p0):
        res = minimize(
            lambda p: -score_qbo_joint(*build_fn(p), harms=(1, 2, 3), use_cv=False)[0],
            p0, method="Powell", options={"maxiter": 400, "ftol": 1e-4}
        )
        D_opt, kw_opt = build_fn(res.x)
        _, ccs = score_qbo_joint(D_opt, kw_opt, harms=(1, 2, 3), use_cv=False)
        return res.x, D_opt, kw_opt, ccs

    p_q1, D_q1, kw_q1, ccs_q1 = opt_qbo(build_Q1, best_q1_p)
    p_q2, D_q2, kw_q2, ccs_q2 = opt_qbo(build_Q2, list(p_q1) + [0.2, 0.0])
    p_q3, D_q3, kw_q3, ccs_q3 = opt_qbo(build_Q3, list(p_q2) + [0.1, 0.0, 0.1, 0.0])

    print("=== PART 1: QBO-NATIVE ALTERNATING-SEMIANNUAL DRACONIC CHANNEL 2 (TRAIN 1953-90 -> BLIND 1990-24) ===")
    print(f"{'Model (Fitted strictly on QBO 1953-90)':40s} | {'QBO70 Tr/CV':>12s} | {'QBO50 Tr/CV':>12s} | {'QBO30 Tr/CV':>12s} | {'Mean Blind CV':>13s}")
    print("-" * 102)

    qbo_summary = {}
    for lbl, p_v, D_v, kw_v, ccs in [
        ("Q1. Pure Drac (27.21d) + Alt-Semi (4p)", p_q1, D_q1, kw_q1, ccs_q1),
        ("Q2. Nodal Drac (18.6y) + Alt-Semi (6p)", p_q2, D_q2, kw_q2, ccs_q2),
        ("Q3. Nodal Drac+Trop+Mm + Alt-Semi (10p)", p_q3, D_q3, kw_q3, ccs_q3),
    ]:
        mcv = float(np.mean([ccs[q]["cv"] for q in ("QBO70", "QBO50", "QBO30")]))
        print(
            f"{lbl:40s} | {ccs['QBO70']['tr']:5.3f}/{ccs['QBO70']['cv']:6.3f} | "
            f"{ccs['QBO50']['tr']:5.3f}/{ccs['QBO50']['cv']:6.3f} | "
            f"{ccs['QBO30']['tr']:5.3f}/{ccs['QBO30']['cv']:6.3f} | {mcv:13.4f}  (hold={np.exp(p_v[2]):.4f}, k={kw_v:.3f})"
        )
        qbo_summary[lbl] = {
            "params": [round(float(x), 5) for x in p_v],
            "hold": round(float(np.exp(p_v[2])), 5),
            "tau_mo": round(float(1.0 / np.exp(p_v[2])), 2),
            "k_w": round(float(kw_v), 4),
            "QBO70": {k: round(v, 4) for k, v in ccs["QBO70"].items() if k in ("full", "tr", "cv")},
            "QBO50": {k: round(v, 4) for k, v in ccs["QBO50"].items() if k in ("full", "tr", "cv")},
            "QBO30": {k: round(v, 4) for k, v in ccs["QBO30"].items() if k in ("full", "tr", "cv")},
            "mean_blind_cv": round(mcv, 4),
        }

    # =========================================================================
    # PART 2: 100% ZERO-LEAKAGE CROSS-BASIN TRANSFER OF QBO-NATIVE CH2 -> SOI, EMI, PDO, AMO!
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

    print("\n=== PART 2: ZERO-LEAKAGE QBO-NATIVE CH2 ADDED TO CH1 (R_SOI) ON SOI, EMI, PDO, AMO (1940-70 BLIND CV) ===")
    print(f"{'Index':6s} | {'Ch1 CV40':>8s} | {'+Q1 (4p) ΔCV':>13s} | {'+Q2 (6p) ΔCV':>13s} | {'+Q3 (10p) ΔCV':>13s} | {'Q2 Full r':>9s}")
    print("-" * 78)

    clim_summary = {}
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
        cv_c1 = corr(yi[cv], (X1m @ fit_ols(X1m[tr], yi[tr]))[cv])

        row = {"ch1_cv40": round(cv_c1, 4)}
        dcvs = []
        full_q2 = 0.0
        for qtag, Dq_g, kw_q in [("Q1", D_q1, kw_q1), ("Q2", D_q2, kw_q2), ("Q3", D_q3, kw_q3)]:
            Di = np.interp(ti, t_g, Dq_g)
            X_add = build_qbo_basis(Di, kw_q, harms=(1, 2, 3))[:, 1:]  # drop duplicate intercept
            Xd = np.column_stack([X1m, X_add])
            cv_d = corr(yi[cv], (Xd @ fit_ols(Xd[tr], yi[tr]))[cv])
            fr_d = corr(yi, Xd @ fit_ols(Xd, yi))
            dcv = cv_d - cv_c1
            row[qtag] = {"cv40": round(cv_d, 4), "dcv40": round(dcv, 4), "full_r": round(fr_d, 4)}
            dcvs.append(dcv)
            if qtag == "Q2":
                full_q2 = fr_d
        clim_summary[name] = row
        print(f"{name:6s} | {cv_c1:8.4f} | {dcvs[0]:+13.4f} | {dcvs[1]:+13.4f} | {dcvs[2]:+13.4f} | {full_q2:9.4f}")

    OUT_JSON.write_text(json.dumps({"qbo_models": qbo_summary, "climate_transfer": clim_summary}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1953-2024 QBO Intervals!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.05], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "QBO-Native Channel 2: Pure Draconic (27.2122 d) + Alternating-Sign Semiannual Impulses (Zero ENSO Leakage)",
        fontsize=12.6, fontweight="bold"
    )

    # Panel A: QBO70 / QBO50 / QBO30 Blind 1990-2024 CV comparison
    axA = fig.add_subplot(gs[0, 0])
    q_names = ["QBO70", "QBO50", "QBO30"]
    xA = np.arange(len(q_names))
    w = 0.22
    for oi, (lbl, vals, col) in enumerate([
        ("Q1: Pure Drac + Alt-Semi (4p)", [ccs_q1[q]["cv"] for q in q_names], "#2ca02c"),
        ("Q2: Nodal Drac + Alt-Semi (6p)", [ccs_q2[q]["cv"] for q in q_names], "#d62728"),
        ("Q3: +Trop/Mm + Alt-Semi (10p)", [ccs_q3[q]["cv"] for q in q_names], "#1f5aa6"),
    ]):
        bars = axA.bar(xA + (oi - 1) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.2)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_xticks(xA)
    axA.set_xticklabels(["QBO 70 hPa", "QBO 50 hPa", "QBO 30 hPa"], fontsize=8.8)
    axA.set_ylabel("Strict Blind 1990–2024 CV r")
    axA.set_ylim(0.0, 0.85)
    axA.set_title("A. Alternating-Semiannual Draconic Ch2 on QBO70 / QBO50 / QBO30", fontsize=9.6, loc="left")
    axA.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Zero-Leakage Blind 1940-1970 ΔCV40 on SOI, EMI, PDO, AMO
    axB = fig.add_subplot(gs[0, 1])
    c_names = ["SOI", "EMI", "PDO", "AMO"]
    xB = np.arange(len(c_names))
    for oi, (qtag, col, lbl) in enumerate([
        ("Q1", "#2ca02c", "+Q1 Pure Drac (4p)"),
        ("Q2", "#d62728", "+Q2 Nodal Drac (6p)"),
        ("Q3", "#1f5aa6", "+Q3 +Trop/Mm (10p)"),
    ]):
        vals = [clim_summary[c][qtag]["dcv40"] for c in c_names]
        bars = axB.bar(xB + (oi - 1) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.003 if h >= 0 else -0.003
            axB.text(bar.get_x() + bar.get_width() / 2.0, h + off, f"{h:+.3f}",
                     ha="center", va=va, fontsize=6.6, rotation=90)
    axB.axhline(0, color="#333333", lw=0.7)
    axB.set_xticks(xB)
    axB.set_xticklabels(c_names, fontsize=8.8)
    axB.set_ylabel("Strict Blind 1940–1970 ΔCV40 Lift")
    axB.set_ylim(-0.08, 0.14)
    axB.set_title("B. 100% Zero-Leakage QBO-Ch2 Transfer to SOI, EMI, PDO, AMO", fontsize=9.6, loc="left")
    axB.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Full-Interval QBO 30 hPa (1953-2024) — Observed BLUE vs Q2 RED
    axC = fig.add_subplot(gs[1, :])
    q30 = qbos["QBO30"]
    axC.plot(q30["t"], q30["y"], color="#1f5aa6", lw=0.95, alpha=0.88, label="Observed QBO 30 hPa (z)")
    axC.plot(q30["t"], ccs_q2["QBO30"]["p_tr"], color="#d62728", lw=1.10, alpha=0.92,
             label=f"Q2 Nodal Draconic + Alt-Semiannual (6p): Train(53–90)={ccs_q2['QBO30']['tr']:.3f}, Blind(90–24)={ccs_q2['QBO30']['cv']:.3f}")
    axC.axvspan(1990.0, 2024.0, color="#dddddd", alpha=0.35, label="Blind Hold-Out Window (1990–2024)")
    axC.set_xlim(1953.0, 2024.0)
    axC.set_ylabel("QBO 30 hPa (z)")
    axC.set_title("C. Full-Interval QBO 30 hPa (1953–2024): Observed (BLUE) vs. Q2 Alt-Semiannual Draconic (RED)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.7, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D: Full-Interval QBO 50 hPa (1953-2024) — Observed BLUE vs Q2 RED
    axD = fig.add_subplot(gs[2, :])
    q50 = qbos["QBO50"]
    axD.plot(q50["t"], q50["y"], color="#1f5aa6", lw=0.95, alpha=0.88, label="Observed QBO 50 hPa (z)")
    axD.plot(q50["t"], ccs_q2["QBO50"]["p_tr"], color="#d62728", lw=1.10, alpha=0.92,
             label=f"Q2 Nodal Draconic + Alt-Semiannual (6p): Train(53–90)={ccs_q2['QBO50']['tr']:.3f}, Blind(90–24)={ccs_q2['QBO50']['cv']:.3f}")
    axD.axvspan(1990.0, 2024.0, color="#dddddd", alpha=0.35, label="Blind Hold-Out Window (1990–2024)")
    axD.set_xlim(1953.0, 2024.0)
    axD.set_xlabel("Year")
    axD.set_ylabel("QBO 50 hPa (z)")
    axD.set_title("D. Full-Interval QBO 50 hPa (1953–2024): Observed (BLUE) vs. Q2 Alt-Semiannual Draconic (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=2, fontsize=7.7, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
