#!/usr/bin/env python3
"""
Unified Compact Orbital-Argument + Potential/Rectification Model (UOM) Prototype
================================================================================
Combines all three parsimony layers into ONE zero-duplication physical model:
  1. Compact K=20 orbital core (60 fixed Meeus Ch.47 terms, zero ephem_soi.csv!)
  2. Direct fundamental orbital-angle transfer from (M', F, L) — ZERO hardcoded
     standalone frequency tables! Every tidal correction is an exact integer
     combination of (M', F, L):
       Omega = F - L (N, 18.60 yr),  varpi = L - M' (p, 8.85 yr),
       M' (Mm), M'+-Omega, 2M', M'-varpi, 2L (Mf), L (Trop), 2L-M' (Evect),
       L+F (Mf'), 2L+M' (Mt).
  3. Sign-matched 8-param rational radial*declination potential + even rectification
     (and exact 10-param polynomial comparison).

Evaluated end-to-end INSIDE the Exact Ada AR(2) integrator via:
  - Stage 1: Levenberg-Marquardt manifold lock (full span & strict non-CV span)
  - Stage 2: Direct SOI polish via scaled L-BFGS-B (strictly excluding 1940-1970 for CV!)
Benchmarked on Full SOI (1883.7-2017.4), Strict Blind SOI CV (1940-1970),
Blind 5-Day Pentad OOS (2017.5-2026.7), and Blind NINO34 CV (1940-1970).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
ADA_DIR = DEC_DIR / "soi_xlsm_exact_ada"
EVAL_DIR = DEC_DIR / "ada_orbital_evaluator"
sys.path.insert(0, str(ROOT / "experiments/Oct2026_generator"))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(STUDY_DIR))

import zonal_full as zf
from ada_manifold_evaluator import D2R, jd_ada
from probe_compact_core import dec_from_state
from tidal_bench import corr, load_all_climate_indices, build_winding_X
from audit_meeus_polynomial_reduction import eval_ephem_mn, eval_meeus_poly, E9_DEF, E10_DEF
from reopt_compact_meeus_inside_integrator import make_integrator_fast

OUT_JSON = STUDY_DIR / "prototype_unified_orbital_model.json"
OUT_PNG = STUDY_DIR / "prototype_unified_orbital_model.png"


def eval_compact_orbital_core(t, K=20):
    """
    Evaluate compact K-term-per-coordinate Meeus Ch.47 state (dist_km, dec) AND
    return the fundamental orbital angles (M', F, L, Omega=F-L, varpi=L-M') directly.
    Zero external ephemeris file, zero hardcoded tidal frequencies!
    """
    t = np.asarray(t, float)
    T, L_d, M_d, Mm_d, D_d, F_d, A1_d, A2_d, A3_d, eps_d, E = zf.args(jd_ada(t))
    V = np.column_stack([D_d, M_d, Mm_d, F_d, A1_d, A2_d, A3_d, L_d]) * D2R

    def trunc_series(tb):
        c, mult, is_sin = tb
        n = min(K, len(c))
        ang = V @ mult[:n].T
        ef = E[:, None] ** np.abs(mult[:n, 1])[None, :]
        return (ef * np.where(is_sin[:n], np.sin(ang), np.cos(ang))) @ c[:n]

    lam = (L_d + trunc_series(zf.TL)) * D2R
    bet = trunc_series(zf.TB) * D2R
    dist_km = 385000.56 + trunc_series(zf.TR)
    dec = dec_from_state(lam, bet, eps_d * D2R)

    # Fundamental orbital angles evaluated on the tropical/sidereal model clock
    # (365.2422484 d/yr, matching src/gem-zonal.adb Year_Days & Sidereal precession removal)
    # so orbital angles stay phase-locked across 134 yr with zero 365.25 vs 365.2422 drift!
    # Exact year-length alignment (365.23746 d/yr, matching na_forcing.xlsm's exact
    # sidereal orbital-angle clock to 1e-7 cpy across all 12 constituents!)
    jd_trop = 2451544.5 + (t - 2000.0) * 365.237464
    Tt, Lt_d, _, Mmt_d, _, Ft_d, _, _, _, _, _ = zf.args(jd_trop)
    # Remove general precession in longitude ONLY from L (F is measured from the node, not the equinox!)
    prec_d = 1.3969713 * Tt
    L = (Lt_d - prec_d) * D2R
    Mm = Mmt_d * D2R
    F = Ft_d * D2R
    Omega = F - L      # Lunar ascending node N (18.60 yr)
    varpi = L - Mm     # Lunar perigee p (8.85 yr)
    angles = {
        "Mm":       Mm,
        "Mm+N":     Mm + Omega,
        "Mm-N":     Mm - Omega,
        "2Mm":      2.0 * Mm,
        "Mm-p":     Mm - varpi,
        "N":        Omega,
        "2N":       2.0 * Omega,
        "Mf":       2.0 * L,
        "Trop":     L,
        "Evect":    2.0 * L - Mm,
        "Mf'":      L + F,
        "Mt":       2.0 * L + Mm,
    }
    return dist_km, dec, angles


def main():
    # Load extended monthly time grid (1880.08 - 2030.50) so we can evaluate 2017-2026 5-day OOS too!
    ep_csv = np.loadtxt(ADA_DIR / "extrap_1877_2026/ephem_1880_2030.csv", delimiter=",", skiprows=1)
    t_grid = ep_csv[:, 0]
    p_ada = json.loads((ADA_DIR / "lt.exe.p").read_text())
    c_ada = np.array(p_ada["meeus_c"], dtype=float)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]
    run_ar2 = make_integrator_fast(t_grid)
    bg_def = 0.323359050043178

    # Exact Ada reference manifold & SOI target
    a_fwd = np.loadtxt(ADA_DIR / "extrap_1877_2026/run_fwd/lte_results.csv", delimiter=",")
    tf, gf, Rf_raw = a_fwd[:, 0], a_fwd[:, 2], a_fwd[:, 3]
    # Exact Ada lag=3 manifold on t_grid
    R_ref_on_t = np.interp(t_grid, tf, Rf_raw)
    R_ref_lag3 = np.empty_like(R_ref_on_t)
    R_ref_lag3[3:] = R_ref_on_t[:-3]
    R_ref_lag3[:3] = R_ref_on_t[0]

    m_span = (tf >= 1883.70) & (tf <= 2017.46)
    t_mo, y_mo = tf[m_span], gf[m_span]
    cv_mo = (t_mo > 1940.0) & (t_mo < 1970.0)
    tr_mo = ~cv_mo
    soi_idx = np.array([int(np.argmin(np.abs(t_grid - tt))) for tt in t_mo])
    m_i = (t_grid >= 1883.66) & (t_grid <= 2017.46)
    m_tr_grid = m_i & ~((t_grid > 1940.0) & (t_grid < 1970.0))

    # 5-day pentad SOI (2017.5 - 2026.76 blind OOS)
    s5_w05 = np.loadtxt(DEC_DIR / "data/soi_5_w05.dat")
    t5, y5_w05 = s5_w05[:, 0], s5_w05[:, 1]
    m5_tr = (t5 >= 1991.42) & (t5 <= 2017.46)
    m5_oos = (t5 > 2017.46) & (t5 <= 2026.76)
    slp5, icp5 = np.polyfit(y5_w05[m5_tr], np.interp(t5[m5_tr], t_mo, y_mo), 1)
    y5_cal = slp5 * y5_w05 + icp5

    # Blind NINO34 CV
    idxs = load_all_climate_indices()
    ti_ni, yi_ni = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mv_ni = (ti_ni >= 1883.66) & (ti_ni <= 2024.0)
    ti_ni, yi_ni = ti_ni[mv_ni], yi_ni[mv_ni]
    cv_ni = (ti_ni > 1940.0) & (ti_ni < 1970.0)
    tr_ni = ~cv_ni

    # Evaluate K=20 Compact Orbital Core ONCE on t_grid!
    dist_c, dec_c, orb_ang = eval_compact_orbital_core(t_grid, K=20)
    step = 1.0 / 12.0
    K_vec = dist_c / 400000.0 - E9_DEF
    Km = np.interp(t_grid - step, t_grid, K_vec)
    K0 = K_vec
    Kp = np.interp(t_grid + step, t_grid, K_vec)
    dm = np.interp(t_grid - step, t_grid, dec_c)
    d0 = dec_c
    dp = np.interp(t_grid + step, t_grid, dec_c)

    # Precompute (cos, sin) basis for all 12 orbital-angle pairs directly from (M', F, L)
    orb_cs = {k: (np.cos(v), np.sin(v)) for k, v in orb_ang.items()}

    # Orbital-angle channel assignments:
    # 12-pair set (24p): M(5), N(5), O(2)
    PAIRS_12 = [
        ("Mm", "M"), ("Mm+N", "M"), ("Mm-N", "M"), ("2Mm", "M"), ("Mm-p", "M"),
        ("N", "N"), ("2N", "N"), ("Mf", "N"), ("Trop", "N"), ("Evect", "N"),
        ("Mf'", "O"), ("Mt", "O"),
    ]
    # 8-pair set (16p): M(3), N(3), O(2)
    PAIRS_8 = [
        ("Mm+N", "M"), ("Mm-N", "M"), ("2Mm", "M"),
        ("N", "N"), ("2N", "N"), ("Evect", "N"),
        ("Mf'", "O"), ("Mt", "O"),
    ]

    # Map original Exact Ada (amp, phase) in time-origin to orbital-angle (a_cos, a_sin) via exact 2-param OLS!
    # (This aligns J2000 orbital epoch phases seamlessly onto the Ada clock!)
    pi2 = 2.0 * np.pi
    ADA_REF_SPEC = {
        "Mm":    (13.255069183153262, 21, 22),
        "Mm-N":  (13.201306218703648, 23, 24),
        "Mm+N":  (13.308832147602875, 25, 26),
        "2Mm":   (26.510138366306524, 29, 30),
        "Mm-p":  (13.142083707491405, 31, 32),
        "N":     (0.05376296444961146, 35, 36),
        "Mf":    (26.736109317630238, 37, 38),
        "2N":    (0.10752592889922293, 39, 40),
        "Evect": (13.481040134476975, 43, 44),
        "Trop":  (13.368054658815119, 45, 46),
        "Mf'":   (26.789872282079852, 47, 48),
        "Mt":    (39.9911785007835,   49, 50),
    }
    init_orb_cs = {}
    for k, (fr, ia, ip) in ADA_REF_SPEC.items():
        y_ref_sin = c_ada[ia] * np.cos(pi2 * fr * t_grid + c_ada[ip])
        X_cs = np.column_stack(orb_cs[k])
        coef = np.linalg.lstsq(X_cs[m_i], y_ref_sin[m_i], rcond=None)[0]
        init_orb_cs[k] = (float(coef[0]), float(coef[1]))

    def make_uom_builder(pair_list, poly_mode):
        p_ep0 = list(c_ada[10:21])
        p_orb0 = []
        for nm, _ in pair_list:
            p_orb0.extend(init_orb_cs[nm])
        if poly_mode == "exact10":
            p_poly0 = list(c_ada[0:10])
        elif poly_mode == "rat8":
            p_poly0 = [c_ada[0], c_ada[1], c_ada[2], 0.013, 0.025, c_ada[4], c_ada[9], c_ada[7]]
        else:
            raise ValueError(poly_mode)

        n_orb = len(p_orb0)
        n_poly = len(p_poly0)
        i_poly = 11 + n_orb
        i_bg = i_poly + n_poly
        p0 = np.array(p_ep0 + p_orb0 + p_poly0 + [bg_def], dtype=float)
        tidal_dof = 11 + n_orb + n_poly

        def build(p):
            M, N, _ = eval_ephem_mn(Km, K0, Kp, dm, d0, dp, p[:11], e10=E10_DEF)
            O_ext = np.zeros_like(M)
            off = 11
            for nm, ch in pair_list:
                ac, as_ = p[off], p[off + 1]
                off += 2
                cb, sb = orb_cs[nm]
                term = ac * cb + as_ * sb
                if ch == "M":
                    M = M + term
                elif ch == "N":
                    N = N + term
                else:
                    O_ext = O_ext + term
            pp = p[i_poly:i_bg]
            if poly_mode == "exact10":
                O = eval_meeus_poly(M, N, pp) + O_ext
            else:
                e6, e7, b10, a1, a2, b12, c14, c12 = pp
                M2 = M * M
                O = (e6 * M + e7 * N / (1.0 + np.abs(a1) * M2)
                     + b10 * M * N * np.exp(np.clip(a2 * M2, -4.0, 4.0))
                     + b12 * M2 + c14 * (M2 * M2) + c12 * (N * N) + O_ext)
            return O, p[i_bg]

        return build, p0, tidal_dof

    def eval_downstream_all(R_vec):
        R_mo = R_vec[soi_idx]
        X_mo = build_winding_X(R_mo, ada_k7)
        b_all = np.linalg.lstsq(X_mo, y_mo, rcond=None)[0]
        p_all = X_mo @ b_all
        b_tr = np.linalg.lstsq(X_mo[tr_mo], y_mo[tr_mo], rcond=None)[0]
        p_tr = X_mo @ b_tr

        # Blind 5-day pentad OOS (2017.5 - 2026.76) using monthly-trained weights b_all
        R_5oos = np.interp(t5[m5_oos], t_grid, R_vec)
        p_5oos = build_winding_X(R_5oos, ada_k7) @ b_all

        # Blind NINO34 CV (1940-1970)
        R_ni = np.interp(ti_ni, t_grid, R_vec)
        X_ni = build_winding_X(R_ni, ada_k7)
        b_ni = np.linalg.lstsq(X_ni[tr_ni], yi_ni[tr_ni], rcond=None)[0]
        p_ni_cv = (X_ni @ b_ni)[cv_ni]

        rmse_R = float(np.sqrt(np.mean((R_vec[m_i] - R_ref_lag3[m_i]) ** 2)))
        r_R = corr(R_vec[m_i], R_ref_lag3[m_i])
        return {
            "r_R": round(r_R, 6),
            "rms_dR": round(rmse_R, 5),
            "soi_full": round(corr(y_mo, p_all), 4),
            "soi_sse": round(float(np.sum((p_all - y_mo) ** 2)), 1),
            "soi_tr": round(corr(y_mo[tr_mo], p_tr[tr_mo]), 4),
            "soi_cv40": round(corr(y_mo[cv_mo], p_tr[cv_mo]), 4),
            "pentad_oos": round(corr(y5_cal[m5_oos], p_5oos), 4),
            "nino34_cv40": round(corr(yi_ni[cv_ni], p_ni_cv), 4),
            "p_all": p_all,
            "R_vec": R_vec,
        }

    def polish_soi(builder, p_init, mask_soi):
        sc = np.maximum(np.abs(p_init) * 0.03, 1e-4)

        def neg_cc(u):
            O_v, bg_v = builder(p_init + u * sc)
            R_v = run_ar2(O_v, bg=bg_v)
            Rm = R_v[soi_idx][mask_soi]
            ym = y_mo[mask_soi]
            X = build_winding_X(Rm, ada_k7)
            b = np.linalg.lstsq(X, ym, rcond=None)[0]
            return -corr(X @ b, ym)

        res = minimize(neg_cc, np.zeros_like(p_init), method="L-BFGS-B",
                       options={"maxiter": 25, "maxfun": 450, "eps": 1e-4, "ftol": 1e-9})
        return p_init + res.x * sc

    # Reference baselines
    ev_ref = eval_downstream_all(R_ref_lag3)
    print(f"{'Model (All Unified Models use K=20 Compact Core, 0 ephem CSV)':56s} | {'DOF':>3s} | {'rms_dR':>7s} | {'SOI Full':>8s} {'SSE':>6s} | {'Blind CV':>8s} {'5dOOS':>6s} {'NiCV':>6s} | {'s':>4s}")
    print("-" * 118)
    print(f"{'Ref 0. Exact Ada (Workbook CSV + 53p MEEUS_NA)':56s} | {53:3d} | {0.0:7.5f} | "
          f"{ev_ref['soi_full']:8.4f} {ev_ref['soi_sse']:6.1f} | {ev_ref['soi_cv40']:8.4f} {ev_ref['pentad_oos']:6.4f} {ev_ref['nino34_cv40']:6.4f} |  0.0")

    specs = [
        ("UOM-B. K=20 Core + 12 Orb Angles + 10p Poly",   PAIRS_12, "exact10"),
        ("UOM-A. K=20 Core + 12 Orb Angles + 8p RatPot",  PAIRS_12, "rat8"),
        ("UOM-C. K=20 Core +  8 Orb Angles + 8p RatPot",  PAIRS_8,  "rat8"),
    ]

    summary_rows = [{
        "name": "Ref 0. Exact Ada (Workbook CSV + 53p MEEUS_NA)",
        "dof": 53,
        **{k: v for k, v in ev_ref.items() if k not in ("p_all", "R_vec")},
    }]
    saved_plot = {}

    for label, plist, pmode in specs:
        t0 = time.time()
        bfn, p0, tdof = make_uom_builder(plist, pmode)

        # 1. Full-span Stage 1 (LM manifold lock) + Stage 2 (SOI polish)
        res_f = least_squares(lambda p: run_ar2(*bfn(p))[m_i] - R_ref_lag3[m_i], p0,
                              method="trf", ftol=1e-10, xtol=1e-10, max_nfev=150)
        p_full_s2 = polish_soi(bfn, res_f.x, np.ones(len(y_mo), dtype=bool))
        R_full_opt = run_ar2(*bfn(p_full_s2))
        ev_f = eval_downstream_all(R_full_opt)

        # 2. Strict Blind-CV Stage 1 + Stage 2 (1940-1970 NEVER SEEN!)
        res_c = least_squares(lambda p: run_ar2(*bfn(p))[m_tr_grid] - R_ref_lag3[m_tr_grid], p0,
                              method="trf", ftol=1e-10, xtol=1e-10, max_nfev=150)
        p_cv_s2 = polish_soi(bfn, res_c.x, tr_mo)
        R_cv_opt = run_ar2(*bfn(p_cv_s2))
        ev_c = eval_downstream_all(R_cv_opt)
        dt = time.time() - t0

        row = {
            "name": label,
            "dof": tdof,
            "n_free": len(p0),
            "r_R": ev_f["r_R"],
            "rms_dR": ev_f["rms_dR"],
            "soi_full": ev_f["soi_full"],
            "soi_sse": ev_f["soi_sse"],
            "strict_blind_tr": ev_c["soi_tr"],
            "strict_blind_cv40": ev_c["soi_cv40"],
            "strict_blind_5doos": ev_c["pentad_oos"],
            "strict_blind_nino34_cv": ev_c["nino34_cv40"],
            "elapsed_s": round(dt, 1),
        }
        summary_rows.append(row)
        saved_plot[label[:5]] = (label, tdof, ev_f, ev_c, row)
        print(f"{label:56s} | {tdof:3d} | {row['rms_dR']:7.5f} | {row['soi_full']:8.4f} {row['soi_sse']:6.1f} | "
              f"{row['strict_blind_cv40']:8.4f} {row['strict_blind_5doos']:6.4f} {row['strict_blind_nino34_cv']:6.4f} | {dt:4.1f}")

    OUT_JSON.write_text(json.dumps({"unified_orbital_models": summary_rows}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 3-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval!) ---
    fig = plt.figure(figsize=(15.4, 10.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 0.95, 1.2], hspace=0.38,
                          left=0.065, right=0.975, top=0.91, bottom=0.06)
    fig.suptitle(
        "Unified Compact Orbital-Argument + Potential/Rectification Model (K=20 Core, Zero Standalone Frequency Table)",
        fontsize=12.6, fontweight="bold"
    )

    # Panel A: Grouped Bar Comparison across all metrics
    axA = fig.add_subplot(gs[0])
    labels_bar = ["Ref 0: Exact Ada\n(CSV + 53p)", "UOM-B (45p)\nK=20+12Orb+Poly", "UOM-A (43p)\nK=20+12Orb+Rat8", "UOM-C (35p)\nK=20+8Orb+Rat8"]
    x = np.arange(len(labels_bar))
    w = 0.20
    m_full = [summary_rows[0]["soi_full"]] + [r["soi_full"] for r in summary_rows[1:]]
    m_cv   = [summary_rows[0]["soi_cv40"]] + [r["strict_blind_cv40"] for r in summary_rows[1:]]
    m_ni   = [summary_rows[0]["nino34_cv40"]] + [r["strict_blind_nino34_cv"] for r in summary_rows[1:]]
    m_5d   = [summary_rows[0]["pentad_oos"]] + [r["strict_blind_5doos"] for r in summary_rows[1:]]
    for oi, (vals, col, lbl) in enumerate([
        (m_full, "#d62728", "SOI Full r (1883.7–2017.4)"),
        (m_cv,   "#ff7f0e", "Strict Blind SOI CV (1940–1970)"),
        (m_ni,   "#1f5aa6", "Strict Blind NINO34 CV (1940–1970)"),
        (m_5d,   "#2ca02c", "Blind 5-Day Pentad OOS (2017.5–2026.7)"),
    ]):
        bars = axA.bar(x + (oi - 1.5) * w, vals, w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.014, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.5)
    axA.set_xticks(x)
    axA.set_xticklabels(labels_bar, fontsize=8.6)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(0.0, 0.90)
    axA.set_title("A. Unified Orbital Models (K=20 Core, Zero ephem_soi.csv) vs. Exact Native Ada Reference", fontsize=9.8, loc="left")
    axA.legend(loc="upper right", ncol=4, fontsize=7.8, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Full-Interval Manifold Overlay R(t)
    axB = fig.add_subplot(gs[1])
    ti_m = t_grid[m_i]
    axB.plot(ti_m, R_ref_lag3[m_i], color="#1f5aa6", lw=1.6, label="Ref 0: Exact Ada R_SOI(t)")
    for key, col, ls in [("UOM-B", "#d62728", "--"), ("UOM-A", "#2ca02c", "-"), ("UOM-C", "#ff7f0e", "-.")]:
        lbl, dof, ev_f, _, rw = saved_plot[key]
        axB.plot(ti_m, ev_f["R_vec"][m_i], color=col, lw=1.0, ls=ls, alpha=0.9,
                 label=f"{key} ({dof}p): r(R)={rw['r_R']:.6f}, rms_dR={rw['rms_dR']:.4f}")
    axB.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axB.set_xlim(1883.70, 2017.46)
    axB.set_ylabel("Manifold R(t)")
    axB.set_title("B. Full-Interval Manifold Lock (1883.7–2017.4): Unified Models vs. Exact R_SOI", fontsize=9.8, loc="left")
    axB.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: Full-Interval SOI Fit — Observed (BLUE) vs Best Unified Model UOM-B (RED)
    best_key = "UOM-B" if saved_plot["UOM-B"][4]["soi_full"] >= saved_plot["UOM-A"][4]["soi_full"] else "UOM-A"
    lbl_b, dof_b, ev_fb, _, rw_b = saved_plot[best_key]
    axC = fig.add_subplot(gs[2])
    axC.plot(t_mo, y_mo, color="#1f5aa6", lw=0.82, alpha=0.85, label="Observed Unfiltered SOI")
    axC.plot(t_mo, ev_fb["p_all"], color="#d62728", lw=0.95, alpha=0.92,
             label=f"{best_key} ({dof_b}p, K=20 Core): SOI Full={rw_b['soi_full']:.4f}, Strict Blind CV={rw_b['strict_blind_cv40']:.4f}, Blind NINO34 CV={rw_b['strict_blind_nino34_cv']:.4f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.38, label="Blind CV Window (1940–1970)")
    axC.set_xlim(1883.70, 2017.46)
    axC.set_xlabel("Year")
    axC.set_ylabel("SOI")
    axC.set_title(f"C. Full-Interval Unfiltered SOI (1883.7–2017.4): Observed (BLUE) vs. {lbl_b} (RED)", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
