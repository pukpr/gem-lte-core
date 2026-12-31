#!/usr/bin/env python3
"""
Re-Optimization of Compact Refactored MEEUS_NA Forms Inside the Exact Ada AR(2) Integrator
==========================================================================================
Tests whether refactoring the 53-parameter MEEUS_NA tidal forcing into compact algebraic
forms (4-param Lorentzian / Gaussian even radial damping window replacing the 10-param
degree-5 polynomial, plus pruned 20-param and 14-param tidal sets) recovers full Exact Ada
SOI skill (0.7501) and blind CV (1940-1970) when re-optimized INSIDE the AR(2) integrator.

Two evaluation regimes for every compact form:
  1. Full-span direct benchmark (1883.67-2017.42, N=1606): compares directly against
     Exact Native Ada (53 params, CC=0.7501, SSE=1748.6).
  2. Strict Blind-CV optimization (trained ONLY outside 1940-1970; 1940-1970 SOI and all
     of NINO34 are 100% blind to both tidal-parameter and winding-weight optimization).
"""
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices,
    integrate_ada_ar2, build_winding_X
)
from audit_meeus_polynomial_reduction import eval_components

OUT_JSON = STUDY_DIR / "reopt_compact_meeus_summary.json"
OUT_PNG = STUDY_DIR / "reopt_compact_meeus_inside_integrator.png"


def make_integrator_fast(t_grid):
    """Precompute exact Ada AR(2) impulse gate & index so optimization loops run in <0.15 ms."""
    alpha = 0.0894916059132909
    b0 = 0.323359050043178
    m_a = 0.01
    m_p = 0.00503626462053446
    d0 = -3.539264930123306e-5
    p_pow = 598.445689202673066
    t_phi = 0.836440857572337
    R0_def = 2.78123755554501

    I_gate = alpha * np.abs(np.sin(np.pi * (t_grid - t_phi))) ** p_pow
    i0 = int(np.argmin(np.abs(t_grid - 1880.41666666667)))
    N = len(t_grid)
    c1 = 1.0 - m_a
    c2 = m_p

    def run(O_vec, bg=b0, R0=R0_def, lag=3):
        Q = (O_vec + bg) * I_gate + d0
        R = np.zeros(N, dtype=float)
        R[i0] = R0
        for i in range(i0 + 1, N):
            r2 = R[i - 2] if (i - 2 >= i0) else 0.0
            R[i] = c1 * R[i - 1] + c2 * r2 + Q[i]
        if lag > 0:
            Rl = np.empty_like(R)
            Rl[lag:] = R[:-lag]
            Rl[:lag] = R[0]
            return Rl
        return R

    return run


def eval_soi_and_nino34(t_grid, R_cand, idxs, ada_k):
    """Evaluate exact SOI (Full, Train, Blind CV 1940-70) and NINO34 (Full, Blind CV 1940-70)."""
    out = {}
    for iname in ("SOI", "NINO34"):
        ti = idxs[iname]["t"]
        yi = idxs[iname]["y"]
        mv = (ti >= 1883.66) & (ti <= t_grid.max())
        ti = ti[mv]
        yi = yi[mv]
        Ri = np.interp(ti, t_grid, R_cand)
        X = build_winding_X(Ri, ada_k)
        cv = (ti > 1940.0) & (ti < 1970.0)
        tr = ~cv
        b_tr = np.linalg.lstsq(X[tr], yi[tr], rcond=None)[0]
        p_tr = X @ b_tr
        b_all = np.linalg.lstsq(X, yi, rcond=None)[0]
        p_all = X @ b_all
        out[iname] = {
            "t": ti, "y": yi, "pred_all": p_all, "pred_tr": p_tr, "R": Ri,
            "full_r": float(corr(yi, p_all)),
            "tr_r": float(corr(yi[tr], p_tr[tr])),
            "cv40_r": float(corr(yi[cv], p_tr[cv])),
        }
    return out


def optimize_model(name, dof, builder_fn, p0, t_grid, R_ref, idxs, ada_k, run_ar2,
                   bounds=None, maxiter_s1=2500, maxiter_s2=2500):
    """
    Two-stage optimization inside the Exact Ada AR(2) integrator:
      - Full-span benchmark: Stage 1 locks R(t) to R_ref, Stage 2 directly maximizes SOI full CC.
      - Honest Blind-CV run: Stage 1 locks R(t) ONLY on non-CV years (~1940-1970),
        Stage 2 directly maximizes SOI Train CC (strictly excluding 1940-1970!).
    """
    t0 = time.time()
    m_i = (t_grid >= 1883.66) & (t_grid <= 2017.46)
    m_tr_grid = m_i & ~((t_grid > 1940.0) & (t_grid < 1970.0))

    # Pre-extract SOI target on exact grid indices (1-to-1 match with soi_colG!)
    ti_soi = idxs["SOI"]["t"]
    yi_soi = idxs["SOI"]["y"]
    mv_soi = (ti_soi >= 1883.66) & (ti_soi <= 2017.46)
    ti_soi = ti_soi[mv_soi]
    yi_soi = yi_soi[mv_soi]
    cv_soi = (ti_soi > 1940.0) & (ti_soi < 1970.0)
    tr_soi = ~cv_soi
    # Nearest grid indices for instant lookup (zero interp overhead)
    soi_idx = np.array([int(np.argmin(np.abs(t_grid - tt))) for tt in ti_soi])

    def soi_cc_from_R(R_vec, mask=None):
        Ri = R_vec[soi_idx]
        if mask is not None:
            Ri = Ri[mask]
            yi = yi_soi[mask]
        else:
            yi = yi_soi
        X = build_winding_X(Ri, ada_k)
        b = np.linalg.lstsq(X, yi, rcond=None)[0]
        pred = X @ b
        # Fast Pearson CC
        xm = pred - pred.mean()
        ym = yi - yi.mean()
        denom = np.sqrt(np.dot(xm, xm) * np.dot(ym, ym))
        return float(np.dot(xm, ym) / denom) if denom > 1e-12 else 0.0

    # --- 0. Unoptimized (static O-fit) baseline ---
    O_init, bg0, R0_0 = builder_fn(p0)
    R_init = run_ar2(O_init, bg=bg0, R0=R0_0)
    ev_init = eval_soi_and_nino34(t_grid, R_init, idxs, ada_k)

    # --- A. FULL-SPAN RE-OPTIMIZATION INSIDE INTEGRATOR ---
    def loss_s1_full(p):
        O_v, bg, R0 = builder_fn(p)
        R_v = run_ar2(O_v, bg=bg, R0=R0)
        return float(np.mean((R_v[m_i] - R_ref[m_i]) ** 2))

    res1 = minimize(loss_s1_full, p0, method="Powell", bounds=bounds,
                    options={"maxiter": maxiter_s1, "ftol": 1e-9, "xtol": 1e-7})
    res1 = minimize(loss_s1_full, res1.x, method="Nelder-Mead",
                    options={"maxiter": maxiter_s1, "xatol": 1e-7, "fatol": 1e-9})
    p_s1 = res1.x
    O_s1, bg1, R0_1 = builder_fn(p_s1)
    R_s1 = run_ar2(O_s1, bg=bg1, R0=R0_1)
    ev_s1 = eval_soi_and_nino34(t_grid, R_s1, idxs, ada_k)

    def loss_s2_full(p):
        if bounds is not None:
            for val, (lo, hi) in zip(p, bounds):
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    return 1.0
        O_v, bg, R0 = builder_fn(p)
        R_v = run_ar2(O_v, bg=bg, R0=R0)
        return -soi_cc_from_R(R_v, mask=None)

    res2 = minimize(loss_s2_full, p_s1, method="Nelder-Mead",
                    options={"maxiter": maxiter_s2, "xatol": 1e-6, "fatol": 1e-7})
    res2 = minimize(loss_s2_full, res2.x, method="Powell", bounds=bounds,
                    options={"maxiter": maxiter_s2 // 2, "ftol": 1e-7})
    p_s2 = res2.x
    O_s2, bg2, R0_2 = builder_fn(p_s2)
    R_s2 = run_ar2(O_s2, bg=bg2, R0=R0_2)
    ev_s2 = eval_soi_and_nino34(t_grid, R_s2, idxs, ada_k)

    # --- B. STRICT BLIND-CV RE-OPTIMIZATION (1940-1970 NEVER SEEN!) ---
    def loss_s1_cv(p):
        O_v, bg, R0 = builder_fn(p)
        R_v = run_ar2(O_v, bg=bg, R0=R0)
        return float(np.mean((R_v[m_tr_grid] - R_ref[m_tr_grid]) ** 2))

    res1_cv = minimize(loss_s1_cv, p0, method="Powell", bounds=bounds,
                       options={"maxiter": maxiter_s1, "ftol": 1e-9, "xtol": 1e-7})
    res1_cv = minimize(loss_s1_cv, res1_cv.x, method="Nelder-Mead",
                       options={"maxiter": maxiter_s1, "xatol": 1e-7, "fatol": 1e-9})

    def loss_s2_cv(p):
        if bounds is not None:
            for val, (lo, hi) in zip(p, bounds):
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    return 1.0
        O_v, bg, R0 = builder_fn(p)
        R_v = run_ar2(O_v, bg=bg, R0=R0)
        return -soi_cc_from_R(R_v, mask=tr_soi)

    res2_cv = minimize(loss_s2_cv, res1_cv.x, method="Nelder-Mead",
                       options={"maxiter": maxiter_s2, "xatol": 1e-6, "fatol": 1e-7})
    res2_cv = minimize(loss_s2_cv, res2_cv.x, method="Powell", bounds=bounds,
                       options={"maxiter": maxiter_s2 // 2, "ftol": 1e-7})
    p_cv = res2_cv.x
    O_cv, bg_cv, R0_cv = builder_fn(p_cv)
    R_cv = run_ar2(O_cv, bg=bg_cv, R0=R0_cv)
    ev_cv = eval_soi_and_nino34(t_grid, R_cv, idxs, ada_k)

    dt = time.time() - t0
    rec = {
        "name": name,
        "dof": dof,
        "elapsed_s": round(dt, 1),
        "static_init": {
            "r_R": round(corr(R_init[m_i], R_ref[m_i]), 6),
            "rms_dR": round(float(np.sqrt(np.mean((R_init[m_i] - R_ref[m_i]) ** 2))), 5),
            "soi_full_r": round(ev_init["SOI"]["full_r"], 4),
            "soi_cv40_r": round(ev_init["SOI"]["cv40_r"], 4),
            "nino34_cv40_r": round(ev_init["NINO34"]["cv40_r"], 4),
        },
        "stage1_manifold_lock": {
            "r_R": round(corr(R_s1[m_i], R_ref[m_i]), 6),
            "rms_dR": round(float(np.sqrt(np.mean((R_s1[m_i] - R_ref[m_i]) ** 2))), 5),
            "soi_full_r": round(ev_s1["SOI"]["full_r"], 4),
            "soi_cv40_r": round(ev_s1["SOI"]["cv40_r"], 4),
            "nino34_cv40_r": round(ev_s1["NINO34"]["cv40_r"], 4),
            "params": [round(float(x), 6) for x in p_s1],
        },
        "stage2_full_reopt": {
            "r_R": round(corr(R_s2[m_i], R_ref[m_i]), 6),
            "rms_dR": round(float(np.sqrt(np.mean((R_s2[m_i] - R_ref[m_i]) ** 2))), 5),
            "soi_full_r": round(ev_s2["SOI"]["full_r"], 4),
            "soi_cv40_r": round(ev_s2["SOI"]["cv40_r"], 4),
            "nino34_cv40_r": round(ev_s2["NINO34"]["cv40_r"], 4),
            "params": [round(float(x), 6) for x in p_s2],
        },
        "strict_blind_cv_reopt": {
            "r_R": round(corr(R_cv[m_i], R_ref[m_i]), 6),
            "rms_dR": round(float(np.sqrt(np.mean((R_cv[m_i] - R_ref[m_i]) ** 2))), 5),
            "soi_tr_r": round(ev_cv["SOI"]["tr_r"], 4),
            "soi_cv40_r": round(ev_cv["SOI"]["cv40_r"], 4),
            "soi_full_r": round(ev_cv["SOI"]["full_r"], 4),
            "nino34_cv40_r": round(ev_cv["NINO34"]["cv40_r"], 4),
            "params": [round(float(x), 6) for x in p_cv],
        },
        "R_s2": R_s2,
        "ev_s2": ev_s2,
        "ev_cv": ev_cv,
    }
    print(
        f"[{name:44s} | {dof:2d}p | {dt:4.1f}s]\n"
        f"  Static O-fit   : r(R)={rec['static_init']['r_R']:.5f} (rms={rec['static_init']['rms_dR']:.4f}) | "
        f"SOI Full={rec['static_init']['soi_full_r']:.4f} | CV40={rec['static_init']['soi_cv40_r']:.4f} | Ni34 CV={rec['static_init']['nino34_cv40_r']:.4f}\n"
        f"  S1 ManifoldLock: r(R)={rec['stage1_manifold_lock']['r_R']:.5f} (rms={rec['stage1_manifold_lock']['rms_dR']:.4f}) | "
        f"SOI Full={rec['stage1_manifold_lock']['soi_full_r']:.4f} | CV40={rec['stage1_manifold_lock']['soi_cv40_r']:.4f} | Ni34 CV={rec['stage1_manifold_lock']['nino34_cv40_r']:.4f}\n"
        f"  S2 Full Re-Opt : r(R)={rec['stage2_full_reopt']['r_R']:.5f} (rms={rec['stage2_full_reopt']['rms_dR']:.4f}) | "
        f"SOI Full={rec['stage2_full_reopt']['soi_full_r']:.4f} | CV40={rec['stage2_full_reopt']['soi_cv40_r']:.4f} | Ni34 CV={rec['stage2_full_reopt']['nino34_cv40_r']:.4f}\n"
        f"  Strict Blind CV: r(R)={rec['strict_blind_cv_reopt']['r_R']:.5f} (rms={rec['strict_blind_cv_reopt']['rms_dR']:.4f}) | "
        f"SOI Tr  ={rec['strict_blind_cv_reopt']['soi_tr_r']:.4f} | CV40={rec['strict_blind_cv_reopt']['soi_cv40_r']:.4f} | Ni34 CV={rec['strict_blind_cv_reopt']['nino34_cv40_r']:.4f}"
    )
    return rec


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t, dist, dec = ep["t"], ep["dist"], ep["dec"]
    c = ep["p_ada"]["meeus_c"]
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k = [float(r[0]) for r in ada_w["k_amp_phase"]]
    run_ar2 = make_integrator_fast(t)

    comp = eval_components(t, dist, dec, c)
    O_full = comp["O"]
    R_ref = run_ar2(O_full)
    ev_ref = eval_soi_and_nino34(t, R_ref, idxs, ada_k)
    m_i = (t >= 1883.66) & (t <= 2017.46)
    print(f"=== BASELINE: Exact Native Ada MEEUS_NA (53 tidal params) ===")
    print(f"  SOI Full={ev_ref['SOI']['full_r']:.4f} | SOI Tr={ev_ref['SOI']['tr_r']:.4f} | "
          f"SOI CV40={ev_ref['SOI']['cv40_r']:.4f} | NINO34 CV40={ev_ref['NINO34']['cv40_r']:.4f}\n")

    M_full, N_full = comp["M"], comp["N"]
    ext2 = comp["poly_terms"]["Mf'_ext (26.790)"] + comp["poly_terms"]["Mt_ext (39.991)"]
    bg_def = 0.323359050043178
    R0_def = 2.78123755554501

    # Precompute raw K stencil, dec stencil, and key sinusoid basis vectors
    step = 1.0 / 12.0
    pi2 = 2.0 * np.pi
    e9, e10 = 0.962464665789425, 0.2551627586257417
    Km, K0, Kp = comp["K"]
    dm = np.interp(t - step, t, dec)
    d0 = dec
    dp = np.interp(t + step, t, dec)

    # Basis for key sinusoids (cos, sin) so phase optimization is smooth & unbounded!
    f_mfp = 26.789872282079852
    f_evect = 13.481040134476975
    f_2N = 0.10752592889922293
    f_trop = 13.368054658815119
    f_N = 0.05376296444961146

    def cs(freq):
        return np.cos(pi2 * freq * t), np.sin(pi2 * freq * t)

    c_mfp, s_mfp = cs(f_mfp)
    c_ev, s_ev = cs(f_evect)
    c_2N, s_2N = cs(f_2N)
    c_tr, s_tr = cs(f_trop)
    c_N, s_N = cs(f_N)

    # Convert original (amp, phase) to (a_cos, a_sin): amp*cos(wt + ph) = amp*cos(ph)*cos(wt) - amp*sin(ph)*sin(wt)
    def ap_to_cs(amp, ph):
        return amp * np.cos(ph), -amp * np.sin(ph)

    results = []

    # -------------------------------------------------------------------------
    # MODEL 1: 4-Param Lorentzian Radial Damping Window (replaces 10-param poly!)
    #   O = e6*M + (e7 + b10*M)*N / (1 + a*M^2) + ext2   [47 tidal params total]
    # -------------------------------------------------------------------------
    def build_lorentz4(p):
        e6, e7, b10, a = p
        O = e6 * M_full + (e7 + b10 * M_full) * N_full / (1.0 + a * M_full * M_full) + ext2
        return O, bg_def, R0_def

    # Quick static fit to O_poly for clean warm start
    O_poly = O_full - ext2
    r_st = minimize(
        lambda p: np.mean((p[0] * M_full[m_i] + (p[1] + p[2] * M_full[m_i]) * N_full[m_i] / (1.0 + p[3] * M_full[m_i] ** 2) - O_poly[m_i]) ** 2),
        [c[0], c[1], c[2], 0.015], method="Nelder-Mead"
    )
    p0_lor4 = r_st.x
    b_lor4 = [(None, None), (None, None), (None, None), (0.0, 1.0)]
    results.append(optimize_model(
        "C1. 4-Param Lorentzian Poly (47p total)", 47, build_lorentz4, p0_lor4,
        t, R_ref, idxs, ada_k, run_ar2, bounds=b_lor4
    ))

    # -------------------------------------------------------------------------
    # MODEL 2: 4-Param Gaussian Radial Damping Window (replaces 10-param poly!)
    #   O = e6*M + (e7 + b10*M)*N * exp(-a*M^2) + ext2   [47 tidal params total]
    # -------------------------------------------------------------------------
    def build_gauss4(p):
        e6, e7, b10, a = p
        O = e6 * M_full + (e7 + b10 * M_full) * N_full * np.exp(-a * M_full * M_full) + ext2
        return O, bg_def, R0_def

    r_st_g = minimize(
        lambda p: np.mean((p[0] * M_full[m_i] + (p[1] + p[2] * M_full[m_i]) * N_full[m_i] * np.exp(-p[3] * M_full[m_i] ** 2) - O_poly[m_i]) ** 2),
        [c[0], c[1], c[2], 0.013], method="Nelder-Mead"
    )
    results.append(optimize_model(
        "C2. 4-Param Gaussian Poly (47p total)", 47, build_gauss4, r_st_g.x,
        t, R_ref, idxs, ada_k, run_ar2, bounds=b_lor4
    ))

    # -------------------------------------------------------------------------
    # MODEL 3: 4-Param Lorentzian + bg offset (47p + bg -> tests DC leak absorption)
    # -------------------------------------------------------------------------
    def build_lorentz4_bg(p):
        e6, e7, b10, a, bg = p
        O = e6 * M_full + (e7 + b10 * M_full) * N_full / (1.0 + a * M_full * M_full) + ext2
        return O, bg, R0_def

    p0_lor4_bg = np.append(p0_lor4, bg_def)
    b_lor4_bg = b_lor4 + [(None, None)]
    results.append(optimize_model(
        "C3. 4-Param Lorentzian Poly + bg (47p)", 47, build_lorentz4_bg, p0_lor4_bg,
        t, R_ref, idxs, ada_k, run_ar2, bounds=b_lor4_bg
    ))

    # -------------------------------------------------------------------------
    # MODEL 4: Pruned 20-Param Lorentzian MEEUS_NA (53 -> 20 params, 62% cut!)
    #   - M = b16*K0 + b17*Kp (2 params; b15=-0.36 dropped!)
    #   - L(d) = b21*(|sin d|-e10) + b22*cos(d+b23) + b24*cos(2d+b25) (5 params)
    #   - N = b18*Lm + b19*L0 + b20*Lp + Evect(2) + 2N(2) (7 params)
    #   - O = e6*M + (e7 + b10*M)*N / (1 + a*M^2) + Mf'(2) (6 params)
    #   Total = 2 + 5 + 7 + 6 = 20 tidal parameters!
    # -------------------------------------------------------------------------
    def build_pruned20(p):
        (b16, b17, b18, b19, b20, b21, b22, b23, b24, b25,
         ev_c, ev_s, n2_c, n2_s, mfp_c, mfp_s,
         e6, e7, b10, a) = p
        M = b16 * K0 + b17 * Kp
        Lm = (np.abs(np.sin(dm)) - e10) * b21 + np.cos(dm + b23) * b22 + np.cos(2.0 * dm + b25) * b24
        L0 = (np.abs(np.sin(d0)) - e10) * b21 + np.cos(d0 + b23) * b22 + np.cos(2.0 * d0 + b25) * b24
        Lp = (np.abs(np.sin(dp)) - e10) * b21 + np.cos(dp + b23) * b22 + np.cos(2.0 * dp + b25) * b24
        N = b18 * Lm + b19 * L0 + b20 * Lp + ev_c * c_ev + ev_s * s_ev + n2_c * c_2N + n2_s * s_2N
        O = e6 * M + (e7 + b10 * M) * N / (1.0 + a * M * M) + mfp_c * c_mfp + mfp_s * s_mfp
        return O, bg_def, R0_def

    ev_c0, ev_s0 = ap_to_cs(c[43], c[44])
    n2_c0, n2_s0 = ap_to_cs(c[39], c[40])
    mfp_c0, mfp_s0 = ap_to_cs(c[47], c[48])
    p0_20 = np.array([
        c[11], c[12], c[13], c[14], c[15],
        c[16], c[17], c[18], c[19], c[20],
        ev_c0, ev_s0, n2_c0, n2_s0, mfp_c0, mfp_s0,
        p0_lor4[0], p0_lor4[1], p0_lor4[2], p0_lor4[3],
    ])
    b_20 = [(None, None)] * 19 + [(0.0, 1.0)]
    results.append(optimize_model(
        "C4. Pruned 20-Param Lorentzian MEEUS_NA", 20, build_pruned20, p0_20,
        t, R_ref, idxs, ada_k, run_ar2, bounds=b_20, maxiter_s1=5000, maxiter_s2=5000
    ))

    # -------------------------------------------------------------------------
    # MODEL 5: Ultra-Compact 14-Param Pure Ephemeris + Mf' + Lorentzian (74% cut!)
    #   - M = b16*K0 + b17*Kp (2 params)
    #   - L(d) = b22*cos(d+b23) + b24*cos(2d+b25) (4 params; |sin d| dropped)
    #   - N = b18*Lm + b19*L0 + b20*Lp (3 params; ZERO N sinusoids!)
    #   - O = e6*M + e7*N / (1 + a*M^2) + Mf'(2) (5 params)
    #   Total = 2 + 4 + 3 + 5 = 14 tidal parameters!
    # -------------------------------------------------------------------------
    def build_ultra14(p):
        (b16, b17, b18, b19, b20, b22, b23, b24, b25,
         mfp_c, mfp_s, e6, e7, a) = p
        M = b16 * K0 + b17 * Kp
        Lm = np.cos(dm + b23) * b22 + np.cos(2.0 * dm + b25) * b24
        L0 = np.cos(d0 + b23) * b22 + np.cos(2.0 * d0 + b25) * b24
        Lp = np.cos(dp + b23) * b22 + np.cos(2.0 * dp + b25) * b24
        N = b18 * Lm + b19 * L0 + b20 * Lp
        O = e6 * M + e7 * N / (1.0 + a * M * M) + mfp_c * c_mfp + mfp_s * s_mfp
        return O, bg_def, R0_def

    p0_14 = np.array([
        c[11], c[12], c[13], c[14], c[15],
        c[17], c[18], c[19], c[20],
        mfp_c0, mfp_s0,
        p0_lor4[0], p0_lor4[1], p0_lor4[3],
    ])
    b_14 = [(None, None)] * 13 + [(0.0, 1.0)]
    results.append(optimize_model(
        "C5. Ultra-Compact 14-Param Ephem+Mf'+Lor", 14, build_ultra14, p0_14,
        t, R_ref, idxs, ada_k, run_ar2, bounds=b_14, maxiter_s1=5000, maxiter_s2=5000
    ))

    # Save JSON summary (without large numpy arrays)
    summary = {
        "baseline_53p": {
            "dof": 53,
            "soi_full_r": round(ev_ref["SOI"]["full_r"], 4),
            "soi_tr_r": round(ev_ref["SOI"]["tr_r"], 4),
            "soi_cv40_r": round(ev_ref["SOI"]["cv40_r"], 4),
            "nino34_cv40_r": round(ev_ref["NINO34"]["cv40_r"], 4),
        },
        "models": [
            {k: v for k, v in r.items() if k not in ("R_s2", "ev_s2", "ev_cv")}
            for r in results
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 3-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval!) ---
    fig = plt.figure(figsize=(15.5, 11.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.38, wspace=0.22,
                          left=0.065, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Compact Refactored MEEUS_NA Re-Optimized Inside the Exact Ada AR(2) Integrator (SOI 1883.7–2017.4)",
        fontsize=13.2, fontweight="bold"
    )

    # Panel A (Top-Left): Static O-fit vs Inside-Integrator Re-Opt (SOI Full r)
    axA = fig.add_subplot(gs[0, 0])
    labels = ["Full 53p\n(Ref)"] + [f"C{i+1}\n({r['dof']}p)" for i, r in enumerate(results)]
    x = np.arange(len(labels))
    w = 0.26
    vals_stat = [ev_ref["SOI"]["full_r"]] + [r["static_init"]["soi_full_r"] for r in results]
    vals_s1 = [ev_ref["SOI"]["full_r"]] + [r["stage1_manifold_lock"]["soi_full_r"] for r in results]
    vals_s2 = [ev_ref["SOI"]["full_r"]] + [r["stage2_full_reopt"]["soi_full_r"] for r in results]
    b1 = axA.bar(x - w, vals_stat, w, color="#b0c4de", label="Static O-fit (no integrator re-opt)")
    b2 = axA.bar(x, vals_s1, w, color="#ff9800", label="Stage 1: Manifold R-lock")
    b3 = axA.bar(x + w, vals_s2, w, color="#d62728", label="Stage 2: Inside-Integrator SOI Re-Opt")
    axA.axhline(ev_ref["SOI"]["full_r"], color="#333333", ls="--", lw=0.9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.012, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=6.6, rotation=90)
    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=8.3)
    axA.set_ylabel("SOI Full Correlation r")
    axA.set_ylim(0.0, 0.92)
    axA.set_title("A. Full-Span SOI Skill: Static Fit vs. Inside-Integrator Re-Optimization", fontsize=9.8, loc="left")
    axA.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B (Top-Right): Strict Blind CV (1940-1970) on SOI & NINO34 (never seen by optimizer!)
    axB = fig.add_subplot(gs[0, 1])
    cv_soi_vals = [ev_ref["SOI"]["cv40_r"]] + [r["strict_blind_cv_reopt"]["soi_cv40_r"] for r in results]
    cv_ni_vals = [ev_ref["NINO34"]["cv40_r"]] + [r["strict_blind_cv_reopt"]["nino34_cv40_r"] for r in results]
    w2 = 0.34
    bb1 = axB.bar(x - w2 / 2, cv_soi_vals, w2, color="#d62728", label="SOI Blind CV (1940–1970)")
    bb2 = axB.bar(x + w2 / 2, cv_ni_vals, w2, color="#1f5aa6", label="NINO34 Blind CV (1940–1970)")
    axB.axhline(ev_ref["SOI"]["cv40_r"], color="#d62728", ls="--", lw=0.8, alpha=0.7)
    axB.axhline(ev_ref["NINO34"]["cv40_r"], color="#1f5aa6", ls="--", lw=0.8, alpha=0.7)
    for bars in (bb1, bb2):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.2)
    axB.set_xticks(x)
    axB.set_xticklabels(labels, fontsize=8.3)
    axB.set_ylabel("Strict Blind CV Correlation r")
    axB.set_ylim(0.0, 0.85)
    axB.set_title("B. Honest Blind Generalization (1940–1970 Excluded from Integrator Optimization)", fontsize=9.8, loc="left")
    axB.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C (Middle spanning): Manifold Overlay R(t) — Exact 53p vs C1 (4-param Lorentzian) vs C4 (20p) vs C5 (14p)
    axC = fig.add_subplot(gs[1, :])
    ti_m = t[m_i]
    axC.plot(ti_m, R_ref[m_i], color="#1f5aa6", lw=1.6, label="Exact Ada 53p Manifold R_SOI(t)")
    axC.plot(ti_m, results[0]["R_s2"][m_i], color="#d62728", lw=1.1, ls="--",
             label=f"C1 4-Param Lorentzian Poly (47p): r(R)={results[0]['stage2_full_reopt']['r_R']:.5f}, SOI={results[0]['stage2_full_reopt']['soi_full_r']:.4f}")
    axC.plot(ti_m, results[3]["R_s2"][m_i], color="#2ca02c", lw=0.95, alpha=0.85,
             label=f"C4 Pruned 20-Param Lorentzian (20p): r(R)={results[3]['stage2_full_reopt']['r_R']:.5f}, SOI={results[3]['stage2_full_reopt']['soi_full_r']:.4f}")
    axC.plot(ti_m, results[4]["R_s2"][m_i], color="#ff7f0e", lw=0.85, alpha=0.8,
             label=f"C5 Ultra-Compact 14-Param (14p): r(R)={results[4]['stage2_full_reopt']['r_R']:.5f}, SOI={results[4]['stage2_full_reopt']['soi_full_r']:.4f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axC.set_xlim(1883.67, 2017.42)
    axC.set_ylabel("Manifold R(t)")
    axC.set_title("C. Full-Interval Manifold Phase Lock (1883.7–2017.4): Compact Refactored Forms vs. Exact 53-Param R_SOI", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D (Bottom spanning): Full-Interval SOI Time-Series — Observed BLUE vs Best Compact Model RED
    best_compact = results[3]  # C4 20-param Lorentzian (or C1 if C4 is much lower; pick best <=20p or C1)
    if results[3]["stage2_full_reopt"]["soi_full_r"] < 0.60:
        best_compact = results[0]
    axD = fig.add_subplot(gs[2, :])
    ti_s = best_compact["ev_s2"]["SOI"]["t"]
    yi_s = best_compact["ev_s2"]["SOI"]["y"]
    pr_s = best_compact["ev_s2"]["SOI"]["pred_all"]
    axD.plot(ti_s, yi_s, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed SOI (z-scored)")
    axD.plot(ti_s, pr_s, color="#d62728", lw=0.95, alpha=0.92,
             label=f"Model: {best_compact['name']} (Full r={best_compact['stage2_full_reopt']['soi_full_r']:.4f}, Blind CV 1940–70={best_compact['strict_blind_cv_reopt']['soi_cv40_r']:.4f})")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axD.set_xlim(1883.67, 2017.42)
    axD.set_xlabel("Year")
    axD.set_ylabel("SOI (z)")
    axD.set_title(f"D. Full-Interval SOI Fit (1883.7–2017.4): Observed (BLUE) vs. {best_compact['name']} (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=8.0, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
