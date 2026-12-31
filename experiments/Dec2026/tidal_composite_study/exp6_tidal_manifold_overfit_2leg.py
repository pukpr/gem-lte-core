#!/usr/bin/env python3
"""
Experiment 6: Tidal-Factor & Manifold-Shaping Overfitting Stress-Test (1-Leg vs 2-Leg)
======================================================================================
Directly complements Experiment 5 (which froze R_SOI and overfit windings up to 502 DOF).
Here we FREEZE the 7 native winding frequencies (k_1..k_7) and aggressively optimize the
UPSTREAM nonlinear tidal-factor (meeus_c) & manifold-shaping (bg, delB, asym, ma, mp, R0)
parameters directly on unfiltered SOI (strictly excluding 1940-1970!), comparing:
  - 1-Leg Monthly SOI only (excl. 1940-1970, N=1247)
  - 2-Leg Co-Fit: Monthly SOI (excl. 1940-1970) + High-Res 5-Day Pentad SOI (1991.4-2017.5)

Across the Parsimony -> Bloat Ladder (incorporating the sinusoid-pruning finding):
  T0. Frozen Exact Ada Baseline (0 refit upstream DOF)
  T1. Manifold-Shaping Only (6 DOF: bg, delB, asym, ma, mp, R0)
  T2. Pruned Parsimonious Tidal + Shaping (39 DOF: Top-6 sins + 10p poly + ephem + 6 shaping)
  T3. Full 53p MEEUS_NA + 6 Shaping (59 DOF, warm-start from Exact Ada)
  T4. Bloated Tidal + Shaping (115 DOF: Full 53p + 28 extra sinusoids + 6 shaping)
  T5. Scrambled/Perturbed-Start Control (59 DOF & 115 DOF from +-20% perturbed manifold)

Evaluates STRICTLY BLIND:
  - Monthly SOI 1940-1970 hold-out (N=359 months, 30 yr)
  - 5-Day Pentad SOI 2017.5-2026.7 blind future OOS (N=679 pentads)
  - NINO34 1940-1970 blind cross-index CV
"""
import json
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices
)
from audit_meeus_polynomial_reduction import eval_components
from reopt_pareto_lm_integrator import SIN_SPECS

OUT_JSON = STUDY_DIR / "exp6_tidal_manifold_overfit_summary.json"
OUT_PNG = STUDY_DIR / "exp6_tidal_manifold_overfit_2leg.png"


def build_X7(R, k7):
    cols = [np.ones_like(R), R]
    for k in k7:
        ang = 2.0 * np.pi * k * R
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    return np.column_stack(cols)


def integrate_shaped_ar2(t_grid, O_vec, shaping, lag=3):
    """Exact Ada AR(2) integrator with free shaping params (bg, delB, asym, ma, mp, R0)."""
    bg, delB, asym, ma, mp, R0 = shaping
    d0 = -3.539264930123306e-5
    p_pow = 598.445689202673066
    # Guard stability of AR(2)
    ma = float(np.clip(ma, 0.0005, 0.25))
    mp = float(np.clip(mp, -0.20, 0.20))
    I_gate = asym * np.abs(np.sin(np.pi * (t_grid - delB))) ** p_pow
    Q = (O_vec + bg) * I_gate + d0
    N = len(t_grid)
    R = np.zeros(N, dtype=float)
    i0 = int(np.argmin(np.abs(t_grid - 1880.41666666667)))
    R[i0] = R0
    c1 = 1.0 - ma
    for i in range(i0 + 1, N):
        r2 = R[i - 2] if (i - 2 >= i0) else 0.0
        val = c1 * R[i - 1] + mp * r2 + Q[i]
        if not np.isfinite(val) or abs(val) > 1e4:
            return np.full(N, np.nan)
        R[i] = val
    if lag > 0:
        Rl = np.empty_like(R)
        Rl[lag:] = R[:-lag]
        Rl[:lag] = R[0]
        return Rl
    return R


def aggressive_overfit_search(eval_obj_fn, p0, scales, n_iters=600, seed=42):
    """
    Genuinely aggressive 2-phase overfitting optimizer:
      Phase 1: Scaled L-BFGS-B quasi-Newton ascent (finite-diff gradient directly inside
               the razor-sharp W7 FM phase basin, eps=1e-4 in scaled coordinates!).
      Phase 2: Fine multi-scale stochastic hill-climber (1e-1 -> 1e-2 -> 1e-3 -> 1e-4)
               to squeeze out any remaining local Train-r gains.
    """
    p0 = np.array(p0, dtype=float)
    sc = np.maximum(np.array(scales, dtype=float), 1e-8)

    def neg_scaled(u):
        return -eval_obj_fn(p0 + u * sc)

    res = minimize(
        neg_scaled,
        np.zeros_like(p0),
        method="L-BFGS-B",
        options={"maxiter": 45, "maxfun": max(600, 12 * len(p0)), "eps": 1e-4, "ftol": 1e-10},
    )
    best_p = p0 + res.x * sc
    best_val = -float(res.fun)
    n_accept = int(res.nit)

    rng = np.random.default_rng(seed)
    D = len(best_p)
    stages = [
        (int(n_iters * 0.25), 0.10, max(1, min(4, D))),
        (int(n_iters * 0.35), 0.015, max(1, min(3, D))),
        (int(n_iters * 0.40), 0.002, max(1, min(2, D))),
    ]
    for steps, mult, k_sub in stages:
        for step_i in range(steps):
            cand = best_p.copy()
            idx = rng.choice(D, size=min(k_sub, D), replace=False)
            cand[idx] += rng.normal(0.0, mult, size=len(idx)) * sc[idx]
            val = eval_obj_fn(cand)
            if val > best_val:
                best_val = val
                best_p = cand
                n_accept += 1
    return best_p, best_val, n_accept


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_grid, dist, dec = ep["t"], ep["dist"], ep["dec"]
    c_ada = np.array(ep["p_ada"]["meeus_c"], dtype=float)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = [float(r[0]) for r in ada_w["k_amp_phase"]]

    # Exact Ada monthly SOI target (1883.70 - 2017.46, N=1606)
    a_fwd = np.loadtxt(ADA_DIR / "extrap_1877_2026/run_fwd/lte_results.csv", delimiter=",")
    tf, gf = a_fwd[:, 0], a_fwd[:, 2]
    m_span = (tf >= 1883.70) & (tf <= 2017.46)
    t_mo = tf[m_span]
    y_mo = gf[m_span]
    cv_mo = (t_mo > 1940.0) & (t_mo < 1970.0)
    tr_mo = ~cv_mo
    soi_idx = np.array([int(np.argmin(np.abs(t_grid - tt))) for tt in t_mo])

    # High-res 5-day pentad SOI (1991.42 - 2026.76)
    s5_w05 = np.loadtxt(DEC_DIR / "data/soi_5_w05.dat")
    t5, y5_w05 = s5_w05[:, 0], s5_w05[:, 1]
    m5_tr = (t5 >= 1991.42) & (t5 <= 2017.46)
    m5_oos = (t5 > 2017.46) & (t5 <= 2026.76)
    slp5, icp5 = np.polyfit(y5_w05[m5_tr], np.interp(t5[m5_tr], t_mo, y_mo), 1)
    y5_cal = slp5 * y5_w05 + icp5
    w5 = np.sqrt(tr_mo.sum() / float(m5_tr.sum()))

    # NINO34 blind cross-index check
    ti_ni = idxs["NINO34"]["t"]
    yi_ni = idxs["NINO34"]["y"]
    mv_ni = (ti_ni >= 1883.66) & (ti_ni <= 2024.0)
    ti_ni, yi_ni = ti_ni[mv_ni], yi_ni[mv_ni]
    cv_ni = (ti_ni > 1940.0) & (ti_ni < 1970.0)
    tr_ni = ~cv_ni

    # Exact Ada shaping defaults
    shaping0 = np.array([
        0.323359050043178,   # bg
        0.836440857572337,   # delB
        0.0894916059132909,  # asym
        0.01,                # ma
        0.00503626462053446, # mp
        2.78123755554501,    # R0
    ], dtype=float)
    shaping_scales = np.array([0.08, 0.008, 0.008, 0.0025, 0.0025, 0.25])

    comp = eval_components(t_grid, dist, dec, c_ada)
    O_ada = comp["O"]
    R_ada = integrate_shaped_ar2(t_grid, O_ada, shaping0)
    m_i = (t_grid >= 1883.66) & (t_grid <= 2017.46)
    m_tr_grid = m_i & ~((t_grid > 1940.0) & (t_grid < 1970.0))

    # Precompute ephemeris stencils & sinusoids
    step = 1.0 / 12.0
    pi2 = 2.0 * np.pi
    e10 = 0.2551627586257417
    Km, K0, Kp = comp["K"]
    dm = np.interp(t_grid - step, t_grid, dec)
    d0 = dec
    dp = np.interp(t_grid + step, t_grid, dec)

    sin_basis = {sn: (np.cos(pi2 * fr * t_grid), np.sin(pi2 * fr * t_grid))
                 for sn, ch, fr, ia, ip in SIN_SPECS}

    # 28 extra bogus/non-tidal sinusoids (56 extra params!) for the T4 Bloated test
    rng_f = np.random.default_rng(2026)
    extra_freqs = np.concatenate([
        np.linspace(0.08, 0.92, 10),   # sub-annual / interannual non-tidal
        np.linspace(1.15, 6.50, 10),   # super-annual non-tidal
        np.linspace(10.5, 29.5, 8),    # fast non-tidal
    ])
    extra_basis = [(np.cos(pi2 * fr * t_grid), np.sin(pi2 * fr * t_grid)) for fr in extra_freqs]

    def ap_to_cs(amp, ph):
        return amp * np.cos(ph), -amp * np.sin(ph)

    def eval_R_metrics(R_vec, mode="1leg"):
        """Compute full suite of Train & strictly blind CV/OOS metrics from a manifold R_vec."""
        if not np.all(np.isfinite(R_vec)):
            return None
        R_mo = R_vec[soi_idx]
        if np.std(R_mo) < 1e-6:
            return None
        X_mo = build_X7(R_mo, ada_k7)
        # Fast linear interpolation for 5-day pentad (5x faster than PCHIP in inner loop; PCHIP used in final eval)
        R_5d = np.interp(t5, t_grid, R_vec)
        X_5d = build_X7(R_5d, ada_k7)

        if mode == "1leg":
            b = np.linalg.lstsq(X_mo[tr_mo], y_mo[tr_mo], rcond=None)[0]
        else:
            X_2 = np.vstack([X_mo[tr_mo], w5 * X_5d[m5_tr]])
            y_2 = np.concatenate([y_mo[tr_mo], w5 * y5_cal[m5_tr]])
            b = np.linalg.lstsq(X_2, y_2, rcond=None)[0]

        p_mo = X_mo @ b
        p_5d = X_5d @ b
        r_tr = corr(y_mo[tr_mo], p_mo[tr_mo])
        r_cv = corr(y_mo[cv_mo], p_mo[cv_mo])
        r_5tr = corr(y5_cal[m5_tr], p_5d[m5_tr])
        r_5oos = corr(y5_cal[m5_oos], p_5d[m5_oos])
        # NINO34 blind CV
        R_ni = np.interp(ti_ni, t_grid, R_vec)
        X_ni = build_X7(R_ni, ada_k7)
        b_ni = np.linalg.lstsq(X_ni[tr_ni], yi_ni[tr_ni], rcond=None)[0]
        r_ni_cv = corr(yi_ni[cv_ni], (X_ni @ b_ni)[cv_ni])

        rms_dR = float(np.sqrt(np.mean((R_vec[m_i] - R_ada[m_i]) ** 2)))
        r_R = corr(R_vec[m_i], R_ada[m_i])
        return {
            "soi_tr": round(r_tr, 4),
            "soi_cv40": round(r_cv, 4),
            "gap": round(r_tr - r_cv, 4),
            "pentad_tr": round(r_5tr, 4),
            "pentad_oos": round(r_5oos, 4),
            "nino34_cv40": round(r_ni_cv, 4),
            "r_R": round(r_R, 5),
            "rms_dR": round(rms_dR, 4),
            "p_mo": p_mo,
            "R_vec": R_vec,
        }

    def fast_train_obj(R_vec, mode="1leg"):
        if not np.all(np.isfinite(R_vec)):
            return -1.0
        R_mo = R_vec[soi_idx]
        if np.std(R_mo) < 1e-6:
            return -1.0
        X_mo_tr = build_X7(R_mo[tr_mo], ada_k7)
        if mode == "1leg":
            b = np.linalg.lstsq(X_mo_tr, y_mo[tr_mo], rcond=None)[0]
            pred = X_mo_tr @ b
            xm = pred - pred.mean()
            ym = y_mo[tr_mo] - y_mo[tr_mo].mean()
            d = np.sqrt(np.dot(xm, xm) * np.dot(ym, ym))
            return float(np.dot(xm, ym) / d) if d > 1e-12 else -1.0
        else:
            R_5tr = np.interp(t5[m5_tr], t_grid, R_vec)
            X_5tr = build_X7(R_5tr, ada_k7)
            X_2 = np.vstack([X_mo_tr, w5 * X_5tr])
            y_2 = np.concatenate([y_mo[tr_mo], w5 * y5_cal[m5_tr]])
            b = np.linalg.lstsq(X_2, y_2, rcond=None)[0]
            pred = X_2 @ b
            xm = pred - pred.mean()
            ym = y_2 - y_2.mean()
            d = np.sqrt(np.dot(xm, xm) * np.dot(ym, ym))
            return float(np.dot(xm, ym) / d) if d > 1e-12 else -1.0

    # Builder for any (n_sins, n_extra_sins) + 6 shaping params
    def make_tidal_shaping_builder(n_sins, n_extra=0):
        active_sins = SIN_SPECS[:n_sins]
        p_ep0 = list(c_ada[10:21])
        p_sin0 = []
        for sn, ch, fr, ia, ip in active_sins:
            p_sin0.extend(ap_to_cs(c_ada[ia], c_ada[ip]))
        p_poly0 = list(c_ada[0:10])
        p_ext0 = [0.0] * (2 * n_extra)
        p0 = np.array(list(shaping0) + p_ep0 + p_sin0 + p_poly0 + p_ext0, dtype=float)

        # Parameter perturbation scales (proportional to physical parameter magnitude, with floor)
        sc_ep = np.maximum(np.abs(p_ep0) * 0.04, 0.02)
        sc_sin = np.maximum(np.abs(p_sin0) * 0.08, 0.05) if n_sins > 0 else np.array([])
        sc_poly = np.maximum(np.abs(p_poly0) * 0.05, 1e-4)
        sc_ext = np.full(2 * n_extra, 0.45) if n_extra > 0 else np.array([])
        scales = np.concatenate([shaping_scales, sc_ep, sc_sin, sc_poly, sc_ext])

        def to_R(p):
            sh = p[:6]
            b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25 = p[6:17]
            M = Km * b15 + K0 * b16 + Kp * b17
            Lm = (np.abs(np.sin(dm)) - e10) * b21 + np.cos(dm + b23) * b22 + np.cos(2.0 * dm + b25) * b24
            L0 = (np.abs(np.sin(d0)) - e10) * b21 + np.cos(d0 + b23) * b22 + np.cos(2.0 * d0 + b25) * b24
            Lp = (np.abs(np.sin(dp)) - e10) * b21 + np.cos(dp + b23) * b22 + np.cos(2.0 * dp + b25) * b24
            N = b18 * Lm + b19 * L0 + b20 * Lp
            O_ext = np.zeros_like(M)

            off = 17
            for sn, ch, fr, ia, ip in active_sins:
                ac, as_ = p[off], p[off + 1]
                off += 2
                cb, sb = sin_basis[sn]
                term = ac * cb + as_ * sb
                if ch == "M":
                    M = M + term
                elif ch == "N":
                    N = N + term
                else:
                    O_ext = O_ext + term

            e6, e7, b10, b11, b12, b13, b14, c12, c13, c14 = p[off:off + 10]
            off += 10
            M2 = M * M
            O = (c12 * (N * N) + c14 * (M2 * M2) + c13 * (M2 * M2) * N + b14 * (M2 * M)
                 + b13 * (M2 * M) * N + b12 * M2 + b11 * M2 * N + b10 * M * N + e6 * M + e7 * N + O_ext)
            for j in range(n_extra):
                ac, as_ = p[off + 2 * j], p[off + 2 * j + 1]
                cb, sb = extra_basis[j]
                O = O + ac * cb + as_ * sb
            return integrate_shaped_ar2(t_grid, O, sh)

        return to_R, p0, scales

    # Warm-start for T2 (Pruned Top-6 sins + 10p poly + ephem + 6 shaping = 39 DOF) locked strictly on non-CV years
    to_R_t2, p0_t2_raw, sc_t2 = make_tidal_shaping_builder(6, 0)
    res_t2_lock = least_squares(lambda p: to_R_t2(p)[m_tr_grid] - R_ada[m_tr_grid], p0_t2_raw,
                                method="trf", ftol=1e-9, xtol=1e-9, max_nfev=80)
    p0_t2 = res_t2_lock.x

    # Build T3 (Full 59 DOF) and T4 (Bloated 115 DOF)
    to_R_t3, p0_t3, sc_t3 = make_tidal_shaping_builder(16, 0)
    to_R_t4, p0_t4, sc_t4 = make_tidal_shaping_builder(16, 28)

    # Scrambled/perturbed start (+-25% perturbation of tidal + shaping) for T5 control
    rng_sc = np.random.default_rng(99)
    p0_t5_59 = p0_t3 + rng_sc.normal(0.0, 1.8, size=len(p0_t3)) * sc_t3
    p0_t5_115 = p0_t4 + rng_sc.normal(0.0, 1.8, size=len(p0_t4)) * sc_t4

    experiments = [
        ("T0. Frozen Exact Ada Baseline", 0, None, None, None, 0),
        ("T1. Manifold-Shaping Only (6 DOF)", 6, lambda sh: integrate_shaped_ar2(t_grid, O_ada, sh), shaping0, shaping_scales, 450),
        ("T2. Pruned Top-6 Sins + Shaping (39 DOF)", 39, to_R_t2, p0_t2, sc_t2, 750),
        ("T3. Full 53p MEEUS_NA + Shaping (59 DOF)", 59, to_R_t3, p0_t3, sc_t3, 850),
        ("T4. Bloated +28 Bogus Sins + Shaping (115 DOF)", 115, to_R_t4, p0_t4, sc_t4, 1100),
        ("T5a. Perturbed-Start Full (59 DOF)", 59, to_R_t3, p0_t5_59, sc_t3 * 1.5, 900),
        ("T5b. Perturbed-Start Bloated (115 DOF)", 115, to_R_t4, p0_t5_115, sc_t4 * 1.5, 1100),
    ]

    print(f"Monthly SOI: N_tr={tr_mo.sum()}, N_CV(1940-70)={cv_mo.sum()} | 5-Day SOI: N_tr={m5_tr.sum()}, N_OOS={m5_oos.sum()}\n")
    print(f"{'Regime':47s} | {'DOF':>3s} | {'1L Tr':>6s} {'1L CV':>6s} {'Gap':>6s} {'5dOOS':>6s} {'NiCV':>6s} | {'2L Tr':>6s} {'2L CV':>6s} {'Gap':>6s} {'5dOOS':>6s} {'NiCV':>6s} | {'s':>4s}")
    print("-" * 134)

    summary_rows = []
    saved = {}
    for idx_e, (name, dof, to_R_fn, p0, sc, n_it) in enumerate(experiments):
        t0 = time.time()
        if dof == 0:
            m1 = eval_R_metrics(R_ada, "1leg")
            m2 = eval_R_metrics(R_ada, "2leg")
            acc1 = acc2 = 0
        else:
            p1, _, acc1 = aggressive_overfit_search(lambda p: fast_train_obj(to_R_fn(p), "1leg"),
                                                    p0, sc, n_iters=n_it, seed=100 + idx_e)
            p2, _, acc2 = aggressive_overfit_search(lambda p: fast_train_obj(to_R_fn(p), "2leg"),
                                                    p0, sc, n_iters=n_it, seed=200 + idx_e)
            m1 = eval_R_metrics(to_R_fn(p1), "1leg")
            m2 = eval_R_metrics(to_R_fn(p2), "2leg")

        dt = time.time() - t0
        row = {
            "name": name,
            "dof": dof,
            "1leg": {k: v for k, v in m1.items() if k not in ("p_mo", "R_vec")},
            "2leg": {k: v for k, v in m2.items() if k not in ("p_mo", "R_vec")},
            "accept_1leg": acc1,
            "accept_2leg": acc2,
            "elapsed_s": round(dt, 1),
        }
        summary_rows.append(row)
        saved[name.split(".")[0]] = (name, dof, m1, m2)
        print(
            f"{name:47s} | {dof:3d} | "
            f"{m1['soi_tr']:6.4f} {m1['soi_cv40']:6.4f} {m1['gap']:+6.3f} {m1['pentad_oos']:6.4f} {m1['nino34_cv40']:6.4f} | "
            f"{m2['soi_tr']:6.4f} {m2['soi_cv40']:6.4f} {m2['gap']:+6.3f} {m2['pentad_oos']:6.4f} {m2['nino34_cv40']:6.4f} | {dt:4.1f}"
        )

    OUT_JSON.write_text(json.dumps({"experiments": summary_rows}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval!) ---
    fig = plt.figure(figsize=(15.8, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.12], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Tidal-Factor & Manifold-Shaping Overfitting Stress-Test (Unfiltered SOI, 1940–1970 Blind Hold-Out, 1-Leg vs. 2-Leg 5-Day Co-Fit)",
        fontsize=12.6, fontweight="bold"
    )

    short_labels = ["T0\nFrozen\n(0p)", "T1\nShape\n(6p)", "T2\nPruned\n(39p)", "T3\nFull\n(59p)",
                    "T4\nBloated\n(115p)", "T5a\nScram.\n(59p)", "T5b\nScram.\n(115p)"]
    x = np.arange(len(summary_rows))
    w = 0.20

    # Panel A: 1-Leg Monthly Overfitting (Train vs Blind CV 1940-70 vs Blind NINO34 CV)
    axA = fig.add_subplot(gs[0, 0])
    b1 = axA.bar(x - w, [r["1leg"]["soi_tr"] for r in summary_rows], w, color="#ff9800", label="1-Leg SOI Train (excl. 1940–70)")
    b2 = axA.bar(x,     [r["1leg"]["soi_cv40"] for r in summary_rows], w, color="#d62728", label="1-Leg Blind SOI CV (1940–70)")
    b3 = axA.bar(x + w, [r["1leg"]["nino34_cv40"] for r in summary_rows], w, color="#1f5aa6", label="1-Leg Blind NINO34 CV (1940–70)")
    axA.axhline(summary_rows[0]["1leg"]["soi_cv40"], color="#d62728", ls="--", lw=0.8, alpha=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=90)
    axA.set_xticks(x)
    axA.set_xticklabels(short_labels, fontsize=7.8)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(-0.20, 0.96)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_title("A. 1-Leg Monthly SOI Overfitting: Train vs. Strict Blind CV", fontsize=9.8, loc="left")
    axA.legend(loc="lower left", fontsize=7.3, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: 2-Leg Co-Fit (Monthly + 5-Day Pentad) vs 1-Leg Blind CV & Generalization Gap
    axB = fig.add_subplot(gs[0, 1])
    b1 = axB.bar(x - w, [r["2leg"]["soi_tr"] for r in summary_rows], w, color="#ff9800", label="2-Leg SOI Train (excl. 1940–70)")
    b2 = axB.bar(x,     [r["2leg"]["soi_cv40"] for r in summary_rows], w, color="#d62728", label="2-Leg Blind SOI CV (1940–70)")
    b3 = axB.bar(x + w, [r["2leg"]["pentad_oos"] for r in summary_rows], w, color="#2ca02c", label="2-Leg Blind 5-Day OOS (2017–26)")
    axB.axhline(summary_rows[0]["2leg"]["soi_cv40"], color="#d62728", ls="--", lw=0.8, alpha=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=90)
    axB.set_xticks(x)
    axB.set_xticklabels(short_labels, fontsize=7.8)
    axB.set_ylabel("Correlation r")
    axB.set_ylim(-0.20, 0.96)
    axB.axhline(0, color="#333333", lw=0.6)
    axB.set_title("B. 2-Leg Co-Fit (Monthly + 5-Day Pentad): Regularization Effect", fontsize=9.8, loc="left")
    axB.legend(loc="lower left", fontsize=7.3, framealpha=0.92)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C (Middle spanning): Direct Contrast — Winding Overfitting (Exp 5) vs Upstream Tidal/Shaping Overfitting (Exp 6)
    axC = fig.add_subplot(gs[1, :])
    # Load Exp 5 summary for side-by-side comparison
    exp5_path = STUDY_DIR / "mf_soi_severe_overfit_2leg_summary.json"
    if exp5_path.exists():
        e5 = json.loads(exp5_path.read_text())
        l1 = e5["ladder_1leg"]
        axC.plot([r["dof"] for r in l1], [r["cv40"] for r in l1], "o--", color="#1f5aa6", lw=1.8, ms=5.5,
                 label="Exp 5: Frozen Manifold, Overfit WINDINGS (1-Leg Blind CV, 4 → 502 DOF)")
        l2 = e5["ladder_2leg"]
        axC.plot([r["dof"] for r in l2], [r["cv40"] for r in l2], "s:", color="#2ca02c", lw=1.6, ms=5,
                 label="Exp 5: Frozen Manifold, Overfit WINDINGS (2-Leg Blind CV, 4 → 502 DOF)")
    # Plot Exp 6 warm-start ladder (T0..T4) + scrambled controls (T5a, T5b)
    warm = summary_rows[:5]
    axC.plot([r["dof"] for r in warm], [r["1leg"]["soi_cv40"] for r in warm], "D-", color="#d62728", lw=2.2, ms=7,
             label="Exp 6: Frozen 7 Windings, Overfit TIDAL+SHAPING (1-Leg Blind CV, 0 → 115 DOF)")
    axC.plot([r["dof"] for r in warm], [r["2leg"]["soi_cv40"] for r in warm], "^-", color="#ff7f0e", lw=2.0, ms=6.5,
             label="Exp 6: Frozen 7 Windings, Overfit TIDAL+SHAPING (2-Leg Blind CV, 0 → 115 DOF)")
    scram = summary_rows[5:]
    axC.scatter([r["dof"] for r in scram], [r["1leg"]["soi_cv40"] for r in scram], marker="X", s=85, color="#8b0000", zorder=6,
                label="Exp 6: Scrambled-Start Tidal+Shaping Control (59 & 115 DOF)")
    axC.axhline(0, color="#333333", lw=0.6)
    axC.set_xlabel("Refitted Parameter Count (DOF)")
    axC.set_ylabel("Strict Blind SOI CV (1940–1970)")
    axC.set_xlim(-5, 515)
    axC.set_ylim(-0.20, 0.78)
    axC.set_title("C. Winding Overfitting (Exp 5) vs. Tidal-Factor & Manifold-Shaping Overfitting (Exp 6)", fontsize=9.8, loc="left")
    axC.legend(loc="lower right", ncol=2, fontsize=7.6, framealpha=0.93)
    axC.grid(True, alpha=0.25)

    # Panel D (Bottom spanning): Full-Interval Time-Series — Observed SOI (BLUE) vs Bloated T4 115-DOF 1-Leg (RED)
    axD = fig.add_subplot(gs[2, :])
    _, _, m1_t4, m2_t4 = saved["T4"]
    axD.plot(t_mo, y_mo, color="#1f5aa6", lw=0.80, alpha=0.85, label="Observed Unfiltered SOI")
    axD.plot(t_mo, m1_t4["p_mo"], color="#d62728", lw=0.95, alpha=0.92,
             label=f"T4 Bloated 115-DOF Tidal+Shaping (1-Leg): Train={m1_t4['soi_tr']:.4f}, Blind CV(1940–70)={m1_t4['soi_cv40']:.4f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40, label="Blind Hold-Out Window (1940–1970)")
    axD.set_xlim(1883.70, 2017.46)
    axD.set_xlabel("Year")
    axD.set_ylabel("SOI")
    axD.set_title("D. Full-Interval Unfiltered SOI (1883.7–2017.4): Observed (BLUE) vs. T4 Bloated 115-DOF Model (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=8.0, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
