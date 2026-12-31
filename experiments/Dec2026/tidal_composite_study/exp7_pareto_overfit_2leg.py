#!/usr/bin/env python3
"""
Experiment 7: PARETO=TRUE Overfitting Stress-Test on Unfiltered SOI (1940-1970 Hold-Out)
              with 2-Leg High-Resolution 5-Day Pentad SOI Co-Fit
=========================================================================================
Part 1 (Native Compiled Ada lt.exe):
  Runs unmodified native Ada ./lt.exe (REFINE=TRUE, REFINE_MEEUS=TRUE, EXCLUDE=TRUE on
  1940-1970) comparing PARETO=FALSE vs PARETO=TRUE across aggressive damping (lam=1e-3,
  rounds=6, iters=10) on unfiltered monthly SOI (1883.7-2017.4), evaluating strictly blind
  1940-1970 monthly SOI, 2017.5-2026.7 5-day pentad SOI, and 1940-1970 NINO34.

Part 2 (Exact 2-Leg Monthly + 5-Day Pentad PARETO=TRUE Mirror of refine.adb Eval_Leg):
  Uses the exact 1/p low-to-high winding Pareto cascade from src/gem-lte-primitives-refine.adb
  (lines 1045-1115) on the properly monthly-integrated AR(2) manifold mapped to 5-day pentads
  via PCHIP, attempting to severely overfit the 1940-1970 hold-out under:
    A. Winding Overfitting (NM = 7 -> 250, 16 -> 502 DOF): PARETO=FALSE vs PARETO=TRUE (1-Leg & 2-Leg)
    B. Upstream Tidal + Shaping + Free-k Overfitting (59p Full & 115p Bloated + 7 free k):
       PARETO=FALSE vs PARETO=TRUE (1-Leg & 2-Leg)
"""
import json
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, DEC_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices
)
from audit_meeus_polynomial_reduction import eval_components
from exp6_tidal_manifold_overfit_2leg import build_X7, integrate_shaped_ar2
from reopt_pareto_lm_integrator import SIN_SPECS

OUT_JSON = STUDY_DIR / "exp7_pareto_overfit_summary.json"
OUT_PNG = STUDY_DIR / "exp7_pareto_overfit_2leg.png"
ROOT = DEC_DIR.parent.parent


def pareto_eval_leg(R, y, k_sorted, mask=None):
    """
    Exact Python mirror of src/gem-lte-primitives-refine.adb :: Eval_Leg (PARETO=TRUE):
    Superimposed 1/p-weighted low-to-high winding cascade over p = 1..len(k_sorted).
    Returns (cc_pareto_train, model_pareto_full, cc_full_pmax_train, model_full_pmax).
    """
    N = len(R)
    m = np.ones(N, dtype=bool) if mask is None else mask
    M_acc = np.zeros(N, dtype=float)
    cc_acc = 0.0
    scale = 0.0
    # Precompute all sin/cos columns once for speed
    cols = [np.ones(N, dtype=float), R]
    for k in k_sorted:
        ang = 2.0 * np.pi * k * R
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    X_all = np.column_stack(cols)

    p_last_model = None
    cc_last = 0.0
    for p_idx in range(1, len(k_sorted) + 1):
        X_p = X_all[:, :2 + 2 * p_idx]
        XtX = X_p[m].T @ X_p[m] + 1e-8 * np.eye(X_p.shape[1])
        b = np.linalg.solve(XtX, X_p[m].T @ y[m])
        M_tmp = X_p @ b
        c_tmp = corr(M_tmp[m], y[m])
        wp = 1.0 / float(p_idx)
        mu = float(np.mean(M_tmp[m]))
        sd = max(float(np.std(M_tmp[m])), 1e-12)
        M_acc += wp * (M_tmp - mu) / sd
        cc_acc += wp * c_tmp
        scale += wp
        p_last_model = M_tmp
        cc_last = c_tmp

    return cc_acc / scale, M_acc / scale, cc_last, p_last_model


def run_native_ada_pareto_case(tag, pareto_flag, lam, rounds, iters, nm=7, k_extra=None):
    """Run native compiled Ada lt.exe with REFINE=TRUE, REFINE_MEEUS=TRUE, EXCLUDE=TRUE (1940-70)."""
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    work = STUDY_DIR / "pareto_ada_runs" / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    p_json = json.loads((ADA_DIR / "lt.exe.p").read_text())
    # Sort the 7 native windings low-to-high so PARETO=TRUE cascades cleanly from W1 -> W7!
    k7_sorted = sorted(p_json["ltep"][:7])
    if nm > 7 and k_extra is not None:
        p_json["ltep"] = k7_sorted + list(k_extra[:nm - 7])
    else:
        p_json["ltep"] = k7_sorted
    (work / "lt.exe.p").write_text(json.dumps(p_json, indent=2) + "\n")

    shutil.copy(ADA_DIR / "soi_colG.dat", work / "soi_colG.dat")
    shutil.copy(ADA_DIR / "ephem_soi.csv", work / "ephem_soi.csv")
    (work / "lt.exe").symlink_to(ROOT / "experiments/Feb2026/enso_opt")
    dlod_link = work.parent / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "experiments/Feb2026/dlod3.dat")

    resp = (ADA_DIR / "lt.exe.resp").read_text()
    resp = resp.replace("NM                             7", f"NM                             {nm}")
    resp = resp.replace("TRAIN_START                    1883.70", "TRAIN_START                    1940.00")
    resp = resp.replace("TRAIN_END                      2017.46", "TRAIN_END                      1970.00")
    resp = resp.replace("EXCLUDE                        FALSE",   "EXCLUDE                        TRUE")
    (work / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "MEEUS_EPHEM_FILE": "ephem_soi.csv",
        "TEST_ONLY": "TRUE",
        "REFINE": "TRUE",
        "PARETO": "TRUE" if pareto_flag else "FALSE",
        "REFINE_MEEUS": "TRUE",
        "REFINE_MEEUS_LAM": str(lam),
        "REFINE_LAM": str(lam),
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_APPLY": "TRUE",
        "NUMBER_OF_PROCESSORS": "1",
        "TIMEOUT": "60",
    })
    t0 = time.time()
    proc1 = subprocess.run(["./lt.exe"], cwd=work, env=env, capture_output=True, text=True, timeout=120)
    # Second pass: TEST_ONLY=TRUE, REFINE=FALSE to emit clean lte_results.csv from updated lt.exe.p
    env2 = env.copy()
    env2["REFINE"] = "FALSE"
    env2["PARETO"] = "FALSE"
    proc2 = subprocess.run(["./lt.exe"], cwd=work, env=env2, capture_output=True, text=True, timeout=60)
    dt = time.time() - t0

    arr = np.loadtxt(work / "lte_results.csv", delimiter=",")
    t_a, m_a, g_a, f_a = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    mask_span = (t_a >= 1883.70) & (t_a <= 2017.46)
    t_s, m_s, g_s, f_s = t_a[mask_span], m_a[mask_span], g_a[mask_span], f_a[mask_span]
    cv = (t_s > 1940.0) & (t_s < 1970.0)
    tr = ~cv
    # Also compute PARETO cascade average on the resulting manifold
    p_up = json.loads((work / "lt.exe.p").read_text())
    k_up = sorted(p_up["ltep"][:nm])
    f_lag = np.zeros_like(f_a)
    f_lag[3:] = f_a[:-3]
    f_lag[:3] = f_a[0]
    f_lag_s = f_lag[mask_span]
    p_tr_cc, m_par, _, _ = pareto_eval_leg(f_lag_s, g_s, k_up, mask=tr)
    p_cv_cc = corr(m_par[cv], g_s[cv])

    return {
        "tag": tag,
        "pareto": pareto_flag,
        "nm": nm,
        "lam": lam,
        "tr_r": round(corr(m_s[tr], g_s[tr]), 4),
        "cv40_r": round(corr(m_s[cv], g_s[cv]), 4),
        "gap": round(corr(m_s[tr], g_s[tr]) - corr(m_s[cv], g_s[cv]), 4),
        "pareto_tr_cc": round(p_tr_cc, 4),
        "pareto_cv40_cc": round(p_cv_cc, 4),
        "elapsed_s": round(dt, 1),
        "rc": (proc1.returncode, proc2.returncode),
        "t": t_s, "g": g_s, "m": m_s, "f": f_s,
    }


def main():
    # Clean up temporary dry-run dirs if present
    for tmp_name in ("pareto_test_tmp", "pareto_test_tmp2"):
        p_tmp = STUDY_DIR / tmp_name
        if p_tmp.exists():
            shutil.rmtree(p_tmp)

    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_grid, dist, dec = ep["t"], ep["dist"], ep["dec"]
    c_ada = np.array(ep["p_ada"]["meeus_c"], dtype=float)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k7 = sorted([float(r[0]) for r in ada_w["k_amp_phase"]])

    # Monthly SOI target (1883.70 - 2017.46)
    a_fwd = np.loadtxt(ADA_DIR / "extrap_1877_2026/run_fwd/lte_results.csv", delimiter=",")
    tf, gf = a_fwd[:, 0], a_fwd[:, 2]
    m_span = (tf >= 1883.70) & (tf <= 2017.46)
    t_mo, y_mo = tf[m_span], gf[m_span]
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

    # NINO34 blind CV
    ti_ni, yi_ni = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mv_ni = (ti_ni >= 1883.66) & (ti_ni <= 2024.0)
    ti_ni, yi_ni = ti_ni[mv_ni], yi_ni[mv_ni]
    cv_ni = (ti_ni > 1940.0) & (ti_ni < 1970.0)
    tr_ni = ~cv_ni

    # =========================================================================
    # PART 1: NATIVE COMPILED ADA lt.exe (REFINE=TRUE, REFINE_MEEUS=TRUE)
    #         PARETO=FALSE vs PARETO=TRUE on 1940-1970 EXCLUDE=TRUE
    # =========================================================================
    print("=== PART 1: NATIVE COMPILED ADA lt.exe (EXCLUDE=TRUE 1940-1970, REFINE_MEEUS=TRUE) ===")
    extra_k_ada = [1.25, 3.10, 7.50, 14.20]
    ada_cases = [
        ("ada_nm7_pareto_off",   False, 1e-3, 6, 8,  7, None),
        ("ada_nm7_pareto_on",    True,  1e-3, 6, 8,  7, None),
        ("ada_nm7_pareto_aggr",  True,  1e-5, 8, 10, 7, None),
        ("ada_nm11_pareto_off",  False, 1e-3, 6, 8, 11, extra_k_ada),
        ("ada_nm11_pareto_on",   True,  1e-3, 6, 8, 11, extra_k_ada),
    ]
    ada_results = []
    print(f"{'Native Ada Case':24s} | {'PAR':>3s} {'NM':>2s} {'lam':>6s} | {'Tr r':>6s} {'CV40':>6s} {'Gap':>6s} | {'ParTr':>6s} {'ParCV':>6s} | {'s':>4s}")
    print("-" * 88)
    for tag, pf, lam, rnds, itrs, nm, ke in ada_cases:
        r = run_native_ada_pareto_case(tag, pf, lam, rnds, itrs, nm, ke)
        ada_results.append({k: v for k, v in r.items() if k not in ("t", "g", "m", "f")})
        print(f"{tag:24s} | {'ON' if pf else 'OFF':>3s} {nm:2d} {lam:6.0e} | {r['tr_r']:6.4f} {r['cv40_r']:6.4f} {r['gap']:+6.3f} | "
              f"{r['pareto_tr_cc']:6.4f} {r['pareto_cv40_cc']:6.4f} | {r['elapsed_s']:4.1f}")
        if tag == "ada_nm7_pareto_on":
            ada_best_plot = r

    # =========================================================================
    # PART 2: 2-LEG (MONTHLY + 5-DAY PENTAD) PARETO=TRUE OVERFITTING TESTS
    #   2A. Winding Ladder (NM = 7 -> 250, 16 -> 502 DOF) on Frozen R_SOI:
    #       Standard OLS (PARETO=FALSE) vs 1/p Pareto Cascade (PARETO=TRUE)
    # =========================================================================
    shaping0 = np.array([0.323359050043178, 0.836440857572337, 0.0894916059132909,
                         0.01, 0.00503626462053446, 2.78123755554501])
    shaping_scales = np.array([0.08, 0.008, 0.008, 0.0025, 0.0025, 0.25])
    comp = eval_components(t_grid, dist, dec, c_ada)
    O_ada = comp["O"]
    R_ada = integrate_shaped_ar2(t_grid, O_ada, shaping0)
    R_mo = R_ada[soi_idx]
    R_5d = np.interp(t5, t_grid, R_ada)

    rng = np.random.default_rng(7)
    extra_k_pool = [float(k) for k in np.linspace(0.35, 160.0, 260)
                    if all(abs(k - ka) > 0.05 for ka in ada_k7)]
    rng.shuffle(extra_k_pool)

    print("\n=== PART 2A: 2-LEG WINDING OVERFITTING (NM=7..250): PARETO=FALSE vs PARETO=TRUE ===")
    print(f"{'NM':>4s} {'DOF':>4s} | {'2L Off Tr':>9s} {'2L Off CV':>9s} {'5dOOS':>6s} | {'2L PAR Tr':>9s} {'2L PAR CV':>9s} {'5dOOS':>6s} | {'1L PAR CV':>9s}")
    print("-" * 88)
    nm_list = [7, 15, 30, 60, 100, 150, 200, 250]
    w_rows = []
    for nm in nm_list:
        # Keep the 7 native Ada windings first (sorted low-to-high), then append extra k sorted low-to-high
        k_use = ada_k7 + sorted(extra_k_pool[:nm - 7])
        dof = 2 + 2 * nm
        # Build design matrices once
        cols_mo = [np.ones_like(R_mo), R_mo]
        cols_5d = [np.ones_like(R_5d), R_5d]
        for k in k_use:
            cols_mo.extend([np.sin(2 * np.pi * k * R_mo), np.cos(2 * np.pi * k * R_mo)])
            cols_5d.extend([np.sin(2 * np.pi * k * R_5d), np.cos(2 * np.pi * k * R_5d)])
        X_mo_all = np.column_stack(cols_mo)
        X_5d_all = np.column_stack(cols_5d)

        # Standard 2-leg OLS (PARETO=FALSE)
        X2_tr = np.vstack([X_mo_all[tr_mo], w5 * X_5d_all[m5_tr]])
        y2_tr = np.concatenate([y_mo[tr_mo], w5 * y5_cal[m5_tr]])
        b_off = np.linalg.solve(X2_tr.T @ X2_tr + 1e-8 * np.eye(X2_tr.shape[1]), X2_tr.T @ y2_tr)
        p_mo_off = X_mo_all @ b_off
        p_5d_off = X_5d_all @ b_off

        # Exact 1/p Pareto Cascade (PARETO=TRUE) over sub-models p = 1..nm (stride 1 up to 15, then dense log-spaced + endpoint)
        p_steps = list(range(1, min(nm, 15) + 1))
        if nm > 15:
            p_steps += sorted(set(list(np.linspace(20, nm, 12, dtype=int)) + [nm]))

        def run_pareto_cascade(use_2leg):
            M_mo_acc = np.zeros_like(R_mo)
            M_5d_acc = np.zeros_like(R_5d)
            sc = 0.0
            for p_idx in p_steps:
                nc = 2 + 2 * p_idx
                Xm = X_mo_all[:, :nc]
                X5 = X_5d_all[:, :nc]
                if use_2leg:
                    Xt = np.vstack([Xm[tr_mo], w5 * X5[m5_tr]])
                    yt = y2_tr
                else:
                    Xt = Xm[tr_mo]
                    yt = y_mo[tr_mo]
                bp = np.linalg.solve(Xt.T @ Xt + 1e-8 * np.eye(nc), Xt.T @ yt)
                pm = Xm @ bp
                p5 = X5 @ bp
                mu = float(np.mean(pm[tr_mo]))
                sd = max(float(np.std(pm[tr_mo])), 1e-12)
                wp = 1.0 / float(p_idx)
                M_mo_acc += wp * (pm - mu) / sd
                M_5d_acc += wp * (p5 - mu) / sd
                sc += wp
            return M_mo_acc / sc, M_5d_acc / sc

        pm_par2, p5_par2 = run_pareto_cascade(True)
        pm_par1, _ = run_pareto_cascade(False)

        row = {
            "nm": nm, "dof": dof,
            "off_2l_tr": round(corr(y_mo[tr_mo], p_mo_off[tr_mo]), 4),
            "off_2l_cv": round(corr(y_mo[cv_mo], p_mo_off[cv_mo]), 4),
            "off_2l_5oos": round(corr(y5_cal[m5_oos], p_5d_off[m5_oos]), 4),
            "par_2l_tr": round(corr(y_mo[tr_mo], pm_par2[tr_mo]), 4),
            "par_2l_cv": round(corr(y_mo[cv_mo], pm_par2[cv_mo]), 4),
            "par_2l_5oos": round(corr(y5_cal[m5_oos], p5_par2[m5_oos]), 4),
            "par_1l_cv": round(corr(y_mo[cv_mo], pm_par1[cv_mo]), 4),
        }
        w_rows.append(row)
        print(f"{nm:4d} {dof:4d} | {row['off_2l_tr']:9.4f} {row['off_2l_cv']:9.4f} {row['off_2l_5oos']:6.4f} | "
              f"{row['par_2l_tr']:9.4f} {row['par_2l_cv']:9.4f} {row['par_2l_5oos']:6.4f} | {row['par_1l_cv']:9.4f}")

    # =========================================================================
    # PART 2B: 2-LEG UPSTREAM NONLINEAR (59p FULL + 115p BLOATED + FREE k7)
    #          UNDER PARETO=TRUE vs PARETO=FALSE (L-BFGS-B + MICRO-STEP)
    # =========================================================================
    step = 1.0 / 12.0
    pi2 = 2.0 * np.pi
    e10 = 0.2551627586257417
    Km, K0, Kp = comp["K"]
    dm, d0, dp = np.interp(t_grid - step, t_grid, dec), dec, np.interp(t_grid + step, t_grid, dec)
    sin_basis = {sn: (np.cos(pi2 * fr * t_grid), np.sin(pi2 * fr * t_grid))
                 for sn, ch, fr, ia, ip in SIN_SPECS}
    extra_freqs = np.concatenate([np.linspace(0.08, 0.92, 10), np.linspace(1.15, 6.50, 10), np.linspace(10.5, 29.5, 8)])
    extra_basis = [(np.cos(pi2 * fr * t_grid), np.sin(pi2 * fr * t_grid)) for fr in extra_freqs]

    def ap_to_cs(amp, ph):
        return amp * np.cos(ph), -amp * np.sin(ph)

    def make_upstream_builder(n_extra=0):
        p_ep0 = list(c_ada[10:21])
        p_sin0 = []
        for sn, ch, fr, ia, ip in SIN_SPECS:
            p_sin0.extend(ap_to_cs(c_ada[ia], c_ada[ip]))
        p_poly0 = list(c_ada[0:10])
        p_ext0 = [0.0] * (2 * n_extra)
        p0 = np.array(list(shaping0) + list(ada_k7) + p_ep0 + p_sin0 + p_poly0 + p_ext0, dtype=float)
        sc = np.concatenate([
            shaping_scales,
            np.array(ada_k7) * 0.02,
            np.maximum(np.abs(p_ep0) * 0.04, 0.02),
            np.maximum(np.abs(p_sin0) * 0.08, 0.05),
            np.maximum(np.abs(p_poly0) * 0.05, 1e-4),
            np.full(2 * n_extra, 0.45) if n_extra > 0 else np.array([]),
        ])

        def to_Rk(p):
            sh = p[:6]
            k7 = np.sort(np.abs(p[6:13]))
            b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25 = p[13:24]
            M = Km * b15 + K0 * b16 + Kp * b17
            Lm = (np.abs(np.sin(dm)) - e10) * b21 + np.cos(dm + b23) * b22 + np.cos(2.0 * dm + b25) * b24
            L0 = (np.abs(np.sin(d0)) - e10) * b21 + np.cos(d0 + b23) * b22 + np.cos(2.0 * d0 + b25) * b24
            Lp = (np.abs(np.sin(dp)) - e10) * b21 + np.cos(dp + b23) * b22 + np.cos(2.0 * dp + b25) * b24
            N = b18 * Lm + b19 * L0 + b20 * Lp
            O_ext = np.zeros_like(M)
            off = 24
            for sn, ch, fr, ia, ip in SIN_SPECS:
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
            return integrate_shaped_ar2(t_grid, O, sh), k7

        return to_Rk, p0, sc

    def eval_2leg_obj(R_vec, k7, use_pareto=True):
        if not np.all(np.isfinite(R_vec)):
            return -1.0
        Rm = R_vec[soi_idx]
        if np.std(Rm) < 1e-6:
            return -1.0
        R5_tr = np.interp(t5[m5_tr], t_grid, R_vec)
        if not use_pareto:
            Xm = build_X7(Rm[tr_mo], k7)
            X5 = build_X7(R5_tr, k7)
            X2 = np.vstack([Xm, w5 * X5])
            y2 = np.concatenate([y_mo[tr_mo], w5 * y5_cal[m5_tr]])
            b = np.linalg.lstsq(X2, y2, rcond=None)[0]
            return corr(X2 @ b, y2)
        else:
            # 2-leg PARETO=TRUE: mean of Leg 1 Pareto CC (monthly excl 1940-70) and Leg 2 Pareto CC (5-day 1991-2017)
            c1, _, _, _ = pareto_eval_leg(Rm, y_mo, k7, mask=tr_mo)
            c2, _, _, _ = pareto_eval_leg(R5_tr, y5_cal[m5_tr], k7, mask=None)
            return 0.5 * (c1 + c2)

    print("\n=== PART 2B: 2-LEG UPSTREAM NONLINEAR OVERFIT (66p FULL & 122p BLOATED + FREE k7) ===")
    print(f"{'2-Leg Upstream Regime':40s} | {'DOF':>3s} {'PAR':>3s} | {'Tr r':>6s} {'CV40':>6s} {'Gap':>6s} | {'ParCV':>6s} {'5dOOS':>6s} {'NiCV':>6s} | {'s':>4s}")
    print("-" * 106)

    up_rows = []
    for label, n_ext, use_par in [
        ("U1. Full 53p+Shape+k7 (PARETO=OFF)",     0, False),
        ("U2. Full 53p+Shape+k7 (PARETO=ON)",      0, True),
        ("U3. Bloated +28 Sins+k7 (PARETO=OFF)",  28, False),
        ("U4. Bloated +28 Sins+k7 (PARETO=ON)",   28, True),
    ]:
        t0 = time.time()
        to_Rk, p0, sc = make_upstream_builder(n_ext)
        res = minimize(
            lambda u: -eval_2leg_obj(*to_Rk(p0 + u * sc), use_pareto=use_par),
            np.zeros_like(p0),
            method="L-BFGS-B",
            options={"maxiter": 25, "maxfun": max(350, 6 * len(p0)), "eps": 1e-4, "ftol": 1e-9},
        )
        R_opt, k_opt = to_Rk(p0 + res.x * sc)
        # Evaluate 2-leg standard 7-winding OLS & PARETO cascade strictly blind on 1940-70, 5d OOS, NINO34
        Rm_o = R_opt[soi_idx]
        R5_o = np.interp(t5, t_grid, R_opt)
        Xm = build_X7(Rm_o, k_opt)
        X5 = build_X7(R5_o, k_opt)
        X2 = np.vstack([Xm[tr_mo], w5 * X5[m5_tr]])
        y2 = np.concatenate([y_mo[tr_mo], w5 * y5_cal[m5_tr]])
        b2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
        pm_o = Xm @ b2
        p5_o = X5 @ b2
        _, m_par, _, _ = pareto_eval_leg(Rm_o, y_mo, k_opt, mask=tr_mo)
        # Blind NINO34 CV
        R_ni = np.interp(ti_ni, t_grid, R_opt)
        X_ni = build_X7(R_ni, k_opt)
        b_ni = np.linalg.lstsq(X_ni[tr_ni], yi_ni[tr_ni], rcond=None)[0]
        dt = time.time() - t0
        row = {
            "name": label, "dof": len(p0), "pareto": use_par,
            "tr_r": round(corr(y_mo[tr_mo], pm_o[tr_mo]), 4),
            "cv40_r": round(corr(y_mo[cv_mo], pm_o[cv_mo]), 4),
            "gap": round(corr(y_mo[tr_mo], pm_o[tr_mo]) - corr(y_mo[cv_mo], pm_o[cv_mo]), 4),
            "pareto_cv40": round(corr(y_mo[cv_mo], m_par[cv_mo]), 4),
            "pentad_oos": round(corr(y5_cal[m5_oos], p5_o[m5_oos]), 4),
            "nino34_cv40": round(corr(yi_ni[cv_ni], (X_ni @ b_ni)[cv_ni]), 4),
            "rms_dR": round(float(np.sqrt(np.mean((Rm_o - R_mo) ** 2))), 4),
            "elapsed_s": round(dt, 1),
        }
        up_rows.append(row)
        print(f"{label:40s} | {row['dof']:3d} {'ON' if use_par else 'OFF':>3s} | "
              f"{row['tr_r']:6.4f} {row['cv40_r']:6.4f} {row['gap']:+6.3f} | "
              f"{row['pareto_cv40']:6.4f} {row['pentad_oos']:6.4f} {row['nino34_cv40']:6.4f} | {dt:4.1f}")
        if label.startswith("U4."):
            u4_plot = (pm_o, m_par, row)

    OUT_JSON.write_text(json.dumps({
        "native_ada_pareto": ada_results,
        "winding_2leg_pareto_ladder": w_rows,
        "upstream_2leg_pareto": up_rows,
    }, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.12], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "PARETO=TRUE Overfitting Stress-Test on Unfiltered SOI (1940–1970 Blind Hold-Out + 2-Leg 5-Day SOI Co-Fit)",
        fontsize=12.8, fontweight="bold"
    )

    # Panel A: Native Ada lt.exe (REFINE_MEEUS=TRUE) PARETO=OFF vs PARETO=ON
    axA = fig.add_subplot(gs[0, 0])
    xA = np.arange(len(ada_results))
    w = 0.26
    b1 = axA.bar(xA - w, [r["tr_r"] for r in ada_results], w, color="#ff9800", label="SOI Train (excl. 1940–70)")
    b2 = axA.bar(xA,     [r["cv40_r"] for r in ada_results], w, color="#d62728", label="Blind SOI CV (1940–70)")
    b3 = axA.bar(xA + w, [r["pareto_cv40_cc"] for r in ada_results], w, color="#1f5aa6", label="Pareto-Cascade Blind CV")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.012, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.8, rotation=90)
    axA.set_xticks(xA)
    axA.set_xticklabels(["NM=7\nPAR=OFF", "NM=7\nPAR=ON", "NM=7\nPAR=ON\n(1e-5)", "NM=11\nPAR=OFF", "NM=11\nPAR=ON"], fontsize=8.0)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(0.0, 0.96)
    axA.set_title("A. Native Compiled Ada lt.exe (REFINE_MEEUS=TRUE, EXCLUDE 1940–70)", fontsize=9.7, loc="left")
    axA.legend(loc="lower right", fontsize=7.5, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: 2-Leg Winding Overfitting (16 -> 502 DOF): PARETO=FALSE vs PARETO=TRUE!
    axB = fig.add_subplot(gs[0, 1])
    dofs = [r["dof"] for r in w_rows]
    axB.plot(dofs, [r["off_2l_tr"] for r in w_rows], "o--", color="#ff9800", lw=1.6, ms=5, label="2-Leg PARETO=OFF Train")
    axB.plot(dofs, [r["off_2l_cv"] for r in w_rows], "o-",  color="#1f5aa6", lw=2.0, ms=5.5, label="2-Leg PARETO=OFF Blind CV (1940–70)")
    axB.plot(dofs, [r["par_2l_cv"] for r in w_rows], "D-",  color="#d62728", lw=2.4, ms=6.5, label="2-Leg PARETO=ON Blind CV (1940–70)")
    axB.plot(dofs, [r["par_1l_cv"] for r in w_rows], "^:",  color="#2ca02c", lw=1.6, ms=5, label="1-Leg PARETO=ON Blind CV (1940–70)")
    axB.set_xlabel("Winding Parameter Count (DOF = 2 + 2·NM)")
    axB.set_ylabel("Correlation r")
    axB.set_ylim(0.20, 0.96)
    axB.set_title("B. 2-Leg Winding Overfitting (NM = 7 → 250): PARETO=TRUE Anti-Overfit Lock", fontsize=9.7, loc="left")
    axB.legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: 2-Leg Upstream Nonlinear Overfitting (66p Full & 122p Bloated + Free k7)
    axC = fig.add_subplot(gs[1, :])
    xC = np.arange(len(up_rows))
    wC = 0.18
    for off_i, (key, col, lbl) in enumerate([
        ("tr_r",        "#ff9800", "2-Leg SOI Train (excl. 1940–70)"),
        ("cv40_r",      "#d62728", "2-Leg Blind SOI CV (1940–70)"),
        ("pareto_cv40", "#9467bd", "Pareto-Cascade Blind SOI CV"),
        ("nino34_cv40", "#1f5aa6", "Blind NINO34 CV (1940–70)"),
        ("pentad_oos",  "#2ca02c", "Blind 5-Day Pentad OOS (2017–26)"),
    ]):
        bars = axC.bar(xC + (off_i - 2) * wC, [r[key] for r in up_rows], wC, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axC.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.012, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.0)
    axC.set_xticks(xC)
    axC.set_xticklabels([r["name"] for r in up_rows], fontsize=8.4)
    axC.set_ylabel("Correlation r")
    axC.set_ylim(0.0, 0.92)
    axC.set_title("C. 2-Leg Upstream Tidal + Shaping + Free-k7 Overfitting: PARETO=OFF vs. PARETO=ON (66 & 122 DOF)", fontsize=9.8, loc="left")
    axC.legend(loc="upper right", ncol=5, fontsize=7.6, framealpha=0.92)
    axC.grid(True, axis="y", alpha=0.25)

    # Panel D: Full-Interval Time-Series — Observed SOI (BLUE) vs Native Ada PARETO=TRUE (RED)
    axD = fig.add_subplot(gs[2, :])
    axD.plot(ada_best_plot["t"], ada_best_plot["g"], color="#1f5aa6", lw=0.80, alpha=0.85, label="Observed Unfiltered SOI")
    axD.plot(ada_best_plot["t"], ada_best_plot["m"], color="#d62728", lw=0.95, alpha=0.92,
             label=f"Native Ada lt.exe (PARETO=TRUE, REFINE_MEEUS=TRUE): Train={ada_best_plot['tr_r']:.4f}, Blind CV(1940–70)={ada_best_plot['cv40_r']:.4f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40, label="Blind Hold-Out Window (1940–1970)")
    axD.set_xlim(1883.70, 2017.46)
    axD.set_xlabel("Year")
    axD.set_ylabel("SOI")
    axD.set_title("D. Full-Interval Unfiltered SOI (1883.7–2017.4): Observed (BLUE) vs. Native Ada PARETO=TRUE Model (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=7.9, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
