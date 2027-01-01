#!/usr/bin/env python3
"""
Stage 3E: Breakthrough! Removing the 120.4-yr Annual-Alias Artifact (Mt 9.133d) from
Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD (EqDwell_G6_FlipNodal)
+ Coupled Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64) + Homotopy!

Key Discovery:
  365.2422 / 9.13295 = 39.9917 -> Mt(9.133d) aliases to 120.4 yr under annual impulse sampling,
  blowing up R_std by 5x (5.23 vs 1.06) and destroying R(t) (r(R) = 0.037 -> 0.858 once removed!).

Pipeline (100% ZERO 1940-1970 leakage, 100% ZERO MEEUS_NA seed leakage):
  1. Start from climate-blind EqDwell_G6_FlipNodal (sub-annual tides < 60d, excluding 120y-aliased Mt/Mt_nod/2D+Mp)
  2. Scan single scalar tidal phase lag dt_tide in [-7, +7] days via Band-1 (k<=1.5) + CohNeg on ~[1940,1970]
  3. Run Coupled Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 3 -> 6 -> 12 -> 24 -> 48 -> 64)
     on the clean sub-annual Z52 core (Mf, Mf_nod, 2F, Mm, MSm, MSf, T, D, Mp-Om, 2L-Mp, 2L-Mp-Om, 2Mp, 2L+Mp-2D, Mqm, N, 2N)
     with Pareto/L2 anchor to the climate-blind dwell-adjusted dLOD seed + 2-leg SOI+NINO3.4!
  4. Verify on:
     - Unfiltered SOI Full r (1883.7-2017.4), Train r, STRICT BLIND 1940-1970 CV
     - Split-half NegEntropy (CohNeg, CohCC)
     - Blind NINO3.4 CV (1940-1970) and Blind PDO CV (1940-1970)
"""
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from build_dlod_eqdwell_seeds import (
    Z52_SPECS, build_z52_basis, match_lpap_to_z52, frequency_band_continuation
)
from stage3b_coupled_band_continuation import integrate_ar2_vec, build_design
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, integrate_ada_ar2, corr, norm_z

# Clean sub-annual + nodal Z52 core (EXCLUDING 120-yr-aliased Mt=6, Mt_nod=7, 2D+Mp=10, Mt_2n=42!)
# Catalog IDs:
#   1:Mf(2L), 2:Mf_nod, 3:2F, 4:Mm(Mp), 5:MSm(ev), 8:MSf(2D),
#   11:T(L), 12:D(F), 13:Mp-Om, 14:2L-Mp-Om, 15:Mtm,
#   31:Mqm(6.86), 33:2Mp(13.8), 41:Mp+Om, 45:2L-Mp, 49:2L+Mp-2D
CLEAN_SUB_IDS = [1, 2, 3, 4, 5, 8, 11, 12, 13, 14, 15, 31, 33, 41, 45, 49]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g, O_ada_raw = ep["t"], ep["O_Mf_Ada_raw"]
    R_ada_true = integrate_ada_ar2(t_g, O_ada_raw, scale_to_ada=False, lag=3)

    # SOI (1883.66 - 2017.46), strictly excluding 1940-1970
    ti, yi = idxs["SOI"]["t"], idxs["SOI"]["y"]
    mk = (ti >= 1883.66) & (ti <= 2017.46)
    t_soi, y_soi = ti[mk], yi[mk]
    m_cv = (t_soi > 1940.0) & (t_soi < 1970.0)
    m_tr = ~m_cv
    m_h1, m_h2 = m_tr & (t_soi < 1940.0), m_tr & (t_soi >= 1970.0)

    # NINO3.4 (1883.66 - 2017.46), strictly excluding 1940-1970
    tn, yn = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mkn = (tn >= 1883.66) & (tn <= 2017.46)
    t_n34, y_n34 = tn[mkn], yn[mkn]
    m_cv_n = (t_n34 > 1940.0) & (t_n34 < 1970.0)
    m_tr_n = ~m_cv_n

    # PDO (1883.66 - 2017.46), strictly blind!
    tp, yp = idxs["PDO"]["t"], idxs["PDO"]["y"]
    mkp = (tp >= 1883.66) & (tp <= 2017.46)
    t_pdo, y_pdo = tp[mkp], yp[mkp]
    m_cv_p = (t_pdo > 1940.0) & (t_pdo < 1970.0)
    m_tr_p = ~m_cv_p

    idx_s = np.clip(np.searchsorted(t_g, t_soi) - 1, 0, len(t_g) - 2)
    w_s = (t_soi - t_g[idx_s]) / (t_g[idx_s + 1] - t_g[idx_s])
    idx_n = np.clip(np.searchsorted(t_g, t_n34) - 1, 0, len(t_g) - 2)
    w_n = (t_n34 - t_g[idx_n]) / (t_g[idx_n + 1] - t_g[idx_n])

    # Load climate-blind EqDwell_G6_FlipNodal
    p_seed = json.loads((SEED_DIR / "EqDwell_G6_FlipNodal.p").read_text())
    mapping = match_lpap_to_z52(p_seed["lpap"])

    # Step 1: Climate-blind scan of single scalar tidal lag dt_days on SOI+NINO34 ~[1940,1970]
    # using ONLY CohNeg + Band-1 (k<=1.5) (ZERO 1940-70 peeking!)
    print("=== Step 1: Single-Scalar Tidal Lag dt_days Scan (Zero 1940-70 Leakage) ===")
    best_dt, best_score = 0.0, -1e9
    for dt_d in np.linspace(-6.8, 6.8, 69):
        S_s, C_s = build_z52_basis(t_g + dt_d / 365.2422)
        O_eq = np.zeros_like(t_g)
        for (j_z, per, amp, ph) in mapping:
            if Z52_SPECS[j_z][0] in CLEAN_SUB_IDS:
                O_eq += amp * (np.cos(ph) * S_s[:, j_z] + np.sin(ph) * C_s[:, j_z])
        for sgn in (+1.0, -1.0):
            R_eq = integrate_ar2_vec(t_g, sgn * O_eq, 0.8364, 0.323, 0.010, 0.00504, lag=3)
            R_s = (1.0 - w_s) * R_eq[idx_s] + w_s * R_eq[idx_s + 1]
            cc, cn, _, _ = cohneg_fft(R_s, y_soi, m_tr, m_h1, m_h2)
            # Also check 1-winding k<=1.5 Tr r
            Rn_s = (R_s - np.mean(R_s[m_tr])) / (np.std(R_s[m_tr]) + 1e-12)
            # Quick k=0.71 or grid [0.3..1.5]
            best_r1 = 0.0
            for kc in (0.4, 0.6, 0.7, 0.8, 1.0, 1.2):
                X1 = build_design(Rn_s[m_tr], [kc])
                b1 = np.linalg.lstsq(X1, y_soi[m_tr], rcond=None)[0]
                r1 = corr(y_soi[m_tr], X1 @ b1)
                if r1 > best_r1:
                    best_r1 = r1
            sc = cn + 200.0 * max(0.0, cc) + 150.0 * best_r1
            if sc > best_score:
                best_score = sc
                best_dt = (dt_d, sgn, cn, cc, best_r1, corr(R_ada_true, R_eq))

    dt_opt, sgn_opt, cn0, cc0, r10, rR0 = best_dt
    print(f"  Selected dt_days={dt_opt:+.2f} d (sgn={sgn_opt:+.0f}) | CohNeg={cn0:.1f} CC={cc0:+.3f} | 1w_Tr={r10:.4f} | [diag r(R_ada)={rR0:+.4f}]")

    # Evaluate ZERO-TIDE-FIT Band Continuation at dt_opt!
    S_s, C_s = build_z52_basis(t_g + dt_opt / 365.2422)
    O_init = np.zeros_like(t_g)
    for (j_z, per, amp, ph) in mapping:
        if Z52_SPECS[j_z][0] in CLEAN_SUB_IDS:
            O_init += sgn_opt * amp * (np.cos(ph) * S_s[:, j_z] + np.sin(ph) * C_s[:, j_z])
    R_init = integrate_ar2_vec(t_g, O_init, 0.8364, 0.323, 0.010, 0.00504, lag=3)
    R_soi0 = np.interp(t_soi, t_g, R_init)
    ks0, hist0 = frequency_band_continuation(R_soi0, y_soi, m_tr, m_cv)
    print(f"  ZERO-TIDE-FIT (ONLY 1 scalar dt!) Band-Cont 7w: Tr={hist0[-1][2]:.4f}, Blind CV(1940-70)={hist0[-1][3]:+.4f}!")
    for km, _, rt, rc in hist0:
        print(f"    k_max={km:4.1f} -> Tr={rt:.4f}, Blind CV40={rc:+.4f}")

    # Step 2: Coupled Slow-to-Fast Band Continuation + Homotopy on CLEAN_SUB_IDS
    # Parameterize:
    #   - Mode A (Phase-Locked Real Amplitudes + global dt_days, 17 params!)
    #   - Mode B (Full Complex (a_sin, a_cos) on 16 CLEAN_SUB_IDS with strong Pareto anchor to EqDwell, 32 params!)
    z_idx = [j for j, s in enumerate(Z52_SPECS) if s[0] in CLEAN_SUB_IDS]
    n_c = len(z_idx)
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}

    # Build basis at t_g + dt_opt
    S_c = S_s[:, z_idx]
    C_c = C_s[:, z_idx]

    # Mode A: Phase-locked real amplitudes (16 params) + 4 AR(2) params
    B_lock = np.column_stack([
        np.cos(z2ap[j][1]) * S_c[:, k] + np.sin(z2ap[j][1]) * C_c[:, k]
        for k, j in enumerate(z_idx)
    ])
    a_lock0 = np.array([sgn_opt * z2ap[j][0] for j in z_idx], dtype=float)
    a_lock0 /= (np.linalg.norm(a_lock0) + 1e-12)

    # Mode B: Full complex (a_sin, a_cos) initialized at a_lock0
    w_cplx0 = np.r_[
        [sgn_opt * z2ap[j][0] * np.cos(z2ap[j][1]) for j in z_idx],
        [sgn_opt * z2ap[j][0] * np.sin(z2ap[j][1]) for j in z_idx],
    ]
    w_cplx0 /= (np.linalg.norm(w_cplx0) + 1e-12)

    def run_coupled(mode_name, is_complex, lam_anchor, w_n34=0.70, lam_decay=0.80):
        w_cur = w_cplx0.copy() if is_complex else a_lock0.copy()
        w_ref = w_cur.copy()
        int_cur = np.array([0.8364, 0.323, 0.010, 0.00504], dtype=float)
        ks = []
        cutoffs = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 64.0)

        def eval_Rn(wv, iv):
            wn = wv / (np.linalg.norm(wv) + 1e-12)
            if is_complex:
                O_g = S_c @ wn[:n_c] + C_c @ wn[n_c:]
            else:
                O_g = B_lock @ wn
            R_g = integrate_ar2_vec(t_g, O_g, iv[0], iv[1], iv[2], iv[3], lag=3)
            R_s = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
            R_n = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
            mu = float(np.mean(R_s[m_tr]))
            sd = float(np.std(R_s[m_tr])) + 1e-12
            return O_g, R_g, (R_s - mu) / sd, (R_n - mu) / sd

        print(f"\n=== {mode_name} (n_w={len(w_cur)}, lam={lam_anchor}, w_n34={w_n34}) ===")
        t0 = time.time()
        hist = []
        for b_idx, k_max in enumerate(cutoffs):
            _, _, Rn_s, Rn_n = eval_Rn(w_cur, int_cur)
            grid = np.arange(0.05, k_max + 1e-9, 0.05)
            best_sse, best_k = np.inf, None
            for kc in grid:
                if any(abs(kc - ek) < 0.30 for ek in ks):
                    continue
                cand = ks + [float(kc)]
                Xs = build_design(Rn_s[m_tr], cand)
                bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
                rs = Xs @ bs - y_soi[m_tr]
                sse = float(np.dot(rs, rs))
                if w_n34 > 0:
                    Xn = build_design(Rn_n[m_tr_n], cand)
                    bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                    rn = Xn @ bn - y_n34[m_tr_n]
                    sse += (w_n34 ** 2) * float(np.dot(rn, rn))
                if sse < best_sse:
                    best_sse, best_k = sse, float(kc)
            if best_k is not None:
                ks.append(best_k)

            # First refine k alone
            def res_k(k_arr):
                Xs = build_design(Rn_s[m_tr], k_arr)
                bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
                out = [Xs @ bs - y_soi[m_tr]]
                if w_n34 > 0:
                    Xn = build_design(Rn_n[m_tr_n], k_arr)
                    bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                    out.append(w_n34 * (Xn @ bn - y_n34[m_tr_n]))
                return np.concatenate(out)

            sol_k = least_squares(res_k, np.array(ks),
                                  bounds=(np.full(len(ks), 0.05), np.full(len(ks), k_max + 2.0)),
                                  max_nfev=60)
            ks = [float(x) for x in sol_k.x]

            # Joint homotopic trust-region refinement
            lam_eff = lam_anchor * (lam_decay ** b_idx)
            n_w = len(w_cur)
            n_k = len(ks)
            th0 = np.r_[w_cur, int_cur, np.array(ks)]
            lb = np.r_[np.full(n_w, -1.5), np.array([0.70, -0.5, 0.005, 0.001]), np.full(n_k, 0.05)]
            ub = np.r_[np.full(n_w,  1.5), np.array([0.95,  1.2, 0.020, 0.012]), np.full(n_k, k_max + 2.0)]
            th0 = np.clip(th0, lb + 1e-6, ub - 1e-6)

            def res_j(th):
                wv = th[:n_w]
                iv = th[n_w:n_w + 4]
                kv = th[n_w + 4:]
                if iv[3] >= iv[2] - 0.001:
                    iv = iv.copy()
                    iv[3] = iv[2] - 0.001
                _, _, rns, rnn = eval_Rn(wv, iv)
                Xs = build_design(rns[m_tr], kv)
                bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
                out = [Xs @ bs - y_soi[m_tr]]
                if w_n34 > 0:
                    Xn = build_design(rnn[m_tr_n], kv)
                    bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                    out.append(w_n34 * (Xn @ bn - y_n34[m_tr_n]))
                wn = wv / (np.linalg.norm(wv) + 1e-12)
                out.append(np.sqrt(lam_eff * len(y_soi[m_tr])) * (wn - w_ref))
                out.append(np.array([5.0 * (np.linalg.norm(wv) - 1.0)]))
                return np.concatenate(out)

            sol_j = least_squares(res_j, th0, bounds=(lb, ub), max_nfev=45, x_scale="jac")
            th_opt = sol_j.x
            w_cur = th_opt[:n_w] / (np.linalg.norm(th_opt[:n_w]) + 1e-12)
            int_cur = th_opt[n_w:n_w + 4]
            if int_cur[3] >= int_cur[2] - 0.001:
                int_cur[3] = int_cur[2] - 0.001
            ks = sorted([float(x) for x in th_opt[n_w + 4:]])

            O_g, R_g, Rn_s, Rn_n = eval_Rn(w_cur, int_cur)
            Xs_all = build_design(Rn_s, ks)
            bs_tr = np.linalg.lstsq(Xs_all[m_tr], y_soi[m_tr], rcond=None)[0]
            pred_s = Xs_all @ bs_tr
            r_tr, r_cv, r_full = corr(y_soi[m_tr], pred_s[m_tr]), corr(y_soi[m_cv], pred_s[m_cv]), corr(y_soi, pred_s)

            Xn_all = build_design(Rn_n, ks)
            bn_tr = np.linalg.lstsq(Xn_all[m_tr_n], y_n34[m_tr_n], rcond=None)[0]
            r_n34_cv = corr(y_n34[m_cv_n], (Xn_all @ bn_tr)[m_cv_n])

            # Blind PDO CV
            R_p = np.interp(t_pdo, t_g, R_g)
            Rn_p = (R_p - float(np.mean(R_p[m_tr_p]))) / (float(np.std(R_p[m_tr_p])) + 1e-12)
            Xp = build_design(Rn_p, ks)
            bp_tr = np.linalg.lstsq(Xp[m_tr_p], y_pdo[m_tr_p], rcond=None)[0]
            r_pdo_cv = corr(y_pdo[m_cv_p], (Xp @ bp_tr)[m_cv_p])

            cc_s, cn_s, _, _ = cohneg_fft(Rn_s, y_soi, m_tr, m_h1, m_h2)
            r_R_ada = corr(R_ada_true, R_g)
            print(f"  k<={k_max:4.1f} ({len(ks)}w, {time.time()-t0:4.1f}s) | SOI Tr={r_tr:.4f} BlindCV={r_cv:+.4f} Full={r_full:.4f} | N34_CV={r_n34_cv:+.4f} PDO_CV={r_pdo_cv:+.4f} | CN={cn_s:5.1f} CC={cc_s:+.3f} | r(R_ada)={r_R_ada:+.4f}")
            hist.append({
                "k_max": k_max, "n_w": len(ks),
                "soi_tr": round(r_tr, 4), "soi_cv40": round(r_cv, 4), "soi_full": round(r_full, 4),
                "n34_cv40": round(r_n34_cv, 4), "pdo_cv40": round(r_pdo_cv, 4),
                "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
                "r_R_ada": round(r_R_ada, 4), "ks": [round(x, 4) for x in ks],
            })
        return {"mode": mode_name, "history": hist, "final": hist[-1], "O_g": O_g, "R_g": R_g, "ks": ks, "int_cur": int_cur.tolist(), "w_cur": w_cur.tolist()}

    summary = {"dt_opt_days": float(dt_opt), "zero_fit_7w": {"tr": round(hist0[-1][2], 4), "cv40": round(hist0[-1][3], 4)}}
    for mode_name, is_c, lam, wn in [
        ("A1_PhaseLocked16_lam10", False, 0.10, 0.70),
        ("A2_PhaseLocked16_lam02", False, 0.02, 0.70),
        ("B1_Complex16_lam25",     True,  0.25, 0.70),
        ("B2_Complex16_lam10",     True,  0.10, 0.70),
    ]:
        res = run_coupled(mode_name, is_c, lam, wn)
        np.savez(OUT_DIR / f"stage3e_{mode_name}.npz", t_g=t_g, O_g=res["O_g"], R_g=res["R_g"])
        summary[mode_name] = {k: v for k, v in res.items() if k not in ("O_g", "R_g")}

    (OUT_DIR / "stage3e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSaved Stage 3E summary to", OUT_DIR / "stage3e_summary.json")


if __name__ == "__main__":
    main()
