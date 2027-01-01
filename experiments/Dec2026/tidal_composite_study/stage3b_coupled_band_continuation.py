#!/usr/bin/env python3
"""
Stage 3B: Coupled Slow-to-Fast Frequency-Band Continuation + Z52 Tidal Homotopy
Starting 100% from Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD (EqDwell_G6_FlipNodal).

Key Physics & Optimization Design:
  - Starts from 100% climate-blind EqDwell_G6_FlipNodal (r vs O_Ada = -0.771, Maj/Min = 0.756)
  - Strictly excludes 1940-1970 (m_cv) from ALL fitting (SOI and NINO3.4)
  - Opens frequency bands slowly: k_max = 1.5 -> 3.0 -> 6.0 -> 12.0 -> 24.0 -> 48.0 -> 64.0
    (completely avoids high-winding traps!)
  - At each band:
      1. Global 0.05-grid scan for next winding k_j in [0.05, k_max] (min gap 0.30)
      2. Joint trust-region Gauss-Newton (trf) refinement of:
         [22 core Z52 tidal (a_sin, a_cos), AR(2) integrator (t_phi, b0, m_a, m_p), active windings k_1..k_j]
         with Pareto/Tikhonov anchor to the climate-blind EqDwell_G6_FlipNodal seed
         AND 2-leg SOI + NINO3.4 co-fit (both strictly excluding 1940-1970) so the shared
         tidal manifold R(t) cannot memorize single-index noise!
  - Tracks split-half NegEntropy (CohNeg) on training halves (1884-1940 vs 1970-2017)
    at every band to confirm true narrow-well lock!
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
    Z52_SPECS, build_z52_basis, match_lpap_to_z52
)
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, corr

# 18 core physical tidal constituents (Catalog IDs):
# Fortnightly: Mf(1), Mf_nod(2), 2F(3), MSf(8), 2Mp(33)
# Monthly:     Mm(4), MSm(5), T(11), D(12), Mp-Om(13), 2L-Mp-Om(14)
# Higher:      Mt(6), Mt_nod(7), 2D+Mp(10), Mtm(15)
# Long/Nodal:  Ssa(9), N_18.6y(22), 2N_9.3y(23)
CORE_CAT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 22, 23, 33]


def integrate_ar2_vec(t_grid, O_raw, t_phi, b0, m_a, m_p, p_pow=598.45, lag=3):
    O_std = float(np.std(O_raw)) + 1e-12
    Tf = ((O_raw - float(np.mean(O_raw))) / O_std) * 16.061
    I_gate = 0.0894916059132909 * (np.abs(np.sin(np.pi * (t_grid - t_phi))) ** p_pow)
    Q = (Tf + b0) * I_gate - 3.539264930123306e-5

    N = len(t_grid)
    R = np.zeros(N, dtype=float)
    i0 = 4
    R[i0] = 2.78123755554501
    c1 = 1.0 - m_a
    for i in range(i0 + 1, N):
        r2 = R[i - 2] if (i - 2 >= i0) else 0.0
        R[i] = c1 * R[i - 1] + m_p * r2 + Q[i]
    if lag > 0:
        R_lag = np.empty_like(R)
        R_lag[lag:] = R[:-lag]
        R_lag[:lag] = R[0]
        return R_lag
    return R


def build_design(Rn, ks):
    cols = [np.ones_like(Rn), Rn]
    for kv in ks:
        a = 2.0 * np.pi * kv * Rn
        cols.append(np.sin(a))
        cols.append(np.cos(a))
    return np.column_stack(cols)


def run_coupled_continuation(seed_name: str, lam_anchor: float, w_n34: float,
                             cutoffs=(1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 64.0)):
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]
    S_g, C_g = build_z52_basis(t_g)
    O_ada_ref = ep["O_Mf_Ada"]

    # SOI (1883.66 - 2017.46), strictly excluding 1940-1970
    ti, yi = idxs["SOI"]["t"], idxs["SOI"]["y"]
    mk = (ti >= 1883.66) & (ti <= 2017.46)
    t_soi, y_soi = ti[mk], yi[mk]
    m_cv = (t_soi > 1940.0) & (t_soi < 1970.0)
    m_tr = ~m_cv
    m_h1 = m_tr & (t_soi < 1940.0)
    m_h2 = m_tr & (t_soi >= 1970.0)

    # NINO3.4 (1883.66 - 2017.46), strictly excluding 1940-1970
    tn, yn = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mkn = (tn >= 1883.66) & (tn <= 2017.46)
    t_n34, y_n34 = tn[mkn], yn[mkn]
    m_cv_n = (t_n34 > 1940.0) & (t_n34 < 1970.0)
    m_tr_n = ~m_cv_n

    # Precompute interpolation weights
    idx_s = np.clip(np.searchsorted(t_g, t_soi) - 1, 0, len(t_g) - 2)
    w_s = (t_soi - t_g[idx_s]) / (t_g[idx_s + 1] - t_g[idx_s])
    idx_n = np.clip(np.searchsorted(t_g, t_n34) - 1, 0, len(t_g) - 2)
    w_n = (t_n34 - t_g[idx_n]) / (t_g[idx_n + 1] - t_g[idx_n])

    # Load climate-blind seed
    p_seed = json.loads((SEED_DIR / f"{seed_name}.p").read_text())
    mapping = match_lpap_to_z52(p_seed["lpap"])
    z_idx_core = [j for j, s in enumerate(Z52_SPECS) if s[0] in CORE_CAT_IDS]
    n_c = len(z_idx_core)
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}

    a_sin0 = np.array([z2ap[j][0] * np.cos(z2ap[j][1]) for j in z_idx_core], dtype=float)
    a_cos0 = np.array([z2ap[j][0] * np.sin(z2ap[j][1]) for j in z_idx_core], dtype=float)
    # Negate overall sign so b0 > 0 has the same physical polarity as equatorial dwell peak
    w0 = -np.r_[a_sin0, a_cos0]
    w0 = w0 / (np.linalg.norm(w0) + 1e-12)

    S_c = S_g[:, z_idx_core]
    C_c = C_g[:, z_idx_core]

    # Integrator parameters: [t_phi, b0, m_a, m_p]
    int_cur = np.array([0.8364, 0.323, 0.010, 0.00504], dtype=float)
    w_cur = w0.copy()
    ks = []

    def compute_Rn(w_vec, int_vec):
        wn = w_vec / (np.linalg.norm(w_vec) + 1e-12)
        O_g = S_c @ wn[:n_c] + C_c @ wn[n_c:]
        R_g = integrate_ar2_vec(t_g, O_g, int_vec[0], int_vec[1], int_vec[2], int_vec[3], lag=3)
        R_soi = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
        R_n34 = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
        mu = float(np.mean(R_soi[m_tr]))
        sd = float(np.std(R_soi[m_tr])) + 1e-12
        return O_g, R_g, (R_soi - mu) / sd, (R_n34 - mu) / sd

    print(f"\n=== Coupled Frequency-Band Continuation: {seed_name} (lam={lam_anchor}, w_n34={w_n34}) ===")
    t_start = time.time()
    history = []

    for b_idx, k_max in enumerate(cutoffs):
        # 1. Global 0.05-grid scan for next winding k_new on current manifold
        _, _, Rn_s, Rn_n = compute_Rn(w_cur, int_cur)
        grid = np.arange(0.05, k_max + 1e-9, 0.05)
        best_sse = np.inf
        best_k = None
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
                best_sse = sse
                best_k = float(kc)
        if best_k is not None:
            ks.append(best_k)

        # 2. First refine windings alone with manifold fixed (fast lock!)
        def res_k_only(k_arr):
            Xs = build_design(Rn_s[m_tr], k_arr)
            bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
            out = [Xs @ bs - y_soi[m_tr]]
            if w_n34 > 0:
                Xn = build_design(Rn_n[m_tr_n], k_arr)
                bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                out.append(w_n34 * (Xn @ bn - y_n34[m_tr_n]))
            return np.concatenate(out)

        sol_k = least_squares(
            res_k_only, np.array(ks),
            bounds=(np.full(len(ks), 0.05), np.full(len(ks), k_max + 2.0)),
            max_nfev=60
        )
        ks = [float(x) for x in sol_k.x]

        # 3. Joint Trust-Region Homotopic Refinement: [w(2*n_c), int(4), ks(len(ks))]
        #    with Pareto/L2 anchor to climate-blind EqDwell seed!
        #    Notice: we decay lam_anchor slightly as bands open (homotopic continuation!)
        lam_eff = lam_anchor * (0.75 ** b_idx)
        n_w = 2 * n_c
        n_k = len(ks)
        theta0 = np.r_[w_cur, int_cur, np.array(ks)]
        lb = np.r_[
            np.full(n_w, -1.5),
            np.array([0.55, -1.5, 0.003, -0.005]),
            np.full(n_k, 0.05)
        ]
        ub = np.r_[
            np.full(n_w, 1.5),
            np.array([0.99, 2.5, 0.035, 0.020]),
            np.full(n_k, k_max + 2.0)
        ]
        # Keep initial inside bounds
        theta0 = np.clip(theta0, lb + 1e-6, ub - 1e-6)

        def res_joint(th):
            wv = th[:n_w]
            iv = th[n_w:n_w + 4]
            kv = th[n_w + 4:]
            # Stability guard for AR(2): require m_p < m_a - 0.001
            if iv[3] >= iv[2] - 0.001:
                iv = iv.copy()
                iv[3] = iv[2] - 0.001
            _, _, rns, rnn = compute_Rn(wv, iv)
            Xs = build_design(rns[m_tr], kv)
            bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
            out = [Xs @ bs - y_soi[m_tr]]
            if w_n34 > 0:
                Xn = build_design(rnn[m_tr_n], kv)
                bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                out.append(w_n34 * (Xn @ bn - y_n34[m_tr_n]))
            # Pareto/Tikhonov anchor to climate-blind dwell seed + unit-norm soft constraint
            wn = wv / (np.linalg.norm(wv) + 1e-12)
            out.append(np.sqrt(lam_eff * len(y_soi[m_tr])) * (wn - w0))
            out.append(np.array([5.0 * (np.linalg.norm(wv) - 1.0)]))
            return np.concatenate(out)

        sol_j = least_squares(res_joint, theta0, bounds=(lb, ub), max_nfev=35, x_scale="jac")
        th_opt = sol_j.x
        w_cur = th_opt[:n_w] / (np.linalg.norm(th_opt[:n_w]) + 1e-12)
        int_cur = th_opt[n_w:n_w + 4]
        if int_cur[3] >= int_cur[2] - 0.001:
            int_cur[3] = int_cur[2] - 0.001
        ks = sorted([float(x) for x in th_opt[n_w + 4:]])

        # Evaluate strictly honestly on Train, Blind CV(1940-70), NINO34 CV(1940-70), CohNeg, |r(O_Ada)|
        O_g, R_g, Rn_s, Rn_n = compute_Rn(w_cur, int_cur)
        Xs_all = build_design(Rn_s, ks)
        bs_tr = np.linalg.lstsq(Xs_all[m_tr], y_soi[m_tr], rcond=None)[0]
        pred_s = Xs_all @ bs_tr
        r_tr = corr(y_soi[m_tr], pred_s[m_tr])
        r_cv = corr(y_soi[m_cv], pred_s[m_cv])
        r_full = corr(y_soi, pred_s)

        Xn_all = build_design(Rn_n, ks)
        bn_tr = np.linalg.lstsq(Xn_all[m_tr_n], y_n34[m_tr_n], rcond=None)[0]
        pred_n = Xn_all @ bn_tr
        r_n34_cv = corr(y_n34[m_cv_n], pred_n[m_cv_n])

        cc_s, cn_s, _, _ = cohneg_fft(Rn_s, y_soi, m_tr, m_h1, m_h2)
        r_ada = corr(O_g, O_ada_ref)

        print(f"  Band k<={k_max:4.1f} ({len(ks)}w, {time.time()-t_start:5.1f}s) | SOI Tr={r_tr:.4f} BlindCV={r_cv:+.4f} Full={r_full:.4f} | N34_CV={r_n34_cv:+.4f} | CohNeg={cn_s:5.1f} CC={cc_s:+.3f} | |r(Ada)|={abs(r_ada):.4f}")
        history.append({
            "k_max": k_max, "n_w": len(ks),
            "soi_tr": round(r_tr, 4), "soi_cv40": round(r_cv, 4), "soi_full": round(r_full, 4),
            "n34_cv40": round(r_n34_cv, 4),
            "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
            "abs_r_ada": round(abs(r_ada), 4),
            "ks": [round(x, 4) for x in ks],
        })

    # Save Z52 .p file + manifold
    p_out = copy.deepcopy(p_seed)
    z2new = {z_idx_core[k]: (float(np.hypot(w_cur[k], w_cur[n_c + k])), float(np.arctan2(w_cur[n_c + k], w_cur[k]))) for k in range(n_c)}
    new_lpap = []
    for (j_z, per, _, _) in mapping:
        if j_z in z2new:
            new_lpap.append([per, z2new[j_z][0], z2new[j_z][1]])
        else:
            new_lpap.append([per, 0.0, 0.0])
    p_out["lpap"] = new_lpap
    p_out["ltep"] = [round(x, 5) for x in ks]
    p_out["ma"] = float(int_cur[2])
    p_out["mp"] = float(int_cur[3])

    return {
        "seed_name": seed_name, "lam_anchor": lam_anchor, "w_n34": w_n34,
        "history": history, "final": history[-1],
        "integrator": {"t_phi": float(int_cur[0]), "b0": float(int_cur[1]), "m_a": float(int_cur[2]), "m_p": float(int_cur[3])},
        "p_out": p_out, "O_g": O_g, "R_g": R_g, "t_g": t_g,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    configs = [
        ("EqDwell_G6_FlipNodal", 0.15, 0.70),
        ("EqDwell_G6_FlipNodal", 0.05, 0.70),
        ("EqDwell_G6_FlipNodal", 0.05, 0.00),
        ("Zonal_dLOD_FlipNodal", 0.05, 0.70),
    ]
    for seed_name, lam, wn in configs:
        tag = f"coupled_{seed_name}_lam{int(lam*100):02d}_n34{int(wn*100):02d}"
        res = run_coupled_continuation(seed_name, lam, wn)
        (OUT_DIR / f"{tag}.p").write_text(json.dumps(res["p_out"], indent=2) + "\n")
        np.savez(OUT_DIR / f"{tag}_manifold.npz", t_g=res["t_g"], O_g=res["O_g"], R_g=res["R_g"])
        summary[tag] = {k: v for k, v in res.items() if k not in ("p_out", "O_g", "R_g", "t_g")}

    (OUT_DIR / "stage3b_coupled_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSaved Stage 3B summary to", OUT_DIR / "stage3b_coupled_summary.json")


if __name__ == "__main__":
    main()
