#!/usr/bin/env python3
"""
Stage 3D: Parsimonious (11-15 param) Phase-Locked Equatorial-Dwell + Standstill-Reversed dLOD
with Coupled Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64) + 2-Leg SOI+NINO3.4.

Why Stage 3B overfit: 36 unconstrained (a_sin, a_cos) phases had too many DOF and broke
astronomical phase coherence (|r(O_Ada)| dropped 0.771 -> 0.606).
Here we lock EVERY constituent's phase to calibrated dLOD + Equatorial Dwell + Reversed Standstill:
  - Model P2 (11 params): Pure physical equatorial-dwell kernel
      O(t) = (r0/r)^p_r * [exp(-0.5*(dec/sig)^2) + c1*sin^2(dec) + c2*|sin(dec)|]
             * [1 + a_N*cos(Om) + a_2N*cos(2*Om) + a_D*cos(2*D)]
    + 4 AR(2) integrator params (t_phi, b0, m_a, m_p).
  - Model P1 (15 params): Phase-locked Z52 real amplitudes on the 12 core dLOD-dwell lines
    (Mf, Mf_nod, 2F, Mm, MSm, Mt, Mt_nod, MSf, Ssa, 2D+Mp, N, 2N) with phases strictly frozen
    to climate-blind EqDwell_G6_FlipNodal + 4 AR(2) integrator params.

ZERO 1940-1970 leakage: all fitting strictly on ~[1940, 1970].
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
    Z52_SPECS, build_z52_basis, match_lpap_to_z52, meeus_angles_from_year
)
from stage3b_coupled_band_continuation import integrate_ar2_vec, build_design
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, corr

# 12 core even-declination / nodal Z52 constituents (Catalog IDs)
CORE12_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 22, 23]


def run_model_continuation(label, build_O_fn, theta_m0, lb_m, ub_m,
                           t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2,
                           t_n34, y_n34, m_tr_n, m_cv_n, O_ada_ref,
                           w_n34=0.70, lam_reg=0.02,
                           cutoffs=(1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 64.0)):
    idx_s = np.clip(np.searchsorted(t_g, t_soi) - 1, 0, len(t_g) - 2)
    w_s = (t_soi - t_g[idx_s]) / (t_g[idx_s + 1] - t_g[idx_s])
    idx_n = np.clip(np.searchsorted(t_g, t_n34) - 1, 0, len(t_g) - 2)
    w_n = (t_n34 - t_g[idx_n]) / (t_g[idx_n + 1] - t_g[idx_n])

    th_m = theta_m0.copy()
    int_cur = np.array([0.8364, 0.323, 0.010, 0.00504], dtype=float)
    ks = []

    def compute_Rn(tm, iv):
        O_g = build_O_fn(tm)
        R_g = integrate_ar2_vec(t_g, O_g, iv[0], iv[1], iv[2], iv[3], lag=3)
        R_soi = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
        R_n34 = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
        mu = float(np.mean(R_soi[m_tr]))
        sd = float(np.std(R_soi[m_tr])) + 1e-12
        return O_g, R_g, (R_soi - mu) / sd, (R_n34 - mu) / sd

    print(f"\n=== {label} (n_man={len(th_m)}, w_n34={w_n34}, lam={lam_reg}) ===")
    t0 = time.time()
    hist = []
    n_m = len(th_m)

    for b_idx, k_max in enumerate(cutoffs):
        _, _, Rn_s, Rn_n = compute_Rn(th_m, int_cur)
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

        # Refine k alone first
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

        # Joint trust-region refinement of [th_m, int_cur, ks]
        n_k = len(ks)
        th0 = np.r_[th_m, int_cur, np.array(ks)]
        lb = np.r_[lb_m, np.array([0.65, -1.0, 0.004, -0.002]), np.full(n_k, 0.05)]
        ub = np.r_[ub_m, np.array([0.98,  2.0, 0.025,  0.015]), np.full(n_k, k_max + 2.0)]
        th0 = np.clip(th0, lb + 1e-6, ub - 1e-6)

        def res_joint(th):
            tm = th[:n_m]
            iv = th[n_m:n_m + 4]
            kv = th[n_m + 4:]
            if iv[3] >= iv[2] - 0.001:
                iv = iv.copy()
                iv[3] = iv[2] - 0.001
            _, _, rns, rnn = compute_Rn(tm, iv)
            Xs = build_design(rns[m_tr], kv)
            bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
            out = [Xs @ bs - y_soi[m_tr]]
            if w_n34 > 0:
                Xn = build_design(rnn[m_tr_n], kv)
                bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                out.append(w_n34 * (Xn @ bn - y_n34[m_tr_n]))
            if lam_reg > 0:
                out.append(np.sqrt(lam_reg * len(y_soi[m_tr])) * (tm - theta_m0))
            return np.concatenate(out)

        sol_j = least_squares(res_joint, th0, bounds=(lb, ub), max_nfev=50, x_scale="jac")
        th_opt = sol_j.x
        th_m = th_opt[:n_m]
        int_cur = th_opt[n_m:n_m + 4]
        if int_cur[3] >= int_cur[2] - 0.001:
            int_cur[3] = int_cur[2] - 0.001
        ks = sorted([float(x) for x in th_opt[n_m + 4:]])

        O_g, R_g, Rn_s, Rn_n = compute_Rn(th_m, int_cur)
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
        print(f"  Band k<={k_max:4.1f} ({len(ks)}w, {time.time()-t0:4.1f}s) | SOI Tr={r_tr:.4f} BlindCV={r_cv:+.4f} Full={r_full:.4f} | N34_CV={r_n34_cv:+.4f} | CohNeg={cn_s:5.1f} CC={cc_s:+.3f} | |r(Ada)|={abs(r_ada):.4f}")
        hist.append({
            "k_max": k_max, "n_w": len(ks),
            "soi_tr": round(r_tr, 4), "soi_cv40": round(r_cv, 4), "soi_full": round(r_full, 4),
            "n34_cv40": round(r_n34_cv, 4), "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
            "abs_r_ada": round(abs(r_ada), 4), "ks": [round(x, 4) for x in ks],
        })

    return {"label": label, "history": hist, "final": hist[-1], "th_m": th_m.tolist(),
            "int_cur": int_cur.tolist(), "O_g": O_g, "R_g": R_g}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g, dist, dec, O_ada = ep["t"], ep["dist"], ep["dec"], ep["O_Mf_Ada"]
    S_g, C_g = build_z52_basis(t_g)
    L, Mp, Om, D, _ = meeus_angles_from_year(t_g)
    r_ratio = 384400.0 / dist

    ti, yi = idxs["SOI"]["t"], idxs["SOI"]["y"]
    mk = (ti >= 1883.66) & (ti <= 2017.46)
    t_soi, y_soi = ti[mk], yi[mk]
    m_cv = (t_soi > 1940.0) & (t_soi < 1970.0)
    m_tr = ~m_cv
    m_h1, m_h2 = m_tr & (t_soi < 1940.0), m_tr & (t_soi >= 1970.0)

    tn, yn = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mkn = (tn >= 1883.66) & (tn <= 2017.46)
    t_n34, y_n34 = tn[mkn], yn[mkn]
    m_cv_n = (t_n34 > 1940.0) & (t_n34 < 1970.0)
    m_tr_n = ~m_cv_n

    results = {}

    # --- Model P2: 7-Param Pure Physical Equatorial-Dwell + Standstill-Reversal Kernel ---
    # params: [p_r, sig_deg, c1_sin2, c2_abs, a_N, a_2N, a_D]
    def build_O_P2(tm):
        p_r, sig_deg, c1, c2, a_N, a_2N, a_D = tm
        sig_rad = np.deg2rad(max(sig_deg, 1.5))
        dwell = np.exp(-0.5 * (dec / sig_rad) ** 2) + c1 * (np.sin(dec) ** 2) + c2 * np.abs(np.sin(dec))
        nodal = 1.0 + a_N * np.cos(Om) + a_2N * np.cos(2.0 * Om) + a_D * np.cos(2.0 * D)
        return -(r_ratio ** p_r) * dwell * nodal

    # Initial climate-blind: p_r=3, sig=6 deg, c1=0, c2=0, a_N=-0.35 (standstill reversal!), a_2N=0, a_D=0
    th_p2_0 = np.array([3.0, 6.0, 0.0, 0.0, -0.35, 0.0, 0.0])
    lb_p2   = np.array([0.5, 2.0, -3.0, -3.0, -0.9, -0.5, -0.5])
    ub_p2   = np.array([6.0, 25.0, 3.0,  3.0,  0.9,  0.5,  0.5])
    r_p2 = run_model_continuation(
        "P2_PhysEqDwell_7p", build_O_P2, th_p2_0, lb_p2, ub_p2,
        t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2, t_n34, y_n34, m_tr_n, m_cv_n, O_ada,
        w_n34=0.70, lam_reg=0.005
    )
    results["P2_PhysEqDwell_7p"] = {k: v for k, v in r_p2.items() if k not in ("O_g", "R_g")}
    np.savez(OUT_DIR / "P2_PhysEqDwell_7p.npz", t_g=t_g, O_g=r_p2["O_g"], R_g=r_p2["R_g"])

    # --- Model P1: 12-Param Phase-Locked Real-Amplitude Z52 from EqDwell_G6_FlipNodal ---
    p_seed = json.loads((SEED_DIR / "EqDwell_G6_FlipNodal.p").read_text())
    mapping = match_lpap_to_z52(p_seed["lpap"])
    z_idx12 = [j for j, s in enumerate(Z52_SPECS) if s[0] in CORE12_IDS]
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}
    # Precompute phase-locked basis columns: B[:, k] = cos(ph_k)*S[:, j] + sin(ph_k)*C[:, j]
    B12 = np.column_stack([
        np.cos(z2ap[j][1]) * S_g[:, j] + np.sin(z2ap[j][1]) * C_g[:, j]
        for j in z_idx12
    ])
    amp0 = np.array([-z2ap[j][0] for j in z_idx12], dtype=float)
    amp0 /= (np.linalg.norm(amp0) + 1e-12)

    def build_O_P1(tm):
        return B12 @ tm

    lb_p1 = np.full(len(amp0), -1.5)
    ub_p1 = np.full(len(amp0),  1.5)
    r_p1 = run_model_continuation(
        "P1_PhaseLockedZ12_EqDwell", build_O_P1, amp0, lb_p1, ub_p1,
        t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2, t_n34, y_n34, m_tr_n, m_cv_n, O_ada,
        w_n34=0.70, lam_reg=0.02
    )
    results["P1_PhaseLockedZ12_EqDwell"] = {k: v for k, v in r_p1.items() if k not in ("O_g", "R_g")}
    np.savez(OUT_DIR / "P1_PhaseLockedZ12_EqDwell.npz", t_g=t_g, O_g=r_p1["O_g"], R_g=r_p1["R_g"])

    (OUT_DIR / "stage3d_parsimonious_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved Stage 3D summary to", OUT_DIR / "stage3d_parsimonious_summary.json")


if __name__ == "__main__":
    main()
