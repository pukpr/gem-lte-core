#!/usr/bin/env python3
"""
Stage 3F: Pure Single-Winding Homotopy (k_1 ONLY: 0.35 -> 0.55 -> 0.85 -> 1.20)
Starting 100% from Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD (EqDwell_G6_FlipNodal),
Followed by Frozen-Manifold Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64)!

Why Pure 1-Winding Homotopy is the Key:
  - Exact Ada R_SOI ALREADY achieves SOI Tr = 0.5883, Blind CV(1940-70) = +0.5280 with JUST
    ONE single winding k_1 = 0.70!
  - With ONLY 1 winding sin(2*pi*k_1*R), high-winding traps are mathematically IMPOSSIBLE!
  - Multi-start across 8 uniformly spaced tidal phase lags dt_days in [-6.0, +6.0] (ZERO peeking
    at O_Ada or 1940-1970!), optimizing the 12-constituent clean sub-annual Z52 manifold + AR(2)
    jointly on 2-leg SOI + NINO3.4 (~[1940, 1970]) with Pareto anchor to EqDwell_G6_FlipNodal.
  - Once 1-winding homotopy locks the narrow well, we run Frequency-Band Continuation
    (k_max = 1.5 -> 3 -> 6 -> 12 -> 24 -> 48 -> 64) from k = [] to recover all 7 windings!
"""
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
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, integrate_ada_ar2, corr

# Top 12 clean sub-annual + nodal Z52 constituents (NO 120y-aliased Mt 9.13d / 2D+Mp 9.61d!)
# 1:Mf, 2:Mf_nod, 3:2F, 4:Mm, 5:MSm, 8:MSf, 11:T(L), 14:2L-Mp-Om, 23:2N(9.3y), 33:2Mp, 45:2L-Mp, 49:2L+Mp-2D
CORE12_CLEAN = [1, 2, 3, 4, 5, 8, 11, 14, 23, 33, 45, 49]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g, O_ada_raw = ep["t"], ep["O_Mf_Ada_raw"]
    R_ada_true = integrate_ada_ar2(t_g, O_ada_raw, scale_to_ada=False, lag=3)

    # SOI & NINO3.4 strictly excluding 1940-1970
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

    idx_s = np.clip(np.searchsorted(t_g, t_soi) - 1, 0, len(t_g) - 2)
    w_s = (t_soi - t_g[idx_s]) / (t_g[idx_s + 1] - t_g[idx_s])
    idx_n = np.clip(np.searchsorted(t_g, t_n34) - 1, 0, len(t_g) - 2)
    w_n = (t_n34 - t_g[idx_n]) / (t_g[idx_n + 1] - t_g[idx_n])

    p_seed = json.loads((SEED_DIR / "EqDwell_G6_FlipNodal.p").read_text())
    mapping = match_lpap_to_z52(p_seed["lpap"])
    z_idx = [j for j, s in enumerate(Z52_SPECS) if s[0] in CORE12_CLEAN]
    n_c = len(z_idx)
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}

    # Uniform climate-blind grid of 8 starting phase lags covering the full 13.66d Mf cycle!
    dt_starts = np.linspace(-6.0, 6.0, 8)
    w_n34 = 0.80
    lam_anchor = 0.08

    print("=== Stage 3F: Multi-Start Pure 1-Winding Homotopy (k_1 ONLY: 0.35 -> 0.55 -> 0.85 -> 1.20) ===")
    candidates = []

    for s_idx, dt0 in enumerate(dt_starts):
        t0 = time.time()
        S_s, C_s = build_z52_basis(t_g + dt0 / 365.2422)
        S_c, C_c = S_s[:, z_idx], C_s[:, z_idx]
        w0 = np.r_[
            [z2ap[j][0] * np.cos(z2ap[j][1]) for j in z_idx],
            [z2ap[j][0] * np.sin(z2ap[j][1]) for j in z_idx],
        ]
        w0 /= (np.linalg.norm(w0) + 1e-12)
        w_cur = w0.copy()
        int_cur = np.array([0.8364, 0.323, 0.010, 0.00504], dtype=float)
        k_cur = 0.30

        def eval_Rn(wv, iv):
            wn = wv / (np.linalg.norm(wv) + 1e-12)
            O_g = S_c @ wn[:n_c] + C_c @ wn[n_c:]
            R_g = integrate_ar2_vec(t_g, O_g, iv[0], iv[1], iv[2], iv[3], lag=3)
            R_s = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
            R_n = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
            mu = float(np.mean(R_s[m_tr]))
            sd = float(np.std(R_s[m_tr])) + 1e-12
            return O_g, R_g, (R_s - mu) / sd, (R_n - mu) / sd

        n_w = 2 * n_c
        # Homotopy schedule strictly on 1 winding k_1!
        for h_step, (k_cap, lam_h, nfev_h) in enumerate([
            (0.45, lam_anchor * 1.5, 40),
            (0.75, lam_anchor * 1.0, 50),
            (0.95, lam_anchor * 0.5, 60),
            (1.15, lam_anchor * 0.2, 60),
        ]):
            # Quick grid scan for best k_1 in [0.15, k_cap]
            _, _, rns0, rnn0 = eval_Rn(w_cur, int_cur)
            best_sse, best_k = np.inf, k_cur
            for kc in np.arange(0.15, k_cap + 1e-9, 0.05):
                Xs = build_design(rns0[m_tr], [kc])
                bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
                rs = Xs @ bs - y_soi[m_tr]
                Xn = build_design(rnn0[m_tr_n], [kc])
                bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                rn = Xn @ bn - y_n34[m_tr_n]
                sse = float(np.dot(rs, rs)) + (w_n34 ** 2) * float(np.dot(rn, rn))
                if sse < best_sse:
                    best_sse, best_k = sse, float(kc)
            k_cur = best_k

            th0 = np.r_[w_cur, int_cur, k_cur]
            lb = np.r_[np.full(n_w, -1.5), np.array([0.70, -0.5, 0.005, 0.001]), np.array([0.15])]
            ub = np.r_[np.full(n_w,  1.5), np.array([0.95,  1.2, 0.020, 0.012]), np.array([k_cap])]
            th0 = np.clip(th0, lb + 1e-6, ub - 1e-6)

            def res_1w(th):
                wv = th[:n_w]
                iv = th[n_w:n_w + 4]
                kv = [float(th[n_w + 4])]
                if iv[3] >= iv[2] - 0.001:
                    iv = iv.copy()
                    iv[3] = iv[2] - 0.001
                _, _, rns, rnn = eval_Rn(wv, iv)
                Xs = build_design(rns[m_tr], kv)
                bs = np.linalg.lstsq(Xs, y_soi[m_tr], rcond=None)[0]
                Xn = build_design(rnn[m_tr_n], kv)
                bn = np.linalg.lstsq(Xn, y_n34[m_tr_n], rcond=None)[0]
                wn = wv / (np.linalg.norm(wv) + 1e-12)
                return np.concatenate([
                    Xs @ bs - y_soi[m_tr],
                    w_n34 * (Xn @ bn - y_n34[m_tr_n]),
                    np.sqrt(lam_h * len(y_soi[m_tr])) * (wn - w0),
                    np.array([5.0 * (np.linalg.norm(wv) - 1.0)]),
                ])

            sol = least_squares(res_1w, th0, bounds=(lb, ub), max_nfev=nfev_h, x_scale="jac")
            th_opt = sol.x
            w_cur = th_opt[:n_w] / (np.linalg.norm(th_opt[:n_w]) + 1e-12)
            int_cur = th_opt[n_w:n_w + 4]
            if int_cur[3] >= int_cur[2] - 0.001:
                int_cur[3] = int_cur[2] - 0.001
            k_cur = float(th_opt[n_w + 4])

        # Evaluate strictly on Training 1w, Blind CV 1w, CohNeg, and THEN Frozen-Manifold 7w Band Continuation!
        O_g, R_g, Rn_s, Rn_n = eval_Rn(w_cur, int_cur)
        Xs = build_design(Rn_s, [k_cur])
        bs = np.linalg.lstsq(Xs[m_tr], y_soi[m_tr], rcond=None)[0]
        r1_tr = corr(y_soi[m_tr], (Xs @ bs)[m_tr])
        r1_cv = corr(y_soi[m_cv], (Xs @ bs)[m_cv])

        Xn = build_design(Rn_n, [k_cur])
        bn = np.linalg.lstsq(Xn[m_tr_n], y_n34[m_tr_n], rcond=None)[0]
        r1_n_tr = corr(y_n34[m_tr_n], (Xn @ bn)[m_tr_n])
        r1_n_cv = corr(y_n34[m_cv_n], (Xn @ bn)[m_cv_n])

        cc_s, cn_s, _, _ = cohneg_fft(Rn_s, y_soi, m_tr, m_h1, m_h2)
        r_R_ada = corr(R_ada_true, R_g)

        # Frozen-manifold Frequency-Band Continuation from k = []!
        ks7, hist7 = frequency_band_continuation(Rn_s, y_soi, m_tr, m_cv)
        r7_tr, r7_cv = hist7[-1][2], hist7[-1][3]

        # Training-only selection score (ZERO 1940-70 peeking!):
        tr_score = 0.5 * (r1_tr + r1_n_tr) + 0.0005 * cn_s + 0.25 * max(0.0, cc_s)
        print(f"  Start dt={dt0:+5.2f}d ({time.time()-t0:4.1f}s) | 1w(k={k_cur:.2f}): SOI Tr={r1_tr:.4f} CV={r1_cv:+.4f}, N34 Tr={r1_n_tr:.4f} CV={r1_n_cv:+.4f} | CN={cn_s:5.1f} CC={cc_s:+.3f} | 7w Frozen: Tr={r7_tr:.4f} BlindCV={r7_cv:+.4f} | [r(R_ada)={r_R_ada:+.4f}]")
        candidates.append({
            "dt0": float(dt0), "tr_score": float(tr_score), "k1": round(k_cur, 4),
            "r1_tr": round(r1_tr, 4), "r1_cv": round(r1_cv, 4),
            "r1_n_tr": round(r1_n_tr, 4), "r1_n_cv": round(r1_n_cv, 4),
            "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
            "r7_tr": round(r7_tr, 4), "r7_cv": round(r7_cv, 4),
            "r_R_ada": round(r_R_ada, 4), "ks7": [round(x, 4) for x in ks7],
            "O_g": O_g, "R_g": R_g,
        })

    # Select winner STRICTLY by training-only score (zero 1940-70 peeking!)
    candidates.sort(key=lambda d: d["tr_score"], reverse=True)
    best = candidates[0]
    print(f"\n==> Training-Selected Winner: dt0={best['dt0']:+.2f}d | 1w Tr={best['r1_tr']:.4f} BlindCV={best['r1_cv']:+.4f} | 7w Frozen: Tr={best['r7_tr']:.4f} BlindCV={best['r7_cv']:+.4f} | CN={best['coh_neg']} | [r(R_ada)={best['r_R_ada']:+.4f}]")
    np.savez(OUT_DIR / "stage3f_winner.npz", t_g=t_g, O_g=best["O_g"], R_g=best["R_g"])
    (OUT_DIR / "stage3f_summary.json").write_text(json.dumps(
        [{k: v for k, v in c.items() if k not in ("O_g", "R_g")} for c in candidates], indent=2
    ) + "\n")


if __name__ == "__main__":
    main()
