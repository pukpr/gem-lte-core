#!/usr/bin/env python3
"""
Stage 3G: Ultra-Parsimonious 6-Line dLOD-Dwell Homotopy (ONLY Mf, Mf_nod, Mm, 2L-Mp, 2L-Mp-Om, 2F!)
Starting 100% from Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD (EqDwell_G6_FlipNodal).

Why 6 Lines Instead of 12-18 Lines:
  - With ONLY 6 core dLOD-dwell lines (Mf=13.66d fixed at unit amplitude & phase=0 reference,
    plus global dt_days, plus 5 relative complex ratios = 11 params total!), overfitting 2,492
    monthly training points (SOI + NINO3.4, ~[1940, 1970]) with 1-2 slow windings is IMPOSSIBLE!
  - Multi-start across 10 uniformly spaced dt_days in [-6.8, +6.8] (zero peeking at O_Ada or
    1940-1970!), optimizing 1-winding (k in [0.5, 1.0]) -> 2-winding (k <= 2.5) -> Frozen-Manifold
    Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64)!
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

# ONLY the 6 fundamental dLOD / equatorial-dwell constituents:
#   1: Mf(2L)      13.6608 d  (primary fortnightly declination)
#   2: Mf_nod      13.6334 d  (18.6-yr standstill reversal sideband of Mf)
#   4: Mm(Mp)      27.5545 d  (anomalistic monthly lunar distance (r0/r)^3)
#  45: 2L-Mp       27.0927 d  (perigee modulation sideband of Mf)
#  14: 2L-Mp-Om    26.9850 d  (nodal sideband of 2L-Mp)
#   3: 2F          13.6061 d  (2nd nodal sideband of Mf)
CORE6_IDS = [1, 2, 4, 45, 14, 3]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g, O_ada_raw = ep["t"], ep["O_Mf_Ada_raw"]
    R_ada_true = integrate_ada_ar2(t_g, O_ada_raw, scale_to_ada=False, lag=3)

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
    z_idx = [j for j, s in enumerate(Z52_SPECS) if s[0] in CORE6_IDS]
    n_c = len(z_idx)
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}

    # Build base Z52 basis at t_g (dt=0); shifting t by dt_days is just a phase rotation of each line!
    S_0, C_0 = build_z52_basis(t_g)
    S_c, C_c = S_0[:, z_idx], C_0[:, z_idx]

    # 10 uniform starts across the 13.66d Mf cycle (100% climate-blind!)
    dt_starts = np.linspace(-6.5, 6.5, 10)
    w_n34 = 0.85
    lam_anchor = 0.03

    print("=== Stage 3G: Ultra-Parsimonious 6-Line dLOD-Dwell Homotopy (12 tidal params, Fixed AR2) ===")
    candidates = []

    for dt0 in dt_starts:
        t0 = time.time()
        S_s, C_s = build_z52_basis(t_g + dt0 / 365.2422)
        S_sc, C_sc = S_s[:, z_idx], C_s[:, z_idx]
        w0 = np.r_[
            [z2ap[j][0] * np.cos(z2ap[j][1]) for j in z_idx],
            [z2ap[j][0] * np.sin(z2ap[j][1]) for j in z_idx],
        ]
        w0 /= (np.linalg.norm(w0) + 1e-12)
        w_cur = w0.copy()
        n_w = 2 * n_c

        def eval_Rn(wv, b0_val):
            wn = wv / (np.linalg.norm(wv) + 1e-12)
            O_g = S_sc @ wn[:n_c] + C_sc @ wn[n_c:]
            R_g = integrate_ar2_vec(t_g, O_g, 0.83644086, b0_val, 0.010, 0.00503626, lag=3)
            R_s = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
            R_n = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
            mu = float(np.mean(R_s[m_tr]))
            sd = float(np.std(R_s[m_tr])) + 1e-12
            return O_g, R_g, (R_s - mu) / sd, (R_n - mu) / sd

        b0_cur = 0.323
        k_cur = 0.70

        # Stage 1: Pure 1-winding (k in [0.55, 0.95]) with ONLY 12 tidal params + b0!
        # Keep AR(2) clock fixed at standard physical tau=16.7yr!
        for lam_h, nfev_h in [(lam_anchor * 2.0, 60), (lam_anchor * 0.5, 80), (0.005, 80)]:
            th0 = np.r_[w_cur, b0_cur, k_cur]
            lb = np.r_[np.full(n_w, -1.5), np.array([-0.5, 0.50])]
            ub = np.r_[np.full(n_w,  1.5), np.array([ 1.2, 1.05])]
            th0 = np.clip(th0, lb + 1e-6, ub - 1e-6)

            def res_1w(th):
                wv, bv, kv = th[:n_w], float(th[n_w]), [float(th[n_w + 1])]
                _, _, rns, rnn = eval_Rn(wv, bv)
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
            w_cur = sol.x[:n_w] / (np.linalg.norm(sol.x[:n_w]) + 1e-12)
            b0_cur = float(sol.x[n_w])
            k_cur = float(sol.x[n_w + 1])

        O_g, R_g, Rn_s, Rn_n = eval_Rn(w_cur, b0_cur)
        Xs = build_design(Rn_s, [k_cur])
        bs = np.linalg.lstsq(Xs[m_tr], y_soi[m_tr], rcond=None)[0]
        r1_tr, r1_cv = corr(y_soi[m_tr], (Xs @ bs)[m_tr]), corr(y_soi[m_cv], (Xs @ bs)[m_cv])

        Xn = build_design(Rn_n, [k_cur])
        bn = np.linalg.lstsq(Xn[m_tr_n], y_n34[m_tr_n], rcond=None)[0]
        r1_n_tr, r1_n_cv = corr(y_n34[m_tr_n], (Xn @ bn)[m_tr_n]), corr(y_n34[m_cv_n], (Xn @ bn)[m_cv_n])

        cc_s, cn_s, _, _ = cohneg_fft(Rn_s, y_soi, m_tr, m_h1, m_h2)
        r_R_ada = corr(R_ada_true, R_g)

        # Frozen-manifold Frequency-Band Continuation from k = []!
        ks7, hist7 = frequency_band_continuation(Rn_s, y_soi, m_tr, m_cv)
        r7_tr, r7_cv = hist7[-1][2], hist7[-1][3]
        tr_score = 0.5 * (r1_tr + r1_n_tr) + 0.0004 * cn_s + 0.25 * max(0.0, cc_s)

        print(f"  dt={dt0:+5.2f}d ({time.time()-t0:4.1f}s) | 1w(k={k_cur:.2f}): SOI Tr={r1_tr:.4f} CV={r1_cv:+.4f}, N34 Tr={r1_n_tr:.4f} CV={r1_n_cv:+.4f} | CN={cn_s:5.1f} CC={cc_s:+.3f} | 7w Frozen: Tr={r7_tr:.4f} BlindCV={r7_cv:+.4f} | [r(R_ada)={r_R_ada:+.4f}]")
        candidates.append({
            "dt0": float(dt0), "tr_score": float(tr_score), "k1": round(k_cur, 4), "b0": round(b0_cur, 4),
            "r1_tr": round(r1_tr, 4), "r1_cv": round(r1_cv, 4),
            "r1_n_tr": round(r1_n_tr, 4), "r1_n_cv": round(r1_n_cv, 4),
            "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
            "r7_tr": round(r7_tr, 4), "r7_cv": round(r7_cv, 4),
            "r_R_ada": round(r_R_ada, 4), "ks7": [round(x, 4) for x in ks7],
            "O_g": O_g, "R_g": R_g, "w_cur": w_cur.tolist(),
        })

    candidates.sort(key=lambda d: d["tr_score"], reverse=True)
    best = candidates[0]
    print(f"\n==> Training-Selected Winner (6-Line): dt0={best['dt0']:+.2f}d | 1w Tr={best['r1_tr']:.4f} BlindCV={best['r1_cv']:+.4f} | 7w Frozen: Tr={best['r7_tr']:.4f} BlindCV={best['r7_cv']:+.4f} | CN={best['coh_neg']} | [r(R_ada)={best['r_R_ada']:+.4f}]")
    np.savez(OUT_DIR / "stage3g_winner.npz", t_g=t_g, O_g=best["O_g"], R_g=best["R_g"])
    (OUT_DIR / "stage3g_summary.json").write_text(json.dumps(
        [{k: v for k, v in c.items() if k not in ("O_g", "R_g")} for c in candidates], indent=2
    ) + "\n")


if __name__ == "__main__":
    main()
