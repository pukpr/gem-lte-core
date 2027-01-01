#!/usr/bin/env python3
"""
Stage 3A: Climate-Blind Dwell-Adjusted, Standstill-Reversed dLOD -> Split-Half NegEntropy
Basin Discovery -> Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64).

ZERO 1940-1970 leakage:
  - Starts 100% from climate-blind EqDwell_G6_FlipNodal (and Zonal_dLOD_FlipNodal)
  - Split-half NegEntropy uses ONLY m_h1 = [1883.7, 1940) vs m_h2 = [1970, 2017.4]
  - Frequency-band continuation fits strictly on m_tr = ~[1940, 1970]
  - 1940-1970 is NEVER seen during manifold or winding discovery!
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
    Z52_SPECS, build_z52_basis, match_lpap_to_z52, frequency_band_continuation, COLD_DLOD_P
)
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, corr, norm_z

# Active physical tidal subset (22 core zonal + monthly + nodal constituents from Z52)
# Catalog IDs:
#   1:Mf(2L), 2:Mf_nod, 3:2F, 4:Mm, 5:MSm, 6:Mt, 7:Mt_nod, 8:MSf, 9:Ssa, 10:2D+Mp,
#   11:T(L), 12:D(F), 13:Mp-Om, 14:2L-Mp-Om, 15:Mtm,
#   22:N(18.6y), 23:2N(9.3y), 24:p(8.85y), 25:2p(4.43y), 26:p+N(6y),
#   31:Mqm(6.86d), 33:2Mp(13.8d)
CORE_CAT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 31, 33]


def integrate_ar2_fast(t_grid, O_raw, t_phi, b0, m_a, m_p, log_p=np.log(598.45), lag=3):
    """Fast AR(2) quasi-sample-and-hold integrator matching Ada IIR_AR2=TRUE."""
    O_std = float(np.std(O_raw)) + 1e-12
    Tf = ((O_raw - float(np.mean(O_raw))) / O_std) * 16.061
    p_pow = float(np.exp(np.clip(log_p, 2.0, 7.2)))
    I_gate = 0.0894916059132909 * (np.abs(np.sin(np.pi * (t_grid - t_phi))) ** p_pow)
    Q = (Tf + b0) * I_gate - 3.539264930123306e-5

    N = len(t_grid)
    R = np.zeros(N, dtype=float)
    i0 = 4  # 1880.4167 on monthly grid starting 1880.0833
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


def run_negent_basin(seed_name: str, t_g, S_g, C_g, t_soi, y_soi, m_tr, m_h1, m_h2, m_cv,
                     t_n34, y_n34, m_tr_n, m_h1_n, m_h2_n, O_ada_ref,
                     n_steps=4500, lam_anchor=0.02, seed_rng=42, use_n34=True):
    p_seed = json.loads((SEED_DIR / f"{seed_name}.p").read_text())
    mapping = match_lpap_to_z52(p_seed["lpap"])

    # Map Z52 index -> (amp, ph) from climate-blind seed
    z_idx_core = [j for j, s in enumerate(Z52_SPECS) if s[0] in CORE_CAT_IDS]
    n_c = len(z_idx_core)
    z2ap = {j_z: (amp, ph) for (j_z, _, amp, ph) in mapping}

    # Initial vector: [a_sin(n_c), a_cos(n_c), t_phi, b0, m_a, m_p, log_p]
    # Note: flip overall sign if needed? No, CohNeg is sign-invariant on R, except b0 relative to O_g!
    a_sin0 = np.array([z2ap[j][0] * np.cos(z2ap[j][1]) for j in z_idx_core], dtype=float)
    a_cos0 = np.array([z2ap[j][0] * np.sin(z2ap[j][1]) for j in z_idx_core], dtype=float)
    # Normalize amplitude scale so L2 norm = 1.0
    norm0 = float(np.linalg.norm(np.r_[a_sin0, a_cos0])) + 1e-12
    a_sin0 /= norm0
    a_cos0 /= norm0

    S_c = S_g[:, z_idx_core]
    C_c = C_g[:, z_idx_core]
    # Precompute interpolation indices from t_g to t_soi and t_n34
    # t_g is monthly; linear interp weights
    idx_soi = np.searchsorted(t_g, t_soi) - 1
    idx_soi = np.clip(idx_soi, 0, len(t_g) - 2)
    w_soi = (t_soi - t_g[idx_soi]) / (t_g[idx_soi + 1] - t_g[idx_soi])

    idx_n34 = np.searchsorted(t_g, t_n34) - 1
    idx_n34 = np.clip(idx_n34, 0, len(t_g) - 2)
    w_n34 = (t_n34 - t_g[idx_n34]) / (t_g[idx_n34 + 1] - t_g[idx_n34])

    # Parameter vector: [a_sin(n_c), a_cos(n_c), t_phi, b0, m_a, m_p, log_p]
    x0 = np.r_[a_sin0, a_cos0, 0.8364, 0.323, 0.010, 0.00504, np.log(598.45)]
    # Check both +1 and -1 sign of initial O_g relative to b0
    x0_neg = x0.copy()
    x0_neg[:2 * n_c] *= -1.0

    def eval_vec(x):
        a_s = x[:n_c]
        a_c = x[n_c:2 * n_c]
        t_phi, b0, m_a, m_p, log_p = x[2 * n_c:]
        # Enforce physical AR(2) stability: m_a in [0.002, 0.05], m_p in [-0.01, m_a - 0.0005]
        if not (0.002 <= m_a <= 0.06 and -0.01 <= m_p <= m_a - 0.0005 and 0.0 <= t_phi <= 1.0 and -3.0 <= b0 <= 3.0 and 2.5 <= log_p <= 7.0):
            return -1e9, 0.0, 0.0, None, None
        O_g = S_c @ a_s + C_c @ a_c
        R_g = integrate_ar2_fast(t_g, O_g, t_phi, b0, m_a, m_p, log_p, lag=3)
        R_soi = (1.0 - w_soi) * R_g[idx_soi] + w_soi * R_g[idx_soi + 1]
        cc_s, cn_s, _, _ = cohneg_fft(R_soi, y_soi, m_tr, m_h1, m_h2)
        score = cn_s + 250.0 * max(0.0, cc_s)
        if use_n34:
            R_n34 = (1.0 - w_n34) * R_g[idx_n34] + w_n34 * R_g[idx_n34 + 1]
            cc_n, cn_n, _, _ = cohneg_fft(R_n34, y_n34, m_tr_n, m_h1_n, m_h2_n)
            score += 0.5 * cn_n + 125.0 * max(0.0, cc_n)
        # Gentle anchor to climate-blind dwell-adjusted seed (normalized)
        cur_w = np.r_[a_s, a_c]
        cur_w = cur_w / (np.linalg.norm(cur_w) + 1e-12)
        # Distance to +/- seed
        d2 = min(float(np.sum((cur_w - x0[:2 * n_c]) ** 2)), float(np.sum((cur_w + x0[:2 * n_c]) ** 2)))
        score -= lam_anchor * 100.0 * d2
        return float(score), float(cn_s), float(cc_s), O_g, R_g

    s_pos, cn_p, cc_p, _, _ = eval_vec(x0)
    s_neg, cn_n, cc_n, _, _ = eval_vec(x0_neg)
    x_best = x0.copy() if s_pos >= s_neg else x0_neg.copy()
    best_score, best_cn, best_cc, _, _ = eval_vec(x_best)
    print(f"\n[{seed_name}] Start: score={best_score:.1f} | SOI CohNeg={best_cn:.1f} CohCC={best_cc:+.3f}")

    # Adaptive evolutionary + coordinate hill-climbing in NegEntropy space
    rng = np.random.default_rng(seed_rng)
    # Per-parameter proposal scales
    scales = np.r_[
        np.full(2 * n_c, 0.08),
        np.array([0.02, 0.15, 0.002, 0.001, 0.35])
    ]
    t0 = time.time()
    n_acc = 0
    for it in range(1, n_steps + 1):
        # Anneal scale in 3 phases (broad basin -> medium -> fine)
        frac = it / n_steps
        temp_scale = 1.2 * (0.12 ** frac)
        x_try = x_best.copy()
        mode = it % 4
        if mode == 0:
            # Sparse 1-3 tidal constituent perturbation
            k_pick = rng.choice(2 * n_c, size=int(rng.integers(1, 4)), replace=False)
            x_try[k_pick] += rng.normal(0.0, scales[k_pick] * temp_scale)
        elif mode == 1:
            # Dense small tidal perturbation
            x_try[:2 * n_c] += rng.normal(0.0, scales[:2 * n_c] * temp_scale * 0.45)
        elif mode == 2:
            # Integrator shaping perturbation
            idx_sh = 2 * n_c + int(rng.integers(0, 5))
            x_try[idx_sh] += rng.normal(0.0, scales[idx_sh] * temp_scale)
        else:
            # Joint small move (tidal + integrator)
            k_pick = rng.choice(2 * n_c, size=4, replace=False)
            x_try[k_pick] += rng.normal(0.0, scales[k_pick] * temp_scale * 0.6)
            x_try[2 * n_c:] += rng.normal(0.0, scales[2 * n_c:] * temp_scale * 0.4)
        # Keep tidal vector unit-norm to avoid scale drift
        w_norm = float(np.linalg.norm(x_try[:2 * n_c])) + 1e-12
        x_try[:2 * n_c] /= w_norm

        sc, cn, cc, _, _ = eval_vec(x_try)
        if sc > best_score:
            best_score, best_cn, best_cc = sc, cn, cc
            x_best = x_try
            n_acc += 1
        if it in (500, 1500, 3000, n_steps):
            _, _, _, O_cur, _ = eval_vec(x_best)
            r_ada = corr(O_cur, O_ada_ref)
            print(f"  step {it:4d}/{n_steps} ({time.time()-t0:4.1f}s) | acc={n_acc:4d} | score={best_score:6.1f} | SOI CohNeg={best_cn:6.1f} CohCC={best_cc:+.3f} | |r(O_Ada)|={abs(r_ada):.4f}")

    # Final evaluation with Frequency-Band Continuation from k = [] strictly on m_tr!
    _, best_cn, best_cc, O_best, R_best = eval_vec(x_best)
    R_soi = np.interp(t_soi, t_g, R_best)
    ks, hist = frequency_band_continuation(R_soi, y_soi, m_tr, m_cv)
    r_tr_7 = hist[-1][2]
    r_cv_7 = hist[-1][3]
    r_ada = corr(O_best, O_ada_ref)
    print(f"  ==> [{seed_name}] Band-Cont (7w, zero 1940-70 leakage): Tr={r_tr_7:.4f} | Blind CV(1940-70)={r_cv_7:.4f} | |r(O_Ada)|={abs(r_ada):.4f}")
    for km, _, rt, rc in hist:
        print(f"      k_max={km:4.1f} -> Tr={rt:.4f}, Blind CV40={rc:.4f}")

    # Save updated Z52 .p file for Native Ada lt.exe Stage 3C!
    p_out = copy.deepcopy(p_seed)
    a_s = x_best[:n_c]
    a_c = x_best[n_c:2 * n_c]
    z2new = {z_idx_core[k]: (float(np.hypot(a_s[k], a_c[k])), float(np.arctan2(a_c[k], a_s[k]))) for k in range(n_c)}
    new_lpap = []
    for (j_z, per, old_amp, old_ph) in mapping:
        if j_z in z2new:
            new_lpap.append([per, z2new[j_z][0], z2new[j_z][1]])
        else:
            new_lpap.append([per, 0.0, 0.0])
    p_out["lpap"] = new_lpap
    p_out["ltep"] = [round(k, 5) for k in ks[:7]]
    p_out["ma"] = float(x_best[2 * n_c + 2])
    p_out["mp"] = float(x_best[2 * n_c + 3])

    return {
        "seed_name": seed_name,
        "best_score": round(best_score, 2),
        "soi_coh_neg": round(best_cn, 2),
        "soi_coh_cc": round(best_cc, 4),
        "r_vs_O_Ada": round(r_ada, 4),
        "band_cont_7w_tr": round(r_tr_7, 4),
        "band_cont_7w_cv40": round(r_cv_7, 4),
        "ks": [round(k, 4) for k in ks],
        "ladder": [(km, round(rt, 4), round(rc, 4)) for km, _, rt, rc in hist],
        "integrator": {
            "t_phi": float(x_best[2 * n_c]),
            "b0": float(x_best[2 * n_c + 1]),
            "m_a": float(x_best[2 * n_c + 2]),
            "m_p": float(x_best[2 * n_c + 3]),
            "p_pow": float(np.exp(x_best[2 * n_c + 4])),
        },
        "x_best": x_best.tolist(),
        "p_out": p_out,
        "O_best": O_best,
        "R_best": R_best,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]
    S_g, C_g = build_z52_basis(t_g)

    # SOI (1883.66 - 2017.46), strictly holding out 1940-1970
    ti, yi = idxs["SOI"]["t"], idxs["SOI"]["y"]
    mk = (ti >= 1883.66) & (ti <= 2017.46)
    t_soi, y_soi = ti[mk], yi[mk]
    m_cv = (t_soi > 1940.0) & (t_soi < 1970.0)
    m_tr = ~m_cv
    m_h1 = m_tr & (t_soi < 1940.0)
    m_h2 = m_tr & (t_soi >= 1970.0)

    # NINO3.4 (1883.66 - 2017.46), strictly holding out 1940-1970
    tn, yn = idxs["NINO34"]["t"], idxs["NINO34"]["y"]
    mkn = (tn >= 1883.66) & (tn <= 2017.46)
    t_n34, y_n34 = tn[mkn], yn[mkn]
    m_cv_n = (t_n34 > 1940.0) & (t_n34 < 1970.0)
    m_tr_n = ~m_cv_n
    m_h1_n = m_tr_n & (t_n34 < 1940.0)
    m_h2_n = m_tr_n & (t_n34 >= 1970.0)

    summary = {}
    for seed_name, lam, rng_s in [
        ("EqDwell_G6_FlipNodal", 0.02, 101),
        ("EqDwell_G6_FlipNodal", 0.00, 202),
        ("Zonal_dLOD_FlipNodal", 0.02, 303),
    ]:
        tag = f"{seed_name}_lam{int(lam*100):02d}_s{rng_s}"
        res = run_negent_basin(
            seed_name, t_g, S_g, C_g, t_soi, y_soi, m_tr, m_h1, m_h2, m_cv,
            t_n34, y_n34, m_tr_n, m_h1_n, m_h2_n, ep["O_Mf_Ada"],
            n_steps=4500, lam_anchor=lam, seed_rng=rng_s, use_n34=True
        )
        (OUT_DIR / f"{tag}.p").write_text(json.dumps(res["p_out"], indent=2) + "\n")
        np.savez(OUT_DIR / f"{tag}_manifold.npz", t_g=t_g, O_best=res["O_best"], R_best=res["R_best"])
        summary[tag] = {k: v for k, v in res.items() if k not in ("p_out", "O_best", "R_best", "x_best")}

    (OUT_DIR / "stage3a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSaved Stage 3A summary to", OUT_DIR / "stage3a_summary.json")


if __name__ == "__main__":
    main()
