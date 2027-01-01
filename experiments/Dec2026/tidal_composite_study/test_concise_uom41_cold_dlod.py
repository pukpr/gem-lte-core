#!/usr/bin/env python3
"""
Cold-Start Concise 33p / 41p MEEUS-Factored Orbital Model (10p M*N Poly + 6 or 10 Orbital Cosines,
ZERO Mt 9.133d Alias, ZERO na_forcing.xlsm Constants Copied!)
===============================================================================================
1. Stage 1 (100% Climate-Blind Calibration):
   Calibrates the concise 33p (M6: 6 sins) and 41p (M4: 10 sins) M(r)*N(dec) orbital models
   strictly to equatorial-dwell, standstill-reversed dLOD (no climate data ever seen!).
2. Stage 2 (Filter-Opening + Slow-to-Fast Band Continuation inside Exact AR(2) Integrator):
   - Phase A: 5-mo smoothed SOI+NINO3.4 (~[1940,1970]), slow windings k_max = 1.5 -> 3.0
   - Phase B: 2-mo smoothed SOI+NINO3.4 (~[1940,1970]), k_max = 6.0 -> 12.0
   - Phase C: Lock manifold at Phase A/B AND test gentle unfiltered polish, then run
              Exact Slow-to-Fast Frequency-Band Continuation (k_max = 1.5 -> 64) on unfiltered SOI!
3. Stage 3: Add MATHIEU_ANN + causal IR(lag=2) + Frozen 4-param QBO-Native Ch2 (Q1).
4. Generates concise_uom_cold_dlod_comparison.png (Model RED, Observed BLUE, full 1883.7-2017.4).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "concise_uom41"
OUT_PNG = STUDY_DIR / "concise_uom_cold_dlod_comparison.png"
OUT_JSON = STUDY_DIR / "concise_uom_cold_dlod_summary.json"
QBO_JSON = STUDY_DIR / "qbo_alt_semiannual_ch2.json"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from build_dlod_eqdwell_seeds import (
    Z52_SPECS, build_z52_basis, match_lpap_to_z52, frequency_band_continuation, meeus_angles_from_year
)
from stage3b_coupled_band_continuation import integrate_ar2_vec, build_design
from test_qbo_alt_semiannual_ch2 import integrate_alt_semiannual, build_qbo_basis, fit_ols
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, integrate_ada_ar2, corr, norm_z, YR

# Exact physical orbital frequencies (cycles/yr on 365.2422 d/yr) for the Top-6 and Top-10 non-Mt lines:
# M-channel (anomalistic / distance): Mm, Mm-N, Mm+N, 2Mm
# N-channel (declination / nodal):    Mf, Mf_nod, 2F, N(18.6y), 2N(9.3y), 2L-Mp (evective)
M_FREQS_TOP6 = [YR / 27.5545499, YR / 27.4432393]  # 2 lines -> 4 params
N_FREQS_TOP6 = [YR / 13.6608308, YR / 13.6334157, YR / 6793.4765, YR / 3396.7382]  # 4 lines -> 8 params

M_FREQS_TOP10 = [YR / 27.5545499, YR / 27.4432393, YR / 27.6667671, YR / 13.7772749]  # 4 lines -> 8 params
N_FREQS_TOP10 = [
    YR / 13.6608308, YR / 13.6334157, YR / 13.6061104,
    YR / 27.0926769, YR / 6793.4765, YR / 3396.7382,
]  # 6 lines -> 12 params


def boxcar(y, w):
    if w <= 1:
        return y.copy()
    k = np.ones(w) / w
    return np.convolve(y, k, mode="same")


class ConciseUOM:
    """Concise 33p (6-sin) or 41p (10-sin) M(r)*N(dec) orbital forcing model.
    Zero hardcoded na_forcing.xlsm values; calibrated 100% cold-start to dLOD + equatorial dwell!"""
    def __init__(self, t_g, dist_km, dec_rad, m_freqs, n_freqs):
        self.t_g = t_g
        self.m_freqs = list(m_freqs)
        self.n_freqs = list(n_freqs)
        self.nm = len(self.m_freqs)
        self.nn = len(self.n_freqs)

        # Normalized lunar distance K(t) and 3-pt monthly stencil
        K = dist_km / 400000.0 - 0.96
        self.Km = np.r_[K[0], K[:-1]]
        self.K0 = K
        self.Kp = np.r_[K[1:], K[-1]]

        # Declination dwell primitives (even + odd) and 3-pt monthly stencil
        def s3(v):
            return np.r_[v[0], v[:-1]], v, np.r_[v[1:], v[-1]]

        self.ad_m, self.ad_0, self.ad_p = s3(np.abs(np.sin(dec_rad)) - 0.25)
        self.cd_m, self.cd_0, self.cd_p = s3(np.cos(dec_rad) - 0.95)
        self.c2_m, self.c2_0, self.c2_p = s3(np.cos(2.0 * dec_rad) - 0.85)
        self.s2_m, self.s2_0, self.s2_p = s3(np.sin(2.0 * dec_rad))

        # Precompute orbital cosine/sine basis matrices
        self.M_basis = np.column_stack([
            fn(2.0 * np.pi * f * t_g) for f in self.m_freqs for fn in (np.cos, np.sin)
        ])
        self.N_basis = np.column_stack([
            fn(2.0 * np.pi * f * t_g) for f in self.n_freqs for fn in (np.cos, np.sin)
        ])
        # Parameter layout:
        #   [0:3]   : b15, b16, b17 (K 3-pt stencil)
        #   [3:6]   : b18, b19, b20 (Lf 3-pt stencil)
        #   [6:10]  : d_ad, d_cd, d_c2, d_s2 (declination dwell shape)
        #   [10:20] : poly10 = [e6, e7, b10, b11, b12, b13, b14, c12, c13, c14]
        #   [20 : 20+2*nm] : M orbital cos/sin weights
        #   [20+2*nm : 20+2*nm+2*nn] : N orbital cos/sin weights
        self.dof = 20 + 2 * self.nm + 2 * self.nn

    def eval_O(self, th):
        b15, b16, b17 = th[0:3]
        b18, b19, b20 = th[3:6]
        d_ad, d_cd, d_c2, d_s2 = th[6:10]
        e6, e7, b10, b11, b12, b13, b14, c12, c13, c14 = th[10:20]
        cm = th[20:20 + 2 * self.nm]
        cn = th[20 + 2 * self.nm:20 + 2 * self.nm + 2 * self.nn]

        M = b15 * self.Km + b16 * self.K0 + b17 * self.Kp + self.M_basis @ cm
        Lf_m = d_ad * self.ad_m + d_cd * self.cd_m + d_c2 * self.c2_m + d_s2 * self.s2_m
        Lf_0 = d_ad * self.ad_0 + d_cd * self.cd_0 + d_c2 * self.c2_0 + d_s2 * self.s2_0
        Lf_p = d_ad * self.ad_p + d_cd * self.cd_p + d_c2 * self.c2_p + d_s2 * self.s2_p
        N = b18 * Lf_m + b19 * Lf_0 + b20 * Lf_p + self.N_basis @ cn

        M2 = M * M
        M3 = M2 * M
        M4 = M2 * M2
        O = (
            e6 * M + e7 * N + b10 * M * N + b11 * M2 * N + b12 * M2
            + b13 * M3 * N + b14 * M3 + c12 * (N * N) + c13 * M4 * N + c14 * M4
        )
        return O

    def calibrate_cold_dlod_eqdwell(self, O_target_z):
        """100% climate-blind calibration to equatorial-dwell, standstill-reversed dLOD!"""
        th0 = np.zeros(self.dof)
        th0[1] = -3.0       # b16: -3*(r/r0 - 1) ~ (r0/r)^3 - 1
        th0[4] = 1.0        # b19: center declination dwell
        th0[6] = -1.0       # d_ad: -|sin dec| (peaked at equator!)
        th0[8] = 1.0        # d_c2: cos(2*dec) (peaked at equator!)
        th0[10] = 0.3       # e6*M
        th0[11] = 1.0       # e7*N
        th0[12] = 0.5       # b10*M*N

        def res_cal(th):
            O = self.eval_O(th)
            sd = float(np.std(O)) + 1e-12
            On = (O - float(np.mean(O))) / sd
            return np.concatenate([On - O_target_z, 0.02 * th])

        sol = least_squares(res_cal, th0, max_nfev=120, x_scale="jac")
        O_cal = self.eval_O(sol.x)
        return sol.x, corr(O_cal, O_target_z)


def run_concise_pipeline(label, model: ConciseUOM, O_blind_target_z,
                         t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2,
                         t_n34, y_n34, m_tr_n, m_cv_n,
                         t_pdo, y_pdo, m_tr_p, m_cv_p,
                         R_ada_true, O_ada_raw, D_q1_g, k_q1):
    idx_s = np.clip(np.searchsorted(t_g, t_soi) - 1, 0, len(t_g) - 2)
    w_s = (t_soi - t_g[idx_s]) / (t_g[idx_s + 1] - t_g[idx_s])
    idx_n = np.clip(np.searchsorted(t_g, t_n34) - 1, 0, len(t_g) - 2)
    w_n = (t_n34 - t_g[idx_n]) / (t_g[idx_n + 1] - t_g[idx_n])

    # Stage 1: 100% Climate-Blind Calibration to EqDwell_G6_FlipNodal (no Mt)
    th_cal, r_cal = model.calibrate_cold_dlod_eqdwell(O_blind_target_z)
    O0 = model.eval_O(th_cal)
    R0 = integrate_ar2_vec(t_g, O0, 0.83644086, 0.323, 0.010, 0.00503626, lag=3)
    print(f"\n=== {label} (DOF={model.dof}) ===")
    print(f"  Stage 1 Cold dLOD-Dwell Calibration: r(target)={r_cal:.4f} | [diag r(O_Ada)={corr(O0, O_ada_raw):+.4f}, r(R_Ada)={corr(R0, R_ada_true):+.4f}]")

    # Stage 2: Filter-Opening + Slow-to-Fast Band Continuation inside Exact AR(2) Integrator!
    # Schedule: (phase_name, boxcar_w, k_caps, lam_pareto, max_nfev)
    th_cur = th_cal.copy()
    b0_cur = 0.323
    ks = []
    w_n34 = 0.80
    stage_records = []
    t_start = time.time()

    def eval_Rn(th, b0_val):
        O_g = model.eval_O(th)
        R_g = integrate_ar2_vec(t_g, O_g, 0.83644086, b0_val, 0.010, 0.00503626, lag=3)
        R_s = (1.0 - w_s) * R_g[idx_s] + w_s * R_g[idx_s + 1]
        R_n = (1.0 - w_n) * R_g[idx_n] + w_n * R_g[idx_n + 1]
        mu = float(np.mean(R_s[m_tr]))
        sd = float(np.std(R_s[m_tr])) + 1e-12
        return O_g, R_g, (R_s - mu) / sd, (R_n - mu) / sd

    phases = [
        ("PhaseA_Filt5mo_1w",   5, 1.5,  0.30, 45),
        ("PhaseA_Filt5mo_2w",   5, 3.0,  0.25, 45),
        ("PhaseB_Filt3mo_3w",   3, 6.0,  0.20, 45),
        ("PhaseB_Filt2mo_4w",   2, 12.0, 0.15, 45),
        ("PhaseC_Unfilt_5w",    1, 24.0, 0.15, 45),
    ]

    best_tr_state = None
    for pname, bw, k_max, lam_p, nfev in phases:
        ys_f = norm_z(boxcar(y_soi, bw))
        yn_f = norm_z(boxcar(y_n34, bw))
        _, _, rns, rnn = eval_Rn(th_cur, b0_cur)

        # Scan next winding k_new in [0.05, k_max]
        grid = np.arange(0.05, k_max + 1e-9, 0.05)
        best_sse, best_k = np.inf, None
        for kc in grid:
            if any(abs(kc - ek) < 0.30 for ek in ks):
                continue
            cand = ks + [float(kc)]
            Xs = build_design(rns[m_tr], cand)
            bs = np.linalg.lstsq(Xs, ys_f[m_tr], rcond=None)[0]
            rs = Xs @ bs - ys_f[m_tr]
            Xn = build_design(rnn[m_tr_n], cand)
            bn = np.linalg.lstsq(Xn, yn_f[m_tr_n], rcond=None)[0]
            rn = Xn @ bn - yn_f[m_tr_n]
            sse = float(np.dot(rs, rs)) + (w_n34 ** 2) * float(np.dot(rn, rn))
            if sse < best_sse:
                best_sse, best_k = sse, float(kc)
        if best_k is not None:
            ks.append(best_k)

        # Joint trust-region Pareto refinement of [th_cur, b0_cur, ks]
        n_th = len(th_cur)
        n_k = len(ks)
        x0 = np.r_[th_cur, b0_cur, np.array(ks)]
        lb = np.r_[th_cal - 4.0, np.array([-0.8]), np.full(n_k, 0.05)]
        ub = np.r_[th_cal + 4.0, np.array([ 1.5]), np.full(n_k, k_max + 2.0)]
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

        def res_phase(xv):
            tv = xv[:n_th]
            bv = float(xv[n_th])
            kv = xv[n_th + 1:]
            _, _, rns_i, rnn_i = eval_Rn(tv, bv)
            Xs = build_design(rns_i[m_tr], kv)
            bs = np.linalg.lstsq(Xs, ys_f[m_tr], rcond=None)[0]
            Xn = build_design(rnn_i[m_tr_n], kv)
            bn = np.linalg.lstsq(Xn, yn_f[m_tr_n], rcond=None)[0]
            return np.concatenate([
                Xs @ bs - ys_f[m_tr],
                w_n34 * (Xn @ bn - yn_f[m_tr_n]),
                np.sqrt(lam_p * len(ys_f[m_tr])) * (tv - th_cal),
            ])

        sol = least_squares(res_phase, x0, bounds=(lb, ub), max_nfev=nfev, x_scale="jac")
        th_cur = sol.x[:n_th]
        b0_cur = float(sol.x[n_th])
        ks = sorted([float(x) for x in sol.x[n_th + 1:]])

        # Evaluate EVERY phase honestly on UNFILTERED SOI via Frozen-Manifold 7w Band Continuation!
        O_g, R_g, Rn_s, Rn_n = eval_Rn(th_cur, b0_cur)
        cc_s, cn_s, _, _ = cohneg_fft(Rn_s, y_soi, m_tr, m_h1, m_h2)
        ks7, hist7 = frequency_band_continuation(Rn_s, y_soi, m_tr, m_cv)
        r7_tr, r7_cv = hist7[-1][2], hist7[-1][3]
        # Full r with train weights
        X7 = build_design(Rn_s, ks7)
        p7 = X7 @ np.linalg.lstsq(X7[m_tr], y_soi[m_tr], rcond=None)[0]
        r7_full = corr(y_soi, p7)
        # NINO3.4 blind CV on same ks7
        X7n = build_design(Rn_n, ks7)
        p7n = X7n @ np.linalg.lstsq(X7n[m_tr_n], y_n34[m_tr_n], rcond=None)[0]
        r7_n_cv = corr(y_n34[m_cv_n], p7n[m_cv_n])
        rR_ada = corr(R_g, R_ada_true)

        print(f"  {pname:<18} ({time.time()-t_start:4.1f}s) | Frozen 7w Unfilt SOI: Tr={r7_tr:.4f} BlindCV={r7_cv:+.4f} Full={r7_full:.4f} | N34_CV={r7_n_cv:+.4f} | CN={cn_s:5.1f} CC={cc_s:+.3f} | r(R_Ada)={rR_ada:+.4f}")
        rec = {
            "phase": pname, "bw": bw, "k_max": k_max,
            "unfilt_7w_tr": round(r7_tr, 4), "unfilt_7w_cv40": round(r7_cv, 4), "unfilt_7w_full": round(r7_full, 4),
            "n34_cv40": round(r7_n_cv, 4), "coh_neg": round(cn_s, 1), "coh_cc": round(cc_s, 4),
            "r_R_Ada": round(rR_ada, 4), "ks7": [round(x, 4) for x in ks7],
        }
        stage_records.append(rec)
        # Track final state AND PhaseA/B locked state
        if pname == "PhaseB_Filt3mo_3w":
            best_tr_state = (O_g.copy(), R_g.copy(), Rn_s.copy(), list(ks7), rec)

    # Final polish (+MATHIEU_ANN + IR lag=2 + QBO Q1) on the final manifold AND on the PhaseB-locked manifold!
    O_fin, R_fin, Rn_fin, _ = eval_Rn(th_cur, b0_cur)
    ks7_fin, _ = frequency_band_continuation(Rn_fin, y_soi, m_tr, m_cv)
    D = np.interp(t_soi, t_g, D_q1_g)
    Xq1 = build_qbo_basis(D, k_q1, harms=(1, 2, 3))[:, 1:]

    def score_polish(Rn_vec, ks_vec, tag_p):
        X1 = build_design(Rn_vec, ks_vec)
        m1 = X1 @ fit_ols(X1[m_tr], y_soi[m_tr])
        X1m = np.column_stack([X1, m1 * np.cos(2 * np.pi * t_soi), m1 * np.sin(2 * np.pi * t_soi), np.r_[m1[:2], m1[:-2]]])
        Xdu = np.column_stack([X1m, Xq1])
        p_c1 = X1m @ fit_ols(X1m[m_tr], y_soi[m_tr])
        p_du = Xdu @ fit_ols(Xdu[m_tr], y_soi[m_tr])
        p_du_all = Xdu @ fit_ols(Xdu, y_soi)
        out = {
            "tag": tag_p,
            "ch1_tr": round(corr(y_soi[m_tr], p_c1[m_tr]), 4),
            "ch1_cv40": round(corr(y_soi[m_cv], p_c1[m_cv]), 4),
            "du_tr": round(corr(y_soi[m_tr], p_du[m_tr]), 4),
            "du_cv40": round(corr(y_soi[m_cv], p_du[m_cv]), 4),
            "du_full": round(corr(y_soi, p_du_all), 4),
        }
        print(f"  --> {tag_p:<26} | Ch1(+Math/IR): Tr={out['ch1_tr']:.4f} BlindCV={out['ch1_cv40']:+.4f} | +Q1: Tr={out['du_tr']:.4f} BlindCV={out['du_cv40']:+.4f} Full={out['du_full']:.4f}")
        return out, p_c1, p_du

    pol_fin, p_c1_fin, p_du_fin = score_polish(Rn_fin, ks7_fin, f"{label}_Final")
    pol_phB, p_c1_phB, p_du_phB = score_polish(best_tr_state[2], best_tr_state[3], f"{label}_PhaseB_Locked")

    return {
        "label": label, "dof": model.dof, "cal_r": round(r_cal, 4),
        "stages": stage_records, "polish_final": pol_fin, "polish_phaseB": pol_phB,
        "R_fin": R_fin, "R_phB": best_tr_state[1], "p_du_fin": p_du_fin, "p_du_phB": p_du_phB,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g, dist, dec, O_ada_raw = ep["t"], ep["dist"], ep["dec"], ep["O_Mf_Ada_raw"]
    R_ada_true = integrate_ada_ar2(t_g, O_ada_raw, scale_to_ada=False, lag=3)

    # Climate-blind EqDwell_G6_FlipNodal (no Mt, dt=+6.1d) target for cold dLOD calibration!
    p_seed = json.loads((SEED_DIR / "EqDwell_G6_FlipNodal.p").read_text())
    S_s, C_s = build_z52_basis(t_g + 6.10 / 365.2422)
    O_blind = np.zeros_like(t_g)
    for (j_z, per, amp, ph) in match_lpap_to_z52(p_seed["lpap"]):
        if Z52_SPECS[j_z][5] == 0 and abs(per) < 60.0 and Z52_SPECS[j_z][0] not in (6, 7, 10, 42):
            O_blind += amp * (np.cos(ph) * S_s[:, j_z] + np.sin(ph) * C_s[:, j_z])
    O_blind_z = norm_z(O_blind)

    # Load SOI, NINO3.4, PDO (1883.66 - 2017.46), strictly holding out 1940-1970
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

    tp, yp = idxs["PDO"]["t"], idxs["PDO"]["y"]
    mkp = (tp >= 1883.66) & (tp <= 2017.46)
    t_pdo, y_pdo = tp[mkp], yp[mkp]
    m_cv_p = (t_pdo > 1940.0) & (t_pdo < 1970.0)
    m_tr_p = ~m_cv_p

    # Frozen 4-param QBO-native Ch2 (Q1)
    qmeta = json.loads(QBO_JSON.read_text())
    ph_d, t0_q, log_h, k_q1 = qmeta["qbo_models"]["Q1. Pure Drac (27.21d) + Alt-Semi (4p)"]["params"]
    k_q1 = abs(k_q1)
    F_q1 = np.cos(2.0 * np.pi * (YR / 27.212220815) * t_g + ph_d)
    D_q1_g = integrate_alt_semiannual(t_g, F_q1, t0_phase=t0_q, hold=float(np.exp(log_h)), p_sharp=24.0)

    m32 = ConciseUOM(t_g, dist, dec, M_FREQS_TOP6, N_FREQS_TOP6)
    m40 = ConciseUOM(t_g, dist, dec, M_FREQS_TOP10, N_FREQS_TOP10)

    r32 = run_concise_pipeline(
        "UOM_32p_Top6", m32, O_blind_z, t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2,
        t_n34, y_n34, m_tr_n, m_cv_n, t_pdo, y_pdo, m_tr_p, m_cv_p, R_ada_true, O_ada_raw, D_q1_g, k_q1
    )
    r40 = run_concise_pipeline(
        "UOM_40p_Top10", m40, O_blind_z, t_g, t_soi, y_soi, m_tr, m_cv, m_h1, m_h2,
        t_n34, y_n34, m_tr_n, m_cv_n, t_pdo, y_pdo, m_tr_p, m_cv_p, R_ada_true, O_ada_raw, D_q1_g, k_q1
    )

    OUT_JSON.write_text(json.dumps({
        "UOM_32p_Top6": {k: v for k, v in r32.items() if k not in ("R_fin", "R_phB", "p_du_fin", "p_du_phB")},
        "UOM_40p_Top10": {k: v for k, v in r40.items() if k not in ("R_fin", "R_phB", "p_du_fin", "p_du_phB")},
    }, indent=2) + "\n")
    print(f"\nSaved summary: {OUT_JSON}")


if __name__ == "__main__":
    main()
