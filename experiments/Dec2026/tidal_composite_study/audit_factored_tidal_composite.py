#!/usr/bin/env python3
"""
Factored Primary-Carrier Composite of the 16 Explicit MEEUS_NA Sinusoids (32 params -> 15..24 params)
=====================================================================================================
Instead of pruning primary tides (which broke W7 lock and widened the overfit gap in T2),
we exploit the exact astronomical sideband structure of all 16 explicit sinusoids:
  - Fast carriers:  Mm (13.255 cpy), Mf (26.736 cpy), Trop = Mm+p (13.368 cpy)
  - Slow modulators: Lunar Node N (0.05376 cpy, 18.60 yr) and Perigee p (0.11299 cpy, 8.85 yr)
  - Every single one of the 16 sinusoids is an exact sideband/harmonic of (Mm, Mf, N, p):
      M (7 sins, 14p): Mm, Mm-N, Mm+N, Mm-p, 2Mm, p, 2p
      N (7 sins, 14p): Mf, Mf+2N, Trop(Mm+p), Drac(Mm+p+N), Evect(Mm+2p), N, 2N
      O (2 sins,  4p): Mf'(Mf+N), Mt(Mf+Mm)

Tests 4 physically factored composites inside the Exact Ada AR(2) integrator via Levenberg-Marquardt,
evaluating BOTH Full-Span SOI and Strict Blind CV (1940-1970 excluded from LM & OLS) + Blind NINO34 CV.
"""
import json
import time
import numpy as np
from scipy.optimize import least_squares

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices
)
from audit_meeus_polynomial_reduction import (
    eval_components, eval_ephem_mn, eval_meeus_poly
)
from reopt_compact_meeus_inside_integrator import make_integrator_fast, eval_soi_and_nino34

OUT_JSON = STUDY_DIR / "factored_tidal_composite_summary.json"


def modulated_carrier(w_c, ph_c, env, pm=0.0):
    """Evaluate an AM/FM modulated carrier: env * cos(w_c + ph_c + pm)."""
    return env * np.cos(w_c + ph_c + pm)


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t, dist, dec = ep["t"], ep["dist"], ep["dec"]
    c = np.array(ep["p_ada"]["meeus_c"], dtype=float)
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k = [float(r[0]) for r in ada_w["k_amp_phase"]]
    run_ar2 = make_integrator_fast(t)

    comp = eval_components(t, dist, dec, c)
    O_full = comp["O"]
    R_ref = run_ar2(O_full)
    m_i = (t >= 1883.66) & (t <= 2017.46)
    m_tr = m_i & ~((t > 1940.0) & (t < 1970.0))

    step = 1.0 / 12.0
    pi2 = 2.0 * np.pi
    bg_def = 0.323359050043178
    Km, K0, Kp = comp["K"]
    dm, d0, dp = np.interp(t - step, t, dec), dec, np.interp(t + step, t, dec)

    # Exact astronomical fundamental frequencies (cpy) from src/gem-zonal.adb
    f_Mm = 13.255069183153262
    f_Mf = 26.736109317630238
    f_N  = 0.05376296444961146
    f_p  = 0.1129854756618563
    assert abs((f_Mm + f_p) - 13.368054658815119) < 1e-12      # Trop
    assert abs((f_Mm + 2 * f_p) - 13.481040134476975) < 1e-12  # Evect
    assert abs((f_Mm + f_p + f_N) - 13.421817623264731) < 1e-12  # Drac
    assert abs((f_Mf + f_N) - 26.789872282079852) < 1e-12      # Mf'
    assert abs((f_Mf + f_Mm) - 39.9911785007835) < 1e-11       # Mt

    w_Mm, w_Mf, w_N, w_p = pi2 * f_Mm * t, pi2 * f_Mf * t, pi2 * f_N * t, pi2 * f_p * t

    def ext_pair(q):
        """External O-channel sinusoids: Mf' (Mf+N) and Mt (Mf+Mm)."""
        a_mfp, ph_mfp, a_mt, ph_mt = q
        return a_mfp * np.cos(w_Mf + w_N + ph_mfp) + a_mt * np.cos(w_Mf + w_Mm + ph_mt)

    print("=== ASTRONOMICAL SIDEBAND FACTORIZATION AUDIT OF THE 16 EXPLICIT SINUSOIDS ===")
    print("  1. Mm Nodal Triplet in M  : Mm={:+.4f} (ph={:+.2f}), Mm+N={:+.4f} (ph={:+.2f}), Mm-N={:+.4f} (ph={:+.2f})".format(
        c[21], c[22], c[25], c[26], c[23], c[24]))
    print("  2. Mm Perigee/Harm in M   : Mm-p={:+.4f}, 2Mm={:+.4f}, p={:+.4f}, 2p={:+.4f}".format(
        c[31], c[29], c[27], c[33]))
    print("  3. Mf Nodal Triplet (N,O) : Mf={:+.4f} (N), Mf'={:+.4f} (O!), Mf+2N={:+.4f} (N)".format(
        c[37], c[47], c[41]))
    print("  4. Trop/Evect/Drac in N   : Trop(Mm+p)={:+.4f}, Evect(Mm+2p)={:+.4f}, Drac(Mm+p+N)={:+.4f}".format(
        c[45], c[43], c[51]))
    print("  5. Nodal Baseband in N    : N(18.6y)={:+.4f}, 2N(9.3y)={:+.4f} | Beat in O: Mt(Mf+Mm)={:+.4f}\n".format(
        c[35], c[39], c[49]))

    # --- Reusable carrier/modulation blocks ---
    def M_fact8(q):
        a0, ph0, mN, psN, bN, mp, psp, a2 = q
        env = a0 + mN * np.cos(w_N + psN) + mp * np.cos(w_p + psp)
        return modulated_carrier(w_Mm, ph0, env, bN * np.sin(w_N + psN)) + a2 * np.cos(2.0 * (w_Mm + ph0))

    def M_fact10(q):
        return M_fact8(q[:8]) + q[8] * np.cos(w_p + q[9])

    def N_fact8(q):
        aTr, phTr, mp, psp, bp, aN, a2N, phN = q
        tr_mod = modulated_carrier(w_Mm + w_p, phTr, aTr + mp * np.cos(w_p + psp), bp * np.sin(w_p + psp))
        return tr_mod + aN * np.cos(w_N + phN) + a2N * np.cos(2.0 * (w_N + phN))

    def N_fact10(q):
        aTr, phTr, mp, psp, bp, aN, phN, a2N, ph2N, aMf = q
        tr_mod = modulated_carrier(w_Mm + w_p, phTr, aTr + mp * np.cos(w_p + psp), bp * np.sin(w_p + psp))
        return tr_mod + aN * np.cos(w_N + phN) + a2N * np.cos(2.0 * w_N + ph2N) + aMf * np.cos(w_Mf + phTr)

    def prefit_block(label, fn, q0, target, max_nfev=400):
        res = least_squares(lambda q: fn(q)[m_i] - target[m_i], q0, method="trf", max_nfev=max_nfev)
        print(f"  Static fit {label:32s}: r = {corr(fn(res.x)[m_i], target[m_i]):.5f}")
        return res.x

    M_sins_ref = sum(comp["M_sins"].values())
    N_sins_ref = sum(comp["N_sins"].values())

    q_mf8  = prefit_block("M_fact8 (8p vs 14p) to M_sins",  M_fact8,  [0.2, 0.0, 0.7, 0.0, 0.5, 0.15, 0.0, 0.12], M_sins_ref, 400)
    q_mf10 = prefit_block("M_fact10 (10p vs 14p) to M_sins", M_fact10, list(q_mf8) + [-0.06, 3.19], M_sins_ref, 400)
    q_nf8  = prefit_block("N_fact8 (8p vs 14p) to N_sins",  N_fact8,  [-2.0, 0.0, 10.0, 0.0, 1.0, 1.15, -4.46, -0.53], N_sins_ref, 500)
    q_nf10 = prefit_block(
        "N_fact10 (10p vs 14p) to N_sins", N_fact10,
        [q_nf8[0], q_nf8[1], q_nf8[2], q_nf8[3], q_nf8[4], c[35], c[36], c[39], c[40], c[37]],
        N_sins_ref, 500
    )

    p_ep0, p_poly0 = list(c[10:21]), list(c[0:10])
    ext0 = [c[47], c[48], c[49], c[50]]

    def make_builder(mod0, mod_fn):
        """Parameterized builder factory owning the shared [ephem(11) | mod(n) | poly(10) | bg(1)] layout."""
        n_mod = len(mod0)
        i_poly = 11 + n_mod
        i_bg = i_poly + 10

        def build(p):
            M_e, N_e, _ = eval_ephem_mn(Km, K0, Kp, dm, d0, dp, p[:11])
            M, N, O_ext = mod_fn(p[11:i_poly], M_e, N_e)
            O = eval_meeus_poly(M, N, p[i_poly:i_bg]) + O_ext
            return O, p[i_bg]

        p0 = np.concatenate([p_ep0, mod0, p_poly0, [bg_def]])
        return build, p0, n_mod

    # Distinct modulation hypotheses (F1, F2: additive carriers; F3, F4: multiplicative ephemeris envelopes)
    def mod_F1(q, M_e, N_e):
        return M_e + M_fact8(q[:8]), N_e + N_fact8(q[8:16]), ext_pair(q[16:20])

    def mod_F2(q, M_e, N_e):
        return M_e + M_fact10(q[:10]), N_e + N_fact10(q[10:20]), ext_pair(q[20:24])

    def mod_F3(q, M_e, N_e):
        # Pure multiplicative slow (N, p) envelopes on raw M_e and N_e + nodal baseband (N, 2N) + (Mf', Mt)
        mN, pmN, mp, pmp, nN, pnN, np_, pnp, aN, phN, a2N, ph2N = q[:12]
        M = M_e * (1.0 + mN * np.cos(w_N + pmN) + mp * np.cos(w_p + pmp))
        N = N_e * (1.0 + nN * np.cos(w_N + pnN) + np_ * np.cos(w_p + pnp)) + aN * np.cos(w_N + phN) + a2N * np.cos(2.0 * w_N + ph2N)
        return M, N, ext_pair(q[12:16])

    def mod_F4(q, M_e, N_e):
        # Hybrid: multiplicative N-env on M_e + AM/FM Mm carrier + multiplicative p-env on N_e + (N, 2N) + (Mf', Mt) [15 mod params]
        mN, pmN, amm, phmm, bN, np_, pnp, aN, phN, a2N, ph2N = q[:11]
        M = M_e * (1.0 + mN * np.cos(w_N + pmN)) + modulated_carrier(w_Mm, phmm, amm, bN * np.sin(w_N + pmN))
        N = N_e * (1.0 + np_ * np.cos(w_p + pnp)) + aN * np.cos(w_N + phN) + a2N * np.cos(2.0 * w_N + ph2N)
        return M, N, ext_pair(q[11:15])

    b_F2, p0_F2, n_F2 = make_builder(list(q_mf10) + list(q_nf10) + ext0, mod_F2)
    b_F1, p0_F1, n_F1 = make_builder(list(q_mf8) + list(q_nf8) + ext0, mod_F1)
    b_F3, p0_F3, n_F3 = make_builder([0.05, 0.0, 0.05, 0.0, 0.05, 0.0, 0.15, 0.0, c[35], c[36], c[39], c[40]] + ext0, mod_F3)
    b_F4, p0_F4, n_F4 = make_builder([0.05, 0.0, 0.4, 0.0, 0.5, 0.15, 0.0, c[35], c[36], c[39], c[40]] + ext0, mod_F4)

    def fit_and_integrate(builder, p0, mask):
        res = least_squares(
            lambda p: run_ar2(*builder(p))[mask] - R_ref[mask],
            p0, method="trf", ftol=1e-10, xtol=1e-10, max_nfev=150,
        )
        return run_ar2(*builder(res.x))

    specs = [
        ("F0. Exact Ada MEEUS_NA (16 flat sins = 32p)", None, None, 32),
        ("F2. Factored Primary Carriers (24p mod/sin)", b_F2, p0_F2, n_F2),
        ("F1. Compact Factored Carriers (20p mod/sin)", b_F1, p0_F1, n_F1),
        ("F3. Ephem (N,p)-Envelope Mod (16p mod/sin)",  b_F3, p0_F3, n_F3),
        ("F4. Hybrid Ephem+Carrier Mod (15p mod/sin)",  b_F4, p0_F4, n_F4),
    ]

    print(f"\n{'Factored Composite Model':45s} | {'Tidal':>5s} {'Free':>4s} {'Mod':>3s} | {'r(R)':>8s} {'rms_dR':>7s} | {'SOI Full':>8s} | {'Blind SOI CV':>12s} | {'Blind Ni34 CV':>13s} | {'s':>4s}")
    print("-" * 126)

    rows = []
    for name, bfn, p0, sin_dof in specs:
        t0 = time.time()
        tidal_dof = 21 + sin_dof
        n_free = 0 if p0 is None else len(p0)
        if bfn is None:
            Rf, Rc = R_ref, R_ref
        else:
            Rf = fit_and_integrate(bfn, p0, m_i)
            Rc = fit_and_integrate(bfn, p0, m_tr)
        ev_f = eval_soi_and_nino34(t, Rf, idxs, ada_k)
        ev_c = eval_soi_and_nino34(t, Rc, idxs, ada_k)
        r_R = corr(Rf[m_i], R_ref[m_i])
        rms_dR = float(np.sqrt(np.mean((Rf[m_i] - R_ref[m_i]) ** 2)))
        dt = time.time() - t0
        row = {
            "name": name,
            "tidal_dof": tidal_dof,
            "n_free": n_free,
            "sin_dof": sin_dof,
            "r_R": round(r_R, 6),
            "rms_dR": round(rms_dR, 5),
            "soi_full_r": round(ev_f["SOI"]["full_r"], 4),
            "blind_soi_tr": round(ev_c["SOI"]["tr_r"], 4),
            "blind_soi_cv40": round(ev_c["SOI"]["cv40_r"], 4),
            "blind_nino34_cv40": round(ev_c["NINO34"]["cv40_r"], 4),
            "elapsed_s": round(dt, 1),
        }
        rows.append(row)
        print(f"{name:45s} | {tidal_dof:5d} {n_free:4d} {sin_dof:3d} | {r_R:8.6f} {rms_dR:7.5f} | {row['soi_full_r']:8.4f} | "
              f"{row['blind_soi_cv40']:12.4f} | {row['blind_nino34_cv40']:13.4f} | {dt:4.1f}")

    OUT_JSON.write_text(json.dumps({"factored_composites": rows}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
