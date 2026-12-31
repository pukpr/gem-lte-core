#!/usr/bin/env python3
"""
Levenberg-Marquardt Inside-Integrator Re-Optimization of Compact MEEUS_NA Forms
===============================================================================
Uses exact Gauss-Newton / Levenberg-Marquardt (scipy.optimize.least_squares) inside the
Exact Ada AR(2) integrator to trace the true Pareto frontier of MEEUS_NA parsimony:
  - Polynomial refactoring (10-param degree-5 -> 8p sign-matched rational, 7p rational, 4p Lorentzian)
  - Sinusoid pruning (16 explicit sinusoids -> Top 10, Top 8, Top 6, Top 4, Top 2, 0)
  - Joint compact models (e.g. 25p = Ephem + Top-4 sins + 8p rational poly; 20p = Ephem + Top-3 + 4p Lorentzian)
Evaluated BOTH on:
  1. Full-span SOI (1883.7-2017.4, N=1606)
  2. Strict Blind CV (1940-1970 excluded from BOTH LM manifold-lock and winding OLS; NINO34 100% blind)
"""
import json
import time
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import (
    STUDY_DIR, ADA_DIR, corr, load_ephemeris_grid, load_all_climate_indices, build_winding_X
)
from audit_meeus_polynomial_reduction import eval_components
from reopt_compact_meeus_inside_integrator import make_integrator_fast, eval_soi_and_nino34

OUT_JSON = STUDY_DIR / "reopt_compact_meeus_summary.json"
OUT_PNG = STUDY_DIR / "reopt_compact_meeus_inside_integrator.png"

# Ranked sinusoids from integrated RMS(dR) audit (most important first):
# Each tuple: (name, channel 'M'/'N'/'O', freq_cpy, c_amp_idx, c_ph_idx)
SIN_SPECS = [
    ("Mf'",    "O", 26.789872282079852, 47, 48),
    ("Evect",  "N", 13.481040134476975, 43, 44),
    ("Mm+N",   "M", 13.308832147602875, 25, 26),
    ("2N",     "N", 0.10752592889922293, 39, 40),
    ("Mm-N",   "M", 13.201306218703648, 23, 24),
    ("N",      "N", 0.05376296444961146, 35, 36),
    ("2Mm",    "M", 26.510138366306524, 29, 30),
    ("Mt",     "O", 39.9911785007835,   49, 50),
    ("Mm",     "M", 13.255069183153262, 21, 22),
    ("Mf",     "N", 26.736109317630238, 37, 38),
    ("Trop",   "N", 13.368054658815119, 45, 46),
    ("Mm-P",   "M", 13.142083707491405, 31, 32),
    ("2Perig", "M", 0.2259709513237126, 33, 34),
    ("Perig",  "M", 0.1129854756618563, 27, 28),
    ("Drac",   "N", 13.421817623264731, 51, 52),
    ("Mf+2N",  "N", 26.843635246529463, 41, 42),
]


def main():
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t, dist, dec = ep["t"], ep["dist"], ep["dec"]
    c = ep["p_ada"]["meeus_c"]
    ada_w = json.loads((ADA_DIR / "extrap_1877_2026/run_fwd/lt.exe.windings.json").read_text())
    ada_k = [float(r[0]) for r in ada_w["k_amp_phase"]]
    run_ar2 = make_integrator_fast(t)

    comp = eval_components(t, dist, dec, c)
    O_full = comp["O"]
    R_ref = run_ar2(O_full)
    ev_ref = eval_soi_and_nino34(t, R_ref, idxs, ada_k)
    m_i = (t >= 1883.66) & (t <= 2017.46)
    m_tr = m_i & ~((t > 1940.0) & (t < 1970.0))

    step = 1.0 / 12.0
    pi2 = 2.0 * np.pi
    e10 = 0.2551627586257417
    bg_def = 0.323359050043178
    R0_def = 2.78123755554501
    Km, K0, Kp = comp["K"]
    dm = np.interp(t - step, t, dec)
    d0 = dec
    dp = np.interp(t + step, t, dec)

    # Precompute (cos, sin) basis for all 16 sinusoids
    sin_basis = {}
    for sname, ch, freq, ia, ip in SIN_SPECS:
        sin_basis[sname] = (np.cos(pi2 * freq * t), np.sin(pi2 * freq * t))

    def ap_to_cs(amp, ph):
        return amp * np.cos(ph), -amp * np.sin(ph)

    def make_model(poly_mode, n_sins, allow_bg=False):
        """
        Build parameterized (builder_fn, p0, dof) for any (poly_mode, n_sins):
          poly_mode:
            'exact10'  : original 10-param degree-5 polynomial
            'rat8'     : 8-param sign-matched rational:
                         e6*M + e7*N/(1+a1*M^2) + b10*M*N*exp(a2*M^2) + b12*M^2 + c14*M^4 + c12*N^2
            'rat6'     : 6-param unified radial + M^2 + N^2:
                         (e6*M + b12*M^2 + (e7 + b10*M)*N)/(1 + a*M^2) + c12*N^2
            'lor4'     : 4-param Lorentzian radial damping window:
                         e6*M + (e7 + b10*M)*N / (1 + a*M^2)
        """
        active_sins = SIN_SPECS[:n_sins]
        # Ephemeris params: 11 (b15..b25)
        p_ephem0 = list(c[10:21])
        # Sinusoid params: 2 * n_sins (cos, sin weights)
        p_sin0 = []
        for sname, ch, freq, ia, ip in active_sins:
            ac, as_ = ap_to_cs(c[ia], c[ip])
            p_sin0.extend([ac, as_])

        if poly_mode == "exact10":
            p_poly0 = list(c[0:10])
        elif poly_mode == "rat8":
            p_poly0 = [c[0], c[1], c[2], 0.013, 0.025, c[4], c[9], c[7]]
        elif poly_mode == "rat6":
            p_poly0 = [c[0], c[1], c[2], 0.015, c[4], c[7]]
        elif poly_mode == "lor4":
            p_poly0 = [c[0], c[1], c[2], 0.015]
        else:
            raise ValueError(poly_mode)

        p0 = np.array(p_ephem0 + p_sin0 + p_poly0 + ([bg_def] if allow_bg else []), dtype=float)
        n_ep = 11
        n_sp = 2 * n_sins
        n_pp = len(p_poly0)
        dof = n_ep + n_sp + n_pp

        def builder(p):
            b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25 = p[:11]
            M = Km * b15 + K0 * b16 + Kp * b17
            Lm = (np.abs(np.sin(dm)) - e10) * b21 + np.cos(dm + b23) * b22 + np.cos(2.0 * dm + b25) * b24
            L0 = (np.abs(np.sin(d0)) - e10) * b21 + np.cos(d0 + b23) * b22 + np.cos(2.0 * d0 + b25) * b24
            Lp = (np.abs(np.sin(dp)) - e10) * b21 + np.cos(dp + b23) * b22 + np.cos(2.0 * dp + b25) * b24
            N = b18 * Lm + b19 * L0 + b20 * Lp
            O_ext = np.zeros_like(M)

            off = n_ep
            for sname, ch, freq, ia, ip in active_sins:
                ac, as_ = p[off], p[off + 1]
                off += 2
                cb, sb = sin_basis[sname]
                term = ac * cb + as_ * sb
                if ch == "M":
                    M = M + term
                elif ch == "N":
                    N = N + term
                else:
                    O_ext = O_ext + term

            pp = p[off:off + n_pp]
            bg = p[off + n_pp] if allow_bg else bg_def
            M2 = M * M
            if poly_mode == "exact10":
                e6, e7, b10, b11, b12, b13, b14, c12, c13, c14 = pp
                M3 = M2 * M
                M4 = M2 * M2
                O = (c12 * (N * N) + c14 * M4 + c13 * M4 * N + b14 * M3 + b13 * M3 * N
                     + b12 * M2 + b11 * M2 * N + b10 * M * N + e6 * M + e7 * N + O_ext)
            elif poly_mode == "rat8":
                e6, e7, b10, a1, a2, b12, c14, c12 = pp
                O = (e6 * M + e7 * N / (1.0 + np.abs(a1) * M2)
                     + b10 * M * N * np.exp(np.clip(a2 * M2, -4.0, 4.0))
                     + b12 * M2 + c14 * (M2 * M2) + c12 * (N * N) + O_ext)
            elif poly_mode == "rat6":
                e6, e7, b10, a1, b12, c12 = pp
                O = (e6 * M + b12 * M2 + (e7 + b10 * M) * N) / (1.0 + np.abs(a1) * M2) + c12 * (N * N) + O_ext
            elif poly_mode == "lor4":
                e6, e7, b10, a1 = pp
                O = e6 * M + (e7 + b10 * M) * N / (1.0 + np.abs(a1) * M2) + O_ext
            return O, bg

        return builder, p0, dof

    specs = [
        ("M0. Exact Ada MEEUS_NA (10p poly + 16 sins)", "exact10", 16, False),
        ("M1. Sign-Matched 8p Rational + 16 sins",      "rat8",    16, True),
        ("M2. Unified 6p Radial+N^2 + 16 sins",         "rat6",    16, True),
        ("M3. 4p Lorentzian Window + 16 sins",          "lor4",    16, True),
        ("M4. Exact 10p Poly + Top-10 sins",            "exact10", 10, True),
        ("M5. Exact 10p Poly + Top-8 sins",             "exact10",  8, True),
        ("M6. Exact 10p Poly + Top-6 sins",             "exact10",  6, True),
        ("M7. Exact 10p Poly + Top-4 sins",             "exact10",  4, True),
        ("M8. Sign-Matched 8p Rat + Top-8 sins",        "rat8",     8, True),
        ("M9. Sign-Matched 8p Rat + Top-4 sins",        "rat8",     4, True),
        ("M10. 4p Lorentzian + Top-4 sins (23p)",       "lor4",     4, True),
        ("M11. Exact 10p Poly + ZERO sins (21p)",       "exact10",  0, True),
        ("M12. 4p Lorentzian + ZERO sins (15p)",        "lor4",     0, True),
    ]

    print(f"{'Model':44s} | {'DOF':>3s} | {'r(R)':>8s} {'rms_dR':>7s} | {'SOI Full':>8s} | {'Blind SOI CV':>12s} | {'Blind Ni34 CV':>13s} | {'s':>4s}")
    print("-" * 116)

    rows = []
    saved_curves = {}
    for label, pmode, ns, abg in specs:
        t0 = time.time()
        builder, p0, dof = make_model(pmode, ns, allow_bg=abg)
        if label.startswith("M0."):
            R_full_opt = R_ref
            R_cv_opt = R_ref
        else:
            # Full-span LM inside integrator
            res_f = least_squares(lambda p: run_ar2(*builder(p))[m_i] - R_ref[m_i], p0,
                                  method="trf", ftol=1e-10, xtol=1e-10, max_nfev=120)
            R_full_opt = run_ar2(*builder(res_f.x))
            # Strict Blind-CV LM inside integrator (1940-1970 NEVER SEEN!)
            res_c = least_squares(lambda p: run_ar2(*builder(p))[m_tr] - R_ref[m_tr], p0,
                                  method="trf", ftol=1e-10, xtol=1e-10, max_nfev=120)
            R_cv_opt = run_ar2(*builder(res_c.x))

        ev_f = eval_soi_and_nino34(t, R_full_opt, idxs, ada_k)
        ev_c = eval_soi_and_nino34(t, R_cv_opt, idxs, ada_k)
        r_R = corr(R_full_opt[m_i], R_ref[m_i])
        rms_dR = float(np.sqrt(np.mean((R_full_opt[m_i] - R_ref[m_i]) ** 2)))
        dt = time.time() - t0
        row = {
            "name": label,
            "poly_mode": pmode,
            "n_sins": ns,
            "dof": dof,
            "r_R": round(r_R, 6),
            "rms_dR": round(rms_dR, 5),
            "soi_full_r": round(ev_f["SOI"]["full_r"], 4),
            "soi_full_cv40": round(ev_f["SOI"]["cv40_r"], 4),
            "blind_soi_tr": round(ev_c["SOI"]["tr_r"], 4),
            "blind_soi_cv40": round(ev_c["SOI"]["cv40_r"], 4),
            "blind_nino34_cv40": round(ev_c["NINO34"]["cv40_r"], 4),
            "elapsed_s": round(dt, 1),
        }
        rows.append(row)
        print(f"{label:44s} | {dof:3d} | {r_R:8.6f} {rms_dR:7.5f} | {row['soi_full_r']:8.4f} | "
              f"{row['blind_soi_cv40']:12.4f} | {row['blind_nino34_cv40']:13.4f} | {dt:4.1f}")
        if label[:3] in ("M0.", "M1.", "M3.", "M5.", "M7.", "M9.", "M11"):
            saved_curves[label[:3]] = (label, dof, R_full_opt, ev_f, ev_c, row)

    OUT_JSON.write_text(json.dumps({"pareto_models": rows}, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1883.7-2017.4 Interval) ---
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.15], hspace=0.38, wspace=0.22,
                          left=0.065, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "MEEUS_NA Inside-Integrator Re-Optimization (Levenberg-Marquardt): Polynomial Refactoring & Sinusoid Pruning Pareto Frontier",
        fontsize=12.8, fontweight="bold"
    )

    # Panel A (Top-Left): Pareto Frontier — SOI Full & Strict Blind CV vs Tidal DOF
    axA = fig.add_subplot(gs[0, 0])
    # Separate Exact-Poly curve vs Refactored-Poly points
    exact_rows = sorted([r for r in rows if r["poly_mode"] == "exact10"], key=lambda r: r["dof"])
    rat8_rows = sorted([r for r in rows if r["poly_mode"] == "rat8"], key=lambda r: r["dof"])
    lor4_rows = sorted([r for r in rows if r["poly_mode"] in ("lor4", "rat6")], key=lambda r: r["dof"])

    axA.plot([r["dof"] for r in exact_rows], [r["soi_full_r"] for r in exact_rows],
             "o-", color="#d62728", lw=2.0, ms=6, label="Exact 10p Poly (prune sins) — SOI Full")
    axA.plot([r["dof"] for r in exact_rows], [r["blind_soi_cv40"] for r in exact_rows],
             "s--", color="#d62728", lw=1.4, ms=5, alpha=0.8, label="Exact 10p Poly — Strict Blind SOI CV")
    axA.plot([r["dof"] for r in exact_rows], [r["blind_nino34_cv40"] for r in exact_rows],
             "^:", color="#1f5aa6", lw=1.5, ms=5.5, label="Exact 10p Poly — Blind NINO34 CV")
    axA.scatter([r["dof"] for r in rat8_rows], [r["soi_full_r"] for r in rat8_rows],
                marker="D", s=58, color="#2ca02c", zorder=5, label="Sign-Matched 8p Rational Poly (SOI Full)")
    axA.scatter([r["dof"] for r in lor4_rows], [r["soi_full_r"] for r in lor4_rows],
                marker="X", s=64, color="#ff7f0e", zorder=5, label="4p/6p Lorentzian Radial Poly (SOI Full)")
    axA.set_xlabel("Tidal Factor Parameter Count (DOF)")
    axA.set_ylabel("Correlation r")
    axA.set_xlim(12, 56)
    axA.set_ylim(0.10, 0.82)
    axA.set_title("A. Parsimony Pareto Frontier (LM Re-Optimized Inside AR(2) Integrator)", fontsize=9.8, loc="left")
    axA.legend(loc="lower right", fontsize=7.4, framealpha=0.93)
    axA.grid(True, alpha=0.25)

    # Panel B (Top-Right): The FM Phase-Cliff Law — SOI Skill vs Integrated Manifold Error RMS(dR)
    axB = fig.add_subplot(gs[0, 1])
    rms_vals = np.array([max(r["rms_dR"], 1e-4) for r in rows])
    axB.semilogx(rms_vals, [r["soi_full_r"] for r in rows], "o", color="#d62728", ms=7, label="SOI Full r (1883–2017)")
    axB.semilogx(rms_vals, [r["blind_soi_cv40"] for r in rows], "s", color="#ff7f0e", ms=6, label="Strict Blind SOI CV (1940–70)")
    axB.semilogx(rms_vals, [r["blind_nino34_cv40"] for r in rows], "^", color="#1f5aa6", ms=6, label="Blind NINO34 CV (1940–70)")
    axB.axvline(0.0109, color="#333333", ls="--", lw=1.0, label="W7 half-cycle ΔR = 0.0109 (k₇=45.8)")
    axB.axvline(0.0230, color="#666666", ls=":", lw=1.0, label="W4/W6 half-cycle ΔR = 0.023 (k≈21.5)")
    for r in rows:
        if r["name"][:3] in ("M1.", "M3.", "M5.", "M7.", "M9.", "M11"):
            axB.annotate(r["name"].split(".")[0] + f"({r['dof']}p)", (max(r["rms_dR"], 1e-4), r["soi_full_r"]),
                         xytext=(4, 4), textcoords="offset points", fontsize=7.2)
    axB.set_xlabel("Integrated Manifold Error RMS(R_compact − R_SOI) [log scale]")
    axB.set_ylabel("Downstream Correlation r")
    axB.set_ylim(0.10, 0.82)
    axB.set_title("B. The High-k FM Phase-Cliff: Downstream Skill vs. Manifold RMS Error", fontsize=9.8, loc="left")
    axB.legend(loc="lower left", fontsize=7.4, framealpha=0.93)
    axB.grid(True, which="both", alpha=0.25)

    # Panel C (Middle spanning): Manifold Overlay R(t) across full 1883.7-2017.4
    axC = fig.add_subplot(gs[1, :])
    ti_m = t[m_i]
    axC.plot(ti_m, R_ref[m_i], color="#1f5aa6", lw=1.6, label="M0 Exact Ada 53p Manifold R_SOI(t)")
    for key, col, ls in [("M5.", "#d62728", "--"), ("M1.", "#2ca02c", "-"), ("M7.", "#ff7f0e", "-.")]:
        if key in saved_curves:
            lbl, dof, R_c, _, _, rw = saved_curves[key]
            axC.plot(ti_m, R_c[m_i], color=col, lw=1.05, ls=ls, alpha=0.9,
                     label=f"{lbl.split('.')[0]} ({dof}p): RMS(dR)={rw['rms_dR']:.4f}, SOI={rw['soi_full_r']:.4f}, BlindCV={rw['blind_soi_cv40']:.4f}")
    axC.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axC.set_xlim(1883.67, 2017.42)
    axC.set_ylabel("Manifold R(t)")
    axC.set_title("C. Full-Interval Manifold Lock (1883.7–2017.4): LM-Optimized Compact Forms vs. Exact 53-Param R_SOI", fontsize=9.8, loc="left")
    axC.legend(loc="upper left", ncol=2, fontsize=7.7, framealpha=0.92)
    axC.grid(True, alpha=0.25)

    # Panel D (Bottom spanning): Full-Interval SOI Time-Series — Observed BLUE vs Best Compact Model RED
    # Pick M5 (Exact Poly + Top-8 sins, 37p) or M1 (Sign-matched 8p Rat, 51p) — whichever best illustrates compact skill
    pick = saved_curves["M5."]
    lbl_p, dof_p, _, ev_p, ev_pc, rw_p = pick
    axD = fig.add_subplot(gs[2, :])
    ti_s = ev_p["SOI"]["t"]
    yi_s = ev_p["SOI"]["y"]
    pr_s = ev_p["SOI"]["pred_all"]
    axD.plot(ti_s, yi_s, color="#1f5aa6", lw=0.85, alpha=0.85, label="Observed SOI (z-scored)")
    axD.plot(ti_s, pr_s, color="#d62728", lw=0.95, alpha=0.92,
             label=f"{lbl_p} ({dof_p}p vs 53p): Full r={rw_p['soi_full_r']:.4f}, Strict Blind CV={rw_p['blind_soi_cv40']:.4f}, Blind NINO34 CV={rw_p['blind_nino34_cv40']:.4f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind CV Window (1940–1970)")
    axD.set_xlim(1883.67, 2017.42)
    axD.set_xlabel("Year")
    axD.set_ylabel("SOI (z)")
    axD.set_title(f"D. Full-Interval SOI Fit (1883.7–2017.4): Observed (BLUE) vs. LM-Optimized {lbl_p} (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
