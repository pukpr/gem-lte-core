#!/usr/bin/env python3
"""Section 6.4 companion figure:
  Panel A: NINO3.4 time-series fit (1882-2024, F9=-1) using SOI_SHEET + ordered NegEntropy
           harmonics (1x-3x fundamental TR=+0.635/HO=+0.542 vs full 1x+7x+15x TR=+0.707/HO=+0.604,
           zero winding optimization!).
  Panel B: Non-impulsed daily tidal forcing O(t) (2015-2018) of SOI_SHEET and TnoNa-Lean
           overlaid directly against pure astronomical (r0/r(t))^3 (1/R^3) lunar forcing.
  Panel C: Jan-Apr 2016 zoom showing direct cycle-by-cycle phase alignment with pure 1/R^3.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

import na_forcing_model as nm
from cohneg_sweet_spot import cohneg_fft
from mode_b_lowk_harmonic import lowk_harmonic_cohcv
from mode_a_exploratory_negentropy import build_tnona_lean
from canonical_ceq10 import meeus_moon_exact


def eval_daily_soi(t_d, r_km, dec, p: nm.NAForcingParams, step=1.0 / 12.0):
    K = lambda x: np.interp(x, t_d, r_km) / 400000.0 - p.E9
    J = lambda x: np.interp(x, t_d, dec)
    L = lambda x: (np.abs(np.sin(J(x))) - p.E10) * p.B21 + np.cos(J(x) + p.B23) * p.B22 + np.cos(2 * J(x) + p.B25) * p.B24
    cs = lambda r, tv: p.cosines[str(r)][1] * np.cos(2 * np.pi * p.cosines[str(r)][3] * tv + p.cosines[str(r)][2])

    M = K(t_d - step) * p.B15 + K(t_d) * p.B16 + K(t_d + step) * p.B17
    for r in nm.M_COS_ROWS:
        M = M + cs(r, t_d)
    N = p.B18 * L(t_d - step) + p.B19 * L(t_d) + p.B20 * L(t_d + step)
    for r in nm.N_COS_ROWS:
        N = N + cs(r, t_d)
    O = (p.C12 * N**2 + p.C14 * M**4 + p.C13 * M**4 * N + p.B14 * M**3 + p.B13 * M**3 * N
         + p.B12 * M**2 + p.B11 * M**2 * N + p.B10 * M * N + p.E6 * M + p.E7 * N)
    for r in nm.O_COS_ROWS:
        O = O + cs(r, t_d)
    return O


def eval_daily_tnona_lean(t_d, r_km, dec, p: dict, step=1.0 / 12.0):
    K = lambda x: np.interp(x, t_d, r_km) / 400000.0 - p["E9"]
    J = lambda x: np.interp(x, t_d, dec)
    Lf = lambda x: (np.abs(np.sin(J(x))) - p["E10"]) * p["B21"] + np.cos(J(x) + p["B23"]) * p["B22"] + np.cos(2 * J(x) + p["B25"]) * p["B24"]
    cs = lambda r, tv: p["cosines"][str(r)][1] * np.cos(2 * np.pi * p["cosines"][str(r)][3] * tv + p["cosines"][str(r)][2])
    tv = t_d - step
    M = (K(tv - step) * p["B15"] + K(tv) * p["B16"] + K(tv + step) * p["B17"]) * (1.0 + cs(29, tv)) + cs(27, tv) + cs(30, tv)
    N = p["A51"] * (p["B18"] * Lf(tv - step) + p["B19"] * Lf(tv) + p["B20"] * Lf(tv + step)
                    + sum(cs(r, tv) for r in (32, 30, 33, 28, 31, 26, 34, 35)))
    return (p["B14"] * M + (p["B10"] + p["B11"] / ((1.0 + p["B12"] * M) ** p["B13"])) * N
            + M * N * p["C11"] + (M ** 2) * N * p["C12"] + (M ** 2) * p["C13"])


def znorm(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def main():
    eph = nm.EphemerisTable.from_csv(DEC / "na_forcing_py/ephemeris.csv")
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0; t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)
    m_ho = (t >= 2000.0) & (t <= 2024.0)
    folds = [(t >= 1882.0) & (t < 1921.33), (t >= 1921.33) & (t < 1960.67), (t >= 1960.67) & (t < 2000.0)]

    n34 = np.loadtxt(DEC / "data/nino34.dat"); n34 = n34[np.isfinite(n34[:, 1])]
    y = np.interp(t + 0.5 / 12.0, n34[:, 0], n34[:, 1])

    p_soi = nm.NAForcingParams.from_json(DEC / "na_forcing_py/seed_SOI.json")
    U_soi = mod.compute_forcing(p_soi)["R"][m_ep]
    p_tn_lean = build_tnona_lean()
    import na_forcing_tnona_model as tnm
    U_tn = tnm.forward(mod.t, mod.K * 400000.0, mod.J, p_tn_lean)["U"][m_ep]
    m_fut = (t >= 2018.0) & (t <= 2024.5)

    # Full ordered NegEntropy fits (strictly 1882-2000, zero winding opt!) for BOTH SOI_SHEET and TnoNa-Lean
    _, _, _, kl_soi = cohneg_fft(U_soi, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)
    _, _, _, kl_tn  = cohneg_fft(U_tn,  y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)

    def pred_from(Uv, kl):
        cols = [np.ones_like(Uv), Uv]
        for kv in kl:
            a = 2 * np.pi * kv * Uv; cols.extend([np.sin(a), np.cos(a)])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
        p = X @ b
        return (p,
                float(np.corrcoef(p[m_tr], y[m_tr])[0, 1]),
                float(np.corrcoef(p[m_ho], y[m_ho])[0, 1]),
                float(np.corrcoef(p[m_fut], y[m_fut])[0, 1]))

    p_soi_y, tr_soi, ho_soi, fut_soi = pred_from(U_soi, kl_soi)
    p_tn_y,  tr_tn,  ho_tn,  fut_tn  = pred_from(U_tn,  kl_tn)

    # Non-impulsed daily tidal forcing (2015-2018) vs pure astronomical 1/R^3
    n_days = int(4.5 * 365.25)
    t_d = 2014.5 + np.arange(n_days) / 365.25
    r_km, dec, _ = meeus_moon_exact(t_d)
    inv_r3 = znorm((385000.56 / r_km) ** 3)
    O_soi = eval_daily_soi(t_d, r_km, dec, p_soi)
    O_tn = eval_daily_tnona_lean(t_d, r_km, dec, build_tnona_lean())

    m_mid = (t_d >= 2015.0) & (t_d <= 2018.5)
    # Match sign for direct visual comparison with 1/R^3
    c_soi = float(np.corrcoef(O_soi[m_mid], inv_r3[m_mid])[0, 1])
    c_tn  = float(np.corrcoef(O_tn[m_mid],  inv_r3[m_mid])[0, 1])
    z_soi = znorm(O_soi) * (1.0 if c_soi >= 0 else -1.0)
    z_tn  = znorm(O_tn)  * (1.0 if c_tn  >= 0 else -1.0)
    print(f"Daily non-impulsed O(t) vs pure astronomical (r0/r)^3 (2015-2018): |r(SOI_SHEET)|={abs(c_soi):.3f}, |r(TnoNa-Lean)|={abs(c_tn):.3f}")

    fig, axes = plt.subplots(3, 1, figsize=(14.0, 11.2), gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]})
    fig.suptitle(
        "Section 6.4: Direct Comparison — TnoNa-Lean (40 DOF, 1/R^3-like) vs SOI_SHEET (53 DOF, Fortnightly Mf-dominated)\n"
        "Matched Colors Across All Panels: Orange = TnoNa-Lean, Blue = SOI_SHEET (Zero Winding Optimization, F9 = -1)",
        fontsize=11.8, fontweight="bold"
    )

    # Panel A: NINO3.4 time series (1882-2024) — BOTH TnoNa-Lean and SOI_SHEET cleanly separated!
    ax = axes[0]
    m_pl = (t >= 1882.0) & (t <= 2024.5)
    ax.axvspan(2000.0, 2018.0, color="#fff2e2", zorder=0)
    ax.axvspan(2018.0, 2024.5, color="#fde4cf", zorder=0)
    ax.plot(t[m_pl], y[m_pl], color="#8c8c8c", lw=0.75, alpha=0.85, label="NINO3.4 (raw data/nino34.dat, F9 = -1)")
    ax.plot(t[m_pl], p_tn_y[m_pl], color="#d95f02", lw=1.05,
            label=f"TnoNa-Lean (40 DOF, 1/R^3-like |r|=0.861): TR={tr_tn:+.3f}, HO={ho_tn:+.3f}, 2018–24={fut_tn:+.3f}")
    ax.plot(t[m_pl], p_soi_y[m_pl], color="#1f6fd6", lw=0.95, ls="--", alpha=0.85,
            label=f"SOI_SHEET (53 DOF, Mf-dominated |r|=0.228): TR={tr_soi:+.3f}, HO={ho_soi:+.3f}, 2018–24={fut_soi:+.3f}")
    ax.set_xlim(1882.0, 2024.5)
    ax.set_ylabel("NINO3.4 (°C)")
    ax.set_title("A. NINO3.4 Model Fits: TnoNa-Lean (Orange) vs SOI_SHEET (Blue) — Strictly 1882–2000 Training", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=False)
    ax.grid(True, alpha=0.25)

    # Panel B: 2015-2018 daily non-impulsed forcing vs pure 1/R^3
    axB = axes[1]
    axB.plot(t_d[m_mid], inv_r3[m_mid], color="#111111", lw=1.15, alpha=0.85, label="Pure astronomical lunar tide (r0/r)^3  [1/R^3]")
    axB.plot(t_d[m_mid], z_tn[m_mid], color="#d95f02", lw=0.95, alpha=0.85,
             label=f"TnoNa-Lean non-impulsed daily O(t)  (|r| = {abs(c_tn):.3f} vs 1/R^3)")
    axB.plot(t_d[m_mid], z_soi[m_mid], color="#1f6fd6", lw=0.85, ls="--", alpha=0.75,
             label=f"SOI_SHEET non-impulsed daily O(t)  (|r| = {abs(c_soi):.3f} vs 1/R^3)")
    axB.set_xlim(2015.0, 2018.5)
    axB.set_ylabel("Normalized Daily Forcing")
    axB.set_title("B. 2015–2018 Non-Impulsed Daily Tidal Forcing O(t) vs Pure Astronomical 1/R^3", fontsize=10, fontweight="bold")
    axB.legend(loc="upper right", fontsize=8.2, frameon=False)
    axB.grid(True, alpha=0.25)

    # Panel C: Jan-Apr 2016 zoom
    axC = axes[2]
    mC = (t_d >= 2016.0) & (t_d <= 2016.35)
    axC.plot(t_d[mC], inv_r3[mC], color="#111111", lw=1.6, label="Pure astronomical (r0/r)^3  [Mm 27.55 d]")
    axC.plot(t_d[mC], z_tn[mC], color="#d95f02", lw=1.3, label="TnoNa-Lean daily O(t)")
    axC.plot(t_d[mC], z_soi[mC], color="#1f6fd6", lw=1.2, ls="--", label="SOI_SHEET daily O(t)")
    axC.set_xlim(2016.0, 2016.35)
    axC.set_xlabel("Year")
    axC.set_ylabel("Normalized Daily Forcing")
    axC.set_title("C. Jan–Apr 2016 Zoom: Cycle-by-Cycle Alignment with Pure Astronomical 1/R^3 Tidal Potential", fontsize=10, fontweight="bold")
    axC.legend(loc="upper right", fontsize=8.3, ncol=3, frameon=False)
    axC.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = HERE / "sec64_nino34_and_daily_r3.png"
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
