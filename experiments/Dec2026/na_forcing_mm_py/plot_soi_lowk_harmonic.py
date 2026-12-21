#!/usr/bin/env python3
"""Visualize the canonical low-winding integral-harmonic LTE modulation f(U) vs empirical y(U)
for SOI_SHEET (single fundamental k0 ~ 3.10 + exact 2nd & 3rd integer harmonics [3.10, 6.20, 9.30])
across NINO3.4, SOI, NINO4, and PDO (zero winding optimization!).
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
from mode_b_lowk_harmonic import lowk_harmonic_cohcv


def main():
    eph = nm.EphemerisTable.from_csv(DEC / "na_forcing_py/ephemeris.csv")
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    folds = [
        (t >= 1882.0) & (t < 1921.33),
        (t >= 1921.33) & (t < 1960.67),
        (t >= 1960.67) & (t < 2000.0),
    ]
    U = mod.compute_forcing(nm.NAForcingParams.from_json(DEC / "na_forcing_py/seed_SOI.json"))["R"][m_ep]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle(
        "Canonical Low-Winding Integral-Harmonic LTE Modulation f(U) vs Empirical Data y(U) — SOI_SHEET\n"
        "Single Shared Fundamental k0 ≈ 3.10 + Exact 1 : 2 : 3 Integer Harmonics [3.1, 6.2, 9.3] (Zero Winding Optimization!)",
        fontsize=11.8, fontweight="bold"
    )

    u_lo, u_hi = float(np.percentile(U[m_tr], 1.5)), float(np.percentile(U[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 600)

    specs = [
        ("NINO3.4 (°C)", "nino34.dat",   0.5),
        ("SOI (sheet)",  "soi_xlsm.dat", 0.0),
        ("NINO4 (°C)",   "nino4.dat",    0.5),
        ("PDO",          "pdo.dat",      0.0),
    ]

    for ax, (label, fn, lag) in zip(axes.ravel(), specs):
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2024.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= t_end)

        sc, cv3, hint, tr_r, ho_r, _, flds, kl, b_tr = lowk_harmonic_cohcv(U, y, m_tr, folds, m_ho)

        def design(u_arr):
            cols = [np.ones_like(u_arr), u_arr]
            for kv in kl:
                a = 2.0 * np.pi * kv * u_arr
                cols.extend([np.sin(a), np.cos(a)])
            return np.column_stack(cols)

        pred_grid = design(u_grid) @ b_tr

        edges = np.linspace(u_lo, u_hi, 28)
        bc, bm, bse = [], [], []
        for i in range(len(edges) - 1):
            mb = m_tr & (U >= edges[i]) & (U < edges[i + 1])
            if mb.sum() >= 6:
                bc.append(float(U[mb].mean())); bm.append(float(y[mb].mean()))
                bse.append(float(y[mb].std() / np.sqrt(mb.sum())))
        edges_h = np.linspace(u_lo, u_hi, 14)
        hc, hm = [], []
        for i in range(len(edges_h) - 1):
            mb = m_ho & (U >= edges_h[i]) & (U < edges_h[i + 1])
            if mb.sum() >= 5:
                hc.append(float(U[mb].mean())); hm.append(float(y[mb].mean()))

        ax.scatter(U[m_tr], y[m_tr], s=6, color="#b8c4d0", alpha=0.45, zorder=1, label="Train 1882–2000")
        ax.scatter(U[m_ho], y[m_ho], s=9, color="#f4a582", alpha=0.55, zorder=2, label="Blind HO 2000–2024")
        ax.errorbar(bc, bm, yerr=bse, fmt="o-", color="#2ca02c", ms=4.2, lw=1.1, elinewidth=0.9, capsize=2,
                    zorder=4, label="Empirical binned mean ± SE (1882–2000)")
        ax.plot(hc, hm, "s", color="#d62728", ms=5.2, zorder=5, label="Empirical binned mean (2000–2024 HO)")
        ax.plot(u_grid, pred_grid, color="#124ea6", lw=2.4, zorder=6,
                label=f"Harmonic f(U) folds={[round(x,1) for x in flds]}: TR={tr_r:+.3f}, HO={ho_r:+.3f}")
        ax.set_xlim(u_lo, u_hi)
        ax.set_xlabel("Forcing Manifold U(t)")
        ax.set_ylabel(label)
        ax.set_title(f"{label}  (TR={tr_r:+.3f}, BLIND HO={ho_r:+.3f}, H_int={hint:.2f})", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)
        ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = HERE / "soi_lowk_harmonic_modulation.png"
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
