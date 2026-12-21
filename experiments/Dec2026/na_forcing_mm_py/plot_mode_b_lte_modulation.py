#!/usr/bin/env python3
"""Plot the composed LTE modulation f(U) directly against the empirical data y(U)
as a function of the forcing manifold U for the Mode B blind discovery winner
(CEQ-5cos, 13 total DOF, zero spreadsheet priors) across NINO3.4, SOI, NINO4, and PDO.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

from cohneg_sweet_spot import cohneg_fft
from mode_b_beam_discovery import PureTropicalCEQModel


def main():
    d5 = json.loads((HERE / "mode_b_ceq_depth5_summary.json").read_text())
    terms = [(tr[0], tr[1], tr[2]) for tr in d5["terms"]]

    ceq = PureTropicalCEQModel(1878, 2025, phi_imp=0.167, sig_d=3.5, rho1=0.997)
    t = ceq.t_m
    U = ceq.eval_terms(terms)
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    specs = [
        ("NINO3.4 (°C)",  "nino34.dat",   0.5, 6),
        ("SOI (sheet)",   "soi_xlsm.dat", 0.0, 6),
        ("NINO4 (°C)",    "nino4.dat",    0.5, 6),
        ("PDO",           "pdo.dat",      0.0, 4),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle(
        "Mode B Blind Discovery Winner (CEQ-5cos, 13 Total DOF) — Composed LTE Modulation f(U) vs Empirical Data y(U)\n"
        "Non-Autonomous Transfer Curve in Forcing-Manifold Space U (Fit Strictly on 1882–2000; 2000–2024 Blind Holdout Overlaid)",
        fontsize=12.0, fontweight="bold"
    )

    u_lo, u_hi = float(np.percentile(U[m_tr], 1.5)), float(np.percentile(U[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 600)

    for ax, (label, fn, lag, npk) in zip(axes.ravel(), specs):
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2024.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= t_end)

        _, _, _, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, n_peaks=npk)

        def design(u_arr):
            cols = [np.ones_like(u_arr), u_arr]
            for kv in kl:
                a = 2.0 * np.pi * kv * u_arr
                cols.extend([np.sin(a), np.cos(a)])
            return np.column_stack(cols)

        X_all = design(U)
        b = np.linalg.lstsq(X_all[m_tr], y[m_tr], rcond=None)[0]
        pred_all = X_all @ b
        pred_grid = design(u_grid) @ b

        tr_r = float(np.corrcoef(pred_all[m_tr], y[m_tr])[0, 1])
        ho_r = float(np.corrcoef(pred_all[m_ho], y[m_ho])[0, 1])

        # Empirical binned mean +/- 1 SE across U (training 1882-2000)
        n_bins = 28
        edges = np.linspace(u_lo, u_hi, n_bins + 1)
        bc, bm, bse = [], [], []
        for i in range(n_bins):
            mb = m_tr & (U >= edges[i]) & (U < edges[i + 1])
            if mb.sum() >= 6:
                bc.append(float(U[mb].mean()))
                bm.append(float(y[mb].mean()))
                bse.append(float(y[mb].std() / np.sqrt(mb.sum())))
        bc, bm, bse = np.array(bc), np.array(bm), np.array(bse)

        # Empirical binned mean for blind holdout 2000-2024 (coarser bins)
        edges_h = np.linspace(u_lo, u_hi, 14)
        hc, hm = [], []
        for i in range(len(edges_h) - 1):
            mb = m_ho & (U >= edges_h[i]) & (U < edges_h[i + 1])
            if mb.sum() >= 5:
                hc.append(float(U[mb].mean()))
                hm.append(float(y[mb].mean()))

        ax.scatter(U[m_tr], y[m_tr], s=6, color="#b8c4d0", alpha=0.45, zorder=1, label="Train 1882–2000 monthly")
        ax.scatter(U[m_ho], y[m_ho], s=9, color="#f4a582", alpha=0.55, zorder=2, label="Blind HO 2000–2024 monthly")
        ax.errorbar(bc, bm, yerr=bse, fmt="o-", color="#2ca02c", ms=4.2, lw=1.1, elinewidth=0.9, capsize=2,
                    zorder=4, label="Empirical binned mean ± SE (1882–2000)")
        ax.plot(hc, hm, "s", color="#d62728", ms=5.0, zorder=5, label="Empirical binned mean (2000–2024 HO)")
        ax.plot(u_grid, pred_grid, color="#124ea6", lw=2.2, zorder=6,
                label=f"Composed LTE f(U) ({npk}w): TR={tr_r:+.3f}, HO={ho_r:+.3f}")

        ax.set_xlim(u_lo, u_hi)
        ax.set_xlabel("Forcing Manifold U(t)")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs Forcing Manifold U  (TR={tr_r:+.3f}, BLIND HO={ho_r:+.3f})", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.85)
        ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = HERE / "mode_b_lte_modulation.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
