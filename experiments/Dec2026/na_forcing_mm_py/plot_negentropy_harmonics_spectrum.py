#!/usr/bin/env python3
"""Plot the full Phase-Coherent NegEntropy Cross-Spectrum Re(F1(k)*F2*(k)) (k = 1..60)
for SOI_SHEET and TnoNa-Lean, highlighting the ordered 1x (k~3.1), 2x (k~6), 7x (k~21-23),
and 15x (k~46-48) harmonic peaks, and comparing the smooth 1x-3x fundamental f(U) against
the full ordered 1x + 7x + 15x harmonic modulation on NINO3.4.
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
import na_forcing_tnona_model as tnm
from cohneg_sweet_spot import cohneg_fft
from mode_a_exploratory_negentropy import build_tnona_lean
from mode_b_lowk_harmonic import lowk_harmonic_cohcv


def cross_spectrum(U, y, m_tr, m_h1, m_h2, k_max=60, M=2048):
    u0 = float(U[m_tr].min()); span = float(U[m_tr].max() - u0) + 1e-12
    def hfft(mask):
        un = (U[mask] - u0) / span; yc = y[mask] - y[mask].mean()
        idx = np.clip(un * (M - 1), 0.0, M - 1 - 1e-9); i0 = idx.astype(int); frac = idx - i0
        gy = np.zeros(M); gw = np.zeros(M)
        np.add.at(gy, i0, yc * (1 - frac)); np.add.at(gy, i0 + 1, yc * frac)
        np.add.at(gw, i0, 1 - frac); np.add.at(gw, i0 + 1, frac)
        occ = gw > 0; ym = np.zeros(M); ym[occ] = gy[occ] / gw[occ]; ym[occ] -= ym[occ].mean()
        return np.fft.rfft(ym)
    F1 = hfft(m_h1)[1:k_max + 1]; F2 = hfft(m_h2)[1:k_max + 1]
    X12 = np.real(F1 * np.conj(F2))
    ks = np.arange(1, k_max + 1, dtype=float)
    return ks, np.maximum(X12, 0.0)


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

    U_soi = mod.compute_forcing(nm.NAForcingParams.from_json(DEC / "na_forcing_py/seed_SOI.json"))["R"][m_ep]
    U_tn  = tnm.forward(mod.t, mod.K * 400000.0, mod.J, build_tnona_lean())["U"][m_ep]

    ks, X_soi = cross_spectrum(U_soi, y, m_tr, m_h1, m_h2, k_max=60)
    _,  X_tn  = cross_spectrum(U_tn,  y, m_tr, m_h1, m_h2, k_max=60)

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 9.5), gridspec_kw={"height_ratios": [1.05, 1.15]})
    fig.suptitle(
        "Phase-Coherent NegEntropy Spectrum Re(F1(k) F2*(k)) — Ordered 1x, 2x, 7x & 15x Harmonics in Forcing Space U\n"
        "(1882–1941 × 1941–2000 Split-Half Cross-Spectrum on NINO3.4, Zero 2000+ Leakage)",
        fontsize=12.0, fontweight="bold"
    )

    # Top panel: Normalized cross-spectrum for SOI_SHEET and TnoNa-Lean (log-like sqrt scale so 7x & 15x pop clearly!)
    ax = axes[0]
    ax.bar(ks - 0.18, np.sqrt(X_soi / X_soi.max()), width=0.36, color="#1f6fd6", alpha=0.88, label="SOI_SHEET (sqrt-norm Re(F1 F2*))")
    ax.bar(ks + 0.18, np.sqrt(X_tn / X_tn.max()), width=0.36, color="#d95f02", alpha=0.80, label="TnoNa-Lean (sqrt-norm Re(F1 F2*))")
    for kf, lbl in ((3.1, "1x\n(k≈3.1)"), (6.2, "2x\n(k≈6)"), (22.0, "7x\n(k≈21–23)"), (47.5, "15x\n(k≈46–48)")):
        ax.axvline(kf, color="#d62728", ls="--", lw=1.1, alpha=0.75)
        ax.text(kf, 1.03, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b01c1c")
    ax.set_xlim(0, 61)
    ax.set_ylim(0, 1.22)
    ax.set_xlabel("Winding Fold Number k (cycles across span of U)")
    ax.set_ylabel("sqrt(Re(F1 F2*) / max)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    ax.grid(True, axis="y", alpha=0.25)

    # Bottom panel: NINO3.4 f(U) on SOI_SHEET comparing 1x-3x fundamental vs full 1x + 7x + 15x harmonics
    ax2 = axes[1]
    u_lo, u_hi = float(np.percentile(U_soi[m_tr], 1.5)), float(np.percentile(U_soi[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 800)

    # 1x-3x smooth fundamental
    _, _, _, tr_lo, ho_lo, _, flds_lo, kl_lo, b_lo = lowk_harmonic_cohcv(U_soi, y, m_tr, folds, m_ho)
    # Full 6-peak coherent spectrum (includes 1x, 7x, 15x!)
    _, _, flds_hi, kl_hi = cohneg_fft(U_soi, y, m_tr, m_h1, m_h2, k_max_folds=60, n_peaks=6)

    def eval_curve(kl, b_opt=None):
        def des(u_a):
            cols = [np.ones_like(u_a), u_a]
            for kv in kl:
                a = 2.0 * np.pi * kv * u_a
                cols.extend([np.sin(a), np.cos(a)])
            return np.column_stack(cols)
        X = des(U_soi)
        b = b_opt if b_opt is not None else np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
        p_all = X @ b
        return (des(u_grid) @ b,
                float(np.corrcoef(p_all[m_tr], y[m_tr])[0, 1]),
                float(np.corrcoef(p_all[m_ho], y[m_ho])[0, 1]))

    g_lo, tr_lo, ho_lo = eval_curve(kl_lo, b_lo)
    g_hi, tr_hi, ho_hi = eval_curve(kl_hi)

    edges = np.linspace(u_lo, u_hi, 32)
    bc, bm, bse = [], [], []
    for i in range(len(edges) - 1):
        mb = m_tr & (U_soi >= edges[i]) & (U_soi < edges[i + 1])
        if mb.sum() >= 6:
            bc.append(float(U_soi[mb].mean())); bm.append(float(y[mb].mean()))
            bse.append(float(y[mb].std() / np.sqrt(mb.sum())))

    ax2.scatter(U_soi[m_tr], y[m_tr], s=6, color="#c2ccd6", alpha=0.45, zorder=1)
    ax2.scatter(U_soi[m_ho], y[m_ho], s=8, color="#f4a582", alpha=0.50, zorder=2, label="Blind HO 2000–2024 monthly")
    ax2.errorbar(bc, bm, yerr=bse, fmt="o", color="#2ca02c", ms=3.8, lw=0.9, capsize=2, zorder=3, label="Empirical binned mean ± SE (1882–2000)")
    ax2.plot(u_grid, g_lo, color="#124ea6", lw=2.3, ls="--", zorder=4,
             label=f"1x–3x Smooth Fundamental {[round(x,1) for x in flds_lo]}: TR={tr_lo:+.3f}, BLIND HO={ho_lo:+.3f}")
    ax2.plot(u_grid, g_hi, color="#d62728", lw=1.4, zorder=5,
             label=f"Full Ordered Spectrum (incl. 7x & 15x) {[round(x,1) for x in sorted(flds_hi)]}: TR={tr_hi:+.3f}, BLIND HO={ho_hi:+.3f}")
    ax2.set_xlim(u_lo, u_hi)
    ax2.set_xlabel("Forcing Manifold U(t)  (SOI_SHEET)")
    ax2.set_ylabel("NINO3.4 (°C)")
    ax2.set_title("How Ordered 7x & 15x Harmonics Sharpen the 1x Fundamental Without Losing Phase Lock", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.88)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "soi_negentropy_harmonics_spectrum.png"
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
