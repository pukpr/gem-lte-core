#!/usr/bin/env python3
"""
Baltic MSL (Stockholm) & NAO on the Baltic Bessel Manifold:
Kulikov et al. (2015) Pole Tide (P14) & Draconic ("D") Alias Spectrum
=====================================================================
Connects Kulikov, Medvedev & Koltermann (2015, Tellus A, Fig. 3b & Fig. 4) —
which identified the anomalously strong ~14-month Pole Tide (P14) in the
124-yr Stockholm sea-level record behind the Danish Straits low-pass filter
(74 d cutoff) — with the exact lunar Draconic ("D", f_D = 13.421818 cpy)
annual-comb alias family in the Baltic Bessel-manifold model (baltic_dup):
  - P14 / D2 = 2*f_D - 26 = 0.84364 cpy (432.94 d = 14.22 mo, Chandler Wobble!)
  - D2'      = 27 - 2*f_D = 0.15636 cpy (6.40 yr = Sa - P14 pole-tide beat!)
  - D3       = 3*f_D - 40 = 0.26545 cpy (3.77 yr)
  - D1       =   f_D - 13 = 0.42182 cpy (2.37 yr)
  - D1'      = 14 - f_D   = 0.57818 cpy (1.73 yr)
  - D4       = 4*f_D - 53 = 0.68727 cpy (1.46 yr)

Evaluates both Stockholm MSL (leg 3) and NAO (data/nao.dat) on the exact
Baltic Post-Bessel vs Pre-Bessel manifold. Model in RED, Data in BLUE.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BDIR = Path(__file__).resolve().parent
NAO_PATH = BDIR.parent / "data" / "nao.dat"
YR = 365.2422
F_DRAC = YR / 27.212220815  # 13.42181762 cpy


def smooth6(v):
    return np.convolve(v, np.ones(6) / 6.0, mode="same")


def amp_spectrum(t, y, f_grid):
    # Linearly detrend + Hann window
    p1 = np.polyfit(t - t.mean(), y, 1)
    yc = y - np.polyval(p1, t - t.mean())
    w = np.hanning(len(yc))
    yw = yc * w
    phase = -2j * np.pi * np.outer(f_grid, t)
    return np.abs(np.exp(phase) @ yw) * (2.0 / np.sum(w))


def main():
    post1 = np.loadtxt(BDIR / "post/lte_results.1.csv", delimiter=",")
    pre1 = np.loadtxt(BDIR / "pre/lte_results.1.csv", delimiter=",")
    post3 = np.loadtxt(BDIR / "post/lte_results.3.csv", delimiter=",")
    p1 = json.loads((BDIR / "post/lt.exe.p.1").read_text())

    # Build active Baltic windings (ltep + harmonics)
    ks = [abs(k) for k in p1["ltep"] if abs(k) > 1e-6]
    for h in p1.get("harm", []):
        if h > 1 and len(p1["ltep"]) > 0:
            ks.append(abs(p1["ltep"][0]) * h)
    ks = sorted(set(round(k, 6) for k in ks))

    # Stockholm (leg 3, 1889-2025)
    m_s = (post3[:, 0] >= 1889.0) & (post3[:, 0] <= 2025.0) & (post3[:, 2] != 0)
    ts, ms, ds = post3[m_s, 0], post3[m_s, 1], post3[m_s, 2]
    ho_s60 = (ts >= 1960.0) & (ts <= 1970.0)
    cc_s_tr = float(np.corrcoef(ds[~ho_s60], ms[~ho_s60])[0, 1])
    cc_s_ho = float(np.corrcoef(ds[ho_s60], ms[ho_s60])[0, 1])

    # NAO (1880-2023.4) on exact Baltic Post-Bessel vs Pre-Bessel manifold
    nao = np.loadtxt(NAO_PATH)
    t1 = post1[:, 0]
    m_n = (t1 >= nao[0, 0]) & (t1 <= nao[-1, 0]) & (t1 >= 1880.0)
    tn = t1[m_n]
    yn = np.interp(tn, nao[:, 0], nao[:, 1])
    Rn_post = post1[m_n, 3]
    Rn_pre = np.interp(tn, pre1[:, 0], pre1[:, 3])

    def fit_nao(R_v, tr_m):
        cols = [np.ones(len(tn)), R_v, (tn - tn[0]) / 100.0]
        for k in ks:
            cols.extend([np.sin(2.0 * np.pi * k * R_v), np.cos(2.0 * np.pi * k * R_v)])
        cols.extend([np.sin(2.0 * np.pi * tn), np.cos(2.0 * np.pi * tn),
                     np.sin(4.0 * np.pi * tn), np.cos(4.0 * np.pi * tn)])
        sa, ca = np.sin(2.0 * np.pi * tn), np.cos(2.0 * np.pi * tn)
        for k in ks[:3]:
            cols.extend([np.sin(2.0 * np.pi * k * R_v) * sa, np.sin(2.0 * np.pi * k * R_v) * ca,
                         np.cos(2.0 * np.pi * k * R_v) * sa, np.cos(2.0 * np.pi * k * R_v) * ca])
        X = np.column_stack(cols)
        reg = 2.0 * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        b = np.linalg.solve(X[tr_m].T @ X[tr_m] + reg, X[tr_m].T @ yn[tr_m])
        return X @ b

    ho_n00 = tn >= 2000.0
    ho_n60 = (tn >= 1960.0) & (tn <= 1970.0)
    yn_post_00 = fit_nao(Rn_post, ~ho_n00)
    yn_pre_00 = fit_nao(Rn_pre, ~ho_n00)
    yn_post_60 = fit_nao(Rn_post, ~ho_n60)
    yn_pre_60 = fit_nao(Rn_pre, ~ho_n60)

    nao_metrics = {
        "post_bessel_tr_pre2000": round(float(np.corrcoef(yn[~ho_n00], yn_post_00[~ho_n00])[0, 1]), 4),
        "post_bessel_ho_2000_23": round(float(np.corrcoef(yn[ho_n00], yn_post_00[ho_n00])[0, 1]), 4),
        "pre_bessel_tr_pre2000": round(float(np.corrcoef(yn[~ho_n00], yn_pre_00[~ho_n00])[0, 1]), 4),
        "pre_bessel_ho_2000_23": round(float(np.corrcoef(yn[ho_n00], yn_pre_00[ho_n00])[0, 1]), 4),
        "post_bessel_ho_1960_70": round(float(np.corrcoef(yn[ho_n60], yn_post_60[ho_n60])[0, 1]), 4),
        "pre_bessel_ho_1960_70": round(float(np.corrcoef(yn[ho_n60], yn_pre_60[ho_n60])[0, 1]), 4),
    }

    # Fine-grid amplitude spectra
    f_st = np.linspace(0.03, 2.20, 1200)
    f_na = np.linspace(0.03, 1.15, 900)
    A_sd = amp_spectrum(ts, ds, f_st)
    A_sm = amp_spectrum(ts, ms, f_st)
    A_nd = amp_spectrum(tn, yn, f_na)
    A_nm = amp_spectrum(tn, yn_post_00, f_na)

    D_lines = [
        ("Mn\n18.6y",       0.053763, "#2ca02c"),
        ("D2'\n6.40y",      27.0 - 2.0 * F_DRAC, "#d97706"),
        ("D3\n3.77y",       3.0 * F_DRAC - 40.0, "#d97706"),
        ("D1\n2.37y",       F_DRAC - 13.0, "#d97706"),
        ("D1'\n1.73y",      14.0 - F_DRAC, "#d97706"),
        ("D4\n1.46y",       4.0 * F_DRAC - 53.0, "#d97706"),
        ("P14/D2\n432.9d",  2.0 * F_DRAC - 26.0, "#b91c1c"),
        ("Sa\n1.00y",       1.000000, "#555555"),
        ("Ssa\n0.50y",      2.000000, "#555555"),
    ]

    summary = {
        "stockholm_tr_cc": round(cc_s_tr, 4),
        "stockholm_ho_1960_70_cc": round(cc_s_ho, 4),
        "nao_on_baltic_manifold": nao_metrics,
        "draconic_lines_cpy": {nm.replace("\n", " "): round(fq, 5) for nm, fq, _ in D_lines},
    }
    (BDIR / "baltic_nao_draconic_pole_tide_spectrum.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    # -------------------------------------------------------------------------
    # Figure: 2x2 (Top: Stockholm & NAO Spectra with Draconic/P14 lines;
    #              Bottom: Stockholm & NAO Time Series — Model RED, Data BLUE)
    # -------------------------------------------------------------------------
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, GRAY = "#1f6feb", "#d62728", "#777777"

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=140)
    plt.subplots_adjust(hspace=0.38, wspace=0.18, top=0.89, bottom=0.07, left=0.06, right=0.98)

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.8)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    # Panel A: Stockholm MSL Power Spectrum (Kulikov et al. 2015 Fig. 3b framing)
    axA = axes[0, 0]
    axA.plot(f_st, A_sd, color=BLUE, lw=1.1, alpha=0.88, label="Stockholm MSL Data (1889–2025)")
    axA.plot(f_st, A_sm, color=RED, lw=1.2, alpha=0.92, label="Baltic Bessel-Manifold Model (Red)")
    y_st_top = max(A_sd.max(), A_sm.max()) * 1.28
    for idx_l, (nm, fq, col) in enumerate(D_lines):
        axA.axvline(fq, color=col, lw=0.9, ls="--", alpha=0.72)
        y_pos = y_st_top * (0.94 if idx_l % 2 == 0 else 0.80)
        axA.text(fq, y_pos, nm, ha="center", va="top", fontsize=7.4, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=GRID, alpha=0.88))
    axA.set_xlim(0.03, 2.20)
    axA.set_ylim(0, y_st_top)
    axA.set_xlabel("Frequency (cycles / year)", fontsize=9.2, color=INK)
    axA.set_ylabel("Fourier Amplitude (mm)", fontsize=9.2, color=INK)
    axA.set_title(
        "A. Stockholm MSL Spectrum: Pole Tide P14 = 2·f_Drac − 26 (432.9 d) & D-Lines",
        loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6,
    )
    axA.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: NAO Power Spectrum on the SAME Baltic Bessel Manifold
    axB = axes[0, 1]
    axB.plot(f_na, A_nd, color=BLUE, lw=1.1, alpha=0.88, label="Observed NAO Data (1880–2023)")
    axB.plot(f_na, A_nm, color=RED, lw=1.2, alpha=0.92, label="NAO on Baltic Bessel Manifold (Red)")
    y_na_top = max(A_nd.max(), A_nm.max()) * 1.28
    for idx_l, (nm, fq, col) in enumerate(D_lines):
        if fq > 1.12:
            continue
        axB.axvline(fq, color=col, lw=0.9, ls="--", alpha=0.72)
        y_pos = y_na_top * (0.94 if idx_l % 2 == 0 else 0.78)
        axB.text(fq, y_pos, nm, ha="center", va="top", fontsize=7.4, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=GRID, alpha=0.88))
    axB.set_xlim(0.03, 1.15)
    axB.set_ylim(0, y_na_top)
    axB.set_xlabel("Frequency (cycles / year)", fontsize=9.2, color=INK)
    axB.set_ylabel("Fourier Amplitude (NAO units)", fontsize=9.2, color=INK)
    axB.set_title(
        "B. NAO Spectrum on Same Baltic Manifold: D2' (6.40 yr), Mn (18.6 yr), D3, D1",
        loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6,
    )
    axB.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Stockholm MSL Time Series (1950-2025, 6-mo smoothed)
    axC = axes[1, 0]
    zs = ts >= 1950.0
    axC.axvspan(1960.0, 1970.0, color="#fff7ed", alpha=0.90, label="Excluded 1960–70 Holdout")
    axC.plot(ts[zs], smooth6(ds)[zs], color=BLUE, lw=1.15, alpha=0.85, label="Stockholm MSL Data (6-mo mean)")
    axC.plot(ts[zs], smooth6(ms)[zs], color=RED, lw=1.35, alpha=0.92,
             label=f"Baltic Bessel Model (TR={cc_s_tr:+.3f}, 1960–70 HO={cc_s_ho:+.3f})")
    axC.set_xlim(1950.0, 2025.0)
    axC.set_xlabel("Year", fontsize=9.2, color=INK)
    axC.set_ylabel("Stockholm Sea Level (mm)", fontsize=9.2, color=INK)
    axC.set_title("C. Stockholm MSL (1950–2025): Baltic Bessel-Manifold Model (Red) vs. Data (Blue)",
                  loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    axC.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: NAO Time Series (1950-2023, 6-mo smoothed, 2000+ blind HO shaded)
    axD = axes[1, 1]
    zn = tn >= 1950.0
    axD.axvspan(2000.0, 2023.5, color="#fff7ed", alpha=0.90, label="Blind 2000–2023 Holdout")
    axD.plot(tn[zn], smooth6(yn)[zn], color=BLUE, lw=1.15, alpha=0.85, label="Observed NAO Data (6-mo mean)")
    axD.plot(tn[zn], smooth6(yn_post_00)[zn], color=RED, lw=1.35, alpha=0.92,
             label=f"Post-Bessel Model (TR={nao_metrics['post_bessel_tr_pre2000']:+.3f}, HO={nao_metrics['post_bessel_ho_2000_23']:+.3f} vs Pre-Bessel {nao_metrics['pre_bessel_ho_2000_23']:+.3f})")
    axD.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    axD.set_xlim(1950.0, 2023.5)
    axD.set_xlabel("Year", fontsize=9.2, color=INK)
    axD.set_ylabel("NAO Index (6-mo mean)", fontsize=9.2, color=INK)
    axD.set_title("D. NAO (1950–2023) on Frozen Baltic Bessel Manifold: Bessel Rescues Blind HO",
                  loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=6)
    axD.legend(loc="lower left", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    fig.suptitle(
        "Baltic MSL (Stockholm) & NAO on the Baltic Bessel Manifold: Kulikov et al. (2015) Pole Tide (P14) & Draconic (D) Spectral Lines",
        fontsize=12.2, fontweight="bold", color=INK, y=0.965,
    )

    out_png = BDIR / "baltic_nao_draconic_pole_tide_spectrum.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
