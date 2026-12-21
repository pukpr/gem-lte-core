#!/usr/bin/env python3
"""Daily tidal forcing O(t) (before the annual impulse gate) for na_forcing_mm.xlsm::TnoNa and ::main,
in the exact same 5-row layout (A, B, C, D, E1, E2) as experiments/Dec2026/na_forcing_gist/daily_tidal_forcing.png.

Evaluates the exact workbook formulas on ephemeris_daily.csv (1960-2026), verifies r against the monthly
workbook column O, and highlights:
  A. Full 1960-2026 daily O(t) + 60-day max/min envelope vs 18.6-yr lunar standstills
  B. 2015-2018 daily O(t) vs monthly workbook samples (column O)
  C. Jan-Apr 2016: distance part M (anomalistic Mm 27.55 d) vs declination part N (tropical/fortnightly Mf 13.66 d)
  D. Amplitude spectrum (8-35 d) with named tidal lines (Mt, Mf', Mf, Msf, evective, draconic, tropical, Mm, evection)
  E1/E2. Zoomed fortnightly (Mf vs Mf', 18.6-yr beat) and monthly (tropical vs draconic 18.6-yr beat, plus Mm 27.55 d)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import na_forcing_mm_model as m_main
import na_forcing_tnona_model as m_tnona

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
GIST = DEC / "na_forcing_gist"
YR = 365.2422

# Load daily ephemeris (1960-2026) and monthly ephemeris
d = np.loadtxt(GIST / "ephemeris_daily.csv", delimiter=",", skiprows=1)
t_d, dist_d, dec_d = d.T
em = pd.read_csv(m_main.DEFAULT_EPHEM)
t_m, dist_m, dec_m = em["date"].values, em["lunar_dist_km"].values, em["lunar_decl_rad"].values


def eval_daily_tnona(t, dist, dec, p, step=1.0 / 12.0):
    K = lambda x: np.interp(x, t, dist) / 400000.0 - p["E9"]
    J = lambda x: np.interp(x, t, dec)
    Lf = lambda x: (np.abs(np.sin(J(x))) - p["E10"]) * p["B21"] + np.cos(J(x) + p["B23"]) * p["B22"] + np.cos(2 * J(x) + p["B25"]) * p["B24"]
    cs = lambda r, tv: p["cosines"][str(r)][1] * np.cos(2 * np.pi * p["cosines"][str(r)][3] * tv + p["cosines"][str(r)][2])

    def MN(tv):
        fir_K = K(tv - step) * p["B15"] + K(tv) * p["B16"] + K(tv + step) * p["B17"]
        M = fir_K * (1.0 + cs(29, tv)) + cs(27, tv) + cs(30, tv)
        fir_L = p["B18"] * Lf(tv - step) + p["B19"] * Lf(tv) + p["B20"] * Lf(tv + step)
        N = p["A51"] * (fir_L + cs(32, tv) + cs(30, tv) + cs(33, tv) + cs(28, tv) + cs(31, tv) + cs(26, tv) + cs(34, tv) + cs(35, tv))
        return M, N

    # Note TnoNa Col O uses M_{i-1}, N_{i-1} (1-month lag)
    Mp, Np = MN(t - step)
    O = (
        p["B14"] * Mp
        + (p["B10"] + p["B11"] / ((1.0 + p["B12"] * Mp) ** p["B13"])) * Np
        + Mp * Np * p["C11"]
        + (Mp ** 2) * Np * p["C12"]
        + (Mp ** 2) * p["C13"]
    )
    # Linear contributions of distance part M and declination part N to O
    cM = p["B14"] * Mp
    cN = (p["B10"] + p["B11"]) * Np
    return cM, cN, O


def eval_daily_main(t, dist, dec, p, step=1.0 / 12.0):
    K = lambda x: np.interp(x, t, dist) / 400000.0 - p["E9"]
    J = lambda x: np.interp(x, t, dec)
    Lf = lambda x: (np.abs(np.sin(J(x))) - p["E10"]) * p["B21"] + np.cos(J(x) + p["B23"]) * p["B22"] + np.cos(2 * J(x) + p["B25"]) * p["B24"]
    cs = lambda r, tv: p["cosines"][str(r)][1] * np.cos(2 * np.pi * p["cosines"][str(r)][3] * tv + p["cosines"][str(r)][2])

    def MN(tv):
        fir_K = K(tv - step) * p["B15"] + K(tv) * p["B16"] + K(tv + step) * p["B17"]
        M = fir_K * (1.0 + cs(29, tv)) + cs(33, tv) + cs(27, tv)
        fir_L = p["B18"] * Lf(tv - step) + p["B19"] * Lf(tv) + p["B20"] * Lf(tv + step)
        N = p["A51"] * (fir_L + cs(32, tv) + cs(30, tv) + cs(28, tv) + cs(31, tv) + cs(34, tv) + cs(35, tv))
        return M, N

    M0, N0 = MN(t)
    Mp, Np = MN(t - step)
    O = (
        p["C11"] * Mp + p["C12"] * Np
        + p["B14"] * (Mp ** 3) + p["B13"] * (Mp ** 3) * Np
        + p["B12"] * (Mp ** 2) + p["B11"] * (Mp ** 2) * Np
        + p["B10"] * Mp * Np
        + (p["C1"] + p["E7"] * N0) / ((p["C2"] + p["E6"] * M0) ** p["C3"])
        - p["C1"] / (p["C2"] ** p["C3"])
    )
    # Approximate linear contributions of M and N to O (first-order Taylor of rational potential + linear terms)
    dO_dM = -p["C3"] * p["C1"] * p["E6"] / (p["C2"] ** (p["C3"] + 1.0))
    dO_dN = p["E7"] / (p["C2"] ** p["C3"])
    cM = p["C11"] * Mp + dO_dM * M0
    cN = p["C12"] * Np + dO_dN * N0
    return cM, cN, O


def make_plot(sheet_label: str, cM_full, cN_full, O_full, Om_full, out_png: Path,
              lbl_M: str, lbl_N: str):
    k = (t_d >= t_d[0] + 0.18) & (t_d <= t_d[-1] - 0.18)
    t = t_d[k]; cM = cM_full[k]; cN = cN_full[k]; O = O_full[k]

    mm = (t_m >= t[0]) & (t_m <= t[-1])
    r_chk = float(np.corrcoef(np.interp(t_m[mm], t, O), Om_full[mm])[0, 1])
    print(f"[{sheet_label}] daily O sampled at sheet's monthly dates vs workbook col O: r = {r_chk:.6f}")

    # Amplitude spectrum of daily O, 1960-2026
    x = O - O.mean()
    w = np.hanning(len(x))
    nfft = 8 * len(x)
    A = np.abs(np.fft.rfft(x * w, nfft)) * 2 / w.sum()
    f = np.fft.rfftfreq(nfft, d=1.0)  # cycles per day
    per = np.where(f > 0, 1.0 / np.maximum(f, 1e-12), np.inf)

    INK, INK2, GRID = "#1f1f1f", "#666666", "#e6e6e6"
    BLUE, ORANGE, GRAY = "#2a6fdb", "#d9822b", "#8a8a8a"
    fig = plt.figure(figsize=(15, 15))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 0.9, 0.9, 0.9, 0.9], hspace=0.55, wspace=0.18)

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.grid(color=GRID, lw=0.6)

    z = lambda v: (v - v.mean()) / v.std()

    # A. 1960-2026 daily O(t) + 60-day envelope + lunar standstills
    ax = fig.add_subplot(gs[0, :])
    zO = z(O)
    ax.plot(t, zO, color=BLUE, lw=0.25)
    win = 60
    pad = lambda v: np.pad(v, win // 2, mode="edge")
    up = swv(pad(zO), win + 1).max(1)[:len(t)]
    lo = swv(pad(zO), win + 1).min(1)[:len(t)]
    ax.plot(t, up, color=INK, lw=1.0); ax.plot(t, lo, color=INK, lw=1.0)
    for ms in (1969.3, 1987.7, 2006.3, 2024.9):
        ax.axvline(ms, color=ORANGE, lw=1.2, ls="--")
    for ms in (1960.0, 1978.6, 1997.2, 2015.8):
        ax.axvline(ms, color=GRAY, lw=1.2, ls=":")
    ax.set_ylim(-3.4, 3.2)
    ax.text(1969.5, 2.75, "major lunar standstill", color=ORANGE, fontsize=9)
    ax.text(1978.8, 2.75, "minor standstill", color=INK2, fontsize=9)
    ax.set_xlim(t[0], t[-1])
    ax.set_title("A. Daily forcing O(t), 1960-2026, before the annual impulse (z-score); "
                 "black: 60-day max/min envelope, following the 18.6-yr nodal cycle", loc="left", fontsize=11, color=INK)
    style(ax)

    # B. 2015-2018 daily O(t) vs monthly workbook samples
    ax = fig.add_subplot(gs[1, :])
    a, b = 2015.0, 2018.0
    s = (t >= a) & (t <= b)
    mo = (t_m >= a) & (t_m <= b)
    scale = lambda v: (v - O.mean()) / O.std()
    ax.plot(t[s], scale(O[s]), color=BLUE, lw=0.9, label="daily O(t)")
    ax.plot(t_m[mo], scale(Om_full[mo]), "o", color=INK, ms=4, label="the sheet's monthly samples (column O)")
    ax.set_xlim(a, b)
    ax.set_ylim(-2.8, 2.8)
    ax.set_title(f"B. 2015-2018: daily O(t) (blue) and the monthly values the workbook actually uses (black dots, column O; "
                 f"daily sampled on those dates: r = {r_chk:.4f})", loc="left", fontsize=11, color=INK)
    style(ax)

    # C. Jan-Apr 2016: distance part (Mm) vs declination part (Mf)
    ax = fig.add_subplot(gs[2, :])
    a, b = 2016.0, 2016.0 + 120.0 / YR
    s = (t >= a) & (t <= b)
    dd = (t[s] - a) * YR
    ym = cM[s] - cM[s].mean()
    yn = cN[s] - cN[s].mean()
    ax.plot(dd, yn, color=BLUE, lw=1.4, label=lbl_N)
    ax.plot(dd, ym, color=ORANGE, lw=1.4, label=lbl_M)
    lim = max(np.max(np.abs(ym)), np.max(np.abs(yn))) * 1.35
    ax.set_xlim(0, 120); ax.set_ylim(-lim, lim * 1.15)
    ax.set_xlabel("days from 2016-01-01", color=INK2, fontsize=9)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    ax.set_title("C. Jan-Apr 2016: the two lunar factors that feed O(t) (centred)", loc="left", fontsize=11, color=INK)
    style(ax)

    # D. Amplitude spectrum 8-35 d with named lines
    ax = fig.add_subplot(gs[3, :])
    s = (per >= 8.0) & (per <= 35.0)
    ax.semilogy(per[s], A[s], color=BLUE, lw=0.8)
    lines = {
        "Mt 9.13": 9.13295, "Mf 13.66": 13.66083, "Mf' 13.63": 13.63342, "Msf 14.77": 14.7653,
        "Mm 27.55": 27.55455, "evective 27.09": 27.09268, "tropical 27.32": 27.32166,
        "draconic 27.21": 27.21222, "evection 31.81": 31.8120,
    }
    offs = {
        "Mt 9.13": (0, 10), "Mf 13.66": (34, 6), "Mf' 13.63": (-36, 6), "Msf 14.77": (14, 12),
        "Mm 27.55": (40, 4), "evective 27.09": (-40, 28), "tropical 27.32": (0, 22),
        "draconic 27.21": (-48, 8), "evection 31.81": (0, 10),
    }
    top = A[s].max()
    for nm_l, P_d in lines.items():
        j = np.argmin(np.abs(per - P_d))
        ax.annotate(nm_l, (P_d, A[j]), xytext=offs[nm_l], textcoords="offset points", ha="center", fontsize=8,
                    color=INK, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
    ax.set_xlim(8, 35); ax.set_ylim(top * 1e-4, top * 6)
    ax.set_xlabel("period (days)", color=INK2, fontsize=9)
    ax.set_title("D. Amplitude spectrum of the daily forcing, 1960-2026", loc="left", fontsize=11, color=INK)
    style(ax)

    # E1 & E2. Zoomed fortnightly (Mf vs Mf' = 18.6 yr beat) & monthly (tropical vs draconic = 18.6 yr beat, + Mm!)
    beat = lambda P1, P2: 1.0 / abs(1.0 / P1 - 1.0 / P2) / YR
    for col, (lo_p, hi_p, pair, title) in enumerate((
        (13.55, 13.75, ("Mf 13.66", "Mf' 13.63"), "fortnightly"),
        (27.00, 27.65, ("tropical 27.32", "draconic 27.21"), "monthly"),
    )):
        ax = fig.add_subplot(gs[4, col])
        s = (per >= lo_p) & (per <= hi_p)
        ax.plot(per[s], A[s], color=BLUE, lw=1.0)
        for nm_l, P_d in lines.items():
            if lo_p <= P_d <= hi_p:
                ax.axvline(P_d, color=ORANGE if nm_l in pair else GRAY, lw=1.0, ls="--")
                ax.text(P_d, A[s].max() * 1.02, nm_l.split()[0], ha="center", fontsize=8.5, color=INK)
        ax.set_xlim(lo_p, hi_p); ax.set_ylim(0, A[s].max() * 1.15)
        ax.set_xlabel("period (days)", color=INK2, fontsize=9)
        b_yr = beat(lines[pair[0]], lines[pair[1]])
        ax.set_title(f"E{col + 1}. {title} band: {pair[0].split()[0]} vs {pair[1].split()[0]} beat = {b_yr:.1f} yr",
                     loc="left", fontsize=11, color=INK)
        style(ax)

    fig.suptitle(f"na_forcing_mm.xlsm {sheet_label} sheet: the tidal factors behind the monthly model, evaluated daily",
                 x=0.125, ha="left", fontsize=13, color=INK, y=0.925)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    p_t = json.loads(m_tnona.DEFAULT_SEED.read_text())
    Om_t = m_tnona.forward(t_m, dist_m, dec_m, p_t)["O"]
    cM_t, cN_t, O_t = eval_daily_tnona(t_d, dist_d, dec_d, p_t)
    make_plot(
        "TnoNa (98.1% pure Mm)", cM_t, cN_t, O_t, Om_t,
        HERE / "daily_tidal_forcing_tnona.png",
        lbl_M="distance part B14*M: anomalistic month Mm 27.55 d (dominant 98.1%)",
        lbl_N="declination part (B10+B11)*N: tropical 27.32 d / Mf 13.66 d / draconic 27.21 d",
    )

    p_m = json.loads(m_main.DEFAULT_SEED.read_text())
    Om_m = m_main.forward(t_m, dist_m, dec_m, p_m)["O"]
    cM_m, cN_m, O_m = eval_daily_main(t_d, dist_d, dec_d, p_m)
    make_plot(
        "main (rational Mm + N)", cM_m, cN_m, O_m, Om_m,
        HERE / "daily_tidal_forcing_main.png",
        lbl_M="distance part M (linearized in O): anomalistic month Mm 27.55 d",
        lbl_N="declination part N (linearized in O): tropical 27.32 d / Mf 13.66 d",
    )
