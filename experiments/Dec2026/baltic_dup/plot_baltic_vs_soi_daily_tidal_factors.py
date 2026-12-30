#!/usr/bin/env python3
"""
Daily Tidal Factor Comparison: Baltic MSL (baltic_dup) vs. Exact Native Ada SOI
===============================================================================
Directly compares the daily tidal forcing inputs (before the annual impulse gate)
over the exact shared 57-year daily span 1962.01-2019.03 (N = 20,829 days):
  - Baltic MSL daily tidal factor T_Baltic(t): baltic_dup/post/dlod_compare.csv Col 3
    (CC = +0.9527 with astronomical dLOD; Tropical 27.32 d + Draconic 27.21 d dominated)
  - Exact Native Ada SOI daily tidal factor O_SOI(t): MEEUS_NA evaluated daily with
    exact +-1 month K/L stencil (Mf 13.66 d + Mm 27.55 d dominated)

Produces:
  - baltic_vs_soi_daily_tidal_factors.png
  - baltic_vs_soi_daily_tidal_factors.json
"""

import json
import math
import sys
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BDIR = Path(__file__).resolve().parent
SOI_DIR = BDIR.parent / "soi_xlsm_exact_ada"
sys.path.insert(0, str(SOI_DIR))
from plot_daily_tidal_factor_and_histogram import eval_meeus_na_daily, EPHEM_DAILY, YR


def znorm(v):
    return (v - np.mean(v)) / np.std(v)


def main():
    # 1. Load Baltic daily tidal factor from native Ada dlod_compare.csv (1962.01..2019.03)
    dc = np.loadtxt(BDIR / "post/dlod_compare.csv", delimiter=",")
    t_b, dlod_ref, T_b_raw = dc[:, 0], dc[:, 1], dc[:, 2]

    # 2. Evaluate Exact Ada SOI daily tidal factor O_SOI(t) on ephemeris_daily.csv and interpolate to t_b
    p_soi = json.loads((SOI_DIR / "lt.exe.p").read_text())
    ep = np.loadtxt(EPHEM_DAILY, delimiter=",", skiprows=1)
    _, _, O_soi_full = eval_meeus_na_daily(ep[:, 0], ep[:, 1], ep[:, 2], p_soi["meeus_c"], step=1.0 / 12.0)
    O_s_raw = np.interp(t_b, ep[:, 0], O_soi_full)

    # Z-score both for direct apples-to-apples comparison
    zb = znorm(T_b_raw)
    zs = znorm(O_s_raw)
    cc_daily = float(np.corrcoef(zb, zs)[0, 1])
    cc_b_dlod = float(np.corrcoef(T_b_raw, dlod_ref)[0, 1])
    cc_s_dlod = float(np.corrcoef(O_s_raw, dlod_ref)[0, 1])

    def dist_stats(z):
        return {
            "min": round(float(z.min()), 3),
            "max": round(float(z.max()), 3),
            "skewness": round(float(np.mean(z ** 3)), 4),
            "excess_kurtosis": round(float(np.mean(z ** 4) - 3.0), 4),
            "p05_p95": [round(float(np.percentile(z, 5)), 3), round(float(np.percentile(z, 95)), 3)],
        }

    # 3. Simultaneous harmonic OLS of top named lunar constituents on z-scored series (RMS = 1)
    f_N = 0.05376296444961146
    f_p = 0.1129854756618563
    f_Mm = 13.255069183153262
    f_Tr = f_Mm + f_p
    f_Dr = f_Tr + f_N
    f_Ev2 = f_Mm + 2.0 * f_p
    f_Mf = 2.0 * f_Tr
    f_Ssa = 2.0
    f_Ev = f_Mm - f_Ssa + 2.0 * f_p

    lines = [
        ("Mf (13.661 d)",       f_Mf),
        ("Tropical (27.322 d)", f_Tr),
        ("Draconic (27.212 d)", f_Dr),
        ("Mm (27.555 d)",       f_Mm),
        ("Mf' (13.633 d)",      f_Mf + f_N),
        ("Mf+2N (13.606 d)",    f_Mf + 2.0 * f_N),
        ("Evective (27.093 d)", f_Ev2),
        ("Mn Nodal (18.60 yr)", f_N),
        ("2N Nodal (9.30 yr)",  2.0 * f_N),
        ("2p Perigee (4.42 yr)",2.0 * f_p),
        ("Mt (9.133 d)",        f_Mf + f_Mm),
        ("Evection (31.812 d)", f_Ev),
    ]
    X = [np.ones(len(t_b))]
    for _, fq in lines:
        X.append(np.cos(2.0 * np.pi * fq * t_b))
        X.append(np.sin(2.0 * np.pi * fq * t_b))
    X = np.column_stack(X)
    bb = np.linalg.lstsq(X, zb, rcond=None)[0]
    bs = np.linalg.lstsq(X, zs, rcond=None)[0]

    const_cmp = []
    for i, (nm, fq) in enumerate(lines):
        ab = float(np.hypot(bb[1 + 2 * i], bb[2 + 2 * i]))
        as_ = float(np.hypot(bs[1 + 2 * i], bs[2 + 2 * i]))
        const_cmp.append({"name": nm, "baltic_z_amp": round(ab, 4), "soi_z_amp": round(as_, 4)})

    summary = {
        "n_days": int(len(t_b)),
        "span_years": [round(float(t_b[0]), 4), round(float(t_b[-1]), 4)],
        "cc_daily_baltic_vs_soi": round(cc_daily, 4),
        "cc_baltic_vs_dlod": round(cc_b_dlod, 5),
        "cc_soi_vs_dlod": round(cc_s_dlod, 5),
        "baltic_z_stats": dist_stats(zb),
        "soi_z_stats": dist_stats(zs),
        "constituent_z_amplitudes": const_cmp,
    }
    (BDIR / "baltic_vs_soi_daily_tidal_factors.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    # -------------------------------------------------------------------------
    # Figure: 3 rows (Row 1: 57-yr envelopes, Row 2: 120-day daily zoom,
    #                 Row 3 left: Amplitude PDF histogram, right: Constituent bar chart)
    # -------------------------------------------------------------------------
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, ORANGE, GRAY = "#1f6feb", "#d62728", "#d97706", "#777777"

    fig = plt.figure(figsize=(15.5, 12.2), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.95, 1.15], hspace=0.40, wspace=0.32, top=0.90)

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.8)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    # Panel A: 57-year 60-day max/min envelopes of both daily tidal factors
    axA = fig.add_subplot(gs[0, :])
    win = 60
    pad = lambda v: np.pad(v, win // 2, mode="edge")
    up_b = swv(pad(zb), win + 1).max(1)[:len(t_b)]
    lo_b = swv(pad(zb), win + 1).min(1)[:len(t_b)]
    up_s = swv(pad(zs), win + 1).max(1)[:len(t_b)]
    lo_s = swv(pad(zs), win + 1).min(1)[:len(t_b)]

    axA.fill_between(t_b, lo_b, up_b, color=BLUE, alpha=0.22)
    axA.plot(t_b, up_b, color=BLUE, lw=1.25, label=f"Baltic MSL 60-d envelope (CC vs dLOD = {cc_b_dlod:+.3f})")
    axA.plot(t_b, lo_b, color=BLUE, lw=1.25)
    axA.fill_between(t_b, lo_s, up_s, color=RED, alpha=0.18)
    axA.plot(t_b, up_s, color=RED, lw=1.25, ls="--", label=f"Exact Ada SOI 60-d envelope (CC vs dLOD = {cc_s_dlod:+.3f})")
    axA.plot(t_b, lo_s, color=RED, lw=1.25, ls="--")
    for i, ms in enumerate((1969.3, 1987.7, 2006.3)):
        axA.axvline(ms, color=ORANGE, lw=1.1, ls="--", label="Major lunar standstill (18.6 yr)" if i == 0 else None)
    for i, ms in enumerate((1978.6, 1997.2, 2015.8)):
        axA.axvline(ms, color=GRAY, lw=1.0, ls=":", label="Minor lunar standstill" if i == 0 else None)
    axA.axhline(0, color=GRAY, lw=0.6, alpha=0.45)
    axA.set_xlim(t_b[0], t_b[-1])
    axA.set_ylim(-3.4, 3.6)
    axA.set_ylabel("Standardized Forcing (σ)", fontsize=9.3, color=INK)
    axA.set_title(
        f"A. 57-Year Daily Tidal Factor Envelopes (1962–2019, N = {len(t_b):,} d): Baltic MSL (Blue) vs. Exact Ada SOI (Red)  |  Daily r = {cc_daily:+.3f}",
        loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=6,
    )
    axA.legend(loc="upper right", ncol=4, fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: 120-day daily zoom (Jan-Apr 2016)
    axB = fig.add_subplot(gs[1, :])
    a, b = 2016.0, 2016.0 + 120.0 / YR
    zm = (t_b >= a) & (t_b <= b)
    dd = (t_b[zm] - a) * YR
    axB.plot(dd, zb[zm], color=BLUE, lw=1.55, label="Baltic MSL Daily Tidal Factor (Mf 13.66 d + Mf' 13.63 d + 12× Mt 9.13 d)")
    axB.plot(dd, zs[zm], color=RED, lw=1.40, ls="--", label="Exact Ada SOI Daily Tidal Factor (Mf 13.66 d + Mm 27.55 d + Evective 27.09 d)")
    axB.axhline(0, color=GRAY, lw=0.6, alpha=0.5)
    axB.set_xlim(0, 120)
    axB.set_ylim(-2.6, 2.8)
    axB.set_xlabel("Days from 2016-01-01", fontsize=9.2, color=INK)
    axB.set_ylabel("Standardized Forcing (σ)", fontsize=9.3, color=INK)
    axB.set_title(
        "B. Jan–Apr 2016 Daily Zoom: Baltic MSL (dLOD-locked Mf + 12× Mt, Blue) vs. Exact Ada SOI (MEEUS_NA Mf + Mm, Red)",
        loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=6,
    )
    axB.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Overlaid Amplitude Distribution Histogram (z-scored PDF)
    axC = fig.add_subplot(gs[2, 0])
    bins = np.linspace(-3.3, 3.3, 67)
    sb_st, ss_st = summary["baltic_z_stats"], summary["soi_z_stats"]
    axC.hist(zb, bins=bins, density=True, color=BLUE, alpha=0.40, edgecolor=BLUE, lw=0.7,
             label=f"Baltic MSL (skew={sb_st['skewness']:+.2f}, kurt={sb_st['excess_kurtosis']:+.2f})")
    axC.hist(zs, bins=bins, density=True, histtype="step", color=RED, lw=1.9,
             label=f"Exact Ada SOI (skew={ss_st['skewness']:+.2f}, kurt={ss_st['excess_kurtosis']:+.2f})")
    xg = np.linspace(-3.3, 3.3, 300)
    gauss = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * xg ** 2)
    axC.plot(xg, gauss, color=INK, lw=1.3, ls="--", label="Standard Gaussian N(0, 1)")
    axC.set_xlim(-3.3, 3.3)
    axC.set_ylim(0, 0.56)
    axC.set_xlabel("Standardized Daily Tidal Factor Amplitude (σ)", fontsize=9.2, color=INK)
    axC.set_ylabel("Probability Density", fontsize=9.2, color=INK)
    axC.set_title("C. Daily Tidal Factor Amplitude Distribution (PDF)",
                  loc="left", fontsize=10.3, fontweight="bold", color=INK, pad=6)
    axC.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: Side-by-side Normalized Constituent Amplitude Histogram (Top 12 Lunar Lines)
    axD = fig.add_subplot(gs[2, 1])
    y_pos = np.arange(len(const_cmp))
    h = 0.38
    labs = [c["name"] for c in const_cmp][::-1]
    ab_v = [c["baltic_z_amp"] for c in const_cmp][::-1]
    as_v = [c["soi_z_amp"] for c in const_cmp][::-1]

    axD.barh(y_pos + h / 2, ab_v, height=h, color=BLUE, alpha=0.85, edgecolor=INK, lw=0.45, label="Baltic MSL (z-amp)")
    axD.barh(y_pos - h / 2, as_v, height=h, color=RED, alpha=0.85, edgecolor=INK, lw=0.45, label="Exact Ada SOI (z-amp)")
    axD.set_yticks(y_pos)
    axD.set_yticklabels(labs, fontsize=8.3, color=INK)
    axD.set_xlim(0, max(max(ab_v), max(as_v)) * 1.15)
    axD.set_xlabel("Harmonic Amplitude (in σ units of daily tidal factor)", fontsize=9.2, color=INK)
    axD.set_title("D. Constituent Amplitude Comparison (Baltic vs. SOI)",
                  loc="left", fontsize=10.3, fontweight="bold", color=INK, pad=6)
    axD.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    fig.suptitle(
        "Daily Tidal Factor Comparison: Baltic MSL (dLOD / Mf + Mf' + 12× Mt, Blue) vs. Exact Native Ada SOI (MEEUS_NA / Mf + Mm + Evective, Red)",
        fontsize=11.9, fontweight="bold", color=INK, y=0.965,
    )

    out_png = BDIR / "baltic_vs_soi_daily_tidal_factors.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
