#!/usr/bin/env python3
"""Daily (non-impulsed) tidal forcing V(t) for the Mode B blind discovery winner
(Track 2 Depth 5: Pure Tropical-Year Meeus CEQ + 5 blindly-discovered lunar lines),
in the exact same 5-row layout (A, B, C, D, E1/E2) as daily_tidal_forcing.png and
daily_tidal_forcing_tnona.png.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

from mode_b_beam_discovery import PureTropicalCEQModel

YR = 365.242189


def main():
    d5 = json.loads((HERE / "mode_b_ceq_depth5_summary.json").read_text())
    terms = [(tr[0], tr[1], tr[2]) for tr in d5["terms"]]
    names = d5["names"]

    ceq = PureTropicalCEQModel(1960, 2026, phi_imp=0.167, sig_d=3.5, rho1=0.997)
    t_d = ceq.t_d_trop
    V_dist = ceq.d.copy()
    V_decl = 0.5 * ceq.q2.copy()
    V_5cos = np.zeros_like(t_d)
    for freq, amp, ph in terms:
        V_5cos += amp * np.cos(2.0 * np.pi * freq * t_d + ph)
    V_tot = V_dist + V_decl + V_5cos

    # Variance breakdown
    v_tot = float(np.var(V_tot))
    pct_dist = 100.0 * float(np.var(V_dist)) / v_tot
    pct_decl = 100.0 * float(np.var(V_decl)) / v_tot
    pct_5cos = 100.0 * float(np.var(V_5cos)) / v_tot
    print(f"Mode B CEQ-5cos daily V(t) variance share: (r0/r)^3={pct_dist:.1f}%, 0.5*cos(2*dec)={pct_decl:.1f}%, 5 discovered lines={pct_5cos:.1f}%")

    # 60-day rolling max/min envelope for Panel A
    w60 = 60
    pad = w60 // 2
    vp = np.pad(V_tot, (pad, w60 - 1 - pad), mode="edge")
    win = swv(vp, w60)
    env_hi = win.max(axis=1)
    env_lo = win.min(axis=1)

    # Major lunar standstills (18.613-yr cycle)
    standstills = [1969.2, 1987.8, 2006.4, 2025.0]
    min_standstills = [1978.5, 1997.1, 2015.7]

    # Amplitude spectrum on 1960-2026 (Hann window)
    dt_yr = float(t_d[1] - t_d[0])
    hann = np.hanning(len(V_tot))
    spec = 2.0 * np.abs(np.fft.rfft((V_tot - V_tot.mean()) * hann)) / np.sum(hann)
    freqs = np.fft.rfftfreq(len(V_tot), d=dt_yr)  # cyc/yr
    periods_d = np.where(freqs > 0, YR / freqs, np.inf)

    fig = plt.figure(figsize=(14.5, 15.0))
    gs = fig.add_gridspec(5, 2, height_ratios=[1.05, 1.0, 1.05, 1.15, 1.05])
    fig.suptitle(
        "Mode B Blind Discovery Winner (CEQ-5cos, 13 Total DOF) — Non-Impulsed Daily Tidal Forcing V(t)\n"
        f"Base: (r0/r)^3 ({pct_dist:.0f}%) + 0.5*cos(2*dec) ({pct_decl:.0f}%) + 5 Discovered Lines ({pct_5cos:.0f}%): "
        "Evective, Mqm, Mf, Drac, Mf'+Mm",
        fontsize=12.0, fontweight="bold"
    )

    # Panel A: Full 1960-2026 daily V(t) + 60-day envelope vs 18.6-yr lunar standstills
    axA = fig.add_subplot(gs[0, :])
    axA.plot(t_d, V_tot, color="#9ab8d9", lw=0.35, alpha=0.7, label="Daily V(t) (non-impulsed)")
    axA.plot(t_d, env_hi, color="#1f4e8c", lw=1.1, label="60-day max/min envelope")
    axA.plot(t_d, env_lo, color="#1f4e8c", lw=1.1)
    for yr in standstills:
        axA.axvline(yr, color="#d62728", ls="--", lw=1.0, alpha=0.75)
    for yr in min_standstills:
        axA.axvline(yr, color="#2ca02c", ls=":", lw=1.0, alpha=0.75)
    axA.plot([], [], color="#d62728", ls="--", lw=1.0, label="Major lunar standstill (18.6 yr)")
    axA.plot([], [], color="#2ca02c", ls=":", lw=1.0, label="Minor lunar standstill")
    axA.set_xlim(1960, 2026)
    axA.set_ylabel("Daily V(t)")
    axA.set_title("A. Full 1960–2026 Daily Tidal Forcing V(t) & 18.6-Year Nodal Standstill Envelope", fontsize=10, fontweight="bold")
    axA.legend(loc="upper right", fontsize=8.0, ncol=4, frameon=False)
    axA.grid(True, alpha=0.25)

    # Panel B: 2015-2018 zoom (3-year span showing fortnightly/monthly beats + March impulse dates)
    axB = fig.add_subplot(gs[1, :])
    mB = (t_d >= 2015.0) & (t_d <= 2018.5)
    axB.plot(t_d[mB], V_tot[mB], color="#1f6fd6", lw=1.0, label="Daily V(t)")
    # Mark exact annual impulse sampling points (phi = 0.167 = ~March 1)
    for y_i in (2015, 2016, 2017, 2018):
        t_imp = y_i + 0.167
        v_imp = float(np.interp(t_imp, t_d, V_tot))
        axB.plot(t_imp, v_imp, "o", color="#d62728", ms=6, zorder=5)
        axB.axvline(t_imp, color="#d62728", ls=":", lw=0.8, alpha=0.6)
    axB.plot([], [], "o", color="#d62728", ms=5, label="Annual impulse sample (phi=0.167, ~Mar 1)")
    axB.set_xlim(2015.0, 2018.5)
    axB.set_ylabel("Daily V(t)")
    axB.set_title("B. 2015–2018 Daily Tidal Forcing V(t) (with Annual Impulse Sample Points)", fontsize=10, fontweight="bold")
    axB.legend(loc="upper right", fontsize=8.2, frameon=False)
    axB.grid(True, alpha=0.25)

    # Panel C: Jan-Apr 2016 component decomposition
    axC = fig.add_subplot(gs[2, :])
    mC = (t_d >= 2016.0) & (t_d <= 2016.35)
    axC.plot(t_d[mC], V_tot[mC], color="#111111", lw=1.5, label="Total daily V(t)")
    axC.plot(t_d[mC], V_dist[mC], color="#1f77b4", lw=1.1, ls="--", label="Distance (r0/r)^3 [Mm 27.55 d]")
    axC.plot(t_d[mC], V_decl[mC], color="#2ca02c", lw=1.1, ls="-.", label="Declination 0.5*cos(2*dec) [Mf 13.66 d + 18.6y nodal]")
    axC.plot(t_d[mC], V_5cos[mC], color="#d95f02", lw=1.1, ls=":", label="5 Blindly-Discovered Lines (Evective, Mqm, Mf, Drac, Mf'+Mm)")
    axC.set_xlim(2016.0, 2016.35)
    axC.set_ylabel("Component")
    axC.set_title("C. Jan–Apr 2016 Component Decomposition: Inverse-Cube Distance vs Equatorial Crossing vs 5 Discovered Lines", fontsize=10, fontweight="bold")
    axC.legend(loc="upper right", fontsize=8.0, ncol=2, frameon=False)
    axC.grid(True, alpha=0.25)

    # Panel D: Amplitude spectrum (6 - 35 days)
    axD = fig.add_subplot(gs[3, :])
    mD = (periods_d >= 6.0) & (periods_d <= 35.0)
    axD.plot(periods_d[mD], spec[mD], color="#1f6fd6", lw=1.1)
    annot_lines = [
        (6.889,  "Mqm\n6.89d*"),
        (9.120,  "Mf'+Mm\n9.12d*"),
        (13.633, "Mf' [201]\n13.63d"),
        (13.661, "Mf\n13.66d*"),
        (13.777, "Mm2\n13.78d"),
        (14.765, "MSf\n14.77d"),
        (27.093, "Evective\n27.09d*"),
        (27.212, "Drac\n27.21d*"),
        (27.555, "Mm\n27.55d"),
        (31.812, "MSm\n31.81d"),
    ]
    ymax_D = float(spec[mD].max())
    for per_d, lbl in annot_lines:
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        amp_v = float(spec[idx])
        col = "#d62728" if "*" in lbl else "#333333"
        axD.axvline(per_d, color=col, ls=":", lw=0.7, alpha=0.55)
        axD.annotate(lbl, xy=(per_d, amp_v), xytext=(per_d, min(amp_v + 0.08 * ymax_D, ymax_D * 0.96)),
                     ha="center", va="bottom", fontsize=7.5, color=col,
                     fontweight="bold" if "*" in lbl else "normal")
    axD.set_xlim(6.0, 34.0)
    axD.set_ylim(0, ymax_D * 1.22)
    axD.set_xlabel("Period (days)")
    axD.set_ylabel("Amplitude")
    axD.set_title("D. Daily Amplitude Spectrum (6–34 days; red * = Mode B blindly-discovered lines)", fontsize=10, fontweight="bold")
    axD.grid(True, alpha=0.25)

    # Panel E1: Zoomed fortnightly band (13.4 - 14.0 d) showing Mf + Mf' [201] 18.6-yr beat
    axE1 = fig.add_subplot(gs[4, 0])
    mE1 = (periods_d >= 13.45) & (periods_d <= 13.95)
    axE1.plot(periods_d[mE1], spec[mE1], color="#1f6fd6", lw=1.3)
    for per_d, lbl, col in ((13.6334, "Mf' [201]\n13.633d", "#2ca02c"), (13.6608, "Mf\n13.661d*", "#d62728"), (13.7773, "Mm2\n13.777d", "#555555")):
        axE1.axvline(per_d, color=col, ls="--", lw=0.9, alpha=0.8)
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        axE1.text(per_d, float(spec[idx]) * 1.05 + 0.01, lbl, ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    axE1.set_xlim(13.45, 13.95)
    axE1.set_ylim(0, float(spec[mE1].max()) * 1.32)
    axE1.set_xlabel("Period (days)")
    axE1.set_ylabel("Amplitude")
    axE1.set_title("E1. Fortnightly Zoom: Mf & Mf' [201] (18.6-yr beat)", fontsize=9.5, fontweight="bold")
    axE1.grid(True, alpha=0.25)

    # Panel E2: Zoomed monthly band (26.9 - 27.8 d) showing Evective, Drac, Tropical, Mm
    axE2 = fig.add_subplot(gs[4, 1])
    mE2 = (periods_d >= 26.9) & (periods_d <= 27.8)
    axE2.plot(periods_d[mE2], spec[mE2], color="#1f6fd6", lw=1.3)
    for per_d, lbl, col in ((27.0926, "Evective\n27.093d*", "#d62728"), (27.2122, "Drac\n27.212d*", "#d62728"), (27.5546, "Mm\n27.555d", "#1f77b4")):
        axE2.axvline(per_d, color=col, ls="--", lw=0.9, alpha=0.8)
        idx = int(np.argmin(np.abs(periods_d - per_d)))
        axE2.text(per_d, float(spec[idx]) * 1.03 + 0.02, lbl, ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    axE2.set_xlim(26.9, 27.8)
    axE2.set_ylim(0, float(spec[mE2].max()) * 1.25)
    axE2.set_xlabel("Period (days)")
    axE2.set_ylabel("Amplitude")
    axE2.set_title("E2. Monthly Zoom: Evective, Draconic & Anomalistic Mm", fontsize=9.5, fontweight="bold")
    axE2.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = HERE / "daily_tidal_forcing_mode_b.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
