#!/usr/bin/env python3
"""
Redo of the bottom power-spectrum panel in baltic3pt_full_scan.png, annotated
with the anticipated aliased folding terms predicted by the primary LTE winding
(B2_rel: LTE_Freq = 130.86, Imp_Stride = 6, Hold = 0.001493, Year = 365.2496 d).

Panel A: Observed baltic_3pt_na.dat (blue) vs B2_rel model (red) Lomb-Scargle
         power spectrum (0.03 - 3.0 cpy, log scale) with color-coded primary
         annual aliases, pure Draconic FM harmonics n*fD_a & annual folds
         |m +/- n*fD_a|, and D/T/A intermodulation folding terms.
Panel B: Direct spectrum of the pure primary LTE winding sin(LTE_Freq * D_t)
         (computed from B2_rel's lunar periods alone, with zero explicit
         Aliased lines) showing where the winding actually deposits folding power.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lombscargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/wismar_mlr/baltic3pt_fit")
RUN = DIR / "B2_rel"


def pure_primary_lte_winding(t, p):
    """Compute the pure primary LTE winding sin(LTE_Freq * D_t) from the lunar
    periods alone (no explicit Aliased lines, no linear trend) to show exactly
    where the primary LTE winding deposits aliased folding power."""
    yr = float(p["Year"])
    imp_amp = float(p["Imp_Amp"])
    stride = int(p["Imp_Stride"])
    hold = float(p["Hold"])
    lte_freq = float(p["LTE_Freq"])
    offs = float(p["Offs"])
    periods = [float(x) for x in p["Periods"]]
    amps = [float(x) for x in p["PeriodsAmp"]]
    phases = [float(x) for x in p["PeriodsPhase"]]

    D = np.zeros(len(t))
    d_prev = float(p.get("Initial", 0.0))
    for i, ti in enumerate(t):
        if (i + 1) % stride == 1:
            t_days = ti * yr
            s = sum(a * np.sin(2.0 * np.pi * t_days / per + ph)
                    for a, per, ph in zip(amps, periods, phases))
            c_t = imp_amp * s
        else:
            c_t = 0.0
        d_prev = (1.0 - hold) * d_prev + hold * c_t
        D[i] = d_prev
    return np.sin(lte_freq * D + offs), D


def main():
    a = pd.read_csv(RUN / "fitted_out.csv")
    p = json.loads((RUN / "ts.dat.p").read_text())
    t, y, m = a["time"].values, a["observed"].values, a["model"].values
    yr = float(p["Year"])

    # Primary annual-aliased lunar fundamentals (cpy)
    fD = yr / 27.2122208
    fT = yr / 27.3215817
    fA = yr / 27.5545499
    d = fD - 13.0   # 0.4223 cpy (Draconic)
    tr = fT - 13.0  # 0.3685 cpy (Tropical)
    an = fA - 13.0  # 0.2555 cpy (Anomalistic)

    f = np.linspace(0.03, 3.0, 12000)
    P = lambda x: lombscargle(t, x - np.mean(x), 2.0 * np.pi * f)
    Py = P(y)
    Pm = P(m)
    norm = Py.max()
    Py /= norm
    Pm /= norm

    w_lte, D_sig = pure_primary_lte_winding(t, p)
    Pw = P(w_lte)
    Pw /= Pw.max()
    # Also compute spectrum of linear D_t (before sin(LTE_Freq * D_t) folding)
    Pd = P(D_sig)
    Pd /= Pd.max()

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15.5, 9.2), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.26}
    )

    # Color-coded folding families
    # 1) Primary annual-aliased fundamentals (gray dotted)
    prim_lines = [
        (an,      "A"),
        (tr,      "T"),
        (d,       "D"),
        (1 - d,   "1-D"),
        (1 + d,   "1+D"),
        (2 + d,   "2+D"),
    ]
    # 2) Pure Draconic LTE FM harmonics n*D and their annual folds |m +/- n*D| (amber/orange dashed)
    drac_folds = [
        (abs(3 - 7 * d),  "|3-7D|"),
        (abs(5 * d - 2),  "|5D-2|"),
        (abs(1 - 2 * d),  "|1-2D|"),
        (abs(3 * d - 1),  "|3D-1|"),
        (abs(2 - 4 * d),  "|2-4D|"),
        (abs(2 - 3 * d),  "|2-3D|"),
        (2 * d,           "2D/CW"),
        (abs(3 - 5 * d),  "|3-5D|"),
        (abs(7 * d - 2),  "|7D-2|"),
        (3 * d,           "3D"),
        (4 * d,           "4D"),
        (5 * d,           "5D"),
    ]
    # 3) Primary LTE intermodulation folding terms (D, T, A combinations) (emerald dash-dot)
    intermod_folds = [
        (d - tr,              "D-T\n(Ω)"),
        (tr - an,             "T-A\n(P)"),
        (d - an,              "D-A"),
        (abs(1 - (d + tr)),   "|1-(D+T)|"),
        (2 * (tr - an),       "2P"),
        (abs(1 - (d + an)),   "|1-(D+A)|"),
        (2 * d - an,          "2D-A"),
        (1 + 2 * (tr - an),   "1+2P"),
        (1 + 2 * an,          "1+2A/\n3D+A"),
    ]

    # --- Panel A: Observed vs Model spectrum with predicted folding markers ---
    ax1.plot(f, Py, color="#1d4ed8", lw=1.15, alpha=0.92, label="Observed baltic_3pt_na.dat")
    ax1.plot(f, Pm, color="#dc2626", lw=1.05, alpha=0.85, label="B2_rel LTE+Bessel Model")
    ax1.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)

    for x, lbl in prim_lines:
        ax1.axvline(x, color="#64748b", ls=":", lw=0.9, alpha=0.75, zorder=0)
        ax1.text(x, 1.03, lbl, ha="center", va="bottom", fontsize=7.6, color="#475569", fontweight="bold")

    # Stagger vertical heights slightly to prevent any label collision
    for i, (x, lbl) in enumerate(drac_folds):
        ax1.axvline(x, color="#d97706", ls="--", lw=0.95, alpha=0.80, zorder=1)
        y_pos = 1.13 if (i % 2 == 0) else 1.22
        ax1.text(x, y_pos, lbl, ha="center", va="bottom", fontsize=7.4, color="#b45309", fontweight="bold")

    for i, (x, lbl) in enumerate(intermod_folds):
        ax1.axvline(x, color="#059669", ls="-.", lw=0.95, alpha=0.80, zorder=1)
        y_pos = 0.90 if x < 0.25 else (0.86 if x < 0.7 else 0.78)
        if lbl.startswith("D-T"):
            y_pos = 0.78
        elif lbl.startswith("T-A"):
            y_pos = 0.76
        elif lbl.startswith("D-A"):
            y_pos = 0.66
        elif lbl.startswith("|1-(D+T)"):
            y_pos = 0.80
        elif lbl == "2P":
            y_pos = 0.66
        elif lbl.startswith("|1-(D+A)"):
            y_pos = 0.74
        elif lbl == "2D-A":
            y_pos = 0.72
        elif lbl == "1+2P":
            y_pos = 0.58
        elif lbl.startswith("1+2A"):
            y_pos = 0.56
        ax1.text(x, y_pos, lbl, ha="center", va="bottom", fontsize=7.2, color="#047857",
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78))

    # Legend proxies for the 3 line families
    ax1.plot([], [], color="#64748b", ls=":", lw=1.2, label="Primary annual aliases (D=0.422, T=0.369, A=0.256)")
    ax1.plot([], [], color="#d97706", ls="--", lw=1.2, label="Draconic LTE FM harmonics nD & folds |m ± nD| (n=2..7)")
    ax1.plot([], [], color="#059669", ls="-.", lw=1.2, label="D/T/A LTE intermodulation folds (D−T, T−A, |1−(D+A)|, 2D−A, …)")

    ax1.set_ylim(0, 1.32)
    ax1.set_ylabel("LS Power (data max = 1)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8.2, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", ncol=3)
    ax1.set_title(
        "A. Observed baltic_3pt_na.dat Power Spectrum vs. Anticipated Aliased Folding Terms from Primary LTE Winding (LTE_Freq = 130.9, β_D ≈ 9.4, β_A ≈ 6.3, β_T ≈ 3.8)",
        loc="left", fontweight="bold", fontsize=10.2, color="#0f172a", pad=38
    )

    # --- Panel B: Pure primary LTE winding sin(LTE_Freq * D_t) vs linear D_t ---
    ax2.plot(f, Pd, color="#94a3b8", lw=1.0, alpha=0.85, label="Linear forcing D_t before LTE winding (max = 1)")
    ax2.plot(f, Pw, color="#dc2626", lw=1.1, alpha=0.92,
             label="Pure primary LTE winding sin(LTE_Freq · D_t) alone — zero explicit Aliased lines (max = 1)")
    ax2.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)

    for x, _ in prim_lines:
        ax2.axvline(x, color="#64748b", ls=":", lw=0.8, alpha=0.55, zorder=0)
    for x, _ in drac_folds:
        ax2.axvline(x, color="#d97706", ls="--", lw=0.85, alpha=0.60, zorder=0)
    for x, _ in intermod_folds:
        ax2.axvline(x, color="#059669", ls="-.", lw=0.85, alpha=0.60, zorder=0)

    ax2.set_xscale("log")
    ax2.set_xlim(0.03, 3.0)
    ax2.set_ylim(0, 1.12)
    ax2.set_xticks([0.05, 0.1, 0.2, 0.3, 0.5, 0.844, 1.0, 1.5, 2.0])
    ax2.set_xticklabels(["0.05", "0.1", "0.2", "0.3", "0.5", "0.844\n(CW)", "1.0", "1.5", "2.0"])
    ax2.set_xlabel("Frequency (cycles/yr, log scale)")
    ax2.set_ylabel("Normalized LS Power")
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.93)
    ax2.set_title(
        "B. Predicted Folding Comb Generated Directly by sin(LTE_Freq · D_t) Alone (Before Any Explicit Aliased Terms) — Showing How High-Order FM Folds Back Into 0.05–2.5 cpy",
        loc="left", fontweight="bold", fontsize=10.2, color="#0f172a"
    )

    out_png = DIR / "baltic3pt_lte_folding_spectrum.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")

    # Print quantitative hit table of top observed peaks vs nearest predicted folding term
    all_pred = ([(x, lbl, "Primary") for x, lbl in prim_lines] +
                [(x, lbl, "Drac FM") for x, lbl in drac_folds] +
                [(x, lbl.replace("\n", " "), "Intermod") for x, lbl in intermod_folds])
    idx = np.where((Py[1:-1] > Py[:-2]) & (Py[1:-1] > Py[2:]) & (Py[1:-1] > 0.30))[0] + 1
    idx = idx[np.argsort(Py[idx])[::-1]]
    print("\nTop observed peaks vs nearest predicted primary-LTE folding line:")
    for i in idx[:16]:
        fo = f[i]
        best_p = min(all_pred, key=lambda item: abs(item[0] - fo))
        print(f"  obs {fo:.4f} cpy (P={Py[i]:.3f})  <-->  {best_p[1]:<12s} [{best_p[2]:<8s}] at {best_p[0]:.4f} cpy  (df = {fo - best_p[0]:+.4f})")


if __name__ == "__main__":
    main()
