#!/usr/bin/env python3
"""
4-Panel Dashboard: Clock Pinning & Half-Split Stationarity Audit (BAL4, 1880-2026)
==================================================================================
Full monthly resolution (no 12-mo boxcar), full 1880-2026 span on time series.
  Panel A: Annual Time-Base (YEAR) Sweep on 73-yr Cross-Half OOS (H1<->H2) at H=1, H=6, H=16
  Panel B: Tropical (27.321582 d) vs Sidereal (27.321662 d) & Meeus Ch.47 T^2 Secular Drift
  Panel C: Independent H1 (1880-1953) vs H2 (1953-2026) Constituent Phase & Amplitude Stationarity
  Panel D: Full-Span 1880-2026 Cross-Half Blind Forecast on baltic_3pt_na at Optimal YEAR=365.2450 d (H=6)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_clock_stationarity import load_bal4, build_warne_forcing, eval_sin_ols, WARNE, MID_YEAR

OUT_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/bal4_meeus_drac")
RES = json.loads((OUT_DIR / "clock_stationarity_results.json").read_text())

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
GOLD     = "#d97706"
SLATE    = "#475569"


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10.6, fontweight="bold", pad=8, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.2, color="#1e293b")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.2, color="#1e293b")
    ax.tick_params(labelsize=8.2, colors="#334155")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "Baltic MSL (BAL4, 1880-2026): Annual Clock Pinning, Tropical vs. Sidereal Month & 73-yr Half-Split Stationarity",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    # --- Panel A: YEAR Sweep on 73-yr Cross-Half Symmetric OOS ---
    ax = axes[0, 0]
    sw = RES["year_sweep"]
    yrs = [r["year_len"] for r in sw]
    ax.plot(yrs, [r["H6_sym"]  for r in sw], "-",  color=MOD_RED,  lw=2.3, label="H=1..6  Cross-Half Sym HO (peak 365.2450d: +0.275)")
    ax.plot(yrs, [r["H1_sym"]  for r in sw], "--", color=OBS_BLUE, lw=1.9, label="H=1     Cross-Half Sym HO (peak 365.2455d: +0.250)")
    ax.plot(yrs, [r["H16_sym"] for r in sw], "-",  color=TEAL,     lw=1.9, label="H=1..16 Cross-Half Sym HO (peak 365.2440d: +0.218)")
    ref_lines = [
        ("Tropical\n365.2422", 365.242189, "#0f172a", 0.03),
        ("Warne\n365.2496",    365.249575, GOLD,      0.03),
        ("Sidereal\n365.2564", 365.256363, "#991b1b", 0.03),
        ("Anom.\n365.2596",    365.259636, SLATE,     0.03),
    ]
    for lbl, xv, col, ytxt in ref_lines:
        ax.axvline(xv, color=col, ls=":", lw=1.2, alpha=0.85)
        ax.text(xv + 0.0003, ytxt, lbl, fontsize=7.0, color=col, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(365.238, 365.264)
    ax.set_ylim(0.01, 0.31)
    style_ax(ax, "A. Annual Time-Base (YEAR) Sweep: 73-yr Cross-Half OOS (H1 <-> H2, BAL4)",
             ylabel="4-Leg Symmetric Cross-Half HO (r)", xlabel="Annual Clock Length YEAR (days)")
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", framealpha=0.93)

    # --- Panel B: Tropical vs Sidereal 27.3216 d & Secular T^2 ---
    ax = axes[0, 1]
    p2 = RES["trop_vs_sid_secular"]
    lbls = [
        "Warne Yr +\nTrop 27.32158\n(no T²)",
        "Warne Yr +\nSid 27.32166\n(no T²)",
        "Warne Yr +\nTrop 27.32158\n(+T²)",
        "Warne Yr +\nSid 27.32166\n(+T²)",
        "Trop Yr +\nTrop 27.32158\n(+T²)",
        "Sid Yr +\nSid 27.32166\n(+T²)",
    ]
    x = np.arange(len(p2))
    w = 0.27
    v1  = [r["H1_sym"]  for r in p2]
    v6  = [r["H6_sym"]  for r in p2]
    v16 = [r["H16_sym"] for r in p2]
    b1  = ax.bar(x - w, v1,  width=w, color=OBS_BLUE, alpha=0.85, label="H=1 Sym Cross-Half HO")
    b6  = ax.bar(x,     v6,  width=w, color=MOD_RED,  alpha=0.88, label="H=6 Sym Cross-Half HO")
    b16 = ax.bar(x + w, v16, width=w, color=TEAL,     alpha=0.88, label="H=16 Sym Cross-Half HO (high windings)")
    for bars in [b1, b6, b16]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:+.2f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.3)
    ax.set_ylim(0.0, 0.345)
    style_ax(ax, "B. Tropical vs. Sidereal 27.3216 d (6.9 s diff) & Meeus Ch. 47 Secular T²",
             ylabel="4-Leg Symmetric Cross-Half HO (r)")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="white")

    # --- Panel C: H1 vs H2 Phase Drift (Independent lt.exe REFINE on Each 73-yr Half) ---
    ax = axes[1, 0]
    dr = RES["phase_drift_H1_vs_H2"]
    y_pos = np.arange(len(dr))[::-1]
    deg_vals = [abs(np.degrees(r["dph_rad"])) for r in dr]
    cols = [TEAL if d < 5.0 else (GOLD if d < 15.0 else MOD_RED) for d in deg_vals]
    ax.barh(y_pos, deg_vals, color=cols, alpha=0.88, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['name']}  (A: {r['amp_H1']:+.3f} vs {r['amp_H2']:+.3f})" for r in dr], fontsize=7.6)
    for yp, r, dv in zip(y_pos, dr, deg_vals):
        sgn = "+" if r["dph_rad"] >= 0 else "-"
        ax.text(dv + 1.0, yp, f"{sgn}{dv:.1f}°", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.axvline(5.0, color=TEAL, ls="--", lw=1.0, alpha=0.7)
    ax.text(6.0, 6.45, "Stationary (<5°/73yr)", fontsize=7.6, color=TEAL, fontweight="bold")
    ax.set_xlim(0, 65)
    style_ax(ax, "C. H1 (1880-1953) vs. H2 (1953-2026) Independent REFINE Phase Drift",
             xlabel="|Δφ| Between First and Second 73-yr Halves (degrees)")

    # --- Panel D: Full-Span 1880-2026 Blind Cross-Half Forecast on baltic_3pt_na (YEAR=365.2450 d, H=6) ---
    ax = axes[1, 1]
    legs = load_bal4()
    t, y = legs["baltic_3pt_na.dat"]
    D = build_warne_forcing(t, 365.2450)
    m1, m2 = t < MID_YEAR, t >= MID_YEAR
    k_mlr = float(WARNE["LTE_Freq"])
    tr12, ho12, pred12 = eval_sin_ols(D, y, m1, m2, 6, k_mlr)
    tr21, ho21, pred21 = eval_sin_ols(D, y, m2, m1, 6, k_mlr)
    # Show H1->H2 full span (trained 1880-1953, blind forecast 1953-2026)
    ax.axvspan(MID_YEAR, 2026.0, color="#fef3c7", alpha=0.45, label="73-yr Blind Forward Half (H2: 1953-2026)")
    ax.plot(t, y, color=OBS_BLUE, lw=0.75, alpha=0.85, label="Observed baltic_3pt_na (monthly)")
    ax.plot(t, pred12, color=MOD_RED, lw=0.75, alpha=0.90,
            label=f"YEAR=365.2450 d, H=6 (H1 TR {tr12:+.3f} -> H2 Blind HO {ho12:+.3f}; rev H2->H1 {ho21:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(MID_YEAR, color="#92400e", ls="--", lw=1.1)
    ax.set_xlim(1880.0, 2026.0)
    style_ax(ax, "D. Full Span 1880-2026: 73-yr Blind H1->H2 Forecast on baltic_3pt_na",
             ylabel="Baltic MSL Anomaly (mm, monthly)", xlabel="Year")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "bal4_clock_stationarity.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
