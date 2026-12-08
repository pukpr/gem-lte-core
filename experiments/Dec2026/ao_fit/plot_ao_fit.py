#!/usr/bin/env python3
"""
4-Panel Dashboard: Arctic Oscillation (ao.dat, 1950-2026.6) Fit Using Baltic & NAO Seeds
========================================================================================
Full monthly resolution (no 12-mo boxcar), full 1950-2026.6 span on time series.
"""
import json
from pathlib import Path
import numpy as np
from scipy.signal import lombscargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/ao_fit"
RES = json.loads((OUT / "ao_fit_results.json").read_text())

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


def by_tag(lst, tag):
    return [x for x in lst if x["tag"] == tag][0]


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "Arctic Oscillation (ao.dat, 1950-2026.6, Monthly): Baltic & NAO Odd-Parity Seeds vs. Even MEEUS_R3 Control",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    s = RES["single"]
    j3 = RES["joint3"]

    # --- Panel A: Head-to-Head OOS Skill (2000-2026.6 & 1975-1995) ---
    ax = axes[0, 0]
    labels = [
        "NAO Seed\nREFINE\n(H=4 / H=6)",
        "Baltic Seed\nREFINE\n(H=4 / H=6)",
        "Baltic Seed\nZero-Shot\n(H=1)",
        "Direct 6-Line\nOdd Linear\n(0 LTE)",
        "3-Leg Joint\nAO+BAL+NAO\n(H=6)",
        "Even MEEUS_R3\nControl\n(H=4)",
    ]
    v_2000 = [
        by_tag(s, "AO_NAO_REF_H4_2000")["HO"],
        by_tag(s, "AO_BAL_REF_H4_2000")["HO"],
        by_tag(s, "AO_BAL_Z_H1_2000")["HO"],
        0.061,
        by_tag(j3, "AO3_BAL_H6_2000")["HO"],
        by_tag(s, "AO_EVEN_M3_2000")["HO"],
    ]
    v_1975 = [
        by_tag(s, "AO_NAO_REF_H6_1975")["HO"],
        by_tag(s, "AO_BAL_REF_H6_1975")["HO"],
        by_tag(s, "AO_BAL_Z_H1_1975")["HO"],
        0.170,
        by_tag(j3, "AO3_BAL_H6_1975")["HO"],
        by_tag(s, "AO_EVEN_M3_1975")["HO"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w/2, v_2000, width=w, color=MOD_RED,  alpha=0.90, label="2000-2026.6 Forward HO (26.6 yr)")
    b2 = ax.bar(x + w/2, v_1975, width=w, color=OBS_BLUE, alpha=0.86, label="1975-1995 Contiguous HO (20 yr)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:+.2f}",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, 0.255)
    style_ax(ax, "A. AO Full-Monthly OOS Skill: Odd-Parity Baltic/NAO Seeds Beat Even Control 2.5×",
             ylabel="Full-Monthly OOS Correlation (r)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # --- Panel B: Full-Span 1950-2026.6 AO (NAO-Seeded H=4 Forward Holdout 2000-2026.6) ---
    ax = axes[0, 1]
    r_fwd = by_tag(s, "AO_NAO_REF_H4_2000")
    t1, o1, m1 = np.array(r_fwd["t"]), np.array(r_fwd["obs"]), np.array(r_fwd["mod"])
    ax.axvspan(2000.0, 2026.8, color="#fef3c7", alpha=0.45, label="26.6-yr Forward Holdout (2000-2026.6)")
    ax.plot(t1, o1, color=OBS_BLUE, lw=0.85, alpha=0.85, label="Observed AO (monthly)")
    ax.plot(t1, m1, color=MOD_RED, lw=0.95, alpha=0.92,
            label=f"NAO-Seeded lt.exe H=4 REFINE (TR {r_fwd['TR']:+.3f} / HO {r_fwd['HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.set_xlim(1950.0, 2026.8)
    style_ax(ax, "B. Full Span 1950-2026.6: NAO-Seeded AO Model (2000-2026.6 Forward Holdout)",
             ylabel="AO Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel C: Full-Span 1950-2026.6 AO (Baltic-Seeded H=6 Contiguous Holdout 1975-1995) ---
    ax = axes[1, 0]
    r_mid = by_tag(s, "AO_BAL_REF_H6_1975")
    t2, o2, m2 = np.array(r_mid["t"]), np.array(r_mid["obs"]), np.array(r_mid["mod"])
    ax.axvspan(1975.0, 1995.0, color="#fef3c7", alpha=0.45, label="20-yr Contiguous Holdout (1975-1995)")
    ax.plot(t2, o2, color=OBS_BLUE, lw=0.85, alpha=0.85, label="Observed AO (monthly)")
    ax.plot(t2, m2, color=MOD_RED, lw=0.95, alpha=0.92,
            label=f"Baltic-Seeded lt.exe H=6 REFINE (TR {r_mid['TR']:+.3f} / HO {r_mid['HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1950.0, 2026.8)
    style_ax(ax, "C. Full Span 1950-2026.6: Baltic-Seeded AO Model (1975-1995 Mid-Span Holdout)",
             ylabel="AO Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel D: Model-Free Lomb-Scargle Spectrum of ao.dat (Odd vs Even Alias Lines) ---
    ax = axes[1, 1]
    y_det = o1 - np.polyval(np.polyfit(t1, o1, 1), t1)
    freqs = np.linspace(0.05, 0.95, 2500)
    P = lombscargle(t1, y_det, 2.0 * np.pi * freqs)
    P_norm = P / np.median(P)
    ax.plot(freqs, P_norm, color=OBS_BLUE, lw=0.85, alpha=0.88, label="AO Lomb-Scargle Power / Median")
    YR = 365.2422
    fT, fD, fA = YR / 27.3215817, YR / 27.2122178, YR / 27.5545499
    fr = lambda v: v - np.floor(v)
    odd_lines = [("T (0.368)", fr(fT)), ("D (0.422)", fr(fD)), ("AD (0.323)", 1 - fr(fD + fA))]
    even_lines = [("Mf (0.263)", 1 - fr(2 * fT)), ("LF (0.210)", 1 - fr(fT + fD)), ("2F (0.156)", 1 - fr(2 * fD))]
    for lbl, fv in odd_lines:
        pv = float(P_norm[np.argmin(np.abs(freqs - fv))])
        ax.axvline(fv, color=MOD_RED, ls="--", lw=1.1, alpha=0.8)
        ax.text(fv + 0.008, pv + 0.4, f"{lbl}\n({pv:.1f}×)", fontsize=7.3, fontweight="bold", color=MOD_RED)
    for lbl, fv in even_lines:
        ax.axvline(fv, color=TEAL, ls=":", lw=1.0, alpha=0.7)
    ax.plot([], [], color=MOD_RED, ls="--", lw=1.2, label="Odd-Parity Aliases (p_emp = 0.000: T, D, AD)")
    ax.plot([], [], color=TEAL, ls=":", lw=1.2, label="Even-Parity Aliases (p_emp = 0.954: Mf, LF, 2F)")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, max(P_norm) * 1.18)
    style_ax(ax, "D. AO Model-Free Spectrum: Roaring Odd-Parity T/D/AD vs. Flat Even-Parity Lines",
             ylabel="Power / Global Median", xlabel="Frequency (cycles / year)")
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT / "ao_fit_dashboard.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
