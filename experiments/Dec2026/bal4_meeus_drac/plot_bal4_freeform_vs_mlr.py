#!/usr/bin/env python3
"""
4-Panel Dashboard: lt.exe Free-Form LPAP ("Just Enough LTE") vs LTE_MLR.py Springboard on BAL4
==============================================================================================
Panel A: Stage 1 Harmonic Ladder Homotopy (H=1..16) on BAL4 (4-Leg Mean HO & 12-mo HO)
Panel B: Head-to-Head OOS Bar Chart (1940-1970 & 2000-2025) comparing LTE_MLR.py Springboard,
         lt.exe Free-Form LPAP (H=1 zero-shot & H=6 REFINE), MEEUS_DRAC, MEEUS_R3+IR, and Z52
Panel C: 1940-1970 Contiguous Holdout on baltic_3pt_na.dat (Obs blue, lt.exe H=6 red, MLR gray dashed)
Panel D: 2000-2025 Forward Holdout on baltic_3pt_na.dat (Obs blue, lt.exe H=6 red, MLR gray dashed)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/bal4_meeus_drac")
FF = json.loads((OUT_DIR / "bal4_freeform_homotopy_results.json").read_text())
DRAC = json.loads((OUT_DIR / "bal4_meeus_drac_results.json").read_text())

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
MLR_GRAY = "#475569"
GOLD     = "#d97706"
TEAL     = "#0d9488"


def ma12(y):
    y = np.asarray(y, dtype=float)
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#1e293b")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color="#1e293b")
    ax.tick_params(labelsize=8.5, colors="#334155")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "BAL4 Baltic MSL: lt.exe Free-Form LPAP ('Just Enough LTE', NM=1, besk=0, F9=0) vs LTE_MLR.py Springboard",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a",
    )

    # --- Panel A: Stage 1 Harmonic Ladder Homotopy (H = 1..16, Full Monthly Resolution) ---
    ax = axes[0, 0]
    s1_2000 = sorted([r for r in FF["stage1"] if r["split"] == "2000_2025"], key=lambda x: x["n_harm"])
    s1_1940 = sorted([r for r in FF["stage1"] if r["split"] == "1940_1970"], key=lambda x: x["n_harm"])
    hs = [r["n_harm"] for r in s1_2000]
    ax.plot(hs, [r["mean4_HO"] for r in s1_2000], "-o", color=MOD_RED, lw=2.2, ms=6,
            label="2000-2025 4-Leg Full-Res HO (zero polish)")
    ax.plot(hs, [r["bal_HO"] for r in s1_2000], "--s", color=MOD_RED, lw=1.5, ms=5, alpha=0.72,
            label="2000-2025 baltic_3pt Full-Res HO (zero polish)")
    ax.plot(hs, [r["mean4_HO"] for r in s1_1940], "-^", color=OBS_BLUE, lw=1.8, ms=5.5, alpha=0.85,
            label="1940-1970 4-Leg Full-Res HO (zero polish)")
    # Mark Stage 2 REFINE H=6 winners
    s2_h6_1940 = [r for r in FF["stage2"] if r["tag"] == "FF_S2_H6_1940"][0]
    s2_h6_2000 = [r for r in FF["stage2"] if r["tag"] == "FF_S2_H6_2000"][0]
    ax.scatter([6], [s2_h6_2000["mean4_HO"]], s=140, marker="*", color=GOLD, zorder=6,
               edgecolors="#0f172a", linewidths=0.7, label=f"Stage 2 REFINE H=6 (2000-25 4-Leg: {s2_h6_2000['mean4_HO']:+.3f})")
    ax.scatter([6], [s2_h6_1940["mean4_HO"]], s=100, marker="D", color=TEAL, zorder=6,
               edgecolors="#0f172a", linewidths=0.7, label=f"Stage 2 REFINE H=6 (1940-70 4-Leg: {s2_h6_1940['mean4_HO']:+.3f})")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.axvspan(1, 8, color="#fef3c7", alpha=0.28, zorder=0)
    ax.text(4.5, 0.335, "'Just Enough LTE'\nPlateau (H=1..8)", ha="center", va="top",
            fontsize=8.5, fontweight="bold", color="#92400e")
    ax.set_xticks(hs)
    ax.set_ylim(-0.08, 0.36)
    style_ax(ax, "A. Stage 1 Harmonic Homotopy & Stage 2 REFINE (Full Monthly Resolution)",
             ylabel="Full-Resolution Monthly OOS Correlation (r)", xlabel="Harmonic Ladder Upper Bound H (NM = 1)")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: Head-to-Head OOS Comparison ---
    ax = axes[0, 1]
    mlr1940 = FF["mlr_springboard"]["1940_1970"]
    mlr2000 = FF["mlr_springboard"]["2000_2025"]
    s1_h1_2000 = [r for r in FF["stage1"] if r["tag"] == "FF_S1_H1_2000_2025"][0]
    drac1940 = [r for r in DRAC["stage2"] if r["tag"] == "S2_H16_1940_IR0"][0]
    drac2000 = [r for r in DRAC["stage2"] if r["tag"] == "S2_H8_2000_IRm090"][0]

    labels = [
        "LTE_MLR\nSpringboard\n(Full H=16)",
        "LTE_MLR\nSpringboard\n(LTE H=8)",
        "lt.exe FF\nREFINE H=6\n(BAL4)",
        "lt.exe FF\nZero-Shot H=1\n(BAL4)",
        "lt.exe\nMEEUS_DRAC\n(6-term)",
        "lt.exe\nMEEUS_R3\n+IR=-0.90",
        "lt.exe Z52\nArchived\n(NM=3)",
    ]
    v_2000_raw = [
        mlr2000["full_HO"], mlr2000["lte8_HO"], s2_h6_2000["bal_HO"],
        s1_h1_2000["bal_HO"], drac2000["bal_HO"], 0.186, 0.068,
    ]
    v_2000_4lg = [
        np.nan, np.nan, s2_h6_2000["mean4_HO"],
        s1_h1_2000["mean4_HO"], drac2000["mean4_HO"], 0.134, 0.048,
    ]
    v_1940_raw = [
        mlr1940["full_HO"], mlr1940["lte8_HO"], s2_h6_1940["bal_HO"],
        [r for r in FF["stage1"] if r["tag"] == "FF_S1_H1_1940_1970"][0]["bal_HO"],
        drac1940["bal_HO"], np.nan, np.nan,
    ]

    x = np.arange(len(labels))
    w = 0.27
    b1 = ax.bar(x - w, v_1940_raw, width=w, color=OBS_BLUE, alpha=0.85,
                label="1940-1970 Raw HO (baltic_3pt)")
    b2 = ax.bar(x,     v_2000_raw, width=w, color=MOD_RED, alpha=0.88,
                label="2000-2025 Raw HO (baltic_3pt)")
    b3 = ax.bar(x + w, v_2000_4lg, width=w, color=GOLD, alpha=0.88,
                label="2000-2025 4-Leg Mean HO (BAL4)")
    for bars, vals in [(b1, v_1940_raw), (b2, v_2000_raw), (b3, v_2000_4lg)]:
        for bar, v in zip(bars, vals):
            if np.isnan(v):
                continue
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + (0.008 if v >= 0 else -0.022),
                    f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.0, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(-0.08, 0.40)
    style_ax(ax, "B. Head-to-Head Out-of-Sample Skill vs LTE_MLR Springboard & Legacy Baselines",
             ylabel="Raw Monthly OOS Correlation (r)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # --- Panel C: Full Span 1880-2026 (1940-1970 Contiguous Holdout, Full Monthly Resolution) ---
    ax = axes[1, 0]
    t1 = np.array(s2_h6_1940["leg1"]["t"])
    o1 = np.array(s2_h6_1940["leg1"]["obs"])
    m1 = np.array(s2_h6_1940["leg1"]["mod"])
    tm1 = np.array(mlr1940["t"])
    mm1 = np.array(mlr1940["mod_full"])
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.45, label="30-yr Holdout (1940-1970)")
    ax.plot(t1, o1, color=OBS_BLUE, lw=0.75, alpha=0.85, label="Observed baltic_3pt_na (monthly)")
    ax.plot(t1, m1, color=MOD_RED, lw=0.75, alpha=0.88,
            label=f"lt.exe FF H=6 REFINE (TR {s2_h6_1940['bal_TR']:+.3f} / HO {s2_h6_1940['bal_HO']:+.3f}; 4-Leg {s2_h6_1940['mean4_HO']:+.3f})")
    ax.plot(tm1, mm1, color=MLR_GRAY, lw=0.65, ls="--", alpha=0.75,
            label=f"LTE_MLR.py Springboard (TR {mlr1940['full_TR']:+.3f} / HO {mlr1940['full_HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1880.0, 2026.0)
    style_ax(ax, "C. Full Span 1880-2026: 1940-1970 Holdout on baltic_3pt_na (Monthly)",
             ylabel="Baltic MSL Anomaly (mm, monthly)", xlabel="Year")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel D: Full Span 1880-2026 (2000-2025 Forward Holdout, Full Monthly Resolution) ---
    ax = axes[1, 1]
    t2 = np.array(s2_h6_2000["leg1"]["t"])
    o2 = np.array(s2_h6_2000["leg1"]["obs"])
    m2 = np.array(s2_h6_2000["leg1"]["mod"])
    tm2 = np.array(mlr2000["t"])
    mm2 = np.array(mlr2000["mod_lte8"])
    ax.axvspan(2000.0, 2026.0, color="#fef3c7", alpha=0.45, label="25-yr Forward Holdout (2000-2025)")
    ax.plot(t2, o2, color=OBS_BLUE, lw=0.75, alpha=0.85, label="Observed baltic_3pt_na (monthly)")
    ax.plot(t2, m2, color=MOD_RED, lw=0.75, alpha=0.88,
            label=f"lt.exe FF H=6 REFINE (TR {s2_h6_2000['bal_TR']:+.3f} / HO {s2_h6_2000['bal_HO']:+.3f}; 4-Leg {s2_h6_2000['mean4_HO']:+.3f})")
    ax.plot(tm2, mm2, color=MLR_GRAY, lw=0.65, ls="--", alpha=0.75,
            label=f"LTE_MLR.py Springboard H=8 (TR {mlr2000['lte8_TR']:+.3f} / HO {mlr2000['lte8_HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1880.0, 2026.0)
    style_ax(ax, "D. Full Span 1880-2026: 2000-2025 Holdout on baltic_3pt_na (Monthly)",
             ylabel="Baltic MSL Anomaly (mm, monthly)", xlabel="Year")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "bal4_freeform_vs_mlr.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")

    # Also print full 4-leg breakdown for the winning models
    print("\n=== 4-LEG BREAKDOWN (BAL4) ===")
    for tag, src in [("FF_S1_H1_2000_2025", FF["stage1"]),
                     ("FF_S2_H6_1940", FF["stage2"]),
                     ("FF_S2_H6_2000", FF["stage2"])]:
        r = [x for x in src if x["tag"] == tag][0]
        print(f"  {tag} (4-Leg TR={r['mean4_TR']:+.3f}, HO={r['mean4_HO']:+.3f}, 12m HO={r['mean4_HO_12m']:+.3f}):")
        for fn, lv in r["legs"].items():
            print(f"    {fn:<20s}: TR={lv['TR']:+.3f} HO={lv['HO']:+.3f} (12m HO={lv['HO_12m']:+.3f})")


if __name__ == "__main__":
    main()
