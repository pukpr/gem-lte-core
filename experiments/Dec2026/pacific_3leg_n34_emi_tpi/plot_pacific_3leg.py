#!/usr/bin/env python3
"""
Plot the 3-Leg Pacific Co-Fit Dashboard (nino34.dat + emi.dat + tpi.dat)
from pacific_3leg_results.json.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/pacific_3leg_n34_emi_tpi")


def main():
    data = json.loads((OUT / "pacific_3leg_results.json").read_text())
    by_tag = {r["tag"]: r for r in data["runs"]}
    champ = by_tag["P3_M3_H1_2000"]

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(
        4, 1, figsize=(14.5, 13.5),
        gridspec_kw={"height_ratios": [1.05, 1.05, 1.05, 1.15], "hspace": 0.40}
    )

    leg_meta = [
        ("nino34", "A. Leg 1: Niño 3.4 (nino34.dat)", "Niño 3.4 (°C)"),
        ("emi",    "B. Leg 2: El Niño Modoki Index (emi.dat)", "EMI (°C)"),
        ("tpi",    "C. Leg 3: TPI (tpi.dat)", "TPI"),
    ]

    for ax, (key, title_prefix, ylabel) in zip(axes[:3], leg_meta):
        lg = champ["legs"][key]
        t = np.array(lg["t"])
        o = np.array(lg["obs"])
        m = np.array(lg["mod"])
        ax.axvspan(2000.0, float(t[-1]) + 0.5, color="#fef3c7", alpha=0.55, label="Forward Holdout (2000–end)")
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)
        ax.plot(t, o, color="#1d4ed8", lw=0.9, alpha=0.88, label=f"Observed {key}.dat (monthly)")
        ax.plot(t, m, color="#dc2626", lw=0.95, alpha=0.90, label="3-Leg MEEUS_R3 Model (H=1, besk=0)")
        ax.set_xlim(1880.0, 2025.0)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92, ncol=3)
        ax.set_title(
            f"{title_prefix}  —  3-Leg Shared MEEUS_R3 (H=1, 0 Free Tidal Params)  |  "
            f"Train (1880–2000) R = {lg['TR']:+.3f}   Holdout (2000–end) R = {lg['HO']:+.3f} (detr {lg['HO_detr']:+.3f})   Full R = {lg['Full']:+.3f}",
            loc="left", fontweight="bold", fontsize=10.0, color="#0f172a"
        )

    # Panel D: Holdout Comparison Bar Chart (3-Leg vs 1-Leg vs EQ8)
    ax = axes[3]
    p1_n34 = by_tag["P1_N34_M3_H4"]["legs"]["nino34"]["HO"]
    p1_emi = by_tag["P1_EMI_M3_H4"]["legs"]["emi"]["HO"]
    p1_tpi = by_tag["P1_TPI_M3_H4"]["legs"]["tpi"]["HO"]
    p1_mean = float(np.mean([p1_n34, p1_emi, p1_tpi]))

    groups = ["nino34", "emi", "tpi", "3-Leg Mean"]
    series = [
        ("1-Leg MEEUS_R3 (HO 2000+)",  [p1_n34, p1_emi, p1_tpi, p1_mean], "#64748b"),
        ("3-Leg MEEUS_R3 H=1 (HO 2000+)",
         [champ["legs"]["nino34"]["HO"], champ["legs"]["emi"]["HO"], champ["legs"]["tpi"]["HO"], champ["mean_HO"]],
         "#dc2626"),
        ("3-Leg MEEUS_R3 H=4 (HO 1940–70)",
         [by_tag["P3_M3_H4_1940"]["legs"]["nino34"]["HO"], by_tag["P3_M3_H4_1940"]["legs"]["emi"]["HO"],
          by_tag["P3_M3_H4_1940"]["legs"]["tpi"]["HO"], by_tag["P3_M3_H4_1940"]["mean_HO"]],
         "#1d4ed8"),
        ("3-Leg MEEUS_R3 H=4 (TR 1950–00 → HO 2000+)",
         [by_tag["P3_M3_H4_5000"]["legs"]["nino34"]["HO"], by_tag["P3_M3_H4_5000"]["legs"]["emi"]["HO"],
          by_tag["P3_M3_H4_5000"]["legs"]["tpi"]["HO"], by_tag["P3_M3_H4_5000"]["mean_HO"]],
         "#059669"),
        ("3-Leg EQ8 Alg H=6 (HO 2000+, overfit)",
         [by_tag["P3_EQ8_H6_2000"]["legs"]["nino34"]["HO"], by_tag["P3_EQ8_H6_2000"]["legs"]["emi"]["HO"],
          by_tag["P3_EQ8_H6_2000"]["legs"]["tpi"]["HO"], by_tag["P3_EQ8_H6_2000"]["mean_HO"]],
         "#d97706"),
    ]

    x = np.arange(len(groups))
    w = 0.155
    for idx, (lbl, vals, col) in enumerate(series):
        offs = (idx - (len(series) - 1) / 2.0) * w
        bars = ax.bar(x + offs, vals, width=w, color=col, alpha=0.88, label=lbl)
        for rect, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            dy = 0.015 if v >= 0 else -0.018
            ax.text(rect.get_x() + rect.get_width() / 2, v + dy, f"{v:+.2f}",
                    ha="center", va=va, fontsize=7.6, fontweight="bold", color=col)

    ax.axhline(0.0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10, fontweight="bold")
    ax.set_ylim(-0.38, 0.72)
    ax.set_ylabel("Out-of-Sample Holdout R")
    ax.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.93, ncol=2)
    ax.set_title(
        "D. Out-of-Sample Holdout Skill: 3-Leg Co-Fit (nino34 + emi + tpi) vs. 1-Leg Individual Baselines (Full Monthly Resolution)",
        loc="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    out_png = OUT / "pacific_3leg_dashboard.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
