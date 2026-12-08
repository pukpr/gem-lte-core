#!/usr/bin/env python3
"""
4-Panel Dashboard: Cross-Basin Synthesis & 89-Quad Kaplan Global SST Parity Sweep
=================================================================================
Full monthly resolution (no 12-mo boxcar), full 1950-2023 span on Global Mean SST.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/kaplan89_parity_sweep")
SUM = json.loads((OUT_DIR / "kaplan89_parity_summary.json").read_text())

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
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "Cross-Basin Synthesis & 89-Quad Kaplan Global SST Sweep (1950-2023, Full Monthly Resolution, besk=0, F9=0)",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    even_m = SUM["even"]
    odd_m  = SUM["odd"]
    fodd_m = SUM["frozen_odd_h1_ho"]
    quads  = sorted(even_m.keys())

    # --- Panel A: Global 89-Quad Spatial OOS Skill Map (Even MEEUS_R3) ---
    ax = axes[0, 0]
    lons = [even_m[q]["lon"] for q in quads]
    lats = [even_m[q]["lat"] for q in quads]
    hos  = [even_m[q]["HO"]  for q in quads]
    sc = ax.scatter(lons, lats, c=hos, cmap="RdBu_r", vmin=-0.45, vmax=0.65,
                    s=115, marker="s", edgecolors="#334155", linewidths=0.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("2000-2023 Monthly OOS r", fontsize=8.2)
    cb.ax.tick_params(labelsize=7.6)
    ax.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-68, 68)
    pos_e = sum(1 for h in hos if h > 0)
    style_ax(ax, f"A. 89-Quad Global SST OOS Map: Even MEEUS_R3 ({pos_e}/89 Pos, Mean {np.mean(hos):+.3f})",
             ylabel="Latitude (°)", xlabel="Longitude (°)")

    # --- Panel B: Latitude-Band Breakdown (Even MEEUS_R3 vs Frozen Odd vs Free-Form Odd) ---
    ax = axes[0, 1]
    bands = [
        ("Equatorial\n(|lat| <= 10°)", lambda l: abs(l) <= 10),
        ("Subtropical\n(10°-25°)",     lambda l: 10 < abs(l) <= 25),
        ("Mid-Lat\n(25°-45°)",         lambda l: 25 < abs(l) <= 45),
        ("High-Lat\n(|lat| > 45°)",    lambda l: abs(l) > 45),
    ]
    x = np.arange(len(bands))
    w = 0.26
    v_ev, v_fo, v_or = [], [], []
    for _, fn in bands:
        qs = [q for q in quads if fn(even_m[q]["lat"])]
        v_ev.append(float(np.mean([even_m[q]["HO"] for q in qs])))
        v_fo.append(float(np.mean([fodd_m[q]       for q in qs])))
        v_or.append(float(np.mean([odd_m[q]["HO"]  for q in qs])))
    b1 = ax.bar(x - w, v_ev, width=w, color=OBS_BLUE, alpha=0.88, label="Even MEEUS_R3 (0 free tidal params)")
    b2 = ax.bar(x,     v_fo, width=w, color=TEAL,     alpha=0.88, label="Frozen Odd Draconic H=1 (0 free params)")
    b3 = ax.bar(x + w, v_or, width=w, color=GOLD,     alpha=0.88, label="Free-Form Odd REFINE (overfits 50-yr SST)")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + (0.006 if h >= 0 else -0.018),
                    f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bands], fontsize=8.0)
    ax.set_ylim(-0.06, 0.34)
    style_ax(ax, "B. Latitude-Band OOS Skill: Even MEEUS_R3 vs. Odd Draconic Across 89 SST Quads",
             ylabel="2000-2023 Full-Monthly OOS Correlation (r)")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white")

    # --- Panel C: Cross-Basin Synthesis (6 SST Basins + Baltic MSL + NAO!) ---
    ax = axes[1, 0]
    bs_list = SUM["basins"]
    names = [b["basin"].replace("North/Trop ", "N/T ").replace("Trop/South ", "T/S ") for b in bs_list] + [
        "Baltic MSL\n(BAL4 58°N)", "NAO Index\n(55°-65°N)"
    ]
    ev_vals = [b["even_HO"] for b in bs_list] + [0.134, 0.161]
    od_vals = [b["odd_HO"]  for b in bs_list] + [0.261, 0.354]
    y_pos = np.arange(len(names))[::-1]
    h_bar = 0.36
    ax.barh(y_pos + h_bar/2, ev_vals, height=h_bar, color=OBS_BLUE, alpha=0.88, label="Even-Parity (MEEUS_R3 / MEEUS_MAIN)")
    ax.barh(y_pos - h_bar/2, od_vals, height=h_bar, color=MOD_RED,  alpha=0.88, label="Odd-Parity Draconic (WARNE_18)")
    ax.axvline(0.0, color="#64748b", lw=0.8)
    ax.axhline(1.5, color="#92400e", ls="--", lw=1.1)
    ax.text(0.28, 1.62, "Open-Ocean SST (Even Wins 6/6)", fontsize=7.6, fontweight="bold", color=OBS_BLUE, ha="center")
    ax.text(0.28, 1.25, "High-Lat Sea Level / Atm (Odd Wins 2/2)", fontsize=7.6, fontweight="bold", color=MOD_RED, ha="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=7.8)
    ax.set_xlim(-0.12, 0.42)
    style_ax(ax, "C. Cross-Basin Synthesis: Open-Ocean SST (Even) vs. High-Lat Barotropic/Atm (Odd)",
             xlabel="2000-2023/25 Full-Monthly OOS Correlation (r)")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="white")

    # --- Panel D: Full-Span 1950-2023 Area-Weighted Global Mean SST (89 Quads, Monthly) ---
    ax = axes[1, 1]
    gs = SUM["global_sst"]
    t_g = np.array(gs["t"])
    o_g = np.array(gs["obs"])
    e_g = np.array(gs["even_mod"])
    d_g = np.array(gs["odd_mod"])
    ax.axvspan(2000.0, 2023.5, color="#fef3c7", alpha=0.45, label="23-yr Forward Holdout (2000-2023)")
    ax.plot(t_g, o_g, color=OBS_BLUE, lw=1.0, alpha=0.88, label="Observed 89-Quad Global Mean SST (monthly)")
    ax.plot(t_g, e_g, color=MOD_RED, lw=1.0, alpha=0.92,
            label=f"Uniform Even MEEUS_R3 (TR {gs['even_TR']:+.3f} / HO {gs['even_HO']:+.3f})")
    ax.plot(t_g, d_g, color=SLATE, lw=0.75, ls="--", alpha=0.75,
            label=f"Uniform Odd Draconic (TR {gs['odd_TR']:+.3f} / HO {gs['odd_HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1950.0, 2023.5)
    style_ax(ax, "D. Full Span 1950-2023: Area-Weighted 89-Quad Global Mean SST (Monthly)",
             ylabel="Global Mean SST Anomaly (°C, monthly)", xlabel="Year")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "kaplan89_parity_synthesis.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
