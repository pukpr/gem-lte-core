#!/usr/bin/env python3
"""
4-Panel Dashboard: Simultaneous Coupled Even+Odd Heat-Budget Model ("Lifting All Boats")
========================================================================================
Full monthly resolution (no 12-mo boxcar), full 1882-2025 span on time series.
  Panel A: 1940-1970 30-yr Holdout — Even-Only vs Odd-Only vs Coupled Heat-Budget (all 4 boats + Mean)
  Panel B: 2000-2025 25-yr Holdout — Even-Only vs Odd-Only vs Coupled Heat-Budget (all 4 boats + Mean)
  Panel C: Full-Span 1882-2023 NAO (Coupled Odd + Delta_12[Even], HO +0.231 on 2000-23, +0.151 on 1940-70)
  Panel D: Full-Span 1882-2022 AMO (Coupled Even M_t + Hasselmann-Integrated NAO, HO +0.225 on 1940-70)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/nao_baltic_amo_tna")
RES = json.loads((OUT / "coupled_heat_budget_results.json").read_text())

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
GOLD     = "#d97706"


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


def plot_bar_panel(ax, split_key, title):
    r = RES[split_key]
    keys = ["nao.dat", "baltic_3pt_na.dat", "amo.dat", "tna.dat"]
    lbls = ["NAO\n(55°-65°N)", "Baltic MSL\n(58°N)", "AMO\n(0°-60°N)", "TNA\n(5°-25°N)", "ALL 4\nBOATS MEAN"]
    ev = [r["legs"][k]["even_HO"] for k in keys] + [r["mean4_even_HO"]]
    od = [r["legs"][k]["odd_HO"]  for k in keys] + [r["mean4_odd_HO"]]
    cp = [r["legs"][k]["coup_HO"] for k in keys] + [r["mean4_coup_HO"]]

    x = np.arange(len(lbls))
    w = 0.26
    b1 = ax.bar(x - w, ev, width=w, color=OBS_BLUE, alpha=0.85, label="Even-Parity Only (M_t + ENSO)")
    b2 = ax.bar(x,     od, width=w, color=GOLD,     alpha=0.85, label="Odd-Parity Only (Draconic WARNE_18)")
    b3 = ax.bar(x + w, cp, width=w, color=MOD_RED,  alpha=0.92, label="Simultaneous Coupled Heat-Budget (Even + Odd)")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + (0.007 if h >= 0 else -0.020),
                    f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.0, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.axvline(3.5, color="#94a3b8", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylim(-0.20, 0.36)
    style_ax(ax, title, ylabel="Full-Monthly OOS Correlation (r)")
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "Simultaneous Coupled Even+Odd Heat-Budget Model ('Lifting All Boats', 1882-2025, Full Monthly Resolution)",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    plot_bar_panel(axes[0, 0], "1940_1970", "A. 1940-1970 Holdout: Coupled Heat-Budget Lifts 4-Boat Mean (+0.163 -> +0.193)")
    plot_bar_panel(axes[0, 1], "2000_2025", "B. 2000-2025 Holdout: Coupled Heat-Budget Lifts 4-Boat Mean (+0.142 -> +0.176)")

    # Panel C: Full-Span 1882-2023 NAO (2000-2023 split)
    ax = axes[1, 0]
    rn = RES["2000_2025"]["legs"]["nao.dat"]
    t_n, o_n, m_n = np.array(rn["t"]), np.array(rn["obs"]), np.array(rn["mod_coup"])
    ax.axvspan(2000.0, 2024.0, color="#fef3c7", alpha=0.45, label="Forward Holdout (2000-2023)")
    ax.plot(t_n, o_n, color=OBS_BLUE, lw=0.8, alpha=0.85, label="Observed NAO (monthly)")
    ax.plot(t_n, m_n, color=MOD_RED, lw=0.95, alpha=0.92,
            label=f"Coupled NAO (Odd H=1 + Δ₁₂[Even]): TR {rn['coup_TR']:+.3f} / HO {rn['coup_HO']:+.3f}")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2024.0)
    style_ax(ax, "C. Full Span 1882-2023: Coupled NAO (Odd Draconic + Δ₁₂[Even] Ocean Feedback)",
             ylabel="NAO Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: Full-Span 1882-2022 AMO (1940-1970 split)
    ax = axes[1, 1]
    ra = RES["1940_1970"]["legs"]["amo.dat"]
    t_a, o_a, m_a = np.array(ra["t"]), np.array(ra["obs"]), np.array(ra["mod_coup"])
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.45, label="30-yr Holdout (1940-1970)")
    ax.plot(t_a, o_a, color=OBS_BLUE, lw=0.8, alpha=0.85, label="Observed AMO (monthly)")
    ax.plot(t_a, m_a, color=MOD_RED, lw=0.95, alpha=0.92,
            label=f"Coupled AMO (Even M_t + ∫NAO): TR {ra['coup_TR']:+.3f} / HO {ra['coup_HO']:+.3f}")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2023.0)
    style_ax(ax, "D. Full Span 1882-2022: Coupled AMO (Even M_t 66-yr Arch + Hasselmann ∫NAO)",
             ylabel="AMO Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT / "coupled_heat_budget_dashboard.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
