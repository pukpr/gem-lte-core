#!/usr/bin/env python3
"""
4-Panel Full-Span (1882-2025) Full-Monthly-Resolution Dashboard:
The Coupled North Atlantic Arc (Baltic -> NAO -> TNA <-> AMO)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/nao_baltic_amo_tna")
PREV = json.loads((OUT_DIR / "nao_atl4_results.json").read_text())
COUP = json.loads((OUT_DIR / "north_atlantic_coupled_arc.json").read_text())

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
SLATE    = "#475569"


def style_ax(ax, title, ylabel="", xlabel="Year"):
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
        "North Atlantic Coupled Arc (1882-2025, Full Monthly Resolution): Baltic-Seeded NAO + Emergent M_t 66-yr TNA/AMO",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    nb2 = COUP["nao_bal_2leg"]["NAOBAL_H6_IR0_2000"]
    atl4 = [x for x in PREV["stage2"] if x["tag"] == "ATL4_DRAC_H6_IRm90_2000"][0]

    # --- Panel A: NAO (Baltic-seeded Draconic) ---
    ax = axes[0, 0]
    t_a = np.array(atl4["series"]["nao.dat"]["t"])
    o_a = np.array(atl4["series"]["nao.dat"]["obs"])
    m_a = np.array(atl4["series"]["nao.dat"]["mod"])
    t_n = np.array(nb2["series"]["nao.dat"]["t"])
    m_n = np.array(nb2["series"]["nao.dat"]["mod"])
    ax.axvspan(2000.0, 2026.0, color="#fef3c7", alpha=0.45, label="Forward Holdout (2000-2023)")
    ax.plot(t_a, o_a, color=OBS_BLUE, lw=0.8, alpha=0.85, label="Observed NAO (monthly)")
    ax.plot(t_a, m_a, color=MOD_RED, lw=0.8, alpha=0.88,
            label=f"ATL4 Baltic-Seeded NAO (IR=-0.90: TR {atl4['legs']['nao.dat']['TR']:+.3f} / HO {atl4['legs']['nao.dat']['HO']:+.3f})")
    ax.plot(t_n, m_n, color=SLATE, lw=0.6, ls="--", alpha=0.65,
            label=f"2-Leg NAO+BAL Seed (IR=0: TR {nb2['legs']['nao.dat']['TR']:+.3f} / HO {nb2['legs']['nao.dat']['HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2026.0)
    style_ax(ax, "A. NAO (55°-65°N): Seeded from Resolved Baltic Draconic Manifold (Monthly)",
             ylabel="NAO Index (monthly)")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: Baltic MSL (Joint 2-Leg NAO+Baltic Draconic) ---
    ax = axes[0, 1]
    t_b = np.array(nb2["series"]["baltic_3pt_na.dat"]["t"])
    o_b = np.array(nb2["series"]["baltic_3pt_na.dat"]["obs"])
    m_b = np.array(nb2["series"]["baltic_3pt_na.dat"]["mod"])
    ax.axvspan(2000.0, 2026.0, color="#fef3c7", alpha=0.45, label="Forward Holdout (2000-2025)")
    ax.plot(t_b, o_b, color=OBS_BLUE, lw=0.75, alpha=0.85, label="Observed baltic_3pt_na (monthly)")
    ax.plot(t_b, m_b, color=MOD_RED, lw=0.8, alpha=0.90,
            label=f"Joint 2-Leg NAO+BAL Draconic H=6 (TR {nb2['legs']['baltic_3pt_na.dat']['TR']:+.3f} / HO {nb2['legs']['baltic_3pt_na.dat']['HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2026.0)
    style_ax(ax, "B. Baltic MSL (55°-60°N): Co-Fit Partner in 2-Leg NAO+Baltic Pair (Monthly)",
             ylabel="Baltic MSL Anomaly (mm, monthly)")
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel C: TNA (Emergent M_t 66-yr Arch + Baltic-Seeded NAO Bridge) ---
    ax = axes[1, 0]
    tna2000 = COUP["ocean_arc"]["tna.dat_2000_2025"]
    tna1940 = COUP["ocean_arc"]["tna.dat_1940_1970"]
    t_t = np.array(tna2000["t"])
    o_t = np.array(tna2000["obs"])
    m_t = np.array(tna2000["mod"])
    ax.axvspan(2000.0, 2026.0, color="#fef3c7", alpha=0.45, label="Forward Holdout (2000-2025)")
    ax.plot(t_t, o_t, color=OBS_BLUE, lw=0.85, alpha=0.85, label="Observed TNA SST (monthly)")
    ax.plot(t_t, m_t, color=MOD_RED, lw=0.90, alpha=0.90,
            label=f"M_t 66-yr Arch + Baltic-Seeded NAO (TR {tna2000['mt_plus_nao_TR']:+.3f} / HO {tna2000['mt_plus_nao_HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2026.0)
    box_tna = (
        f"TNA OOS Lift from Baltic-Seeded NAO:\n"
        f"• 1940-1970: {tna1940['mt_only_HO']:+.3f} → {tna1940['mt_plus_nao_HO']:+.3f} (2.4x)\n"
        f"• 2000-2025: {tna2000['mt_only_HO']:+.3f} → {tna2000['mt_plus_nao_HO']:+.3f} (2.2x)"
    )
    ax.text(0.018, 0.96, box_tna, transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.94))
    style_ax(ax, "C. TNA (5°-25°N): Emergent M_t 66-yr Arch + Baltic-Seeded NAO Bridge (Monthly)",
             ylabel="TNA SST Anomaly (°C, monthly)")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel D: AMO (Emergent M_t 66-yr Arch + Orbital) ---
    ax = axes[1, 1]
    amo1940 = COUP["ocean_arc"]["amo.dat_1940_1970"]
    amo2000 = COUP["ocean_arc"]["amo.dat_2000_2025"]
    t_m = np.array(amo1940["t"])
    o_m = np.array(amo1940["obs"])
    m_m = np.array(amo1940["mod"])
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.45, label="30-yr Holdout (1940-1970)")
    ax.plot(t_m, o_m, color=OBS_BLUE, lw=0.80, alpha=0.85, label="Observed AMO (monthly)")
    ax.plot(t_m, m_m, color=MOD_RED, lw=0.85, alpha=0.88,
            label=f"M_t 66-yr Arch + Orbital + NAO (TR {amo1940['mt_plus_nao_TR']:+.3f} / HO {amo1940['mt_plus_nao_HO']:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2026.0)
    box_amo = (
        "AMO Full-Monthly OOS (M_t 66-yr Arch):\n"
        f"• 1940-1970: M_t+Orb {amo1940['mt_only_HO']:+.3f} | +NAO {amo1940['mt_plus_nao_HO']:+.3f}\n"
        f"• 2000-2022: M_t+Orb {amo2000['mt_only_HO']:+.3f} (MD>25 arch +0.945)"
    )
    ax.text(0.018, 0.96, box_amo, transform=ax.transAxes, va="top", ha="left", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.94))
    style_ax(ax, "D. AMO (0°-60°N): Multidecadal M_t 66-yr Ocean Backbone (Monthly)",
             ylabel="AMO Index (monthly)")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "north_atlantic_arc_dashboard.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
