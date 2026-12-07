#!/usr/bin/env python3
"""Render 2-panel blue-data / red-model ZERO-BOXCAR chart for M1_EXACT_MAIN on Dec2026/enso.dat."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_meeus_r3")
RES = json.loads((BASE / "enso_main_exact_summary.json").read_text())["M1_EXACT_MAIN"]
OUT_PNG = BASE / "enso_main_exact_raw.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.5,
})


def main():
    arr = np.loadtxt(BASE / "M1_EXACT_MAIN/lte_results.csv", delimiter=",")
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.2), gridspec_kw={"hspace": 0.28})

    # Panel A: Full span 1882 - 2017.6 (ZERO boxcar filtering!)
    ax = axes[0]
    ax.axvspan(2000.0, 2017.6, color="#fef3c7", alpha=0.50, label="Holdout (2000–2017.6)")
    ax.plot(t, obs, color="#1d4ed8", lw=1.05, alpha=0.90, label="Observed Dec2026/enso.dat (UNFILTERED raw monthly)")
    ax.plot(t, mod, color="#dc2626", lw=1.05, alpha=0.90, label="Ada lt.exe M1_EXACT_MAIN (NM=6, Lead +3, ZERO boxcar, besk=0)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1882.0, 2017.6)
    ax.set_ylim(-5.2, 7.8)
    ax.set_ylabel("Dec2026/enso.dat")
    ax.set_title("A. Full Span (1882–2017.6) — Zero Boxcar Filtering, Exact soi_fit.xlsm `main` Replication in Ada lt.exe",
                 loc="left", fontweight="bold", fontsize=10.2)
    infoA = (
        f"TR (1882–2000): raw {RES['TR82_raw']:+.4f} | Tri3 {RES['TR82_t3']:+.4f} | DTW±3m {RES['TR82_dtw3']:+.4f}\n"
        f"HO (2000–2017.6): raw {RES['HO00_raw']:+.4f} | Tri3 {RES['HO00_t3']:+.4f} | DTW±3m {RES['HO00_dtw3']:+.4f}"
    )
    ax.text(0.992, 0.94, infoA, transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
    ax.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    # Panel B: Modern Era Zoom 1950 - 2017.6 (ZERO boxcar filtering!)
    ax = axes[1]
    mB = t >= 1950.0
    ax.axvspan(2000.0, 2017.6, color="#fef3c7", alpha=0.50, label="Holdout (2000–2017.6)")
    ax.plot(t[mB], obs[mB], color="#1d4ed8", lw=1.25, alpha=0.92, label="Observed Dec2026/enso.dat (UNFILTERED raw monthly)")
    ax.plot(t[mB], mod[mB], color="#dc2626", lw=1.20, alpha=0.92, label="Ada lt.exe M1_EXACT_MAIN (NM=6, Lead +3, ZERO boxcar)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1950.0, 2017.6)
    ax.set_ylim(-5.2, 7.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Dec2026/enso.dat")
    ax.set_title(f"B. Modern Era Zoom (1950–2017.6) — Unfiltered Raw Monthly TR = {RES['TR50_raw']:+.4f} | HO = {RES['HO00_raw']:+.4f}",
                 loc="left", fontweight="bold", fontsize=10.2)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    fig.suptitle("Dec2026/enso.dat (`soi_fit.xlsm` main Col G vs Col T) — Unfiltered Raw Monthly Alignment (NM=6, Zero Boxcar)",
                 fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
