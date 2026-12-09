#!/usr/bin/env python3
"""Stacked full-span 2-leg Atlantic fast fit (AMO + TNA) with shared MEEUS_MAIN manifold at bottom."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "A2_HPFIT_SHIFT_IR6"
LEGS = [("AMO", 1, 6, "A. AMO (high-passed <5 yr, +6 mo ENSO-aligned)"),
        ("TNA", 2, 5, "B. TNA (high-passed <5 yr, +5 mo ENSO-aligned)")]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#334155"})
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 9.8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.9], "hspace": 0.36})
    for ax, (name, i, sh, title) in zip(axes[:2], LEGS):
        a = np.loadtxt(OUT / "runs2" / TAG / f"lte_results.{i}.csv", delimiter=",")
        t = a[:, 0] + sh / 12.0
        tr, ho = t < 2000, t >= 2000
        ax.axvspan(2000, 2023, color="#fef3c7", alpha=0.55, label="Holdout (2000-2022)" if i == 1 else None)
        ax.axvline(2000, color="#64748b", ls="--", lw=1)
        ax.axhline(0, color="#94a3b8", lw=0.7)
        ax.plot(t, a[:, 2], color="#1d4ed8", lw=0.9, alpha=0.88, label="Observed (high-passed, monthly)" if i == 1 else None)
        ax.plot(t, a[:, 1], color="#dc2626", lw=0.95, alpha=0.92, label="Model" if i == 1 else None)
        ax.set_xlim(1882, 2023)
        ax.set_ylabel(name + " (°C, HP)")
        ax.grid(True, ls=":", color="#cbd5e1")
        ax.set_title(f"{title}  |  TR {corr(a[tr,2],a[tr,1]):+.3f} / HO {corr(a[ho,2],a[ho,1]):+.3f} / "
                     f"Full {corr(a[:,2],a[:,1]):+.3f}", loc="left", fontweight="bold", fontsize=9.3)
        if i == 1:
            ax.legend(loc="upper left", fontsize=8.3, ncol=3, framealpha=0.94)
    ax = axes[2]
    f = np.loadtxt(OUT / "runs2" / TAG / "lte_results.1.csv", delimiter=",")
    ax.axvspan(2000, 2023, color="#fef3c7", alpha=0.55)
    ax.axvline(2000, color="#64748b", ls="--", lw=1)
    ax.axhline(0, color="#94a3b8", lw=0.7)
    ax.plot(f[:, 0], (f[:, 3] - f[:, 3].mean()) / f[:, 3].std(), color="#dc2626", lw=1.0,
            label="Shared MEEUS_MAIN manifold F(t) (NM=1, H=[7], besk=0)")
    ax.set_ylabel("Manifold F(t) (z)")
    ax.set_xlabel("Calendar year (1882-2022, full monthly resolution)")
    ax.grid(True, ls=":", color="#cbd5e1")
    ax.legend(loc="upper left", fontsize=8.3)
    ax.set_title("C. Shared manifold", loc="left", fontweight="bold", fontsize=9.3)
    fig.suptitle(f"2-Leg Atlantic Fast-Variability Co-Fit (AMO + TNA, no TSA) — {TAG}",
                 x=0.125, y=0.94, ha="left", fontweight="bold", fontsize=10.5)
    p = OUT / "atl2_fast_stacked_with_manifold.png"
    fig.savefig(p, dpi=140, bbox_inches="tight")
    print("saved", p)


if __name__ == "__main__":
    main()
