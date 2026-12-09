#!/usr/bin/env python3
"""Stacked full-span 4-leg NINOx fit (NINO4, NINO3.4, NINO3, NINO1+2) + shared MEEUS_MAIN manifold at bottom."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/ninox_quadrature")
BASE, BEST = "NX4_LAG0_IR12", "NX4_SHIFT_W2_E2_IR6"
LEGS = [("NINO4", 1, 2, "A. NINO4 (+2 mo)"), ("NINO3.4", 2, 0, "B. NINO3.4 (0 mo reference)"),
        ("NINO3", 3, -1, "C. NINO3 (-1 mo)"), ("NINO1+2", 4, -2, "D. NINO1+2 (-2 mo)")]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def hp(x, k=60):
    return x - np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def main():
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#334155"})
    fig, axes = plt.subplots(5, 1, figsize=(15.5, 15.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.95], "hspace": 0.36})
    for ax, (name, i, sh, title) in zip(axes[:4], LEGS):
        b = np.loadtxt(OUT / BASE / f"lte_results.{i}.csv", delimiter=",")
        s = np.loadtxt(OUT / BEST / f"lte_results.{i}.csv", delimiter=",")
        ts = s[:, 0] + sh / 12.0
        tr, ho = ts < 2000, ts >= 2000
        hpo, hpm = hp(s[:, 2]), hp(s[:, 1])
        bh = b[:, 0] >= 2000
        ax.axvspan(2000, 2023, color="#fef3c7", alpha=0.55, label="Holdout (2000-2022)" if i == 1 else None)
        ax.axvline(2000, color="#64748b", ls="--", lw=1)
        ax.axhline(0, color="#94a3b8", lw=0.7)
        ax.plot(b[:, 0], b[:, 2], color="#1d4ed8", lw=0.9, alpha=0.88, label="Observed (monthly)" if i == 1 else None)
        ax.plot(b[:, 0], b[:, 1], color="#64748b", lw=0.75, ls="--", alpha=0.5,
                label="Baseline (IR_LAG=12, no shifts)" if i == 1 else None)
        ax.plot(ts, s[:, 1], color="#dc2626", lw=0.95, alpha=0.92,
                label="Shifted (IR_LAG=6, shifts +2/0/-1/-2 mo)" if i == 1 else None)
        ax.set_xlim(1882, 2023)
        ax.set_ylabel(name + " (°C)")
        ax.grid(True, ls=":", color="#cbd5e1")
        ax.set_title(f"{title}  |  Shifted: TR {corr(s[tr,2],s[tr,1]):+.3f} / HO {corr(s[ho,2],s[ho,1]):+.3f} / "
                     f"Full {corr(s[:,2],s[:,1]):+.3f}  (HP<5yr HO {corr(hpo[ho],hpm[ho]):+.3f})  ·  "
                     f"Baseline: TR {corr(b[b[:,0]<2000,2],b[b[:,0]<2000,1]):+.3f} / HO {corr(b[bh,2],b[bh,1]):+.3f}",
                     loc="left", fontweight="bold", fontsize=9.3)
        if i == 1:
            ax.legend(loc="upper left", fontsize=8.3, ncol=4, framealpha=0.94)
    ax = axes[4]
    fb = np.loadtxt(OUT / BASE / "lte_results.2.csv", delimiter=",")
    fs = np.loadtxt(OUT / BEST / "lte_results.2.csv", delimiter=",")
    z = lambda x: (x - x.mean()) / x.std()
    n = min(len(fb), len(fs))
    ax.axvspan(2000, 2023, color="#fef3c7", alpha=0.55)
    ax.axvline(2000, color="#64748b", ls="--", lw=1)
    ax.axhline(0, color="#94a3b8", lw=0.7)
    ax.plot(fb[:, 0], z(fb[:, 3]), color="#64748b", lw=0.8, ls="--", alpha=0.55, label="Baseline manifold F(t)")
    ax.plot(fs[:, 0], z(fs[:, 3]), color="#dc2626", lw=1.0, alpha=0.9,
            label="Shifted-fit shared MEEUS_MAIN manifold F(t) (NM=1, H=[7], besk=0)")
    ax.set_ylabel("Manifold F(t) (z)")
    ax.set_xlabel("Calendar year (1882-2022, full monthly resolution)")
    ax.grid(True, ls=":", color="#cbd5e1")
    ax.legend(loc="upper left", fontsize=8.3, ncol=2)
    ax.set_title(f"E. Shared manifold  |  r(F_shifted, F_baseline) = {corr(fb[:n,3], fs[:n,3]):+.4f}",
                 loc="left", fontweight="bold", fontsize=9.3)
    fig.suptitle("4-Leg NINOx Co-Fit (NINO4 + NINO3.4 + NINO3 + NINO1+2) on Shared MEEUS_MAIN Manifold",
                 x=0.125, y=0.915, ha="left", fontweight="bold", fontsize=10.5)
    fig.savefig(OUT / "ninox4_stacked_with_manifold.png", dpi=140, bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
