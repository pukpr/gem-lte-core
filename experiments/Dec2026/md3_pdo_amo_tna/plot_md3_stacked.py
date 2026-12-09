#!/usr/bin/env python3
"""
4-Panel Stacked Full-Span (1882-2025) 3-Leg Multidecadal Co-Fit + Shared Manifold:
PDO + AMO + TNA (NM=2: low k1 + k2 + 7x harm, free per-leg IR, REFINE_MEEUS=TRUE,
1940-1970 Excluded Holdout) comparing MEEUS_MAIN vs MEEUS_R3.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/md3_pdo_amo_tna")
MAIN_DIR = OUT / "MD3_K04_1940_REF"
R3_DIR = OUT / "MD3_R3_K04_1940_REF"
OUT_PNG = OUT / "md3_pdo_amo_tna_stacked.png"

LEGS = [
    (1, "A. Leg 1: PDO (Pacific Decadal Oscillation)",         "PDO"),
    (2, "B. Leg 2: AMO (Atlantic Multidecadal Oscillation)",   "AMO"),
    (3, "C. Leg 3: TNA (Tropical North Atlantic SST)",         "TNA (°C)"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def sm60(x):
    k = 60
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def main():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 9.3,
    })

    fig, axes = plt.subplots(
        4, 1, figsize=(15.5, 13.0), sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.05, 1.05, 1.0], "hspace": 0.36}
    )

    t_m, F_m, t_r, F_r = None, None, None, None
    for ax, (idx, title_lbl, ylabel) in zip(axes[:3], LEGS):
        am = np.loadtxt(MAIN_DIR / f"lte_results.{idx}.csv", delimiter=",")
        ar = np.loadtxt(R3_DIR / f"lte_results.{idx}.csv", delimiter=",")
        t, mm, obs, fm = am[:, 0], am[:, 1], am[:, 2], am[:, 3]
        mr, fr = ar[:, 1], ar[:, 3]
        if idx == 1:
            t_m, F_m, t_r, F_r = t, fm, ar[:, 0], fr

        pm = json.loads((MAIN_DIR / f"lt.exe.p.{idx}").read_text())
        pr = json.loads((R3_DIR / f"lt.exe.p.{idx}").read_text())
        ho = (t >= 1940.0) & (t < 1970.0)
        tr = ~ho

        rm_tr, rm_ho, rm_md = corr(obs[tr], mm[tr]), corr(obs[ho], mm[ho]), corr(sm60(obs), sm60(mm))
        rr_tr, rr_ho, rr_md = corr(obs[tr], mr[tr]), corr(obs[ho], mr[ho]), corr(sm60(obs), sm60(mr))

        ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55,
                   label="Excluded Holdout (1940–1970)" if idx == 1 else None)
        ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
        ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.55, alpha=0.35)
        ax.plot(t, sm60(obs), color="#1d4ed8", lw=1.8, alpha=0.92,
                label="Observed (faint: monthly, bold: 5-yr MD60)" if idx == 1 else None)
        ax.plot(t, mm, color="#dc2626", lw=0.55, alpha=0.30)
        ax.plot(t, sm60(mm), color="#dc2626", lw=1.7, alpha=0.92,
                label="MEEUS_MAIN (NM=2: low k1 + 2.6 + 7×, free IR)" if idx == 1 else None)
        ax.plot(t, sm60(mr), color="#059669", lw=1.55, ls="--", alpha=0.90,
                label="MEEUS_R3 (NM=2: low k1 + 1.8 + 7×, free IR)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2025.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   MAIN [k1={pm['ltep'][0]:.2f}, IR={pm['IR']:+.2f}]: TR {rm_tr:+.3f} / HO {rm_ho:+.3f} / MD60 {rm_md:+.3f}   "
            f"·   R3 [k1={pr['ltep'][0]:.2f}, IR={pr['IR']:+.2f}]: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} / MD60 {rr_md:+.3f}",
            loc="left", fontweight="bold", fontsize=9.3, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=2)

    # Panel D: Shared Pre-Bessel Manifolds F(t)
    ax = axes[3]
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55)
    ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
    ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_m, (F_m - F_m.mean()) / F_m.std(), color="#dc2626", lw=1.05, alpha=0.88,
            label="MEEUS_MAIN Shared Manifold F(t) (standardized)")
    ax.plot(t_r, (F_r - F_r.mean()) / F_r.std(), color="#059669", lw=1.05, ls="--", alpha=0.85,
            label="MEEUS_R3 Shared Manifold F(t) (standardized)")
    ax.set_ylabel("Manifold F(t) (z)")
    ax.set_xlabel("Year (Full Span: 1882–2025)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94, ncol=2)
    ax.set_title(
        "D. Shared Pre-Bessel LTE Manifolds F(t)  |  MEEUS_R3 is 3/3 Positive on 1940–1970 HO (Mean3 +0.158, AMO +0.147); MEEUS_MAIN hits MD60 +0.785",
        loc="left", fontweight="bold", fontsize=9.4, color="#0f172a"
    )

    fig.suptitle(
        "3-Leg Multidecadal Co-Fit: PDO + AMO + TNA (NM=2: Low k1 + ENSO k2 + 7× Harmonic, Free Per-Leg IR, REFINE_MEEUS=TRUE)",
        x=0.125, y=0.932, ha="left", fontweight="bold", fontsize=10.3, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
