#!/usr/bin/env python3
"""
4-Panel Stacked Full-Span (1882-2025) 3-Leg Atlantic SST Co-Fit + Shared Manifold:
AMO + TNA + TSA (Ocean Memory B8=0.992..0.995, INPUT_FIR=0, YEAR=365.25 d,
NM=2: low k1 + k2 + 7x harm, free per-leg IR, REFINE_MEEUS=TRUE, F9=-1 monthly)
comparing ATL3_MAIN_B995_1940 vs ATL3_R3_B992_1940.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/atl3_amo_tna_tsa")
MAIN_DIR = OUT / "ATL3_MAIN_B995_1940"
R3_DIR = OUT / "ATL3_R3_B992_1940"
OUT_PNG = OUT / "atl3_amo_tna_tsa_stacked.png"

LEGS = [
    (1, "A. Leg 1: AMO (Atlantic Multidecadal Oscillation)", "AMO"),
    (2, "B. Leg 2: TNA (Tropical North Atlantic SST)",       "TNA (°C)"),
    (3, "C. Leg 3: TSA (Tropical South Atlantic SST)",       "TSA (°C)"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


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

        rm_tr, rm_ho, rm_hd, rm_md = corr(obs[tr], mm[tr]), corr(obs[ho], mm[ho]), detrend_corr(t[ho], obs[ho], mm[ho]), corr(sm60(obs), sm60(mm))
        rr_tr, rr_ho, rr_hd, rr_md = corr(obs[tr], mr[tr]), corr(obs[ho], mr[ho]), detrend_corr(t[ho], obs[ho], mr[ho]), corr(sm60(obs), sm60(mr))

        ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55,
                   label="Excluded Holdout (1940–1970)" if idx == 1 else None)
        ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
        ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.90, alpha=0.88,
                label="Observed (F9=-1, full monthly)" if idx == 1 else None)
        ax.plot(t, mm, color="#dc2626", lw=0.95, alpha=0.92,
                label="ATL3_MAIN_B995 (ma=0.005, mp=0, 39 consts)" if idx == 1 else None)
        ax.plot(t, mr, color="#059669", lw=0.85, ls="--", alpha=0.80,
                label="ATL3_R3_B992 (ma=0.008, 38 consts)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2025.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   MAIN [IR={pm['IR']:+.2f}]: TR {rm_tr:+.3f} / HO {rm_ho:+.3f} (detr {rm_hd:+.3f}) / MD60 {rm_md:+.3f}   "
            f"·   R3 [IR={pr['IR']:+.2f}]: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} (detr {rr_hd:+.3f}) / MD60 {rr_md:+.3f}",
            loc="left", fontweight="bold", fontsize=9.1, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)

    # Panel D: Shared Pre-Bessel Atlantic Manifolds F(t)
    ax = axes[3]
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55)
    ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
    ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_m, (F_m - F_m.mean()) / F_m.std(), color="#dc2626", lw=1.05, alpha=0.90,
            label="ATL3_MAIN_B995 Shared Manifold F(t) (standardized)")
    ax.plot(t_r, (F_r - F_r.mean()) / F_r.std(), color="#059669", lw=1.05, ls="--", alpha=0.85,
            label="ATL3_R3_B992 Shared Manifold F(t) (standardized)")
    ax.set_ylabel("Manifold F(t) (z)")
    ax.set_xlabel("Year (Full Span: 1882–2025, Full Monthly Resolution F9=-1)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94, ncol=2)
    ax.set_title(
        "D. Shared Atlantic Pre-Bessel Manifolds F(t) (INPUT_FIR=0, YEAR=365.25 d)  |  Both 3/3 Positive on 1940–70 HO (MAIN Mean3 +0.199, R3 AMO +0.347 / MD60 +0.856)",
        loc="left", fontweight="bold", fontsize=9.2, color="#0f172a"
    )

    fig.suptitle(
        "Dedicated 3-Leg Atlantic SST Co-Fit: AMO + TNA + TSA (Ocean Memory B8=0.992–0.995, INPUT_FIR=0, NM=2 low k1 + k2 + 7×, REFINE_MEEUS=TRUE)",
        x=0.125, y=0.932, ha="left", fontweight="bold", fontsize=10.1, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
