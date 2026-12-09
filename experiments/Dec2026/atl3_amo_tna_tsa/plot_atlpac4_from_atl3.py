#!/usr/bin/env python3
"""
5-Panel Stacked Full-Span (1882-2025, F9=-1 Full Monthly) Champion Plot:
AP4_FROM_ATL3_MAIN_ZS — 4-Leg Atlantic + Pacific (AMO + TNA + TSA + PDO)
on ONE Shared Slow Atlantic-Templated MEEUS_MAIN Manifold (ma=0.005, mp=0,
INPUT_FIR=0, YEAR=365.25 d, NM=2: low k1 + k2 + 7x harm, free per-leg IR).
4/4 Strongly Positive on 1940-1970 Excluded Holdout (Mean4 HO = +0.249, detr +0.222).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/atl3_amo_tna_tsa")
WD = OUT / "AP4_FROM_ATL3_MAIN_ZS"
OUT_PNG = OUT / "atlpac4_from_atl3_main_stacked.png"

LEGS = [
    (1, "A. Leg 1: AMO (Atlantic Multidecadal Oscillation)", "AMO"),
    (2, "B. Leg 2: TNA (Tropical North Atlantic SST)",       "TNA (°C)"),
    (3, "C. Leg 3: TSA (Tropical South Atlantic SST)",       "TSA (°C)"),
    (4, "D. Leg 4: PDO (Pacific Decadal Oscillation)",       "PDO"),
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
        5, 1, figsize=(15.5, 15.2), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.0], "hspace": 0.36}
    )

    trs, hos, hds, mds = [], [], [], []
    t_m, F_m = None, None
    for ax, (idx, title_lbl, ylabel) in zip(axes[:4], LEGS):
        a = np.loadtxt(WD / f"lte_results.{idx}.csv", delimiter=",")
        t, m, obs, F = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        if idx == 1:
            t_m, F_m = t, F
        pl = json.loads((WD / f"lt.exe.p.{idx}").read_text())
        ho = (t >= 1940.0) & (t < 1970.0)
        tr = ~ho
        r_tr, r_ho, r_hd, r_fu, r_md = corr(obs[tr], m[tr]), corr(obs[ho], m[ho]), detrend_corr(t[ho], obs[ho], m[ho]), corr(obs, m), corr(sm60(obs), sm60(m))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md)

        ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55,
                   label="Excluded Holdout (1940–1970)" if idx == 1 else None)
        ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
        ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.90, alpha=0.88,
                label="Observed (F9=-1, full monthly)" if idx == 1 else None)
        ax.plot(t, m, color="#dc2626", lw=0.95, alpha=0.92,
                label="AP4_FROM_ATL3_MAIN_ZS (Shared Atlantic-Templated MEEUS_MAIN, B8=0.995)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2025.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}  [k1={pl['ltep'][0]:.2f}, k2={pl['ltep'][1]:.2f}, IR={pl['IR']:+.2f}]   |   "
            f"TR {r_tr:+.3f} / HO {r_ho:+.3f} (detr {r_hd:+.3f}) / Full {r_fu:+.3f} / MD60 {r_md:+.3f}",
            loc="left", fontweight="bold", fontsize=9.5, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94, ncol=3)

    # Panel E: Shared Pre-Bessel Manifold F(t)
    ax = axes[4]
    ax.axvspan(1940.0, 1970.0, color="#fef3c7", alpha=0.55)
    ax.axvline(1940.0, color="#64748b", ls="--", lw=1.0)
    ax.axvline(1970.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_m, F_m, color="#dc2626", lw=1.05, alpha=0.92,
            label="Shared Atlantic-Templated MEEUS_MAIN Manifold F(t) (ma=0.005, mp=0, INPUT_FIR=0, YEAR=365.25 d)")
    ax.set_ylabel("Manifold F(t)")
    ax.set_xlabel("Year (Full Span: 1882–2025, Full Monthly Resolution F9=-1)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94)
    ax.set_title(
        "E. Single Shared Pre-Bessel Manifold F(t) Driving Both Atlantic (AMO/TNA/TSA) and Pacific (PDO) Simultaneously — 4/4 Positive on 1940–1970 Holdout",
        loc="left", fontweight="bold", fontsize=9.5, color="#0f172a"
    )

    fig.suptitle(
        f"4-Leg Atlantic + Pacific Champion: AMO + TNA + TSA + PDO (AP4_FROM_ATL3_MAIN_ZS)  —  "
        f"Mean4: TR {np.mean(trs):+.3f} / HO {np.mean(hos):+.3f} (detr {np.mean(hds):+.3f}) / MD60 {np.mean(mds):+.3f}",
        x=0.125, y=0.922, ha="left", fontweight="bold", fontsize=10.2, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
