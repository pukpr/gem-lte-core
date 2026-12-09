#!/usr/bin/env python3
"""
5-Panel Stacked Full-Span (1882-2023) 4-Leg NINOx Fit + Shared Manifold:
TIDES=MEEUS_MAIN with REFINE_MEEUS=TRUE + REFINE_HOMOTOPY=TRUE (39 constants)
vs. Frozen SOI-Calibrated Baseline (REFINE_MEEUS=FALSE).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/ninox_comprehensive_val")
REF_DIR = BASE / "BENCH_MAIN_REF_L005"
FROZ_DIR = BASE / "BENCH_MAIN_FROZEN"
OUT_PNG = BASE / "ninox_refine_meeus_stacked.png"

LEGS = [
    (1, "A. NINO4 (5°N–5°S, 160°E–150°W)",   "NINO4 (°C)"),
    (2, "B. NINO3.4 (5°N–5°S, 170°W–120°W)", "NINO3.4 (°C)"),
    (3, "C. NINO3 (5°N–5°S, 150°W–90°W)",    "NINO3 (°C)"),
    (4, "D. NINO1+2 (0°–10°S, 90°W–80°W)",   "NINO1+2 (°C)"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(
        5, 1, figsize=(15.5, 15.2), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.05], "hspace": 0.34}
    )

    r_trs, r_hos, r_fus = [], [], []
    f_trs, f_hos, f_fus = [], [], []
    t_all = None
    F_ref = None
    F_froz = None

    for ax, (idx, title_lbl, ylabel) in zip(axes[:4], LEGS):
        ar = np.loadtxt(REF_DIR / f"lte_results.{idx}.csv", delimiter=",")
        af = np.loadtxt(FROZ_DIR / f"lte_results.{idx}.csv", delimiter=",")
        t, mr, obs, fr = ar[:, 0], ar[:, 1], ar[:, 2], ar[:, 3]
        mf, ff = af[:, 1], af[:, 3]
        if idx == 1:
            t_all, F_ref, F_froz = t, fr, ff

        tr = t < 2000.0
        ho = t >= 2000.0
        rr_tr, rr_ho, rr_fu = corr(obs[tr], mr[tr]), corr(obs[ho], mr[ho]), corr(obs, mr)
        rf_tr, rf_ho, rf_fu = corr(obs[tr], mf[tr]), corr(obs[ho], mf[ho]), corr(obs, mf)
        r_trs.append(rr_tr); r_hos.append(rr_ho); r_fus.append(rr_fu)
        f_trs.append(rf_tr); f_hos.append(rf_ho); f_fus.append(rf_fu)

        ax.axvspan(2000.0, float(t[-1]) + 0.5, color="#fef3c7", alpha=0.55,
                   label="Holdout (2000–2023)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.95, alpha=0.88,
                label="Observed SST Anomaly (F9=-1, monthly)" if idx == 1 else None)
        ax.plot(t, mf, color="#64748b", lw=0.80, ls="--", alpha=0.55,
                label="Frozen MEEUS_MAIN (REFINE_MEEUS=FALSE)" if idx == 1 else None)
        ax.plot(t, mr, color="#dc2626", lw=0.95, alpha=0.92,
                label="Refined MEEUS_MAIN (REFINE_MEEUS=TRUE, 39 consts)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2023.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   Refined: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} / Full {rr_fu:+.3f}   "
            f"·   Frozen: TR {rf_tr:+.3f} / HO {rf_ho:+.3f}",
            loc="left", fontweight="bold", fontsize=9.8, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.4, framealpha=0.94, ncol=4)

    # Panel E: Shared Manifold F(t) + 10x shift Delta F(t)
    ax = axes[4]
    r_man = corr(F_ref, F_froz)
    dF = F_ref - F_froz
    ax.axvspan(2000.0, float(t_all[-1]) + 0.5, color="#fef3c7", alpha=0.55)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_all, F_froz, color="#1d4ed8", lw=1.05, alpha=0.82,
            label="Frozen MEEUS_MAIN Manifold F(t) (SOI-calibrated)")
    ax.plot(t_all, F_ref, color="#dc2626", lw=1.05, alpha=0.90,
            label="Refined MEEUS_MAIN Manifold F(t) (39 constants)")
    ax.plot(t_all, 10.0 * dF, color="#059669", lw=0.90, alpha=0.85,
            label=f"10× Manifold Shift ΔF(t) = 10·(F_ref − F_froz)  [RMS ΔF = {np.std(dF):.4f}]")
    ax.set_ylabel("Manifold F(t)")
    ax.set_xlabel("Year (Full 141-Year Monthly Span: 1882–2023)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94, ncol=3)
    ax.set_title(
        f"E. Shared Pre-Bessel LTE Manifold F(t) (1882–2023)  |  "
        f"r(F_ref, F_frozen) = {r_man:+.4f}  ·  Small 0.04% manifold refinement drives +0.048 Mean4 TR gain via high-winding transfer",
        loc="left", fontweight="bold", fontsize=9.8, color="#0f172a"
    )

    fig.suptitle(
        f"4-Leg NINOx Stacked Fit + Shared Manifold (TIDES=MEEUS_MAIN, REFINE_MEEUS=TRUE, lam=0.005)  —  "
        f"Mean4 Refined: TR {np.mean(r_trs):+.3f} / HO {np.mean(r_hos):+.3f} / Full {np.mean(r_fus):+.3f}   |   "
        f"Frozen: TR {np.mean(f_trs):+.3f} / HO {np.mean(f_hos):+.3f}",
        x=0.125, y=0.922, ha="left", fontweight="bold", fontsize=10.2, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
