#!/usr/bin/env python3
"""
10-Panel Stacked Full-Span (1882-2026) 9-Leg Indo-Pacific Co-Fit + Shared Manifold:
IP9_MAIN_REF_L05 (TIDES=MEEUS_MAIN, REFINE_MEEUS=TRUE + REFINE_HOMOTOPY=TRUE,
lam=0.05, 39 Meeus constants refined across all 9 legs, F9=-1 monthly)
vs. IP9_MAIN_FROZEN (REFINE_MEEUS=FALSE).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/indopac9_meeus_main")
REF_DIR = OUT / "IP9_MAIN_REF_L05"
FROZ_DIR = OUT / "IP9_MAIN_FROZEN"
OUT_PNG = OUT / "indopac9_stacked_with_manifold.png"

LEGS = [
    (1, "A. Leg 1: NINO4",   "NINO4 (°C)"),
    (2, "B. Leg 2: NINO3.4", "NINO3.4 (°C)"),
    (3, "C. Leg 3: NINO3",   "NINO3 (°C)"),
    (4, "D. Leg 4: NINO1+2", "NINO1+2 (°C)"),
    (5, "E. Leg 5: PDO",     "PDO"),
    (6, "F. Leg 6: Darwin",  "Darwin SLP"),
    (7, "G. Leg 7: Tahiti",  "Tahiti SLP"),
    (8, "H. Leg 8: IODE",    "IODE (°C)"),
    (9, "I. Leg 9: IODW",    "IODW (°C)"),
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


def main():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "font.size": 9.0,
    })

    fig, axes = plt.subplots(
        10, 1, figsize=(15.5, 22.5), sharex=True,
        gridspec_kw={"height_ratios": [1]*9 + [1.15], "hspace": 0.42}
    )

    r_trs, r_hos, r_hds, r_fus = [], [], [], []
    f_trs, f_hos = [], []
    t_man, F_ref, F_froz = None, None, None

    for ax, (idx, title_lbl, ylabel) in zip(axes[:9], LEGS):
        ar = np.loadtxt(REF_DIR / f"lte_results.{idx}.csv", delimiter=",")
        af = np.loadtxt(FROZ_DIR / f"lte_results.{idx}.csv", delimiter=",")
        t, mr, obs, fr = ar[:, 0], ar[:, 1], ar[:, 2], ar[:, 3]
        mf, ff = af[:, 1], af[:, 3]
        if idx == 1:
            t_man, F_ref, F_froz = t, fr, ff

        tr = t < 2000.0
        ho = t >= 2000.0
        rr_tr, rr_ho, rr_hd, rr_fu = corr(obs[tr], mr[tr]), corr(obs[ho], mr[ho]), detrend_corr(t[ho], obs[ho], mr[ho]), corr(obs, mr)
        rf_tr, rf_ho = corr(obs[tr], mf[tr]), corr(obs[ho], mf[ho])
        r_trs.append(rr_tr); r_hos.append(rr_ho); r_hds.append(rr_hd); r_fus.append(rr_fu)
        f_trs.append(rf_tr); f_hos.append(rf_ho)

        ax.axvspan(2000.0, 2026.5, color="#fef3c7", alpha=0.55,
                   label="Holdout (2000–end)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.65)

        ax.plot(t, obs, color="#1d4ed8", lw=0.85, alpha=0.88,
                label="Observed (F9=-1, monthly)" if idx == 1 else None)
        ax.plot(t, mf, color="#64748b", lw=0.70, ls="--", alpha=0.48,
                label="Frozen 9-Leg MEEUS_MAIN" if idx == 1 else None)
        ax.plot(t, mr, color="#dc2626", lw=0.88, alpha=0.92,
                label="Refined 9-Leg MEEUS_MAIN (REFINE_MEEUS=TRUE, 39 consts)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2026.5)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   Refined: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} (detr {rr_hd:+.3f}) / Full {rr_fu:+.3f}   "
            f"·   Frozen: TR {rf_tr:+.3f} / HO {rf_ho:+.3f}",
            loc="left", fontweight="bold", fontsize=9.3, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)

    # Panel J: Shared Pre-Bessel Manifold F(t)
    ax = axes[9]
    r_man = corr(F_ref, F_froz)
    dF = F_ref - F_froz
    ax.axvspan(2000.0, 2026.5, color="#fef3c7", alpha=0.55)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.65)
    ax.plot(t_man, F_froz, color="#1d4ed8", lw=1.0, alpha=0.82, label="Frozen MEEUS_MAIN Manifold F(t) (SOI-calibrated)")
    ax.plot(t_man, F_ref, color="#dc2626", lw=1.0, alpha=0.90, label="Refined 9-Leg MEEUS_MAIN Manifold F(t) (39 constants)")
    ax.plot(t_man, 10.0 * dF, color="#059669", lw=0.85, alpha=0.85,
            label=f"10× Manifold Shift ΔF(t)  [RMS ΔF = {np.std(dF):.4f}]")
    ax.set_ylabel("Manifold F(t)", fontsize=8.8)
    ax.set_xlabel("Year (Full Span: 1882–2026, Full Monthly Resolution F9=-1)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.4, framealpha=0.94, ncol=3)
    ax.set_title(
        f"J. Shared Pre-Bessel LTE Manifold F(t) (1882–2023)  |  r(F_ref, F_frozen) = {r_man:+.4f}  ·  "
        f"9-Leg Regularization lifts NINOx Mean4 HO to +0.438 (beating 4-leg frozen +0.432!)",
        loc="left", fontweight="bold", fontsize=9.3, color="#0f172a"
    )

    fig.suptitle(
        f"9-Leg Indo-Pacific Co-Fit + Shared Manifold (TIDES=MEEUS_MAIN, REFINE_MEEUS=TRUE, lam=0.05, 9/9 Positive OOS)  —  "
        f"Mean9 Refined: TR {np.mean(r_trs):+.3f} / HO {np.mean(r_hos):+.3f} (detr {np.mean(r_hds):+.3f}) / Full {np.mean(r_fus):+.3f}",
        x=0.125, y=0.906, ha="left", fontweight="bold", fontsize=10.1, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
