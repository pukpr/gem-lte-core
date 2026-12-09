#!/usr/bin/env python3
"""
4-Panel Stacked Full-Span (1882-2022, F9=-1 Full Monthly) Chart:
3-Leg NINO3.4 + IODE + IODW Co-Fit with Shared MEEUS_MAIN Manifold F(t) at Bottom.

Compares:
  - Quadrature-Aligned 3-Leg (IP3_SHIFT_E6_W2: IODE +6 mo, IODW +2 mo, IR_LAG=6, red)
  - Zero-Lag Baseline 3-Leg (IP3_LAG0_IR12: shifts=[0,0,0], IR_LAG=12, dashed gray)
All shifted legs are plotted on their true calendar year (t + shift_mo/12).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/ip3_n34_iode_iodw")
OUT_PNG = OUT / "ip3_n34_iode_iodw_stacked.png"

LEGS = [
    (1, "NINO3.4", "A. Leg 1: NINO3.4 (Equatorial Pacific — 0 mo Reference)",       "NINO3.4 (°C)", 0),
    (2, "IODE",    "B. Leg 2: IODE (Eastern Indian Ocean — +6 mo Quadrature)",      "IODE (°C)",    6),
    (3, "IODW",    "C. Leg 3: IODW (Western Indian Ocean — +2 mo In-Phase)",        "IODW (°C)",    2),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def hp(x, k=60):
    sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]
    return x - sm


def main():
    d_base = OUT / "IP3_LAG0_IR12"
    d_shft = OUT / "IP3_SHIFT_E6_W2"

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9, "font.size": 9.3,
    })

    fig, axes = plt.subplots(
        4, 1, figsize=(15.5, 13.0), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.95], "hspace": 0.36}
    )

    tr_s, ho_s, hp_tr_s, hp_ho_s = [], [], [], []

    for ax, (idx, name, title_lbl, ylabel, sh_mo) in zip(axes[:3], LEGS):
        a_b = np.loadtxt(d_base / f"lte_results.{idx}.csv", delimiter=",")
        a_s = np.loadtxt(d_shft / f"lte_results.{idx}.csv", delimiter=",")

        t_b, mod_b, obs_b = a_b[:, 0], a_b[:, 1], a_b[:, 2]
        # Shift back to true calendar year: y_input(t) = y_orig(t + sh_mo/12)
        t_s, mod_s, obs_s = a_s[:, 0] + sh_mo / 12.0, a_s[:, 1], a_s[:, 2]

        # Metrics computed on true calendar split (t_s < 2000 vs >= 2000), matching results JSON & shaded HO
        tr_m, ho_m = t_s < 2000.0, t_s >= 2000.0
        r_tr = corr(obs_s[tr_m], mod_s[tr_m])
        r_ho = corr(obs_s[ho_m], mod_s[ho_m])
        r_fu = corr(obs_s, mod_s)
        hp_o, hp_m = hp(obs_s), hp(mod_s)
        rh_tr = corr(hp_o[tr_m], hp_m[tr_m])
        rh_ho = corr(hp_o[ho_m], hp_m[ho_m])
        rh_fu = corr(hp_o, hp_m)

        tr_b, ho_b = t_b < 2000.0, t_b >= 2000.0
        rb_tr = corr(obs_b[tr_b], mod_b[tr_b])
        rb_ho = corr(obs_b[ho_b], mod_b[ho_b])
        rhb_fu = corr(hp(obs_b), hp(mod_b))

        tr_s.append(r_tr); ho_s.append(r_ho); hp_tr_s.append(rh_tr); hp_ho_s.append(rh_ho)

        ax.axvspan(2000.0, 2023.0, color="#fef3c7", alpha=0.55,
                   label="Forward Holdout (2000–2022)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t_b, obs_b, color="#1d4ed8", lw=0.90, alpha=0.88,
                label="Observed (F9=-1, full monthly)" if idx == 1 else None)
        ax.plot(t_b, mod_b, color="#64748b", lw=0.75, ls="--", alpha=0.48,
                label="Zero-Lag Baseline (IP3_LAG0_IR12, IR_LAG=12)" if idx == 1 else None)
        ax.plot(t_s, mod_s, color="#dc2626", lw=0.95, alpha=0.92,
                label="Quadrature-Aligned (IP3_SHIFT_E6_W2: IODE +6 mo, IODW +2 mo, IR_LAG=6)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2022.8)
        if idx == 1:
            ax.set_ylim(-2.9, 3.6)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   Aligned: TR {r_tr:+.3f} / HO {r_ho:+.3f} / Full {r_fu:+.3f} "
            f"(HP<5yr: {rh_tr:+.3f} / {rh_ho:+.3f} / {rh_fu:+.3f})   ·   Lag0: TR {rb_tr:+.3f} / HP {rhb_fu:+.3f}",
            loc="left", fontweight="bold", fontsize=9.2, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)

    # Panel D: Shared Pre-Bessel MEEUS_MAIN Manifold F(t)
    ax = axes[3]
    a_fb = np.loadtxt(d_base / "lte_results.1.csv", delimiter=",")
    a_fs = np.loadtxt(d_shft / "lte_results.1.csv", delimiter=",")
    t_fb, F_b = a_fb[:, 0], a_fb[:, 3]
    t_fs, F_s = a_fs[:, 0], a_fs[:, 3]
    n_min = min(len(F_b), len(F_s))
    r_ff = corr(F_b[:n_min], F_s[:n_min])

    Fz_b = (F_b - F_b.mean()) / F_b.std()
    Fz_s = (F_s - F_s.mean()) / F_s.std()

    ax.axvspan(2000.0, 2023.0, color="#fef3c7", alpha=0.55)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_fb, Fz_b, color="#64748b", lw=0.80, ls="--", alpha=0.55,
            label="Baseline Shared Manifold F(t) (IP3_LAG0_IR12, standardized)")
    ax.plot(t_fs, Fz_s, color="#dc2626", lw=1.00, alpha=0.90,
            label="Quadrature-Aligned Shared Manifold F(t) (IP3_SHIFT_E6_W2, NM=1, H=[7], k1≈2.59, besk=0)")
    ax.set_ylim(-2.2, 3.2)
    ax.set_ylabel("Manifold F(t) (z)")
    ax.set_xlabel("Calendar Year (Full Span: 1882–2022, Full Monthly Resolution F9=-1; Shifted Legs Restored to True Calendar Date)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=2)
    ax.set_title(
        f"D. Shared Pre-Bessel MEEUS_MAIN Manifold F(t) (39 Refined Constants, lam=0.05)   |   "
        f"Manifold Invariance r(F_aligned, F_lag0) = {r_ff:+.4f}",
        loc="left", fontweight="bold", fontsize=9.2, color="#0f172a"
    )

    fig.suptitle(
        f"3-Leg Co-Fit (NINO3.4 + IODE + IODW) on Shared MEEUS_MAIN Manifold  —  "
        f"Mean3 Aligned: TR {np.mean(tr_s):+.3f} / HO {np.mean(ho_s):+.3f}  |  HP (<5 yr): TR {np.mean(hp_tr_s):+.3f} / HO {np.mean(hp_ho_s):+.3f}",
        x=0.125, y=0.922, ha="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG} (r_ff={r_ff:+.4f})")


if __name__ == "__main__":
    main()
