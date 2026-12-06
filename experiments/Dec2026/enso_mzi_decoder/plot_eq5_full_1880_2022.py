#!/usr/bin/env python3
"""
Full 1880-2022 5-Leg Stacked Time-Series + Bottom Manifold Plots for EQ5_A626_CAL
=================================================================================
Clean publication white-background formatting with uniform colors (matching
pac5_iode_stacked_6legs_1960_1970.png):
  - White background, subtle dotted grid, z-scored series
  - Uniform colors: Observed = charcoal (#2c3e50), Model = burnt orange (#d95319)
  - Soft coral shading for Sealed Test, soft sky-blue shading for Validation
  - Bold left-aligned per-panel titles + shared equatorial manifold F_LTE(t) bottom panel
"""

import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_eq5_full")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_mzi_decoder")
EQ5_DIR = ROOT / "eq5_pure_cold_eval"
LEG_META = [
    ("Leg 1: NINO4 (Central-West Equatorial Pacific)", 1),
    ("Leg 2: NINO3.4 (ENSO Core Index)",               2),
    ("Leg 3: NINO3 (East-Central Equatorial Pacific)", 3),
    ("Leg 4: NINO1+2 (Far Eastern Pacific / Peru Coast)", 4),
    ("Leg 5: IODE (Indian Ocean Dipole East Pole)",    5),
]


def load_leg(d: Path, idx: int):
    a = np.loadtxt(d / f"lte_results.{idx}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2022.5)
    return a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]


def znorm(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def render_fold(fold_year: int, te_s: int, te_e: int, va_s: int, va_e: int, ex_s: int, ex_e: int, out_png: Path):
    d = EQ5_DIR / f"EQ5_A626_CAL_{fold_year}"
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1])

    plt.rcdefaults()
    fig, axes = plt.subplots(
        6, 1, figsize=(15.5, 13.8), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 1, 1.05], "hspace": 0.32},
        facecolor="white",
    )

    trs, vas, tes = [], [], []
    t_n34, f_n34, t_iode, f_iode = None, None, None, None
    te_lbl = f"Sealed Test ({te_s}–{str(te_e)[2:]})"
    va_lbl = f"Validation ({va_s}–{str(va_e)[2:]})"

    for row_i, (title_prefix, leg_idx) in enumerate(LEG_META):
        ax = axes[row_i]
        ax.set_facecolor("white")
        t, m, o, f = load_leg(d, leg_idx)
        if leg_idx == 2:
            t_n34, f_n34 = t, f
        if leg_idx == 5:
            t_iode, f_iode = t, f

        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        cc_tr = float(np.corrcoef(o[tr], m[tr])[0, 1])
        cc_va = float(np.corrcoef(o[va], m[va])[0, 1])
        cc_te = float(np.corrcoef(o[te], m[te])[0, 1])
        trs.append(cc_tr); vas.append(cc_va); tes.append(cc_te)

        # Standardize observed & model on full span (matching reference z-score format)
        oz = znorm(o)
        mz = znorm(m)

        ax.axvspan(te_s, te_e, color="#e74c3c", alpha=0.14, label=te_lbl if row_i == 0 else None, zorder=0)
        ax.axvspan(va_s, va_e, color="#3498db", alpha=0.12, label=va_lbl if row_i == 0 else None, zorder=0)
        ax.axvline(te_s, color="#e74c3c", ls=":", lw=0.8, alpha=0.45)
        ax.axvline(te_e, color="#e74c3c", ls=":", lw=0.8, alpha=0.45)
        ax.axvline(va_s, color="#3498db", ls=":", lw=0.8, alpha=0.45)
        ax.axvline(va_e, color="#3498db", ls=":", lw=0.8, alpha=0.45)
        ax.axhline(0.0, color="#bdc3c7", lw=0.6, zorder=1)

        ax.plot(t, oz, color="#2c3e50", lw=1.0, alpha=0.90, label="Observed (z-score)" if row_i == 0 else None, zorder=2)
        ax.plot(t, mz, color="#d95319", lw=1.1, alpha=0.95, label="EQ5_A626_CAL (Pure dLOD Cold-Start)" if row_i == 0 else None, zorder=3)

        ax.set_title(
            f"{title_prefix}   |   Train r = {cc_tr:+.3f}   |   {te_lbl} r = {cc_te:+.3f}   |   {va_lbl} r = {cc_va:+.3f}",
            loc="left", fontsize=9.8, fontweight="bold", pad=4, color="#111111",
        )
        ax.set_ylabel("z-score", fontsize=9.5, color="#222222")
        ax.grid(True, ls=":", lw=0.6, color="#cccccc", alpha=0.8)
        ax.tick_params(labelsize=9, colors="#222222")

        if row_i == 0:
            ax.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True,
                      facecolor="white", edgecolor="#cccccc", framealpha=0.92)

    # Bottom Panel: Shared Equatorial Forcing Manifold F_LTE(t)
    ax_m = axes[5]
    ax_m.set_facecolor("white")
    ax_m.axvspan(te_s, te_e, color="#e74c3c", alpha=0.14, zorder=0)
    ax_m.axvspan(va_s, va_e, color="#3498db", alpha=0.12, zorder=0)
    ax_m.axvline(te_s, color="#e74c3c", ls=":", lw=0.8, alpha=0.45)
    ax_m.axvline(te_e, color="#e74c3c", ls=":", lw=0.8, alpha=0.45)
    ax_m.axvline(va_s, color="#3498db", ls=":", lw=0.8, alpha=0.45)
    ax_m.axvline(va_e, color="#3498db", ls=":", lw=0.8, alpha=0.45)
    ax_m.axhline(0.0, color="#bdc3c7", lw=0.6)

    ax_m.plot(t_n34, znorm(f_n34), color="#1f77b4", lw=1.25, label="NINO3.4 Shared Manifold F_LTE(t) [z]")
    ax_m.plot(t_iode, znorm(f_iode), color="#8e44ad", lw=0.95, ls="--", alpha=0.80, label="IODE Shared Manifold F_LTE(t) [z]")
    ax_m.set_title(
        f"Bottom Manifold: Shared Equatorial Lunar/Tidal Forcing F_LTE(t)   |   DLOD_REF=FALSE (dLOD CC = {dlod_r:.4f})   |   asym = 6.26",
        loc="left", fontsize=9.8, fontweight="bold", pad=4, color="#111111",
    )
    ax_m.set_ylabel("F_LTE(t) [z]", fontsize=9.5, color="#222222")
    ax_m.set_xlabel("Year", fontsize=10.5, fontweight="bold", color="#111111")
    ax_m.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True,
                facecolor="white", edgecolor="#cccccc", framealpha=0.92)
    ax_m.grid(True, ls=":", lw=0.6, color="#cccccc", alpha=0.8)
    ax_m.set_xlim(1880.0, 2022.5)
    ax_m.set_xticks(np.arange(1880, 2025, 20))
    ax_m.tick_params(labelsize=9, colors="#222222")

    fig.suptitle(
        f"5-Leg Equatorial Indo-Pacific Pure-dLOD Cold-Start (EQ5_A626_CAL: {te_s}–{te_e} Sealed Test, {va_s}–{va_e} Val Excluded)\n"
        f"5-Leg Mean: Train r = {np.mean(trs):+.3f}  |  Sealed Test r = {np.mean(tes):+.3f}  |  Val r = {np.mean(vas):+.3f}  |  "
        f"140-Yr Stitched OOS = +0.254 (+2.87σ)",
        fontsize=12.5, fontweight="bold", y=0.975, color="#111111",
    )
    fig.subplots_adjust(top=0.905, bottom=0.048, left=0.058, right=0.985)
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_png} (TR={np.mean(trs):+.3f}, TE={np.mean(tes):+.3f}, VAL={np.mean(vas):+.3f})")


def main():
    render_fold(2000, 2000, 2010, 2010, 2020, 2000, 2020, ROOT / "eq5_a626_cal_full_1880_2022_holdout2000.png")
    render_fold(1960, 1960, 1970, 1970, 1980, 1960, 1980, ROOT / "eq5_a626_cal_full_1880_2022_holdout1960.png")


if __name__ == "__main__":
    main()
