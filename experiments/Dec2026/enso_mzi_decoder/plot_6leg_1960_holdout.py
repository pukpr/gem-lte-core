#!/usr/bin/env python3
"""
6-Leg Stacked Time-Series + Bottom Manifolds for the 1960-1970 Sealed Holdout
=============================================================================
Overlays the two winning pure solid-Earth dLOD (DLOD_REF=FALSE) cold-start
regimes on all 6 Indo-Pacific legs (NINO4, NINO3.4, NINO3, NINO1+2, PDO, IODE)
plus their bottom forcing manifolds F_LTE(t) over 1950-1985:
  - P1_k2=0.90   (asym=1.0,  k=[0.30, 0.90], dLOD=1.000, r_mir=+0.953)
  - LOW_A626_CAL (asym=6.26, k=[0.20,-0.05], dLOD=0.981, r_mir=+0.530)
"""

import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_1960_stack")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_mzi_decoder")
DIR_P1 = ROOT / "mzi_redo_dlod_cal/P1_k2_0.90_1960"
DIR_LOW = ROOT / "modest_winding_asym/LOW_A626_CAL_1960"
OUT_PNG = ROOT / "holdout_1960_1970_6leg_manifolds.png"

LEGS = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "PDO", "IODE"]
T_LO, T_HI = 1950.0, 1985.0
TE_S, TE_E = 1960.0, 1970.0
VA_S, VA_E = 1970.0, 1980.0


def load_leg(d: Path, idx: int):
    a = np.loadtxt(d / f"lte_results.{idx}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    return a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]


def znorm(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def main():
    plt.style.use("dark_background")
    fig, axes = plt.subplots(
        7, 1, figsize=(14.5, 13.5), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 1, 1, 1.25], "hspace": 0.14},
        facecolor="#0d1117",
    )

    p1_ccs, low_ccs = [], []
    p1_trs, low_trs = [], []
    t_ref = None
    f_p1_list, f_low_list = [], []

    for i, name in enumerate(LEGS, 1):
        ax = axes[i - 1]
        ax.set_facecolor("#161b22")
        t1, m1, o1, f1 = load_leg(DIR_P1, i)
        t2, m2, o2, f2 = load_leg(DIR_LOW, i)
        t_ref = t1
        f_p1_list.append(f1)
        f_low_list.append(f2)

        tr1 = (t1 < TE_S) | (t1 > VA_E)
        tr2 = (t2 < TE_S) | (t2 > VA_E)
        te1 = (t1 >= TE_S) & (t1 < TE_E)
        te2 = (t2 >= TE_S) & (t2 < TE_E)
        tr_cc1 = float(np.corrcoef(o1[tr1], m1[tr1])[0, 1])
        tr_cc2 = float(np.corrcoef(o2[tr2], m2[tr2])[0, 1])
        cc1 = float(np.corrcoef(o1[te1], m1[te1])[0, 1])
        cc2 = float(np.corrcoef(o2[te2], m2[te2])[0, 1])
        p1_trs.append(tr_cc1)
        low_trs.append(tr_cc2)
        p1_ccs.append(cc1)
        low_ccs.append(cc2)

        w1 = (t1 >= T_LO) & (t1 <= T_HI)
        w2 = (t2 >= T_LO) & (t2 <= T_HI)

        ax.axvspan(TE_S, TE_E, color="#58a6ff", alpha=0.14, zorder=0)
        ax.axvspan(VA_S, VA_E, color="#d29922", alpha=0.07, zorder=0)
        ax.axvline(TE_S, color="#58a6ff", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(TE_E, color="#58a6ff", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(VA_E, color="#d29922", ls=":", lw=0.9, alpha=0.5)
        ax.axhline(0.0, color="#30363d", lw=0.7, zorder=1)

        ax.plot(t1[w1], o1[w1], color="#e6edf3", lw=1.35, alpha=0.9, label="Observed" if i == 1 else None, zorder=2)
        ax.plot(t1[w1], m1[w1], color="#39c5cf", lw=1.25, alpha=0.92,
                label="P1_k2=0.90 (asym=1.0, k=[0.30,0.90], DLOD_REF=FALSE)" if i == 1 else None, zorder=3)
        ax.plot(t2[w2], m2[w2], color="#f0883e", lw=1.15, alpha=0.88, ls="-",
                label="LOW_A626_CAL (asym=6.26, k=[0.20,-0.05], DLOD_REF=FALSE)" if i == 1 else None, zorder=4)

        ax.set_ylabel(name, fontsize=10, fontweight="bold", color="#e6edf3")
        ax.text(
            0.008, 0.84,
            f"TR(1880+): P1={tr_cc1:+.3f}, LOW={tr_cc2:+.3f}   |   TE(60–70): P1={cc1:+.3f}, LOW={cc2:+.3f}",
            transform=ax.transAxes, fontsize=8.2, fontweight="bold",
            color="#c9d1d9", bbox=dict(boxstyle="round,pad=0.22", fc="#0d1117", ec="#30363d", alpha=0.84),
        )
        ax.grid(axis="x", alpha=0.18)
        ax.tick_params(labelsize=8.5)
        if i == 1:
            ax.text(1965.0, ax.get_ylim()[1] * 0.92, "SEALED TEST 1960–1970", ha="center", va="top",
                    fontsize=8.5, fontweight="bold", color="#79c0ff")
            ax.text(1975.0, ax.get_ylim()[1] * 0.92, "VAL 1970–1980", ha="center", va="top",
                    fontsize=8.5, fontweight="bold", color="#e3b341")

    # Bottom Panel: Overlaid Forcing Manifolds F_LTE(t) (z-scored for clean side-by-side comparison)
    ax_m = axes[6]
    ax_m.set_facecolor("#161b22")
    t_p1_n34, _, _, f_p1_n34 = load_leg(DIR_P1, 2)
    t_lo_n34, _, _, f_lo_n34 = load_leg(DIR_LOW, 2)
    t_p1_iod, _, _, f_p1_iod = load_leg(DIR_P1, 6)
    w_p1 = (t_p1_n34 >= T_LO) & (t_p1_n34 <= T_HI)
    w_lo = (t_lo_n34 >= T_LO) & (t_lo_n34 <= T_HI)
    w_io = (t_p1_iod >= T_LO) & (t_p1_iod <= T_HI)

    ax_m.axvspan(TE_S, TE_E, color="#58a6ff", alpha=0.14, zorder=0)
    ax_m.axvspan(VA_S, VA_E, color="#d29922", alpha=0.07, zorder=0)
    ax_m.axvline(TE_S, color="#58a6ff", ls="--", lw=1.0, alpha=0.7)
    ax_m.axvline(TE_E, color="#58a6ff", ls="--", lw=1.0, alpha=0.7)
    ax_m.axvline(VA_E, color="#d29922", ls=":", lw=0.9, alpha=0.5)
    ax_m.axhline(0.0, color="#30363d", lw=0.7)

    ax_m.plot(t_p1_n34[w_p1], znorm(f_p1_n34[w_p1]), color="#39c5cf", lw=1.35, label="P1_k2=0.90 NINO3.4 Manifold F(t) [asym=1.0, symmetric comb]")
    ax_m.plot(t_lo_n34[w_lo], znorm(f_lo_n34[w_lo]), color="#f0883e", lw=1.25, alpha=0.92, label="LOW_A626_CAL NINO3.4 Manifold F(t) [asym=6.26, equatorial arched comb]")
    ax_m.plot(t_p1_iod[w_io], znorm(f_p1_iod[w_io]), color="#bc8cff", lw=1.0, ls="--", alpha=0.75, label="P1_k2=0.90 IODE Manifold F(t)")
    ax_m.set_ylabel("Manifolds\nF_LTE(t) [z]", fontsize=9.5, fontweight="bold", color="#e6edf3")
    ax_m.set_xlabel("Year", fontsize=10.5, fontweight="bold")
    ax_m.legend(loc="upper right", fontsize=8.2, framealpha=0.85, facecolor="#0d1117", edgecolor="#30363d", ncol=2)
    ax_m.grid(alpha=0.2)
    ax_m.set_xlim(T_LO, T_HI)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.946),
               ncol=3, fontsize=9, framealpha=0.85, facecolor="#0d1117", edgecolor="#30363d")
    fig.suptitle(
        f"6-Leg Indo-Pacific Pure-dLOD Cold-Start (DLOD_REF=FALSE): 1960–1970 Sealed Holdout + Bottom Manifolds\n"
        f"P1_k2=0.90 (A=1.0): TR(1880+)={np.mean(p1_trs):+.3f}, TE(60–70)={np.mean(p1_ccs):+.3f}   |   "
        f"LOW_A626_CAL (A=6.26): TR(1880+)={np.mean(low_trs):+.3f}, TE(60–70)={np.mean(low_ccs):+.3f}",
        fontsize=12.0, fontweight="bold", y=0.992, color="#f0f6fc",
    )
    fig.subplots_adjust(top=0.905, bottom=0.045, left=0.075, right=0.985)
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved: {OUT_PNG}")
    print("P1_k2=0.90  1960-1970 per leg:", dict(zip(LEGS, [round(x, 3) for x in p1_ccs])), f"mean={np.mean(p1_ccs):+.4f}")
    print("LOW_A626_CAL 1960-1970 per leg:", dict(zip(LEGS, [round(x, 3) for x in low_ccs])), f"mean={np.mean(low_ccs):+.4f}")


if __name__ == "__main__":
    main()
