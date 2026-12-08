#!/usr/bin/env python3
"""
Stacked Full-Span (1882-2023) 4-Leg NINOx Regression Plot:
TIDES=MEEUS_MAIN (54 DOF) vs TIDES=MEEUS_R3 (53 DOF)
across NINO4, NINO3.4, NINO3, and NINO1+2 (F9=-1, besk=0, TREND=FALSE).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
MAIN_DIR = ROOT / "pac4_meeus_main_ir/P4_ZS_NM2"
R3_DIR = ROOT / "ninox_comprehensive_val/P4_MEEUS_R3_NM2"
OUT_PNG = ROOT / "ninox_comprehensive_val/ninox_stacked_fullspan_main_vs_r3.png"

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

    fig, axes = plt.subplots(4, 1, figsize=(15.5, 13.0), sharex=True,
                             gridspec_kw={"hspace": 0.34})

    m_trs, m_hos, m_fus = [], [], []
    r_trs, r_hos, r_fus = [], [], []

    for ax, (idx, title_lbl, ylabel) in zip(axes, LEGS):
        am = np.loadtxt(MAIN_DIR / f"lte_results.{idx}.csv", delimiter=",")
        ar = np.loadtxt(R3_DIR / f"lte_results.{idx}.csv", delimiter=",")
        t, mm, obs = am[:, 0], am[:, 1], am[:, 2]
        mr = ar[:, 1]
        tr = t < 2000.0
        ho = t >= 2000.0

        rm_tr, rm_ho, rm_fu = corr(obs[tr], mm[tr]), corr(obs[ho], mm[ho]), corr(obs, mm)
        rr_tr, rr_ho, rr_fu = corr(obs[tr], mr[tr]), corr(obs[ho], mr[ho]), corr(obs, mr)
        m_trs.append(rm_tr); m_hos.append(rm_ho); m_fus.append(rm_fu)
        r_trs.append(rr_tr); r_hos.append(rr_ho); r_fus.append(rr_fu)

        ax.axvspan(2000.0, float(t[-1]) + 0.5, color="#fef3c7", alpha=0.55,
                   label="Holdout (2000–2023)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.95, alpha=0.88,
                label="Observed SST Anomaly (F9=-1, monthly)" if idx == 1 else None)
        ax.plot(t, mm, color="#dc2626", lw=0.95, alpha=0.92,
                label="TIDES=MEEUS_MAIN (NM=2, 54 DOF)" if idx == 1 else None)
        ax.plot(t, mr, color="#059669", lw=0.85, ls="--", alpha=0.82,
                label="TIDES=MEEUS_R3 (NM=2, 53 DOF)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2023.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   MEEUS_MAIN: TR {rm_tr:+.3f} / HO {rm_ho:+.3f} / Full {rm_fu:+.3f}   "
            f"·   MEEUS_R3: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} / Full {rr_fu:+.3f}",
            loc="left", fontweight="bold", fontsize=9.8, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.6, framealpha=0.94, ncol=4)

    axes[-1].set_xlabel("Year (Full 141-Year Monthly Span: 1882–2023)")
    fig.suptitle(
        f"4-Leg NINOx Full-Span Regression (1882–2023, F9=-1, besk=0, TREND=FALSE)  —  "
        f"Mean4 MEEUS_MAIN: TR {np.mean(m_trs):+.3f} / HO {np.mean(m_hos):+.3f} / Full {np.mean(m_fus):+.3f}   |   "
        f"Mean4 MEEUS_R3: TR {np.mean(r_trs):+.3f} / HO {np.mean(r_hos):+.3f} / Full {np.mean(r_fus):+.3f}",
        x=0.125, y=0.935, ha="left", fontweight="bold", fontsize=10.4, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
