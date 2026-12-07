#!/usr/bin/env python3
"""Render 2-panel stacked blue-data / red-model chart for Dec2026/enso.dat (E9_REF_HIp1d5)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_meeus_r3")
RES = json.loads((BASE / "enso_meeus_r3_results.json").read_text())["E9_REF_HIp1d5"]
OUT_PNG = BASE / "enso_meeus_r3_fit.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.5,
})


def tri9(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    return np.convolve(np.pad(y, 4, mode="edge"), w, mode="valid")


def main():
    arr = np.loadtxt(BASE / "E9_REF_HIp1d5/lte_results.csv", delimiter=",")
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    obs_t9 = tri9(obs)

    m_tr = (t >= 1880.25) & (t < 2000.0)
    sc = np.std(obs_t9[m_tr]) / np.std(mod[m_tr])
    mod_s = (mod - np.mean(mod[m_tr])) * sc + np.mean(obs_t9[m_tr])

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.0), gridspec_kw={"hspace": 0.28})

    # Panel A: Full span 1880.25 - 2017.6
    ax = axes[0]
    ax.axvspan(2000.0, 2017.6, color="#fef3c7", alpha=0.50, label="Holdout (2000–2017.6)")
    ax.plot(t, obs, color="#93c5fd", lw=0.65, alpha=0.60, label="Observed enso.dat (raw monthly)")
    ax.plot(t, obs_t9, color="#1d4ed8", lw=1.25, label="Observed enso.dat (TRI9)")
    ax.plot(t, mod_s, color="#dc2626", lw=1.25, alpha=0.92, label="MEEUS_R3 Refined (HI_ORDER=+1.5, besk=0)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1880.25, 2017.6)
    ax.set_ylabel("Dec2026/enso.dat")
    ax.set_title("A. Full Span (1880.25–2017.6) — Analytic TIDES=MEEUS_R3 (besk=0, TREND=FALSE)",
                 loc="left", fontweight="bold", fontsize=10.3)
    infoA = (
        f"TR (1880–2000): raw {RES['TR80_raw']:+.3f} | Tri3 {RES['TR80_t3']:+.3f} | TRI9 {RES['TR80_t9']:+.3f} (1900–2000: {RES['TR00_t9']:+.3f})\n"
        f"HO (2000–2017.6): raw {RES['HO_raw']:+.3f} | Tri3 {RES['HO_t3']:+.3f} | TRI9 {RES['HO_t9']:+.3f} | DTW±3m {RES['HO_dtw3']:+.3f}"
    )
    ax.text(0.992, 0.94, infoA, transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    # Panel B: Modern Era Zoom 1950 - 2017.6
    ax = axes[1]
    mB = t >= 1950.0
    ax.axvspan(2000.0, 2017.6, color="#fef3c7", alpha=0.50, label="Holdout (2000–2017.6)")
    ax.plot(t[mB], obs[mB], color="#93c5fd", lw=0.75, alpha=0.65, label="Observed enso.dat (raw monthly)")
    ax.plot(t[mB], obs_t9[mB], color="#1d4ed8", lw=1.35, label="Observed enso.dat (TRI9)")
    ax.plot(t[mB], mod_s[mB], color="#dc2626", lw=1.30, alpha=0.92, label="MEEUS_R3 Refined (HI_ORDER=+1.5, besk=0)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1950.0, 2017.6)
    ax.set_xlabel("Year")
    ax.set_ylabel("Dec2026/enso.dat")
    ax.set_title("B. Modern Era Zoom (1950–2017.6) — TR TRI9 = +0.701 | HO TRI9 = +0.703 | HO DTW±3m = +0.826",
                 loc="left", fontweight="bold", fontsize=10.3)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    fig.suptitle("Dec2026/enso.dat Fit under Analytic TIDES=MEEUS_R3 (Bessel-Free, HI_ORDER=+1.5)",
                 fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
