#!/usr/bin/env python3
"""Render 2-panel stacked NINO3.4 minimal-filtering excursion chart (Blue=Data, Red=Model)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/nino34_min_filter")
OUT_PNG = BASE / "nino34_min_filter_excursions.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.5,
})


def tri3(y):
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    return np.convolve(np.pad(y, 1, mode="edge"), w, mode="valid")[:len(y)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    arr = np.loadtxt(BASE / "HIAMP_p1d0/lte_results.csv", delimiter=",")
    t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    obs_t3 = tri3(obs)

    # Scale model to match obs std on 1900-2000 for visual overlay
    m1900 = (t >= 1900.0) & (t < 2000.0)
    m1950 = (t >= 1950.0) & (t < 2000.0)
    mho   = (t >= 2000.0) & (t <= 2022.5)
    mb18  = (t >= 2018.6) & (t <= 2022.5)

    sc_t3  = np.std(obs_t3[m1900]) / np.std(mod[m1900])
    sc_raw = np.std(obs[m1950]) / np.std(mod[m1950])
    mod_t3  = (mod - np.mean(mod[m1900])) * sc_t3  + np.mean(obs_t3[m1900])
    mod_raw = (mod - np.mean(mod[m1950])) * sc_raw + np.mean(obs[m1950])

    r_1900_t3  = corr(obs_t3[m1900], mod[m1900])
    r_1950_t3  = corr(obs_t3[m1950], mod[m1950])
    r_ho_t3    = corr(obs_t3[mho],   mod[mho])
    r_b18_t3   = corr(obs_t3[mb18],  mod[mb18])

    r_1950_raw = corr(obs[m1950], mod[m1950])
    r_ho_raw   = corr(obs[mho],   mod[mho])
    r_b18_raw  = corr(obs[mb18],  mod[mb18])

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.2), gridspec_kw={"hspace": 0.28})

    # Panel A: 1900-2022 Minimal Tri3 ([1,2,1]/4)
    ax = axes[0]
    mA = (t >= 1900.0) & (t <= 2022.5)
    ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.50, label="Holdout (2000–2022)")
    ax.axvline(2018.6, color="#b45309", lw=0.9, ls="--", alpha=0.75)
    ax.plot(t[mA], obs[mA], color="#93c5fd", lw=0.65, alpha=0.60, label="Observed NINO3.4 (raw monthly)")
    ax.plot(t[mA], obs_t3[mA], color="#1d4ed8", lw=1.30, label="Observed NINO3.4 (Tri3 [1,2,1]/4)")
    ax.plot(t[mA], mod_t3[mA], color="#dc2626", lw=1.25, alpha=0.92, label="Zero-Shot MEEUS_R3 (HI_ORDER=+1.0, besk=0)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1900.0, 2022.5)
    ax.set_ylim(-2.6, 4.0)
    ax.set_ylabel("NINO3.4 SST Anom (°C)")
    ax.set_title("A. Full 20th–21st Century (1900–2022) — Minimal 3-Month Filter (Tri3) Crosses TR R > 0.70",
                 loc="left", fontweight="bold", fontsize=10.3)

    # Annotate key impulse-driven El Nino excursions
    for yr, lbl, yoff in [(1918.9, "1918", 6), (1940.9, "1940–41", 6), (1957.9, "1957", 6),
                          (1972.9, "1972", 6), (1982.9, "1982–83", 6), (1997.9, "1997–98", 6), (2015.9, "2015–16", 6)]:
        idx = int(np.argmin(np.abs(t - yr)))
        yv = max(obs_t3[idx], mod_t3[idx])
        ax.annotate(lbl, (t[idx], yv), xytext=(0, yoff), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6, color="#7f1d1d", fontweight="bold")

    infoA = (
        f"TR (1900–2000) Tri3: R = {r_1900_t3:+.4f}  |  1950–2000: R = {r_1950_t3:+.4f}\n"
        f"HO (2000–2022) Tri3: R = {r_ho_t3:+.4f}  |  Blind 2018.6–2022: R = {r_b18_t3:+.4f}"
    )
    ax.text(0.992, 0.94, infoA, transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    # Panel B: 1950-2022 ZERO Filtering on Observed NINO3.4 (Raw 1-mo)
    ax = axes[1]
    mB = (t >= 1950.0) & (t <= 2022.5)
    ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.50, label="Holdout (2000–2022)")
    ax.axvline(2018.6, color="#b45309", lw=0.9, ls="--", alpha=0.75)
    ax.plot(t[mB], obs[mB], color="#1d4ed8", lw=1.30, label="Observed NINO3.4 (UNFILTERED raw monthly)")
    ax.plot(t[mB], mod_raw[mB], color="#dc2626", lw=1.25, alpha=0.92, label="Zero-Shot MEEUS_R3 (HI_ORDER=+1.0, besk=0)")
    ax.axhline(0, color="#666666", lw=0.6, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlim(1950.0, 2022.5)
    ax.set_ylim(-2.6, 4.0)
    ax.set_xlabel("Year")
    ax.set_ylabel("NINO3.4 SST Anom (°C)")
    ax.set_title("B. Modern Era Zoom (1950–2022) — Zero Filtering on Observed NINO3.4 (Raw Monthly R = +0.770)",
                 loc="left", fontweight="bold", fontsize=10.3)

    infoB = (
        f"TR (1950–2000) Raw 1-mo: R = {r_1950_raw:+.4f}  (Unfiltered model N0_ZS_RAW: +0.7091)\n"
        f"HO (2000–2022) Raw 1-mo: R = {r_ho_raw:+.4f}  |  Blind 2018.6–2022: R = {r_b18_raw:+.4f}"
    )
    ax.text(0.992, 0.94, infoB, transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    fig.suptitle("NINO3.4 Minimal-Filtering Impulse Excursion Alignment — Zero-Shot Analytic TIDES=MEEUS_R3",
                 fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
