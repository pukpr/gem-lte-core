#!/usr/bin/env python3
"""Render two full-time-span 2-leg stacked dipole charts:
  1. dipole_pair_iod_fullspan.png           (IODW & IODE, 1880-2022, linear-detrended)
  2. dipole_pair_tahiti_darwin_fullspan.png (Tahiti & Darwin SLP, 1866-2026.58)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/dipole_pairs")
D = json.loads((BASE / "dipole_pairs_results.json").read_text())

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.5,
})


def tri9(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    yp = np.pad(y, 4, mode="edge")
    return np.convolve(yp, w, mode="valid")


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def plot_pair(out_png: Path, suptitle: str, legs: list, xlim: tuple, shade_pre: bool = False):
    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.8), sharex=True, gridspec_kw={"hspace": 0.24})

    for ax, leg in zip(axes, legs):
        arr = np.loadtxt(BASE / leg["run"] / "lte_results.csv", delimiter=",")
        t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
        obs_t9 = tri9(obs)
        # Scale model to match obs_t9 std on training window (1880-2000) for clean visual overlay
        mtr = (t >= 1880.0) & (t < 2000.0)
        sc = np.std(obs_t9[mtr]) / (np.std(mod[mtr]) + 1e-12)
        mod_s = mod * sc

        if shade_pre:
            ax.axvspan(xlim[0], 1880.0, color="#eef2ff", alpha=0.65, label="Pre-1880 OOB")
        ax.axvspan(2000.0, xlim[1], color="#fef3c7", alpha=0.48, label="Holdout (2000+)")
        if xlim[1] > 2019.0:
            ax.axvline(2018.6, color="#b45309", lw=0.9, ls="--", alpha=0.75)

        ax.plot(t, obs, color="#cbd5e1", lw=0.65, alpha=0.75, label="Observed (raw monthly)")
        ax.plot(t, obs_t9, color="#2c3e50", lw=1.25, label="Observed (TRI9)")
        ax.plot(t, mod_s, color=leg["color"], lw=1.2, alpha=0.92, label=leg["mod_label"])
        ax.axhline(0, color="#666666", lw=0.6, ls=":")
        ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
        ax.set_ylabel(leg["ylabel"])
        ax.set_title(leg["title"], loc="left", fontweight="bold", fontsize=10.3)

        r = D["results"][leg["run"]]
        t1_lbl = f"{int(round(r['t1']))}" if abs(r["t1"] - round(r["t1"])) < 0.1 else f"{r['t1']:.1f}"
        info = (
            f"TR (1880–2000): raw {r['TR_raw']:+.3f} | TRI9 {r['TR_t9']:+.3f} | DTW±3m {r['TR_dtw3']:+.3f}\n"
            f"HO (2000–{t1_lbl}): raw {r['HO_raw']:+.3f} | TRI9 {r['HO_t9']:+.3f} | 9-mo {r['HO_s9']:+.3f} | DTW±3m {r['HO_dtw3']:+.3f}"
        )
        ax.text(0.992, 0.94, info, transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
        ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    axes[1].set_xlabel("Year")
    axes[1].set_xlim(xlim[0], xlim[1])
    fig.suptitle(suptitle, fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    # 1. Indian Ocean Dipole Pair (IODW & IODE, 1880-2022)
    plot_pair(
        BASE / "dipole_pair_iod_fullspan.png",
        "Indian Ocean Dipole Pair (IODW & IODE, 1880–2022) — Zero-Shot Analytic TIDES=MEEUS_R3 (besk=0, Detrended)",
        [
            dict(
                run="IODW_TRI9",
                color="#2b6cb0",
                ylabel="Detrended IODW (°C)",
                mod_label="MEEUS_R3 (Lead −3 mo, TRI9)",
                title="Leg 1: Western Indian Ocean Dipole (IODW, +0.62 °C/cent linear trend removed)",
            ),
            dict(
                run="IODE_TRI9",
                color="#d95319",
                ylabel="Detrended IODE (°C)",
                mod_label="MEEUS_R3 (Lead −3 mo, IR=−0.35, TRI9)",
                title="Leg 2: Eastern Indian Ocean Dipole (IODE, +0.34 °C/cent linear trend removed, IR=−0.35)",
            ),
        ],
        xlim=(1880.0, 2022.0),
        shade_pre=False,
    )

    # 2. Southern Oscillation Dipole Pair (Tahiti & Darwin, 1866-2026.58)
    # Also compute reconstructed dipole (Tahiti - Darwin) correlation!
    at = np.loadtxt(BASE / "TAHITI_TRI9/lte_results.csv", delimiter=",")
    ad = np.loadtxt(BASE / "DARWIN_TRI9/lte_results.csv", delimiter=",")
    t = at[:, 0]
    soi_obs = tri9(at[:, 2] - ad[:, 2])
    soi_mod = at[:, 1] - ad[:, 1]
    mtr = (t >= 1880.0) & (t < 2000.0)
    mho = (t >= 2000.0)
    mb18 = (t >= 2018.6)
    r_soi_tr = corr(soi_obs[mtr], soi_mod[mtr])
    r_soi_ho = corr(soi_obs[mho], soi_mod[mho])
    r_soi_18 = corr(soi_obs[mb18], soi_mod[mb18])
    print(f"Reconstructed Dipole (Tahiti - Darwin, TRI9): TR={r_soi_tr:+.4f}, HO(2000-2026.6)={r_soi_ho:+.4f}, Blind(2018.6-2026.6)={r_soi_18:+.4f}")

    # Save dipole diff metrics into json
    D["reconstructed_soi_dipole_tri9"] = {
        "TR_1880_2000": r_soi_tr,
        "HO_2000_2026": r_soi_ho,
        "BLIND_2018_2026": r_soi_18,
    }
    (BASE / "dipole_pairs_results.json").write_text(json.dumps(D, indent=2) + "\n")

    plot_pair(
        BASE / "dipole_pair_tahiti_darwin_fullspan.png",
        f"Southern Oscillation Dipole Pair (Tahiti & Darwin SLP, 1866–2026) — Zero-Shot TIDES=MEEUS_R3 (Tahiti−Darwin TRI9: TR {r_soi_tr:+.2f}, HO {r_soi_ho:+.2f})",
        [
            dict(
                run="TAHITI_TRI9",
                color="#2b6cb0",
                ylabel="Tahiti SLP Anom (hPa)",
                mod_label="MEEUS_R3 (Lead 0, TRI9)",
                title="Leg 1: Tahiti SLP Anomaly (SOI Positive Pole, 1866–2026.6)",
            ),
            dict(
                run="DARWIN_TRI9",
                color="#d95319",
                ylabel="Darwin SLP Anom (hPa)",
                mod_label="MEEUS_R3 (Lead 0, TRI9)",
                title="Leg 2: Darwin SLP Anomaly (SOI Negative Pole, 1866–2026.6)",
            ),
        ],
        xlim=(1866.0, 2026.6),
        shade_pre=True,
    )


if __name__ == "__main__":
    main()
