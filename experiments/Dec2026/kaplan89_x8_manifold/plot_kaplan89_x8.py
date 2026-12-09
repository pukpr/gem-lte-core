#!/usr/bin/env python3
"""Figures for run_kaplan89_x8.py: global SST reconstruction and per-quad skill map."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import run_kaplan89_x8 as K

OUT = K.OUT
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def ma(x, n=12):
    k = np.ones(n) / n
    y = np.convolve(np.nan_to_num(x), k, mode="same")
    y[~np.isfinite(x)] = np.nan
    return y


def global_fig(res):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), gridspec_kw={"height_ratios": [1.2, 1, 1]})
    for ax, mode, smooth, title in (
        (axes[0], "HP", 1, "Fast band (<5 yr): 89 quads trained on 60-month high-passed SST"),
        (axes[1], "HP", 1, "Fast band, blind holdout 2000-2023"),
        (axes[2], "RAW", 12, "Raw quads (12-month mean): per-quad linear trend + fast band"),
    ):
        a = np.loadtxt(OUT / f"global_{mode}.csv", delimiter=",")
        t, recon, glob = a[:, 0], a[:, 1], a[:, 3]
        ref = K.hp(glob) if mode == "HP" else glob
        enso = K.enso_only(t, ref)
        ok = np.isfinite(recon)
        if ax is axes[1]:
            ok &= t >= 1998.0
        g = res[mode]["global"]["kaplan_global"]["holdout"]
        e = res[mode]["enso_only"]["kaplan_global"]["holdout"]
        ax.plot(t[ok], ma(ref, smooth)[ok], color=INK, lw=1.0, label="Kaplan global SST (observed)")
        ax.plot(t[ok], ma(enso, smooth)[ok], color=ORANGE, lw=1.4, ls=(0, (4, 2)),
                label="ENSO-only control: X8 NINO3.4 model regressed on target, 1882-2000")
        ax.plot(t[ok], ma(recon, smooth)[ok], color=BLUE, lw=1.6,
                label="Prorated 89-quad reconstruction")
        ax.axvline(K.T_SPLIT, color=AXIS, lw=1.2)
        ax.text(K.T_SPLIT + 0.3, 0.03, "blind holdout \u2192", transform=ax.get_xaxis_transform(),
                va="bottom", color=INK2, fontsize=9)
        ax.set_title(f"{title}\nholdout r: reconstruction {g['r']:+.2f} (detrended {g['r_detr']:+.2f}), "
                     f"ENSO-only {e['r']:+.2f}", loc="left", color=INK, fontsize=10.5)
        ax.set_ylabel("SST anomaly (°C)")
    fig.suptitle("Kaplan SST rebuilt from 89 quads on one frozen cross-basin manifold "
                 "(X8 tied-Bessel MEEUS_MAIN)", x=0.01, y=0.995, ha="left", color=INK, fontsize=13)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "kaplan89_x8_global_sst.png", dpi=130)


def map_fig(res):
    t, sst, lat, lon = K.load_kaplan()
    land = np.ma.getmaskarray(sst).all(axis=0)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    for ax, key, label in ((axes[0], "HP_HO", "fast-band holdout r (2000-2023)"),
                           (axes[1], "TR", "fast-band training r (1882-2000)")):
        ax.grid(False)
        lon180 = np.where(lon > 180, lon - 360, lon)
        o = np.argsort(lon180)
        ax.pcolormesh(lon180[o], lat, np.where(land[:, o], 1.0, np.nan), cmap="Greys",
                      vmin=0, vmax=4, shading="nearest")
        vals = res["HP"]["per_quad"]
        norm = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
        for n, v in vals.items():
            la, lo = v["lat"], v["lon"]
            ax.add_patch(plt.Rectangle((lo - 10 + 0.6, la - 10 + 0.6), 18.8, 18.8,
                                       color=DIV(norm(v[key])), alpha=0.9, lw=0))
            lag = res["lags"][n]["lag"]
            ax.text(lo, la + 2.5, f"{v[key]:+.2f}", ha="center", va="center", fontsize=6.5, color=INK)
            if lag:
                ax.text(lo, la - 4, f"{lag:+d} mo", ha="center", va="center", fontsize=6, color=INK2)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-72, 92)
        ax.set_aspect("equal")
        ax.set_title(f"Per-quad {label}, HP mode. Small label = quad lag vs NINO3.4 (chosen on 1882-2000)",
                     loc="left", color=INK, fontsize=11)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV)
        fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.01, label="r")
    fig.tight_layout()
    fig.savefig(OUT / "kaplan89_x8_quad_map.png", dpi=130)


def main():
    res = json.loads((OUT / "kaplan89_x8_results.json").read_text())
    global_fig(res)
    map_fig(res)


if __name__ == "__main__":
    main()
