#!/usr/bin/env python3
"""
Mathematical Geoenergy (Wiley, 2019) Style Geospatial Standing-Wave Analysis
============================================================================
Frames the HadSLP2r (1883.67-2017.42, N=1606) 7-winding SOI manifold analysis
in the exact visual fashion of Mathematical Geoenergy (Pacific-centered map,
solid black continents, Darwin & Tahiti callouts, equatorial standing-wave
overlays for low-k vs high-k & beat-packet windings) plus a 2x4 2D small-
multiples breakdown of every individual winding contribution W1..W7 and total R².
"""

import gzip
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/soi_xlsm_exact_ada")
HAD_DIR = ROOT / "hadslp2r"
GZ_PATH = HAD_DIR / "hadslp2r.asc.gz"
cartopy.config["data_dir"] = str(HAD_DIR / "cartopy_data")


def load_hadslp2r():
    dates, grids = [], []
    with gzip.open(GZ_PATH, "rt") as f:
        while True:
            hdr = f.readline()
            if not hdr:
                break
            toks = hdr.split()
            if len(toks) < 2:
                continue
            yr, mo = int(toks[0]), int(toks[1])
            dates.append(yr + (mo - 0.5) / 12.0)
            grids.append([[float(x) * 0.01 for x in f.readline().split()] for _ in range(37)])
    dates = np.array(dates, dtype=float)
    slp = np.roll(np.array(grids, dtype=float), 36, axis=2)  # 0°E..355°E
    lats = np.linspace(90.0, -90.0, 37)
    lons = np.linspace(0.0, 355.0, 72)
    return dates, lats, lons, slp


def main():
    dates, lats, lons, slp = load_hadslp2r()
    arr = np.loadtxt(ROOT / "lte_results.csv", delimiter=",")
    w_json = json.loads((ROOT / "lt.exe.windings.json").read_text())
    mask = (arr[:, 0] > 1883.66) & (arr[:, 0] < 2017.46)
    idx = np.where(mask)[0]
    t_soi = arr[idx, 0]
    r_man = arr[idx - 3, 3]
    N = len(t_soi)

    # Remove 1883-2017 monthly climatology at every (lat, lon)
    m_clim = (dates >= 1883.0) & (dates < 2018.0)
    months = np.floor((dates - np.floor(dates)) * 12.0).astype(int) % 12
    anom = np.empty_like(slp)
    for mo in range(12):
        mc = m_clim & (months == mo)
        anom[months == mo] = slp[months == mo] - np.mean(slp[mc], axis=0, keepdims=True)

    # Interpolate full 2D grid onto aligned time axis (lag = -2 mo)
    t_al = t_soi - 2.0 / 12.0
    # Fast vectorized linear interpolation along time axis
    i_hi = np.clip(np.searchsorted(dates, t_al), 1, len(dates) - 1)
    i_lo = i_hi - 1
    w_hi = (t_al - dates[i_lo]) / (dates[i_hi] - dates[i_lo])
    Y2d = (1.0 - w_hi[:, None, None]) * anom[i_lo] + w_hi[:, None, None] * anom[i_hi]  # (N, 37, 72)

    # 5-month smoothed 2D grid for total R²
    ker5 = np.ones(5) / 5.0
    Y2d_flat = Y2d.reshape(N, -1)
    Y2d_ma5 = np.apply_along_axis(lambda v: np.convolve(v, ker5, mode="same"), 0, Y2d_flat)

    # Build 7-winding design matrix X on frozen manifold r_man
    ks = [float(row[0]) for row in w_json["k_amp_phase"]]
    X = [np.ones(N), r_man]
    for k in ks:
        X.append(np.sin(2.0 * math.pi * k * r_man))
        X.append(np.cos(2.0 * math.pi * k * r_man))
    X = np.column_stack(X)

    # OLS fit at ALL 37x72 = 2664 grid cells simultaneously!
    B2d, *_ = np.linalg.lstsq(X, Y2d_flat, rcond=None)       # (16, 2664)
    Yhat_raw = X @ B2d
    B2d_ma5, *_ = np.linalg.lstsq(X, Y2d_ma5, rcond=None)
    Yhat_ma5 = X @ B2d_ma5

    # Compute 2D CC (5-mo) and signed standing-wave correlation map
    def col_cc(A, B):
        Ac = A - A.mean(axis=0, keepdims=True)
        Bc = B - B.mean(axis=0, keepdims=True)
        return np.sum(Ac * Bc, axis=0) / (np.linalg.norm(Ac, axis=0) * np.linalg.norm(Bc, axis=0) + 1e-12)

    cc2d_ma5 = col_cc(Yhat_ma5, Y2d_ma5).reshape(37, 72)

    # Complex 2D eigenmodes Z_m(lat, lon) rotated so Darwin (15°S, 130°E) is at phase 0° (positive)
    i_lat_dar = int(np.argmin(np.abs(lats - (-15.0))))
    i_lon_dar = int(np.argmin(np.abs(lons - 130.0)))
    Z2d = np.zeros((7, 37, 72), dtype=complex)
    for m in range(7):
        z = (B2d[2 + 2 * m] + 1j * B2d[3 + 2 * m]).reshape(37, 72)
        ph_ref = np.angle(z[i_lat_dar, i_lon_dar])
        Z2d[m] = z * np.exp(-1j * ph_ref)

    # Signed standing-wave correlation map for Hero background (sign from W1 real axis: Darwin warm +, Tahiti cool -)
    signed_cc2d = cc2d_ma5 * np.sign(np.real(Z2d[0]))

    # Equatorial/tropical belt (20°S-10°N) 1D longitude profiles for Hero wave overlays
    lat_mask = (lats >= -20.0) & (lats <= 10.0)
    w_lat = np.cos(np.radians(lats[lat_mask])); w_lat /= np.sum(w_lat)
    Z_belt = np.tensordot(Z2d[:, lat_mask, :], w_lat, axes=([1], [0]))  # (7, 72)
    # Re-reference belt phase to Darwin 130°E
    for m in range(7):
        Z_belt[m] *= np.exp(-1j * np.angle(Z_belt[m, i_lon_dar]))

    ip_mask = (lons >= 60.0) & (lons <= 280.0)
    def sw_purity(zv):
        return float(0.5 * (1.0 + abs(np.sum(zv ** 2)) / (np.sum(np.abs(zv) ** 2) + 1e-15)))
    rhos_ip = [sw_purity(Z_belt[m, ip_mask]) for m in range(7)]

    # =========================================================================
    # FIGURE: Mathematical Geoenergy Style Hero Map + 2x4 Winding Breakdown
    # =========================================================================
    proj = ccrs.PlateCarree(central_longitude=180.0)
    pc = ccrs.PlateCarree()

    fig = plt.figure(figsize=(15.5, 13.8), facecolor="white")
    gs = fig.add_gridspec(3, 4, height_ratios=[2.35, 1.0, 1.0], hspace=0.28, wspace=0.12)

    # Custom Geoenergy-inspired bright diverging colormap (deep blue -> cyan -> yellow -> orange -> red)
    geo_cmap = mcolors.LinearSegmentedColormap.from_list(
        "geoenergy",
        ["#08306b", "#1f78b4", "#41b6c4", "#ffff99", "#fed976", "#fd8d3c", "#e31a1c"],
        N=256,
    )

    # --- TOP HERO PANEL: Pacific-Centered Standing Waves (95°E .. 295°E, 45°S .. 45°N) ---
    axH = fig.add_subplot(gs[0, :], projection=proj)
    axH.set_extent([95, 295, -45, 45], crs=pc)

    # Plot 2D signed standing-wave correlation map (interpolated smoothly with pcolormesh/contourf)
    # Pad cyclic wrap for clean contourf
    lons_c = np.append(lons, 360.0)
    field_c = np.hstack([signed_cc2d, signed_cc2d[:, :1]])
    cf = axH.contourf(
        lons_c, lats, field_c,
        levels=np.linspace(-0.62, 0.62, 33),
        cmap=geo_cmap, extend="both", transform=pc, zorder=1,
    )
    axH.add_feature(cfeature.LAND, facecolor="#111111", edgecolor="#111111", linewidth=0.6, zorder=2)
    gl = axH.gridlines(crs=pc, draw_labels=True, linewidth=0.5, color="#444444", alpha=0.45, linestyle=":")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 8.5}; gl.ylabel_style = {"size": 8.5}

    # Equator line
    axH.plot([95, 295], [0, 0], color="#222222", lw=0.8, alpha=0.6, transform=pc, zorder=3)

    # Overlay empirical HadSLP2r standing-wave profiles right across the Equator (95°E..295°E)!
    # Flip sign of Re(Z_belt) so Darwin=trough (-), Tahiti=crest (+) matching Mathematical Geoenergy!
    m_pac = (lons >= 95.0) & (lons <= 295.0)
    lon_p = lons[m_pac]

    def norm_wave(v, scale_deg=18.0):
        return -v / (np.max(np.abs(v)) + 1e-12) * scale_deg

    w1_curve = norm_wave(np.real(Z_belt[0, m_pac]), scale_deg=18.0)
    w5_curve = norm_wave(np.real(Z_belt[4, m_pac]), scale_deg=14.0)
    w2_curve = norm_wave(np.real(Z_belt[1, m_pac]), scale_deg=15.0)
    w7_curve = norm_wave(np.real(Z_belt[6, m_pac]), scale_deg=12.0)
    # Beat pair W4+W6 amplitude envelope (showing Central Pacific localization!)
    w46_env = (np.abs(Z_belt[3, m_pac]) + np.abs(Z_belt[5, m_pac]))
    w46_env = w46_env / np.max(w46_env) * 16.0

    # Shaded Central-Pacific beat wavepacket envelope (W4 + W6)
    axH.fill_between(lon_p, -w46_env, w46_env, color="#7b3294", alpha=0.16, transform=pc, zorder=4)
    axH.plot(lon_p, w46_env, color="#6a0dad", lw=1.5, ls=":", transform=pc, zorder=5,
             label="Beat Pair W4+W6 Envelope (k=21.7/21.3, C. Pac 195–245°E)")
    axH.plot(lon_p, -w46_env, color="#6a0dad", lw=1.5, ls=":", transform=pc, zorder=5)

    # Low-k standing waves (Green, matching Geoenergy)
    axH.plot(lon_p, w1_curve, color="#009e3a", lw=3.2, transform=pc, zorder=7,
             label=f"Low-k Primary W1 (k={ks[0]:.2f}, ρ_SW={rhos_ip[0]:.3f}) — Darwin/Tahiti Dipole")
    axH.plot(lon_p, w5_curve, color="#007a2e", lw=1.7, ls="--", transform=pc, zorder=6,
             label=f"Low-k Secondary W5 (k={ks[4]:.2f}, ρ_SW={rhos_ip[4]:.3f})")

    # High-k standing waves (Red, matching Geoenergy)
    axH.plot(lon_p, w2_curve, color="#e01e1e", lw=2.5, transform=pc, zorder=7,
             label=f"High-k Harmonic W2 (~15x, k={ks[1]:.2f}, ρ_SW={rhos_ip[1]:.3f}) — East-Shifted")
    axH.plot(lon_p, w7_curve, color="#c01010", lw=1.6, ls="--", transform=pc, zorder=6,
             label=f"Highest-k W7 (k={ks[6]:.2f}, ρ_SW={rhos_ip[6]:.3f})")

    # Bold Darwin & Tahiti callouts (matching ref_geoenergy.png!)
    axH.plot([130.9, 130.9], [-12.4, -20.0], color="white", lw=2.6, transform=pc, zorder=9)
    axH.text(130.9, -24.5, "Darwin", color="white", fontsize=14, fontweight="bold",
             ha="center", va="top", transform=pc, zorder=10)
    axH.plot([210.4, 210.4], [-17.5, -24.5], color="#111111", lw=2.6, transform=pc, zorder=9)
    axH.text(210.4, -26.5, "Tahiti", color="#111111", fontsize=14, fontweight="bold",
             ha="center", va="top", transform=pc, zorder=10,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))

    # Dateline standing-wave node marker
    axH.axvline(0.0, color="#111111", lw=1.2, ls="-.", alpha=0.7, zorder=6)  # central_lon=180 => x=0 is 180°E!
    axH.text(180.0, 39.5, "Standing-Wave Node (180°E)", color="#111111", fontsize=9.0, fontweight="bold",
             ha="center", va="top", transform=pc, zorder=10,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444", alpha=0.85))

    axH.set_title(
        "ENSO / SOI Geospatial Standing Waves in HadSLP2r (1883–2017): Low-k Dipole, High-k Harmonics & Central-Pacific Beat Envelope\n"
        "Background: Signed 7-Winding HadSLP2r Correlation (Warm = Darwin Pole +, Cool = Tahiti/East Pac Pole −) | Curves: Normalized Equatorial Re(Z_m)",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    axH.legend(loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=2, fontsize=8.4, frameon=True, framealpha=0.95)

    # Colorbar for Hero Panel
    cbar = fig.colorbar(cf, ax=axH, orientation="vertical", pad=0.015, fraction=0.022, shrink=0.90)
    cbar.set_label("Signed 7w Correlation r", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)

    # --- BOTTOM 2x4 SMALL MULTIPLES: Individual 2D Standing-Wave Maps for W1..W7 + Total R² ---
    w_titles = [
        f"W1 (k={ks[0]:.2f}, 1x)  ρ_SW={rhos_ip[0]:.3f}",
        f"W2 (k={ks[1]:.2f}, ~15x)  ρ_SW={rhos_ip[1]:.3f}",
        f"W3 (k={ks[2]:.2f}, ~7x)  ρ_SW={rhos_ip[2]:.3f}",
        f"W4 (k={ks[3]:.2f}, beat)  ρ_SW={rhos_ip[3]:.3f}",
        f"W5 (k={ks[4]:.2f})  ρ_SW={rhos_ip[4]:.3f}",
        f"W6 (k={ks[5]:.2f}, beat)  ρ_SW={rhos_ip[5]:.3f}",
        f"W7 (k={ks[6]:.2f}, max-k)  ρ_SW={rhos_ip[6]:.3f}",
    ]
    for m in range(7):
        r_idx = 1 + m // 4
        c_idx = m % 4
        ax = fig.add_subplot(gs[r_idx, c_idx], projection=proj)
        ax.set_extent([95, 295, -40, 40], crs=pc)
        fld = np.real(Z2d[m])
        # Symmetric color scale per winding (98th percentile in Pacific box)
        pac_box = fld[(lats >= -40) & (lats <= 40), :][:, (lons >= 95) & (lons <= 295)]
        vmax = float(np.percentile(np.abs(pac_box), 98)) + 1e-6
        fld_c = np.hstack([fld, fld[:, :1]])
        ax.contourf(lons_c, lats, fld_c, levels=np.linspace(-vmax, vmax, 21),
                    cmap="RdBu_r", extend="both", transform=pc, zorder=1)
        ax.add_feature(cfeature.LAND, facecolor="#181818", edgecolor="#181818", linewidth=0.4, zorder=2)
        ax.plot([95, 295], [0, 0], color="#333333", lw=0.5, alpha=0.5, transform=pc, zorder=3)
        ax.plot(130.9, -12.4, "o", color="#00ff66", mec="#000000", ms=4.5, transform=pc, zorder=5)
        ax.plot(210.4, -17.5, "^", color="#ffdd00", mec="#000000", ms=5.0, transform=pc, zorder=5)
        ax.set_title(f"{w_titles[m]}\n(±{vmax:.3f} hPa)", fontsize=8.3, fontweight="bold", pad=3)

    # Panel 8 (bottom right): Total 7-Winding R² (%) map (5-mo smoothed)
    ax8 = fig.add_subplot(gs[2, 3], projection=proj)
    ax8.set_extent([95, 295, -40, 40], crs=pc)
    r2_pct = 100.0 * (cc2d_ma5 ** 2)
    r2_c = np.hstack([r2_pct, r2_pct[:, :1]])
    cf8 = ax8.contourf(lons_c, lats, r2_c, levels=np.linspace(0, 36, 19),
                       cmap="inferno", extend="max", transform=pc, zorder=1)
    ax8.add_feature(cfeature.LAND, facecolor="#181818", edgecolor="#444444", linewidth=0.4, zorder=2)
    ax8.plot([95, 295], [0, 0], color="white", lw=0.5, alpha=0.5, transform=pc, zorder=3)
    ax8.plot(130.9, -12.4, "o", color="#00ff66", mec="#000000", ms=4.5, transform=pc, zorder=5)
    ax8.plot(210.4, -17.5, "^", color="#ffdd00", mec="#000000", ms=5.0, transform=pc, zorder=5)
    ax8.set_title(f"Total 7-Winding R² (5-mo SLP)\n(Peak {np.max(r2_pct[(lats>=-30)&(lats<=20),:][:, (lons>=95)&(lons<=295)]):.1f}%; ●Darwin ▲Tahiti)",
                  fontsize=8.3, fontweight="bold", pad=3)

    out_png = HAD_DIR / "hadslp2r_geoenergy_standing_waves.png"
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
