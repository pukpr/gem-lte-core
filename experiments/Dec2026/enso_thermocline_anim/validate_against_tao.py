#!/usr/bin/env python3
"""
Empirical Validation of 2D Separable Standing-Wave Thermocline Model
====================================================================
Compares the 2D equatorial thermocline reconstruction h(x, t)
(derived purely from LTE Indo-Pacific SST indices NINO4, NINO3.4, NINO3,
NINO1+2 with separable standing waves kappa_m = gamma * k_m) against:

  1. Direct Equatorial TAO/TRITON Buoy 20°C Isotherm Depth (Z20 / ISO_6)
     at latitude = 0° across longitudes 137°E to 95°W (NOAA/PMEL ERDDAP
     dataset pmelTaoMonIso, 1980-2023).
  2. NOAA/PMEL GTMBA Warm Water Volume (WWV) indices (1980-2023):
     - WWV_West (120°E - 155°W)
     - WWV_East (155°W - 80°W)
     - WWV_Tilt = WWV_East - WWV_West (the primary basin sloshing mode)
     - WWV_Total (120°E - 80°W)

Note: The 2D LTE model NEVER saw any subsurface TAO buoy or WWV data.
This is a 100% out-of-domain physical validation of the separable
standing-wave thermocline sloshing estimate.
"""

import csv
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_tao_val")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

REPO_ROOT = "/home/paul/gemini/gem-lte-core"
ANIM_DIR = os.path.join(REPO_ROOT, "experiments/Dec2026/enso_thermocline_anim")
sys.path.insert(0, ANIM_DIR)
import make_thermocline_animation as mta

TAO_CSV = os.path.join(ANIM_DIR, "tao_eq_iso20.csv")
WWV_TOT = os.path.join(ANIM_DIR, "tao_wwv.dat")
WWV_W = os.path.join(ANIM_DIR, "tao_wwv_west.dat")
WWV_E = os.path.join(ANIM_DIR, "tao_wwv_east.dat")

OUT_PNG = os.path.join(ANIM_DIR, "tao_validation_comparison.png")
OUT_JSON = os.path.join(ANIM_DIR, "tao_validation_results.json")


def load_wwv(path):
    """Parse NOAA/PMEL WWV .dat file -> (yr_decimal, volume, anomaly)."""
    yrs, vols, anoms = [], [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3 and parts[0].isdigit() and len(parts[0]) == 6:
                y = int(parts[0][:4])
                m = int(parts[0][4:6])
                yrs.append(y + (m - 0.5) / 12.0)
                vols.append(float(parts[1]))
                anoms.append(float(parts[2]))
    return np.array(yrs), np.array(vols), np.array(anoms)


def load_tao_iso20(path):
    """Parse ERDDAP pmelTaoMonIso CSV -> dict[lon_deg] = (yr_decimal, iso20_m)."""
    by_lon = {}
    with open(path) as f:
        rdr = csv.reader(f)
        header = next(rdr)
        units = next(rdr)
        for row in rdr:
            if len(row) < 5 or row[4] in ("", "NaN", "nan"):
                continue
            lon = round(float(row[1]), 1)
            tstr = row[3]  # YYYY-MM-DDTHH:MM:SSZ
            y = int(tstr[:4])
            m = int(tstr[5:7])
            t_dec = y + (m - 0.5) / 12.0
            val = float(row[4])
            by_lon.setdefault(lon, []).append((t_dec, val))

    cleaned = {}
    for lon, pts in sorted(by_lon.items()):
        pts.sort()
        # Keep moorings with at least 120 valid monthly observations (10+ years)
        if len(pts) >= 120:
            arr = np.array(pts)
            cleaned[lon] = (arr[:, 0], arr[:, 1])
    return cleaned


def best_lag_corr(model_sig, obs_sig, max_lag=9):
    """Return (r_lag0, best_r, best_lag_months) where positive lag means obs leads model."""
    m = model_sig - np.mean(model_sig)
    o = obs_sig - np.mean(obs_sig)
    r0 = float(np.corrcoef(m, o)[0, 1])
    best_r, best_lag = r0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            # obs(t - lag) vs model(t) -> obs leads model by lag months
            r = float(np.corrcoef(m[lag:], o[:-lag])[0, 1])
        elif lag < 0:
            k = -lag
            r = float(np.corrcoef(m[:-k], o[k:])[0, 1])
        else:
            r = r0
        if r > best_r:
            best_r, best_lag = r, lag
    return r0, best_r, best_lag


def fmt_lon(lon):
    if lon < 180:
        return f"{int(round(lon))}°E"
    elif abs(lon - 180) < 0.5:
        return "180°"
    else:
        return f"{int(round(360 - lon))}°W"


def main():
    # 1. Build 2D separable standing-wave model
    yr_m, lon_grid, xi_grid, eta_m, Y_rec, Y_mod, Y_obs = mta.build_separable_model()
    h_clim = mta.mean_thermocline_depth(xi_grid)
    h_anom_m = mta.ALPHA_H * eta_m  # (N_m, 161) in meters
    h_tot_m = h_clim[None, :] + h_anom_m

    # Align monthly timestamps cleanly by integer year-month key (YYYY*12 + M-1)
    # Note: lte_results uses year + month/12 (e.g. 1880.0833 = Jan 1880 -> key = 1880*12 + 0)
    ym_m = np.round(yr_m * 12.0).astype(int) - 1
    ym_to_idx = {int(k): i for i, k in enumerate(ym_m)}

    # 2. Validate against NOAA/PMEL WWV (Total, West, East, Tilt)
    yr_wt, vol_wt, anom_wt = load_wwv(WWV_TOT)
    yr_ww, vol_ww, anom_ww = load_wwv(WWV_W)
    yr_we, vol_we, anom_we = load_wwv(WWV_E)

    # Common overlap 1980-2023 (yr_wt uses y + (m-0.5)/12 -> floor(yr_wt*12) = y*12 + m - 1)
    ym_w = np.floor(yr_wt * 12.0).astype(int)
    idx_m_list, idx_w_list = [], []
    for iw, key in enumerate(ym_w):
        if key in ym_to_idx:
            idx_m_list.append(ym_to_idx[key])
            idx_w_list.append(iw)
    idx_m_arr = np.array(idx_m_list)
    idx_w_arr = np.array(idx_w_list)
    yr_common = yr_wt[idx_w_arr]

    # Model basin-integrated thermocline anomalies (West: 120E-205E/155W, East: 205E-280E)
    mask_west = (lon_grid >= 120.0) & (lon_grid <= 205.0)
    mask_east = (lon_grid >= 205.0) & (lon_grid <= 280.0)
    mod_west = h_anom_m[idx_m_arr][:, mask_west].mean(axis=1)
    mod_east = h_anom_m[idx_m_arr][:, mask_east].mean(axis=1)
    mod_tot = h_anom_m[idx_m_arr].mean(axis=1)
    mod_tilt = mod_east - mod_west

    obs_west = anom_ww[idx_w_arr]
    obs_east = anom_we[idx_w_arr]
    obs_tot = anom_wt[idx_w_arr]
    obs_tilt = obs_east - obs_west

    wwv_stats = {}
    print("\n=== NOAA/PMEL Warm Water Volume Validation (1980-2023, N=%d months) ===" % len(yr_common))
    for name, m_sig, o_sig in [
        ("WWV_Tilt (East - West Slosh)", mod_tilt, obs_tilt),
        ("WWV_East (155W - 80W)", mod_east, obs_east),
        ("WWV_West (120E - 155W)", mod_west, obs_west),
        ("WWV_Total (120E - 80W)", mod_tot, obs_tot),
    ]:
        r0, r_best, lag = best_lag_corr(m_sig, o_sig, max_lag=9)
        wwv_stats[name] = {"r_lag0": round(r0, 4), "r_best": round(r_best, 4), "obs_leads_months": int(lag)}
        print(f"  {name:30s}: r(lag=0) = {r0:+.4f} | best r = {r_best:+.4f} (obs leads by {lag:+d} mo)")

    # 3. Validate against Direct Equatorial TAO/TRITON Moorings (ISO_6, latitude = 0°)
    tao_data = load_tao_iso20(TAO_CSV)
    print(f"\n=== Direct Equatorial TAO/TRITON Buoy Z20 Validation ({len(tao_data)} moorings, 0°N) ===")
    mooring_stats = []
    for lon, (t_obs, z_obs) in tao_data.items():
        # Match by year-month
        ym_o = np.floor(t_obs * 12.0).astype(int)
        im_l, io_l = [], []
        for io, key in enumerate(ym_o):
            if key in ym_to_idx:
                im_l.append(ym_to_idx[key])
                io_l.append(io)
        if len(im_l) < 100:
            continue
        im_a, io_a = np.array(im_l), np.array(io_l)
        # Interpolate model at exact mooring longitude
        lon_idx = int(np.argmin(np.abs(lon_grid - lon)))
        z_mod = h_tot_m[im_a, lon_idx]
        z_o = z_obs[io_a]
        # Remove seasonal cycle or mean to evaluate anomaly correlation
        z_o_anom = z_o - np.mean(z_o)
        z_m_anom = z_mod - np.mean(z_mod)
        r0 = float(np.corrcoef(z_m_anom, z_o_anom)[0, 1])
        rmse_anom = float(np.sqrt(np.mean((z_m_anom - z_o_anom) ** 2)))
        std_o = float(np.std(z_o_anom))
        std_m = float(np.std(z_m_anom))
        mean_o = float(np.mean(z_o))
        mean_m = float(h_clim[lon_idx])
        mooring_stats.append({
            "lon": float(lon),
            "label": fmt_lon(lon),
            "n_months": int(len(im_a)),
            "mean_tao_m": round(mean_o, 1),
            "mean_model_m": round(mean_m, 1),
            "std_tao_m": round(std_o, 1),
            "std_model_m": round(std_m, 1),
            "r_anom": round(r0, 4),
            "rmse_anom_m": round(rmse_anom, 1),
        })
        print(
            f"  {fmt_lon(lon):5s} (N={len(im_a):3d}): mean TAO={mean_o:5.1f}m vs mod={mean_m:5.1f}m | "
            f"std TAO={std_o:4.1f}m vs mod={std_m:4.1f}m | r = {r0:+.4f} | RMSE = {rmse_anom:4.1f}m"
        )

    # 4. Build 4-Panel Publication Validation Figure
    fig = plt.figure(figsize=(15.0, 9.6), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.20, left=0.065, right=0.97, top=0.895, bottom=0.07)

    fig.suptitle(
        "Empirical Validation: 2D Separable Standing-Wave LTE Model vs. NOAA/PMEL TAO Thermocline Observations",
        color="#f8fafc", fontsize=14.0, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.922,
        "Out-of-Domain Subsurface Validation (Model trained ONLY on SST NINO indices; ZERO TAO/WWV data used in fit)",
        color="#94a3b8", fontsize=9.8, ha="center"
    )

    # --- Panel A: East-West Thermocline Tilt (Sloshing Mode) vs PMEL WWV_East - WWV_West ---
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor("#0b1324")
    z_obs_tilt = (obs_tilt - np.mean(obs_tilt)) / np.std(obs_tilt)
    z_mod_tilt = (mod_tilt - np.mean(mod_tilt)) / np.std(mod_tilt)
    axA.axhline(0, color="#475569", lw=0.8)
    axA.plot(yr_common, z_obs_tilt, color="#38bdf8", lw=1.4, alpha=0.88, label="NOAA/PMEL TAO WWV Tilt (East − West)")
    axA.plot(yr_common, z_mod_tilt, color="#fb923c", lw=1.5, alpha=0.92, label="2D Standing-Wave LTE Tilt (East − West)")
    r_tilt = wwv_stats["WWV_Tilt (East - West Slosh)"]["r_lag0"]
    axA.set_title(f"(A) Basin Sloshing Tilt Mode (1980–2023)  |  r = +{r_tilt:.3f}", color="#f8fafc", fontsize=10.8, fontweight="bold", pad=6)
    axA.set_ylabel("Standardized Tilt (σ)", color="#e2e8f0", fontsize=9.5)
    axA.set_xlim(1980, 2023)
    axA.set_ylim(-3.2, 3.8)
    axA.tick_params(colors="#cbd5e1", labelsize=8.8)
    axA.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # --- Panel B: Longitude-by-Longitude Correlation r(x) & Mean Depth Profile across TAO Moorings ---
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor("#0b1324")
    lons_m = [s["lon"] for s in mooring_stats]
    rs_m = [s["r_anom"] for s in mooring_stats]
    bars = axB.bar(lons_m, rs_m, width=7.5, color=["#f87171" if r < 0 else "#38bdf8" if r < 0.5 else "#facc15" for r in rs_m], edgecolor="#0f172a", lw=0.8, alpha=0.9)
    for x, r in zip(lons_m, rs_m):
        axB.text(x, r + 0.03 if r >= 0 else r - 0.075, f"{r:+.2f}", color="#f8fafc", fontsize=7.8, ha="center", fontweight="bold")
    axB.axhline(0, color="#94a3b8", lw=0.9)
    axB.axvline(190.0, color="#facc15", lw=1.0, ls="--", alpha=0.65)
    axB.text(191.5, 0.80, "Real TAO Hinge\n(~170°W)", color="#facc15", fontsize=7.8, va="top")
    axB.set_xlim(135, 274)
    axB.set_ylim(-0.68, 0.90)
    axB.set_xticks(lons_m)
    axB.set_xticklabels([fmt_lon(x) for x in lons_m], rotation=35, ha="right", color="#cbd5e1", fontsize=8.0)
    axB.set_ylabel("Anomaly Correlation r (Model vs TAO Z20)", color="#e2e8f0", fontsize=9.5)
    axB.set_title("(B) Point-by-Point Skill at Equatorial TAO Moorings (0°N)", color="#f8fafc", fontsize=10.8, fontweight="bold", pad=6)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # --- Panel C: Iconic Event Cross-Section Comparison (TAO Buoys vs 2D Model Curve) ---
    axC = fig.add_subplot(gs[1, 0])
    axC.set_facecolor("#0b1324")
    # Plot Climatology + Dec 1997 Super El Nino + Dec 1998 La Nina
    axC.plot(lon_grid, h_clim, color="#94a3b8", lw=1.3, ls="--", alpha=0.65, label="Model Clim 20°C")
    tao_means = [s["mean_tao_m"] for s in mooring_stats]
    axC.scatter(lons_m, tao_means, color="#cbd5e1", s=34, marker="s", zorder=5, label="TAO Mean 20°C")

    for target_ym, target_lbl, col in [
        (1997 * 12 + 11, "Dec 1997 El Niño", "#fb923c"),
        (1998 * 12 + 11, "Dec 1998 La Niña", "#38bdf8"),
    ]:
        if target_ym in ym_to_idx:
            im = ym_to_idx[target_ym]
            axC.plot(lon_grid, h_tot_m[im], color=col, lw=2.2, label=f"Model {target_lbl}")
            # Gather TAO buoy points within ±1 month of target_ym
            bx, by = [], []
            for lon, (t_o, z_o) in tao_data.items():
                ym_o = np.floor(t_o * 12.0).astype(int)
                m_hit = np.abs(ym_o - target_ym) <= 1
                if np.any(m_hit):
                    bx.append(lon)
                    by.append(float(np.mean(z_o[m_hit])))
            axC.scatter(bx, by, color=col, edgecolor="#ffffff", lw=0.8, s=55, zorder=7, label=f"TAO Buoys {target_lbl}")

    axC.set_xlim(120, 280)
    axC.set_ylim(240, 0)
    xticks_c = [120, 140, 160, 180, 200, 220, 240, 260, 280]
    axC.set_xticks(xticks_c)
    axC.set_xticklabels([fmt_lon(x) for x in xticks_c], color="#cbd5e1", fontsize=8.5)
    axC.set_ylabel("20°C Isotherm Depth (m)", color="#e2e8f0", fontsize=9.5)
    axC.set_title("(C) Equatorial Cross-Section: 1997 El Niño & 1998 La Niña vs TAO Buoys", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axC.tick_params(colors="#cbd5e1", labelsize=8.5)
    axC.legend(loc="lower right", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    for sp in axC.spines.values(): sp.set_color("#334155")

    # --- Panel D: East vs West WWV Sub-Basin Comparison (1980-2023) ---
    axD = fig.add_subplot(gs[1, 1])
    axD.set_facecolor("#0b1324")
    # Show East Pacific Z20 anomaly (155W-80W) and West Pacific Z20 anomaly (120E-155W) stacked/offset
    z_oe = (obs_east - np.mean(obs_east)) / np.std(obs_east) + 2.6
    z_me = (mod_east - np.mean(mod_east)) / np.std(mod_east) + 2.6
    z_ow = (obs_west - np.mean(obs_west)) / np.std(obs_west) - 2.4
    z_mw = (mod_west - np.mean(mod_west)) / np.std(mod_west) - 2.4

    axD.axhline(2.6, color="#475569", lw=0.6, ls=":")
    axD.axhline(-2.4, color="#475569", lw=0.6, ls=":")
    axD.plot(yr_common, z_oe, color="#38bdf8", lw=1.2, alpha=0.85, label="NOAA/PMEL TAO WWV")
    axD.plot(yr_common, z_me, color="#fb923c", lw=1.4, alpha=0.92, label="2D Standing-Wave LTE")
    axD.plot(yr_common, z_ow, color="#38bdf8", lw=1.2, alpha=0.85)
    axD.plot(yr_common, z_mw, color="#fb923c", lw=1.4, alpha=0.92)

    r_e = wwv_stats["WWV_East (155W - 80W)"]["r_lag0"]
    r_w0 = wwv_stats["WWV_West (120E - 155W)"]["r_lag0"]
    r_wb = wwv_stats["WWV_West (120E - 155W)"]["r_best"]
    lag_w = wwv_stats["WWV_West (120E - 155W)"]["obs_leads_months"]

    axD.text(1980.8, 5.1, f"EAST PACIFIC (155°W–80°W):  r = +{r_e:.3f}", color="#facc15", fontsize=8.6, fontweight="bold")
    axD.text(1980.8, 0.05, f"WEST PACIFIC (120°E–155°W):  r(lag=0) = {r_w0:+.3f}  |  best r = {r_wb:+.3f} (TAO leads {lag_w:+d} mo)", color="#94a3b8", fontsize=8.3, fontweight="bold")
    axD.set_xlim(1980, 2023)
    axD.set_ylim(-5.6, 5.9)
    axD.set_yticks([-2.4, 2.6])
    axD.set_yticklabels(["West\n(σ)", "East\n(σ)"], color="#cbd5e1", fontsize=8.8)
    axD.set_title("(D) East vs. West Basin Warm Water Volume (1980–2023)", color="#f8fafc", fontsize=10.8, fontweight="bold", pad=6)
    axD.tick_params(colors="#cbd5e1", labelsize=8.5)
    axD.legend(loc="lower right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axD.spines.values(): sp.set_color("#334155")

    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved validation plot: {OUT_PNG}")

    results = {
        "wwv_validation_1980_2023": wwv_stats,
        "tao_moorings_0N": mooring_stats,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved validation JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
