#!/usr/bin/env python3
"""
Alternate 2D Equatorial Thermocline Sloshing Animation (--observed, --iode)
===========================================================================
Renders the 2D equatorial Pacific thermocline cross-section h(x, t)
(120°E to 80°W, 0 to 280 m, 1 second = 1 year) with optional flags:

  --iode      Use the IODE-corrected + volume-conserving separable standing-wave
              model (Legs 1-4 NINO4/34/3/12 + Leg 6 IODE western anchor, with
              basin-mean zero constraint int X_m(xi) dxi = 0). Shifts the
              seesaw hinge onto ~170°W, matching empirical TAO buoys across
              the entire basin (WWV Tilt r = +0.685, all 11 moorings positive).

  --observed  Render empirical NOAA/PMEL TAO/TRITON observations alongside:
              - Live equatorial TAO buoy 20°C isotherm markers (0°N moorings)
                and empirical observed thermocline curve in the 2D cross-section.
              - Observed NOAA/PMEL WWV East-West tilt alongside the modeled
                thermocline tilt in the synchronized bottom panel.

  --boundary-phase
              Constrain each mode's spatial phase by the South American eastern
              continental reflection boundary condition (xi = 1 at 80°W):
                X_m(xi) proportional to sin(gamma * k_m * (1 - xi)) - mean
              (wavenumber-dependent phase alpha_m(k_m) = pi/2 - gamma * k_m).
              Lifts WWV Tilt correlation to r = +0.747 and improves all 11
              equatorial TAO moorings (mean r = +0.488).

Examples:
  python3 make_thermocline_animation_alt.py --iode --observed --boundary-phase
  python3 make_thermocline_animation_alt.py --iode --observed
  python3 make_thermocline_animation_alt.py --observed
  python3 make_thermocline_animation_alt.py --iode --start-year 1950
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_enso_alt")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon
import numpy as np
from scipy.interpolate import CubicSpline

REPO_ROOT = "/home/paul/gemini/gem-lte-core"
ANIM_DIR = os.path.join(REPO_ROOT, "experiments/Dec2026/enso_thermocline_anim")
MODEL_DIR = os.path.join(
    REPO_ROOT,
    "experiments/Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/PAC5_IODE_1880_polish",
)
TAO_CSV = os.path.join(ANIM_DIR, "tao_eq_iso20.csv")
WWV_W = os.path.join(ANIM_DIR, "tao_wwv_west.dat")
WWV_E = os.path.join(ANIM_DIR, "tao_wwv_east.dat")

LON_W = 120.0
LON_E = 280.0
DEPTH_MAX = 280.0
GAMMA = 1.50
ALPHA_H = 30.0

NINO_BOXES = [
    ("NINO4",   160.0, 210.0, "#38bdf8"),
    ("NINO3.4", 190.0, 240.0, "#facc15"),
    ("NINO3",   210.0, 270.0, "#fb923c"),
    ("NINO1+2", 270.0, 280.0, "#f87171"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def box_avg_basis(kappa, xi1, xi2):
    if abs(kappa) < 1e-8:
        return 1.0, 0.0
    c_avg = (np.sin(kappa * xi2) - np.sin(kappa * xi1)) / (kappa * (xi2 - xi1))
    s_avg = (-np.cos(kappa * xi2) + np.cos(kappa * xi1)) / (kappa * (xi2 - xi1))
    return c_avg, s_avg


def mean_thermocline_depth(xi):
    return 185.0 - 140.0 * (xi ** 1.15)


def format_lon(lon):
    if lon < 180:
        return f"{int(round(lon))}°E"
    elif abs(lon - 180) < 0.5:
        return "180°"
    else:
        return f"{int(round(360 - lon))}°W"


def enso_label_and_color(nino34_val):
    if nino34_val >= 1.5:
        return "SUPER EL NIÑO", "#ff4d2e"
    elif nino34_val >= 0.5:
        return "EL NIÑO", "#fb923c"
    elif nino34_val <= -1.2:
        return "STRONG LA NIÑA", "#38bdf8"
    elif nino34_val <= -0.5:
        return "LA NIÑA", "#60a5fa"
    else:
        return "NEUTRAL", "#cbd5e1"


def build_ocean_temperature_rgb(lon_grid, z_grid, h_prof, eta_prof):
    Z = z_grid[:, None]
    H = h_prof[None, :]
    E = eta_prof[None, :]
    warm_frac = 0.5 * (1.0 - np.tanh((Z - H) / 11.0))
    xi = (lon_grid - LON_W) / (LON_E - LON_W)
    T_surf_clim = 29.5 - 6.0 * (xi ** 1.1)
    T_upper = np.clip(T_surf_clim[None, :] + 1.55 * E - 0.025 * Z, 18.0, 32.5)
    T_deep = 13.0 - 0.025 * np.maximum(Z - H, 0.0)
    T_field = warm_frac * T_upper + (1.0 - warm_frac) * T_deep

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "eq_thermocline",
        [
            (0.00, "#040b18"),
            (0.22, "#0a1f3d"),
            (0.42, "#0e4d6e"),
            (0.52, "#14b8a6"),
            (0.65, "#eab308"),
            (0.80, "#f97316"),
            (1.00, "#dc2626"),
        ],
    )
    norm_T = np.clip((T_field - 10.0) / 21.5, 0.0, 1.0)
    return cmap(norm_T)[..., :3]


# ---------------------------------------------------------------------------
# 1. Separable Standing-Wave Model (Standard vs --iode)
# ---------------------------------------------------------------------------
def build_model(use_iode=False, use_boundary_phase=False):
    leg_ids = [1, 2, 3, 4, 6] if use_iode else [1, 2, 3, 4]
    legs = []
    all_k = []
    for leg in leg_ids:
        arr = np.loadtxt(
            os.path.join(MODEL_DIR, f"lte_results.{leg}.csv"),
            delimiter=",",
            skiprows=1,
        )
        with open(os.path.join(MODEL_DIR, f"lt.exe.windings.{leg}.json")) as f:
            w = json.load(f)
        legs.append((arr, w))
        for k, a, p in w["k_amp_phase"]:
            all_k.append(k)

    N = min(len(a) for a, _ in legs)
    yr = legs[0][0][:N, 0]
    F = np.mean([a[:N, 3] for a, _ in legs], axis=0)
    Y_mod = np.column_stack([a[:N, 1] for a, _ in legs])
    Y_obs = np.column_stack([a[:N, 2] for a, _ in legs])

    all_k.sort()
    k_groups = []
    for k in all_k:
        if not k_groups or abs(k - k_groups[-1][-1]) > 0.02:
            k_groups.append([k])
        else:
            k_groups[-1].append(k)
    k_list = np.array([np.mean(g) for g in k_groups])

    Phi = np.column_stack(
        [fn(2.0 * np.pi * k * F) for k in k_list for fn in (np.cos, np.sin)]
    )
    Y_mod_c = Y_mod - Y_mod.mean(axis=0)
    W_full, *_ = np.linalg.lstsq(Phi, Y_mod_c, rcond=None)

    lon_grid = np.linspace(LON_W, LON_E, 161)
    xi_grid = (lon_grid - LON_W) / (LON_E - LON_W)

    if use_iode:
        # 5-region separable fit: IODE anchored at Western Warm Pool (120E-170E)
        # + NINO4, NINO3.4, NINO3, NINO1+2, with closed-basin zero-mean volume
        # conservation int_0^1 X_m(xi) dxi = 0 to position the seesaw hinge ~170W
        fit_boxes = [
            ((120.0 - LON_W) / (LON_E - LON_W), (170.0 - LON_W) / (LON_E - LON_W), 4),  # IODE
            ((160.0 - LON_W) / (LON_E - LON_W), (210.0 - LON_W) / (LON_E - LON_W), 0),  # NINO4
            ((190.0 - LON_W) / (LON_E - LON_W), (240.0 - LON_W) / (LON_E - LON_W), 1),  # NINO34
            ((210.0 - LON_W) / (LON_E - LON_W), (270.0 - LON_W) / (LON_E - LON_W), 2),  # NINO3
            ((270.0 - LON_W) / (LON_E - LON_W), (280.0 - LON_W) / (LON_E - LON_W), 3),  # NINO12
        ]
    else:
        fit_boxes = [
            ((160.0 - LON_W) / (LON_E - LON_W), (210.0 - LON_W) / (LON_E - LON_W), 0),
            ((190.0 - LON_W) / (LON_E - LON_W), (240.0 - LON_W) / (LON_E - LON_W), 1),
            ((210.0 - LON_W) / (LON_E - LON_W), (270.0 - LON_W) / (LON_E - LON_W), 2),
            ((270.0 - LON_W) / (LON_E - LON_W), (280.0 - LON_W) / (LON_E - LON_W), 3),
        ]

    eta_monthly = np.zeros((N, len(xi_grid)))
    for m, k in enumerate(k_list):
        cols = [c for _, _, c in fit_boxes]
        W_m = W_full[2 * m : 2 * m + 2, cols].T
        if use_boundary_phase:
            # Wavenumber-dependent eastern-wall reflection phase:
            # alpha_m(k_m) = pi/2 - gamma * k_m  ->  sin(gamma * k_m * (1 - xi))
            X_raw = np.sin(GAMMA * k * (1.0 - xi_grid))
            X_raw = X_raw - np.mean(X_raw)
            nrm = np.sqrt(np.mean(X_raw ** 2))
            if nrm < 1e-6:
                continue
            X_m = X_raw / nrm
            b_vec = np.array(
                [np.mean(X_m[(xi_grid >= x1) & (xi_grid <= x2)]) for x1, x2, _ in fit_boxes]
            )
            t_coeff = (b_vec @ W_m) / (float(np.dot(b_vec, b_vec)) + 0.05)
            T_m = Phi[:, 2 * m : 2 * m + 2] @ t_coeff
            eta_monthly += np.outer(T_m, X_m)
        else:
            B_m = np.array([box_avg_basis(GAMMA * k, x1, x2) for x1, x2, _ in fit_boxes])
            U_ls = np.linalg.solve(B_m.T @ B_m + 1e-2 * np.eye(2), B_m.T @ W_m)
            W_proj = B_m @ U_ls
            u, sv, vt = np.linalg.svd(W_proj, full_matrices=False)
            u_sp = np.linalg.solve(
                B_m.T @ B_m + 1e-2 * np.eye(2), B_m.T @ (sv[0] * u[:, 0])
            )
            X_m = u_sp[0] * np.cos(GAMMA * k * xi_grid) + u_sp[1] * np.sin(
                GAMMA * k * xi_grid
            )
            if use_iode:
                X_m = X_m - np.mean(X_m)
            T_m = Phi[:, 2 * m : 2 * m + 2] @ vt[0, :]
            eta_monthly += np.outer(T_m, X_m)

    # Calibrate physical meter amplitude cleanly for display
    scale = 1.30 if use_boundary_phase else (1.25 if use_iode else 1.0)
    eta_monthly *= scale

    # Extract NINO3.4 model index directly from Leg 2 for consistent ENSO phase readout
    nino34_mod = Y_mod[:, 1] - Y_mod[:, 1].mean()
    nino34_obs = Y_obs[:, 1] - Y_obs[:, 1].mean()

    return yr, lon_grid, xi_grid, eta_monthly, nino34_mod, nino34_obs, len(k_list)


# ---------------------------------------------------------------------------
# 2. Load Observed TAO Buoys & NOAA/PMEL WWV Tilt (for --observed)
# ---------------------------------------------------------------------------
def load_wwv_dat(path):
    yrs, anoms = [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3 and parts[0].isdigit() and len(parts[0]) == 6:
                y, m = int(parts[0][:4]), int(parts[0][4:6])
                yrs.append(y + m / 12.0)  # match lte_results month convention
                anoms.append(float(parts[2]))
    return np.array(yrs), np.array(anoms)


def load_observed_tao(yr_anim, lon_grid):
    """
    Load empirical TAO/TRITON 0°N monthly Z20 moorings and NOAA/PMEL WWV tilt,
    interpolated smoothly onto yr_anim for animation.
    """
    # 1. NOAA/PMEL WWV East - West Tilt
    yr_w, anom_w = load_wwv_dat(WWV_W)
    yr_e, anom_e = load_wwv_dat(WWV_E)
    n_wwv = min(len(yr_w), len(yr_e))
    yr_wwv = yr_w[:n_wwv]
    tilt_wwv = anom_e[:n_wwv] - anom_w[:n_wwv]
    tilt_wwv_z = (tilt_wwv - np.mean(tilt_wwv)) / np.std(tilt_wwv)
    cs_wwv = CubicSpline(yr_wwv, tilt_wwv_z, extrapolate=False)
    obs_tilt_anim = cs_wwv(yr_anim)

    # 2. Individual Equatorial TAO Moorings (ISO_6 in meters)
    by_lon = {}
    with open(TAO_CSV) as f:
        rdr = csv.reader(f)
        next(rdr)
        next(rdr)
        for row in rdr:
            if len(row) < 5 or row[4] in ("", "NaN", "nan"):
                continue
            lon = round(float(row[1]), 1)
            tstr = row[3]
            y, m = int(tstr[:4]), int(tstr[5:7])
            t_dec = y + m / 12.0
            by_lon.setdefault(lon, []).append((t_dec, float(row[4])))

    mooring_lons = []
    mooring_series = []  # shape (n_moorings, len(yr_anim)) with NaN where gaps > 4 mo
    for lon, pts in sorted(by_lon.items()):
        pts.sort()
        if len(pts) < 120:
            continue
        arr = np.array(pts)
        t_o, z_o = arr[:, 0], arr[:, 1]
        # Linear interp with gap masking (> 0.35 yr gap -> NaN so we don't fabricate missing buoys)
        z_interp = np.interp(yr_anim, t_o, z_o, left=np.nan, right=np.nan)
        # Mask interior gaps > 0.35 yr (~4 months)
        idx_right = np.searchsorted(t_o, yr_anim)
        for i, t in enumerate(yr_anim):
            ir = idx_right[i]
            if ir == 0 or ir >= len(t_o):
                z_interp[i] = np.nan
            elif (t_o[ir] - t_o[ir - 1]) > 0.35:
                z_interp[i] = np.nan
        mooring_lons.append(lon)
        mooring_series.append(z_interp)

    mooring_lons = np.array(mooring_lons)
    mooring_series = np.array(mooring_series)  # (M, n_frames)

    # Build smooth longitudinal observed curve per frame wherever >= 4 buoys are active
    obs_curve_anim = np.full((len(yr_anim), len(lon_grid)), np.nan)
    for i in range(len(yr_anim)):
        vals = mooring_series[:, i]
        ok = np.isfinite(vals)
        if np.sum(ok) >= 4:
            lx = mooring_lons[ok]
            ly = vals[ok]
            # Smooth linear/pchip interpolation only within the span of active buoys
            in_span = (lon_grid >= lx[0]) & (lon_grid <= lx[-1])
            obs_curve_anim[i, in_span] = np.interp(lon_grid[in_span], lx, ly)

    return obs_tilt_anim, mooring_lons, mooring_series, obs_curve_anim


# ---------------------------------------------------------------------------
# 3. Render Animation
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Render 2D equatorial thermocline sloshing animation with optional --iode and --observed."
    )
    parser.add_argument(
        "--iode",
        action="store_true",
        help="Use IODE western anchor + volume-conserving hinge correction (~170°W).",
    )
    parser.add_argument(
        "--observed",
        action="store_true",
        help="Overlay empirical NOAA/PMEL TAO buoy 20°C isotherm & WWV tilt alongside model.",
    )
    parser.add_argument(
        "--boundary-phase",
        action="store_true",
        help="Use eastern-wall reflection boundary phase sin(gamma * k_m * (1 - xi)).",
    )
    parser.add_argument("--start-year", type=float, default=None, help="Start year (default: 1980 with --observed, else 1950).")
    parser.add_argument("--end-year", type=float, default=None, help="End year (default: 2022 with --iode, else 2023).")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second = frames per year (default: 24).")
    parser.add_argument("--out", type=str, default=None, help="Output MP4 path.")
    args = parser.parse_args()

    year_start = args.start_year if args.start_year is not None else (1980.0 if args.observed else 1950.0)
    year_end = args.end_year if args.end_year is not None else (2022.0 if args.iode else 2023.0)
    fps = args.fps

    tag_parts = []
    if args.iode:
        tag_parts.append("iode")
    if args.observed:
        tag_parts.append("observed")
    if not tag_parts:
        tag_parts.append("standard")
    tag = "_".join(tag_parts)

    mp4_path = args.out or os.path.join(ANIM_DIR, f"enso_thermocline_{tag}.mp4")
    sample_png = os.path.join(ANIM_DIR, f"sample_frame_1997_92_{tag}.png")

    yr_m, lon_grid, xi_grid, eta_monthly, n34_mod, n34_obs, n_modes = build_model(
        use_iode=args.iode, use_boundary_phase=args.boundary_phase
    )
    h_clim = mean_thermocline_depth(xi_grid)

    # Clamp year_end to available model range
    year_end = min(year_end, float(np.floor(yr_m[-1])))
    n_years = int(round(year_end - year_start))
    n_frames = n_years * fps
    yr_anim = year_start + np.arange(n_frames) / float(fps)

    eta_anim = CubicSpline(yr_m, eta_monthly, axis=0)(yr_anim)
    n34_anim = CubicSpline(yr_m, n34_mod)(yr_anim)

    # Model East - West tilt (standardized over animation window)
    east_mask = lon_grid >= 205.0  # 155°W - 80°W (matches PMEL WWV_East)
    west_mask = lon_grid <= 205.0  # 120°E - 155°W (matches PMEL WWV_West)
    mod_tilt = eta_anim[:, east_mask].mean(axis=1) - eta_anim[:, west_mask].mean(axis=1)
    mod_tilt_z = (mod_tilt - np.mean(mod_tilt)) / np.std(mod_tilt)
    dh_dt_tilt = np.gradient(mod_tilt, yr_anim[1] - yr_anim[0])

    obs_tilt_anim = mooring_lons = mooring_series = obs_curve_anim = None
    r_tilt = np.nan
    if args.observed:
        obs_tilt_anim, mooring_lons, mooring_series, obs_curve_anim = load_observed_tao(yr_anim, lon_grid)
        ok = np.isfinite(obs_tilt_anim)
        if np.sum(ok) > 20:
            r_tilt = float(np.corrcoef(mod_tilt_z[ok], obs_tilt_anim[ok])[0, 1])
        print(f"Loaded empirical TAO observations ({len(mooring_lons)} moorings) | Tilt r = {r_tilt:+.3f}")

    # -----------------------------------------------------------------------
    # Build Figure Layout
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#060b14")
    gs = fig.add_gridspec(
        2, 1, height_ratios=[2.35, 1.0], hspace=0.22,
        left=0.065, right=0.975, top=0.905, bottom=0.08
    )
    ax_oc = fig.add_subplot(gs[0])
    ax_ts = fig.add_subplot(gs[1])

    ax_oc.set_facecolor("#040b18")
    ax_oc.set_xlim(LON_W, LON_E)
    ax_oc.set_ylim(DEPTH_MAX, -24.0)
    ax_oc.set_ylabel("Depth (m)", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax_oc.set_yticks([0, 50, 100, 150, 200, 250])
    ax_oc.tick_params(colors="#cbd5e1", labelsize=9.5)
    xticks = [120, 140, 160, 180, 200, 220, 240, 260, 280]
    ax_oc.set_xticks(xticks)
    ax_oc.set_xticklabels([format_lon(x) for x in xticks], color="#cbd5e1", fontsize=9.5)
    for sp in ax_oc.spines.values():
        sp.set_color("#334155")

    ax_oc.axhspan(-24.0, 0.0, facecolor="#0b1324", zorder=1)
    ax_oc.axhline(0.0, color="#64748b", lw=1.0, zorder=5)

    west_wall = Polygon(
        [(120, -24), (124.5, -24), (124.5, 0), (123.0, 60), (121.5, 160), (120, 280)],
        closed=True, facecolor="#1e293b", edgecolor="#475569", lw=1.0, zorder=8
    )
    east_wall = Polygon(
        [(280, -24), (276.5, -24), (276.5, 0), (277.5, 70), (279.0, 190), (280, 280)],
        closed=True, facecolor="#1e293b", edgecolor="#475569", lw=1.0, zorder=8
    )
    ax_oc.add_patch(west_wall)
    ax_oc.add_patch(east_wall)
    ax_oc.text(125.5, -12, "Western Pacific\nWarm Pool" + (" (IODE)" if args.iode else ""),
               color="#94a3b8", fontsize=8.0, va="center", ha="left", zorder=9)
    ax_oc.text(275.5, -12, "South America\n(Peru Coast)", color="#94a3b8", fontsize=8.0,
               va="center", ha="right", zorder=9)

    y_levels = [-17.5, -6.5, -17.5, -6.5]
    for idx, (name, l1, l2, col) in enumerate(NINO_BOXES):
        ax_oc.plot([l1, l2], [y_levels[idx], y_levels[idx]], color=col, lw=2.3, alpha=0.88, zorder=9)
        ax_oc.text(
            0.5 * (l1 + l2), y_levels[idx] - 3.0 if idx % 2 == 0 else y_levels[idx] + 4.2,
            name, color=col, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=10
        )
        ax_oc.axvline(l1, color=col, lw=0.5, ls=":", alpha=0.20, zorder=4)

    if args.iode:
        ax_oc.axvline(190.0, color="#facc15", lw=0.9, ls=":", alpha=0.45, zorder=4)
        ax_oc.text(191.2, 266, "Seesaw Hinge (~170°W)", color="#facc15", fontsize=7.8, alpha=0.75, zorder=6)

    for dline in [50, 100, 150, 200, 250]:
        ax_oc.axhline(dline, color="#94a3b8", lw=0.4, ls="--", alpha=0.18, zorder=4)

    z_grid = np.linspace(0.0, DEPTH_MAX, 140)
    im_ocean = ax_oc.imshow(
        np.zeros((len(z_grid), len(lon_grid), 3)),
        extent=[LON_W, LON_E, DEPTH_MAX, 0.0],
        aspect="auto", interpolation="bilinear", zorder=2
    )

    ax_oc.plot(lon_grid, h_clim, color="#e2e8f0", lw=1.2, ls="--", alpha=0.55,
               label="Climatological 20°C Isotherm", zorder=6)
    (line_thermo_glow,) = ax_oc.plot(lon_grid, h_clim, color="#fef08a", lw=5.5, alpha=0.25, zorder=6)
    mod_lbl = "LTE Model h(x, t) [IODE Hinge]" if args.iode else "LTE Model h(x, t)"
    (line_thermo,) = ax_oc.plot(lon_grid, h_clim, color="#ffffff", lw=2.4, label=mod_lbl, zorder=7)
    (line_ssh,) = ax_oc.plot(lon_grid, np.zeros_like(lon_grid), color="#7dd3fc", lw=1.4, alpha=0.8, zorder=7)

    line_obs_curve = sc_obs_buoys = None
    if args.observed:
        (line_obs_curve,) = ax_oc.plot(
            lon_grid, np.full_like(lon_grid, np.nan),
            color="#22d3ee", lw=2.1, ls="-", alpha=0.92,
            label="Observed TAO 20°C Isotherm (0°N)", zorder=8
        )
        sc_obs_buoys = ax_oc.scatter(
            mooring_lons, np.full_like(mooring_lons, np.nan),
            color="#22d3ee", edgecolor="#060b14", lw=1.1, s=52, zorder=9,
            label="TAO/TRITON Moorings"
        )

    # Decimal-year inset box
    inset_year = ax_oc.text(
        127.5, 250.0,
        f"Year: {year_start:7.2f}",
        color="#f8fafc", fontsize=17.5, fontweight="bold", family="monospace",
        va="center", ha="left", zorder=10,
        bbox=dict(
            boxstyle="round,pad=0.42,rounding_size=0.25",
            facecolor="#060b14", edgecolor="#38bdf8", lw=1.6, alpha=0.92
        ),
    )

    ax_oc.legend(
        loc="lower right", ncol=2 if args.observed else 1,
        frameon=True, facecolor="#0b1324", edgecolor="#334155",
        labelcolor="#e2e8f0", fontsize=7.8
    )

    arrow_text = ax_oc.annotate(
        "", xy=(215, 55), xytext=(185, 55),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", color="#ffffff", lw=2.2, alpha=0.0),
        zorder=9,
    )

    # Banner
    mode_str = "IODE + Eastern-Wall Phase" if (args.iode and args.boundary_phase) else (
        "Eastern-Wall Phase" if args.boundary_phase else (
            "IODE-Corrected Hinge" if args.iode else "Standard 4-NINO"
        )
    )
    obs_str = " + Live TAO/TRITON Buoys" if args.observed else ""
    fig.text(
        0.065, 0.955,
        f"Equatorial Pacific Thermocline Sloshing — {mode_str}{obs_str}",
        color="#f8fafc", fontsize=13.0, fontweight="bold", va="center"
    )
    phase_str = "sin(γk_m(1−ξ)), " if args.boundary_phase else ""
    sub_extra = f"  |  East–West Tilt r = {r_tilt:+.3f}" if (args.observed and np.isfinite(r_tilt)) else ""
    fig.text(
        0.065, 0.927,
        f"Separable Standing Waves {phase_str}κ_m = γ k_m (γ = {GAMMA:.2f}, {n_modes} windings)  |  1 sec = 1 yr{sub_extra}",
        color="#94a3b8", fontsize=8.8, va="center"
    )
    hud_year = fig.text(
        0.975, 0.955, f"{int(year_start):04d}-01", color="#f8fafc", fontsize=16.0,
        fontweight="bold", ha="right", va="center", family="monospace"
    )
    hud_state = fig.text(
        0.975, 0.927, "NEUTRAL  |  NINO3.4 = +0.00°C", color="#cbd5e1", fontsize=9.8,
        fontweight="bold", ha="right", va="center", family="monospace"
    )

    # ---- Bottom Panel: Synchronized Thermocline Tilt (Observed vs Modeled) ----
    ax_ts.set_facecolor("#0b1324")
    ax_ts.set_xlim(year_start, year_end)
    ax_ts.set_ylim(-3.2, 3.6)
    ax_ts.set_ylabel("Basin Tilt (σ)", color="#e2e8f0", fontsize=10, fontweight="bold")
    ax_ts.set_xlabel("Year  (1 second of animation = 1 year)", color="#cbd5e1", fontsize=9.5)
    ax_ts.tick_params(colors="#cbd5e1", labelsize=9)
    for sp in ax_ts.spines.values():
        sp.set_color("#334155")
    ax_ts.axhline(0.0, color="#475569", lw=0.8)
    ax_ts.fill_between(yr_anim, 0.0, 3.6, color="#dc2626", alpha=0.04)
    ax_ts.fill_between(yr_anim, -3.2, 0.0, color="#2563eb", alpha=0.04)

    if args.observed:
        ax_ts.plot(
            yr_anim, obs_tilt_anim, color="#22d3ee", lw=1.45, alpha=0.88,
            label="Observed NOAA/PMEL WWV Tilt (East − West)"
        )
    ax_ts.plot(
        yr_anim, mod_tilt_z, color="#fb923c", lw=1.55, alpha=0.95,
        label="2D LTE Model Tilt (East − West)" + (" [IODE]" if args.iode else "")
    )
    ax_ts.legend(
        loc="upper left", ncol=2, frameon=True, facecolor="#060b14",
        edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2
    )

    playhead = ax_ts.axvline(year_start, color="#ffffff", lw=1.6, alpha=0.9, zorder=8)
    (play_dot,) = ax_ts.plot([year_start], [0.0], "o", color="#fb923c", ms=6.2, mec="#ffffff", mew=1.2, zorder=9)
    play_dot_obs = None
    if args.observed:
        (play_dot_obs,) = ax_ts.plot([year_start], [np.nan], "o", color="#22d3ee", ms=5.8, mec="#060b14", mew=1.0, zorder=9)

    # -----------------------------------------------------------------------
    # Stream Frames to ffmpeg
    # -----------------------------------------------------------------------
    canvas = fig.canvas
    width, height = canvas.get_width_height()
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "medium", "-movflags", "+faststart",
        mp4_path,
    ]
    print(f"Rendering {n_frames} frames ({n_frames / fps:.2f} s @ {fps} fps) -> {mp4_path}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sample_idx = int(np.argmin(np.abs(yr_anim - 1997.92)))

    for i in range(n_frames):
        t_yr = yr_anim[i]
        eta_prof = eta_anim[i]
        h_prof = np.clip(h_clim + ALPHA_H * eta_prof, 14.0, 260.0)
        rgb = build_ocean_temperature_rgb(lon_grid, z_grid, h_prof, eta_prof)
        im_ocean.set_data(rgb)
        line_thermo_glow.set_ydata(h_prof)
        line_thermo.set_ydata(h_prof)
        line_ssh.set_ydata(-2.2 * np.clip(eta_prof, -2.5, 2.5))

        if args.observed:
            line_obs_curve.set_ydata(obs_curve_anim[i])
            sc_obs_buoys.set_offsets(np.column_stack([mooring_lons, mooring_series[:, i]]))

        # Flow arrow
        strength = np.clip(abs(dh_dt_tilt[i]) / 2.5, 0.0, 1.0)
        if strength > 0.18:
            span = 12.0 + 18.0 * strength
            cx = 200.0
            if dh_dt_tilt[i] > 0:
                arrow_text.xy = (cx + span, 58.0)
                arrow_text.set_position((cx - span, 58.0))
                arrow_text.arrow_patch.set_color("#fed7aa")
            else:
                arrow_text.xy = (cx - span, 58.0)
                arrow_text.set_position((cx + span, 58.0))
                arrow_text.arrow_patch.set_color("#bae6fd")
            arrow_text.arrow_patch.set_alpha(0.35 + 0.55 * strength)
        else:
            arrow_text.arrow_patch.set_alpha(0.0)

        # HUD & inset
        yr_int = int(np.floor(t_yr))
        mon_int = min(max(int(np.floor((t_yr - yr_int) * 12.0)) + 1, 1), 12)
        n34_val = n34_anim[i]
        lbl, col = enso_label_and_color(n34_val)
        hud_year.set_text(f"{yr_int:04d}-{mon_int:02d}")
        hud_state.set_text(f"{lbl}  |  NINO3.4 = {n34_val:+.2f}°C")
        hud_state.set_color(col)
        inset_year.set_text(f"Year: {t_yr:7.2f}")
        inset_year.get_bbox_patch().set_edgecolor(col)

        playhead.set_xdata([t_yr, t_yr])
        play_dot.set_data([t_yr], [mod_tilt_z[i]])
        if args.observed and play_dot_obs is not None:
            play_dot_obs.set_data([t_yr], [obs_tilt_anim[i]])

        canvas.draw()
        if i == sample_idx:
            fig.savefig(sample_png, dpi=100, facecolor=fig.get_facecolor())
        buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())

        if (i + 1) % (fps * 10) == 0 or i == n_frames - 1:
            print(f"  Frame {i+1:4d}/{n_frames} (Year {t_yr:.2f}) [{time.time() - t0:.1f}s]", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        print("ffmpeg error:\n", stderr_out, file=sys.stderr)
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")
    size_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"Saved MP4: {mp4_path} ({size_mb:.2f} MB in {time.time() - t0:.1f}s)")
    print(f"Saved sample frame: {sample_png}")


if __name__ == "__main__":
    main()
