#!/usr/bin/env python3
"""
2D Equatorial Thermocline Sloshing Animation (ENSO)
===================================================
Reconstructs the 2D equatorial Pacific thermocline cross-section h(x, t)
(longitude 120°E to 80°W, depth 0 to 280 m, trapped to the equator) from
the LTE Indo-Pacific family model (NINO4, NINO3.4, NINO3, NINO1+2):

  Time domain:
      Shared lunar/tidal forcing manifold F(t) and 27 clustered winding
      wavenumbers {k_m} from PAC5_IODE_1880_polish (Legs 1-4).

  Spatial domain (standing-wave separable ansatz):
      Assume spatial longitudinal wavenumber kappa_m = gamma * k_m
      (proportional to the LTE winding wavenumber k_m):

          eta(xi, t) = sum_m X_m(xi) * T_m(t)
          X_m(xi)    = a_m cos(gamma * k_m * xi + alpha_m)
          T_m(t)     = sin(2*pi * k_m * F(t) + phi_m)

      fitted via rank-1 separable SVD to the 4 NINO box-averages.

Timing: 1 second of animation = 1 year (24 fps, 1950-2023 = 73.0 seconds).
"""

import json
import os
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_enso_anim")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch
import numpy as np
from scipy.interpolate import CubicSpline

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = "/home/paul/gemini/gem-lte-core"
MODEL_DIR = os.path.join(
    REPO_ROOT,
    "experiments/Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/PAC5_IODE_1880_polish",
)
OUT_DIR = os.path.join(REPO_ROOT, "experiments/Dec2026/enso_thermocline_anim")
os.makedirs(OUT_DIR, exist_ok=True)

MP4_PATH = os.path.join(OUT_DIR, "enso_thermocline_sloshing.mp4")
KEYFRAMES_PATH = os.path.join(OUT_DIR, "enso_thermocline_keyframes.png")
SUMMARY_PATH = os.path.join(OUT_DIR, "thermocline_model_summary.json")

LON_W = 120.0   # 120°E (Maritime Continent / Western Pacific Warm Pool)
LON_E = 280.0   # 80°W  (South American Coast)
DEPTH_MAX = 280.0  # meters

NINO_BOXES = [
    ("NINO4",   160.0, 210.0, "#38bdf8"),  # 160E - 150W
    ("NINO3.4", 190.0, 240.0, "#facc15"),  # 170W - 120W
    ("NINO3",   210.0, 270.0, "#fb923c"),  # 150W - 90W
    ("NINO1+2", 270.0, 280.0, "#f87171"),  # 90W  - 80W
]

GAMMA = 1.50           # rad per basin length (kappa_m = GAMMA * k_m)
ALPHA_H = 30.0         # meters of 20°C isotherm displacement per °C anomaly
YEAR_START = 1950.0
YEAR_END = 2023.0
FPS = 24               # 24 frames = 1 year = 1.000 second


# ---------------------------------------------------------------------------
# 1. Load Indo-Pacific LTE Model & Build Separable Standing-Wave Field
# ---------------------------------------------------------------------------
def box_avg_basis(kappa, xi1, xi2):
    if abs(kappa) < 1e-8:
        return 1.0, 0.0
    c_avg = (np.sin(kappa * xi2) - np.sin(kappa * xi1)) / (kappa * (xi2 - xi1))
    s_avg = (-np.cos(kappa * xi2) + np.cos(kappa * xi1)) / (kappa * (xi2 - xi1))
    return c_avg, s_avg


def mean_thermocline_depth(xi):
    """Climatological equatorial Pacific 20°C isotherm depth (m):
    ~185 m in the Western Pacific Warm Pool (120°E) sloping smoothly
    upward to ~45 m at the South American coast (80°W)."""
    return 185.0 - 140.0 * (xi ** 1.15)


def build_separable_model():
    legs = []
    all_k = []
    for leg in range(1, 5):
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

    N = min(len(arr) for arr, _ in legs)
    yr = legs[0][0][:N, 0]
    F = np.mean([arr[:N, 3] for arr, _ in legs], axis=0)
    Y_mod = np.column_stack([arr[:N, 1] for arr, _ in legs])
    Y_obs = np.column_stack([arr[:N, 2] for arr, _ in legs])

    # Cluster shared winding wavenumbers k across the 4 equatorial legs
    all_k.sort()
    k_groups = []
    for k in all_k:
        if not k_groups or abs(k - k_groups[-1][-1]) > 0.02:
            k_groups.append([k])
        else:
            k_groups[-1].append(k)
    k_list = np.array([np.mean(g) for g in k_groups])

    # Temporal winding basis Phi(t)
    Phi = np.column_stack(
        [fn(2.0 * np.pi * k * F) for k in k_list for fn in (np.cos, np.sin)]
    )
    Y_mod_c = Y_mod - Y_mod.mean(axis=0)
    W_full, *_ = np.linalg.lstsq(Phi, Y_mod_c, rcond=None)

    # Spatial grid (120°E to 280°E, 1° spacing)
    lon_grid = np.linspace(LON_W, LON_E, 161)
    xi_grid = (lon_grid - LON_W) / (LON_E - LON_W)

    box_xi = [
        ((l1 - LON_W) / (LON_E - LON_W), (l2 - LON_W) / (LON_E - LON_W))
        for _, l1, l2, _ in NINO_BOXES
    ]

    # Strict rank-1 separable standing-wave fit per mode m:
    #   eta(xi, t) = sum_m X_m(xi) * T_m(t), with kappa_m = GAMMA * k_m
    eta_monthly = np.zeros((N, len(xi_grid)))
    Y_rec = np.zeros((N, 4))
    modes_info = []

    for m, k in enumerate(k_list):
        W_m = W_full[2 * m : 2 * m + 2, :].T  # (4, 2)
        B_m = np.array([box_avg_basis(GAMMA * k, x1, x2) for x1, x2 in box_xi])
        U_ls = np.linalg.solve(B_m.T @ B_m + 1e-2 * np.eye(2), B_m.T @ W_m)
        W_proj = B_m @ U_ls
        u, s, vt = np.linalg.svd(W_proj, full_matrices=False)
        u_sp = np.linalg.solve(
            B_m.T @ B_m + 1e-2 * np.eye(2), B_m.T @ (s[0] * u[:, 0])
        )
        X_m = u_sp[0] * np.cos(GAMMA * k * xi_grid) + u_sp[1] * np.sin(
            GAMMA * k * xi_grid
        )
        T_m = Phi[:, 2 * m : 2 * m + 2] @ vt[0, :]
        eta_monthly += np.outer(T_m, X_m)
        Y_rec += np.outer(T_m, B_m @ u_sp)

        amp_x = float(np.hypot(u_sp[0], u_sp[1]))
        modes_info.append(
            {
                "k_winding": round(float(k), 4),
                "kappa_spatial_rad": round(float(GAMMA * k), 4),
                "spatial_amp": round(amp_x, 4),
            }
        )

    m50 = (yr >= YEAR_START) & (yr <= YEAR_END)
    corr_mod = {
        NINO_BOXES[b][0]: round(
            float(np.corrcoef(Y_rec[m50, b], Y_mod[m50, b])[0, 1]), 4
        )
        for b in range(4)
    }
    corr_obs = {
        NINO_BOXES[b][0]: round(
            float(np.corrcoef(Y_rec[m50, b], Y_obs[m50, b])[0, 1]), 4
        )
        for b in range(4)
    }

    summary = {
        "model_source": MODEL_DIR,
        "gamma_rad_per_basin": GAMMA,
        "alpha_h_m_per_C": ALPHA_H,
        "n_winding_modes": len(k_list),
        "span_years": [YEAR_START, YEAR_END],
        "fps": FPS,
        "duration_seconds": YEAR_END - YEAR_START,
        "corr_vs_lte_model_1950_2023": corr_mod,
        "corr_vs_obs_1950_2023": corr_obs,
        "top_modes_by_spatial_amp": sorted(
            modes_info, key=lambda d: d["spatial_amp"], reverse=True
        )[:10],
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("Separable Standing-Wave Model Built:")
    print(f"  gamma = {GAMMA:.2f} rad/basin, modes = {len(k_list)}")
    print(f"  r vs LTE model (1950-2023): {corr_mod}")
    print(f"  r vs Obs       (1950-2023): {corr_obs}")

    return yr, lon_grid, xi_grid, eta_monthly, Y_rec, Y_mod, Y_obs


# ---------------------------------------------------------------------------
# 2. Rendering Helper (Single Frame)
# ---------------------------------------------------------------------------
def format_lon(lon):
    if lon < 180:
        return f"{int(lon)}°E"
    elif lon == 180:
        return "180°"
    else:
        return f"{int(360 - lon)}°W"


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
    """
    Build an (Nz, Nx, 3) RGB image of the 2D equatorial ocean cross-section:
      - Above thermocline h(x,t): warm upper mixed layer (22-30°C) colored
        from cool cyan-teal (negative anomaly / upwelling) through warm
        amber to glowing red-orange (El Niño warm pile-up).
      - Sharp transition band (±14 m around h(x,t)): 20°C thermocline gradient.
      - Below thermocline h(x,t): deep cold abyssal ocean (dark midnight blue).
    """
    Z = z_grid[:, None]            # (Nz, 1)
    H = h_prof[None, :]            # (1, Nx)
    E = eta_prof[None, :]          # (1, Nx)

    # Smooth transition across thermocline (0 = deep cold, 1 = warm upper layer)
    # Sharp ~11 m half-width thermocline
    warm_frac = 0.5 * (1.0 - np.tanh((Z - H) / 11.0))

    # Effective temperature proxy (10°C deep to ~29.5°C warm pool surface)
    # West is climatologically warmer (~29.5°C) than east (~23.5°C), plus anomaly
    xi = (lon_grid - LON_W) / (LON_E - LON_W)
    T_surf_clim = 29.5 - 6.0 * (xi ** 1.1)
    T_upper = np.clip(T_surf_clim[None, :] + 1.55 * E - 0.025 * Z, 18.0, 32.5)
    T_deep = 13.0 - 0.025 * np.maximum(Z - H, 0.0)
    T_field = warm_frac * T_upper + (1.0 - warm_frac) * T_deep

    # Custom scientific ocean thermal colormap (deep navy -> teal -> gold -> crimson)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "eq_thermocline",
        [
            (0.00, "#040b18"),  # 10°C abyssal
            (0.22, "#0a1f3d"),  # 14°C sub-thermocline
            (0.42, "#0e4d6e"),  # 18°C lower thermocline
            (0.52, "#14b8a6"),  # 20.5°C 20°C isotherm transition
            (0.65, "#eab308"),  # 24°C cool-tongue warm layer
            (0.80, "#f97316"),  # 27.5°C warm pool
            (1.00, "#dc2626"),  # 31.5°C El Niño peak warm water
        ],
    )
    norm_T = np.clip((T_field - 10.0) / 21.5, 0.0, 1.0)
    rgb = cmap(norm_T)[..., :3]
    return rgb


def create_figure_layout(yr_anim, lon_grid, h_clim, Y_anim, Y_obs_interp):
    """Initialize a reusable Matplotlib figure for fast frame-by-frame blitting/rendering."""
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#060b14")
    gs = fig.add_gridspec(
        2, 1, height_ratios=[2.35, 1.0], hspace=0.22,
        left=0.065, right=0.975, top=0.905, bottom=0.08
    )
    ax_oc = fig.add_subplot(gs[0])
    ax_ts = fig.add_subplot(gs[1])

    # ---- Top Panel: 2D Equatorial Cross-Section ----
    ax_oc.set_facecolor("#040b18")
    ax_oc.set_xlim(LON_W, LON_E)
    ax_oc.set_ylim(DEPTH_MAX, -24.0)  # Depth increases downward; -24..0 is atmosphere/header
    ax_oc.set_ylabel("Depth (m)", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax_oc.set_yticks([0, 50, 100, 150, 200, 250])
    ax_oc.tick_params(colors="#cbd5e1", labelsize=9.5)
    xticks = [120, 140, 160, 180, 200, 220, 240, 260, 280]
    ax_oc.set_xticks(xticks)
    ax_oc.set_xticklabels([format_lon(x) for x in xticks], color="#cbd5e1", fontsize=9.5)
    for spine in ax_oc.spines.values():
        spine.set_color("#334155")

    # Sky strip above sea surface (z < 0)
    ax_oc.axhspan(-24.0, 0.0, facecolor="#0b1324", zorder=1)
    ax_oc.axhline(0.0, color="#64748b", lw=1.0, zorder=5)

    # Subtle bathymetric/continental shelves at 120°E (Maritime Continent) & 80°W (South America)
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
    ax_oc.text(125.5, -12, "Western Pacific\nWarm Pool", color="#94a3b8", fontsize=8.2,
               va="center", ha="left", zorder=9)
    ax_oc.text(275.5, -12, "South America\n(Peru Coast)", color="#94a3b8", fontsize=8.2,
               va="center", ha="right", zorder=9)

    # NINO longitude region bands in the header strip
    y_levels = [-17.5, -6.5, -17.5, -6.5]
    for idx, (name, l1, l2, col) in enumerate(NINO_BOXES):
        ax_oc.plot([l1, l2], [y_levels[idx], y_levels[idx]], color=col, lw=2.5, alpha=0.9, zorder=9)
        ax_oc.plot([l1, l1], [y_levels[idx] - 2.2, y_levels[idx] + 2.2], color=col, lw=1.2, zorder=9)
        ax_oc.plot([l2, l2], [y_levels[idx] - 2.2, y_levels[idx] + 2.2], color=col, lw=1.2, zorder=9)
        ax_oc.text(
            0.5 * (l1 + l2), y_levels[idx] - 3.0 if idx % 2 == 0 else y_levels[idx] + 4.2,
            name, color=col, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=10
        )
        # Faint vertical region dividers
        ax_oc.axvline(l1, color=col, lw=0.5, ls=":", alpha=0.22, zorder=4)

    # Subtle depth grid
    for dline in [50, 100, 150, 200, 250]:
        ax_oc.axhline(dline, color="#94a3b8", lw=0.4, ls="--", alpha=0.18, zorder=4)

    # Dynamic ocean RGB image placeholder
    z_grid = np.linspace(0.0, DEPTH_MAX, 140)
    init_rgb = np.zeros((len(z_grid), len(lon_grid), 3))
    im_ocean = ax_oc.imshow(
        init_rgb,
        extent=[LON_W, LON_E, DEPTH_MAX, 0.0],
        aspect="auto",
        interpolation="bilinear",
        zorder=2,
    )

    # Climatological mean 20°C isotherm (dashed)
    ax_oc.plot(
        lon_grid, h_clim, color="#e2e8f0", lw=1.4, ls="--", alpha=0.65,
        label="Climatological 20°C Isotherm", zorder=6
    )

    # Active animated thermocline line (thick white + warm gold glow)
    (line_thermo_glow,) = ax_oc.plot(
        lon_grid, h_clim, color="#fef08a", lw=5.5, alpha=0.28, zorder=6
    )
    (line_thermo,) = ax_oc.plot(
        lon_grid, h_clim, color="#ffffff", lw=2.4, label="Instantaneous Thermocline h(x, t)", zorder=7
    )

    # Subtle sea-surface height anomaly exaggeration (x80) at z=0
    (line_ssh,) = ax_oc.plot(lon_grid, np.zeros_like(lon_grid), color="#7dd3fc", lw=1.5, alpha=0.85, zorder=7)

    # Subtle ocean depth label & prominent Decimal-Year Inset Box (lower-left of ocean cross-section)
    ax_oc.text(127.5, 212, "Deep Cold Abyssal Water (< 14°C)", color="#64748b", fontsize=8.4,
               style="italic", zorder=6)
    inset_year = ax_oc.text(
        127.5, 250.0,
        "Year: 1950.00",
        color="#f8fafc", fontsize=17.5, fontweight="bold", family="monospace",
        va="center", ha="left", zorder=10,
        bbox=dict(
            boxstyle="round,pad=0.42,rounding_size=0.25",
            facecolor="#060b14", edgecolor="#38bdf8", lw=1.6, alpha=0.92
        ),
    )
    ax_oc.legend(
        loc="lower right", frameon=True, facecolor="#0b1324", edgecolor="#334155",
        labelcolor="#e2e8f0", fontsize=8.5
    )

    # Dynamic sloshing flow arrow annotation (updated per frame)
    arrow_text = ax_oc.annotate(
        "", xy=(215, 55), xytext=(185, 55),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", color="#ffffff", lw=2.2, alpha=0.0),
        zorder=9,
    )

    # Title & HUD Clock (Top Banner)
    fig.text(
        0.065, 0.955,
        "Equatorial Pacific Thermocline Sloshing (ENSO) — 2D Separable Standing-Wave LTE Model",
        color="#f8fafc", fontsize=13.5, fontweight="bold", va="center"
    )
    fig.text(
        0.065, 0.927,
        f"Indo-Pacific Family (NINO4, NINO3.4, NINO3, NINO1+2)  |  Spatial Wavenumber κ_m = γ k_m (γ = {GAMMA:.2f} rad/basin, 27 windings)  |  1 sec = 1 yr",
        color="#94a3b8", fontsize=9.0, va="center"
    )

    hud_year = fig.text(
        0.975, 0.955, "1950-01", color="#f8fafc", fontsize=16.5, fontweight="bold",
        ha="right", va="center", family="monospace"
    )
    hud_state = fig.text(
        0.975, 0.927, "NEUTRAL  |  NINO3.4 = +0.00°C", color="#cbd5e1", fontsize=10.0,
        fontweight="bold", ha="right", va="center", family="monospace"
    )

    # ---- Bottom Panel: Synchronized Time Series (1950 - 2023) ----
    ax_ts.set_facecolor("#0b1324")
    ax_ts.set_xlim(YEAR_START, YEAR_END)
    ax_ts.set_ylim(-2.6, 2.8)
    ax_ts.set_ylabel("Anomaly (°C)", color="#e2e8f0", fontsize=10, fontweight="bold")
    ax_ts.set_xlabel("Year  (1 second of animation = 1 year)", color="#cbd5e1", fontsize=9.5)
    ax_ts.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax_ts.spines.values():
        spine.set_color("#334155")

    ax_ts.axhline(0.0, color="#475569", lw=0.8)
    ax_ts.axhline(0.5, color="#f97316", lw=0.7, ls="--", alpha=0.45)
    ax_ts.axhline(-0.5, color="#38bdf8", lw=0.7, ls="--", alpha=0.45)
    ax_ts.fill_between(yr_anim, 0.5, 2.8, color="#dc2626", alpha=0.05)
    ax_ts.fill_between(yr_anim, -2.6, -0.5, color="#2563eb", alpha=0.05)

    # Observed NINO3.4 faint reference
    ax_ts.plot(yr_anim, Y_obs_interp, color="#94a3b8", lw=0.85, alpha=0.35, label="Obs NINO3.4")

    # 4 Reconstructed NINO legs
    for b, (name, _, _, col) in enumerate(NINO_BOXES):
        lw = 1.6 if name == "NINO3.4" else 1.0
        alpha = 0.95 if name == "NINO3.4" else 0.65
        ax_ts.plot(yr_anim, Y_anim[:, b], color=col, lw=lw, alpha=alpha, label=name)

    ax_ts.legend(
        loc="upper left", ncol=5, frameon=True, facecolor="#060b14",
        edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0, columnspacing=1.1
    )

    # Playhead cursor & active marker
    playhead = ax_ts.axvline(YEAR_START, color="#ffffff", lw=1.6, alpha=0.9, zorder=8)
    (play_dot,) = ax_ts.plot([YEAR_START], [0.0], "o", color="#facc15", ms=6.5, mec="#ffffff", mew=1.2, zorder=9)

    handles = {
        "fig": fig,
        "ax_oc": ax_oc,
        "ax_ts": ax_ts,
        "z_grid": z_grid,
        "im_ocean": im_ocean,
        "line_thermo_glow": line_thermo_glow,
        "line_thermo": line_thermo,
        "line_ssh": line_ssh,
        "arrow_text": arrow_text,
        "hud_year": hud_year,
        "hud_state": hud_state,
        "inset_year": inset_year,
        "playhead": playhead,
        "play_dot": play_dot,
    }
    return handles


def update_frame(handles, t_yr, lon_grid, h_clim, eta_prof, dh_dt_tilt, nino34_val):
    h_prof = np.clip(h_clim + ALPHA_H * eta_prof, 14.0, 260.0)
    rgb = build_ocean_temperature_rgb(lon_grid, handles["z_grid"], h_prof, eta_prof)
    handles["im_ocean"].set_data(rgb)
    handles["line_thermo_glow"].set_ydata(h_prof)
    handles["line_thermo"].set_ydata(h_prof)
    # Subtle sea-surface height bump (exaggerated into -6..+6 m visual band at surface)
    handles["line_ssh"].set_ydata(-2.2 * np.clip(eta_prof, -2.5, 2.5))

    # Update sloshing arrow (eastward if eastern thermocline is deepening, westward if shoaling)
    strength = np.clip(abs(dh_dt_tilt) / 2.2, 0.0, 1.0)
    arr = handles["arrow_text"]
    if strength > 0.18:
        span = 12.0 + 18.0 * strength
        cx = 200.0
        if dh_dt_tilt > 0:
            arr.xy = (cx + span, 58.0)
            arr.set_position((cx - span, 58.0))
            arr.arrow_patch.set_color("#fed7aa")
        else:
            arr.xy = (cx - span, 58.0)
            arr.set_position((cx + span, 58.0))
            arr.arrow_patch.set_color("#bae6fd")
        arr.arrow_patch.set_alpha(0.35 + 0.55 * strength)
    else:
        arr.arrow_patch.set_alpha(0.0)

    # Update HUD clock, decimal-year inset & ENSO badge
    yr_int = int(np.floor(t_yr))
    mon_int = int(np.floor((t_yr - yr_int) * 12.0)) + 1
    mon_int = min(max(mon_int, 1), 12)
    label, col = enso_label_and_color(nino34_val)
    handles["hud_year"].set_text(f"{yr_int:04d}-{mon_int:02d}")
    handles["hud_state"].set_text(f"{label}  |  NINO3.4 = {nino34_val:+.2f}°C")
    handles["hud_state"].set_color(col)
    handles["inset_year"].set_text(f"Year: {t_yr:7.2f}")
    handles["inset_year"].get_bbox_patch().set_edgecolor(col)

    # Update playhead
    handles["playhead"].set_xdata([t_yr, t_yr])
    handles["play_dot"].set_data([t_yr], [nino34_val])
    handles["play_dot"].set_color(col)


# ---------------------------------------------------------------------------
# 3. Render Static 4-Panel Keyframes + Full MP4 Animation
# ---------------------------------------------------------------------------
def render_keyframes(yr_anim, lon_grid, h_clim, eta_anim, Y_anim):
    """Render a 2x2 static keyframe verification figure of iconic ENSO events."""
    events = [
        (1982.92, "1982–83 Super El Niño Peak (Dec 1982)"),
        (1988.92, "1988–89 Strong La Niña (Dec 1988)"),
        (1997.92, "1997–98 Super El Niño Peak (Dec 1997)"),
        (2010.92, "2010–11 Strong La Niña (Dec 2010)"),
    ]
    z_grid = np.linspace(0.0, DEPTH_MAX, 140)
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.8), dpi=130, facecolor="#060b14")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.855, bottom=0.08, hspace=0.32, wspace=0.14)

    fig.suptitle(
        "Equatorial Pacific Thermocline Sloshing Keyframes — Separable Standing-Wave LTE Model",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.915,
        f"2D Equatorial Cross-Section (120°E–80°W, 0–280 m) | κ_m = γ k_m (γ = {GAMMA:.2f} rad/basin) | Dashed = Climatological 20°C Isotherm",
        color="#94a3b8", fontsize=9.5, ha="center"
    )

    for ax, (t_target, title) in zip(axes.flat, events):
        idx = int(np.argmin(np.abs(yr_anim - t_target)))
        eta_prof = eta_anim[idx]
        n34 = Y_anim[idx, 1]
        h_prof = np.clip(h_clim + ALPHA_H * eta_prof, 14.0, 260.0)
        rgb = build_ocean_temperature_rgb(lon_grid, z_grid, h_prof, eta_prof)

        ax.set_facecolor("#040b18")
        ax.imshow(rgb, extent=[LON_W, LON_E, DEPTH_MAX, 0.0], aspect="auto", interpolation="bilinear")
        ax.plot(lon_grid, h_clim, color="#e2e8f0", lw=1.3, ls="--", alpha=0.7)
        ax.plot(lon_grid, h_prof, color="#ffffff", lw=2.3)
        ax.set_xlim(LON_W, LON_E)
        ax.set_ylim(DEPTH_MAX, 0.0)
        lbl, col = enso_label_and_color(n34)
        ax.set_title(f"{title}  |  NINO3.4 = {n34:+.2f}°C", color=col, fontsize=10.5, fontweight="bold", pad=6)
        xticks = [120, 150, 180, 210, 240, 270]
        ax.set_xticks(xticks)
        ax.set_xticklabels([format_lon(x) for x in xticks], color="#cbd5e1", fontsize=8.5)
        ax.set_yticks([0, 50, 100, 150, 200, 250])
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.set_ylabel("Depth (m)", color="#cbd5e1", fontsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    fig.savefig(KEYFRAMES_PATH, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved keyframes figure: {KEYFRAMES_PATH}")


def render_mp4(yr_anim, lon_grid, h_clim, eta_anim, Y_anim, Y_obs_interp):
    n_frames = len(yr_anim)
    # Zonal tilt rate of change (East minus West) for dynamic sloshing arrow
    east_idx = lon_grid >= 210.0
    west_idx = lon_grid <= 160.0
    tilt_series = eta_anim[:, east_idx].mean(axis=1) - eta_anim[:, west_idx].mean(axis=1)
    dt = yr_anim[1] - yr_anim[0]
    dh_dt_tilt = np.gradient(tilt_series, dt)

    handles = create_figure_layout(yr_anim, lon_grid, h_clim, Y_anim, Y_obs_interp)
    fig = handles["fig"]
    canvas = fig.canvas
    width, height = canvas.get_width_height()

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        "-movflags", "+faststart",
        MP4_PATH,
    ]
    print(f"Streaming {n_frames} frames ({n_frames / FPS:.2f} s @ {FPS} fps, {width}x{height}) to ffmpeg...")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    sample_idx = int(np.argmin(np.abs(yr_anim - 1997.92)))
    sample_png = os.path.join(OUT_DIR, "sample_frame_1997_92.png")

    for i in range(n_frames):
        update_frame(
            handles,
            yr_anim[i],
            lon_grid,
            h_clim,
            eta_anim[i],
            dh_dt_tilt[i],
            Y_anim[i, 1],
        )
        canvas.draw()
        if i == sample_idx:
            fig.savefig(sample_png, dpi=100, facecolor=fig.get_facecolor())
        buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if (i + 1) % (FPS * 10) == 0 or i == n_frames - 1:
            elapsed = time.time() - t0
            print(f"  Frame {i+1:4d}/{n_frames} (Year {yr_anim[i]:.2f})  [{elapsed:.1f}s elapsed]", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    plt.close(fig)

    if ret != 0:
        print("ffmpeg error:\n", stderr_out, file=sys.stderr)
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")
    size_mb = os.path.getsize(MP4_PATH) / (1024 * 1024)
    print(f"Saved MP4: {MP4_PATH} ({size_mb:.2f} MB in {time.time() - t0:.1f}s)")


def main():
    yr, lon_grid, xi_grid, eta_monthly, Y_rec, Y_mod, Y_obs = build_separable_model()
    h_clim = mean_thermocline_depth(xi_grid)

    # Smooth cubic interpolation to exact 24 frames/year (1 sec = 1 yr)
    n_years = int(round(YEAR_END - YEAR_START))
    n_frames = n_years * FPS
    yr_anim = YEAR_START + np.arange(n_frames) / float(FPS)

    cs_eta = CubicSpline(yr, eta_monthly, axis=0)
    cs_Y = CubicSpline(yr, Y_rec, axis=0)
    cs_obs34 = CubicSpline(yr, Y_obs[:, 1] - Y_obs[:, 1].mean(), axis=0)

    eta_anim = cs_eta(yr_anim)
    Y_anim = cs_Y(yr_anim)
    Y_obs_interp = cs_obs34(yr_anim)

    render_keyframes(yr_anim, lon_grid, h_clim, eta_anim, Y_anim)
    render_mp4(yr_anim, lon_grid, h_clim, eta_anim, Y_anim, Y_obs_interp)


if __name__ == "__main__":
    main()
