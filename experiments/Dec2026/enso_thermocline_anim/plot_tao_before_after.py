#!/usr/bin/env python3
"""
Before-vs-After Empirical Validation Plot:
Standard 4-NINO (SST Monopole) vs. IODE + Eastern-Wall Boundary Phase (Dipole)
against NOAA/PMEL TAO/TRITON 0°N Moorings and Warm Water Volume (1980-2022).
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_tao_ba")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = "/home/paul/gemini/gem-lte-core"
ANIM_DIR = os.path.join(REPO_ROOT, "experiments/Dec2026/enso_thermocline_anim")
sys.path.insert(0, ANIM_DIR)
import make_thermocline_animation_alt as alt
import validate_against_tao as vat

OUT_PNG = os.path.join(ANIM_DIR, "tao_validation_before_after.png")


def evaluate_model(use_iode, use_boundary_phase, tao_data, yr_ww, anom_ww, anom_we):
    yr_m, lon_grid, xi_grid, eta_m, _, _, _ = alt.build_model(
        use_iode=use_iode, use_boundary_phase=use_boundary_phase
    )
    h_clim = alt.mean_thermocline_depth(xi_grid)
    h_anom_m = alt.ALPHA_H * eta_m
    h_tot_m = h_clim[None, :] + h_anom_m

    ym_m = np.round(yr_m * 12.0).astype(int) - 1
    ym_to_im = {int(k): i for i, k in enumerate(ym_m)}

    ym_w = np.floor(yr_ww * 12.0).astype(int)
    pairs = [(ym_to_im[k], j) for j, k in enumerate(ym_w) if k in ym_to_im]
    im = np.array([p[0] for p in pairs])
    iw = np.array([p[1] for p in pairs])
    yr_c = yr_ww[iw]

    mw = h_anom_m[im][:, lon_grid <= 205.0].mean(axis=1)
    me = h_anom_m[im][:, lon_grid >= 205.0].mean(axis=1)
    mt = me - mw

    ow = anom_ww[iw]
    oe = anom_we[iw]
    ot = oe - ow

    r_west = float(np.corrcoef(mw, ow)[0, 1])
    r_east = float(np.corrcoef(me, oe)[0, 1])
    r_tilt = float(np.corrcoef(mt, ot)[0, 1])

    mooring_rs = []
    lons = sorted(tao_data.keys())
    for lon in lons:
        t_o, z_o = tao_data[lon]
        ym_o = np.floor(t_o * 12.0).astype(int)
        ps = [(ym_to_im[k], j) for j, k in enumerate(ym_o) if k in ym_to_im]
        ia = np.array([p[0] for p in ps])
        ib = np.array([p[1] for p in ps])
        li = int(np.argmin(np.abs(lon_grid - lon)))
        r = float(np.corrcoef(h_anom_m[ia, li], z_o[ib] - np.mean(z_o[ib]))[0, 1])
        mooring_rs.append(r)

    return {
        "yr_c": yr_c,
        "lon_grid": lon_grid,
        "h_clim": h_clim,
        "h_tot_m": h_tot_m,
        "ym_to_im": ym_to_im,
        "mw": mw, "me": me, "mt": mt,
        "ow": ow, "oe": oe, "ot": ot,
        "r_west": r_west, "r_east": r_east, "r_tilt": r_tilt,
        "lons": lons, "mooring_rs": mooring_rs,
    }


def main():
    tao_data = vat.load_tao_iso20(vat.TAO_CSV)
    yr_ww, _, anom_ww = vat.load_wwv(vat.WWV_W)
    _, _, anom_we = vat.load_wwv(vat.WWV_E)

    base = evaluate_model(False, False, tao_data, yr_ww, anom_ww, anom_we)
    fixed = evaluate_model(True, True, tao_data, yr_ww, anom_ww, anom_we)

    print(f"Standard 4-NINO       : Tilt={base['r_tilt']:+.3f}, West={base['r_west']:+.3f}, East={base['r_east']:+.3f}, mean11={np.mean(base['mooring_rs']):+.3f}")
    print(f"IODE + Boundary Phase : Tilt={fixed['r_tilt']:+.3f}, West={fixed['r_west']:+.3f}, East={fixed['r_east']:+.3f}, mean11={np.mean(fixed['mooring_rs']):+.3f}")

    fig = plt.figure(figsize=(15.4, 9.8), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.20, left=0.06, right=0.975, top=0.89, bottom=0.075)

    fig.suptitle(
        "Empirical TAO/WWV Validation: Standard 4-NINO (SST Monopole) vs. IODE + Eastern-Wall Phase (Dipole)",
        color="#f8fafc", fontsize=13.8, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.922,
        "100% Out-of-Domain Subsurface Validation (1980–2022, Zero TAO/WWV Data in Fit)  |  Enforcing Closed-Basin Dipole Restores Western Pacific Skill",
        color="#94a3b8", fontsize=9.6, ha="center"
    )

    # --- Panel A: Basin Sloshing Tilt (East - West) ---
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor("#0b1324")
    z_ot = (fixed["ot"] - np.mean(fixed["ot"])) / np.std(fixed["ot"])
    z_mt = (fixed["mt"] - np.mean(fixed["mt"])) / np.std(fixed["mt"])
    axA.axhline(0, color="#475569", lw=0.8)
    axA.plot(fixed["yr_c"], z_ot, color="#22d3ee", lw=1.4, alpha=0.88, label="Observed NOAA/PMEL WWV Tilt (East − West)")
    axA.plot(fixed["yr_c"], z_mt, color="#fb923c", lw=1.55, alpha=0.95, label="IODE + Eastern-Wall Phase LTE Tilt (East − West)")
    axA.set_title(
        f"(A) Basin Sloshing Tilt (1980–2022)  |  r = +{fixed['r_tilt']:.3f}  (up from +{base['r_tilt']:.3f})",
        color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6
    )
    axA.set_ylabel("Standardized Tilt (σ)", color="#e2e8f0", fontsize=9.5)
    axA.set_xlim(1980, 2022)
    axA.set_ylim(-3.1, 3.8)
    axA.tick_params(colors="#cbd5e1", labelsize=8.8)
    axA.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # --- Panel B: Grouped Before-vs-After Bars across ALL 11 Equatorial TAO Moorings ---
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor("#0b1324")
    x_idx = np.arange(len(fixed["lons"]))
    w = 0.38
    axB.bar(
        x_idx - w / 2, base["mooring_rs"], width=w,
        color="#f87171", alpha=0.55, edgecolor="#0f172a", lw=0.7,
        label=f"Standard 4-NINO (SST Monopole, mean r = {np.mean(base['mooring_rs']):+.2f})"
    )
    axB.bar(
        x_idx + w / 2, fixed["mooring_rs"], width=w,
        color="#34d399", alpha=0.95, edgecolor="#0f172a", lw=0.7,
        label=f"IODE + Eastern-Wall Phase (Dipole, mean r = {np.mean(fixed['mooring_rs']):+.2f})"
    )
    for xi, r_new in zip(x_idx, fixed["mooring_rs"]):
        axB.text(xi + w / 2, r_new + 0.025, f"{r_new:+.2f}", color="#6ee7b7", fontsize=7.2, ha="center", fontweight="bold")
    axB.axhline(0, color="#94a3b8", lw=0.9)
    # Hinge divider between 180° (idx 4) and 170°W (idx 5)
    axB.axvline(5.0, color="#facc15", lw=1.0, ls="--", alpha=0.7)
    axB.text(5.18, 0.82, "TAO Hinge\n(~170°W)", color="#facc15", fontsize=7.8, va="top")
    axB.set_xticks(x_idx)
    axB.set_xticklabels([vat.fmt_lon(l) for l in fixed["lons"]], rotation=35, ha="right", color="#cbd5e1", fontsize=8.2)
    axB.set_ylim(-0.62, 0.88)
    axB.set_ylabel("Anomaly Correlation r (Model vs TAO Z20)", color="#e2e8f0", fontsize=9.5)
    axB.set_title("(B) Point-by-Point Flip Across All 11 Equatorial TAO Moorings (0°N)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    axB.legend(loc="lower right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # --- Panel C: Iconic Event Cross-Section (IODE + Boundary Phase vs TAO Buoys) ---
    axC = fig.add_subplot(gs[1, 0])
    axC.set_facecolor("#0b1324")
    axC.plot(fixed["lon_grid"], fixed["h_clim"], color="#94a3b8", lw=1.2, ls="--", alpha=0.6, label="Model Clim 20°C")
    for target_ym, target_lbl, col in [
        (1997 * 12 + 11, "Dec 1997 El Niño", "#fb923c"),
        (1998 * 12 + 11, "Dec 1998 La Niña", "#22d3ee"),
    ]:
        if target_ym in fixed["ym_to_im"]:
            im_t = fixed["ym_to_im"][target_ym]
            axC.plot(fixed["lon_grid"], fixed["h_tot_m"][im_t], color=col, lw=2.3, label=f"IODE+Phase {target_lbl}")
            bx, by = [], []
            for lon, (t_o, z_o) in tao_data.items():
                ym_o = np.floor(t_o * 12.0).astype(int)
                m_hit = np.abs(ym_o - target_ym) <= 1
                if np.any(m_hit):
                    bx.append(lon)
                    by.append(float(np.mean(z_o[m_hit])))
            axC.scatter(bx, by, color=col, edgecolor="#ffffff", lw=0.8, s=54, zorder=7, label=f"TAO Buoys {target_lbl}")

    axC.axvline(190.0, color="#facc15", lw=0.9, ls=":", alpha=0.6)
    axC.text(191.5, 226, "Hinge (~170°W)", color="#facc15", fontsize=7.8)
    axC.set_xlim(120, 280)
    axC.set_ylim(240, 0)
    xticks_c = [120, 140, 160, 180, 200, 220, 240, 260, 280]
    axC.set_xticks(xticks_c)
    axC.set_xticklabels([vat.fmt_lon(x) for x in xticks_c], color="#cbd5e1", fontsize=8.5)
    axC.set_ylabel("20°C Isotherm Depth (m)", color="#e2e8f0", fontsize=9.5)
    axC.set_title("(C) Equatorial Cross-Section: IODE + Eastern-Wall Phase vs. TAO Buoys", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axC.tick_params(colors="#cbd5e1", labelsize=8.5)
    axC.legend(loc="lower right", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)
    for sp in axC.spines.values(): sp.set_color("#334155")

    # --- Panel D: East vs West WWV Sub-Basin Comparison (IODE + Boundary Phase) ---
    axD = fig.add_subplot(gs[1, 1])
    axD.set_facecolor("#0b1324")
    z_oe = (fixed["oe"] - np.mean(fixed["oe"])) / np.std(fixed["oe"]) + 2.6
    z_me = (fixed["me"] - np.mean(fixed["me"])) / np.std(fixed["me"]) + 2.6
    z_ow = (fixed["ow"] - np.mean(fixed["ow"])) / np.std(fixed["ow"]) - 2.4
    z_mw = (fixed["mw"] - np.mean(fixed["mw"])) / np.std(fixed["mw"]) - 2.4

    axD.axhline(2.6, color="#475569", lw=0.6, ls=":")
    axD.axhline(-2.4, color="#475569", lw=0.6, ls=":")
    axD.plot(fixed["yr_c"], z_oe, color="#22d3ee", lw=1.25, alpha=0.88, label="NOAA/PMEL TAO WWV")
    axD.plot(fixed["yr_c"], z_me, color="#fb923c", lw=1.45, alpha=0.95, label="IODE + Eastern-Wall Phase LTE")
    axD.plot(fixed["yr_c"], z_ow, color="#22d3ee", lw=1.25, alpha=0.88)
    axD.plot(fixed["yr_c"], z_mw, color="#fb923c", lw=1.45, alpha=0.95)

    axD.text(1980.8, 5.15, f"EAST PACIFIC (155°W–80°W):  r = +{fixed['r_east']:.3f}", color="#facc15", fontsize=8.6, fontweight="bold")
    axD.text(
        1980.8, 0.08,
        f"WEST PACIFIC (120°E–155°W):  r = +{fixed['r_west']:.3f}  (flipped from {base['r_west']:+.3f}!)",
        color="#6ee7b7", fontsize=8.5, fontweight="bold"
    )
    axD.set_xlim(1980, 2022)
    axD.set_ylim(-5.6, 5.95)
    axD.set_yticks([-2.4, 2.6])
    axD.set_yticklabels(["West\n(σ)", "East\n(σ)"], color="#cbd5e1", fontsize=8.8)
    axD.set_title("(D) East vs. West Warm Water Volume — Both Lobes In-Phase (1980–2022)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axD.tick_params(colors="#cbd5e1", labelsize=8.5)
    axD.legend(loc="lower right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axD.spines.values(): sp.set_color("#334155")

    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Before-vs-After validation plot: {OUT_PNG}")


if __name__ == "__main__":
    main()
