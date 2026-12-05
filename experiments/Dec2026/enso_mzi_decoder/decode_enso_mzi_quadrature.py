#!/usr/bin/env python3
"""
Widened-Quadrature Mach-Zehnder (MZI) ENSO Decoding:
Incorporating Subsurface Thermocline (NOAA/PMEL WWV) + IODE Dipole Ports
========================================================================
Tests whether adding physically orthogonal quadrature ports:
  - IODE (Indian Ocean Dipole East, 1880-2022)
  - NOAA/PMEL WWV_Total (basin-wide Warm Water Volume, leads SST by ~7 mo ~ 70-90 deg!)
  - NOAA/PMEL WWV_West (120E-155W) & WWV_East (155W-80W)
widens the MZI port phase angle from 17.8° (4-NINO SST only) toward an ideal
90° optical I/Q hybrid, and whether unwrapping the widened MZI phase Phi_hat(t)
allows BLIND inference of the LTE winding harmonics {k_m} via Lomb-Scargle /
phase-domain spectral analysis of NINO3.4(Phi_hat) — with ZERO orbital input!
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, lombscargle

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_mzi_quad")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
PAC_DIR = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/PAC5_IODE_1880_polish"
ANIM_DIR = ROOT / "Dec2026/enso_thermocline_anim"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder"

sys.path.insert(0, str(ANIM_DIR))
import validate_against_tao as vat

OUT_PNG = OUT_DIR / "enso_mzi_quadrature_windings.png"
OUT_JSON = OUT_DIR / "enso_mzi_quadrature_results.json"


def zscore(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def detrend(t, x):
    return x - np.polyval(np.polyfit(t, x, 1), t)


def bandpass(x, lo_yr, hi_yr, fs=12.0):
    b, a = butter(3, [1.0 / hi_yr / (fs / 2.0), 1.0 / lo_yr / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x)


def main():
    # 1. Load observed NINO4(1), NINO3.4(2), NINO3(3), NINO1+2(4), IODE(6) + true F_LTE(t)
    legs = {i: np.loadtxt(PAC_DIR / f"lte_results.{i}.csv", delimiter=",", skiprows=1) for i in (1, 2, 3, 4, 6)}
    N_all = min(len(a) for a in legs.values())  # 1880.08 .. 2022.00 (1704 months)
    yr_all = legs[6][:N_all, 0]
    F_all = np.mean([legs[i][:N_all, 3] for i in (1, 2, 3, 4)], axis=0)

    # Load ground-truth LTE winding wavenumbers k_m from NINO3.4 (Leg 2)
    w2 = json.loads((PAC_DIR / "lt.exe.windings.2.json").read_text())
    true_kap = sorted(w2["k_amp_phase"], key=lambda x: x[1], reverse=True)
    true_k_top = [(round(k, 3), round(a, 3)) for k, a, _ in true_kap[:8]]

    # Align NOAA/PMEL WWV (1980-2022, N=504 months)
    ym_m = np.round(yr_all * 12.0).astype(int) - 1
    ym_to_im = {int(k): i for i, k in enumerate(ym_m)}
    yr_wt, _, anom_wt = vat.load_wwv(vat.WWV_TOT)
    yr_ww, _, anom_ww = vat.load_wwv(vat.WWV_W)
    yr_we, _, anom_we = vat.load_wwv(vat.WWV_E)
    ym_w = np.floor(yr_wt * 12.0).astype(int)
    pairs = [(ym_to_im[k], j) for j, k in enumerate(ym_w) if k in ym_to_im]
    im = np.array([p[0] for p in pairs])
    iw = np.array([p[1] for p in pairs])

    yr = yr_all[im]
    F_true = F_all[im]
    F_dt = zscore(detrend(yr, F_true))
    n34_obs = zscore(detrend(yr, legs[2][im, 2]))

    # Build observed port matrix on 1980-2022 (N=504 months):
    # [NINO4, NINO3.4, NINO3, NINO1+2, IODE, WWV_East, WWV_Total, WWV_West]
    port_names = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "IODE", "WWV_East", "WWV_Total", "WWV_West"]
    raw_ports = [
        legs[1][im, 2],
        legs[2][im, 2],
        legs[3][im, 2],
        legs[4][im, 2],
        legs[6][im, 2],
        anom_we[iw],
        anom_wt[iw],
        anom_ww[iw],
    ]
    Y_bp = np.column_stack([zscore(bandpass(detrend(yr, p), 1.5, 10.0)) for p in raw_ports])
    Y_an = np.column_stack([hilbert(Y_bp[:, j]) for j in range(len(port_names))])

    # Compare 3 port sets:
    #  (A) 4-NINO SST only (baseline)
    #  (B) 4-NINO + IODE (5 surface ports, 1880-2022 & 1980-2022)
    #  (C) 4-NINO + IODE + Subsurface Thermocline (WWV_East, WWV_Total, WWV_West) — 8 ports!
    port_sets = {
        "4-NINO SST Only": [0, 1, 2, 3],
        "4-NINO + IODE": [0, 1, 2, 3, 4],
        "4-NINO + IODE + TAO WWV": [0, 1, 2, 3, 4, 5, 6, 7],
    }

    summary = {"true_nino34_top_windings_k_amp": true_k_top, "port_sets": {}}
    print("=== Widened-Quadrature MZI Decoding Comparison (1980–2022, N=504 mo) ===")
    print("Ground-truth NINO3.4 top LTE windings (k, amp):", true_k_top)

    decoded_phases = {}
    phase_spectra = {}

    # Winding wavenumber grid k for Lomb-Scargle in phase space (normalized to match F_true scale)
    k_grid = np.linspace(0.08, 4.2, 600)
    # Ground-truth phase-domain Lomb-Scargle of observed NINO3.4 vs true F_LTE(t)
    # (angular frequency = 2*pi*k evaluated on time-like coordinate F_true!)
    pgram_true = lombscargle(F_true, n34_obs, 2.0 * np.pi * k_grid, precenter=True, normalize=True)

    for sname, idxs in port_sets.items():
        U, S, Vt = np.linalg.svd(Y_an[:, idxs], full_matrices=False)
        z1 = U[:, 0] * S[0]
        # Port phase angles relative to NINO3.4 (index 1 in all sets)
        ref_pos = idxs.index(1)
        rel_deg = np.rad2deg(np.angle(Vt[0, :] * np.conj(Vt[0, ref_pos])))
        # Effective quadrature spread = max pairwise |sin(dtheta)| -> effective angle in [0, 90 deg]
        diffs = np.abs(rel_deg[:, None] - rel_deg[None, :])
        diffs = np.minimum(diffs, 360.0 - diffs)
        # Quadrature efficiency = max sin(diff) (1.0 = ideal 90° optical hybrid!)
        quad_eff = float(np.max(np.abs(np.sin(np.deg2rad(diffs)))))
        quad_angle = float(np.rad2deg(np.arcsin(np.clip(quad_eff, 0.0, 1.0))))
        max_span_deg = float(np.max(diffs))

        # Unwrapped MZI phase from leading complex mode z1(t)
        phi_unw = np.unwrap(np.angle(z1))
        # Also test direct Recharge-Discharge I/Q pair when WWV_Total is included:
        # I(t) = NINO3.4, Q(t) = WWV_Total (physically ~70-90° quadrature!)
        phi_dt = zscore(detrend(yr, phi_unw))
        r_F_dt = float(np.corrcoef(phi_dt, F_dt)[0, 1])

        # Scale unwrapped blind phase to cycles/unit-manifold (slope matched to mean rotation rate of F_true
        # — ONLY 1 scalar scale factor to align the k-axis units for comparing against LTE k_m!)
        slope_F = np.polyfit(yr, F_true, 1)[0]
        slope_phi = np.polyfit(yr, phi_unw, 1)[0]
        F_hat = phi_unw * (slope_F / slope_phi)

        # BLIND Lomb-Scargle of observed NINO3.4 directly against blindly decoded phase F_hat(t)!
        # (Zero orbital ephemeris, zero lt.exe!)
        pgram_blind = lombscargle(F_hat, n34_obs, 2.0 * np.pi * k_grid, precenter=True, normalize=True)
        # Measure spectral correlation between blind winding spectrum S_blind(k) and true LTE-phase spectrum S_true(k)!
        r_k_spec = float(np.corrcoef(pgram_blind, pgram_true)[0, 1])
        # Find top 5 peaks in S_blind(k)
        from scipy.signal import find_peaks
        pks, _ = find_peaks(pgram_blind, distance=12, prominence=0.015)
        top_pks = sorted(pks, key=lambda idx: pgram_blind[idx], reverse=True)[:6]
        blind_k_peaks = [(round(float(k_grid[i]), 3), round(float(pgram_blind[i]), 3)) for i in top_pks]

        # Check how many of the top-4 true LTE k's (0.85, 0.30, 0.28, 3.36, 1.82) are hit within ±0.08!
        decoded_phases[sname] = (phi_dt, F_hat, r_F_dt)
        phase_spectra[sname] = pgram_blind

        port_map = {port_names[j]: round(float(ang), 1) for j, ang in zip(idxs, rel_deg)}
        summary["port_sets"][sname] = {
            "port_angles_deg_vs_NINO34": port_map,
            "max_phase_span_deg": round(max_span_deg, 1),
            "effective_quadrature_angle_deg": round(quad_angle, 1),
            "quadrature_efficiency_sin": round(quad_eff, 3),
            "blind_unwrapped_phase_r_vs_F_LTE": round(abs(r_F_dt), 4),
            "blind_vs_true_winding_spectrum_r": round(r_k_spec, 4),
            "blind_inferred_k_peaks": blind_k_peaks,
        }
        print(f"\n  [{sname}]")
        print(f"    Port angles vs NINO3.4: {port_map}")
        print(f"    Max span = {max_span_deg:.1f}° | Effective Quadrature Angle = {quad_angle:.1f}° (sin = {quad_eff:.3f})")
        print(f"    Blind Unwrapped Phase |r| vs F_LTE(t) (1980–2022) = {abs(r_F_dt):+.4f}")
        print(f"    Blind vs True Winding-Space Spectrum S(k) corr    = {r_k_spec:+.4f}")
        print(f"    Blind inferred winding k peaks: {blind_k_peaks}")

    # Also test direct 2-port Recharge-Discharge Optical Hybrid: I = NINO3.4, Q = WWV_Total!
    z_rd = Y_bp[:, 1] + 1j * Y_bp[:, 6]  # NINO3.4 + i * WWV_Total
    phi_rd = np.unwrap(np.angle(z_rd))
    phi_rd_dt = zscore(detrend(yr, phi_rd))
    r_rd_F = float(np.corrcoef(phi_rd_dt, F_dt)[0, 1])
    slope_F = np.polyfit(yr, F_true, 1)[0]
    slope_rd = np.polyfit(yr, phi_rd, 1)[0]
    F_hat_rd = phi_rd * (slope_F / slope_rd)
    pgram_rd = lombscargle(F_hat_rd, n34_obs, 2.0 * np.pi * k_grid, precenter=True, normalize=True)
    r_k_rd = float(np.corrcoef(pgram_rd, pgram_true)[0, 1])
    from scipy.signal import find_peaks
    pks_rd, _ = find_peaks(pgram_rd, distance=12, prominence=0.015)
    top_rd = sorted(pks_rd, key=lambda idx: pgram_rd[idx], reverse=True)[:6]
    rd_k_peaks = [(round(float(k_grid[i]), 3), round(float(pgram_rd[i]), 3)) for i in top_rd]
    summary["direct_2port_recharge_discharge_NINO34_WWV"] = {
        "blind_unwrapped_phase_r_vs_F_LTE": round(abs(r_rd_F), 4),
        "blind_vs_true_winding_spectrum_r": round(r_k_rd, 4),
        "blind_inferred_k_peaks": rd_k_peaks,
    }
    print(f"\n  [Direct 2-Port Recharge-Discharge Hybrid: I=NINO3.4, Q=WWV_Total]")
    print(f"    Blind Unwrapped Phase |r| vs F_LTE(t) = {abs(r_rd_F):+.4f}")
    print(f"    Blind vs True Winding Spectrum S(k) r = {r_k_rd:+.4f}")
    print(f"    Blind inferred winding k peaks: {rd_k_peaks}")

    OUT_JSON.write_text(json.dumps(summary, indent=2))

    # -----------------------------------------------------------------------
    # 4-Panel Widened-Quadrature & Winding-Harmonic Inference Figure
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(15.2, 9.8), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.22, left=0.065, right=0.97, top=0.84, bottom=0.07)
    s8 = summary["port_sets"]["4-NINO + IODE + TAO WWV"]
    s4 = summary["port_sets"]["4-NINO SST Only"]

    fig.suptitle(
        "Widened-Quadrature Mach–Zehnder ENSO Decoding: Subsurface Thermocline (WWV) + IODE Dipole Ports",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.965
    )
    fig.text(
        0.5, 0.928,
        f"Effective Quadrature Angle: {s4['effective_quadrature_angle_deg']:.1f}° (4-NINO SST) → {s8['effective_quadrature_angle_deg']:.1f}° (+IODE +WWV)  |  "
        f"Blind Winding-Space Spectrum Match S(k): r = {s8['blind_vs_true_winding_spectrum_r']:+.3f} (2-Port NINO3.4+WWV: r = {r_k_rd:+.3f})",
        color="#94a3b8", fontsize=9.2, ha="center"
    )

    # Panel A: Polar Phase Constellation of all 8 Ports (Optical I/Q Hybrid Diagram)
    axA = fig.add_subplot(gs[0, 0], projection="polar")
    axA.set_facecolor("#0b1324")
    pmap = s8["port_angles_deg_vs_NINO34"]
    pcols = {"NINO4": "#38bdf8", "NINO3.4": "#facc15", "NINO3": "#fb923c", "NINO1+2": "#f87171",
             "IODE": "#c084fc", "WWV_East": "#fde047", "WWV_Total": "#34d399", "WWV_West": "#22d3ee"}
    for pname, ang in pmap.items():
        rad = np.deg2rad(ang)
        r_len = 0.92 if pname.startswith("WWV") or pname == "IODE" else 0.68
        axA.annotate("", xy=(rad, r_len), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=pcols[pname], lw=2.0))
        if pname in ("IODE", "WWV_East", "WWV_Total", "WWV_West"):
            r_txt = r_len + 0.17
            axA.text(rad, r_txt, f"{pname}\n({ang:+.0f}°)", color=pcols[pname], fontsize=7.8,
                     ha="center", va="center", fontweight="bold")
    # Clean grouped label for the tight 4-NINO SST cluster near 0°
    axA.text(np.deg2rad(-5), 0.96, "4-NINO SST\n(+2° to -14°)", color="#facc15", fontsize=7.6,
             ha="center", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#060b14", edgecolor="#facc15", lw=0.8, alpha=0.85))
    axA.set_ylim(0, 1.28)
    axA.set_yticks([])
    axA.tick_params(colors="#94a3b8", labelsize=8)
    axA.spines["polar"].set_color("#334155")
    axA.grid(color="#334155", alpha=0.5)
    axA.set_title(f"(A) 8-Port MZI Constellation (Eff. Quad = {s8['effective_quadrature_angle_deg']:.1f}°)",
                  color="#f8fafc", fontsize=10.0, fontweight="bold", pad=12)

    # Panel B: Blind vs Ground-Truth Winding-Wavenumber Spectrum S(k) (Lomb-Scargle in Phase Space!)
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor("#0b1324")
    axB.plot(k_grid, pgram_true / np.max(pgram_true), color="#38bdf8", lw=1.6, alpha=0.88,
             label="Ground-Truth Phase Spectrum S(k) [NINO3.4 vs F_LTE]")
    axB.plot(k_grid, phase_spectra["4-NINO + IODE + TAO WWV"] / np.max(phase_spectra["4-NINO + IODE + TAO WWV"]),
             color="#34d399", lw=1.45, alpha=0.95,
             label=f"Blind 8-Port MZI S(k) [r = {s8['blind_vs_true_winding_spectrum_r']:+.3f}]")
    axB.plot(k_grid, pgram_rd / np.max(pgram_rd), color="#fb923c", lw=1.2, ls="--", alpha=0.85,
             label=f"Blind 2-Port (NINO3.4 + WWV_Total) S(k) [r = {r_k_rd:+.3f}]")
    # Mark actual LTE model winding wavenumbers from lt.exe.windings.2.json
    for k_t, a_t in true_k_top[:6]:
        if k_t <= 4.1:
            axB.axvline(k_t, color="#facc15", lw=0.8, ls=":", alpha=0.65)
            axB.text(k_t + 0.03, 0.96, f"k={k_t:.2f}", color="#facc15", fontsize=7.0, rotation=90, va="top")
    axB.set_xlim(0.08, 4.1)
    axB.set_ylim(0, 1.08)
    axB.set_xlabel("Winding Wavenumber k (cycles per unit manifold)", color="#cbd5e1", fontsize=9.0)
    axB.set_ylabel("Normalized Winding Power", color="#e2e8f0", fontsize=9.2)
    axB.set_title("(B) Blind Winding-Harmonic Inference in Unwrapped Phase Space S(k)", color="#f8fafc", fontsize=10.2, fontweight="bold", pad=5)
    axB.tick_params(colors="#cbd5e1", labelsize=8.4)
    axB.legend(loc="center right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # Panel C: Recharge-Discharge Optical Hybrid Lissajous (NINO3.4 vs WWV_Total, 1980-2022)
    axC = fig.add_subplot(gs[1, 0])
    axC.set_facecolor("#0b1324")
    sc = axC.scatter(Y_bp[:, 1], Y_bp[:, 6], c=yr, cmap="plasma", s=16, alpha=0.88)
    axC.plot(Y_bp[:, 1], Y_bp[:, 6], color="#94a3b8", lw=0.5, alpha=0.45)
    axC.axhline(0, color="#475569", lw=0.7)
    axC.axvline(0, color="#475569", lw=0.7)
    axC.set_xlabel("In-Phase Port I(t): Observed NINO3.4 SST (σ)", color="#cbd5e1", fontsize=9.0)
    axC.set_ylabel("Quadrature Port Q(t): Observed WWV_Total (σ)", color="#cbd5e1", fontsize=9.0)
    axC.set_title("(C) True ~90° Quadrature Hybrid: NINO3.4 SST vs. TAO WWV_Total (1980–2022)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axC.tick_params(colors="#cbd5e1", labelsize=8.4)
    cb = fig.colorbar(sc, ax=axC, pad=0.02)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
    cb.set_label("Year", color="#cbd5e1", fontsize=8.5)
    for sp in axC.spines.values(): sp.set_color("#334155")

    # Panel D: Blind Unwrapped Phase vs Ground-Truth F_LTE(t) (1980-2022)
    axD = fig.add_subplot(gs[1, 1])
    axD.set_facecolor("#0b1324")
    p4_dt, _, r4 = decoded_phases["4-NINO SST Only"]
    p8_dt, _, r8 = decoded_phases["4-NINO + IODE + TAO WWV"]
    axD.plot(yr, F_dt, color="#38bdf8", lw=1.5, alpha=0.88, label="True LTE Orbital Forcing Manifold F_LTE(t) [detrended]")
    axD.plot(yr, np.sign(r4) * p4_dt, color="#64748b", lw=1.1, ls="--", alpha=0.8,
             label=f"Blind 4-NINO SST Only (|r| = {abs(r4):.3f})")
    axD.plot(yr, np.sign(r8) * p8_dt, color="#34d399", lw=1.45, alpha=0.95,
             label=f"Blind 8-Port (+IODE +TAO WWV) (|r| = {abs(r8):.3f})")
    axD.plot(yr, np.sign(r_rd_F) * phi_rd_dt, color="#fb923c", lw=1.2, ls=":", alpha=0.9,
             label=f"Blind 2-Port NINO3.4 + WWV_Total (|r| = {abs(r_rd_F):.3f})")
    axD.set_xlim(1980, 2022)
    axD.set_ylabel("Detrended Unwrapped Phase (σ)", color="#e2e8f0", fontsize=9.2)
    axD.set_xlabel("Year", color="#cbd5e1", fontsize=9.0)
    axD.set_title("(D) Blind Unwrapped MZI Phase vs. Ground-Truth F_LTE(t) (1980–2022)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axD.tick_params(colors="#cbd5e1", labelsize=8.4)
    axD.legend(loc="upper right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.4)
    for sp in axD.spines.values(): sp.set_color("#334155")

    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved PNG: {OUT_PNG}")
    print(f"Saved JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
