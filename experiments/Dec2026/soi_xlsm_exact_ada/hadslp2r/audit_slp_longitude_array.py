#!/usr/bin/env python3
"""
HadSLP2r Full-Longitude Phased-Array Winding Audit on Frozen SOI Manifold
=========================================================================
Parses official Met Office HadSLP2r (5°x5° monthly global SLP, 1850-2019),
computes tropical/equatorial (20°S-10°N) SLP anomalies across all 72 longitudes
(0°E..355°E), and audits the 7 exact SOI windings (W1..W7) on the frozen
Ada lt.exe manifold R(t) (1883.67-2017.42, N=1606):

  1. Total 7-winding CC(lon) & R²(lon) around the full 360° tropics
  2. Complex spatial eigenmodes A_m(lon) * exp(i * phi_m(lon)) for W1..W7
     referenced to Darwin (130°E = 0° phase), quantifying Standing-Wave Purity
     rho_SW in [0.5, 1.0] (1.0 = exact 0°/180° standing wave; 0.5 = quadrature/traveling)
  3. Phased-array spatial matched filter vs single-station Darwin, Tahiti, and SOI
  4. Spatial check of the W4/W6 beat pair (k = 21.73 & 21.27)
"""

import gzip
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/soi_xlsm_exact_ada")
HAD_DIR = ROOT / "hadslp2r"
GZ_PATH = HAD_DIR / "hadslp2r.asc.gz"


def load_hadslp2r():
    """Return dates (decimal year), lats (90..-90), lons (0..355), slp (T, 37, 72) in hPa."""
    dates = []
    grids = []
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
            rows = []
            for _ in range(37):
                rows.append([float(x) * 0.01 for x in f.readline().split()])
            grids.append(rows)
    dates = np.array(dates, dtype=float)
    slp = np.array(grids, dtype=float)  # (2040, 37, 72); raw cols are 180°W..175°E
    slp = np.roll(slp, 36, axis=2)      # roll to 0°E..355°E (verified: Darwin=130°E, Tahiti=210°E)
    lats = np.linspace(90.0, -90.0, 37)
    lons = np.linspace(0.0, 355.0, 72)
    return dates, lats, lons, slp


def main():
    dates, lats, lons, slp = load_hadslp2r()
    print(f"Loaded HadSLP2r: shape={slp.shape}, span={dates[0]:.2f}..{dates[-1]:.2f}")

    # Load exact frozen SOI manifold from Ada lt.exe
    arr = np.loadtxt(ROOT / "lte_results.csv", delimiter=",")
    w_json = json.loads((ROOT / "lt.exe.windings.json").read_text())
    mask = (arr[:, 0] > 1883.66) & (arr[:, 0] < 2017.46)
    idx = np.where(mask)[0]
    t_soi = arr[idx, 0]
    g_soi = arr[idx, 2]
    r_man = arr[idx - 3, 3]  # exact lagged manifold R[i-3]
    N = len(t_soi)

    # Remove monthly climatology over 1883..2017 at each (lat, lon)
    m_clim = (dates >= 1883.0) & (dates < 2018.0)
    months = np.floor((dates - np.floor(dates)) * 12.0).astype(int) % 12
    anom = np.empty_like(slp)
    for mo in range(12):
        mc = m_clim & (months == mo)
        anom[months == mo] = slp[months == mo] - np.mean(slp[mc], axis=0, keepdims=True)

    # Extract tropical/equatorial belt: 20°S to 10°N (lats indices where -20 <= lat <= 10)
    # Cosine-latitude weighted across the Walker/SOI belt
    lat_mask = (lats >= -20.0) & (lats <= 10.0)
    w_lat = np.cos(np.radians(lats[lat_mask]))
    w_lat /= np.sum(w_lat)
    # (T, 72) tropical SLP anomaly belt
    belt_all = np.tensordot(anom[:, lat_mask, :], w_lat, axes=([1], [0]))  # (T, 72)

    # Align HadSLP2r dates to t_soi: check optimal lag against g_soi using (Tahiti 210E - Darwin 130E)
    i_dar = int(np.argmin(np.abs(lons - 130.0)))
    i_tah = int(np.argmin(np.abs(lons - 210.0)))
    best_lag, best_c = 0, 0.0
    for lag in range(-12, 13):
        d_s = np.interp(t_soi + lag / 12.0, dates, belt_all[:, i_dar])
        t_s = np.interp(t_soi + lag / 12.0, dates, belt_all[:, i_tah])
        c = abs(float(np.corrcoef(t_s - d_s, g_soi)[0, 1]))
        if c > best_c:
            best_c, best_lag = c, lag
    print(f"Optimal alignment lag of HadSLP2r (210°E - 130°E) to Excel Col G: {best_lag:+d} mo (|CC|={best_c:.4f})")

    t_al = t_soi + best_lag / 12.0
    # Interpolate all 72 longitudes onto t_al: Y_raw shape (N, 72)
    Y_raw = np.column_stack([np.interp(t_al, dates, belt_all[:, j]) for j in range(72)])
    # Also compute 5-month boxcar smoothed version (matching SOI smoothing scale)
    ker5 = np.ones(5) / 5.0
    Y_ma5 = np.column_stack([np.convolve(Y_raw[:, j], ker5, mode="same") for j in range(72)])

    # Build 7-winding design matrix X on frozen manifold r_man
    ks = [float(row[0]) for row in w_json["k_amp_phase"]]
    X = [np.ones(N), r_man]
    for k in ks:
        X.append(np.sin(2.0 * math.pi * k * r_man))
        X.append(np.cos(2.0 * math.pi * k * r_man))
    X = np.column_stack(X)

    # Fit all 72 longitudes simultaneously via exact OLS!
    # B_raw shape (16, 72)
    B_raw, *_ = np.linalg.lstsq(X, Y_raw, rcond=None)
    Yhat_raw = X @ B_raw
    B_ma5, *_ = np.linalg.lstsq(X, Y_ma5, rcond=None)
    Yhat_ma5 = X @ B_ma5

    cc_raw = np.array([float(np.corrcoef(Yhat_raw[:, j], Y_raw[:, j])[0, 1]) for j in range(72)])
    cc_ma5 = np.array([float(np.corrcoef(Yhat_ma5[:, j], Y_ma5[:, j])[0, 1]) for j in range(72)])

    # Complex spatial eigenmodes Z_m(lon) = A_m(lon) * exp(i * phi_m(lon)) for each winding m=0..6
    # Use raw (unsmoothed) SLP so no filter distortion; normalize each lon by its std for fair comparison,
    # and also keep physical hPa units!
    Y_std = np.std(Y_raw, axis=0)
    Z_hpa = np.zeros((7, 72), dtype=complex)
    Z_norm = np.zeros((7, 72), dtype=complex)
    for m in range(7):
        s_c = B_raw[2 + 2 * m, :]
        c_c = B_raw[3 + 2 * m, :]
        # A*sin(theta + phi) = A*cos(phi)*sin(theta) + A*sin(phi)*cos(theta) => Z = s_c + i*c_c = A*exp(i*phi)
        z = s_c + 1j * c_c
        # Rotate phase so Darwin (130°E) is at 0° phase!
        ph_ref = np.angle(z[i_dar])
        z_rot = z * np.exp(-1j * ph_ref)
        Z_hpa[m] = z_rot
        Z_norm[m] = z_rot / Y_std

    # Standing-Wave Purity rho_SW in [0.5, 1.0]:
    # Max fraction of spatial energy |Z_m(lon)|^2 lying along a single real phase axis!
    # Also compute Indo-Pacific (60°E..280°E) standing-wave purity!
    ip_mask = (lons >= 60.0) & (lons <= 280.0)
    print("\n=== 1. Per-Winding Full-Longitude Standing-Wave Audit (HadSLP2r 20°S-10°N, 72 lons) ===")
    print("  W# |   k (cyc/R) | Global rho_SW | IndoPac rho_SW | Peak Lon(°E) | Anti-Node(°E) | dPhase(210E-130E) | Global Mean |Z| (hPa)")
    winding_stats = []
    for m in range(7):
        def sw_purity(zv):
            # Eigenvalue of 2x2 real-imag covariance matrix:
            # max_theta sum Re(z e^-i*theta)^2 / sum |z|^2 = 0.5 * (1 + |sum z^2| / sum |z|^2)
            return float(0.5 * (1.0 + abs(np.sum(zv ** 2)) / (np.sum(np.abs(zv) ** 2) + 1e-15)))
        rho_gl = sw_purity(Z_hpa[m])
        rho_ip = sw_purity(Z_hpa[m, ip_mask])
        amp_m = np.abs(Z_hpa[m])
        pk_lon = float(lons[int(np.argmax(amp_m))])
        # Find strongest opposite-phase peak (>110 deg away from Darwin 0 deg)
        opp_mask = np.abs(np.angle(Z_hpa[m])) > math.radians(110.0)
        anti_lon = float(lons[int(np.argmax(amp_m * opp_mask))]) if np.any(opp_mask) else float("nan")
        dph_tah = float(np.degrees(np.angle(Z_hpa[m, i_tah])))
        mean_amp = float(np.mean(amp_m))
        print(f"  W{m+1} | {ks[m]:11.4f} |        {rho_gl:.4f} |         {rho_ip:.4f} |      {pk_lon:5.0f}°E |       {anti_lon:5.0f}°E |         {dph_tah:+7.1f}° | {mean_amp:.4f} hPa")
        winding_stats.append(dict(
            w=f"W{m+1}", k=round(ks[m], 4), rho_sw_global=round(rho_gl, 4),
            rho_sw_indopac=round(rho_ip, 4), peak_lon_E=pk_lon, antinode_lon_E=anti_lon,
            dphase_210E_vs_130E_deg=round(dph_tah, 1), mean_amp_hpa=round(mean_amp, 4),
        ))

    # 2. Phased-Array Spatial Beamforming (Optimal Standing-Wave Dipole across 72 longitudes)
    # Using W1's spatial standing-wave real eigenmode Re(Z_norm[0]) as blind spatial beamformer weights!
    w_beam = np.real(Z_norm[0])
    w_beam /= np.linalg.norm(w_beam)
    y_beam_raw = Y_raw @ w_beam
    y_beam_ma5 = Y_ma5 @ w_beam
    # Compare: Darwin (130°E), Tahiti (210°E), 2-point Diff (210°E - 130°E), Optimal 72-lon Beamformer!
    def eval_series(y):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.corrcoef(X @ b, y)[0, 1])

    cc_dar_raw, cc_dar_ma5 = eval_series(Y_raw[:, i_dar]), eval_series(Y_ma5[:, i_dar])
    cc_tah_raw, cc_tah_ma5 = eval_series(Y_raw[:, i_tah]), eval_series(Y_ma5[:, i_tah])
    cc_dt_raw = eval_series(Y_raw[:, i_tah] - Y_raw[:, i_dar])
    cc_dt_ma5 = eval_series(Y_ma5[:, i_tah] - Y_ma5[:, i_dar])
    cc_bm_raw, cc_bm_ma5 = eval_series(y_beam_raw), eval_series(y_beam_ma5)

    # Also check Indo-Pacific optimal dipole (East Pacific 200-270°E minus Maritime Continent 100-150°E)
    m_west = (lons >= 100.0) & (lons <= 150.0)
    m_east = (lons >= 200.0) & (lons <= 270.0)
    y_box_raw = np.mean(Y_raw[:, m_east], axis=1) - np.mean(Y_raw[:, m_west], axis=1)
    y_box_ma5 = np.mean(Y_ma5[:, m_east], axis=1) - np.mean(Y_ma5[:, m_west], axis=1)
    cc_box_raw, cc_box_ma5 = eval_series(y_box_raw), eval_series(y_box_ma5)

    print("\n=== 2. Spatial Array Gain (Raw Monthly & 5-mo Smoothed HadSLP2r on Frozen 7w Manifold) ===")
    print(f"  Darwin box (130°E)              : Raw CC = {cc_dar_raw:+.4f} | 5-mo CC = {cc_dar_ma5:+.4f}")
    print(f"  Tahiti box (210°E)              : Raw CC = {cc_tah_raw:+.4f} | 5-mo CC = {cc_tah_ma5:+.4f}")
    print(f"  2-Box Dipole (210°E - 130°E)    : Raw CC = {cc_dt_raw:+.4f} | 5-mo CC = {cc_dt_ma5:+.4f}")
    print(f"  Basin Dipole (EastPac - MarCont): Raw CC = {cc_box_raw:+.4f} | 5-mo CC = {cc_box_ma5:+.4f}")
    print(f"  72-Lon W1 Phased-Array Beamform : Raw CC = {cc_bm_raw:+.4f} | 5-mo CC = {cc_bm_ma5:+.4f}")

    # 3. Check W4 + W6 combined beat wavepacket spatial coherence across longitudes
    # Correlation of (W4 + W6) reconstructed time series at lon j vs Darwin (130°E)
    X_w46 = X[:, [2 + 2*3, 3 + 2*3, 2 + 2*5, 3 + 2*5]]
    B_w46 = B_raw[[2 + 2*3, 3 + 2*3, 2 + 2*5, 3 + 2*5], :]
    Y_w46 = X_w46 @ B_w46  # (N, 72)
    corr_w46_vs_dar = np.array([float(np.corrcoef(Y_w46[:, j], Y_w46[:, i_dar])[0, 1]) for j in range(72)])

    # Save JSON summary
    out_json = HAD_DIR / "hadslp2r_longitude_audit.json"
    summary = dict(
        hadslp2r_span=[round(float(dates[0]), 2), round(float(dates[-1]), 2)],
        audit_span=[round(float(t_soi[0]), 3), round(float(t_soi[-1]), 3)],
        n_months=N,
        align_lag_mo=best_lag,
        peak_raw_cc=dict(lon_E=float(lons[int(np.argmax(cc_raw))]), cc=round(float(np.max(cc_raw)), 4)),
        peak_ma5_cc=dict(lon_E=float(lons[int(np.argmax(cc_ma5))]), cc=round(float(np.max(cc_ma5)), 4)),
        spatial_array_gain=dict(
            darwin_130E=dict(raw=round(cc_dar_raw, 4), ma5=round(cc_dar_ma5, 4)),
            tahiti_210E=dict(raw=round(cc_tah_raw, 4), ma5=round(cc_tah_ma5, 4)),
            dipole_210_130=dict(raw=round(cc_dt_raw, 4), ma5=round(cc_dt_ma5, 4)),
            basin_dipole=dict(raw=round(cc_box_raw, 4), ma5=round(cc_box_ma5, 4)),
            beamformer_72lon=dict(raw=round(cc_bm_raw, 4), ma5=round(cc_bm_ma5, 4)),
        ),
        windings=winding_stats,
    )
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # 4-PANEL FIGURE: Full-Longitude HadSLP2r Phased-Array Audit
    # =========================================================================
    fig, axes = plt.subplots(4, 1, figsize=(14.5, 13.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.05, 1.15, 0.95], "hspace": 0.30})
    fig.suptitle(
        "HadSLP2r (20°S–10°N) Full-Longitude Phased-Array Audit on Frozen Ada SOI Manifold (1883.67–2017.42, N = 1606)\n"
        f"Darwin(130°E) Raw/5mo={cc_dar_raw:.3f}/{cc_dar_ma5:.3f} | Tahiti(210°E)={cc_tah_raw:.3f}/{cc_tah_ma5:.3f} | "
        f"Basin Dipole={cc_box_raw:.3f}/{cc_box_ma5:.3f} | 72-Lon Beamformer={cc_bm_raw:.3f}/{cc_bm_ma5:.3f}",
        fontsize=10.3, fontweight="bold",
    )

    # Geographic markers
    markers = [(75, "Indian Oc."), (130, "Darwin\n130°E"), (180, "Dateline"), (210, "Tahiti\n210°E"), (250, "East Pac."), (320, "Atlantic")]
    def add_geo(ax, show_labels=False):
        for lx, lbl in markers:
            ax.axvline(lx, color="#666666", ls=":", lw=0.75, alpha=0.6)
            if show_labels:
                ax.text(lx + 1.5, ax.get_ylim()[1] * 0.93, lbl, fontsize=7.5, color="#444444", va="top")

    # Panel A: Total 7-Winding CC(lon) around 0°E..355°E
    axA = axes[0]
    axA.plot(lons, cc_ma5, color="#1f6fd6", lw=1.6, label=f"5-mo Smoothed SLP CC (peak {np.max(cc_ma5):.3f} at {lons[np.argmax(cc_ma5)]:.0f}°E)")
    axA.plot(lons, cc_raw, color="#e66101", lw=1.2, ls="--", label=f"Raw Monthly SLP CC (peak {np.max(cc_raw):.3f} at {lons[np.argmax(cc_raw)]:.0f}°E)")
    axA.axhline(cc_bm_ma5, color="#2ca02c", ls="-.", lw=1.1, label=f"72-Lon Phased-Array Beamformer (5-mo CC = {cc_bm_ma5:.3f}, Raw = {cc_bm_raw:.3f})")
    axA.set_ylim(0.0, 0.85); axA.set_ylabel("Correlation r")
    axA.set_title("A. Total 7-Winding Fit Skill vs. Longitude (0°E–355°E): Antinodes at Maritime Continent & Eastern Pacific, Nodes near Dateline & Atlantic", fontsize=9.2, fontweight="bold")
    axA.legend(loc="lower left", fontsize=8.0, frameon=False); axA.grid(True, alpha=0.25)
    add_geo(axA, show_labels=True)

    # Panel B: Standing-Wave Signed Amplitude Re(Z_m) for W1 (base), W2 (~15x), W3 (~7x)
    axB = axes[1]
    cols_b = ["#1f6fd6", "#d95f02", "#2ca02c"]
    for idx_m, col in zip([0, 1, 2], cols_b):
        st = winding_stats[idx_m]
        # Signed projection along its dominant standing-wave axis (aligned positive at Darwin 130°E)
        axB.plot(lons, np.real(Z_hpa[idx_m]), color=col, lw=1.5 if idx_m == 0 else 1.15,
                 label=f"{st['w']} (k={st['k']:.2f}): Global ρ_SW={st['rho_sw_global']:.3f}, IndoPac ρ_SW={st['rho_sw_indopac']:.3f}")
    axB.axhline(0, color="#222222", lw=0.8)
    axB.set_ylabel("Signed Amp Re(Z) [hPa]")
    axB.set_title("B. Primary Standing-Wave Windings (W1, W2, W3) vs. Longitude: Clean Opposite-Sign Seesaw (West/Indian vs. East Pacific)", fontsize=9.2, fontweight="bold")
    axB.legend(loc="upper right", fontsize=8.0, frameon=False); axB.grid(True, alpha=0.25)
    add_geo(axB)

    # Panel C: Spatial Phase φ_m(lon) relative to Darwin (130°E = 0°) for all 7 windings
    axC = axes[2]
    cmap_c = ["#1f6fd6", "#d95f02", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for m in range(7):
        st = winding_stats[m]
        ph_deg = np.degrees(np.angle(Z_hpa[m]))
        lw = 1.6 if m == 0 else (1.1 if m in (1, 2) else 0.9)
        ls = "-" if m in (0, 1, 2) else "--"
        axC.plot(lons, ph_deg, color=cmap_c[m], lw=lw, ls=ls,
                 label=f"{st['w']} (ρ_SW={st['rho_sw_indopac']:.2f})")
    axC.axhline(0, color="#222222", lw=0.7)
    axC.axhline(180, color="#888888", lw=0.7, ls=":")
    axC.axhline(-180, color="#888888", lw=0.7, ls=":")
    axC.set_ylim(-190, 190); axC.set_yticks([-180, -90, 0, 90, 180]); axC.set_ylabel("Phase φ(lon) [deg]")
    axC.set_title("C. Spatial Phase φ_m(lon) Referenced to Darwin (130°E = 0°): Step-Jump 0°→±180° = Standing Wave; Sloped Ramp / ±90° = Quadrature/Propagating", fontsize=9.2, fontweight="bold")
    axC.legend(loc="lower right", ncol=4, fontsize=7.6, frameon=True, framealpha=0.85); axC.grid(True, alpha=0.25)
    add_geo(axC)

    # Panel D: High-k W4, W6 & Combined Beat Wavepacket (W4 + W6) Spatial Structure
    axD = axes[3]
    axD.plot(lons, np.abs(Z_hpa[3]), color="#9467bd", lw=1.1, label=f"W4 (k=21.73) |Z| (IndoPac ρ_SW={winding_stats[3]['rho_sw_indopac']:.2f})")
    axD.plot(lons, np.abs(Z_hpa[5]), color="#e377c2", lw=1.1, label=f"W6 (k=21.27) |Z| (IndoPac ρ_SW={winding_stats[5]['rho_sw_indopac']:.2f})")
    axD2 = axD.twinx()
    axD2.plot(lons, corr_w46_vs_dar, color="#111111", lw=1.3, ls="-.", label="W4+W6 Beat Wavepacket corr vs Darwin (right axis)")
    axD2.axhline(0, color="#444444", lw=0.6)
    axD2.set_ylim(-1.05, 1.05); axD2.set_ylabel("Corr(W4+W6, Darwin)")
    axD.set_xlim(0, 355); axD.set_xlabel("Longitude (°E)"); axD.set_ylabel("Amplitude |Z| [hPa]")
    axD.set_title("D. Closely Spaced Beat Pair W4 (21.73) + W6 (21.27): Amplitude Envelope & Combined Beat-Packet Spatial Correlation", fontsize=9.2, fontweight="bold")
    h1, l1 = axD.get_legend_handles_labels(); h2, l2 = axD2.get_legend_handles_labels()
    axD.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.85)
    axD.grid(True, alpha=0.25)
    add_geo(axD)

    out_png = HAD_DIR / "hadslp2r_longitude_audit.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nSaved {out_json} and {out_png}")


if __name__ == "__main__":
    main()
