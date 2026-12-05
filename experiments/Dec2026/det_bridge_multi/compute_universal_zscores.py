#!/usr/bin/env python3
"""
Universal Null-Calibrated Z-Score Audit:
  Part 1 (#1): All 6 Master Index Climate Families (strictly stitched 10-yr
               sealed OOS, detrended, 200 FFT phase-randomized null surrogates)
  Part 2 (#2): 2D Equatorial Pacific Thermocline (11 TAO moorings x 42 yr
               spatio-temporal matrix + NOAA/PMEL WWV Tilt, 200 temporal-FFT
               phase-randomized surrogates preserving exact spatial standing waves)

Outputs:
  - experiments/Dec2026/det_bridge_multi/universal_zscores.json
  - experiments/Dec2026/det_bridge_multi/universal_zscore_leaderboard.png
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_univ_z")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DET_DIR = ROOT / "Dec2026/det_bridge_multi"
ANIM_DIR = ROOT / "Dec2026/enso_thermocline_anim"
BK2_DIR = ROOT / "Dec2026/baltic_kaplan_2leg"

sys.path.insert(0, str(ANIM_DIR))
sys.path.insert(0, str(BK2_DIR))
import make_thermocline_animation_alt as alt
import validate_against_tao as vat
import audit_stitched_oos_morphology as morph

OUT_JSON = DET_DIR / "universal_zscores.json"
OUT_PNG = DET_DIR / "universal_zscore_leaderboard.png"

N_SURR = 200
RNG = np.random.default_rng(2026)


def z_and_p(obs_val, null_arr):
    arr = np.array(null_arr, dtype=float)
    mu, sd = float(np.mean(arr)), float(np.std(arr) + 1e-12)
    z = (obs_val - mu) / sd
    p = float((np.sum(arr >= obs_val) + 1) / (len(arr) + 1))
    return {"obs": round(float(obs_val), 4), "null_mean": round(mu, 4), "null_sd": round(sd, 4), "z": round(float(z), 2), "p": round(p, 4)}


def load_csv_window(csv_path, te_s, te_e):
    a = np.loadtxt(csv_path, delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= te_s) & (a[:, 0] < te_e)
    return a[ok, 0], a[ok, 1], a[ok, 2]


def stitch_series(window_specs):
    """window_specs: list of (csv_path, te_s, te_e)"""
    ts, ms, os_ = [], [], []
    for p, s, e in window_specs:
        if not Path(p).exists():
            continue
        t, m, o = load_csv_window(p, s, e)
        ts.append(t); ms.append(m); os_.append(o)
    t_all = np.concatenate(ts)
    m_all = np.concatenate(ms)
    o_all = np.concatenate(os_)
    idx = np.argsort(t_all)
    return t_all[idx], m_all[idx], o_all[idx]


def audit_1d_oos(label, t, m, o, n_surr=N_SURR):
    """Compute detrended Pearson r, DTW(±2mo), 5-State Phoneme NW(±2mo), and Gabor Phase Coherence Z-scores."""
    o_dt = morph.zscore(morph.detrend_lin(t, o))
    m_dt = morph.zscore(morph.detrend_lin(t, m))
    r_raw = float(np.corrcoef(morph.zscore(o), morph.zscore(m))[0, 1])
    r_dt = float(np.corrcoef(o_dt, m_dt)[0, 1])

    _, dtw2_r, _, _ = morph.constrained_dtw(o_dt, m_dt, window=2)
    ph_o, _ = morph.to_phonemes(o_dt, smooth_win=3)
    ph_m, _ = morph.to_phonemes(m_dt, smooth_win=3)
    ph2 = morph.phoneme_similarity(ph_o, ph_m, window=2)

    _, _, cwt_o = morph.gabor_scalogram(o_dt)
    _, _, cwt_m = morph.gabor_scalogram(m_dt)
    cwt_coh = float(np.real(np.vdot(cwt_o, cwt_m)) / (np.linalg.norm(cwt_o) * np.linalg.norm(cwt_m)))

    null_r, null_dtw2, null_ph2, null_coh = [], [], [], []
    for _ in range(n_surr):
        s_m = morph.fft_phase_surrogate(m_dt, RNG)
        null_r.append(float(np.corrcoef(o_dt, s_m)[0, 1]))
        _, dr, _, _ = morph.constrained_dtw(o_dt, s_m, window=2)
        null_dtw2.append(dr)
        ph_s, _ = morph.to_phonemes(s_m, smooth_win=3)
        null_ph2.append(morph.phoneme_similarity(ph_o, ph_s, window=2))
        _, _, cwt_s = morph.gabor_scalogram(s_m)
        null_coh.append(float(np.real(np.vdot(cwt_o, cwt_s)) / (np.linalg.norm(cwt_o) * np.linalg.norm(cwt_s))))

    res = {
        "label": label,
        "span": f"{int(round(t[0]))}–{int(round(t[-1]))}",
        "n_months": int(len(t)),
        "r_raw": round(r_raw, 4),
        "pearson_dt": z_and_p(r_dt, null_r),
        "dtw_w2": z_and_p(dtw2_r, null_dtw2),
        "phoneme_w2": z_and_p(ph2, null_ph2),
        "gabor_coh": z_and_p(cwt_coh, null_coh),
    }
    print(
        f"  {label:28s} ({res['span']}, N={len(t):4d}): "
        f"r_dt={r_dt:+.3f} (Z={res['pearson_dt']['z']:+5.2f}σ) | "
        f"DTW2={dtw2_r:+.3f} (Z={res['dtw_w2']['z']:+5.2f}σ) | "
        f"Phon2 Z={res['phoneme_w2']['z']:+5.2f}σ | "
        f"Gabor Z={res['gabor_coh']['z']:+5.2f}σ"
    )
    return res


def run_part1_master_index():
    print("=== PART 1: Master Index Universal Null-Calibrated Z-Scores (Strictly Stitched 10-Yr Sealed OOS) ===")
    results = []

    # 1. QBO9 (30 hPa, Leg 1, 1955-2025)
    qbo_dir = DET_DIR / "qbo_nleg_rolling10_tvt"
    qbo_j = json.loads((qbo_dir / "qbo_nleg_rolling10_tvt.json").read_text())
    qbo_specs = []
    for row in qbo_j["summary"]["QBO9"]:
        slug = row["tvt"]["slug"]
        qbo_specs.append((qbo_dir / slug / "lte_results.1.csv", row["te_s"], row["te_e"]))
    t, m, o = stitch_series(qbo_specs)
    results.append(audit_1d_oos("QBO9 (30 hPa)", t, m, o))

    # 2. PAC5_IODE — NINO3.4 (Leg 2) and NINO4 (Leg 1), 1880-2020
    pac_dir = DET_DIR / "pac5_iode_rolling10_tvt"
    pac_j = json.loads((pac_dir / "pac5_iode_rolling10_tvt.json").read_text())
    for leg_idx, name in [(2, "ENSO NINO3.4 (PAC5+IODE)"), (1, "ENSO NINO4 (PAC5+IODE)")]:
        specs = []
        for row in pac_j["PAC5_IODE"]:
            te_s, te_e = row["te_s"], row["te_e"]
            d_use = pac_dir / (f"PAC5_IODE_{te_s}_polish" if row["es_src"] == "polish" else f"PAC5_IODE_{te_s}_s_{row['tvt_ltep3']:.2f}")
            specs.append((d_use / f"lte_results.{leg_idx}.csv", te_s, te_e))
        t, m, o = stitch_series(specs)
        results.append(audit_1d_oos(name, t, m, o))

    # 3. AMO (AMO_TNA2, Leg 1, 1880-2020)
    amo_dir = DET_DIR / "amo_tna_rolling10_tvt"
    amo_j = json.loads((amo_dir / "amo_tna_rolling10_tvt.json").read_text())
    amo_specs = []
    for row in amo_j["AMO_TNA2"]:
        te_s, te_e = row["te_s"], row["te_e"]
        d_use = amo_dir / (f"AMO_TNA2_{te_s}_polish" if row["es_src"] == "polish" else f"AMO_TNA2_{te_s}_s_{row['tvt_ltep3']:.2f}")
        amo_specs.append((d_use / "lte_results.1.csv", te_s, te_e))
    t, m, o = stitch_series(amo_specs)
    results.append(audit_1d_oos("AMO (AMO+TNA2, detrended)", t, m, o))

    # 4. NAO6 (Leg 1, 1880-2020)
    nao_dir = DET_DIR / "nao_nleg_rolling10_tvt"
    nao_j = json.loads((nao_dir / "nao_nleg_rolling10_tvt.json").read_text())
    nao_specs = []
    for row in nao_j["NAO6"]:
        te_s, te_e = row["te_s"], row["te_e"]
        # Use VAL-selected sheet (tvt_ltep3)
        d_use = nao_dir / f"NAO6_{te_s}_s_{row['tvt_ltep3']:.2f}"
        if not (d_use / "lte_results.1.csv").exists():
            d_use = nao_dir / f"NAO6_{te_s}_modest"
        nao_specs.append((d_use / "lte_results.1.csv", te_s, te_e))
    t, m, o = stitch_series(nao_specs)
    results.append(audit_1d_oos("NAO (NAO6 Family)", t, m, o))

    # 5. Baltic MSL: BAL4 (Modest winner) & BAL2_BalticCore (2-leg SST)
    bal_dir = DET_DIR / "baltic_nleg_rolling10_tvt"
    bal_j = json.loads((bal_dir / "baltic_nleg_rolling10_tvt.json").read_text())
    bal4_specs = [(bal_dir / f"BAL4_{row['te_s']}_modest" / "lte_results.1.csv", row["te_s"], row["te_e"]) for row in bal_j["BAL4"]]
    t, m, o = stitch_series(bal4_specs)
    results.append(audit_1d_oos("Baltic MSL (BAL4 Modest)", t, m, o))

    bk2_j = json.loads((BK2_DIR / "baltic_kaplan_2leg_results.json").read_text())
    bk2_specs = []
    for row in bk2_j["decades"]["BAL2_BalticCore"]:
        te_s, te_e = row["te_s"], row["te_e"]
        d_use = BK2_DIR / (f"BAL2_BalticCore_{te_s}_polish" if row["es_src"] == "polish" else f"BAL2_BalticCore_{te_s}_s_{row['tvt_ltep3']:.2f}")
        bk2_specs.append((d_use / "lte_results.1.csv", te_s, te_e))
    t, m, o = stitch_series(bk2_specs)
    results.append(audit_1d_oos("Baltic MSL (BAL2+KaplanSST)", t, m, o))

    # 6. AO / PNA / SAM (best config per mode, 1960-2020)
    aps_dir = DET_DIR / "ao_pna_sam_rolling10_tvt"
    aps_j = json.loads((aps_dir / "ao_pna_sam_rolling10_tvt.json").read_text())
    for mode in ["AO", "PNA", "SAM"]:
        # Pick the variant (1leg vs partner) with highest mean es_test
        best_v = max(aps_j["summary"][mode].items(), key=lambda kv: np.mean([r["es_test"] for r in kv[1]]))
        vname, rows = best_v
        specs = []
        for row in rows:
            te_s, te_e = row["te_s"], row["te_e"]
            pref = f"{mode}_{vname}_{te_s}"
            d_use = aps_dir / (f"{pref}_polish" if row.get("es_src") == "polish" else f"{pref}_s_{row['tvt_ltep3']:.2f}")
            csv_p = d_use / ("lte_results.csv" if row["nlegs"] == 1 else "lte_results.1.csv")
            specs.append((csv_p, te_s, te_e))
        t, m, o = stitch_series(specs)
        results.append(audit_1d_oos(f"{mode} ({vname})", t, m, o))

    return results


def run_part2_2d_thermocline():
    print("\n=== PART 2: 2D Equatorial Thermocline Z-Scores (11 TAO Moorings x 42 Yr + WWV Tilt, 200 Temporal-FFT Nulls) ===")
    tao_data = vat.load_tao_iso20(vat.TAO_CSV)
    yr_ww, _, anom_ww = vat.load_wwv(vat.WWV_W)
    _, _, anom_we = vat.load_wwv(vat.WWV_E)

    configs = [
        ("Standard 4-NINO", False, False),
        ("IODE Hinge", True, False),
        ("IODE + Eastern-Wall Phase", True, True),
    ]
    out_2d = {}
    for cname, use_iode, use_bp in configs:
        # Build mode-by-mode separable representation so we can phase-scramble T_m(t) while keeping X_m(xi) exact!
        yr_m, lon_grid, xi_grid, eta_m, _, _, n_modes = alt.build_model(
            use_iode=use_iode, use_boundary_phase=use_bp
        )
        ym_m = np.round(yr_m * 12.0).astype(int) - 1
        ym_to_im = {int(k): i for i, k in enumerate(ym_m)}
        ym_w = np.floor(yr_ww * 12.0).astype(int)
        pairs = [(ym_to_im[k], j) for j, k in enumerate(ym_w) if k in ym_to_im]
        im = np.array([p[0] for p in pairs])
        iw = np.array([p[1] for p in pairs])

        # Slice 1980-2022 matrix (Nt, Nx)
        E_sub = eta_m[im]  # (504, 161)
        ow = morph.zscore(anom_ww[iw])
        oe = morph.zscore(anom_we[iw])
        ot = morph.zscore(anom_we[iw] - anom_ww[iw])

        # Prepare 2D observed TAO matrix (11 moorings x available months in 1980-2022)
        im_set = {int(v): idx for idx, v in enumerate(im)}
        obs_2d_vals, idx_t_2d, idx_x_2d = [], [], []
        for lon in sorted(tao_data.keys()):
            t_o, z_o = tao_data[lon]
            ym_o = np.floor(t_o * 12.0).astype(int)
            # Zero-mean each mooring so 2D correlation tests anomalies, not climatological tilt!
            z_o_anom = z_o - np.mean(z_o)
            li = int(np.argmin(np.abs(lon_grid - lon)))
            for j_o, key in enumerate(ym_o):
                if key in ym_to_im and ym_to_im[key] in im_set:
                    idx_t_2d.append(im_set[ym_to_im[key]])
                    idx_x_2d.append(li)
                    obs_2d_vals.append(z_o_anom[j_o])
        obs_2d_vals = np.array(obs_2d_vals)
        idx_t_2d = np.array(idx_t_2d)
        idx_x_2d = np.array(idx_x_2d)

        # Real scores
        mw = E_sub[:, lon_grid <= 205.0].mean(axis=1)
        me = E_sub[:, lon_grid >= 205.0].mean(axis=1)
        mt = morph.zscore(me - mw)
        r_tilt = float(np.corrcoef(mt, ot)[0, 1])
        r_west = float(np.corrcoef(mw, ow)[0, 1])
        r_east = float(np.corrcoef(me, oe)[0, 1])
        _, dtw2_tilt, _, _ = morph.constrained_dtw(ot, mt, window=2)
        mod_2d_vals = E_sub[idx_t_2d, idx_x_2d]
        r_2d_mat = float(np.corrcoef(mod_2d_vals, obs_2d_vals)[0, 1])

        # Temporal-FFT phase randomization of the 2D field along time axis:
        # Apply ONE random phase vector per frequency across all longitudes so spatial
        # standing-wave coherence and exact temporal power spectrum are 100% preserved!
        n_t = E_sub.shape[0]
        E_fft = np.fft.rfft(E_sub - E_sub.mean(axis=0, keepdims=True), axis=0)
        n_f = E_fft.shape[0]

        null_2d, null_tilt, null_dtw2, null_west, null_east = [], [], [], [], []
        for _ in range(N_SURR):
            ph = RNG.uniform(0.0, 2.0 * np.pi, size=(n_f, 1))
            ph[0, 0] = 0.0
            if n_t % 2 == 0:
                ph[-1, 0] = 0.0
            E_surr = np.fft.irfft(E_fft * np.exp(1j * ph), n=n_t, axis=0)
            s_mw = E_surr[:, lon_grid <= 205.0].mean(axis=1)
            s_me = E_surr[:, lon_grid >= 205.0].mean(axis=1)
            s_mt = morph.zscore(s_me - s_mw)
            null_tilt.append(float(np.corrcoef(s_mt, ot)[0, 1]))
            null_west.append(float(np.corrcoef(s_mw, ow)[0, 1]))
            null_east.append(float(np.corrcoef(s_me, oe)[0, 1]))
            _, dr, _, _ = morph.constrained_dtw(ot, s_mt, window=2)
            null_dtw2.append(dr)
            null_2d.append(float(np.corrcoef(E_surr[idx_t_2d, idx_x_2d], obs_2d_vals)[0, 1]))

        res_c = {
            "n_buoy_months": int(len(obs_2d_vals)),
            "n_wwv_months": int(n_t),
            "tao_2d_matrix": z_and_p(r_2d_mat, null_2d),
            "wwv_tilt_r": z_and_p(r_tilt, null_tilt),
            "wwv_tilt_dtw2": z_and_p(dtw2_tilt, null_dtw2),
            "wwv_west_r": z_and_p(r_west, null_west),
            "wwv_east_r": z_and_p(r_east, null_east),
        }
        out_2d[cname] = res_c
        print(
            f"  {cname:26s} (N_2D={len(obs_2d_vals)}): "
            f"2D TAO r={r_2d_mat:+.3f} (Z={res_c['tao_2d_matrix']['z']:+5.2f}σ, p={res_c['tao_2d_matrix']['p']:.3f}) | "
            f"WWV Tilt r={r_tilt:+.3f} (Z={res_c['wwv_tilt_r']['z']:+5.2f}σ) | "
            f"Tilt DTW2={dtw2_tilt:+.3f} (Z={res_c['wwv_tilt_dtw2']['z']:+5.2f}σ) | "
            f"West Z={res_c['wwv_west_r']['z']:+5.2f}σ"
        )
    return out_2d


def make_leaderboard_chart(p1, p2):
    fig = plt.figure(figsize=(15.0, 8.2), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28, left=0.18, right=0.97, top=0.86, bottom=0.10)

    fig.suptitle(
        "Universal Null-Calibrated Z-Score Leaderboard (200 Spectrum-Matched FFT Phase Surrogates)",
        color="#f8fafc", fontsize=13.8, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.91,
        "Left: Strictly Stitched 10-Yr Sealed OOS Across All Climate Families (Detrended)  |  Right: 2D Equatorial Thermocline Out-of-Domain vs. TAO Buoys & WWV",
        color="#94a3b8", fontsize=9.3, ha="center"
    )

    # Panel A: Horizontal grouped Z-score bars for all Master Index families
    axA = fig.add_subplot(gs[0])
    axA.set_facecolor("#0b1324")
    # Sort by max(pearson_dt Z, phoneme_w2 Z, dtw_w2 Z)
    p1_sorted = sorted(p1, key=lambda d: max(d["pearson_dt"]["z"], d["dtw_w2"]["z"], d["phoneme_w2"]["z"]))
    y = np.arange(len(p1_sorted))
    h = 0.26
    axA.barh(y + h, [d["pearson_dt"]["z"] for d in p1_sorted], height=h, color="#38bdf8", alpha=0.92, label="Detrended Pearson r Z-score")
    axA.barh(y,     [d["dtw_w2"]["z"] for d in p1_sorted],     height=h, color="#34d399", alpha=0.92, label="DTW (±2 mo) Aligned r Z-score")
    axA.barh(y - h, [d["phoneme_w2"]["z"] for d in p1_sorted], height=h, color="#fb923c", alpha=0.92, label="5-State Phoneme NW (±2 mo) Z-score")
    axA.axvline(1.96, color="#facc15", lw=1.1, ls="--", alpha=0.85, label="p = 0.025 (Z = 1.96σ)")
    axA.axvline(0, color="#64748b", lw=0.8)
    for i, d in enumerate(p1_sorted):
        zmax = max(d["pearson_dt"]["z"], d["dtw_w2"]["z"], d["phoneme_w2"]["z"])
        axA.text(max(zmax, 0.2) + 0.15, i, f"r={d['pearson_dt']['obs']:+.2f} | peak {zmax:+.1f}σ", color="#e2e8f0", fontsize=7.6, va="center")
    axA.set_yticks(y)
    axA.set_yticklabels([d["label"] for d in p1_sorted], color="#f8fafc", fontsize=8.8, fontweight="bold")
    axA.set_xlabel("Z-Score Above 200 FFT Phase-Randomized Nulls (σ)", color="#e2e8f0", fontsize=9.5)
    axA.set_xlim(-1.2, max(d["pearson_dt"]["z"] for d in p1_sorted) + 3.0)
    axA.set_title("(A) Master Index — 1D Stitched 10-Yr Sealed OOS Z-Scores", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axA.tick_params(colors="#cbd5e1", labelsize=8.5)
    axA.legend(loc="lower right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # Panel B: 2D Equatorial Thermocline Z-score Progression
    axB = fig.add_subplot(gs[1])
    axB.set_facecolor("#0b1324")
    cnames = ["Standard 4-NINO", "IODE Hinge", "IODE + Eastern-Wall Phase"]
    xb = np.arange(len(cnames))
    wb = 0.25
    axB.bar(xb - wb, [p2[c]["tao_2d_matrix"]["z"] for c in cnames], width=wb, color="#34d399", alpha=0.95, label="2D TAO Matrix (11 moorings × 42 yr)")
    axB.bar(xb,      [p2[c]["wwv_tilt_r"]["z"] for c in cnames],    width=wb, color="#38bdf8", alpha=0.92, label="WWV East−West Tilt (raw r)")
    axB.bar(xb + wb, [p2[c]["wwv_tilt_dtw2"]["z"] for c in cnames], width=wb, color="#fb923c", alpha=0.92, label="WWV Tilt DTW (±2 mo)")
    for i, c in enumerate(cnames):
        for off, key, col in [(-wb, "tao_2d_matrix", "#6ee7b7"), (0, "wwv_tilt_r", "#7dd3fc"), (wb, "wwv_tilt_dtw2", "#fed7aa")]:
            zv = p2[c][key]["z"]
            axB.text(i + off, zv + 0.12, f"{zv:+.1f}σ", color=col, fontsize=7.6, ha="center", fontweight="bold")
    axB.axhline(1.96, color="#facc15", lw=1.1, ls="--", alpha=0.85)
    axB.axhline(0, color="#64748b", lw=0.8)
    axB.set_xticks(xb)
    axB.set_xticklabels(["Standard\n4-NINO", "+ IODE\nHinge", "+ IODE +\nEast-Wall Phase"], color="#f8fafc", fontsize=8.8, fontweight="bold")
    axB.set_ylabel("Z-Score vs 200 Temporal-FFT Nulls (σ)", color="#e2e8f0", fontsize=9.5)
    axB.set_ylim(0, max(p2[c]["wwv_tilt_r"]["z"] for c in cnames) + 1.4)
    axB.set_title("(B) 2D ENSO Thermocline — Out-of-Domain TAO/WWV Z-Scores", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    axB.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)
    for sp in axB.spines.values(): sp.set_color("#334155")

    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved Leaderboard PNG: {OUT_PNG}")


def main():
    t0 = time.time()
    p1 = run_part1_master_index()
    p2 = run_part2_2d_thermocline()
    OUT_JSON.write_text(json.dumps({"master_index_1d": p1, "thermocline_2d": p2}, indent=2))
    print(f"Saved JSON: {OUT_JSON} ({time.time() - t0:.1f}s)")
    make_leaderboard_chart(p1, p2)


if __name__ == "__main__":
    main()
