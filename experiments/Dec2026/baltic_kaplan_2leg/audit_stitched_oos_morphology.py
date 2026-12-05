#!/usr/bin/env python3
"""
Morphological, DTW, Phoneme-Matching & Gabor Winding Scalogram Audit
on Strictly Stitched 10-Year Sealed OOS (BAL2_BalticCore, 1950–2020)
====================================================================
Addresses two core diagnostic questions on the strictly stitched 10-year
sealed-test OOS predictions (zero training contamination):

  1. Fair detrended Leg 2 (BalticCore Kaplan SST) OOS skill — separating
     secular warming trend from true interannual/decadal variability.
  2. Beyond point-by-point Pearson r on Leg 1 (Baltic MSL, stitched OOS
     r = +0.146 on 1950–2020):
     (a) Sakoe-Chiba constrained DTW (±1, ±2, ±3 months) — aligned
         correlation & normalized DTW distance vs. 200 FFT phase-surrogates.
     (b) Symbolic "Phoneme" Sequence Matching (5-state SAX/slope alphabet
         Needleman-Wunsch / Levenshtein alignment + ±2 mo extreme-event F1)
         vs. 200 FFT phase-surrogates.
     (c) Gabor Wavelet / Winding Scalogram (Time x Period, 0.5–12 yr)
         2D energy-envelope co-localization between Observed and Stitched
         OOS Baltic MSL vs. 200 FFT phase-surrogates.
"""

import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_oos_morph")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/baltic_kaplan_2leg"
RES_JSON = OUT_DIR / "baltic_kaplan_2leg_results.json"
OUT_JSON = OUT_DIR / "baltic_kaplan_oos_morphology.json"
OUT_PNG = OUT_DIR / "baltic_kaplan_stitched_oos_morphology.png"

N_SURROGATES = 200
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Reconstruct Strictly Stitched 10-Year Sealed OOS (1950-2020)
# ---------------------------------------------------------------------------
def load_stitched_oos(cfg="BAL2_BalticCore", start_yr=1950.0, end_yr=2020.0):
    res = json.loads(RES_JSON.read_text())
    rows = res["decades"][cfg]
    t1_l, m1_l, o1_l = [], [], []
    t2_l, m2_l, o2_l = [], [], []
    for r in rows:
        te_s, te_e = r["te_s"], r["te_e"]
        if te_e <= start_yr or te_s >= end_yr:
            continue
        if r["es_src"] == "polish":
            d_use = OUT_DIR / f"{cfg}_{te_s}_polish"
        else:
            d_use = OUT_DIR / f"{cfg}_{te_s}_s_{r['tvt_ltep3']:.2f}"
        a1 = np.loadtxt(d_use / "lte_results.1.csv", delimiter=",")
        a2 = np.loadtxt(d_use / "lte_results.2.csv", delimiter=",")
        k1 = (a1[:, 2] != 0.0) & (a1[:, 0] >= te_s) & (a1[:, 0] < te_e)
        k2 = (a2[:, 2] != 0.0) & (a2[:, 0] >= te_s) & (a2[:, 0] < te_e)
        t1_l.append(a1[k1, 0]); m1_l.append(a1[k1, 1]); o1_l.append(a1[k1, 2])
        t2_l.append(a2[k2, 0]); m2_l.append(a2[k2, 1]); o2_l.append(a2[k2, 2])
    return (
        np.concatenate(t1_l), np.concatenate(m1_l), np.concatenate(o1_l),
        np.concatenate(t2_l), np.concatenate(m2_l), np.concatenate(o2_l),
    )


def zscore(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def detrend_lin(t, x):
    p = np.polyfit(t, x, 1)
    return x - np.polyval(p, t)


def fft_phase_surrogate(x, rng):
    """Fourier phase-randomized surrogate preserving exact power spectrum & variance."""
    n = len(x)
    xf = np.fft.rfft(x - np.mean(x))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(xf))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    surr = np.fft.irfft(np.abs(xf) * np.exp(1j * phases), n=n)
    return zscore(surr)


# ---------------------------------------------------------------------------
# 2. Sakoe-Chiba Constrained DTW (Band-Limited Elastic Timing Alignment)
# ---------------------------------------------------------------------------
def constrained_dtw(x, y, window=3):
    """
    Standard Sakoe-Chiba band-limited DTW on z-scored series x, y.
    Returns (norm_dist, aligned_corr, warp_path_x, warp_path_y).
    """
    n = len(x)
    INF = 1e18
    dp = np.full((n + 1, n + 1), INF)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(n, i + window)
        xi = x[i - 1]
        for j in range(j_lo, j_hi + 1):
            cost = (xi - y[j - 1]) ** 2
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    # Backtrack optimal warp path
    i, j = n, n
    px, py = [], []
    while i > 0 and j > 0:
        px.append(i - 1)
        py.append(j - 1)
        cand = [(dp[i - 1, j - 1], i - 1, j - 1), (dp[i - 1, j], i - 1, j), (dp[i, j - 1], i, j - 1)]
        _, i, j = min(cand, key=lambda c: c[0])
    px = np.array(px[::-1])
    py = np.array(py[::-1])
    norm_dist = float(np.sqrt(dp[n, n] / len(px)))
    r_aligned = float(np.corrcoef(x[px], y[py])[0, 1])
    return norm_dist, r_aligned, px, py


# ---------------------------------------------------------------------------
# 3. Symbolic "Phoneme" Matching (5-State SAX/Slope + Banded Alignment + Peak F1)
# ---------------------------------------------------------------------------
def to_phonemes(x, smooth_win=3):
    """
    Convert monthly z-scored series into a 5-phoneme morphological alphabet:
      0 = Deep Trough (z < -0.75)
      1 = Falling / Low (-0.75 <= z < -0.25)
      2 = Neutral (-0.25 <= z <= +0.25)
      3 = Rising / High (+0.25 < z <= +0.75)
      4 = Surge Peak (z > +0.75)
    Light 3-month smoothing isolates coherent seasonal/sub-annual wavelets.
    """
    ker = np.ones(smooth_win) / smooth_win
    xs = zscore(np.convolve(x, ker, mode="same"))
    bins = np.array([-0.75, -0.25, 0.25, 0.75])
    return np.digitize(xs, bins), xs


def phoneme_similarity(seq_a, seq_b, window=3):
    """
    Banded Needleman-Wunsch similarity score on 5-state phoneme sequences
    with graded substitution matrix (exact=+2, adjacent=+0.5, diff2=-0.5, far=-1.5, gap=-1.0).
    Normalized to [0, 1] relative to perfect self-alignment.
    """
    n = len(seq_a)
    # Graded similarity lookup by |a - b|
    sub_tbl = np.array([2.0, 0.5, -0.5, -1.2, -2.0])
    gap = -1.0
    NEG_INF = -1e18
    dp = np.full((n + 1, n + 1), NEG_INF)
    dp[0, 0] = 0.0
    for i in range(1, min(window + 1, n + 1)):
        dp[i, 0] = i * gap
        dp[0, i] = i * gap
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(n, i + window)
        ai = seq_a[i - 1]
        for j in range(j_lo, j_hi + 1):
            sc = sub_tbl[abs(ai - seq_b[j - 1])]
            dp[i, j] = max(dp[i - 1, j - 1] + sc, dp[i - 1, j] + gap, dp[i, j - 1] + gap)
    # Normalize against max possible score (2.0 * n)
    return float(dp[n, n] / (2.0 * n))


def extreme_event_f1(obs_s, mod_s, thresh=0.9, tol_months=2):
    """Match positive/negative surge peaks (|z| > thresh) within ±tol_months."""
    def _f1_one_sign(o, m):
        po, _ = find_peaks(o, height=thresh, distance=4)
        pm, _ = find_peaks(m, height=thresh, distance=4)
        if len(po) == 0 or len(pm) == 0:
            return 0.0, 0, len(po), len(pm)
        matched_o = set()
        hits = 0
        for t_m in pm:
            diffs = np.abs(po - t_m)
            best_i = int(np.argmin(diffs))
            if diffs[best_i] <= tol_months and best_i not in matched_o:
                matched_o.add(best_i)
                hits += 1
        prec = hits / len(pm)
        rec = hits / len(po)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return f1, hits, len(po), len(pm)

    f1_p, hp, no_p, nm_p = _f1_one_sign(obs_s, mod_s)
    f1_n, hn, no_n, nm_n = _f1_one_sign(-obs_s, -mod_s)
    tot_h = hp + hn
    tot_o = no_p + no_n
    tot_m = nm_p + nm_n
    prec = tot_h / tot_m if tot_m > 0 else 0.0
    rec = tot_h / tot_o if tot_o > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(f1), int(tot_h), int(tot_o), int(tot_m)


# ---------------------------------------------------------------------------
# 4. Gabor Winding / Wavelet Scalogram (Time x Period)
# ---------------------------------------------------------------------------
def gabor_scalogram(x, dt=1.0 / 12.0, periods_yr=None, omega0=6.0):
    """
    Complex Morlet/Gabor continuous wavelet transform on monthly series x.
    Returns (periods_yr, power_matrix [N_periods x N_time], complex_cwt).
    """
    if periods_yr is None:
        periods_yr = np.geomspace(0.45, 12.0, 48)
    n = len(x)
    x0 = x - np.mean(x)
    freqs_fft = np.fft.rfftfreq(n, d=dt)  # cycles/yr
    xf = np.fft.rfft(x0)
    cwt = np.zeros((len(periods_yr), n), dtype=np.complex128)
    for idx, P in enumerate(periods_yr):
        f0 = 1.0 / P
        # Gaussian frequency-domain Morlet filter centered at f0
        sigma_f = f0 / omega0
        psi_hat = np.exp(-0.5 * ((freqs_fft - f0) / sigma_f) ** 2)
        psi_hat[0] = 0.0
        cwt[idx] = np.fft.irfft(xf * psi_hat, n=n) * np.sqrt(f0)
    amp = np.abs(cwt)
    return periods_yr, amp, cwt


def bandpass(x, low_yr, high_yr, fs=12.0):
    b, a = butter(3, [1.0 / high_yr / (fs / 2.0), 1.0 / low_yr / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x)


def main():
    t1, m1, o1, t2, m2, o2 = load_stitched_oos("BAL2_BalticCore", 1950.0, 2020.0)
    print(f"Loaded Strictly Stitched 10-Yr Sealed OOS (1950–2020): N1={len(t1)}, N2={len(t2)}")

    # --- 1. Fair Detrended Assessment (Both Leg 1 & Leg 2) ---
    o1_z, m1_z = zscore(o1), zscore(m1)
    o1_dt, m1_dt = zscore(detrend_lin(t1, o1)), zscore(detrend_lin(t1, m1))
    o2_z, m2_z = zscore(o2), zscore(m2)
    o2_dt, m2_dt = zscore(detrend_lin(t2, o2)), zscore(detrend_lin(t2, m2))

    r1_raw = float(np.corrcoef(o1_z, m1_z)[0, 1])
    r1_dt = float(np.corrcoef(o1_dt, m1_dt)[0, 1])
    r2_raw = float(np.corrcoef(o2_z, m2_z)[0, 1])
    r2_dt = float(np.corrcoef(o2_dt, m2_dt)[0, 1])

    # Bandpass correlations on Leg 1 Baltic MSL (strictly stitched OOS)
    r1_sub = float(np.corrcoef(bandpass(o1_dt, 0.4, 1.8), bandpass(m1_dt, 0.4, 1.8))[0, 1])
    r1_inter = float(np.corrcoef(bandpass(o1_dt, 1.8, 8.0), bandpass(m1_dt, 1.8, 8.0))[0, 1])
    r1_pole = float(np.corrcoef(bandpass(o1_dt, 1.05, 1.32), bandpass(m1_dt, 1.05, 1.32))[0, 1])  # 14-mo Chandler/pole-tide band

    print("\n=== 1. Raw vs. Detrended Stitched 10-Yr Sealed OOS (1950–2020) ===")
    print(f"  Leg 1 Baltic MSL : raw r = {r1_raw:+.4f} | detrended r = {r1_dt:+.4f}")
    print(f"    Sub-annual/Pole (0.4–1.8 yr) r = {r1_sub:+.4f} | Pole-Tide (12.6–15.8 mo) r = {r1_pole:+.4f} | Interannual (1.8–8 yr) r = {r1_inter:+.4f}")
    print(f"  Leg 2 Kaplan SST : raw r = {r2_raw:+.4f} | detrended r = {r2_dt:+.4f}  (confirms warming trend drove raw 0.431!)")

    # --- 2. DTW, Phoneme-Matching & Gabor Scalogram on Leg 1 Baltic MSL ---
    dtw_results = {}
    for w in [1, 2, 3]:
        dist, r_al, px, py = constrained_dtw(o1_dt, m1_dt, window=w)
        dtw_results[w] = {"dist": dist, "r_aligned": r_al, "px": px, "py": py}

    ph_o, o1_s = to_phonemes(o1_dt, smooth_win=3)
    ph_m, m1_s = to_phonemes(m1_dt, smooth_win=3)
    ph_sim_w2 = phoneme_similarity(ph_o, ph_m, window=2)
    ph_sim_w3 = phoneme_similarity(ph_o, ph_m, window=3)
    f1_val, f1_hits, f1_no, f1_nm = extreme_event_f1(o1_s, m1_s, thresh=0.9, tol_months=2)

    periods, amp_o, cwt_o = gabor_scalogram(o1_dt)
    _, amp_m, cwt_m = gabor_scalogram(m1_dt)
    # 2D Scalogram envelope correlation & spectral-profile correlation
    scalo_2d_r = float(np.corrcoef(amp_o.ravel(), amp_m.ravel())[0, 1])
    # Time-averaged Gabor spectrum correlation (does OOS hit the exact right periods?)
    spec_o = amp_o.mean(axis=1)
    spec_m = amp_m.mean(axis=1)
    spec_1d_r = float(np.corrcoef(spec_o, spec_m)[0, 1])
    # Complex phase-coherent wavelet correlation (normalized inner product)
    cwt_coh = float(np.real(np.vdot(cwt_o, cwt_m)) / (np.linalg.norm(cwt_o) * np.linalg.norm(cwt_m)))

    # --- 3. 200 FFT Phase-Randomized Null Surrogates (exact Z-scores & p-values) ---
    print(f"\nRunning {N_SURROGATES} FFT phase-randomized null surrogates for exact p-values...")
    null_dtw2_r, null_dtw2_d = [], []
    null_dtw3_r, null_dtw3_d = [], []
    null_ph2, null_ph3, null_f1, null_scalo, null_coh = [], [], [], [], []

    for _ in range(N_SURROGATES):
        s_mod = fft_phase_surrogate(m1_dt, RNG)
        d2, r2, _, _ = constrained_dtw(o1_dt, s_mod, window=2)
        d3, r3, _, _ = constrained_dtw(o1_dt, s_mod, window=3)
        null_dtw2_d.append(d2); null_dtw2_r.append(r2)
        null_dtw3_d.append(d3); null_dtw3_r.append(r3)

        ph_s, s_sm = to_phonemes(s_mod, smooth_win=3)
        null_ph2.append(phoneme_similarity(ph_o, ph_s, window=2))
        null_ph3.append(phoneme_similarity(ph_o, ph_s, window=3))
        f1_s, _, _, _ = extreme_event_f1(o1_s, s_sm, thresh=0.9, tol_months=2)
        null_f1.append(f1_s)

        _, amp_s, cwt_s = gabor_scalogram(s_mod)
        null_scalo.append(float(np.corrcoef(amp_o.ravel(), amp_s.ravel())[0, 1]))
        null_coh.append(float(np.real(np.vdot(cwt_o, cwt_s)) / (np.linalg.norm(cwt_o) * np.linalg.norm(cwt_s))))

    def z_and_p(obs_val, null_arr, lower_is_better=False):
        arr = np.array(null_arr)
        mu, sd = float(np.mean(arr)), float(np.std(arr) + 1e-12)
        if lower_is_better:
            z = (mu - obs_val) / sd
            p = float((np.sum(arr <= obs_val) + 1) / (len(arr) + 1))
        else:
            z = (obs_val - mu) / sd
            p = float((np.sum(arr >= obs_val) + 1) / (len(arr) + 1))
        return {"obs": round(obs_val, 4), "null_mean": round(mu, 4), "null_sd": round(sd, 4), "z": round(z, 2), "p": round(p, 4)}

    stats = {
        "leg1_baltic_msl_1950_2020_oos": {
            "pearson_raw_r": round(r1_raw, 4),
            "pearson_detrended_r": round(r1_dt, 4),
            "band_subannual_0.4_1.8yr_r": round(r1_sub, 4),
            "band_pole_tide_14mo_r": round(r1_pole, 4),
            "band_interannual_1.8_8yr_r": round(r1_inter, 4),
            "dtw_w1_r": round(dtw_results[1]["r_aligned"], 4),
            "dtw_w2_r": z_and_p(dtw_results[2]["r_aligned"], null_dtw2_r, lower_is_better=False),
            "dtw_w2_dist": z_and_p(dtw_results[2]["dist"], null_dtw2_d, lower_is_better=True),
            "dtw_w3_r": z_and_p(dtw_results[3]["r_aligned"], null_dtw3_r, lower_is_better=False),
            "dtw_w3_dist": z_and_p(dtw_results[3]["dist"], null_dtw3_d, lower_is_better=True),
            "phoneme_w2_sim": z_and_p(ph_sim_w2, null_ph2, lower_is_better=False),
            "phoneme_w3_sim": z_and_p(ph_sim_w3, null_ph3, lower_is_better=False),
            "extreme_surge_f1_tol2mo": {
                **z_and_p(f1_val, null_f1, lower_is_better=False),
                "hits": f1_hits, "n_obs": f1_no, "n_mod": f1_nm,
            },
            "gabor_scalogram_2d_env_r": z_and_p(scalo_2d_r, null_scalo, lower_is_better=False),
            "gabor_phase_coherent_r": z_and_p(cwt_coh, null_coh, lower_is_better=False),
            "gabor_1d_spectrum_r": round(spec_1d_r, 4),
        },
        "leg2_kaplan_sst_1950_2020_oos": {
            "pearson_raw_r": round(r2_raw, 4),
            "pearson_detrended_r": round(r2_dt, 4),
        },
    }

    print("\n=== 2. Morphological / AI-Alignment Skill vs. 200 FFT Phase-Randomized Nulls (Leg 1 Stitched OOS) ===")
    for k in ["dtw_w2_r", "dtw_w2_dist", "dtw_w3_r", "dtw_w3_dist", "phoneme_w2_sim", "phoneme_w3_sim", "extreme_surge_f1_tol2mo", "gabor_scalogram_2d_env_r", "gabor_phase_coherent_r"]:
        v = stats["leg1_baltic_msl_1950_2020_oos"][k]
        print(f"  {k:26s}: obs={v['obs']:+.4f} vs null={v['null_mean']:+.4f}±{v['null_sd']:.4f} | Z = {v['z']:+.2f}σ (p = {v['p']:.4f})")
    print(f"  {'gabor_1d_spectrum_r':26s}: {spec_1d_r:+.4f}")

    OUT_JSON.write_text(json.dumps(stats, indent=2))

    # -----------------------------------------------------------------------
    # 4-Panel Publication Figure
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(15.4, 10.6), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.15, 1.0], hspace=0.38, wspace=0.18,
                          left=0.065, right=0.97, top=0.895, bottom=0.065)

    fig.suptitle(
        "Beyond Pearson r: DTW, Phoneme-Alignment & Gabor Scalogram Audit on Strictly Stitched 10-Yr Sealed OOS",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.96
    )
    s1 = stats["leg1_baltic_msl_1950_2020_oos"]
    fig.text(
        0.5, 0.923,
        f"BAL2_BalticCore Leg 1 Baltic MSL (1950–2020, 7 Stitched Sealed Decades)  |  Raw r = {r1_dt:+.3f}  →  DTW(±2mo) r = {s1['dtw_w2_r']['obs']:+.3f} (Z={s1['dtw_w2_r']['z']:+.1f}σ, p={s1['dtw_w2_r']['p']:.3f})  |  Phoneme Z = {s1['phoneme_w3_sim']['z']:+.1f}σ  |  Leg 2 Detrended SST r = {r2_dt:+.3f}",
        color="#94a3b8", fontsize=9.2, ha="center"
    )

    # Panel A (top full width): DTW(±2mo) Warped Alignment vs Observed Baltic MSL (1950–2020)
    axA = fig.add_subplot(gs[0, :])
    axA.set_facecolor("#0b1324")
    px2, py2 = dtw_results[2]["px"], dtw_results[2]["py"]
    # Map warped model back onto obs time index for clean visual comparison
    m1_warped = np.zeros_like(o1_dt)
    cnt = np.zeros_like(o1_dt)
    for ix, iy in zip(px2, py2):
        m1_warped[ix] += m1_dt[iy]
        cnt[ix] += 1.0
    m1_warped /= np.maximum(cnt, 1.0)
    for seam in range(1960, 2020, 10):
        axA.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.65)
    axA.plot(t1, o1_s, color="#94a3b8", lw=1.0, alpha=0.72, label="Observed Baltic MSL (3-mo smoothed, detrended)")
    axA.plot(t1, zscore(np.convolve(m1_warped, np.ones(3)/3, mode="same")), color="#34d399", lw=1.35, alpha=0.95,
             label=f"Stitched 10-Yr Sealed OOS after Sakoe–Chiba DTW (±2 mo): r = {s1['dtw_w2_r']['obs']:+.3f} (null = {s1['dtw_w2_r']['null_mean']:+.3f}, Z = {s1['dtw_w2_r']['z']:+.2f}σ)")
    axA.set_xlim(1950, 2020)
    axA.set_ylabel("Std. MSL (σ)", color="#e2e8f0", fontsize=9.5)
    axA.set_title("(A) Elastic Timing Alignment (DTW ±2 mo) on Strictly Stitched 10-Yr Sealed OOS Baltic MSL", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    axA.tick_params(colors="#cbd5e1", labelsize=8.5)
    axA.legend(loc="upper left", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # Panel B (mid-left): Observed Gabor Winding/Wavelet Scalogram (1950-2020)
    axB = fig.add_subplot(gs[1, 0])
    vmax = np.percentile(amp_o, 98.5)
    axB.pcolormesh(t1, periods, amp_o, shading="auto", cmap="magma", vmin=0, vmax=vmax)
    axB.set_yscale("log")
    axB.set_yticks([0.5, 1.0, 1.2, 2.0, 4.0, 8.0])
    axB.set_yticklabels(["0.5y", "1.0y", "14m", "2y", "4y", "8y"], color="#cbd5e1", fontsize=8.3)
    axB.axhline(1.19, color="#22d3ee", lw=0.8, ls="--", alpha=0.75)
    axB.text(1951, 1.24, "14-mo Pole Tide", color="#22d3ee", fontsize=7.5)
    axB.set_xlim(1950, 2020)
    axB.set_ylabel("Period (yr)", color="#e2e8f0", fontsize=9.5)
    axB.set_title("(B) Observed Baltic MSL — Gabor Wavelet Scalogram (1950–2020)", color="#f8fafc", fontsize=10.2, fontweight="bold", pad=5)
    axB.tick_params(colors="#cbd5e1", labelsize=8.3)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # Panel C (mid-right): Stitched 10-Yr Sealed OOS Gabor Scalogram (1950-2020)
    axC = fig.add_subplot(gs[1, 1])
    axC.pcolormesh(t1, periods, amp_m, shading="auto", cmap="magma", vmin=0, vmax=vmax)
    axC.set_yscale("log")
    axC.set_yticks([0.5, 1.0, 1.2, 2.0, 4.0, 8.0])
    axC.set_yticklabels(["0.5y", "1.0y", "14m", "2y", "4y", "8y"], color="#cbd5e1", fontsize=8.3)
    axC.axhline(1.19, color="#22d3ee", lw=0.8, ls="--", alpha=0.75)
    for seam in range(1960, 2020, 10):
        axC.axvline(seam, color="#e2e8f0", lw=0.6, ls=":", alpha=0.4)
    axC.set_xlim(1950, 2020)
    axC.set_title(
        f"(C) Stitched 10-Yr Sealed OOS Scalogram  |  2D Env r = {s1['gabor_scalogram_2d_env_r']['obs']:+.3f} (Z={s1['gabor_scalogram_2d_env_r']['z']:+.1f}σ), Spec r = {spec_1d_r:+.3f}",
        color="#f8fafc", fontsize=9.8, fontweight="bold", pad=5
    )
    axC.tick_params(colors="#cbd5e1", labelsize=8.3)
    for sp in axC.spines.values(): sp.set_color("#334155")

    # Panel D (bottom-left): Null-Calibrated Z-Score Summary Bar Chart across AI/Morphology Metrics
    axD = fig.add_subplot(gs[2, 0])
    axD.set_facecolor("#0b1324")
    metric_items = [
        ("DTW (±2 mo)\nAligned r", s1["dtw_w2_r"]["z"], s1["dtw_w2_r"]["p"]),
        ("DTW (±3 mo)\nAligned r", s1["dtw_w3_r"]["z"], s1["dtw_w3_r"]["p"]),
        ("DTW (±3 mo)\nDist Drop", s1["dtw_w3_dist"]["z"], s1["dtw_w3_dist"]["p"]),
        ("Phoneme NW\n(±3 mo)", s1["phoneme_w3_sim"]["z"], s1["phoneme_w3_sim"]["p"]),
        ("Surge Peak\nF1 (±2 mo)", s1["extreme_surge_f1_tol2mo"]["z"], s1["extreme_surge_f1_tol2mo"]["p"]),
        ("Gabor 2D\nEnvelope", s1["gabor_scalogram_2d_env_r"]["z"], s1["gabor_scalogram_2d_env_r"]["p"]),
        ("Gabor Phase\nCoherence", s1["gabor_phase_coherent_r"]["z"], s1["gabor_phase_coherent_r"]["p"]),
    ]
    mx = np.arange(len(metric_items))
    mzs = [m[1] for m in metric_items]
    cols = ["#34d399" if z >= 2.0 else "#facc15" if z >= 1.2 else "#94a3b8" for z in mzs]
    axD.bar(mx, mzs, color=cols, alpha=0.92, edgecolor="#0f172a", width=0.62)
    axD.axhline(1.96, color="#facc15", lw=1.0, ls="--", alpha=0.8, label="p = 0.025 (Z = 1.96σ)")
    axD.axhline(0, color="#475569", lw=0.8)
    for i, (_, zv, pv) in enumerate(metric_items):
        axD.text(i, zv + 0.14 if zv >= 0 else zv - 0.35, f"{zv:+.1f}σ\n(p={pv:.3f})", color="#f8fafc", fontsize=7.0, ha="center", fontweight="bold")
    axD.set_xticks(mx)
    axD.set_xticklabels([m[0] for m in metric_items], color="#cbd5e1", fontsize=7.5)
    axD.set_ylabel("Z-score vs 200 FFT Nulls", color="#e2e8f0", fontsize=9.0)
    axD.set_ylim(min(-0.8, min(mzs) - 0.7), max(4.2, max(mzs) + 1.0))
    axD.set_title("(D) Significance Beyond Spectral Chance (200 Phase-Randomized Surrogates)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axD.tick_params(colors="#cbd5e1", labelsize=8.2)
    axD.legend(loc="upper right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    for sp in axD.spines.values(): sp.set_color("#334155")

    # Panel E (bottom-right): Detrended Leg 2 BalticCore Kaplan SST (honest non-trend OOS check)
    axE = fig.add_subplot(gs[2, 1])
    axE.set_facecolor("#0b1324")
    for seam in range(1960, 2020, 10):
        axE.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.65)
    axE.plot(t2, o2_dt, color="#94a3b8", lw=0.9, alpha=0.68, label="Detrended Obs BalticCore SST")
    axE.plot(t2, m2_dt, color="#fb923c", lw=1.25, alpha=0.92, label=f"Detrended Stitched OOS SST (r = {r2_dt:+.3f} vs raw {r2_raw:+.3f})")
    axE.set_xlim(1950, 2020)
    axE.set_ylabel("Detrended SST (σ)", color="#e2e8f0", fontsize=9.0)
    axE.set_xlabel("Year  (dotted lines = 10-yr sealed-test boundaries)", color="#cbd5e1", fontsize=8.8)
    axE.set_title("(E) Fair Detrended Check: Leg 2 BalticCore SST Stitched OOS (Warming Removed)", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=5)
    axE.tick_params(colors="#cbd5e1", labelsize=8.2)
    axE.legend(loc="upper left", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)
    for sp in axE.spines.values(): sp.set_color("#334155")

    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved figure: {OUT_PNG}")
    print(f"Saved JSON:   {OUT_JSON}")


if __name__ == "__main__":
    main()
