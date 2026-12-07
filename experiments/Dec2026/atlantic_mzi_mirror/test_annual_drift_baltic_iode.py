#!/usr/bin/env python3
"""
Near-Annual Spectral Split, Carrier Phase Drift & MZI Mirror Degradation Test
on Baltic MSL (baltic_3pt_na.dat, stockholm.dat) and IODE (iode.dat) vs. NINO3.4
================================================================================
1. High-resolution zoom around the annual carrier (0.94 - 1.06 cpy) to identify
   secondary near-annual peaks (e.g. 0.990 - 1.015 cpy).
2. Sliding 40-yr complex demodulation at 1.000 cpy to measure seasonal phase drift
   d(phi_ann)/dt (in days/century) and amplitude evolution across 1880-2025.
3. Compares full-record MZI mirror symmetry (C_wh, r_wh) vs. epoch-averaged
   (40-yr) MZI mirror symmetry and phase-de-drifted MZI mirror symmetry to test
   directly whether slow seasonal drift degrades mirror symmetry!
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
OUT_DIR = ROOT / "atlantic_mzi_mirror"
YEAR_TROP = 365.24219


def whitened_c_wh(t, y, f0=1.0, fmax_df=0.88):
    y0 = y - np.polyval(np.polyfit(t, y, 1), t)
    n = len(y0)
    nfft = 1 << int(np.ceil(np.log2(n * 8)))
    w = np.hanning(n)
    Y = np.fft.rfft(y0 * w, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / 12.0)
    win = max(15, int(0.15 / (freqs[1] - freqs[0])) | 1)
    logP = np.log10(np.abs(Y) ** 2 + 1e-12)
    med = median_filter(logP, size=win)
    snr_log = logP - med
    Y_wh = Y / np.sqrt(10 ** med + 1e-12)
    df_grid = np.arange(0.05, fmax_df, 1.0 / (t[-1] - t[0]))

    def eval_at(fc):
        sm = np.interp(fc - df_grid, freqs, snr_log)
        sp = np.interp(fc + df_grid, freqs, snr_log)
        r_wh = float(np.corrcoef(sm, sp)[0, 1])
        xm = np.interp(fc - df_grid, freqs, Y_wh.real) + 1j * np.interp(fc - df_grid, freqs, Y_wh.imag)
        xp = np.interp(fc + df_grid, freqs, Y_wh.real) + 1j * np.interp(fc + df_grid, freqs, Y_wh.imag)
        c_wh = float(np.abs(np.sum(xm * xp)) / (np.sqrt(np.sum(np.abs(xm) ** 2) * np.sum(np.abs(xp) ** 2)) + 1e-12))
        return r_wh, c_wh

    r0, c0 = eval_at(f0)
    # Null from off-carrier frequencies
    f_null = np.concatenate([np.linspace(1.35, 1.85, 40), np.linspace(2.25, 2.75, 40)])
    rn, cn = zip(*[eval_at(fn) for fn in f_null])
    z_r = (r0 - np.mean(rn)) / (np.std(rn) + 1e-9)
    z_c = (c0 - np.mean(cn)) / (np.std(cn) + 1e-9)
    return r0, float(z_r), c0, float(z_c)


def analyze_drift(name, path):
    a = np.loadtxt(path)
    t, y = a[:, 0], a[:, 1]
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    y = y / np.std(y)
    n = len(y)

    # 1. High-res zoom around 1.0 cpy (0.94 - 1.06 cpy)
    f_zoom = np.linspace(0.94, 1.06, 601)
    w = np.hanning(n)
    ang = -2.0 * np.pi * np.outer(f_zoom, t - t[0])
    Xz = (np.cos(ang) + 1j * np.sin(ang)) @ (y * w)
    Pz = np.abs(Xz) ** 2
    # Normalize by median PSD over 0.1..2.0 cpy
    P_all = np.abs(np.fft.rfft(y * w)) ** 2
    norm = float(np.median(P_all[10:]))
    snr_z = Pz / norm

    # Find local peaks in 0.94..1.06 cpy
    peaks = []
    for i in range(1, len(f_zoom) - 1):
        if snr_z[i] > snr_z[i - 1] and snr_z[i] > snr_z[i + 1] and snr_z[i] > 3.0:
            dY_eq = YEAR_TROP * (1.0 / f_zoom[i] - 1.0)
            peaks.append({"freq_cpy": round(float(f_zoom[i]), 5), "dY_days": round(float(dY_eq), 3), "SNR": round(float(snr_z[i]), 2)})
    peaks = sorted(peaks, key=lambda x: -x["SNR"])[:6]

    # 2. Sliding 40-yr complex demodulation at 1.000 cpy AND 2.000 cpy (for IODE!)
    centers = np.arange(int(t[0]) + 20, int(t[-1]) - 19, 5.0)
    ph1_days, amp1, ep_cwh, ep_zc = [], [], [], []
    for tc in centers:
        m = (t >= tc - 20.0) & (t < tc + 20.0)
        tt, yy = t[m], y[m]
        ww = np.hanning(len(yy))
        z1 = np.sum(yy * ww * np.exp(-2j * np.pi * 1.0 * tt)) / np.sum(ww)
        # Convert phase angle to peak day-of-year (rad -> days)
        ph1_days.append(float(-np.angle(z1)))  # unwrap in radians first
        amp1.append(float(2.0 * np.abs(z1)))
        _, _, cw_e, zc_e = whitened_c_wh(tt, yy, f0=1.0)
        ep_cwh.append(cw_e); ep_zc.append(zc_e)

    ph1_unw = np.unwrap(ph1_days) * (YEAR_TROP / (2.0 * np.pi))
    ph1_unw = ph1_unw - ph1_unw[0]  # relative drift in days since first epoch
    slope_days_per_cent = float(np.polyfit(centers, ph1_unw, 1)[0] * 100.0)
    # Equivalent dY from drift slope: if phase advances by S days/century -> dY = -S/100 days/yr!
    dY_from_drift = -slope_days_per_cent / 100.0

    # 3. Full-record MZI mirror vs. YEAR scan ([-2, +2] d) AND de-drifted time-axis test!
    r0, zr0, c0, zc0 = whitened_c_wh(t, y, f0=1.0)
    dY_scan = np.linspace(-2.0, 2.0, 81)
    c_sc = [whitened_c_wh(t, y, f0=YEAR_TROP / (YEAR_TROP + dY))[2] for dY in dY_scan]
    ib = int(np.argmax(c_sc))
    best_dY = float(dY_scan[ib])
    _, _, cb, zcb = whitened_c_wh(t, y, f0=YEAR_TROP / (YEAR_TROP + best_dY))

    # Also test 2.0 cpy (semi-annual) mirror symmetry for IODE!
    r2, zr2, c2, zc2 = whitened_c_wh(t, y, f0=2.0, fmax_df=0.88)

    # De-drift test: evaluate MZI mirror at the drift-implied carrier f0_drift!
    f0_drift = YEAR_TROP / (YEAR_TROP + dY_from_drift)
    rd, zrd, cd, zcd = whitened_c_wh(t, y, f0=f0_drift)

    print(f"\n================ {name} ({t[0]:.1f}-{t[-1]:.1f}) ================")
    print("  Top near-annual peaks (0.94-1.06 cpy):")
    for pk in peaks[:5]:
        print(f"    f = {pk['freq_cpy']:.5f} cpy  (dY = {pk['dY_days']:+6.2f} d)  SNR = {pk['SNR']:6.1f}x")
    print(f"  40-yr sliding annual phase drift: {slope_days_per_cent:+6.1f} days/century (implied dY = {dY_from_drift:+.3f} d/yr)")
    print(f"  Full-record 1.0 cpy MZI:          C_wh = {c0:+.4f} ({zc0:+.2f}σ) | r_wh = {r0:+.4f} ({zr0:+.2f}σ)")
    print(f"  At drift-implied dY={dY_from_drift:+.3f}d:    C_wh = {cd:+.4f} ({zcd:+.2f}σ) | r_wh = {rd:+.4f} ({zrd:+.2f}σ)")
    print(f"  Best dY in [-2,+2]d ({best_dY:+.2f}d):     C_wh = {cb:+.4f} ({zcb:+.2f}σ)")
    print(f"  Mean 40-yr epoch C_wh (short-win): {np.mean(ep_cwh):+.4f} (mean Z = {np.mean(ep_zc):+.2f}σ, max Z = {np.max(ep_zc):+.2f}σ)")
    print(f"  2.0 cpy (semi-annual) MZI:        C_wh = {c2:+.4f} ({zc2:+.2f}σ) | r_wh = {r2:+.4f} ({zr2:+.2f}σ)")

    return {
        "peaks_near_annual": peaks,
        "drift_days_per_century": round(slope_days_per_cent, 2),
        "dY_from_drift": round(dY_from_drift, 4),
        "full_1cpy": {"r_wh": round(r0, 4), "Z_r": round(zr0, 2), "C_wh": round(c0, 4), "Z_c": round(zc0, 2)},
        "at_drift_dY": {"r_wh": round(rd, 4), "Z_r": round(zrd, 2), "C_wh": round(cd, 4), "Z_c": round(zcd, 2)},
        "best_dY_scan": {"dY": round(best_dY, 3), "C_wh": round(cb, 4), "Z_c": round(zcb, 2)},
        "epoch40_mean_C_wh": round(float(np.mean(ep_cwh)), 4),
        "epoch40_mean_Z_c": round(float(np.mean(ep_zc)), 2),
        "full_2cpy": {"r_wh": round(r2, 4), "Z_r": round(zr2, 2), "C_wh": round(c2, 4), "Z_c": round(zc2, 2)},
        "f_zoom": f_zoom.tolist(), "snr_zoom": snr_z.tolist(),
        "centers": centers.tolist(), "ph1_drift_days": ph1_unw.tolist(),
        "amp1": amp1, "ep_zc": ep_zc,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    for nm, p in [
        ("BALTIC_3PT_NA", ROOT / "data/baltic_3pt_na.dat"),
        ("STOCKHOLM",     ROOT / "baltic_gauges4/stockholm.dat"),
        ("IODE",          ROOT / "iode/iode.dat"),
        ("NINO34_REF",    ROOT / "enso_mzi_decoder/eq5_pure_cold_eval/EQ5_A626_CAL_2000/nino34.dat"),
    ]:
        res[nm] = analyze_drift(nm, p)
    (OUT_DIR / "annual_drift_baltic_iode.json").write_text(json.dumps(res, indent=2))
    print("\nSaved annual_drift_baltic_iode.json")


if __name__ == "__main__":
    main()
