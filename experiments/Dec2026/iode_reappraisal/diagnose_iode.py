#!/usr/bin/env python3
"""Diagnose IODE trend vs. detrended/fast erratic variance, prior model breakdown,
and high-resolution spectral / MZI structure of detrended IODE."""
import json
import os
import numpy as np
from scipy.signal import butter, filtfilt, medfilt

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/paul/gemini/gem-lte-core"
IODE_PATH = os.path.join(ROOT, "experiments/Dec2026/iode/iode.dat")
IODW_PATH = os.path.join(ROOT, "experiments/Dec2026/data/iodw.dat")
DMI_PATH  = os.path.join(ROOT, "experiments/Dec2026/data/dmi_west_minus_east.dat")


def load_dat(path):
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 1]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_poly(t, y, deg=1):
    c = np.polyfit(t, y, deg)
    tr = np.polyval(c, t)
    return y - tr, tr, c


def highpass(y, cutoff_yr=8.0, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="high")
    return filtfilt(b, a, y)


def lowpass(y, cutoff_yr=8.0, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="low")
    return filtfilt(b, a, y)


def smooth9(y):
    k = np.ones(9) / 9.0
    return np.convolve(y, k, mode="same")


def psd_snr(t, y, fgrid):
    y0 = y - np.mean(y)
    # DFT on exact time grid
    ang = -2.0 * np.pi * np.outer(fgrid, t - t[0])
    C = (np.cos(ang) + 1j * np.sin(ang)) @ y0 / len(y0)
    P = np.abs(C) ** 2
    snr = P / np.median(P)
    return C, P, snr


def main():
    t, y = load_dat(IODE_PATH)
    y_d1, tr1, c1 = detrend_poly(t, y, 1)
    y_d2, tr2, c2 = detrend_poly(t, y, 2)
    y_hp8 = highpass(y_d1, 8.0)
    y_hp3 = highpass(y_d1, 3.0)
    y_lp8 = lowpass(y_d1, 8.0)

    var_tot = np.var(y)
    var_tr1 = np.var(tr1)
    var_tr2 = np.var(tr2)
    var_d1  = np.var(y_d1)
    var_d2  = np.var(y_d2)
    var_hp8 = np.var(y_hp8)
    var_hp3 = np.var(y_hp3)
    var_lp8 = np.var(y_lp8)

    print("=== 1. IODE (1880-2022) VARIANCE DECOMPOSITION ===")
    print(f"N = {len(t)} ({t[0]:.2f} .. {t[-1]:.2f}), std = {np.std(y):.4f}")
    print(f"Linear trend slope     : {c1[0]*100:+.4f} degC/century -> R(y, lin_trend) = {corr(y, tr1):+.4f}, var_frac = {var_tr1/var_tot*100:.1f}%")
    print(f"Quadratic trend        : R(y, quad_trend) = {corr(y, tr2):+.4f}, var_frac = {var_tr2/var_tot*100:.1f}%")
    print(f"Linear-detrended (y_d1): std = {np.std(y_d1):.4f}, var_frac = {var_d1/var_tot*100:.1f}%")
    print(f"  of which >8yr (LP8)  : var_frac of total = {var_lp8/var_tot*100:.1f}% (of d1 = {var_lp8/var_d1*100:.1f}%)")
    print(f"  of which <8yr (HP8)  : var_frac of total = {var_hp8/var_tot*100:.1f}% (of d1 = {var_hp8/var_d1*100:.1f}%)")
    print(f"  of which <3yr (HP3)  : var_frac of total = {var_hp3/var_tot*100:.1f}% (of d1 = {var_hp3/var_d1*100:.1f}%)")

    # Split by era: 1880-2000 vs 2000-2022
    m_tr = (t >= 1880.0) & (t < 2000.0)
    m_ho = (t >= 2000.0) & (t <= 2022.0)
    print(f"\n1880-2000: std(raw)={np.std(y[m_tr]):.4f}, R(raw, lin_tr)={corr(y[m_tr], tr1[m_tr]):+.4f}")
    print(f"2000-2022: std(raw)={np.std(y[m_ho]):.4f}, R(raw, lin_tr)={corr(y[m_ho], tr1[m_ho]):+.4f}")

    # Seasonal variance profile of detrended IODE (is erratic variance locked to SON/IOD season?)
    mo = np.round((t - np.floor(t)) * 12).astype(int) % 12
    print("\n=== 2. SEASONAL STD PROFILE OF DETRENDED IODE (month 0=Jan .. 11=Dec) ===")
    mo_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    mo_stds = [float(np.std(y_d1[mo == k])) for k in range(12)]
    mo_hp3  = [float(np.std(y_hp3[mo == k])) for k in range(12)]
    for k in range(12):
        bar = "#" * int(mo_stds[k] * 50)
        print(f"  {mo_names[k]}: std(d1)={mo_stds[k]:.3f}, std(hp3)={mo_hp3[k]:.3f}  {bar}")

    # Check prior models if available
    print("\n=== 3. PRIOR MODEL BREAKDOWN (RAW vs DETRENDED vs HP<8yr vs HP<3yr) ===")
    prior_files = [
        ("dLOD PAC5_IODE (HO1960)", os.path.join(ROOT, "experiments/Dec2026/iode/lte_results.csv"), "csv"),
        ("MEEUS_R3_WARM_HO2000 (leg5)", os.path.join(ROOT, "experiments/Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000"), "dir"),
        ("MEEUS_R3_REFINE_HO2000 (leg5)", os.path.join(ROOT, "experiments/Dec2026/indo_pacific_meeus_r3/MEEUS_R3_REFINE_HO2000"), "dir"),
        ("MEEUS_R3_REFINE_TRI9_HO2000 (leg5)", os.path.join(ROOT, "experiments/Dec2026/indo_pacific_meeus_r3/MEEUS_R3_REFINE_TRI9_HO2000"), "dir"),
        ("MEEUS_R3_WARM_HO1960 (leg5)", os.path.join(ROOT, "experiments/Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO1960"), "dir"),
        ("MEEUS_R3_REFINE_HO1960 (leg5)", os.path.join(ROOT, "experiments/Dec2026/indo_pacific_meeus_r3/MEEUS_R3_REFINE_HO1960"), "dir"),
    ]
    prior_summary = {}
    for label, pth, kind in prior_files:
        if kind == "dir":
            cands = [f for f in os.listdir(pth) if "lte_results" in f and f.endswith(".csv")]
            cands.sort()
            csv_path = None
            for f in cands:
                if "5" in f or "iode" in f.lower():
                    csv_path = os.path.join(pth, f)
            if csv_path is None and cands:
                csv_path = os.path.join(pth, cands[-1])
        else:
            csv_path = pth
        if not csv_path or not os.path.exists(csv_path):
            print(f"  {label}: not found")
            continue
        # parse csv: col0=t, col1=model, col2=obs
        rows = []
        with open(csv_path) as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    try:
                        rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                    except ValueError:
                        pass
        arr = np.array(rows)
        if len(arr) < 100:
            print(f"  {label}: too short ({len(arr)})")
            continue
        tm, ym_mod, ym_obs = arr[:, 0], arr[:, 1], arr[:, 2]
        c_obs = corr(np.interp(t, tm, ym_obs), y)
        if c_obs < 0.99:
            print(f"  {label}: CSV obs mismatch (r={c_obs:.3f}, file={os.path.basename(csv_path)})")
            continue
        obs_d1, _, _ = detrend_poly(tm, ym_obs, 1)
        mod_d1, _, _ = detrend_poly(tm, ym_mod, 1)
        obs_hp8 = highpass(obs_d1, 8.0)
        mod_hp8 = highpass(mod_d1, 8.0)
        obs_hp3 = highpass(obs_d1, 3.0)
        mod_hp3 = highpass(mod_d1, 3.0)
        obs_lp8 = lowpass(obs_d1, 8.0)
        mod_lp8 = lowpass(mod_d1, 8.0)

        m1 = (tm >= 1880.0) & (tm < 2000.0)
        m2 = (tm >= 2000.0) & (tm <= 2022.0)
        m60 = (tm >= 1960.0) & (tm <= 1970.0)
        res = {
            "TR_raw": corr(ym_obs[m1], ym_mod[m1]),
            "TR_detr": corr(obs_d1[m1], mod_d1[m1]),
            "TR_lp8": corr(obs_lp8[m1], mod_lp8[m1]),
            "TR_hp8": corr(obs_hp8[m1], mod_hp8[m1]),
            "TR_hp3": corr(obs_hp3[m1], mod_hp3[m1]),
            "HO2000_raw": corr(ym_obs[m2], ym_mod[m2]),
            "HO2000_detr": corr(obs_d1[m2], mod_d1[m2]),
            "HO2000_hp8": corr(obs_hp8[m2], mod_hp8[m2]),
            "HO2000_hp3": corr(obs_hp3[m2], mod_hp3[m2]),
            "HO1960_raw": corr(ym_obs[m60], ym_mod[m60]),
            "HO1960_detr": corr(obs_d1[m60], mod_d1[m60]),
        }
        prior_summary[label] = res
        print(f"  {label}:")
        print(f"    1880-2000: raw={res['TR_raw']:+.4f} | detr={res['TR_detr']:+.4f} | LP>8y={res['TR_lp8']:+.4f} | HP<8y={res['TR_hp8']:+.4f} | HP<3y={res['TR_hp3']:+.4f}")
        print(f"    2000-2022: raw={res['HO2000_raw']:+.4f} | detr={res['HO2000_detr']:+.4f} | HP<8y={res['HO2000_hp8']:+.4f} | HP<3y={res['HO2000_hp3']:+.4f}")

    # 4. Full spectrum of DETRENDED IODE (0.05 to 5.5 cpy) - top peaks!
    fgrid = np.linspace(0.02, 5.5, 10961)  # df = 0.0005 cpy
    C_d1, P_d1, snr_d1 = psd_snr(t, y_d1, fgrid)
    # Find local peaks in 0.04..5.4 cpy
    from scipy.signal import find_peaks
    pks, _ = find_peaks(snr_d1, distance=10, prominence=5.0)
    top_pks = sorted(pks, key=lambda i: snr_d1[i], reverse=True)[:25]
    print("\n=== 4. TOP 25 SPECTRAL PEAKS IN LINEAR-DETRENDED IODE (0.02 - 5.5 cpy) ===")
    top_list = []
    for i in top_pks:
        f = fgrid[i]
        per = 1.0 / f
        # also check mirror about 1.0 cpy and 2.0 cpy
        f_m1 = abs(2.0 - f)
        idx_m1 = int(np.argmin(np.abs(fgrid - f_m1)))
        snr_m1 = snr_d1[idx_m1] if 0.02 <= f_m1 <= 5.5 else 0.0
        print(f"  f = {f:7.4f} cpy (T = {per:7.3f} yr) : SNR = {snr_d1[i]:6.1f}x | mirror@2-f ({f_m1:.4f}): {snr_m1:5.1f}x")
        top_list.append({"f": float(f), "T_yr": float(per), "snr": float(snr_d1[i]), "f_mirror1": float(f_m1), "snr_mirror1": float(snr_m1)})

    # 5. Band-by-band MZI mirror symmetry of DETRENDED IODE
    print("\n=== 5. MZI MIRROR SYMMETRY ON DETRENDED IODE vs RAW IODE ===")
    df = 0.002
    f_lo = np.arange(0.05, 0.95, df)
    for tag, sig in [("RAW", y), ("DETRENDED_LIN", y_d1), ("DETRENDED_QUAD", y_d2), ("HP<8yr", y_hp8), ("HP<3yr", y_hp3)]:
        f_hi = 2.0 - f_lo
        C_lo, P_lo, _ = psd_snr(t, sig, f_lo)
        C_hi, P_hi, _ = psd_snr(t, sig, f_hi)
        # whitened coherent
        lp_lo = np.log(P_lo + 1e-30); lp_lo -= medfilt(lp_lo, 51)
        lp_hi = np.log(P_hi + 1e-30); lp_hi -= medfilt(lp_hi, 51)
        r_wh = corr(lp_lo, lp_hi)
        # coherent complex
        w_lo = np.sqrt(np.exp(lp_lo)) * np.exp(1j * np.angle(C_lo))
        w_hi = np.sqrt(np.exp(lp_hi)) * np.exp(1j * np.angle(C_hi))
        # coherent inner product maximized over strobe phase phi: |sum(w_lo * w_hi)| / ...
        coh = np.abs(np.sum(w_lo * w_hi)) / np.sqrt(np.sum(np.abs(w_lo)**2) * np.sum(np.abs(w_hi)**2))
        phi = 0.5 * np.angle(np.sum(w_lo * w_hi))
        strobe_mo = ((-phi / (2 * np.pi)) % 1.0) * 12.0 + 1.0
        print(f"  {tag:16s}: r_wh = {r_wh:+.4f}, C_wh = {coh:+.4f}, strobe_mo = {strobe_mo:.2f}")

    # 6. Check correlation of detrended IODE with IODW and DMI
    if os.path.exists(IODW_PATH) and os.path.exists(DMI_PATH):
        tw, yw = load_dat(IODW_PATH)
        td, yd = load_dat(DMI_PATH)
        yw_i = np.interp(t, tw, yw)
        yd_i = np.interp(t, td, yd)
        yw_d1, _, _ = detrend_poly(t, yw_i, 1)
        yd_d1, _, _ = detrend_poly(t, yd_i, 1)
        print("\n=== 6. RELATION TO IODW & DMI (1880-2022) ===")
        print(f"  corr(IODE_raw, IODW_raw) = {corr(y, yw_i):+.4f} | detr = {corr(y_d1, yw_d1):+.4f} | HP<3y = {corr(highpass(y_d1,3), highpass(yw_d1,3)):+.4f}")
        print(f"  corr(IODE_raw, DMI_raw)  = {corr(y, yd_i):+.4f} | detr = {corr(y_d1, yd_d1):+.4f} | HP<3y = {corr(highpass(y_d1,3), highpass(yd_d1,3)):+.4f}")

    out = {
        "var_decomp": {
            "var_tot": float(var_tot), "var_tr1_frac": float(var_tr1/var_tot),
            "var_tr2_frac": float(var_tr2/var_tot), "var_d1_frac": float(var_d1/var_tot),
            "var_lp8_of_d1": float(var_lp8/var_d1), "var_hp8_of_d1": float(var_hp8/var_d1),
            "var_hp3_of_d1": float(var_hp3/var_d1),
            "lin_slope_per_cent": float(c1[0]*100),
        },
        "seasonal_std_d1": mo_stds,
        "seasonal_std_hp3": mo_hp3,
        "prior_models": prior_summary,
        "top_peaks_detr": top_list,
    }
    with open(os.path.join(BASE, "iode_diagnostic.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {os.path.join(BASE, 'iode_diagnostic.json')}")


if __name__ == "__main__":
    main()
