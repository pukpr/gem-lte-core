#!/usr/bin/env python3
"""
North Pacific Latitudinal Decomposition (Kaplan SST, 1880-2022)
===============================================================
Decomposes North Pacific SST (20N-65N, the PDO domain) into 4 clean latitude/
longitude sectors to test whether PDO suffers from latitude smearing (like AMO)
and which mid-latitude North Pacific sector bridges Equatorial NINOx to PDO:

  1. NPAC_SUBP (45N-60N, 145E-130W) : Subpolar / Gulf of Alaska (Y_2^1 CW zone!)
  2. NPAC_KOE  (30N-45N, 140E-180E) : Kuroshio-Oyashio Extension (western PDO core)
  3. NPAC_EAST (30N-45N, 180E-120W) : Eastern North Pacific / California Current
  4. NPAC_SUBT (15N-30N, 140E-120W) : Subtropical North Pacific (ENSO bridge)

Tests each sector for:
  - 1.0 cpy & 2.0 cpy spectral mirror symmetry (300 FFT surrogates)
  - CW (0.843 cpy) & 6.37-yr beat SNR
  - Correlation with PDO, NINO3.4, and ground-truth WARM F_LTE(t)
Saves clean .dat files for direct 6-leg / 7-leg enso_opt testing!
"""

import json
import sys
from pathlib import Path
import netCDF4 as nc
import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).parent))
import audit_climate_mirror_symmetry as acm

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
SST_NC = ROOT / "Feb2026/k_sst/sst.mean.anom.nc"
DATA = ROOT / "Dec2026/data"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/npac_lat_bands"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/npac_latitudinal_audit.json"

SECTORS = [
    ("NPAC_SUBP", 45.0, 60.0, 145.0, 230.0),
    ("NPAC_KOE",  30.0, 45.0, 140.0, 180.0),
    ("NPAC_EAST", 30.0, 45.0, 180.0, 240.0),
    ("NPAC_SUBT", 15.0, 30.0, 140.0, 240.0),
]


def bandpass(x, lo_yr, hi_yr, fs=12.0):
    b, a = butter(3, [1.0 / hi_yr / (fs / 2.0), 1.0 / lo_yr / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(str(SST_NC), "r") as ds:
        lats = np.array(ds.variables["lat"][:], dtype=float)
        lons = np.array(ds.variables["lon"][:], dtype=float)
        time_days = np.array(ds.variables["time"][:], dtype=float)
        raw_sst = ds.variables["sst"][:]
        arr = np.ma.filled(raw_sst, np.nan).astype(float)
        arr[np.abs(arr) > 1e5] = np.nan
    # Kaplan time is days since 1800-01-01
    yrs = 1800.0 + time_days / 365.2425
    ok_t = (yrs >= 1880.0) & (yrs <= 2022.5)
    yrs = yrs[ok_t]
    arr = arr[ok_t]  # (T, nlat, nlon)

    # Load PDO and NINO3.4 interpolated to yrs
    pdo_raw = np.loadtxt(DATA / "pdo.dat")
    n34_raw = np.loadtxt(DATA / "nino34.dat")
    pdo = np.interp(yrs, pdo_raw[:, 0], pdo_raw[:, 1])
    n34 = np.interp(yrs, n34_raw[:, 0], n34_raw[:, 1])
    pdo = pdo - np.polyval(np.polyfit(yrs, pdo, 1), yrs)
    n34 = n34 - np.polyval(np.polyfit(yrs, n34, 1), yrs)

    print("=== North Pacific Latitudinal Decomposition (Kaplan SST, 1880-2022) ===")
    print(f"{'Sector':10s} {'Lat/Lon':17s} | {'Z_1cpy':7s} {'Z_2cpy':7s} {'Strobe':6s} | {'CW_SNR':6s} {'6.4ySNR':7s} | {'r_PDO':6s} {'r_N34':6s} {'r_N34(1.5-8y)':13s}")
    print("-" * 108)

    out = {}
    for i, (name, lat0, lat1, lon0, lon1) in enumerate(SECTORS):
        mlat = (lats >= lat0) & (lats <= lat1)
        mlon = (lons >= lon0) & (lons <= lon1)
        sub = arr[:, mlat, :][:, :, mlon]
        w_lat = np.cos(np.radians(lats[mlat]))[:, None]
        w = np.broadcast_to(w_lat, sub.shape[1:])
        valid = np.isfinite(sub)
        num = np.nansum(sub * w[None, :, :], axis=(1, 2))
        den = np.sum(valid * w[None, :, :], axis=(1, 2)) + 1e-12
        ts = num / den

        # Save raw anomaly .dat file for enso_opt
        dat_path = OUT_DIR / f"{name.lower()}.dat"
        np.savetxt(dat_path, np.column_stack([yrs, ts]), fmt="%.6f %.6f")

        # Clean monthly & mirror-symmetry audit
        tg, yg, months = acm.load_clean_monthly(dat_path)
        m = acm.compute_metrics(tg, yg, months, n_surr=300, seed=500 + i)

        # CW & 6.37y SNR
        freqs = np.fft.rfftfreq(len(yg), d=1.0 / 12.0)
        P = np.abs(np.fft.rfft(yg * np.hanning(len(yg)))) ** 2
        cw_snr = float(np.max(P[(freqs >= 0.82) & (freqs <= 0.86)]) / (np.median(P[(freqs >= 0.65) & (freqs <= 1.15)]) + 1e-12))
        b64_snr = float(np.max(P[(freqs >= 0.145) & (freqs <= 0.170)]) / (np.median(P[(freqs >= 0.08) & (freqs <= 0.35)]) + 1e-12))

        ts_dt = ts - np.polyval(np.polyfit(yrs, ts, 1), yrs)
        r_pdo = float(np.corrcoef(ts_dt, pdo)[0, 1])
        r_n34 = float(np.corrcoef(ts_dt, n34)[0, 1])
        r_n34_bp = float(np.corrcoef(bandpass(ts_dt, 1.5, 8.0), bandpass(n34, 1.5, 8.0))[0, 1])

        box = f"{int(lat0)}-{int(lat1)}N,{int(lon0)}-{int(lon1)}E"
        print(f"{name:10s} {box:17s} | {m['z_1cpy']:+6.2f}σ {m['z_2cpy']:+6.2f}σ {m['strobe_ratio']:5.2f}x | "
              f"{cw_snr:5.2f}x {b64_snr:6.2f}x | {r_pdo:+.3f} {r_n34:+.3f} {r_n34_bp:+.3f}")
        out[name] = {
            "box": box, "z_1cpy": m["z_1cpy"], "z_2cpy": m["z_2cpy"],
            "strobe_ratio": m["strobe_ratio"], "peak_month": m["peak_month"],
            "cw_snr": round(cw_snr, 2), "beat64_snr": round(b64_snr, 2),
            "r_pdo": round(r_pdo, 4), "r_n34": round(r_n34, 4), "r_n34_enso_band": round(r_n34_bp, 4),
            "dat_path": str(dat_path),
        }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
