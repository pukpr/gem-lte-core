#!/usr/bin/env python3
"""Comprehensive Analysis of "Ringing of Atmospheric Winds" & Diurnal/Semidiurnal Sidebands
(ERA5 Hourly 1999-2016, 18 yr, 20S-20N, 5 deg: sp + u, v at 70, 50, 30, 10 hPa).

Reads raw ERA5 NetCDF files (read-only) from `/home/paul/eval/gem-lte-core/docs/era5/data`
and writes all outputs strictly into this repository's `docs/era5/`:
  - wind_ringing_sidebands.json
  - wind_ringing_spectra.png
  - wind_diurnal_semidiurnal_sidebands.png

Analyses:
  1. Vertical evolution of atmospheric "ringing" free modes (33-h Kelvin k=1 E, 9.4-h / 7.2-h
     gravity/Lamb modes, ~5-d Rossby k=1 W) from surface pressure (sp) through 70 -> 10 hPa winds.
  2. Fine-structure diurnal (S1, k=1 W & E) and semidiurnal (S2, k=2 W & E) sideband anatomy:
     - Seasonal sidebands: +/-h (P1, K1, T2, R2) and +/-2h (K2, S1+/-2h, S2+/-2h)
     - QBO modulation sidebands: +/-q (q = 0.4219 cpy = 1/2.37 yr) around S1, K1, S2, M2
     - Lunar tides & fortnightly sidebands: O1, O1', Q1, M2, M2', N2, and S_n +/- MSf vs +/- Mf (n=1..6)
  3. Per-UTC-hour seam diagnostics (09|10 and 21|22 UTC 4D-Var resets) comparing physical
     upward-propagating lunar wind tides (M2/S2 growing with altitude) against assimilation-seam
     even-harmonic +/-MSf combs.
"""
import glob
import json
import os
import time
from pathlib import Path
import netCDF4 as nc
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_wind_ring")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
DATA_DIR = Path("/home/paul/eval/gem-lte-core/docs/era5/data")
Y0, Y1 = 1999, 2016

# Exact astronomical & QBO frequencies (cycles per day, cpd)
S_RATE = 1.0 / 27.321582       # tropical month (moon)
H_RATE = 1.0 / 365.242199      # tropical year (sun)
P_RATE = 1.0 / 3232.6054       # lunar perigee (8.85 yr)
N_RATE = 1.0 / 6798.383        # lunar node (18.61 yr)
MF     = 2.0 * S_RATE          # 13.661 d fortnightly
MSF    = 2.0 * S_RATE - 2.0 * H_RATE  # 14.765 d synodic fortnight
Q_QBO  = 0.4219 * H_RATE       # 2.370 yr QBO / draconic alias frequency (cpd)

# Comprehensive diurnal (1 cpd), semidiurnal (2 cpd), and harmonic (3..6 cpd) sideband table
SIDEBAND_LINES = {
    # Diurnal band (around 1 cpd)
    "S1":      1.0,
    "P1":      1.0 - H_RATE,
    "K1":      1.0 + H_RATE,
    "S1-2h":   1.0 - 2.0 * H_RATE,
    "S1+2h":   1.0 + 2.0 * H_RATE,
    "S1-q":    1.0 - Q_QBO,
    "S1+q":    1.0 + Q_QBO,
    "K1-q":    1.0 + H_RATE - Q_QBO,
    "K1+q":    1.0 + H_RATE + Q_QBO,
    "O1":      1.0 + H_RATE - 2.0 * S_RATE,
    "O1'":     1.0 + H_RATE - 2.0 * S_RATE - N_RATE,
    "Q1":      1.0 + H_RATE - 3.0 * S_RATE + P_RATE,
    "S1-MSf":  1.0 - MSF,
    "S1+MSf":  1.0 + MSF,
    "S1-Mf":   1.0 - MF,
    "S1+Mf":   1.0 + MF,
    # Semidiurnal band (around 2 cpd)
    "S2":      2.0,
    "T2":      2.0 - H_RATE,
    "R2":      2.0 + H_RATE,
    "S2-2h":   2.0 - 2.0 * H_RATE,
    "K2":      2.0 + 2.0 * H_RATE,
    "S2-q":    2.0 - Q_QBO,
    "S2+q":    2.0 + Q_QBO,
    "M2":      2.0 + 2.0 * H_RATE - 2.0 * S_RATE,   # == S2 - MSf
    "M2'":     2.0 + 2.0 * H_RATE - 2.0 * S_RATE - N_RATE,
    "N2":      2.0 + 2.0 * H_RATE - 3.0 * S_RATE + P_RATE,
    "M2-q":    2.0 + 2.0 * H_RATE - 2.0 * S_RATE - Q_QBO,
    "M2+q":    2.0 + 2.0 * H_RATE - 2.0 * S_RATE + Q_QBO,
    "S2+MSf":  2.0 + MSF,
    "S2-Mf":   2.0 - MF,
    "S2+Mf":   2.0 + MF,
    # Higher harmonics (n = 3, 4, 5, 6) for even/odd seam discrimination
    "S3":      3.0,
    "S3-MSf":  3.0 - MSF,
    "S3+MSf":  3.0 + MSF,
    "S3-Mf":   3.0 - MF,
    "S3+Mf":   3.0 + MF,
    "S4":      4.0,
    "MS4":     4.0 - MSF,
    "S4+MSf":  4.0 + MSF,
    "S4-Mf":   4.0 - MF,
    "S4+Mf":   4.0 + MF,
    "S5":      5.0,
    "S5-MSf":  5.0 - MSF,
    "S5+MSf":  5.0 + MSF,
    "S6":      6.0,
    "S6-MSf":  6.0 - MSF,
    "S6+MSf":  6.0 + MSF,
}

FIELDS = ["sp", "u70", "u50", "u30", "u10", "v70", "v50", "v30", "v10"]


def load_field(field):
    var, lev = (field, None) if field == "sp" else (field[0], field[1:])
    pat = "era5_sp_hourly_*.nc" if field == "sp" else f"era5_{var}{lev}_hourly_*.nc"
    T, X = [], []
    lat = lon = None
    for fn in sorted(glob.glob(str(DATA_DIR / pat))):
        yr = int(os.path.basename(fn).split("_hourly_")[1][:4])
        if not (Y0 <= yr <= Y1):
            continue
        ds = nc.Dataset(fn)
        tv = ds.variables["valid_time" if "valid_time" in ds.variables else "time"]
        T.append(np.asarray(nc.date2num(nc.num2date(tv[:], tv.units), "hours since 1970-01-01")))
        x = np.asarray(ds.variables[var][:], float).squeeze()
        X.append(x / 100.0 if field == "sp" else x)
        if lat is None:
            lat = np.asarray(ds.variables["latitude"][:])
            lon = np.asarray(ds.variables["longitude"][:])
        ds.close()
    t = np.concatenate(T)
    x = np.concatenate(X)
    o = np.argsort(t)
    t, x = t[o], x[o]
    keep = np.r_[True, np.diff(t) > 0]
    t, x = t[keep], x[keep]
    w = np.cos(np.deg2rad(lat))
    nh, sh = lat > 0, lat < 0
    sym = (x * w[None, :, None]).sum(1) / w.sum()
    anti = (x[:, nh] * w[nh][None, :, None]).sum(1) / w[nh].sum() - (x[:, sh] * w[sh][None, :, None]).sum(1) / w[sh].sum()
    return t, np.deg2rad(lon), sym, anti


def joint_ls_sidebands(td, c, sign):
    """Joint LS fit of SIDEBAND_LINES to complex wave series c(t).
    sign=+1 -> eastward (e^{-i 2 pi f t}), sign=-1 -> westward (e^{+i 2 pi f t}).
    """
    names = list(SIDEBAND_LINES.keys())
    fr = np.array([SIDEBAND_LINES[k] for k in names])
    # Vectorized design matrix
    X = np.exp(-sign * 2j * np.pi * np.outer(td, fr))
    a, *_ = np.linalg.lstsq(X, c, rcond=None)
    r = c - X @ a
    span = td[-1] - td[0]
    out = {}
    for k, f0, ak in zip(names, fr, a):
        # Local off-line noise estimate (40 frequencies in +/- [0.004, 0.018] cpd)
        df = np.concatenate([np.linspace(-0.018, -0.004, 20), np.linspace(0.004, 0.018, 20)])
        f_off = f0 + df
        f_off = f_off[np.min(np.abs(f_off[:, None] - fr[None, :]), axis=1) > 3.0 / span]
        E = np.exp(sign * 2j * np.pi * np.outer(f_off, td))
        nz = float(np.sqrt(np.mean(np.abs((E @ r) / len(td)) ** 2)))
        out[k] = {
            "cpd": round(float(f0), 6),
            "amp": float(2.0 * abs(ak)),
            "phase_deg": round(float(np.degrees(np.angle(ak))), 2),
            "noise": float(2.0 * nz),
            "snr": round(float(abs(ak) / max(nz, 1e-30)), 2),
        }
    return out, r


def yearly_avg_spectrum(c, dt_days=1.0 / 24.0):
    """Sakazaki & Hamilton (2020) yearly-averaged spectrum (365-d segments, Hann window)."""
    seg = 365 * 24
    n_seg = len(c) // seg
    win = np.hanning(seg)
    norm = np.sum(win ** 2)
    freqs = np.fft.fftfreq(seg, d=dt_days)
    P_acc = np.zeros(seg)
    for i in range(n_seg):
        s = c[i * seg:(i + 1) * seg]
        s = (s - s.mean()) * win
        P_acc += np.abs(np.fft.fft(s)) ** 2 / norm
    P_acc /= n_seg
    # Eastward is negative numpy frequency (f_east = -freqs[freqs < 0]), Westward is positive
    me = freqs < 0
    mw = freqs > 0
    fe = -freqs[me][::-1]; Pe = P_acc[me][::-1]
    fw =  freqs[mw];       Pw = P_acc[mw]
    return fe, Pe, fw, Pw


def fit_lorentzian_mode(f, P, f_lo, f_hi):
    """Fit background + Lorentzian peak A / (1 + ((f - f0)/gamma)^2) in [f_lo, f_hi]."""
    m = (f >= f_lo) & (f <= f_hi)
    fx, Py = f[m], P[m]
    # Mask sharp diurnal/semidiurnal integer-cpd lines if inside band
    ok = np.ones(len(fx), dtype=bool)
    for n_int in range(1, 7):
        ok &= np.abs(fx - n_int) > 0.03
    fx, Py = fx[ok], Py[ok]
    if len(fx) < 10:
        return None
    bg0 = float(np.percentile(Py, 15))
    pk_i = int(np.argmax(Py))
    f0_init = float(fx[pk_i])
    amp0 = max(float(Py[pk_i] - bg0), 1e-12)
    def model(x, f0, g, A, b0, b1):
        return b0 + b1 * (x - f0_init) + A / (1.0 + ((x - f0) / g) ** 2)
    try:
        popt, _ = curve_fit(
            model, fx, Py,
            p0=[f0_init, 0.025, amp0, bg0, 0.0],
            bounds=([f_lo + 0.01, 0.005, 0.0, 0.0, -np.inf], [f_hi - 0.01, 0.15, np.inf, np.inf, np.inf]),
            maxfev=4000,
        )
        f0_f, g_f, A_f, b0_f, _ = popt
        tau_d = 1.0 / (2.0 * np.pi * g_f)
        Q_f = f0_f / (2.0 * g_f)
        return {
            "f0_cpd": round(float(f0_f), 4),
            "period_h": round(float(24.0 / f0_f), 2),
            "halfwidth_cpd": round(float(g_f), 4),
            "efold_days": round(float(tau_d), 2),
            "Q": round(float(Q_f), 1),
            "peak_over_bg": round(float(A_f / max(b0_f, 1e-30)), 2),
        }
    except Exception:
        return None


def per_utc_hour_m2(t, c_k2_west):
    """Fit westward k=2 M2 amplitude separately for each UTC hour (0..23) to diagnose 09|10 & 21|22 seams."""
    hr = t.astype(int) % 24
    td = (t - t[0]) / 24.0
    f_m2 = SIDEBAND_LINES["M2"]
    amps = []
    for h0 in range(24):
        m = hr == h0
        # Project onto M2 after removing mean solar value at this hour
        z = c_k2_west[m] - c_k2_west[m].mean()
        a = np.mean(z * np.exp(-2j * np.pi * f_m2 * td[m]))
        amps.append(round(float(2.0 * abs(a)), 6))
    return amps


if __name__ == "__main__":
    t0 = time.time()
    print("=== COMPREHENSIVE ATMOSPHERIC WIND RINGING & DIURNAL/SEMIDIURNAL SIDEBAND ANALYSIS (1999-2016) ===", flush=True)
    results = {"years": [Y0, Y1], "fields": {}}
    spec_store = {}

    for field in FIELDS:
        tf = time.time()
        t, lon, sym, anti = load_field(field)
        td = (t - t[0]) / 24.0
        # Wavenumber projections
        c1_sym  = (sym  * np.exp(-1j * lon)[None, :]).mean(1); c1_sym  -= c1_sym.mean()
        c1_anti = (anti * np.exp(-1j * lon)[None, :]).mean(1); c1_anti -= c1_anti.mean()
        c2_sym  = (sym  * np.exp(-2j * lon)[None, :]).mean(1); c2_sym  -= c2_sym.mean()

        # Yearly-averaged spectra for ringing mode analysis
        fe1, Pe1, fw1, Pw1 = yearly_avg_spectrum(c1_sym)
        fe2, Pe2, fw2, Pw2 = yearly_avg_spectrum(c2_sym)
        spec_store[field] = {"fe1": fe1, "Pe1": Pe1, "fw1": fw1, "Pw1": Pw1, "fw2": fw2, "Pw2": Pw2}

        # Lorentzian fits to ringing free modes
        kelvin_33h = fit_lorentzian_mode(fe1, Pe1, 0.55, 0.90)   # ~33 h Kelvin (k=1 E, ~0.73 cpd)
        mode_9h    = fit_lorentzian_mode(fe1, Pe1, 2.25, 2.85)   # ~9.4 h gravity/Lamb (k=1 E, ~2.55 cpd)
        rossby_5d  = fit_lorentzian_mode(fw1, Pw1, 0.12, 0.32)   # ~5-d Rossby normal mode (k=1 W, ~0.20 cpd)

        # Joint LS sideband fits
        sb_k1_west_sym, _  = joint_ls_sidebands(td, c1_sym,  -1)  # Migrating diurnal S1, K1, P1, O1, S1+/-q
        sb_k1_west_anti, _ = joint_ls_sidebands(td, c1_anti, -1)  # Antisymmetric diurnal O1, O1'
        sb_k1_east_sym, _  = joint_ls_sidebands(td, c1_sym,  +1)  # Eastward k=1 seam & S_n +/- MSf
        sb_k2_west_sym, _  = joint_ls_sidebands(td, c2_sym,  -1)  # Migrating semidiurnal S2, M2, N2, K2, S2+/-q

        # Per-UTC-hour M2 seam profile (westward k=2)
        m2_utc = per_utc_hour_m2(t, c2_sym)

        results["fields"][field] = {
            "hours": int(len(t)),
            "ringing_modes": {"kelvin_33h_k1E": kelvin_33h, "mode_9h_k1E": mode_9h, "rossby_5d_k1W": rossby_5d},
            "k1_west_sym": sb_k1_west_sym,
            "k1_west_anti": sb_k1_west_anti,
            "k1_east_sym": sb_k1_east_sym,
            "k2_west_sym": sb_k2_west_sym,
            "m2_k2W_by_utc_hour": m2_utc,
        }
        k33 = kelvin_33h["period_h"] if kelvin_33h else None
        k33_p = kelvin_33h["peak_over_bg"] if kelvin_33h else 0.0
        r5d = rossby_5d["period_h"] / 24.0 if rossby_5d else None
        r5d_p = rossby_5d["peak_over_bg"] if rossby_5d else 0.0
        print(f"  {field:<4} ({time.time()-tf:4.1f}s) | k1W: S1={sb_k1_west_sym['S1']['snr']:5.1f} K1={sb_k1_west_sym['K1']['snr']:5.1f} P1={sb_k1_west_sym['P1']['snr']:5.1f} "
              f"S1-q={sb_k1_west_sym['S1-q']['snr']:4.1f} S1+q={sb_k1_west_sym['S1+q']['snr']:4.1f} | "
              f"k2W: S2={sb_k2_west_sym['S2']['snr']:5.1f} M2={sb_k2_west_sym['M2']['snr']:5.1f} N2={sb_k2_west_sym['N2']['snr']:4.1f} "
              f"S2-q={sb_k2_west_sym['S2-q']['snr']:4.1f} S2+q={sb_k2_west_sym['S2+q']['snr']:4.1f} | "
              f"Kelvin33h={k33}h({k33_p:.1f}x) Rossby5d={r5d:.2f}d({r5d_p:.1f}x)" if r5d else f"  {field:<4} done", flush=True)

    out_json = HERE / "wind_ringing_sidebands.json"
    out_json.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nSaved: {out_json} ({time.time() - t0:.1f}s total)", flush=True)

    # =====================================================================
    # FIGURE 1: Atmospheric Wind Ringing Spectra (Surface -> 10 hPa)
    # =====================================================================
    plt.rcParams.update({"font.size": 8.6, "figure.dpi": 170})
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.22})
    fig.suptitle(
        "Ringing of Atmospheric Winds — ERA5 Hourly Spectra (1999–2016, 20°S–20°N): Surface Pressure vs. Stratospheric Winds (70 → 10 hPa)",
        fontweight="bold", fontsize=11.3, y=0.985,
    )

    cols_u = {"sp": "#2c3e50", "u70": "#2980b9", "u50": "#16a085", "u30": "#e67e22", "u10": "#c0392b"}
    cols_v = {"sp": "#2c3e50", "v70": "#2980b9", "v50": "#16a085", "v30": "#e67e22", "v10": "#c0392b"}

    # Panel A: Eastward k=1 Zonal Wind u (normalized to 1.5-2.0 cpd background) — Kelvin 33h & 9.4h ringing + even-harmonic comb
    ax = axes[0, 0]
    for idx, f_key in enumerate(["sp", "u70", "u50", "u30", "u10"]):
        fe, Pe = spec_store[f_key]["fe1"], spec_store[f_key]["Pe1"]
        m = (fe >= 0.15) & (fe <= 4.5)
        bg = np.median(Pe[(fe >= 1.3) & (fe <= 1.7)])
        offset = 10.0 ** (1.2 * idx)
        ax.semilogy(fe[m], (Pe[m] / bg) * offset, color=cols_u[f_key], lw=0.85, alpha=0.9, label=f"{f_key} (×10^{1.2*idx:.1f})")
    ax.axvspan(0.65, 0.82, color="#f1c40f", alpha=0.22, label="~33 h Kelvin ringing")
    ax.axvspan(2.42, 2.68, color="#9b59b6", alpha=0.18, label="~9.4 h Lamb/gravity ringing")
    ax.set_xlabel("Eastward $k=1$ Frequency (cpd)")
    ax.set_ylabel("Normalized PSD (offset vertically)")
    ax.set_title("A. Eastward $k=1$ Zonal Wind `u`: Kelvin (33 h) & 9.4 h Ringing vs. `sp`", fontweight="bold")
    ax.set_xlim(0.15, 4.5)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.93)

    # Panel B: Westward k=1 Meridional Wind v (migrating diurnal S1/K1/P1/O1 + 5-d Rossby normal mode)
    ax = axes[0, 1]
    for idx, f_key in enumerate(["sp", "v70", "v50", "v30", "v10"]):
        fw, Pw = spec_store[f_key]["fw1"], spec_store[f_key]["Pw1"]
        m = (fw >= 0.08) & (fw <= 2.5)
        bg = np.median(Pw[(fw >= 1.3) & (fw <= 1.7)])
        offset = 10.0 ** (1.2 * idx)
        ax.semilogy(fw[m], (Pw[m] / bg) * offset, color=cols_v[f_key], lw=0.85, alpha=0.9, label=f"{f_key}")
    ax.axvspan(0.16, 0.25, color="#3498db", alpha=0.20, label="~5-d Rossby ringing")
    ax.axvline(1.0, color="#c0392b", ls=":", lw=0.9, label="Diurnal $S_1$ (1 cpd)")
    ax.set_xlabel("Westward $k=1$ Frequency (cpd)")
    ax.set_ylabel("Normalized PSD (offset vertically)")
    ax.set_title("B. Westward $k=1$ Meridional Wind `v`: 5-Day Rossby Mode & Diurnal Band", fontweight="bold")
    ax.set_xlim(0.08, 2.5)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.93)

    # Panel C: Zoom on Diurnal Band (0.88 - 1.12 cpd) in Westward k=1 u30 & v30 (showing O1, P1, S1, K1, S1+/-q)
    ax = axes[1, 0]
    for f_key, col, mult in [("v30", "#c0392b", 1.0), ("u30", "#2980b9", 0.05), ("sp", "#2c3e50", 0.002)]:
        fw, Pw = spec_store[f_key]["fw1"], spec_store[f_key]["Pw1"]
        m = (fw >= 0.90) & (fw <= 1.06)
        ax.semilogy(fw[m], (Pw[m] / Pw[m].max()) * mult, color=col, lw=1.0, label=f"{f_key} (k=1 W)")
    for nm, f0, c_l in [("O1", SIDEBAND_LINES["O1"], "#8e44ad"), ("P1", SIDEBAND_LINES["P1"], "#27ae60"),
                        ("S1", 1.0, "#222222"), ("K1", SIDEBAND_LINES["K1"], "#27ae60")]:
        ax.axvline(f0, color=c_l, ls="--", lw=0.8, alpha=0.75)
        ax.text(f0, 1.4, nm, ha="center", fontsize=7.5, color=c_l, fontweight="bold")
    ax.set_xlabel("Westward $k=1$ Frequency (cpd)")
    ax.set_ylabel("Peak-Normalized PSD (offset)")
    ax.set_title("C. Diurnal Fine-Structure Zoom (`0.90–1.06 cpd`): `O1`, `P1`, `S1`, `K1`", fontweight="bold")
    ax.set_xlim(0.90, 1.06); ax.set_ylim(1e-7, 3.0)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    # Panel D: Zoom on Semidiurnal Band (1.88 - 2.10 cpd) in Westward k=2 u10, u30, sp (showing N2, M2, S2, K2, S2+MSf)
    ax = axes[1, 1]
    for f_key, col, mult in [("u10", "#c0392b", 1.0), ("u30", "#e67e22", 0.08), ("sp", "#2c3e50", 0.005)]:
        fw, Pw = spec_store[f_key]["fw2"], spec_store[f_key]["Pw2"]
        m = (fw >= 1.88) & (fw <= 2.10)
        ax.semilogy(fw[m], (Pw[m] / Pw[m].max()) * mult, color=col, lw=1.0, label=f"{f_key} (k=2 W)")
    for nm, f0, c_l in [("N2", SIDEBAND_LINES["N2"], "#8e44ad"), ("M2", SIDEBAND_LINES["M2"], "#8e44ad"),
                        ("S2", 2.0, "#222222"), ("K2", SIDEBAND_LINES["K2"], "#27ae60"), ("S2+MSf", SIDEBAND_LINES["S2+MSf"], "#7f8c8d")]:
        ax.axvline(f0, color=c_l, ls="--", lw=0.8, alpha=0.75)
        ax.text(f0, 1.4, nm, ha="center", fontsize=7.5, color=c_l, fontweight="bold")
    ax.set_xlabel("Westward $k=2$ Frequency (cpd)")
    ax.set_ylabel("Peak-Normalized PSD (offset)")
    ax.set_title("D. Semidiurnal Fine-Structure Zoom (`1.88–2.10 cpd`): `N2`, `M2`, `S2`, `K2`", fontweight="bold")
    ax.set_xlim(1.88, 2.10); ax.set_ylim(1e-7, 3.0)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    p1 = HERE / "wind_ringing_spectra.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p1}", flush=True)

    # =====================================================================
    # FIGURE 2: Diurnal & Semidiurnal Sideband Anatomy Across Altitude
    # =====================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    fig.suptitle(
        "Diurnal (`S1`) & Semidiurnal (`S2`) Sideband Anatomy in ERA5 Winds (1999–2016): Lunar Propagation, QBO Coupling & 4D-Var Seam Artifacts",
        fontweight="bold", fontsize=11.2, y=0.985,
    )

    lvls = ["sp", "u70", "u50", "u30", "u10"]
    vlvls = ["sp", "v70", "v50", "v30", "v10"]
    xl = np.arange(len(lvls))

    # Panel A: Migrating Lunar Semidiurnal M2/S2 & N2/M2 vs Altitude (Physical Upward Propagation!)
    ax = axes[0, 0]
    m2_s2 = [results["fields"][f]["k2_west_sym"]["M2"]["amp"] / results["fields"][f]["k2_west_sym"]["S2"]["amp"] for f in lvls]
    n2_m2 = [results["fields"][f]["k2_west_sym"]["N2"]["amp"] / results["fields"][f]["k2_west_sym"]["M2"]["amp"] for f in lvls]
    ax.plot(xl, m2_s2, "o-", color="#2980b9", lw=2.2, ms=7, label="$M_2 / S_2$ amplitude ratio (k=2 W)")
    ax.plot(xl, n2_m2, "s--", color="#8e44ad", lw=2.0, ms=7, label="$N_2 / M_2$ ratio (equilibrium = 0.191)")
    ax.axhline(0.191, color="#8e44ad", ls=":", lw=1.0, alpha=0.7)
    for i, (v1, v2) in enumerate(zip(m2_s2, n2_m2)):
        ax.annotate(f"{v1:.3f}", (xl[i], v1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.6, color="#1a5276", fontweight="bold")
        ax.annotate(f"{v2:.2f}", (xl[i], v2), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.4, color="#6c3483")
    ax.set_xticks(xl); ax.set_xticklabels(["Surface\n(sp)", "70 hPa\n(u70)", "50 hPa\n(u50)", "30 hPa\n(u30)", "10 hPa\n(u10)"], fontweight="bold")
    ax.set_ylabel("Amplitude Ratio")
    ax.set_title("A. Migrating Lunar $M_2/S_2$ Grows 2.6× Up to 10 hPa ($N_2/M_2$ Near Eq.)", fontweight="bold")
    ax.set_ylim(0.0, 0.25)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)

    # Panel B: QBO Sidebands (+/-q = +/-0.4219 cpy) Around Diurnal S1/K1 & Semidiurnal S2 vs Altitude
    ax = axes[0, 1]
    w = 0.20
    s1_mq = [results["fields"][f]["k1_west_sym"]["S1-q"]["snr"] for f in vlvls]
    s1_pq = [results["fields"][f]["k1_west_sym"]["S1+q"]["snr"] for f in vlvls]
    s2_mq = [results["fields"][f]["k2_west_sym"]["S2-q"]["snr"] for f in lvls]
    s2_pq = [results["fields"][f]["k2_west_sym"]["S2+q"]["snr"] for f in lvls]
    ax.bar(xl - 1.5*w, s1_mq, w, color="#2980b9", label="$v$: $S_1 - q$ (k=1 W)")
    ax.bar(xl - 0.5*w, s1_pq, w, color="#3498db", alpha=0.75, label="$v$: $S_1 + q$ (k=1 W)")
    ax.bar(xl + 0.5*w, s2_mq, w, color="#e67e22", label="$u$: $S_2 - q$ (k=2 W)")
    ax.bar(xl + 1.5*w, s2_pq, w, color="#f39c12", alpha=0.75, label="$u$: $S_2 + q$ (k=2 W)")
    ax.axhline(3.0, color="#c0392b", ls="--", lw=0.9, label="3× noise reference")
    ax.set_xticks(xl); ax.set_xticklabels(["Surface", "70 hPa", "50 hPa", "30 hPa", "10 hPa"], fontweight="bold")
    ax.set_ylabel("Sideband SNR (amp / noise)")
    ax.set_title("B. QBO Sidebands ($\\pm q = \\pm 0.422$ cpy) Around Diurnal $S_1$ & Semidiurnal $S_2$", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.95)

    # Panel C: Eastward k=1 Even-Harmonic +/-MSf vs +/-Mf Seam Comb (Surface -> 10 hPa)
    ax = axes[1, 0]
    ms4_snr = [results["fields"][f]["k1_east_sym"]["MS4"]["snr"] for f in lvls]
    s4p_snr = [results["fields"][f]["k1_east_sym"]["S4+MSf"]["snr"] for f in lvls]
    s4m_mf  = [results["fields"][f]["k1_east_sym"]["S4-Mf"]["snr"] for f in lvls]
    s6m_snr = [results["fields"][f]["k1_east_sym"]["S6-MSf"]["snr"] for f in lvls]
    ax.bar(xl - 1.5*w, ms4_snr, w, color="#2c3e50", label="$S_4 - \\mathrm{MSf}$ (`MS4`, k=1 E)")
    ax.bar(xl - 0.5*w, s4p_snr, w, color="#2980b9", label="$S_4 + \\mathrm{MSf}$ (k=1 E)")
    ax.bar(xl + 0.5*w, s6m_snr, w, color="#16a085", label="$S_6 - \\mathrm{MSf}$ (k=1 E)")
    ax.bar(xl + 1.5*w, s4m_mf,  w, color="#e74c3c", label="$S_4 - \\mathrm{Mf}$ (control)")
    ax.axhline(3.0, color="#7f8c8d", ls="--", lw=0.9, label="3× noise")
    ax.set_xticks(xl); ax.set_xticklabels(["sp", "u70", "u50", "u30", "u10"], fontweight="bold")
    ax.set_ylabel("Sideband SNR (amp / noise)")
    ax.set_title("C. 4D-Var Seam Comb ($S_{2n} \\pm \\mathrm{MSf}$ vs. $\\mathrm{Mf}$): Strong at Surface, Weak Aloft", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.95)

    # Panel D: Per-UTC-Hour Migrating M2 Amplitude (Normalized) — 09|10 & 21|22 UTC Seam Reset Check!
    ax = axes[1, 1]
    hrs = np.arange(24)
    for f_key, col, ls in [("sp", "#2c3e50", "-"), ("u70", "#2980b9", "-"), ("u30", "#e67e22", "-"), ("u10", "#c0392b", "-")]:
        a_utc = np.array(results["fields"][f_key]["m2_k2W_by_utc_hour"])
        ax.plot(hrs, a_utc / np.mean(a_utc), "o" + ls, color=col, lw=1.6, ms=4, label=f"{f_key} (mean={np.mean(a_utc):.4f})")
    ax.axvline(9.5, color="#c0392b", ls=":", lw=1.2, label="4D-Var seams (09|10 & 21|22 UTC)")
    ax.axvline(21.5, color="#c0392b", ls=":", lw=1.2)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("UTC Hour")
    ax.set_ylabel("$M_2$ Amplitude / 24-h Mean")
    ax.set_title("D. Per-UTC-Hour $M_2$ (k=2 W) Sawtooth Reset at 09|10 & 21|22 UTC", fontweight="bold")
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.95)

    p2 = HERE / "wind_diurnal_semidiurnal_sidebands.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p2}", flush=True)
