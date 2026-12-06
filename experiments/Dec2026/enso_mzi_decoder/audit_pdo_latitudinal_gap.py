#!/usr/bin/env python3
"""
Diagnostic Audit of PDO Inside the Indo-Pacific Model:
Why Is PDO Unfolded & Lower-Skill Than NINOx?
=====================================================
Tests 4 concrete mechanisms on observed PDO (1880-2022) and our stitched
1880-2020 OOS predictions from WARM_PAC5_IODE and LOW_A626_CAL:
  1. Band-by-band correlation of PDO with NINO3.4 & true F_LTE(t):
     [1.5-8 yr ENSO], [8-25 yr Decadal/18.6y Nodal], [>25 yr Multidecadal]
  2. Lag & Leaky-Integrator (Newman 2003 AR1) response of PDO to NINO3.4 & F_LTE:
     Does PDO lag NINO3.4 by 3-6 months and integrate it with tau ~ 6-18 mo?
  3. Band-by-band Stitched OOS skill of PDO in WARM_PAC5_IODE & LOW_A626_CAL:
     Exactly WHICH frequency band is failing OOS?
  4. Pole-Tide / CW (0.843 cpy) & 18.6-yr Nodal (0.054 cpy) SNR in PDO vs NINOx.
"""

import json
import os
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA = ROOT / "Dec2026/data"
WARM_DIR = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt"
COLD_DIR = ROOT / "Dec2026/enso_mzi_decoder/modest_winding_asym"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/pdo_diagnostic_audit.json"


def bandpass(x, lo_yr, hi_yr, fs=12.0):
    b, a = butter(3, [1.0 / hi_yr / (fs / 2.0), 1.0 / lo_yr / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x)


def lowpass(x, cut_yr, fs=12.0):
    b, a = butter(3, (1.0 / cut_yr) / (fs / 2.0), btype="low")
    return filtfilt(b, a, x)


def leaky_integrate(x, tau_mo):
    if tau_mo <= 0:
        return x.copy()
    alpha = np.exp(-1.0 / tau_mo)
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        y[i] = alpha * y[i - 1] + (1.0 - alpha) * x[i]
    return y


def load_stitched_oos(base_dir: Path, pattern: str, leg_idx: int):
    tt, oo, mm, ff = [], [], [], []
    for y in range(1880, 2020, 10):
        p = base_dir / pattern.format(y=y) / f"lte_results.{leg_idx}.csv"
        if not p.exists():
            continue
        a = np.loadtxt(p, delimiter=",")
        ok = (a[:, 0] >= y) & (a[:, 0] < y + 10) & (a[:, 2] != 0.0)
        tt.append(a[ok, 0]); mm.append(a[ok, 1]); oo.append(a[ok, 2]); ff.append(a[ok, 3])
    return np.concatenate(tt), np.concatenate(oo), np.concatenate(mm), np.concatenate(ff)


def cc(a, b):
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def main():
    # Load observed PDO, NINO3.4, IODE and WARM_PAC5 F_LTE(t) on common 1880-2020 grid
    t_w, pdo_o, pdo_m_w, f_pdo_w = load_stitched_oos(WARM_DIR, "PAC5_IODE_{y}_polish", 5)
    t_n, n34_o, n34_m_w, f_n34_w = load_stitched_oos(WARM_DIR, "PAC5_IODE_{y}_polish", 2)
    t_c, pdo_oc, pdo_m_c, f_pdo_c = load_stitched_oos(COLD_DIR, "LOW_A626_CAL_{y}", 5)

    # Align NINO3.4 & PDO on exact common length
    N = min(len(t_w), len(t_n))
    t = t_w[:N]
    pdo, n34, f_n34, f_pdo = pdo_o[:N], n34_o[:N], f_n34_w[:N], f_pdo_w[:N]
    pdo_mw = pdo_m_w[:N]
    n34_mw = n34_m_w[:N]

    print("=== 1. Band-by-Band Correlation: Observed PDO vs. Observed NINO3.4 & F_LTE ===")
    bands = [
        ("Full (all freqs)", lambda x: x - np.mean(x)),
        ("ENSO (1.5-8 yr)",  lambda x: bandpass(x, 1.5, 8.0)),
        ("Decadal (8-25 yr)", lambda x: bandpass(x, 8.0, 25.0)),
        ("Multidec (>25 yr)", lambda x: lowpass(x, 25.0)),
    ]
    res = {"bands": {}, "lags": {}, "leaky_integrator": {}, "warm_vs_cold_oos": {}}
    for bname, fn in bands:
        p_b, n_b, fn_b, fp_b = fn(pdo), fn(n34), fn(f_n34), fn(f_pdo)
        pmw_b, nmw_b = fn(pdo_mw), fn(n34_mw)
        r_pn = cc(p_b, n_b)
        r_pf = cc(p_b, fn_b)
        r_w_pdo = cc(p_b, pmw_b)
        r_w_n34 = cc(n_b, nmw_b)
        # Cold stitched PDO
        Nc = min(len(pdo_oc), len(pdo_m_c))
        r_c_pdo = cc(fn(pdo_oc[:Nc]), fn(pdo_m_c[:Nc]))
        print(f"  {bname:18s}: PDO~NINO34={r_pn:+.3f} | PDO~F_N34={r_pf:+.3f} | "
              f"WARM OOS: PDO={r_w_pdo:+.3f} (N34={r_w_n34:+.3f}) | COLD OOS: PDO={r_c_pdo:+.3f}")
        res["bands"][bname] = {
            "pdo_vs_n34": r_pn, "pdo_vs_F": r_pf,
            "warm_oos_pdo": r_w_pdo, "warm_oos_n34": r_w_n34, "cold_oos_pdo": r_c_pdo,
        }

    print("\n=== 2. Cross-Correlation Lag: PDO(t + lag) vs. NINO3.4(t) (Positive = PDO lags NINO3.4) ===")
    best_lag = (0, -1.0)
    for lag in range(-6, 19, 2):
        if lag >= 0:
            r = cc(n34[:N - lag] if lag > 0 else n34, pdo[lag:])
        else:
            r = cc(n34[-lag:], pdo[:N + lag])
        res["lags"][str(lag)] = r
        if r > best_lag[1]:
            best_lag = (lag, r)
    print(f"  Zero-lag r(NINO3.4, PDO) = {res['lags']['0']:+.4f} | Peak lag = +{best_lag[0]} mo (r = {best_lag[1]:+.4f})")

    print("\n=== 3. Leaky-Integrator (Reddened ENSO) Test: PDO vs. IIR_tau(NINO3.4) & IIR_tau(WARM_NINO3.4_OOS) ===")
    for tau in [0, 3, 6, 12, 18, 24, 36]:
        r_obs_int = cc(pdo, leaky_integrate(n34, tau))
        r_oos_int = cc(pdo, leaky_integrate(n34_mw, tau))
        res["leaky_integrator"][str(tau)] = {"obs_n34_to_pdo": r_obs_int, "warm_n34_oos_to_pdo": r_oos_int}
        print(f"  tau={tau:2d} mo: r(PDO, IIR_tau(Obs NINO3.4))={r_obs_int:+.4f} | r(PDO, IIR_tau(WARM NINO3.4 OOS))={r_oos_int:+.4f}")

    # 4. Check spectral power in PDO at 18.6y nodal (0.054 cpy), 9.3y (0.107 cpy), 6.37y CW-beat (0.157 cpy), 0.843 cpy CW
    freqs = np.fft.rfftfreq(N, d=1.0 / 12.0)
    P_pdo = np.abs(np.fft.rfft((pdo - np.mean(pdo)) * np.hanning(N))) ** 2
    P_n34 = np.abs(np.fft.rfft((n34 - np.mean(n34)) * np.hanning(N))) ** 2
    print("\n=== 4. Spectral Power Fraction by Band (PDO vs. NINO3.4) ===")
    for label, f0, f1 in [("Multidec (>25y)", 0.005, 0.04), ("Decadal/Nodal (8-25y)", 0.04, 0.125),
                          ("ENSO (1.5-8y)", 0.125, 0.667), ("Annual sidebands (0.67-1.5y)", 0.667, 1.5)]:
        fp = 100.0 * float(np.sum(P_pdo[(freqs >= f0) & (freqs < f1)]) / np.sum(P_pdo))
        fn = 100.0 * float(np.sum(P_n34[(freqs >= f0) & (freqs < f1)]) / np.sum(P_n34))
        print(f"  {label:30s}: PDO = {fp:5.1f}%  |  NINO3.4 = {fn:5.1f}%")

    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
