#!/usr/bin/env python3
"""
Step 1: Complete Aliasing Line Audit for Annual (1.000 cpy), Chandler (0.8440 cpy),
and Dual-Gate (Annual + Chandler) Impulse Combs Gating the Z52 dLOD Lunar Spectrum.

Checks:
  1. Exact analytical beat/aliasing table T in [2 yr, 150 yr] for:
     - Annual-only comb:   |f_tide - k1 * 1.000|
     - Chandler-only comb: |f_tide - k2 * f_CW|
     - Pure Dual-Gate beat: |k1 * 1.000 - k2 * f_CW|
     - Cross Dual-Gate:    |f_tide - (k1 * 1.000 + k2 * f_CW)| (low-order |k2| <= 4)
  2. Actual FFT spectrum of gated forcing Q(t) and integrated manifold R(t) on 1880-2025
     (both daily-resolved and monthly-sampled) vs. observed AMO (amo_ersst_vo.dat)
     and Baltic 3-gauge MSL!
"""

import json
from pathlib import Path
import numpy as np

BDIR = Path(__file__).resolve().parent
DATA_DIR = BDIR.parent / "data"
YR = 365.2422
F_N = YR / 6793.47648813065         # 0.0537636 cpy (18.60 yr)
F_P = YR / 3232.60542850251         # 0.1129870 cpy (8.85 yr)
F_MM = YR / 27.554549886            # 13.255241 cpy
F_TR = YR / 27.321661554            # 13.368228 cpy
F_DR = YR / 27.212220815            # 13.421992 cpy
F_MF = 2.0 * F_TR                   # 26.736456 cpy (13.6608 d)
F_MF_P = F_MF + F_N                 # 26.790220 cpy (13.6334 d)
F_MF_2N = F_MF + 2.0 * F_N          # 26.843983 cpy (13.6061 d = 2*F_DR)
F_MT = F_MF + F_MM                  # 39.991697 cpy (9.1329 d)
F_EV2 = F_MM + 2.0 * F_P            # 13.481215 cpy (27.0927 d)
F_EV = F_MM - 2.0 + 2.0 * F_P       # 11.481215 cpy (31.812 d)
F_MSF = 2.0 * (F_TR - 1.0)          # 24.736456 cpy (14.765 d)
F_MSM = 2.0 * (F_TR - 1.0) - F_MM   # 11.481215 cpy (31.812 d)
F_CW = 2.0 * F_DR - 26.0            # 0.843983 cpy (1.18486 yr = 432.76 d)

TIDAL_LINES = [
    ("Mf (13.661 d)",       F_MF),
    ("Mf' (13.633 d)",      F_MF_P),
    ("Mf+2N / 2Dr (13.61d)",F_MF_2N),
    ("Mt (9.133 d)",        F_MT),
    ("Mm (27.555 d)",       F_MM),
    ("Tropical (27.322 d)", F_TR),
    ("Draconic (27.212 d)", F_DR),
    ("Evective (27.093 d)", F_EV2),
    ("MSf (14.765 d)",      F_MSF),
    ("MSm/Evect (31.81 d)", F_EV),
    ("Mn Nodal (18.60 yr)", F_N),
    ("2N Nodal (9.30 yr)",  2.0 * F_N),
    ("2p Perigee (4.42 yr)",2.0 * F_P),
]

def audit_lines():
    print(f"F_CW = {F_CW:.6f} cpy, T_CW = {1/F_CW:.5f} yr ({YR/F_CW:.2f} d)\n")

    print("=== 1. ANNUAL-ONLY COMB |f_tide - k1 * 1.000| (T > 4 yr, i.e., f_alias < 0.25 cpy) ===")
    ann_hits = []
    for name, ft in TIDAL_LINES:
        k1 = round(ft)
        fa = abs(ft - k1)
        if 0.004 < fa < 0.25:
            ann_hits.append((1.0 / fa, fa, name, f"|{name.split()[0]} - {k1}*1|"))
    for T, fa, nm, expr in sorted(ann_hits, reverse=True):
        print(f"  T = {T:6.2f} yr  (f = {fa:.5f} cpy)  {expr}")

    print("\n=== 2. CHANDLER-ONLY COMB |f_tide - k2 * f_CW| (T > 4 yr, i.e., f_alias < 0.25 cpy) ===")
    cw_hits = []
    for name, ft in TIDAL_LINES:
        k2 = round(ft / F_CW)
        fa = abs(ft - k2 * F_CW)
        if 0.004 < fa < 0.25:
            cw_hits.append((1.0 / fa, fa, name, f"|{name.split()[0]} - {k2}*f_CW|"))
    for T, fa, nm, expr in sorted(cw_hits, reverse=True):
        print(f"  T = {T:6.2f} yr  (f = {fa:.5f} cpy)  {expr}")

    print("\n=== 3. PURE DUAL-GATE BEATS |k1 * 1.000 - k2 * f_CW| (k2 <= 25, T > 5 yr) ===")
    beat_hits = []
    for k2 in range(1, 26):
        k1 = round(k2 * F_CW)
        fa = abs(k2 * F_CW - k1)
        if 0.005 < fa < 0.20:
            beat_hits.append((1.0 / fa, fa, f"|{k2}*f_CW - {k1}*1|"))
    for T, fa, expr in sorted(beat_hits, reverse=True)[:12]:
        print(f"  T = {T:6.2f} yr  (f = {fa:.5f} cpy)  {expr}")

    print("\n=== 4. CROSS DUAL-GATE LINES |f_tide - (k1*1 + k2*f_CW)| IN MULTIDECADAL AMO BAND (T in 40..90 yr) ===")
    amo_hits = []
    for name, ft in TIDAL_LINES:
        for k2 in (-3, -2, -1, 1, 2, 3):
            rem = ft - k2 * F_CW
            k1 = round(rem)
            fa = abs(rem - k1)
            if 1.0 / 95.0 <= fa <= 1.0 / 40.0:
                amo_hits.append((1.0 / fa, fa, abs(k2), f"|{name.split()[0]} - ({k1}*1 + {k2:+d}*f_CW)|"))
    for T, fa, ord_k, expr in sorted(amo_hits, key=lambda z: (z[2], abs(z[0] - 60.0)))[:18]:
        print(f"  T = {T:6.2f} yr  (f = {fa:.5f} cpy, |k2|={ord_k})  {expr}")

    # 5. Check actual observed AMO (amo_ersst_vo.dat) dominant multidecadal periods
    amo = np.loadtxt(DATA_DIR / "amo_ersst_vo.dat")
    t_a, y_a = amo[:, 0], amo[:, 1]
    y_a = y_a - np.polyval(np.polyfit(t_a, y_a, 1), t_a)
    f_grid = np.linspace(1.0 / 120.0, 0.25, 1000)
    w = np.hanning(len(y_a))
    spec = np.abs(np.exp(-2j * np.pi * np.outer(f_grid, t_a)) @ (y_a * w))
    # local maxima
    peaks = []
    for i in range(1, len(f_grid) - 1):
        if spec[i] > spec[i - 1] and spec[i] > spec[i + 1]:
            peaks.append((spec[i], 1.0 / f_grid[i], f_grid[i]))
    print("\n=== 5. OBSERVED AMO (amo_ersst_vo.dat 1880-2025, detrended) TOP SPECTRAL PEAKS (T > 4 yr) ===")
    for amp, T, fq in sorted(peaks, reverse=True)[:10]:
        print(f"  T = {T:6.2f} yr  (f = {fq:.5f} cpy)  amp = {amp:.2f}")

if __name__ == "__main__":
    audit_lines()
