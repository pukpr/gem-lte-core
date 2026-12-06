#!/usr/bin/env python3
"""
Biennial (0.5 cpy / 2-Year) Metastable Impulse-Carrier Audit
============================================================
Checks all 19 climate indices for vestiges of a 2-year (0.5 cpy) biennial
impulse carrier (Mathematical Geoenergy), accounting for BOTH:
  1. Persistent (full-record) 0.5 cpy mirror bi-coherence (X(f) vs X(0.5 +- f))
     and global odd-vs-even year variance asymmetry (|log(sigma_odd / sigma_even)|).
  2. METASTABLE (phase-flipping odd-year <-> even-year) biennial locking:
     - Rolling 20-year mean |log(sigma_odd / sigma_even)| (detects odd/even
       locking even when parity flips sign every 15-30 years!)
     - Rolling 20-year biennial envelope amplitude at f = 0.5 cpy (|H_0.5(t)|)
     - 1.5 cpy (1.0 + 0.5 cpy) subharmonic beat bi-coherence!

Evaluated against 300 stationary random-phase FFT surrogates per index.
"""

import json
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import audit_climate_mirror_symmetry as acm

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
NAO_FAM = ROOT / "Oct2026_generator/legs/nao_family/data"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/biennial_carrier_audit.json"

ALL_INDICES = list(acm.INDICES) + [
    ("AZ_REYK", "NAO_raw", NAO_FAM / "azores_reykjavik.dat"),
    ("AZORES",  "NAO_raw", NAO_FAM / "azores.dat"),
    ("GIB",     "NAO_raw", NAO_FAM / "gibraltar.dat"),
    ("REYK",    "NAO_raw", NAO_FAM / "reykjavik.dat"),
]


def biennial_stats(t, y, months, n_surr=300, seed=77):
    N = len(y)
    win = np.hanning(N)
    freqs = np.fft.rfftfreq(N, d=1.0 / 12.0)
    df = freqs[1] - freqs[0]
    shift_05 = int(round(0.5 / df))
    shift_15 = int(round(1.5 / df))
    idxs_05 = np.where((freqs >= 0.04) & (freqs <= 0.22))[0]
    idxs_15 = np.where((freqs >= 0.08) & (freqs <= 0.40))[0]
    years_int = np.floor(t + 1e-6).astype(int)
    odd_mask = (years_int % 2) == 1
    even_mask = ~odd_mask

    # Peak variance month from 1.0 cpy strobe (evaluate odd vs even in 3-mo peak season!)
    mon_std = np.array([float(np.std(y[months == m])) for m in range(12)])
    pk_m = int(np.argmax(mon_std))
    season_mask = np.isin(months, [(pk_m - 1) % 12, pk_m, (pk_m + 1) % 12])

    # Rolling 20-year window indices (step = 5 yr)
    yr_min, yr_max = int(years_int[0]), int(years_int[-1])
    roll_wins = []
    for y0 in range(yr_min, yr_max - 19, 5):
        w_odd = (years_int >= y0) & (years_int < y0 + 20) & odd_mask & season_mask
        w_evn = (years_int >= y0) & (years_int < y0 + 20) & even_mask & season_mask
        if np.sum(w_odd) >= 12 and np.sum(w_evn) >= 12:
            roll_wins.append((y0, w_odd, w_evn))

    def eval_sig(sig):
        X = np.fft.rfft(sig * win)
        # 1. Persistent 0.5 cpy mirror bi-coherence
        X0 = X[idxs_05]
        Xp = X[idxs_05 + shift_05]
        Xm = np.conj(X[shift_05 - idxs_05])
        n0 = np.linalg.norm(X0) + 1e-12
        coh_05 = 0.5 * (
            float(np.abs(np.vdot(X0, Xp)) / (n0 * (np.linalg.norm(Xp) + 1e-12))) +
            float(np.abs(np.vdot(X0, Xm)) / (n0 * (np.linalg.norm(Xm) + 1e-12)))
        )
        # 2. 1.5 cpy subharmonic beat bi-coherence (annual + biennial)
        X0_15 = X[idxs_15]
        Xp_15 = X[idxs_15 + shift_15]
        Xm_15 = np.conj(X[shift_15 - idxs_15])
        n15 = np.linalg.norm(X0_15) + 1e-12
        coh_15 = 0.5 * (
            float(np.abs(np.vdot(X0_15, Xp_15)) / (n15 * (np.linalg.norm(Xp_15) + 1e-12))) +
            float(np.abs(np.vdot(X0_15, Xm_15)) / (n15 * (np.linalg.norm(Xm_15) + 1e-12)))
        )
        # 3. Global odd-vs-even variance asymmetry in peak season
        s_o = float(np.std(sig[odd_mask & season_mask]))
        s_e = float(np.std(sig[even_mask & season_mask]))
        glob_oe = abs(np.log((s_o + 1e-9) / (s_e + 1e-9)))
        # 4. METASTABLE rolling 20-yr odd-vs-even asymmetry + flip count
        roll_vals = []
        for _, wo, we in roll_wins:
            so = float(np.std(sig[wo]))
            se = float(np.std(sig[we]))
            roll_vals.append(float(np.log((so + 1e-9) / (se + 1e-9))))
        roll_vals = np.array(roll_vals) if roll_vals else np.array([0.0])
        meta_oe = float(np.mean(np.abs(roll_vals)))
        return coh_05, coh_15, glob_oe, meta_oe, roll_vals

    c05, c15, goe, moe, rvals = eval_sig(y)
    # Spectral power fraction in [0.42, 0.58] cpy (1.7-2.4 yr biennial band)
    P = np.abs(np.fft.rfft(y * win)) ** 2
    bien_frac = float(np.sum(P[(freqs >= 0.42) & (freqs <= 0.58)]) / (np.sum(P[(freqs >= 0.05) & (freqs <= 1.5)]) + 1e-12))

    # 300 stationary random-phase FFT surrogates
    rng = np.random.default_rng(seed)
    Y_raw = np.fft.rfft(y)
    mag = np.abs(Y_raw)
    n_c05, n_c15, n_goe, n_moe = [], [], [], []
    for _ in range(n_surr):
        ph = rng.uniform(0, 2 * np.pi, len(Y_raw))
        ph[0] = 0.0
        if N % 2 == 0:
            ph[-1] = 0.0
        ys = np.fft.irfft(mag * np.exp(1j * ph), n=N)
        ys = (ys - np.mean(ys)) / (np.std(ys) + 1e-12)
        s05, s15, sg, sm, _ = eval_sig(ys)
        n_c05.append(s05); n_c15.append(s15); n_goe.append(sg); n_moe.append(sm)

    def zscore(val, arr):
        arr = np.array(arr)
        return round(float((val - np.mean(arr)) / (np.std(arr) + 1e-12)), 2)

    # Count odd<->even parity sign flips across rolling 20-yr windows
    flips = int(np.sum(np.diff(np.sign(rvals)) != 0)) if len(rvals) > 1 else 0
    return {
        "coh_05": round(c05, 3), "z_05": zscore(c05, n_c05),
        "coh_15": round(c15, 3), "z_15": zscore(c15, n_c15),
        "glob_oe_ratio": round(float(np.exp(goe)), 3), "z_glob_oe": zscore(goe, n_goe),
        "meta_oe_ratio": round(float(np.exp(moe)), 3), "z_meta_oe": zscore(moe, n_moe),
        "flips_20yr": flips, "n_wins": len(roll_wins),
        "bien_pwr_pct": round(100.0 * bien_frac, 1),
        "peak_season": acm.MONTH_NAMES[pk_m],
    }


def main():
    print("=== Biennial (0.5 cpy / 2-Year) Persistent & Metastable Odd/Even Impulse Audit (300 FFT Nulls) ===")
    print(f"{'Index':10s} {'Group':10s} | {'coh0.5':6s} {'Z_0.5':7s} | {'coh1.5':6s} {'Z_1.5':7s} | {'GlobOE':6s} {'Z_gOE':6s} | {'MetaOE':6s} {'Z_mOE':6s} {'Flips':5s} | {'BienPwr'}")
    print("-" * 112)
    out = {}
    for i, (name, grp, path) in enumerate(ALL_INDICES):
        t, y, months = acm.load_clean_monthly(path)
        r = biennial_stats(t, y, months, n_surr=300, seed=300 + i)
        r["group"] = grp
        out[name] = r
        print(f"{name:10s} {grp:10s} | {r['coh_05']:.3f}  {r['z_05']:+6.2f}σ | {r['coh_15']:.3f}  {r['z_15']:+6.2f}σ | "
              f"{r['glob_oe_ratio']:5.2f}x {r['z_glob_oe']:+5.2f}σ | {r['meta_oe_ratio']:5.2f}x {r['z_meta_oe']:+5.2f}σ "
              f"{r['flips_20yr']:2d}/{r['n_wins']:2d} | {r['bien_pwr_pct']:5.1f}%")
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
