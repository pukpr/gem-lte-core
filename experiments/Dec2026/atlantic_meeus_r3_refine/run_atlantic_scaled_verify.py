#!/usr/bin/env python3
"""
Fix Stage 1 -> Stage 2 manifold scaling (unit std(R)) so Ada starts right at
Stage 1's AMO=+0.70 / TNA=+0.67 / NAO=+0.51, test weak beta-plane Bessel
(besk = 0.00, 0.02, 0.04), and audit Stockholm MSL tidal power-spectrum alignment!
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/paul/gemini/gem-lte-core/experiments/Dec2026/atlantic_meeus_r3_refine")
import run_atlantic_meeus_r3_refine as A

OUT_DIR = A.OUT_DIR


def main():
    t_f, p_opt, O_opt = A.optimize_atlantic_meeus_r3()
    # Compute exact unnormalized R std on train so we scale B5 & B4 by 1/std(R)
    # -> Ada's manifold R has std = 1.000, matching Stage 1's exact C1, C2, C3!
    s_imp = np.abs(np.sin(np.pi * (t_f - p_opt["B6"])))
    pw = float(np.clip(p_opt["B7"], 4.0, 400.0))
    P = p_opt["B5"] * np.where(s_imp > 1e-12, s_imp ** pw, 0.0)
    Q = (O_opt + p_opt["B3"]) * P + p_opt["B4"]
    R_raw = np.empty(len(t_f))
    R_raw[0] = 0.0
    b8 = float(np.clip(p_opt["B8"], 0.85, 0.9995))
    for i in range(1, len(t_f)):
        R_raw[i] = b8 * R_raw[i - 1] + Q[i]
    sR = float(np.std(R_raw[t_f < 2000.0]))
    print(f"\nScaling B5 & B4 by 1/sR (sR = {sR:.3f}) so Ada manifold std = 1.000!", flush=True)
    p_sc = dict(p_opt)
    p_sc["B5"] = p_opt["B5"] / sR
    p_sc["B4"] = p_opt["B4"] / sR

    cases = [
        ("ATL4_Scaled_Besk000_TRI9_HO2000", 0.00, "TRI9", True,  30),
        ("ATL4_Scaled_Besk002_TRI9_HO2000", 0.02, "TRI9", True,  30),
        ("ATL4_Scaled_Besk004_TRI9_HO2000", 0.04, "TRI9", True,  30),
        ("ATL4_Scaled_Besk002_TRI9_Full",   0.02, "TRI9", False, 35),
    ]
    res_path = OUT_DIR / "atlantic_meeus_r3_refine_results.json"
    results = json.loads(res_path.read_text())

    print(f"\n{'Case':32s} | {'besk':>5s} | {'Mean TR/HO (raw)':>16s} | {'Mean TR/HO (9mo)':>16s} | Per-leg TR_9mo / HO_9mo")
    print("-" * 124)
    for tag, bk, flt, ho, to in cases:
        r = A.run_ada_stage2(tag, t_f, p_sc, O_opt, bk, flt, ho, to)
        results[tag] = r
        pl = "  ".join(f"{k[:3]}:{v['TR_9mo']:+.2f}/{v['HO_9mo']:+.2f}" for k, v in r["per_leg"].items())
        print(f"{tag:32s} | {bk:5.2f} | {r['mean_TR_raw']:+.3f} / {r['mean_HO_raw']:+.3f}    | {r['mean_TR_9mo']:+.3f} / {r['mean_HO_9mo']:+.3f}    | {pl}", flush=True)

    # Audit Stockholm MSL power spectrum alignment on the best weak-Bessel model!
    sto = np.loadtxt(OUT_DIR / "ATL4_Scaled_Besk002_TRI9_Full/lte_results.4.csv", delimiter=",")
    t_s, mod_s, obs_s = sto[:, 0], sto[:, 1], sto[:, 2]
    obs_z = (obs_s - np.mean(obs_s)) / np.std(obs_s)
    mod_z = (mod_s - np.mean(mod_s)) / np.std(mod_s)
    freqs = np.fft.rfftfreq(len(t_s), d=1.0 / 12.0)
    p_obs = np.abs(np.fft.rfft(obs_z)) ** 2
    p_mod = np.abs(np.fft.rfft(mod_z)) ** 2
    p_obs /= np.mean(p_obs[1:])
    p_mod /= np.mean(p_mod[1:])

    # Key Stockholm tidal / pole-tide spectral lines (cpy)
    tidal_lines = [
        ("Nodal (18.60 yr)",       0.05376),
        ("Perigee (8.85 yr)",      0.11299),
        ("CW-Ann Beat (6.37 yr)",  0.15680),
        ("Mm alias (3.91 yr)",     0.25553),
        ("Mf alias (3.80 yr)",     0.26296),
        ("Draconic alias (2.37y)", 0.42200),
        ("Biennial (2.00 yr)",     0.50000),
        ("CW Pole Tide (1.186y)",  0.84320),
        ("Annual Mirror (1.00y)",  1.00000),
    ]
    spec_audit = {}
    print("\n=== STOCKHOLM MSL POWER SPECTRUM ALIGNMENT (SNR = Peak / Mean PSD) ===")
    for nm, f0 in tidal_lines:
        m = np.abs(freqs - f0) <= 0.015
        snr_o = float(np.max(p_obs[m]))
        snr_m = float(np.max(p_mod[m]))
        spec_audit[nm] = {"freq_cpy": f0, "obs_SNR": round(snr_o, 2), "mod_SNR": round(snr_m, 2)}
        print(f"  {nm:24s} ({f0:.4f} cpy): Obs SNR = {snr_o:6.2f}x  |  Model SNR = {snr_m:6.2f}x")

    # Spectral log-power correlation across 0.03 .. 1.2 cpy
    band = (freqs >= 0.03) & (freqs <= 1.20)
    cc_psd = float(np.corrcoef(np.log10(p_obs[band] + 1e-6), np.log10(p_mod[band] + 1e-6))[0, 1])
    print(f"  Band log-PSD correlation (0.03-1.20 cpy): r = {cc_psd:+.4f}")

    results["stockholm_spectrum_audit"] = {"lines": spec_audit, "band_log_psd_cc": round(cc_psd, 4)}
    res_path.write_text(json.dumps(results, indent=2))
    print("\nUpdated atlantic_meeus_r3_refine_results.json")


if __name__ == "__main__":
    main()
