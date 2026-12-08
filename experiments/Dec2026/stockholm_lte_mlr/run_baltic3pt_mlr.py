#!/usr/bin/env python3
"""
Pure-Python LTE_MLR Fit on baltic_3pt_na.dat (3-pt basin-averaged non-annual Baltic MSL)
and Spectral Reconciliation with WKsiBC.png Aliased Lines (highlighting the P14 Pole Tide
at 0.8445 cpy = 2*(f_D - 13) + Draconic/Tropical/Perigee comb).
"""
import copy
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DIR = ROOT / "Dec2026/stockholm_lte_mlr"
AP_DIR = ROOT / "Dec2026/wismar_baltic_aperture"
sys.path.insert(0, str(AP_DIR))
sys.path.insert(0, str(DIR))
import LTE_MLR
from run_stockholm_mlr import WKSIBC_LINES, corr, ma12, dft_amp, eval_stockholm, WISMAR_P, WARNE_P

BAL3_SRC = ROOT / "Dec2026/data/baltic_3pt_na.dat"


def main():
    raw = np.loadtxt(BAL3_SRC)
    nz = raw[raw[:, 1] != 0.0]
    t = nz[:, 0]
    y = LTE_MLR.normalize_rms_y(nz[:, 1])
    print(f"=== baltic_3pt_na.dat ({t[0]:.2f}-{t[-1]:.2f}, N={len(t)}) PURE-PYTHON LTE_MLR & WKsiBC RECONCILIATION ===\n")

    # 1. Pure-Python LTE_MLR fits on baltic_3pt_na.dat
    res = {}
    res["wisp_1940_70_H8"]  = eval_stockholm("baltic_3pt_na (Wismar .p, H=1..8)",      t, y, WISMAR_P, list(range(1,9)),  1940, 1970)
    res["wisp_1940_70_H16"] = eval_stockholm("baltic_3pt_na (Wismar .p, H=1..16)",     t, y, WISMAR_P, list(range(1,17)), 1940, 1970)
    res["wisp_2000_25_H16"] = eval_stockholm("baltic_3pt_na (Wismar .p, H=1..16)",     t, y, WISMAR_P, list(range(1,17)), 2000, 2025)
    res["warn_1940_70_H16"] = eval_stockholm("baltic_3pt_na (Warne .p,  H=1..16)",     t, y, WARNE_P,  list(range(1,17)), 1940, 1970)
    res["warn_2000_25_H16"] = eval_stockholm("baltic_3pt_na (Warne .p,  H=1..16)",     t, y, WARNE_P,  list(range(1,17)), 2000, 2025)
    res["wisp_pol_1940_70"] = eval_stockholm("baltic_3pt_na (Wismar .p + 5it polish)", t, y, WISMAR_P, list(range(1,17)), 1940, 1970, polish_iters=5)
    res["wisp_pol_2000_25"] = eval_stockholm("baltic_3pt_na (Wismar .p + 5it polish)", t, y, WISMAR_P, list(range(1,17)), 2000, 2025, polish_iters=5)

    # 2. Spectral reconciliation against WKsiBC.png aliased lines (0.05 .. 5.80 cpy)
    print("\n=== SPECTRAL RECONCILIATION WITH WKsiBC.png ALIASED LINES (baltic_3pt_na OBS vs LTE_MLR MODEL) ===")
    mod_ref = np.array(res["wisp_pol_1940_70"]["mod"])
    fs_grid = np.linspace(0.05, 5.80, 4000)
    amp_obs = dft_amp(t, y, fs_grid)
    amp_mod = dft_amp(t, mod_ref, fs_grid)
    med_obs = float(np.median(amp_obs))
    med_mod = float(np.median(amp_mod))

    # Find #1 global spectral peak in observed baltic_3pt_na.dat!
    i_top = int(np.argmax(amp_obs))
    print(f"  >>> #1 GLOBAL SPECTRAL PEAK in baltic_3pt_na.dat: f = {fs_grid[i_top]:.4f} cpy (T = {1.0/fs_grid[i_top]:.3f} yr = {12.0/fs_grid[i_top]:.2f} mo), SNR = {amp_obs[i_top]/med_obs:.1f}x median! <<<\n")

    print(f"  {'WKsiBC Label':<13s} | {'Chart':>6s} | {'Exact Alias Formula':<27s} | {'Obs Peak(SNR)':>14s} | {'Mod Peak(SNR)':>14s} | Match?")
    print("  " + "-" * 94)
    line_table = []
    for lbl, f_chart, f_exact, formula in WKSIBC_LINES:
        if f_chart > 5.75:
            continue
        win = (fs_grid >= f_exact - 0.025) & (fs_grid <= f_exact + 0.025)
        io = np.argmax(amp_obs[win]); im = np.argmax(amp_mod[win])
        f_o = float(fs_grid[win][io]); snr_o = float(amp_obs[win][io] / med_obs)
        f_m = float(fs_grid[win][im]); snr_m = float(amp_mod[win][im] / med_mod)
        match = "YES" if (snr_o >= 1.8 and snr_m >= 1.8) else ("OBS" if snr_o >= 1.8 else "weak")
        print(f"  {lbl:<13s} | {f_chart:6.3f} | {formula:<27s} | {f_o:5.3f} ({snr_o:4.1f}x) | {f_m:5.3f} ({snr_m:4.1f}x) | {match}")
        line_table.append({
            "label": lbl, "f_chart": f_chart, "f_exact": f_exact, "formula": formula,
            "obs_f": f_o, "obs_snr": snr_o, "mod_f": f_m, "mod_snr": snr_m, "match": match,
        })

    out = {
        "t": t.tolist(), "obs": y.tolist(),
        "top_peak_f": float(fs_grid[i_top]), "top_peak_snr": float(amp_obs[i_top] / med_obs),
        "results": res,
        "fs_grid": fs_grid.tolist(), "amp_obs": amp_obs.tolist(), "amp_mod": amp_mod.tolist(),
        "line_table": line_table,
    }
    out_path = DIR / "baltic3pt_mlr_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
