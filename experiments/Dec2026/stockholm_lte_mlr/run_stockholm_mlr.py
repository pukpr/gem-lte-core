#!/usr/bin/env python3
"""
Pure-Python LTE_MLR Fit on Stockholm MSL (1889.0-2024.92, N=1632) & Spectral
Reconciliation with the Aliased Lines in WKsiBC.png (D, T, P, AD, d, P14, Ssa).
"""
import copy
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DIR = ROOT / "Dec2026/stockholm_lte_mlr"
DIR.mkdir(parents=True, exist_ok=True)
AP_DIR = ROOT / "Dec2026/wismar_baltic_aperture"
sys.path.insert(0, str(AP_DIR))
import LTE_MLR

STOCK_SRC = ROOT / "Dec2026/baltic_gauges4/stockholm.dat"
WISMAR_P  = json.loads((AP_DIR / "8d_wismar.dat.p").read_text())
WARNE_P   = json.loads((AP_DIR / "warne.dat.p").read_text())

# Exact WKsiBC.png labeled Stockholm spectral lines (cpy) & analytical tidal alias formulas
YEAR_D = float(WISMAR_P["Year"])  # 365.2495755
F_D = YEAR_D / 27.21222   # 13.42227 cpy (Draconic)
F_T = YEAR_D / 27.32166   # 13.36850 cpy (Tropical)
F_A = YEAR_D / 27.55455   # 13.25551 cpy (Anomalistic)
F_N = 1.0 / 18.6129       #  0.05373 cpy (Nodal)
F_P = 1.0 / 8.8504        #  0.11299 cpy (Perigee)

WKSIBC_LINES = [
    ("Biennial T", 0.130, 0.5 - (F_T - 13.0),         "0.5 − (f_T − 13) = 0.1315"),
    ("d (1−2D)",   0.158, 1.0 - 2.0*(F_D - 13.0),     "1 − 2(f_D − 13)  = 0.1555"),
    ("P (2×Perig)",0.220, 2.0*F_P,                    "2 × f_perigee    = 0.2260"),
    ("AD (A+D)",   0.320, 27.0 - (F_A + F_D),         "27 − (f_A + f_D) = 0.3222"),
    ("T (Trop)",   0.370, F_T - 13.0,                 "f_T − 13         = 0.3685"),
    ("D (Drac)",   0.420, F_D - 13.0,                 "f_D − 13         = 0.4223"),
    ("D (1−D)",    0.580, 14.0 - F_D,                 "14 − f_D         = 0.5777"),
    ("D/CW (P14)", 0.850, 2.0*(F_D - 13.0),           "2(f_D − 13)      = 0.8445"),
    ("Ann",        1.000, 1.000,                      "1.000 (Annual)"),
    ("P (1+P)",    1.220, 1.0 + 2.0*F_P,              "1 + 2 f_perigee  = 1.2260"),
    ("D (1+D)",    1.420, 1.0 + (F_D - 13.0),         "1 + (f_D − 13)   = 1.4223"),
    ("Ssa",        1.990, 2.000,                      "2.000 (Semi-annual)"),
    ("D (2+D)",    2.430, 2.0 + (F_D - 13.0),         "2 + (f_D − 13)   = 2.4223"),
    ("D (3+D)",    3.400, 3.0 + (F_D - 13.0),         "3 + (f_D − 13)   = 3.4223"),
    ("P (4+P)",    4.230, 4.0 + 2.0*F_P,              "4 + 2 f_perigee  = 4.2260"),
    ("T (5+T)",    5.370, 5.0 + (F_T - 13.0),         "5 + (f_T − 13)   = 5.3685"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def dft_amp(t, y, fs):
    y0 = y - np.mean(y)
    ang = -2.0 * np.pi * np.outer(fs, t - t[0])
    c = (np.cos(ang) + 1j * np.sin(ang)) @ y0 / len(y0)
    return 2.0 * np.abs(c)


def eval_stockholm(label, t, y, base_params, harmonics, low, high, polish_iters=0):
    params = copy.deepcopy(base_params)
    params["Harmonics"] = list(harmonics)
    if polish_iters > 0:
        LTE_MLR.use_pearson = True
        LTE_MLR.use_random = False
        LTE_MLR.time_series_name = label
        res = LTE_MLR.simple_descent(
            t, y, LTE_MLR.model_step_algorithm, params,
            metric_fn=LTE_MLR.compute_metrics_region,
            step=0.02, max_iters=polish_iters, tol=1e-9,
            verbose=False, Time_Low=low, Time_High=high,
        )
        params = res["best_params"]

    mask = LTE_MLR.build_mask(t, low, high, True)
    mod, _, forcing = LTE_MLR.run_loop_time_series(t, LTE_MLR.clone_series(y), LTE_MLR.model_step_algorithm, params, mask)
    m_tr = mask
    m_ho = ~mask
    r_tr = corr(y[m_tr], mod[m_tr])
    r_ho = corr(y[m_ho], mod[m_ho])
    r_tr12 = corr(ma12(y)[m_tr], ma12(mod)[m_tr])
    r_ho12 = corr(ma12(y)[m_ho], ma12(mod)[m_ho])
    r_all = corr(y, mod)
    print(f"  {label:<42s} | [{int(low)}-{int(high)} HO] TR={r_tr:+.4f} (12m {r_tr12:+.4f}) "
          f"| HO={r_ho:+.4f} (12m {r_ho12:+.4f}) | Full={r_all:+.4f}")
    return {
        "label": label, "low": low, "high": high, "n_harm": len(harmonics),
        "TR": r_tr, "HO": r_ho, "TR_12m": r_tr12, "HO_12m": r_ho12, "Full": r_all,
        "mod": mod.tolist(), "forcing": forcing.tolist(),
    }


def main():
    raw = np.loadtxt(STOCK_SRC)
    nz = raw[raw[:, 1] != 0.0]
    t = nz[:, 0]
    y = LTE_MLR.normalize_rms_y(nz[:, 1])
    print(f"=== STOCKHOLM MSL (1889.0-2024.92, N={len(t)}) PURE-PYTHON LTE_MLR & WKsiBC RECONCILIATION ===\n")

    # 1. Pure-Python LTE_MLR fits on Stockholm (zero-shot Wismar/Warne seeds + 5-iter polish)
    res = {}
    res["wisp_1940_70_H8"]  = eval_stockholm("Stockholm (Wismar .p, H=1..8)",       t, y, WISMAR_P, list(range(1,9)),  1940, 1970)
    res["wisp_1940_70_H16"] = eval_stockholm("Stockholm (Wismar .p, H=1..16)",      t, y, WISMAR_P, list(range(1,17)), 1940, 1970)
    res["wisp_2000_25_H16"] = eval_stockholm("Stockholm (Wismar .p, H=1..16)",      t, y, WISMAR_P, list(range(1,17)), 2000, 2025)
    res["warn_1940_70_H16"] = eval_stockholm("Stockholm (Warne .p,  H=1..16)",      t, y, WARNE_P,  list(range(1,17)), 1940, 1970)
    res["warn_2000_25_H16"] = eval_stockholm("Stockholm (Warne .p,  H=1..16)",      t, y, WARNE_P,  list(range(1,17)), 2000, 2025)
    res["wisp_pol_1940_70"] = eval_stockholm("Stockholm (Wismar .p + 5it polish)",  t, y, WISMAR_P, list(range(1,17)), 1940, 1970, polish_iters=5)
    res["wisp_pol_2000_25"] = eval_stockholm("Stockholm (Wismar .p + 5it polish)",  t, y, WISMAR_P, list(range(1,17)), 2000, 2025, polish_iters=5)

    # 2. Spectral reconciliation against WKsiBC.png aliased lines (0.05 .. 5.8 cpy, monthly Nyquist = 6.0 cpy)
    print("\n=== SPECTRAL RECONCILIATION WITH WKsiBC.png ALIASED LINES (STOCKHOLM OBS vs LTE_MLR MODEL) ===")
    mod_ref = np.array(res["wisp_pol_1940_70"]["mod"])
    fs_grid = np.linspace(0.05, 5.80, 4000)
    amp_obs = dft_amp(t, y, fs_grid)
    amp_mod = dft_amp(t, mod_ref, fs_grid)
    med_obs = float(np.median(amp_obs))
    med_mod = float(np.median(amp_mod))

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
        "results": res,
        "fs_grid": fs_grid.tolist(), "amp_obs": amp_obs.tolist(), "amp_mod": amp_mod.tolist(),
        "line_table": line_table,
    }
    out_path = DIR / "stockholm_mlr_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
