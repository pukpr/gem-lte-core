#!/usr/bin/env python3
"""
Exact Duplication of Gist 0b7ac85fad1ea36f65a9b50d6c30958b (LTE_MLR.py)
on Wismar (8d_wismar.dat), Warnemunde (warnemunde.dat), and baltic.dat.
Uses LTE_MLR.run_loop_time_series and LTE_MLR.compute_metrics verbatim!
"""
import copy
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DIR = ROOT / "Dec2026/wismar_baltic_aperture"
sys.path.insert(0, str(DIR))
import LTE_MLR

WISMAR_DAT = DIR / "8d_wismar.dat"
WISMAR_P   = json.loads((DIR / "8d_wismar.dat.p").read_text())
WARNE_DAT  = ROOT / "Dec2026/baltic_gauges4/warnemunde.dat"
WARNE_P    = json.loads((DIR / "warne.dat.p").read_text())
BALTIC_DAT = ROOT / "Dec2026/data/baltic.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def eval_verbatim(label, dat_path, base_params, harmonics, low, high, polish_iters=0):
    t, y = LTE_MLR.read_two_column_csv(str(dat_path))
    y = LTE_MLR.normalize_rms_y(y)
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
    r_all = corr(y, mod)
    r_tr12 = corr(ma12(y)[m_tr], ma12(mod)[m_tr])
    r_ho12 = corr(ma12(y)[m_ho], ma12(mod)[m_ho])
    print(f"  {label:<44s} | H={len(harmonics):2d} | [{int(low)}-{int(high)} HO] "
          f"TR={r_tr:+.4f} (12m {r_tr12:+.4f}) | HO={r_ho:+.4f} (12m {r_ho12:+.4f}) | Full={r_all:+.4f}")
    return {
        "label": label, "low": low, "high": high, "n_harm": len(harmonics),
        "TR": r_tr, "HO": r_ho, "TR_12m": r_tr12, "HO_12m": r_ho12, "Full": r_all,
        "t": t.tolist(), "obs": y.tolist(), "mod": mod.tolist(), "forcing": forcing.tolist(),
    }


def main():
    print("=== EXACT VERBATIM LTE_MLR.py DUPLICATION (Gist 0b7ac85fad1ea36f65a9b50d6c30958b) ===\n")
    out = {}

    # 1. WISMAR (8d_wismar.dat with 8d_wismar.dat.p)
    print("--- 1. WISMAR (8d_wismar.dat, 1848.5-2023.8) ---")
    out["wismar_1940_70_H1"]  = eval_verbatim("Wismar (8d.dat.p, H=1)",        WISMAR_DAT, WISMAR_P, [1],              1940, 1970)
    out["wismar_1940_70_H8"]  = eval_verbatim("Wismar (8d.dat.p, H=1..8)",     WISMAR_DAT, WISMAR_P, list(range(1,9)), 1940, 1970)
    out["wismar_1940_70_H16"] = eval_verbatim("Wismar (8d.dat.p, H=1..16)",    WISMAR_DAT, WISMAR_P, list(range(1,17)),1940, 1970)
    out["wismar_2000_25_H8"]  = eval_verbatim("Wismar (8d.dat.p, H=1..8)",     WISMAR_DAT, WISMAR_P, list(range(1,9)), 2000, 2025)
    out["wismar_2000_25_H16"] = eval_verbatim("Wismar (8d.dat.p, H=1..16)",    WISMAR_DAT, WISMAR_P, list(range(1,17)),2000, 2025)

    # 2. WARNEMUNDE (warnemunde.dat with warne.dat.p & 8d_wismar.dat.p)
    print("\n--- 2. WARNEMUNDE (warnemunde.dat) ---")
    out["warne_1940_70_H16"]  = eval_verbatim("Warnemunde (warne.dat.p, H=16)",WARNE_DAT,  WARNE_P,  list(range(1,17)),1940, 1970)
    out["warne_2000_25_H16"]  = eval_verbatim("Warnemunde (warne.dat.p, H=16)",WARNE_DAT,  WARNE_P,  list(range(1,17)),2000, 2025)
    out["warne_wisp_1940_70"] = eval_verbatim("Warnemunde (Wismar .p, H=16)",  WARNE_DAT,  WISMAR_P, list(range(1,17)),1940, 1970)

    # 3. BALTIC (baltic.dat with 8d_wismar.dat.p & warne.dat.p — ZERO-SHOT transfer!)
    print("\n--- 3. BALTIC (baltic.dat, 1880.5-2025.5) — ZERO-SHOT & POLISHED ---")
    out["baltic_wisp_1940_70_H8"]  = eval_verbatim("baltic.dat (Wismar .p, H=1..8)",  BALTIC_DAT, WISMAR_P, list(range(1,9)), 1940, 1970)
    out["baltic_wisp_1940_70_H16"] = eval_verbatim("baltic.dat (Wismar .p, H=1..16)", BALTIC_DAT, WISMAR_P, list(range(1,17)),1940, 1970)
    out["baltic_wisp_2000_25_H8"]  = eval_verbatim("baltic.dat (Wismar .p, H=1..8)",  BALTIC_DAT, WISMAR_P, list(range(1,9)), 2000, 2025)
    out["baltic_wisp_2000_25_H16"] = eval_verbatim("baltic.dat (Wismar .p, H=1..16)", BALTIC_DAT, WISMAR_P, list(range(1,17)),2000, 2025)
    out["baltic_warn_1940_70_H16"] = eval_verbatim("baltic.dat (Warne .p, H=1..16)",  BALTIC_DAT, WARNE_P,  list(range(1,17)),1940, 1970)
    out["baltic_warn_2000_25_H16"] = eval_verbatim("baltic.dat (Warne .p, H=1..16)",  BALTIC_DAT, WARNE_P,  list(range(1,17)),2000, 2025)

    # Light simple_descent polish (10 iters) on baltic.dat starting from Wismar .p
    out["baltic_wisp_pol_1940_70"] = eval_verbatim("baltic.dat (Wismar .p + 10it)",   BALTIC_DAT, WISMAR_P, list(range(1,17)),1940, 1970, polish_iters=10)
    out["baltic_wisp_pol_2000_25"] = eval_verbatim("baltic.dat (Wismar .p + 10it)",   BALTIC_DAT, WISMAR_P, list(range(1,17)),2000, 2025, polish_iters=10)

    out_path = DIR / "lte_mlr_verbatim_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
