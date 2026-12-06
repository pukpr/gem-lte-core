#!/usr/bin/env python3
"""
Regularized 4-Parameter Signed Cosine/Sine Mirror-Parity Spectral-First MZI
===========================================================================
Holds (besk=0.2, impA=impB=-1.0, bg=0.2) fixed at neutral cold defaults so
Stage 1 Spectral DE (signed Re/Im + symmetric/anti-symmetric 1.0 cpy mirror
parity) optimizes ONLY the 4 physical core parameters (k1, k2, asym, delB),
before dipping into enso_opt (DLOD_REF=FALSE) for final temporal tuning.
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, str(Path(__file__).parent))
import run_spectral_first_mzi as sfm
import run_spectral_cs_parity as csp

ROOT = sfm.ROOT
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/spectral_cs_parity_reg"


def reg_loss(params4, t_grid, tide, Y_std, tr_mask, win,
             obs_re, obs_im, obs_cs, obs_ca, obs_ss, obs_sa,
             band_mask, idxs_base, shift_1cpy):
    k1, k2, asym, delB = params4
    return csp.cs_parity_loss(
        [k1, k2, asym, delB, 0.2, 1.0],
        t_grid, tide, Y_std, tr_mask, win,
        obs_re, obs_im, obs_cs, obs_ca, obs_ss, obs_sa,
        band_mask, idxs_base, shift_1cpy,
    )


def solve_fold(args):
    dec, t_grid, tide, Y, valid_mask, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    t0 = time.time()

    tr_mask = valid_mask & ((t_grid < ex_s) | (t_grid > ex_e))
    Y_std = np.zeros_like(Y)
    Y_std[tr_mask] = (Y[tr_mask] - Y[tr_mask].mean(axis=0, keepdims=True)) / (Y[tr_mask].std(axis=0, keepdims=True) + 1e-12)

    dt = float(np.median(np.diff(t_grid)))
    freqs = np.fft.rfftfreq(len(t_grid), d=dt)
    win = np.hanning(len(t_grid))
    band_mask = (freqs >= 0.08) & (freqs <= 2.45)
    shift_1cpy = int(round(1.0 / (freqs[1] - freqs[0])))
    idxs_base = np.where((freqs >= 0.08) & (freqs <= 0.45))[0]

    O_fft = np.fft.rfft(Y_std * win[:, None], axis=0)
    obs_re = np.real(O_fft[band_mask])
    obs_im = np.imag(O_fft[band_mask])
    ore_lo, ore_hi = np.real(O_fft[shift_1cpy - idxs_base]), np.real(O_fft[idxs_base + shift_1cpy])
    oim_lo, oim_hi = np.imag(O_fft[shift_1cpy - idxs_base]), np.imag(O_fft[idxs_base + shift_1cpy])
    obs_cs, obs_ca = ore_lo + ore_hi, ore_lo - ore_hi
    obs_ss, obs_sa = oim_lo + oim_hi, oim_lo - oim_hi

    bounds = [
        (0.10, 0.35),   # k1 (modest/physical)
        (0.05, 0.95),   # k2
        (1.0,  6.5),    # asym
        (0.0,  0.95),   # delB
    ]
    res = differential_evolution(
        reg_loss,
        bounds=bounds,
        args=(t_grid, tide, Y_std, tr_mask, win,
              obs_re, obs_im, obs_cs, obs_ca, obs_ss, obs_sa,
              band_mask, idxs_base, shift_1cpy),
        maxiter=45, popsize=10, tol=1e-3, polish=False, seed=5000 + te_s,
    )
    k1, k2, asym, delB = [float(v) for v in res.x]
    spec_score = round(-float(res.fun), 4)

    p = json.loads(json.dumps(cold_p))
    p["ltep"] = [k1, k2]
    p["harm"] = list(sfm.MOD_HARM)
    p["asym"] = asym
    p["delB"] = -delB
    p["besk"] = 0.2
    p["impA"] = -1.0
    p["impB"] = -1.0

    d = OUT_DIR / f"CS_REG_{te_s}"
    sfm.run_enso_stage(d, p, ex_s, ex_e, metric="CC", init_dir=True)
    sc = sfm.eval_and_score(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    sc["spec_score"] = spec_score
    sc["spec_seed"] = {"k": [round(k1, 3), round(k2, 3)], "asym": round(asym, 2), "delB": round(delB, 3)}
    sc["elapsed_s"] = round(time.time() - t0, 1)
    return te_s, sc


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(sfm.COLD_SEED.read_text())

    print("Extracting exact pure-dLOD Z52 Tide(t)...", flush=True)
    t_grid, tide, Y, valid_mask = sfm.extract_pure_dlod_tide(cold_p)

    jobs = [(dec, t_grid, tide, Y, valid_mask, cold_p) for dec in sfm.DECADES]
    print("Launching 14 Regularized 4-Param CS-Parity -> Temporal-Polish folds (DLOD_REF=FALSE)...", flush=True)
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for te_s, sc in ex.map(solve_fold, jobs):
            results[te_s] = sc
            print(f"  [CS_REG {te_s}s] TR={sc['mean_tr']:+.4f} VAL={sc['mean_val']:+.4f} TE={sc['mean_te']:+.4f} "
                  f"dLOD={sc['dlod']:.4f} r_mir={sc['mir_m']:+.3f} spec={sc['spec_score']:.3f} seed={sc['spec_seed']} ({sc['elapsed_s']}s)", flush=True)

    cj = json.loads(sfm.COLD_JSON.read_text())
    cold_te = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    wj = json.loads(sfm.WARM_JSON.read_text())
    warm_te = [r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]

    rows = [results[d[0]] for d in sfm.DECADES]
    te_m = float(np.mean([r["mean_te"] for r in rows]))
    tr_m = float(np.mean([r["mean_tr"] for r in rows]))
    va_m = float(np.mean([r["mean_val"] for r in rows]))
    dl_m = float(np.mean([r["dlod"] for r in rows]))
    mm_m = float(np.mean([r["mir_m"] for r in rows]))
    pos = sum(r["mean_te"] > 0 for r in rows)
    st = sfm.stitched_legs({d[0]: results[d[0]]["dir"] for d in sfm.DECADES})
    st_m = float(np.mean(list(st.values())))
    pct = 100.0 * te_m / float(np.mean(warm_te))

    print(f"\nFinished in {time.time() - t0:.1f}s!")
    print("=== Regularized 4-Param CS-Parity Spectral-First -> Temporal Polish (DLOD_REF=FALSE) ===")
    print(f"  CS_PARITY_REG    : TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14, {pct:5.1f}%) "
          f"| dLOD={dl_m:.4f} | r_mir(M)={mm_m:+.3f} | st={st_m:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
    print(f"  COLD_NEUTRAL ref : TE={np.mean(cold_te):+.4f} (12/14, 69.2%) | WARM_BENCH ref : TE={np.mean(warm_te):+.4f} (14/14)")

    out_json = ROOT / "Dec2026/enso_mzi_decoder/spectral_cs_parity_reg_results.json"
    summary = {
        "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
        "pos_decades": pos, "pct_of_warm": round(pct, 1),
        "mean_dlod": round(dl_m, 4), "mean_mir_m": round(mm_m, 4),
        "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
        "per_decade": {str(d[0]): results[d[0]] for d in sfm.DECADES},
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
