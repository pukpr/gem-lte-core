#!/usr/bin/env python3
"""
Spectral-First MZI Cold-Start -> Temporal Final Tuning Benchmark
================================================================
Tests operating in the FREQUENCY REALM first (where Mach-Zehnder interference
and the +6.19σ annual-carrier mirror symmetry live), dipping into the temporal
realm ONLY for final phase/amplitude tuning — all with DLOD_REF=FALSE (pure
solid-Earth dLOD calibration locked ON, ZERO warm climate seed):

  Arm 1 (SPEC_MZI_TO_CC):
    - Stage 1 (Pure Spectral Realm, Python Global DE):
        Extracts exact pure-dLOD Z52 Tide(t) from lt.exe once.
        Globally optimizes the 6 physical manifold parameters
        (k1, k2, asym, delB, besk, imp_scale) on each fold's training set
        using a purely spectral objective:
          J_spec = 0.60 * CC(log|M(f)|, log|O(f)|)_[0.08, 2.45 cpy]
                 + 0.25 * CC_folded_sidebands(M, O)_[1.0 +- f]
                 + 0.15 * Cyclostationary_BiCoherence_Match(M, O)_[Delta_f=1.0]
        (100% phase-invariant in power + explicitly rewards annual-comb mirror!)
    - Stage 2 (Temporal Dip):
        Hands the spectrally-discovered (k1, k2, asym, delB, besk, impA, impB)
        to enso_opt (DLOD_REF=FALSE, time-domain CC) for final temporal tuning.

  Arm 2 (NATIVE_FP_TO_CC):
    - Stage 1: Built-in enso_opt METRIC=FP (0.5*(CC + FP_CC), FB_LO=0.08,
               FB_HI=2.45, DLOD_REF=FALSE) starting from cold [0.20, -0.05].
    - Stage 2: Built-in enso_opt METRIC=CC (DLOD_REF=FALSE) final temporal polish.

Benchmarked across all 14 decades (1880-2020, 20-yr contiguous [10y Sealed Test
+ 10y Val] holdout) against pure-temporal arms, COLD_NEUTRAL (+0.1666), and
WARM_BENCH (+0.2408).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spec_mzi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
COLD_JSON = ROOT / "Dec2026/cold_seed_tier1/cold_seed_tier1.json"
WARM_JSON = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/spectral_first_mzi"

LEGS_6 = [
    ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
    ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
    ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def make_resp(nlegs=6):
    return f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
NM                             2
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           {nlegs}
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def extract_pure_dlod_tide(cold_p):
    """Extract exact pure-dLOD Z52 Tide(t) for every month via 12 Impulse_Smear probes."""
    bdir = OUT_DIR / "_tide_extract"
    bdir.mkdir(parents=True, exist_ok=True)
    lt_link = bdir / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, bdir / "dlod_ref.dat")
    (bdir / "lt.exe.resp").write_text(make_resp(2))
    for i in (1, 2):
        _, fn, src = LEGS_6[i - 1]
        shutil.copy2(src, bdir / fn)
        (bdir / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")

    t_grid = None
    tide_full = None
    for m in range(12):
        p = json.loads(json.dumps(cold_p))
        p["impA"] = 0.0
        p["impB"] = 0.0
        p["bg"] = 0.0
        p["offs"] = 0.0
        p["besk"] = 0.0
        p["delA"] = 0.0
        p["delB"] = (m + 0.1) / 12.0  # DPos = m -> DPos2 = (m + 6) % 12
        p["asym"] = 1.0
        p["ma"] = 0.0
        p["mp"] = 0.0
        p["mb"] = 0.0
        (bdir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        (bdir / "lt.exe.p.1").write_text(json.dumps(p, indent=2) + "\n")
        (bdir / "lt.exe.p.2").write_text(json.dumps(p, indent=2) + "\n")
        env = os.environ.copy()
        env.update({
            "DLOD_REF": "FALSE",  # Exact pure solid-Earth dLOD calibration!
            "EXCLUDE": "FALSE",
            "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
            "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
            "REFINE": "FALSE", "TEST_ONLY": "TRUE",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=bdir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        a = np.loadtxt(bdir / "lte_results.1.csv", delimiter=",")
        if t_grid is None:
            t_grid = a[:, 0]
            tide_full = np.zeros_like(t_grid)
        F = a[:, 3]
        dF = np.empty_like(F)
        dF[0] = F[0]
        dF[1:] = F[1:] - F[:-1]
        trunc = np.floor((t_grid - np.floor(t_grid)) * 12.0 + 1e-9).astype(int)
        dpos2 = (m + 6) % 12
        mask = (trunc == dpos2)
        tide_full[mask] = dF[mask]

    # Load all 6 observed series aligned to t_grid
    Y_list = []
    valid_mask = np.ones(len(t_grid), dtype=bool)
    for _, _, src_path in LEGS_6:
        arr = np.loadtxt(src_path)
        y_interp = np.interp(t_grid, arr[:, 0], arr[:, 1], left=0.0, right=0.0)
        valid_mask &= (t_grid >= 1880.0) & (t_grid <= 2025.0) & (np.abs(y_interp) > 1e-12)
        Y_list.append(y_interp)
    Y = np.column_stack(Y_list)
    return t_grid, tide_full, Y, valid_mask


def build_forcing_fast(t_grid, tide, asym, delB, besk, imp_scale):
    """Exact NumPy mirror of Calc_Pre_Bessel (Impulse_Smear + IIR cumsum) + Apply_Bessel."""
    trunc = np.floor((t_grid - np.floor(t_grid)) * 12.0 + 1e-9).astype(int)
    dpos = int(abs(delB) * 12.0) % 12
    dpos2 = (dpos + 6) % 12
    imp = np.where(trunc == dpos2, asym * tide, 0.0)
    F_pre = np.cumsum(imp)
    arg = 2.0 * np.pi * besk * F_pre
    impA = -imp_scale
    impB = -imp_scale
    bg = 0.2
    F = F_pre + impA * np.sin(arg) + impB * np.cos(arg) + bg * impB * np.cos(2.0 * arg)
    return F


def spectral_mzi_loss(params, t_grid, tide, Y_std, tr_mask, freqs, win,
                      obs_log_amp, obs_fold_lo, obs_fold_hi, obs_coh_p, obs_coh_m,
                      band_mask, idxs_base, shift_1cpy):
    """
    Pure Frequency-Realm MZI Objective:
      1. Phase-invariant log-power spectrum CC across [0.08, 2.45] cpy
      2. Annual-carrier folded sideband amplitude match (1.0 +- f)
      3. Cyclostationary bi-coherence match at Delta_f = 1.0 cpy
    """
    k1, k2, asym, delB, besk, imp_scale = params
    F_all = build_forcing_fast(t_grid, tide, asym, delB, besk, imp_scale)

    # Fit linear harmonic weights on training window
    F_tr = F_all[tr_mask]
    t_tr = (t_grid[tr_mask] - 1950.0) / 70.0
    tp = 2.0 * np.pi
    a1, a2 = tp * k1 * F_tr, tp * k2 * F_tr
    a3, a4 = tp * (k1 + k2) * F_tr, tp * (k2 - k1) * F_tr
    X_tr = np.column_stack([
        np.ones_like(F_tr), t_tr, t_tr * t_tr, F_tr,
        np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2),
        np.sin(a3), np.cos(a3), np.sin(a4), np.cos(a4),
    ])
    XtX = X_tr.T @ X_tr
    XtX[np.diag_indices_from(XtX)] += 0.01 * len(F_tr)
    coef = np.linalg.solve(XtX, X_tr.T @ Y_std[tr_mask])
    Y_hat = X_tr @ coef

    # Evaluate purely in the FREQUENCY REALM on the training window!
    # Mask out excluded gap by zero-padding demeaned training series on full grid
    M_grid = np.zeros((len(t_grid), 6))
    M_grid[tr_mask] = Y_hat - Y_hat.mean(axis=0, keepdims=True)
    M_fft = np.fft.rfft(M_grid * win[:, None], axis=0)
    M_amp = np.abs(M_fft)
    M_log = np.log(M_amp[band_mask] + 1e-4)

    # 1. Phase-invariant log-power spectrum CC across all 6 legs
    mc = M_log - M_log.mean(axis=0, keepdims=True)
    oc = obs_log_amp - obs_log_amp.mean(axis=0, keepdims=True)
    spec_ccs = np.sum(mc * oc, axis=0) / (np.sqrt(np.sum(mc * mc, axis=0) * np.sum(oc * oc, axis=0)) + 1e-12)
    s_power = float(np.mean(spec_ccs))

    # 2. Folded-carrier sideband amplitude match (1.0 - f and 1.0 + f)
    m_lo = M_amp[shift_1cpy - idxs_base]
    m_hi = M_amp[idxs_base + shift_1cpy]
    ml_c = m_lo - m_lo.mean(axis=0, keepdims=True)
    mh_c = m_hi - m_hi.mean(axis=0, keepdims=True)
    ol_c = obs_fold_lo - obs_fold_lo.mean(axis=0, keepdims=True)
    oh_c = obs_fold_hi - obs_fold_hi.mean(axis=0, keepdims=True)
    cc_lo = np.sum(ml_c * ol_c, axis=0) / (np.sqrt(np.sum(ml_c * ml_c, axis=0) * np.sum(ol_c * ol_c, axis=0)) + 1e-12)
    cc_hi = np.sum(mh_c * oh_c, axis=0) / (np.sqrt(np.sum(mh_c * mh_c, axis=0) * np.sum(oh_c * oh_c, axis=0)) + 1e-12)
    # Also reward internal mirror symmetry of model itself (matching observed +6.19σ)
    cc_mir = np.sum(ml_c * mh_c, axis=0) / (np.sqrt(np.sum(ml_c * ml_c, axis=0) * np.sum(mh_c * mh_c, axis=0)) + 1e-12)
    s_fold = float(0.4 * np.mean(cc_lo) + 0.4 * np.mean(cc_hi) + 0.2 * np.mean(cc_mir))

    # 3. Cyclostationary bi-coherence match at Delta_f = 1.0 cpy
    X0 = M_fft[idxs_base]
    Xp = M_fft[idxs_base + shift_1cpy]
    Xm = np.conj(M_fft[shift_1cpy - idxs_base])
    n0 = np.sqrt(np.sum(np.abs(X0) ** 2, axis=0)) + 1e-12
    np_ = np.sqrt(np.sum(np.abs(Xp) ** 2, axis=0)) + 1e-12
    nm_ = np.sqrt(np.sum(np.abs(Xm) ** 2, axis=0)) + 1e-12
    coh_p = np.abs(np.sum(np.conj(X0) * Xp, axis=0)) / (n0 * np_)
    coh_m = np.abs(np.sum(np.conj(X0) * Xm, axis=0)) / (n0 * nm_)
    s_coh = float(1.0 - 0.5 * (np.mean(np.abs(coh_p - obs_coh_p)) + np.mean(np.abs(coh_m - obs_coh_m))))

    return -(0.60 * s_power + 0.25 * s_fold + 0.15 * s_coh)


def comb_metrics(t, x):
    x = x - np.mean(x)
    win = np.hanning(len(x))
    dt = np.median(np.diff(t))
    freqs = np.fft.rfftfreq(len(x), d=dt)
    X = np.fft.rfft(x * win)
    amp = np.abs(X)
    df_grid = np.linspace(0.08, 0.45, 200)
    lo = np.interp(1.0 - df_grid, freqs, amp)
    hi = np.interp(1.0 + df_grid, freqs, amp)
    r_mir = float(np.corrcoef(lo, hi)[0, 1])
    return round(r_mir, 4)


def run_enso_stage(d: Path, p_init, ex_s, ex_e, metric="CC", init_dir=True):
    if init_dir:
        d.mkdir(parents=True, exist_ok=True)
        lt_link = d / "lt.exe"
        if not lt_link.exists():
            lt_link.symlink_to(ENSO_OPT)
        shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
        (d / "lt.exe.resp").write_text(make_resp(6))
        (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
        for i, (_, fn, src) in enumerate(LEGS_6, 1):
            shutil.copy2(src, d / fn)
            (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
            (d / f"lt.exe.p.{i}").write_text(json.dumps(p_init, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "FALSE",  # Pure solid-Earth dLOD calibration LOCKED ON!
        "EXCLUDE": "TRUE", "TRAIN_START": f"{ex_s:.1f}", "TRAIN_END": f"{ex_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
        "METRIC": metric,
    })
    if metric == "FP":
        env["FB_LO"] = "0.08"
        env["FB_HI"] = "2.45"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def eval_and_score(d: Path, te_s, te_e, va_s, va_e, ex_s, ex_e):
    env_e = os.environ.copy()
    env_e.update({
        "DLOD_REF": "TRUE",  # Evaluate trained lt.exe.p without overwriting!
        "EXCLUDE": "TRUE", "TRAIN_START": f"{ex_s:.1f}", "TRAIN_END": f"{ex_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "FALSE", "TEST_ONLY": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    trs, vas, tes = [], [], []
    mir_m, mir_f = 0.0, 0.0
    for i in range(1, 7):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o, f = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
        if i == 2:
            mir_m = comb_metrics(t, m)
            mir_f = comb_metrics(t, f)
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    pf = json.loads((d / "lt.exe.p").read_text())
    return {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "dlod": dlod_r, "mir_m": mir_m, "mir_f": mir_f,
        "final_ltep": [round(float(v), 4) for v in pf.get("ltep", [])],
        "final_asym": round(float(pf.get("asym", 0.0)), 3),
        "dir": str(d),
    }


def solve_fold(args):
    arm, dec, t_grid, tide, Y, valid_mask, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    t0 = time.time()

    if arm == "SPEC_MZI_TO_CC":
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
        O_amp = np.abs(O_fft)
        obs_log_amp = np.log(O_amp[band_mask] + 1e-4)
        obs_fold_lo = O_amp[shift_1cpy - idxs_base]
        obs_fold_hi = O_amp[idxs_base + shift_1cpy]
        O0 = O_fft[idxs_base]
        Op = O_fft[idxs_base + shift_1cpy]
        Om = np.conj(O_fft[shift_1cpy - idxs_base])
        no0 = np.sqrt(np.sum(np.abs(O0) ** 2, axis=0)) + 1e-12
        nop = np.sqrt(np.sum(np.abs(Op) ** 2, axis=0)) + 1e-12
        nom = np.sqrt(np.sum(np.abs(Om) ** 2, axis=0)) + 1e-12
        obs_coh_p = np.abs(np.sum(np.conj(O0) * Op, axis=0)) / (no0 * nop)
        obs_coh_m = np.abs(np.sum(np.conj(O0) * Om, axis=0)) / (no0 * nom)

        # Stage 1: Global Spectral DE over 6 physical manifold params (ZERO temporal CC!)
        # (k1, k2, asym, delB, besk, imp_scale)
        bounds = [
            (0.08, 0.45),   # k1
            (0.05, 1.05),   # k2 (allows both low-winding and high-winding!)
            (0.5,  7.0),    # asym (equatorial semi-annual comb)
            (0.0,  0.95),   # delB (annual impulse phase)
            (0.05, 0.45),   # besk
            (0.2,  3.5),    # imp_scale (-impA = -impB)
        ]
        res = differential_evolution(
            spectral_mzi_loss,
            bounds=bounds,
            args=(t_grid, tide, Y_std, tr_mask, freqs, win,
                  obs_log_amp, obs_fold_lo, obs_fold_hi, obs_coh_p, obs_coh_m,
                  band_mask, idxs_base, shift_1cpy),
            maxiter=45, popsize=10, tol=1e-3, polish=False, seed=3000 + te_s,
        )
        k1, k2, asym, delB, besk, imp_scale = [float(v) for v in res.x]
        spec_score = round(-float(res.fun), 4)

        # Stage 2: Dip into temporal domain for final tuning via enso_opt (DLOD_REF=FALSE)
        p = json.loads(json.dumps(cold_p))
        p["ltep"] = [k1, k2]
        p["harm"] = list(MOD_HARM)
        p["asym"] = asym
        p["delB"] = -delB
        p["besk"] = besk
        p["impA"] = -imp_scale
        p["impB"] = -imp_scale

        d = OUT_DIR / f"SPEC_MZI_{te_s}"
        run_enso_stage(d, p, ex_s, ex_e, metric="CC", init_dir=True)
        sc = eval_and_score(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sc["spec_score"] = spec_score
        sc["spec_seed"] = {
            "k": [round(k1, 3), round(k2, 3)],
            "asym": round(asym, 2), "delB": round(delB, 3),
            "besk": round(besk, 3), "imp": round(imp_scale, 2),
        }
        sc["elapsed_s"] = round(time.time() - t0, 1)
        return arm, te_s, sc

    else:  # NATIVE_FP_TO_CC
        p = json.loads(json.dumps(cold_p))
        p["ltep"] = [0.20, -0.05]
        p["harm"] = list(MOD_HARM)
        d = OUT_DIR / f"NATIVE_FP_{te_s}"
        # Stage 1: Built-in METRIC=FP (0.5*(CC + FP_CC))
        run_enso_stage(d, p, ex_s, ex_e, metric="FP", init_dir=True)
        # Stage 2: Built-in METRIC=CC final temporal polish (keeps Stage 1 lt.exe.p!)
        run_enso_stage(d, p, ex_s, ex_e, metric="CC", init_dir=False)
        sc = eval_and_score(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sc["elapsed_s"] = round(time.time() - t0, 1)
        return arm, te_s, sc


def stitched_legs(dirs_by_dec):
    res = {}
    for leg_i, (name, _, _) in enumerate(LEGS_6, 1):
        oo, mm = [], []
        for te_s, te_e, _, _, _, _ in DECADES:
            a = np.loadtxt(Path(dirs_by_dec[te_s]) / f"lte_results.{leg_i}.csv", delimiter=",")
            ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
            oo.append(a[ok, 2])
            mm.append(a[ok, 1])
        res[name] = round(float(np.corrcoef(np.concatenate(oo), np.concatenate(mm))[0, 1]), 4)
    return res


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    print("Extracting exact pure-dLOD Z52 Tide(t) from lt.exe (12 monthly probes)...", flush=True)
    t_grid, tide, Y, valid_mask = extract_pure_dlod_tide(cold_p)
    print(f"Extracted Tide(t) in {time.time() - t0:.1f}s (T={len(t_grid)}, std={np.std(tide):.4f})", flush=True)

    jobs = [(arm, dec, t_grid, tide, Y, valid_mask, cold_p)
            for arm in ("SPEC_MZI_TO_CC", "NATIVE_FP_TO_CC")
            for dec in DECADES]

    print(f"Launching {len(jobs)} Spectral-First -> Temporal-Polish jobs (DLOD_REF=FALSE) across 14 workers...", flush=True)
    by_arm = {"SPEC_MZI_TO_CC": {}, "NATIVE_FP_TO_CC": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for arm, te_s, sc in ex.map(solve_fold, jobs):
            by_arm[arm][te_s] = sc
            extra = f" spec={sc['spec_score']:.3f} seed={sc['spec_seed']}" if "spec_seed" in sc else ""
            print(f"  [{arm:15s} {te_s}s] TR={sc['mean_tr']:+.4f} VAL={sc['mean_val']:+.4f} TE={sc['mean_te']:+.4f} "
                  f"dLOD={sc['dlod']:.4f} r_mir={sc['mir_m']:+.3f}{extra} ({sc['elapsed_s']}s)", flush=True)

    cj = json.loads(COLD_JSON.read_text())
    cold_te = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    wj = json.loads(WARM_JSON.read_text())
    warm_te = [r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]

    print(f"\nFinished all {len(jobs)} jobs in {time.time() - t0:.1f}s!\n")
    print("=== Spectral-First MZI -> Temporal Polish Benchmark (14 Decades, DLOD_REF=FALSE) ===")
    print(f"  COLD_NEUTRAL (ref) : TE={np.mean(cold_te):+.4f} ({sum(x>0 for x in cold_te)}/14, {100*np.mean(cold_te)/np.mean(warm_te):5.1f}% of warm)")
    summary = {}
    for arm in ("SPEC_MZI_TO_CC", "NATIVE_FP_TO_CC"):
        rows = [by_arm[arm][d[0]] for d in DECADES]
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        mm_m = float(np.mean([r["mir_m"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st = stitched_legs({d[0]: by_arm[arm][d[0]]["dir"] for d in DECADES})
        st_m = float(np.mean(list(st.values())))
        pct = 100.0 * te_m / float(np.mean(warm_te))
        print(f"  {arm:16s} : TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14, {pct:5.1f}%) "
              f"| dLOD={dl_m:.4f} | r_mir(M)={mm_m:+.3f} | st={st_m:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
        summary[arm] = {
            "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
            "pos_decades": pos, "pct_of_warm": round(pct, 1),
            "mean_dlod": round(dl_m, 4), "mean_mir_m": round(mm_m, 4),
            "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
            "per_decade": {str(d[0]): by_arm[arm][d[0]] for d in DECADES},
        }
    print(f"  WARM_BENCH (ref)   : TE={np.mean(warm_te):+.4f} (14/14, 100.0% of warm)")

    out_json = ROOT / "Dec2026/enso_mzi_decoder/spectral_first_mzi_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
