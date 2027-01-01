#!/usr/bin/env python3
"""
Step 2: Construct 100% Climate-Blind Equatorial-Dwell & Standstill-Reversed dLOD Seeds (Z52)
and Benchmark Them via Frequency-Band Continuation (k_max = 1.5 -> 64) + Split-Half NegEntropy.

ZERO climate data is used to construct any seed!
All SOI evaluations strictly exclude 1940-1970 (blind hold-out).
"""
import copy
import json
import math
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
EXP_DIR = DEC_DIR.parent
ENSO_OPT = EXP_DIR / "Feb2026" / "enso_opt"
DLOD3 = DEC_DIR / "dlod3.dat"
DLOD_REF = DEC_DIR / "baltic_gauges4" / "dlod_ref.dat"
COLD_DLOD_P = DEC_DIR / "cold_seed_tier1" / "cold_dlod_z52.p"
SOI_DAT = DEC_DIR / "soi_xlsm_exact_ada" / "soi_colG.dat"
SEED_OUT_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"

sys.path.insert(0, str(DEC_DIR / "na_forcing_py"))
from cohneg_sweet_spot import cohneg_fft
from tidal_bench import load_ephemeris_grid, load_all_climate_indices, integrate_ada_ar2, corr, YR

# Exact Z52 Catalog from src/gem-tidal_poly.adb (Catalog indices 1..53 skipping #27 MSm_nod)
CATALOG_53 = [
    (1,   2,  0,  0,  0, 0, "Mf(2L)"),
    (2,   2,  0, -1,  0, 0, "Mf_nod"),
    (3,   2,  0, -2,  0, 0, "2F"),
    (4,   0,  1,  0,  0, 0, "Mm(Mp)"),
    (5,   0, -1,  0,  2, 0, "MSm(ev)"),
    (6,   2,  1,  0,  0, 0, "Mt"),
    (7,   2,  1, -1,  0, 0, "Mt_nod"),
    (8,   0,  0,  0,  2, 0, "MSf(2D)"),
    (9,   2,  0,  0, -2, 0, "Ssa(2Ls)"),
    (10,  0,  1,  0,  2, 0, "2D+Mp"),
    (11,  1,  0,  0,  0, 0, "T(L)"),
    (12,  1,  0, -1,  0, 0, "D(F)"),
    (13,  0,  1, -1,  0, 0, "Mp-Om"),
    (14,  2, -1, -1,  0, 0, "2L-Mp-Om"),
    (15,  2, -1,  0,  2, 0, "Mtm"),
    (16,  1,  0,  0, -1, 1, "K1"),
    (17, -1,  0,  0, -1, 1, "O1"),
    (18, -1,  0,  0,  1, 1, "P1"),
    (19,  0,  0,  0, -2, 2, "M2"),
    (20,  0, -1,  0, -2, 2, "N2"),
    (21,  2,  0,  0, -2, 2, "K2"),
    (22,  0,  0, -1,  0, 0, "N(18.6y)"),
    (23,  0,  0, -2,  0, 0, "2N(9.3y)"),
    (24,  1, -1,  0,  0, 0, "p(8.85y)"),
    (25,  2, -2,  0,  0, 0, "2p(4.43y)"),
    (26,  1, -1, -1,  0, 0, "p+N(6.0y)"),
    (27,  0, -1, -1,  2, 0, "MSm_nod"),  # skipped in Z52
    (28,  0,  0, -1,  2, 0, "MSf_nod+"),
    (29,  0,  0,  1,  2, 0, "MSf_nod-"),
    (30,  2, -1, -1,  2, 0, "Mtm_nod"),
    (31,  2,  2,  0,  0, 0, "Mqm(6.86)"),
    (32,  2,  0,  0,  2, 0, "Msqm(7.1)"),
    (33,  0,  2,  0,  0, 0, "2Mp(13.8)"),
    (34,  2,  2, -1,  0, 0, "Mqm_nod"),
    (35,  2,  0, -1,  2, 0, "Msqm_nod"),
    (36,  2, -2, -2,  0, 0, "2p+2N(3y)"),
    (37,  2, -2, -1,  0, 0, "2p+N(3.6y)"),
    (38,  1, -1,  1,  0, 0, "p-N(16.9y)"),
    (39, -2,  2, -1,  0, 0, "-2p+N(5.8)"),
    (40,  1, -1, -2,  0, 0, "p+2N(4.5y)"),
    (41,  0,  1,  1,  0, 0, "Mp+Om"),
    (42,  2,  1, -2,  0, 0, "Mt_2n"),
    (43,  0,  3,  0,  0, 0, "3Mp"),
    (44,  2,  1,  0,  2, 0, "M5_1"),
    (45,  2, -1,  0,  0, 0, "2L-Mp"),
    (46,  2,  1, -1,  2, 0, "M5_1n"),
    (47,  2,  3,  0,  0, 0, "2L+3Mp"),
    (48, -1,  0,  0,  3, 0, "3D-L"),
    (49,  2,  1,  0, -2, 0, "2L+Mp-2D"),
    (50,  3,  0,  0, -1, 1, "OO1"),
    (51,  0,  0,  0, -1, 1, "M1"),
    (52,  1,  1,  0, -1, 1, "J1"),
    (53, -1, -1,  0, -1, 1, "Q1"),
]
Z52_SPECS = [c for c in CATALOG_53 if c[0] != 27]


def meeus_angles_from_year(t_yr: np.ndarray):
    """Exact Meeus ch. 47 linear+poly fundamental angles matching src/gem-tidal_poly.adb."""
    # Match Ada Year -> JD conversion: JD = 2451545.0 + (t_yr - 2000.0) * 365.2422 (or 365.25)
    # Using exact J2000 Julian centuries T = (JD - 2451545.0) / 36525.0
    jd = 2451545.0 + (t_yr - 2000.0) * 365.2422
    T = (jd - 2451545.0) / 36525.0
    d2r = np.pi / 180.0
    L = (218.3164477 + 481267.88123421 * T - 0.0015786 * T**2) * d2r
    Mp = (134.9633964 + 477198.8675055 * T + 0.0087414 * T**2) * d2r
    F = (93.2720950 + 483202.0175233 * T - 0.0036539 * T**2) * d2r
    D = (297.8501921 + 445267.1114034 * T - 0.0018819 * T**2) * d2r
    Om = L - F
    day_frac = (jd - 2451545.0) - np.floor(jd - 2451545.0)
    th_day = 2.0 * np.pi * day_frac
    return L, Mp, Om, D, th_day


def build_z52_basis(t_yr: np.ndarray):
    """Returns (sin_mat, cos_mat) each of shape (len(t_yr), 52) matching Z52_SPECS order."""
    L, Mp, Om, D, th_day = meeus_angles_from_year(t_yr)
    S = np.empty((len(t_yr), len(Z52_SPECS)))
    C = np.empty((len(t_yr), len(Z52_SPECS)))
    for j, (_, nL, nMp, nOm, nD, nDay, _) in enumerate(Z52_SPECS):
        th = nL * L + nMp * Mp + nOm * Om + nD * D + nDay * th_day
        S[:, j] = np.sin(th)
        C[:, j] = np.cos(th)
    return S, C


def z52_period_days(spec):
    """Approximate period in days matching cold_dlod_z52.p matching logic."""
    _, nL, nMp, nOm, nD, nDay, _ = spec
    # Rates in deg / day
    rL = 481267.88123421 / 36525.0
    rMp = 477198.8675055 / 36525.0
    rF = 483202.0175233 / 36525.0
    rOm = rL - rF
    rD = 445267.1114034 / 36525.0
    rDay = 360.0
    rate = nL * rL + nMp * rMp + nOm * rOm + nD * rD + nDay * rDay
    return 360.0 / rate if abs(rate) > 1e-12 else 1e9


def match_lpap_to_z52(lpap_list):
    """Map cold_dlod_z52.p lpap rows to Z52_SPECS indices by closest period."""
    z_pers = np.array([z52_period_days(s) for s in Z52_SPECS])
    mapping = []
    used = set()
    for row in lpap_list:
        p = float(row[0])
        diffs = np.abs(z_pers - p) / (np.abs(p) + 1e-9)
        for idx in np.argsort(diffs):
            if int(idx) not in used:
                used.add(int(idx))
                mapping.append((int(idx), float(row[0]), float(row[1]), float(row[2])))
                break
    return mapping


def eval_p_forcing_via_ada(p_dict: dict, work_dir: Path, t_target: np.ndarray):
    """Run native Ada lt.exe in TEST_ONLY=TRUE to extract exact Ada Z52 forcing & R(t) manifold."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    (work_dir / "lt.exe").symlink_to(ENSO_OPT)
    if not (work_dir.parent / "dlod3.dat").exists():
        (work_dir.parent / "dlod3.dat").symlink_to(DLOD3)
    if not (work_dir / "dlod3.dat").exists():
        (work_dir / "dlod3.dat").symlink_to(DLOD3)
    shutil.copy2(DLOD_REF, work_dir / "dlod_ref.dat")
    shutil.copy2(SOI_DAT, work_dir / "soi_colG.dat")
    (work_dir / "lt.exe.p").write_text(json.dumps(p_dict, indent=2) + "\n")
    resp = """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1"
NM                             2
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          1883.66
INIT_DATE                      1883.66
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           1
LEG_WINDINGS                   FALSE
LEG_P                          NONE
TIDES                          POLY
POLY_TIER                      Z52
CLIMATE_INDEX                  soi_colG.dat
"""
    (work_dir / "lt.exe.resp").write_text(resp)
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE",
        "TRAIN_START": "1940.0",
        "TRAIN_END": "1970.0",
        "F9": "-1",
        "IIR_AR2": "TRUE",
        "LTE_LEAD": "-3",
        "TEST_ONLY": "TRUE",
        "REFINE": "FALSE",
        "TIMEOUT": "0",
        "NUMBER_OF_PROCESSORS": "1",
    })
    proc = subprocess.run(
        "ulimit -s unlimited && ./lt.exe",
        shell=True, cwd=work_dir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    csv_p = work_dir / "lte_results.csv"
    if not csv_p.exists():
        raise RuntimeError(f"lt.exe failed in {work_dir}: {proc.stdout[-400:]}")
    # Parse lte_results.csv: cols are usually Date, Data, Model, LTE_Manifold, Tidal_Forcing...
    header = csv_p.read_text().splitlines()[0].strip().split(",")
    arr = np.loadtxt(csv_p, delimiter=",", skiprows=1)
    t_c = arr[:, 0]
    # Find LTE/forcing column
    return header, t_c, arr


def frequency_band_continuation(R: np.ndarray, y: np.ndarray, m_tr: np.ndarray, m_cv: np.ndarray,
                                cutoffs=(1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 64.0),
                                step=0.05, min_gap=0.30):
    """Exact algorithm from Gist 4cbf4cabc4b30733cb58c9c8e6dda483:
    Slow-to-fast frequency-band continuation from k = [], strictly on m_tr!"""
    R_tr, y_tr = R[m_tr], y[m_tr]
    # Normalize R on training window so k scale matches Exact Ada (~std(R_tr) ~ 1.0)
    R_std = float(np.std(R_tr)) + 1e-12
    Rn = (R - float(np.mean(R_tr))) / R_std
    Rn_tr = Rn[m_tr]

    def design(Rn_vec, ks):
        cols = [np.ones_like(Rn_vec), Rn_vec]
        for kv in ks:
            a = 2.0 * np.pi * kv * Rn_vec
            cols.append(np.sin(a))
            cols.append(np.cos(a))
        return np.column_stack(cols)

    def varproj_res(ks):
        X = design(Rn_tr, ks)
        b = np.linalg.lstsq(X, y_tr, rcond=None)[0]
        return X @ b - y_tr

    ks = []
    history = []
    for k_max in cutoffs:
        grid = np.arange(0.05, k_max + 1e-9, step)
        best_sse = np.inf
        best_k = None
        for kc in grid:
            if any(abs(kc - ek) < min_gap for ek in ks):
                continue
            cand = ks + [float(kc)]
            res = varproj_res(cand)
            sse = float(np.dot(res, res))
            if sse < best_sse:
                best_sse = sse
                best_k = float(kc)
        if best_k is None:
            continue
        ks.append(best_k)
        # Bounded trust-region joint refinement of all active k
        lb = np.full(len(ks), 0.05)
        ub = np.full(len(ks), k_max + 2.0)
        sol = least_squares(varproj_res, np.array(ks), bounds=(lb, ub), max_nfev=80)
        ks = sorted([float(x) for x in sol.x])
        X_all = design(Rn, ks)
        b_tr = np.linalg.lstsq(X_all[m_tr], y_tr, rcond=None)[0]
        pred = X_all @ b_tr
        r_tr = corr(y_tr, pred[m_tr])
        r_cv = corr(y[m_cv], pred[m_cv])
        history.append((k_max, list(ks), r_tr, r_cv))
    return ks, history


def main():
    SEED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = load_ephemeris_grid()
    idxs = load_all_climate_indices()
    t_g = ep["t"]
    dist = ep["dist"]
    dec = ep["dec"]
    O_ada = ep["O_Mf_Ada"]

    # Load SOI (1883.66 - 2017.46)
    ti, yi = idxs["SOI"]["t"], idxs["SOI"]["y"]
    mk = (ti >= 1883.66) & (ti <= 2017.46)
    t_soi, y_soi = ti[mk], yi[mk]
    m_cv = (t_soi > 1940.0) & (t_soi < 1970.0)
    m_tr = ~m_cv
    m_h1 = m_tr & (t_soi < 1940.0)
    m_h2 = m_tr & (t_soi >= 1970.0)

    # First check lte_results.csv header from cold_dlod_z52.p
    p_base = json.loads(COLD_DLOD_P.read_text())
    p_base.update({"bg": 0.33, "impA": -3.25, "impB": -2.30, "asym": 6.26})
    hdr, t_c, arr = eval_p_forcing_via_ada(p_base, SEED_OUT_DIR / "_probe_csv", t_soi)
    print(f"lte_results.csv header ({arr.shape}): {hdr}")

    # Build Z52 basis on monthly ephemeris grid (1880-2030) for climate-blind physical projections
    S_g, C_g = build_z52_basis(t_g)
    # Build full design matrix for Z52 OLS regression (sub-annual + long terms, excluding diurnal/semidiurnal day-aliased if monthly)
    # Note: on monthly grid, diurnal/semidiurnal (N_Day != 0) alias poorly, so keep them at 0 for monthly ephemeris regression
    sub_idx = [j for j, s in enumerate(Z52_SPECS) if s[5] == 0]
    X_sub = np.hstack([S_g[:, sub_idx], C_g[:, sub_idx]])

    def fit_z52_to_target(target_g, name):
        """Climate-blind OLS regression of pure astronomical target onto Z52 sub-annual+nodal basis."""
        # Ridge tiny for numerical stability on near-collinear long periods
        A = X_sub.T @ X_sub + 1e-4 * np.eye(X_sub.shape[1])
        coef = np.linalg.solve(A, X_sub.T @ (target_g - np.mean(target_g)))
        n = len(sub_idx)
        a_sin = coef[:n]
        a_cos = coef[n:]
        p_new = copy.deepcopy(p_base)
        # Map each lpap row in p_new to Z52 index
        mapping = match_lpap_to_z52(p_new["lpap"])
        z_to_amp_ph = {}
        for k_pos, j_z in enumerate(sub_idx):
            amp = float(np.hypot(a_sin[k_pos], a_cos[k_pos]))
            ph = float(np.arctan2(a_cos[k_pos], a_sin[k_pos]))
            z_to_amp_ph[j_z] = (amp, ph)
        new_lpap = []
        for (j_z, per, old_amp, old_ph) in mapping:
            if j_z in z_to_amp_ph:
                amp, ph = z_to_amp_ph[j_z]
                new_lpap.append([per, amp, ph])
            else:
                new_lpap.append([per, 0.0, 0.0])
        p_new["lpap"] = new_lpap
        # Reconstruct to verify fit quality
        recon = X_sub @ coef
        r_fit = corr(target_g, recon)
        print(f"  [{name}] Z52 projection fit to astronomical target: r = {r_fit:.4f}")
        return p_new, recon

    # Seed S0: Raw calibrated dLOD (control)
    seeds = [("S0_dLOD_Raw", copy.deepcopy(p_base))]

    # Seed S1: Calibrated dLOD with odd-N_Om nodal sideband phases flipped by pi (Standstill Reversal!)
    p_s1 = copy.deepcopy(p_base)
    mapping = match_lpap_to_z52(p_s1["lpap"])
    lpap_s1 = []
    flipped = []
    for (j_z, per, amp, ph) in mapping:
        nOm = Z52_SPECS[j_z][3]
        if abs(nOm) % 2 == 1:
            ph_new = ((ph + np.pi + np.pi) % (2.0 * np.pi)) - np.pi
            lpap_s1.append([per, amp, ph_new])
            flipped.append(Z52_SPECS[j_z][6])
        else:
            lpap_s1.append([per, amp, ph])
    p_s1["lpap"] = lpap_s1
    print(f"  [S1_dLOD_FlipNodal] Flipped {len(flipped)} odd-Omega nodal sidebands by pi: {flipped[:8]}...")
    seeds.append(("S1_dLOD_FlipNodal", p_s1))

    # Seed S2a/b/c: Pure Physical Equatorial Dwell Time: (r0/r)^3 * exp(-0.5 * (dec/sigma)^2)
    r0 = 384400.0
    r3 = (r0 / dist) ** 3
    for sig_deg in (6.0, 10.0, 15.0):
        sig_rad = np.deg2rad(sig_deg)
        targ = r3 * np.exp(-0.5 * (dec / sig_rad) ** 2)
        p_dw, _ = fit_z52_to_target(targ, f"S2_EqDwell_Gauss_{int(sig_deg)}deg")
        seeds.append((f"S2_EqDwell_Gauss_{int(sig_deg)}deg", p_dw))

    # Seed S3: Pure Physical Lorentzian Equatorial Dwell: (r0/r)^3 / (1 + 16 * sin^2(dec))
    targ_lor = r3 / (1.0 + 16.0 * np.sin(dec) ** 2)
    p_s3, _ = fit_z52_to_target(targ_lor, "S3_EqDwell_Lorentz16")
    seeds.append(("S3_EqDwell_Lorentz16", p_s3))

    # Seed S4: Direct dLOD_FlipNodal + Equatorial Dwell (10 deg) hybrid (equal-variance Z52 blend)
    p_s4 = copy.deepcopy(p_base)
    m_s1 = match_lpap_to_z52(p_s1["lpap"])
    m_s2 = match_lpap_to_z52(dict(seeds)["S2_EqDwell_Gauss_10deg"]["lpap"])
    lpap_s4 = []
    for (_, per, a1, ph1), (_, _, a2, ph2) in zip(m_s1, m_s2):
        # Complex vector sum (normalized to comparable RMS)
        c1 = a1 * np.exp(1j * ph1)
        c2 = a2 * np.exp(1j * ph2)
        cs = 0.5 * c1 + 0.5 * c2
        lpap_s4.append([per, float(abs(cs)), float(np.angle(cs))])
    p_s4["lpap"] = lpap_s4
    seeds.append(("S4_dLOD_FlipNodal_Plus_EqDwell10", p_s4))

    # Evaluate every climate-blind seed via exact Ada AR(2) + CohNeg + Frequency-Band Continuation
    print("\n" + "=" * 108)
    print(f"{'Seed (100% Climate-Blind)':<32} | {'r(O_Ada)':>8} | {'Maj/Min':>7} | {'CohNeg':>7} {'CohCC':>6} | {'7w Tr':>7} {'7w CV40':>8} | {'Top 4 k'}")
    print("-" * 108)

    results = {}
    for name, p_dict in seeds:
        (SEED_OUT_DIR / f"{name}.p").write_text(json.dumps(p_dict, indent=2) + "\n")
        # Evaluate forcing directly on monthly ephemeris grid using Z52 basis
        m_p = match_lpap_to_z52(p_dict["lpap"])
        O_g = np.zeros_like(t_g)
        amp_mf, ph_mf, amp_mfp, ph_mfp = 0.0, 0.0, 0.0, 0.0
        for (j_z, per, amp, ph) in m_p:
            if Z52_SPECS[j_z][5] == 0:  # sub-annual + long (matching monthly grid)
                O_g += amp * (np.cos(ph) * S_g[:, j_z] + np.sin(ph) * C_g[:, j_z])
            if Z52_SPECS[j_z][0] == 1:
                amp_mf, ph_mf = amp, ph
            elif Z52_SPECS[j_z][0] == 2:
                amp_mfp, ph_mfp = amp, ph

        # Measure Maj/Min standstill ratio of fortnightly envelope using 1950 (Major) vs 1959 (Minor)
        # Re(Mf'/Mf) proxy: compute RMS of O_g in 3-yr windows around Major (1950.5, 1969.1, 1987.7, 2006.3) vs Minor (1941.2, 1959.8, 1978.4, 1997.0, 2015.6)
        m_maj = np.zeros_like(t_g, dtype=bool)
        for yr0 in (1913.3, 1931.9, 1950.5, 1969.1, 1987.7, 2006.3):
            m_maj |= np.abs(t_g - yr0) <= 1.5
        m_min = np.zeros_like(t_g, dtype=bool)
        for yr0 in (1904.0, 1922.6, 1941.2, 1959.8, 1978.4, 1997.0, 2015.6):
            m_min |= np.abs(t_g - yr0) <= 1.5
        maj_min = float(np.std(O_g[m_maj]) / (np.std(O_g[m_min]) + 1e-12))

        r_ada = corr(O_g, O_ada)
        R_g = integrate_ada_ar2(t_g, O_g, scale_to_ada=False, lag=3)
        R_soi = np.interp(t_soi, t_g, R_g)

        coh_cc, coh_neg, _, _ = cohneg_fft(R_soi, y_soi, m_tr, m_h1, m_h2)
        ks, hist = frequency_band_continuation(R_soi, y_soi, m_tr, m_cv)
        r_tr_7 = hist[-1][2] if hist else 0.0
        r_cv_7 = hist[-1][3] if hist else 0.0
        print(f"{name:<32} | {r_ada:>+8.4f} | {maj_min:>7.3f} | {coh_neg:>7.1f} {coh_cc:>+6.3f} | {r_tr_7:>+7.4f} {r_cv_7:>+8.4f} | {[round(x, 2) for x in ks[:4]]}")
        results[name] = {
            "r_vs_O_Mf_Ada": round(r_ada, 4),
            "maj_min_ratio": round(maj_min, 4),
            "coh_neg": round(coh_neg, 2),
            "coh_cc": round(coh_cc, 4),
            "band_cont_7w_tr": round(r_tr_7, 4),
            "band_cont_7w_cv40": round(r_cv_7, 4),
            "ks": [round(x, 3) for x in ks],
            "ladder": [(km, round(rt, 4), round(rc, 4)) for km, _, rt, rc in hist],
        }

    (SEED_OUT_DIR / "seed_benchmark.json").write_text(json.dumps(results, indent=2) + "\n")
    print("=" * 108)
    print(f"Saved seeds & benchmark to {SEED_OUT_DIR}")


if __name__ == "__main__":
    main()
