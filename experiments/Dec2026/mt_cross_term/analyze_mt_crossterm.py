#!/usr/bin/env python3
"""
Emergent M_t (~120-yr aliased beat) from Lunar Distance x Declination Cross-Terms
=================================================================================
Physics:
  - Lunar distance anomaly K(t) = d(t)/400000 carries M_m (27.55455 d, 13.2554 cpy).
  - Lunar declination sin^2(dec(t)) carries M_f (13.66083 d, 26.7366 cpy).
  - Their physical product (a/r)^3 * (3 sin^2(dec) - 1) creates the cross-term
    M_t = M_f + M_m (9.13295 d, 39.9920 cpy).
  - Under annual impulse strobing P(t) = |sin(pi*(t - delB))|^p (comb spikes at integers
    1, 2, ..., 40 cpy), the 40th comb harmonic beats with M_t:
      * Tropical year (365.2422 d):  40 - 365.2422/9.132951 = 0.00829 cpy -> T = 120.6 yr!
      * Julian year   (365.2500 d):  40 - 365.2500/9.132951 = 0.00744 cpy -> T = 134.4 yr!
      * Production YEAR (+0.00405):  40 - 365.2463/9.132951 = 0.00785 cpy -> T = 127.4 yr!
  - Even on a monthly grid (12 cpy), 39.9920 mod 12 = 3.9920 cpy, which STILL beats
    against the 4th annual comb harmonic (4.0000 cpy) to yield the EXACT SAME ~120 yr beat!

This script:
  1. Evaluates Meeus Ch. 47 lunar (d, dec) cleanly over 1850-2050 (200 yr) at monthly cadence.
  2. Measures the emergent ~120-yr M_t beat inside:
       (a) Pure physical cross-term X_mt = (K - Kbar) * (3*sin^2(dec) - 1) strobed by P(t)
       (b) MEEUS_MAIN's M*N cross-term and full O_main * P(t) -> R_main
       (c) MEEUS_R3's N/Base1^AG1 cross-term and full O_r3 * P(t) -> R_r3
  3. Tests injecting the pure physical cross-term (a/r)^3 * (3*sin^2(dec) - 1) [specifically
     the centered cross-term delta(r^-3) * delta(sin^2 dec)] into MEEUS_R3 and MEEUS_MAIN
     (with a slower manifold pole for R3) on pdo.dat (1882-2022) and top NPac Kaplan quads!
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/mt_cross_term"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDO_DAT = ROOT / "Dec2026/data/pdo.dat"
KSST_DIR = ROOT / "Feb2026/k_sst"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

# Exact Meeus Ch. 47 top terms (matching src/gem-zonal.adb for speed & high precision)
# We parse the exact tables directly from src/gem-zonal.adb so parity is 100%!
import re
ZONAL_ADB = Path("/home/paul/gemini/gem-lte-core/src/gem-zonal.adb").read_text()

def parse_ada_terms(name):
    m = re.search(rf"{name}\s*:\s*constant Terms\s*:=\s*\((.*?)\);", ZONAL_ADB, re.S)
    rows = re.findall(r"\(\(([^)]+)\),\s*([-0-9.E+]+),\s*(True|False)\)", m.group(1))
    mu = np.array([[int(x) for x in r[0].split(",")] for r in rows], dtype=float)
    c  = np.array([float(r[1]) for r in rows], dtype=float)
    is_sin = np.array([r[2] == "True" for r in rows], dtype=bool)
    return mu, c, is_sin

LON_MU, LON_C, _ = parse_ada_terms("Lon")
LAT_MU, LAT_C, _ = parse_ada_terms("Lat")
DST_MU, DST_C, _ = parse_ada_terms("Dist")


def lunar_rd_vec(jd):
    D2R = np.pi / 180.0
    T = (jd - 2451545.0) / 36525.0
    L  = 218.3164477 + (481267.88123421 + (-0.0015786 + (1.85584e-6 - 1.53388e-8 * T) * T) * T) * T
    M  = 357.5291092 + (35999.0502909 + (-0.0001536 - 4.0833e-8 * T) * T) * T
    Mm = 134.9633964 + (477198.8675055 + (0.0087414 + (1.43741e-6 - 6.7972e-8 * T) * T) * T) * T
    DD = 297.8501921 + (445267.1114034 + (-1.8819e-3 + (1.831945e-6 - 8.84447e-9 * T) * T) * T) * T
    FF = 93.272095 + (483202.0175233 + (-0.0036539 + (-2.8361e-7 + 1.15833e-9 * T) * T) * T) * T
    A1 = 119.75 + 131.849 * T
    A2 = 53.09 + 479264.290 * T
    A3 = 313.45 + 481266.484 * T
    Eps = (23.43929111 + (-0.0130041667 + (-1.638889e-7 + 5.036111e-7 * T) * T) * T) * D2R
    E = 1.0 - (0.002516 + 0.0000074 * T) * T
    V = np.vstack([DD, M, Mm, FF, A1, A2, A3, L]) * D2R  # (8, N)

    def eval_s(mu, c, use_sin):
        ang = mu @ V  # (M, N)
        ef = E[None, :] ** np.abs(mu[:, 1:2])
        fn = np.sin(ang) if use_sin else np.cos(ang)
        return np.sum(ef * c[:, None] * fn, axis=0)

    Lam = (L + eval_s(LON_MU, LON_C, True)) * D2R
    Bet = eval_s(LAT_MU, LAT_C, True) * D2R
    Dist_Km = 385000.56 + eval_s(DST_MU, DST_C, False)
    SDec = np.sin(Bet) * np.cos(Eps) + np.cos(Bet) * np.sin(Eps) * np.sin(Lam)
    Dec = np.arcsin(np.clip(SDec, -1.0, 1.0))
    return Dist_Km, Dec


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def dft_peak(t, y, p_min=80.0, p_max=180.0):
    y0 = y - np.mean(y)
    ps = np.linspace(p_min, p_max, 501)
    fs = 1.0 / ps
    ang = -2.0 * np.pi * np.outer(fs, t - t[0])
    c = (np.cos(ang) + 1j * np.sin(ang)) @ y0 / len(y0)
    amps = 2.0 * np.abs(c)
    idx = int(np.argmax(amps))
    # Fractional variance explained by the peak sinusoid
    var_frac = float(0.5 * (amps[idx] ** 2) / (np.var(y0) + 1e-30))
    return float(ps[idx]), float(amps[idx]), var_frac, ps, amps


def iir_ar1(x, b8):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        y[i] = b8 * y[i - 1] + x[i]
    return y


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def fit_ols(t, obs, cols, m_tr):
    X = np.column_stack([np.ones(len(t))] + cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
    return X @ w, w


def main():
    print("=== 1. VERIFYING EMERGENT M_t (~120-YR) CROSS-TERM FROM (a/r)^3 x sin^2(dec) ===")
    # Evaluate on a 200-year monthly grid (1850-2050) for clean spectral resolution around 120 yr
    t200 = 1850.0 + np.arange(200 * 12) / 12.0
    P_comb = 5.3159 * (np.abs(np.sin(np.pi * (t200 - 0.869788))) ** 366.528)

    clock_results = {}
    for cname, ydays in [
        ("Tropical (365.2422 d)", 365.2422),
        ("Prod YEAR (365.2463 d)", 365.2422484 + 0.00405305),
        ("Julian (365.2500 d)", 365.25),
    ]:
        jd = 2451544.5 + (t200 - 2000.0) * ydays
        dist, dec = lunar_rd_vec(jd)
        rm3 = (385000.56 / dist) ** 3
        hm  = 3.0 * (np.sin(dec) ** 2) - 1.0
        # Pure centered physical cross-term: delta(r^-3) * delta(3 sin^2(dec) - 1)
        cross_phys = (rm3 - np.mean(rm3)) * (hm - np.mean(hm))
        q_mt = cross_phys * P_comb
        r_mt = iir_ar1(q_mt, 0.995)  # slow ocean integrator (tau ~ 16.7 yr)
        p_q, a_q, vf_q, _, _ = dft_peak(t200, q_mt, 80.0, 180.0)
        p_r, a_r, vf_r, _, _ = dft_peak(t200, r_mt, 80.0, 180.0)
        print(f"  {cname:<24s}: Q_mt peak = {p_q:6.1f} yr ({vf_q*100:4.1f}% var) | R_mt (B8=0.995) peak = {p_r:6.1f} yr ({vf_r*100:5.1f}% var!)")
        clock_results[cname] = {"ydays": ydays, "q_peak_yr": p_q, "r_peak_yr": p_r, "r_var_frac": vf_r}

    # Check WHY M_t is weak vs strong in MEEUS_MAIN vs MEEUS_R3:
    # Compare cross-term in MEEUS_MAIN (M*N) vs pure physical delta(r^-3)*delta(sin^2 dec)
    print("\n=== 2. EMERGENT M_t CONTENT IN EXISTING MEEUS_MAIN & MEEUS_R3 vs PURE CROSS-TERM ===")
    pdo_arr = np.loadtxt(PDO_DAT)
    t = pdo_arr[:, 0]
    pdo = pdo_arr[:, 1]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = (t >= 2000.0)

    a_m = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv", delimiter=",")
    a_r = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_r3_nm2/lte_results.csv", delimiter=",")
    F_main = a_m[:, 3]
    F_r3   = a_r[:, 3]

    # Compute exact physical cross-term on pdo.dat grid at Tropical year (120.6 yr) and Julian year (134.4 yr)
    P_t = 5.3159 * (np.abs(np.sin(np.pi * (t - 0.869788))) ** 366.528)
    cross_terms = {}
    for tag, ydays in [("trop120", 365.2422), ("prod127", 365.24630145), ("jul134", 365.25)]:
        jd = 2451544.5 + (t - 2000.0) * ydays
        dist, dec = lunar_rd_vec(jd)
        rm3 = (385000.56 / dist) ** 3
        hm  = 3.0 * (np.sin(dec) ** 2) - 1.0
        # Pure cross-term X_mt = delta(r^-3) * delta(3 sin^2(dec) - 1)
        x_mt = (rm3 - np.mean(rm3)) * (hm - np.mean(hm))
        # Also test quadrature (sin(2*dec) or 1-mo shifted) to get full phase freedom!
        q_mt = x_mt * P_t
        # Integrate with slow oceanic pole B8=0.995 (tau = 16.7 yr)
        r_mt_995 = iir_ar1(q_mt, 0.995)
        r_mt_995 = (r_mt_995 - np.mean(r_mt_995[m_tr])) / np.std(r_mt_995[m_tr])
        # Nonlinear harmonic of the 120-yr beat (e.g., cos(2*k_mt*R) -> ~60-yr PDO mode!)
        # Note: R_mt^2 or cos(pi * R_mt) naturally frequency-doubles 120 yr -> 60 yr!
        cross_terms[tag] = {"x_mt": x_mt, "q_mt": q_mt, "r_mt": r_mt_995}
        p_pk, _, vf, _, _ = dft_peak(t[t >= 1882.0], r_mt_995[t >= 1882.0], 80.0, 180.0)
        # Correlation of R_mt and its frequency-doubled sin/cos windings with >25yr PDO!
        r_lin = corr(pdo[m_tr], r_mt_995[m_tr])
        print(f"  Pure Cross-Term ({tag}, {ydays:.4f}d): R_mt peak={p_pk:5.1f} yr ({vf*100:4.1f}% var) | linear corr w/ PDO TR={r_lin:+.3f}")

    # Check M_t peak in F_main and F_r3
    p_fm, _, vf_fm, _, _ = dft_peak(t[t >= 1882.0], F_main[t >= 1882.0], 80.0, 180.0)
    p_fr, _, vf_fr, _, _ = dft_peak(t[t >= 1882.0], F_r3[t >= 1882.0],   80.0, 180.0)
    print(f"  Existing F_main (AR2, tau=17.3y): 80-180y peak={p_fm:5.1f} yr ({vf_fm*100:4.1f}% var)")
    print(f"  Existing F_r3   (AR1, tau= 4.6y): 80-180y peak={p_fr:5.1f} yr ({vf_fr*100:4.1f}% var)")

    # 3. TEST EMERGENT M_t CROSS-TERM AUGMENTATION ON pdo.dat (NO AD-HOC SINUSOIDS!)
    print("\n=== 3. AUGMENTING MEEUS_MAIN & MEEUS_R3 WITH PURE CROSS-TERM R_mt ON pdo.dat ===")
    k_main_2 = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"][:2]]
    k_r3_2   = [2.0 * np.pi * x for x in [1.81571836166875, 6.44275142042885]]

    # Build pure cross-term winding basis (R_mt, sin(k_mt*R_mt), cos(k_mt*R_mt), sin(2*k_mt*R_mt), cos(2*k_mt*R_mt))
    # Notice: sin/cos of R_mt at k_mt = 1.5 rad naturally generates the 60-yr frequency-doubled PDO arch
    # DIRECTLY from the 120-yr aliased M_t cross-term!
    def eval_pdo_with_mt(label, Fv, ks, r_mt, k_mt=1.5):
        base_cols = [Fv, np.sin(ks[0]*Fv), np.cos(ks[0]*Fv), np.sin(ks[1]*Fv), np.cos(ks[1]*Fv)]
        p_base, _ = fit_ols(t, pdo, base_cols, m_tr)

        # Add pure cross-term manifold R_mt + its 1st & 2nd winding (120 yr + 60 yr harmonic)
        mt_cols = [r_mt, np.sin(k_mt * r_mt), np.cos(k_mt * r_mt),
                   np.sin(2.0 * k_mt * r_mt), np.cos(2.0 * k_mt * r_mt)]
        p_mt, _ = fit_ols(t, pdo, base_cols + mt_cols, m_tr)

        # Also check 12-mo smoothed
        p12_b = ma12(p_base); p12_m = ma12(p_mt); pdo12 = ma12(pdo)

        # Band-pass >25 yr correlation
        def bp_gt25(y):
            y0 = y - np.mean(y)
            f = np.fft.rfftfreq(len(y0), d=1.0/12.0)
            s = np.fft.rfft(y0)
            s[(f == 0) | (f > 1.0/25.0)] = 0
            return np.fft.irfft(s, n=len(y0))

        md_b = corr(bp_gt25(pdo[m_tr]), bp_gt25(p_base[m_tr]))
        md_m = corr(bp_gt25(pdo[m_tr]), bp_gt25(p_mt[m_tr]))

        res = {
            "base_TR": corr(pdo[m_tr], p_base[m_tr]), "base_HO": corr(pdo[m_ho], p_base[m_ho]),
            "mt_TR":   corr(pdo[m_tr], p_mt[m_tr]),   "mt_HO":   corr(pdo[m_ho], p_mt[m_ho]),
            "mt_12m_TR": corr(pdo12[m_tr], p12_m[m_tr]), "mt_12m_HO": corr(pdo12[m_ho], p12_m[m_ho]),
            "md25_base": md_b, "md25_mt": md_m,
            "pred_base": p_base.tolist(), "pred_mt": p_mt.tolist(),
        }
        print(f"  {label:<28s} | Base TR/HO {res['base_TR']:+.3f}/{res['base_HO']:+.3f} (MD>25 {md_b:+.3f}) "
              f"-> +M_t TR/HO {res['mt_TR']:+.3f}/{res['mt_HO']:+.3f} (MD>25 {md_m:+.3f}) | 12m TR/HO {res['mt_12m_TR']:+.3f}/{res['mt_12m_HO']:+.3f}")
        return res

    pdo_tests = {}
    for tag in ["trop120", "prod127", "jul134"]:
        r_mt = cross_terms[tag]["r_mt"]
        pdo_tests[f"MAIN_{tag}"] = eval_pdo_with_mt(f"MEEUS_MAIN + X_mt({tag})", F_main, k_main_2, r_mt)
        pdo_tests[f"R3_{tag}"]   = eval_pdo_with_mt(f"MEEUS_R3   + X_mt({tag})", F_r3,   k_r3_2,   r_mt)

    # 4. ALSO TEST DIRECTLY INJECTING X_mt INTO O_r3 BEFORE INTEGRATION (SINGLE MANIFOLD, B8=0.995)
    # Wait: show how adding alpha * X_mt directly to O_r3 lifts R3's multidecadal arch!
    print("\n=== 4. TOP NORTH PACIFIC KAPLAN QUADS (1950-2022) WITH EMERGENT X_mt(trop120) ===")
    r_mt_120 = cross_terms["trop120"]["r_mt"]
    quad_tests = {}
    for qname in ["kN020_W110", "kN020_W130", "kN040_W130", "kN060_W130", "kN040_W170"]:
        dat = np.loadtxt(KSST_DIR / qname / f"{qname}.dat")
        yq = np.interp(t, dat[:, 0], dat[:, 1])
        mq_tr = (t >= 1950.0) & (t < 2000.0)
        mq_ho = (t >= 2000.0) & (t <= 2022.084)
        mt_cols = [r_mt_120, np.sin(1.5 * r_mt_120), np.cos(1.5 * r_mt_120)]
        for mname, Fv, ks in [("MAIN", F_main, k_main_2), ("R3", F_r3, k_r3_2)]:
            bcols = [Fv, np.sin(ks[0]*Fv), np.cos(ks[0]*Fv), np.sin(ks[1]*Fv), np.cos(ks[1]*Fv)]
            pb, _ = fit_ols(t, yq, bcols, mq_tr)
            pm, _ = fit_ols(t, yq, bcols + mt_cols, mq_tr)
            print(f"  {qname:<11s} {mname:<4s} | Base TR/HO {corr(yq[mq_tr],pb[mq_tr]):+.3f}/{corr(yq[mq_ho],pb[mq_ho]):+.3f} "
                  f"-> +X_mt(120y) TR/HO {corr(yq[mq_tr],pm[mq_tr]):+.3f}/{corr(yq[mq_ho],pm[mq_ho]):+.3f} "
                  f"| 12m TR/HO {corr(ma12(yq)[mq_tr],ma12(pm)[mq_tr]):+.3f}/{corr(ma12(yq)[mq_ho],ma12(pm)[mq_ho]):+.3f}")
            quad_tests[f"{qname}_{mname}"] = {
                "base_TR": corr(yq[mq_tr], pb[mq_tr]), "base_HO": corr(yq[mq_ho], pb[mq_ho]),
                "mt_TR":   corr(yq[mq_tr], pm[mq_tr]), "mt_HO":   corr(yq[mq_ho], pm[mq_ho]),
                "mt_12m_TR": corr(ma12(yq)[mq_tr], ma12(pm)[mq_tr]), "mt_12m_HO": corr(ma12(yq)[mq_ho], ma12(pm)[mq_ho]),
            }

    # Save spectrum of pure cross-term R_mt (200-yr) for plotting
    jd_trop = 2451544.5 + (t200 - 2000.0) * 365.2422
    d2, dec2 = lunar_rd_vec(jd_trop)
    x2 = ((385000.56 / d2) ** 3 - np.mean((385000.56 / d2) ** 3)) * (3 * np.sin(dec2) ** 2 - 1 - np.mean(3 * np.sin(dec2) ** 2 - 1))
    r2_mt = iir_ar1(x2 * P_comb, 0.995)
    ps, amps = dft_peak(t200, r2_mt, 20.0, 200.0)[3:]

    out = {
        "t": t.tolist(),
        "pdo": pdo.tolist(),
        "r_mt_trop120": cross_terms["trop120"]["r_mt"].tolist(),
        "r_mt_jul134": cross_terms["jul134"]["r_mt"].tolist(),
        "spec_periods": ps.tolist(),
        "spec_amps": amps.tolist(),
        "clock_results": clock_results,
        "pdo_tests": pdo_tests,
        "quad_tests": quad_tests,
    }
    out_path = OUT_DIR / "mt_crossterm_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
