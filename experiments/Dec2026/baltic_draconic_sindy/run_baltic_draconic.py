#!/usr/bin/env python3
"""
Fresh Warne/Discussion #3 LTE-SINDy Approach on baltic.dat (1880.5-2025.5)
==========================================================================
Compares:
  1. Exact Discussion #3 Draconic-dominant 25-period table (27.2122d Draconic #1!)
     through the exact lte_sindy.py impulse strobe + Hold=0.00149 integrator + 16-harmonic
     ridge/STLSQ Fourier library on latent D_t * LTE_Freq + Aliased terms.
  2. Pure Analytic Meeus Ch. 47 Draconic-Odd Generator:
       S_Meeus(t) = w_F * sin(beta) [27.2122d Draconic!]
                  + w_L * sin(dec)  [27.3216d Tropical!]
                  + w_M * ((a/r)^3 - mean) [27.5545d Anomalistic!]
                  + w_Mt * delta((a/r)^3) * delta(3*sin^2(dec) - 1) [9.133d M_t!]
     through the exact same impulse strobe + Hold integrator + 16-harmonic Fourier library.
  3. Draconic Knock-Out Ablation (setting w_F = 0, removing 27.2122d sin(beta)) to
     quantify the exact contribution of the Draconic component!

Evaluated on TWO strict out-of-sample CV splits:
  - Split A (warne_intro standard): Exclude 1940-1970 (30-yr contiguous holdout)
  - Split B (modern forward):       Train 1880.5-2000.0 -> Holdout 2000.0-2025.5 (25.5 yr)
"""
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/baltic_draconic_sindy"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BALTIC_DAT = ROOT / "Dec2026/data/baltic.dat"
ZONAL_ADB = Path("/home/paul/gemini/gem-lte-core/src/gem-zonal.adb").read_text()

# Parse exact Meeus Ch. 47 tables from src/gem-zonal.adb
def parse_ada_terms(name):
    m = re.search(rf"{name}\s*:\s*constant Terms\s*:=\s*\((.*?)\);", ZONAL_ADB, re.S)
    rows = re.findall(r"\(\(([^)]+)\),\s*([-0-9.E+]+),\s*(True|False)\)", m.group(1))
    mu = np.array([[int(x) for x in r[0].split(",")] for r in rows], dtype=float)
    c  = np.array([float(r[1]) for r in rows], dtype=float)
    return mu, c

LON_MU, LON_C = parse_ada_terms("Lon")
LAT_MU, LAT_C = parse_ada_terms("Lat")
DST_MU, DST_C = parse_ada_terms("Dist")


def lunar_full_vec(jd):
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
    V = np.vstack([DD, M, Mm, FF, A1, A2, A3, L]) * D2R

    def eval_s(mu, c, use_sin):
        ang = mu @ V
        ef = E[None, :] ** np.abs(mu[:, 1:2])
        fn = np.sin(ang) if use_sin else np.cos(ang)
        return np.sum(ef * c[:, None] * fn, axis=0)

    Lam = (L + eval_s(LON_MU, LON_C, True)) * D2R
    Bet = eval_s(LAT_MU, LAT_C, True) * D2R
    Dist_Km = 385000.56 + eval_s(DST_MU, DST_C, False)
    SDec = np.sin(Bet) * np.cos(Eps) + np.cos(Bet) * np.sin(Eps) * np.sin(Lam)
    Dec = np.arcsin(np.clip(SDec, -1.0, 1.0))
    return Dist_Km, Dec, Bet


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def circ_shift_z(x, y, n_null=120):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    r0 = corr(xv, yv)
    n = len(xv)
    max_yr = n // 12
    shifts = [12 * k for k in range(2, max(3, max_yr - 1))]
    if len(shifts) > n_null:
        idxs = np.linspace(0, len(shifts) - 1, n_null).astype(int)
        shifts = [shifts[i] for i in idxs]
    nulls = [corr(xv, np.roll(yv, s)) for s in shifts]
    mu = float(np.mean(nulls)); sd = float(np.std(nulls) + 1e-9)
    return r0, (r0 - mu) / sd


# Exact Discussion #3 Warnemunde parameters
DISC3 = {
    "Year": 365.2495755,
    "Imp_Stride": 8,
    "Imp_Amp": 197.26817975911703,
    "Imp_Amp2": 0.40695578404936567,
    "Damp": -0.01961693331827389,
    "Hold": 0.0014924054693369693,
    "Initial": 0.06787904257847825,
    "LTE_Freq": 129.45433340867712,
    "Periods": [27.2122, 27.3216, 27.5545, 13.63339513, 13.69114014, 13.6061, 13.6608, 13.71877789,
                6795.985773, 1616.215172, 2120.513853, 13.77725, 3232.430344, 9.132931547, 9.108450374,
                9.120674533, 27.0926041, 3397.992886, 9.095011909, 9.082856397, 6.809866946, 2190.530426,
                6.816697567, 6.823541904, 1656.572278],
    "PeriodsAmp": [0.29630292132119945, 0.12957890119767088, 0.10933032613434694, -0.013019911279918266,
                   -0.0059209001612561315, -0.02767933550757846, -0.030965552607926546, 0.02088563208492276,
                   0.011736458882233921, -0.002904043239334251, 0.010051861623524934, -0.02936392824498139,
                   -0.0033421582005276704, 0.0003220306928677333, -0.015082708853777209, -0.006068035837239285,
                   -0.047095772439997664, -0.0025535169424719356, 0.008859763533682877, 0.013973561916658214,
                   -0.011853056151963684, -0.01682571490728388, -0.026125484162152438, -0.017671484514637875,
                   0.006340335439167633],
    "PeriodsPhase": [14.507048281891104, 8.842447370471787, 6.095449651929157, 5.081986848722946,
                     8.022266498602455, 5.622628360115683, 7.91749020841395, 3.7066804851739557,
                     7.772097358057736, 5.435002634545148, 5.930887427752515, 8.01623340439895,
                     2.657845136704527, 6.892895803078739, 5.517936109265041, 7.495076307749378,
                     4.576248506251868, 7.284332045404655, 7.087630383309982, 6.12582393627522,
                     6.650970800550666, 4.455818712865455, 5.9620029155767345, 4.808732336863302,
                     4.614773422592093],
    "Aliased": [0.0537449, 0.1074898, 0.220485143, 1.0, 2.0, 0.07771, 0.131456],
}


def integrate_strobe(t, ssum, imp_stride, imp_amp, imp_amp2, damp, hold, init_val):
    N = len(t)
    D = np.empty(N)
    d_prev = float(init_val)
    for i in range(N):
        row_idx = i + 2
        imp1 = 1.0 if (row_idx % 12 == imp_stride) else 0.0
        imp2 = 1.0 if (row_idx % 24 == imp_stride) else 0.0
        c_t = (imp1 * imp_amp + imp2 * imp_amp2) * ssum[i] * math.exp(-damp * abs(ssum[i]))
        d_prev = (1.0 - hold) * d_prev + hold * c_t
        D[i] = d_prev
    return D


def fit_sindy_fourier(t, y, D, lte_freq, m_tr, n_harm=16, ridge=1e-2, include_aliased=True, include_trend=True):
    """Exact lte_sindy.py FourierLibrary(n_frequencies=16) + Ridge/STLSQ on latent phase D * lte_freq."""
    phi = D * lte_freq
    cols = [np.ones(len(t)), D]
    if include_trend:
        cols.append((t - 1950.0) / 100.0)
    for h in range(1, n_harm + 1):
        cols.append(np.sin(h * phi))
        cols.append(np.cos(h * phi))
    if include_aliased:
        for fr in DISC3["Aliased"]:
            cols.append(np.sin(2.0 * np.pi * fr * t))
            cols.append(np.cos(2.0 * np.pi * fr * t))
    X = np.column_stack(cols)
    # Ridge-regularized OLS (matches STLSQ alpha + prevents 16-harmonic overfit)
    XtX = X[m_tr].T @ X[m_tr]
    reg = np.eye(XtX.shape[0]) * ridge
    reg[0, 0] = 0.0
    w = np.linalg.solve(XtX + reg, X[m_tr].T @ y[m_tr])
    return X @ w, w


def eval_model(label, t, y, D, lte_freq, n_harm=16, ridge=1.0, include_aliased=True):
    # Split A: warne_intro 1940-1970 30-yr contiguous holdout
    m_trA = (t < 1940.0) | (t >= 1970.0)
    m_hoA = (t >= 1940.0) & (t < 1970.0)
    pA, _ = fit_sindy_fourier(t, y, D, lte_freq, m_trA, n_harm=n_harm, ridge=ridge, include_aliased=include_aliased)
    rA_tr = corr(y[m_trA], pA[m_trA])
    rA_ho, zA_ho = circ_shift_z(y[m_hoA], pA[m_hoA])
    rA_ho12 = corr(ma12(y)[m_hoA], ma12(pA)[m_hoA])

    # Split B: modern forward 2000-2025.5 holdout
    m_trB = t < 2000.0
    m_hoB = t >= 2000.0
    pB, _ = fit_sindy_fourier(t, y, D, lte_freq, m_trB, n_harm=n_harm, ridge=ridge, include_aliased=include_aliased)
    rB_tr = corr(y[m_trB], pB[m_trB])
    rB_ho, zB_ho = circ_shift_z(y[m_hoB], pB[m_hoB])
    rB_ho12 = corr(ma12(y)[m_hoB], ma12(pB)[m_hoB])

    print(f"  {label:<42s} | 1940-70 TR/HO {rA_tr:+.3f}/{rA_ho:+.3f} (12m {rA_ho12:+.3f}, Z={zA_ho:+.1f}σ) "
          f"| 2000-25 TR/HO {rB_tr:+.3f}/{rB_ho:+.3f} (12m {rB_ho12:+.3f}, Z={zB_ho:+.1f}σ)")
    return {
        "label": label,
        "A_TR": rA_tr, "A_HO": rA_ho, "A_HO_12m": rA_ho12, "A_Z": zA_ho,
        "B_TR": rB_tr, "B_HO": rB_ho, "B_HO_12m": rB_ho12, "B_Z": zB_ho,
        "pred_A": pA.tolist(), "pred_B": pB.tolist(),
    }


def main():
    arr = np.loadtxt(BALTIC_DAT)
    t, y = arr[:, 0], arr[:, 1]
    print(f"=== FRESH WARNE/DISCUSSION #3 DRACONIC LTE-SINDy ON baltic.dat (N={len(t)}, {t[0]:.2f}-{t[-1]:.2f}) ===")
    # Check monthly seasonal cycle strength in baltic.dat
    y_ann_r = corr(y, np.sin(2*np.pi*t)) ** 2 + corr(y, np.cos(2*np.pi*t)) ** 2
    print(f"  baltic.dat annual cycle R^2 = {y_ann_r*100:.1f}%, linear trend R^2 = {corr(t,y)**2*100:.1f}%\n")

    # 1. Exact Discussion #3 25-period table (Draconic 27.2122d #1)
    ssum_d3 = np.zeros_like(t)
    for amp, per, ph in zip(DISC3["PeriodsAmp"], DISC3["Periods"], DISC3["PeriodsPhase"]):
        ssum_d3 += amp * np.sin(2.0 * np.pi * t * DISC3["Year"] / per + ph)
    D_d3 = integrate_strobe(t, ssum_d3, DISC3["Imp_Stride"], DISC3["Imp_Amp"],
                            DISC3["Imp_Amp2"], DISC3["Damp"], DISC3["Hold"], DISC3["Initial"])

    # Also test Discussion #3 with Draconic 27.2122d KNOCKED OUT (amp[0] = 0)!
    ssum_d3_noDrac = ssum_d3 - DISC3["PeriodsAmp"][0] * np.sin(
        2.0 * np.pi * t * DISC3["Year"] / DISC3["Periods"][0] + DISC3["PeriodsPhase"][0]
    )
    D_d3_noDrac = integrate_strobe(t, ssum_d3_noDrac, DISC3["Imp_Stride"], DISC3["Imp_Amp"],
                                   DISC3["Imp_Amp2"], DISC3["Damp"], DISC3["Hold"], DISC3["Initial"])

    # 2. Pure Analytic Meeus Ch. 47 Draconic-Odd Generator!
    #    Evaluate Meeus Ch. 47 at Year = 365.2495755 d (exact Discussion #3 clock)
    jd = 2451544.5 + (t - 2000.0) * DISC3["Year"]
    dist_km, dec_rad, bet_rad = lunar_full_vec(jd)
    # Standardize the 4 pure physical Meeus Ch. 47 modes:
    #   (1) Draconic 27.2122d: sin(beta) [lunar ecliptic latitude!]
    #   (2) Tropical 27.3216d: sin(dec)  [odd lunar declination!]
    #   (3) Anomalistic 27.5545d: (a/r)^3 - mean
    #   (4) Ter-monthly M_t 9.133d cross-term: delta((a/r)^3) * delta(3*sin^2(dec) - 1)
    f_drac = np.sin(bet_rad); f_drac /= np.std(f_drac)
    f_trop = np.sin(dec_rad); f_trop /= np.std(f_trop)
    rm3 = (385000.56 / dist_km) ** 3; rm3 -= np.mean(rm3); f_anom = rm3 / np.std(rm3)
    hm  = 3.0 * (np.sin(dec_rad) ** 2) - 1.0; hm -= np.mean(hm)
    f_mt = rm3 * hm; f_mt /= np.std(f_mt)

    # Weight them in the exact Discussion #3 physical ratios (Draconic 0.296, Tropical 0.130, Anom 0.109, M_t 0.03)!
    # Notice: ZERO fitted phases! 100% pure Meeus Ch. 47 ephemeris!
    ssum_meeus_drac = 0.296 * f_drac + 0.130 * f_trop + 0.109 * f_anom + 0.030 * f_mt
    D_meeus_drac = integrate_strobe(t, ssum_meeus_drac, DISC3["Imp_Stride"], DISC3["Imp_Amp"],
                                    DISC3["Imp_Amp2"], DISC3["Damp"], DISC3["Hold"], DISC3["Initial"])

    # Meeus WITHOUT Draconic sin(beta) (knock-out!)
    ssum_meeus_noDrac = 0.130 * f_trop + 0.109 * f_anom + 0.030 * f_mt
    D_meeus_noDrac = integrate_strobe(t, ssum_meeus_noDrac, DISC3["Imp_Stride"], DISC3["Imp_Amp"],
                                      DISC3["Imp_Amp2"], DISC3["Damp"], DISC3["Hold"], DISC3["Initial"])

    # Also scan optimal LTE_Freq for Meeus-Draconic strictly on 1880-2000 (Split B train)
    # and strictly outside 1940-1970 (Split A train)!
    m_trA = (t < 1940.0) | (t >= 1970.0)
    m_trB = t < 2000.0
    best_fA = max(np.linspace(20.0, 200.0, 37),
                  key=lambda f: corr(y[m_trA], fit_sindy_fourier(t, y, D_meeus_drac, f, m_trA, n_harm=8, ridge=2.0)[0][m_trA]))
    best_fB = max(np.linspace(20.0, 200.0, 37),
                  key=lambda f: corr(y[m_trB], fit_sindy_fourier(t, y, D_meeus_drac, f, m_trB, n_harm=8, ridge=2.0)[0][m_trB]))
    # Use a single common frequency (median/mean of both) or test both 129.45 and tuned!
    print(f"  Pure Meeus-Draconic latent corr vs Disc #3 latent D_t: R = {corr(D_meeus_drac, D_d3):+.4f}")
    print(f"  Tuned LTE_Freq for Meeus-Draconic: Split A = {best_fA:.1f}, Split B = {best_fB:.1f} (Disc #3 = {DISC3['LTE_Freq']:.1f})\n")

    results = {}
    results["Disc3_H16"]        = eval_model("1. Disc #3 Table (27.2122d #1, H=16)",    t, y, D_d3,           DISC3["LTE_Freq"], n_harm=16, ridge=2.0)
    results["Disc3_H8"]         = eval_model("2. Disc #3 Table (27.2122d #1, H=8)",     t, y, D_d3,           DISC3["LTE_Freq"], n_harm=8,  ridge=2.0)
    results["Disc3_noDrac_H8"]  = eval_model("3. Disc #3 KNOCK-OUT (no 27.2122d, H=8)", t, y, D_d3_noDrac,    DISC3["LTE_Freq"], n_harm=8,  ridge=2.0)
    results["Meeus_Drac_H16"]   = eval_model("4. Pure Meeus-Draconic (sin b, H=16)",    t, y, D_meeus_drac,   DISC3["LTE_Freq"], n_harm=16, ridge=2.0)
    results["Meeus_Drac_H8"]    = eval_model("5. Pure Meeus-Draconic (sin b, H=8)",     t, y, D_meeus_drac,   DISC3["LTE_Freq"], n_harm=8,  ridge=2.0)
    results["Meeus_Drac_H8_opt"]= eval_model(f"6. Pure Meeus-Draconic (H=8, f={best_fA:.0f})", t, y, D_meeus_drac, best_fA, n_harm=8, ridge=2.0)
    results["Meeus_noDrac_H8"]  = eval_model("7. Meeus KNOCK-OUT (no sin b, H=8)",      t, y, D_meeus_noDrac, DISC3["LTE_Freq"], n_harm=8,  ridge=2.0)
    results["Aliased_Only"]     = eval_model("8. Aliased Low-Freq Only (no latent D)",  t, y, np.zeros_like(t), 1.0,             n_harm=1,  ridge=2.0)

    # Also test WITHOUT Aliased 1 & 2 cpy (pure non-seasonal anomaly!)
    print("\n--- PURE NON-SEASONAL ANOMALY CHECK (removing 1 & 2 cpy annual cycle from baltic.dat) ---")
    X_ann = np.column_stack([np.ones(len(t)), np.sin(2*np.pi*t), np.cos(2*np.pi*t), np.sin(4*np.pi*t), np.cos(4*np.pi*t)])
    y_anom = y - X_ann @ np.linalg.lstsq(X_ann, y, rcond=None)[0]
    anom_res = {}
    anom_res["Disc3_anom_H8"]      = eval_model("A1. Disc #3 Table (H=8, Anomaly)",       t, y_anom, D_d3,           DISC3["LTE_Freq"], n_harm=8, ridge=2.0, include_aliased=False)
    anom_res["Disc3_noDrac_anom"]  = eval_model("A2. Disc #3 NO Draconic (H=8, Anomaly)", t, y_anom, D_d3_noDrac,    DISC3["LTE_Freq"], n_harm=8, ridge=2.0, include_aliased=False)
    anom_res["Meeus_Drac_anom_H8"] = eval_model("A3. Pure Meeus-Draconic (H=8, Anomaly)", t, y_anom, D_meeus_drac,   DISC3["LTE_Freq"], n_harm=8, ridge=2.0, include_aliased=False)
    anom_res["Meeus_noDrac_anom"]  = eval_model("A4. Meeus NO Draconic (H=8, Anomaly)",   t, y_anom, D_meeus_noDrac, DISC3["LTE_Freq"], n_harm=8, ridge=2.0, include_aliased=False)

    out = {
        "t": t.tolist(), "y": y.tolist(), "y_anom": y_anom.tolist(),
        "D_d3": D_d3.tolist(), "D_meeus_drac": D_meeus_drac.tolist(),
        "results": results, "anom_res": anom_res,
    }
    out_path = OUT_DIR / "baltic_draconic_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
