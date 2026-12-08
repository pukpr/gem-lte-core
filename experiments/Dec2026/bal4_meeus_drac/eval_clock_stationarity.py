#!/usr/bin/env python3
"""
Clock Pinning & Half-Split Stationarity Audit on Baltic MSL (BAL4, 1880-2026)
=============================================================================
Evaluates at FULL MONTHLY RESOLUTION (F9=0, besk=0, IIR_AR2=FALSE, DLOD_REF=TRUE):
  1. Annual Time-Base (YEAR) Sweep across 1880-1953 (H1) <-> 1953-2026 (H2) cross-half OOS:
     - Tropical (365.242189 d), Warne (365.2495755 d), Julian (365.250000 d),
       Sidereal (365.256363 d), Anomalistic (365.259636 d) + fine grid 365.238..365.264 d.
     - Tested at H=1 (pure carrier), H=6 (sweet spot), and H=16 (high-winding sensitivity).
  2. Tropical (27.321582 d) vs Sidereal (27.321662 d) for the 27.3216 d Lunar Term +
     Meeus Ch. 47 Secular/Precessional Quadratic Drift (T^2 acceleration on F, L, M').
  3. Direct Half-1 (1880-1953) vs Half-2 (1953-2026) Independent REFINE Stationarity Audit:
     - Compares H1->H2 vs H2->H1 cross-half OOS on all 4 Baltic gauges (BAL4),
     - Measures exact amplitude & phase drift (Delta phi over 73 yr) of the dominant lunar
       constituents (Draconic, Tropical, Anomalistic, Mf, 18.61 yr Node) and infers the
       exact implied clock correction Delta YEAR / Delta P!
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/bal4_meeus_drac"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())
WARNE = json.loads((ROOT / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())

BAL4_LEGS = [
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
    ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
    ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
]

# Base Year_in_Days inside Ada (src/gem-lte.adb:36)
ADA_YEAR_BASE = 365.2422484
MID_YEAR = 1953.0   # Exact midpoint of 1880.0 .. 2026.0 (73 yr H1, 73 yr H2)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def wrap_pi(x):
    return float((x + np.pi) % (2.0 * np.pi) - np.pi)


def load_bal4():
    legs = {}
    for fn, src in BAL4_LEGS:
        a = np.loadtxt(src)
        ok = (a[:, 1] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2026.0)
        legs[fn] = (a[ok, 0], a[ok, 1])
    return legs


def build_warne_forcing(t, year_len, p_trop=27.321661554, include_secular=False):
    """
    Exact WARNE_18 free-form forcing s(t) and integrated manifold D(t) at arbitrary year_len,
    arbitrary 27.3216 d period (tropical 27.321582 vs sidereal 27.321662), and optional
    Meeus Ch. 47 quadratic secular/precessional drift (T^2 terms on F, L, M').
    Phases are anchored at t_mid = 1953.0 so changing year_len or p_trop purely rotates
    the slope across H1 (1880-1953) vs H2 (1953-2026) without an arbitrary global phase offset!
    """
    dt = float(WARNE["DeltaTime"])
    yr0 = float(WARNE["Year"])
    t_mid = MID_YEAR
    T_jc = (t - 2000.0) / 100.0
    T_mid = (t_mid - 2000.0) / 100.0
    D2R = np.pi / 180.0

    # Meeus Ch. 47 quadratic secular coefficients (deg / century^2):
    # F (Draconic): -0.0036539, L (Tropical): -0.0015786, M' (Anom): +0.0087414
    s = np.zeros_like(t, dtype=float)
    for per_s, amp, ph in zip(WARNE["Periods"], WARNE["PeriodsAmp"], WARNE["PeriodsPhase"]):
        P0 = float(per_s)
        P = p_trop if abs(P0 - 27.3216) < 0.001 else P0
        # Phase anchored at t_mid
        ph_mid = 2.0 * np.pi * (t_mid + dt) * yr0 / P0 + float(ph)
        dphase = 2.0 * np.pi * (t - t_mid) * year_len / P
        if include_secular:
            if abs(P0 - 27.2122) < 0.002:
                dphase = dphase + (-0.0036539 * (T_jc**2 - T_mid**2)) * D2R
            elif abs(P0 - 27.3216) < 0.002:
                dphase = dphase + (-0.0015786 * (T_jc**2 - T_mid**2)) * D2R
            elif abs(P0 - 27.5545) < 0.002:
                dphase = dphase + (+0.0087414 * (T_jc**2 - T_mid**2)) * D2R
            elif abs(P0 - 13.6608) < 0.002:
                dphase = dphase + (2.0 * -0.0015786 * (T_jc**2 - T_mid**2)) * D2R
            elif abs(P0 - 13.6061) < 0.002:
                dphase = dphase + (2.0 * -0.0036539 * (T_jc**2 - T_mid**2)) * D2R
        s += float(amp) * np.sin(ph_mid + dphase)

    # Exact 1st-order Hold integrator (matching LTE_MLR.py & lt.exe)
    hold = float(WARNE["Hold"])
    imp_amp = float(WARNE["Imp_Amp"])
    damp = float(WARNE["Damp"])
    # Peak at frac ~ 0.5833 (Imp_Stride=8 on baltic_3pt_na)
    D = np.zeros_like(t, dtype=float)
    dprev = float(WARNE["Initial"])
    for i in range(len(t)):
        frac = t[i] % 1.0
        imp = 1.0 if abs(frac - 0.5833333) < 0.04 else 0.0
        ct = imp * imp_amp * s[i] * np.exp(-damp * abs(s[i]))
        dprev = (1.0 - hold) * dprev + hold * ct
        D[i] = dprev
    return D


def eval_sin_ols(D, y, m_tr, m_ho, n_harm, k_rad, ridge=1e-4):
    """Exact sinusoidal regression (matching LTE_MLR / lt.exe NM=1) on train -> test."""
    cols = [np.ones_like(D), D]
    for h in range(1, n_harm + 1):
        cols.append(np.sin(h * k_rad * D))
        cols.append(np.cos(h * k_rad * D))
    X = np.column_stack(cols)
    Xt = X[m_tr]
    yt = y[m_tr]
    A = Xt.T @ Xt + ridge * np.eye(X.shape[1])
    A[0, 0] -= ridge
    w = np.linalg.solve(A, Xt.T @ yt)
    pred = X @ w
    return corr(y[m_tr], pred[m_tr]), corr(y[m_ho], pred[m_ho]), pred


def build_warne_lp52(year_len):
    lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    dt = float(WARNE["DeltaTime"])
    yr0 = float(WARNE["Year"])
    used = set()
    for per, amp, ph in zip(WARNE["Periods"], WARNE["PeriodsAmp"], WARNE["PeriodsPhase"]):
        P = float(per)
        diffs = [abs(abs(row[0]) - P) / P for row in lp52]
        j = int(np.argmin(diffs))
        if diffs[j] < 0.0005 and j not in used:
            used.add(j)
            P_lt = lp52[j][0]
            t_mid = MID_YEAR
            ph_w_mid = 2.0 * np.pi * (t_mid + dt) * yr0 / P + float(ph)
            if P_lt > 0:
                ph_lt = wrap_pi(ph_w_mid - 2.0 * np.pi * t_mid * year_len / P_lt)
                lp52[j][1] = float(amp); lp52[j][2] = ph_lt
            else:
                ph_lt = wrap_pi(-(ph_w_mid - 2.0 * np.pi * t_mid * year_len / abs(P_lt)))
                lp52[j][1] = -float(amp); lp52[j][2] = ph_lt
    return lp52


def run_ada_half(tag, train_half, year_len, n_harm=6, refine=True):
    """Run lt.exe BAL4 trained on H1 (1880-1953) or H2 (1953-2026) and tested on the opposite half."""
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    k_spring = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)
    p = json.loads(json.dumps(SEED_P))
    for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
              "sem1", "sem2", "cw1", "cw2", "IR", "mp", "mb", "besk", "shfT", "year"]:
        p[k] = 0.0
    p["delB"] = 0.0833333333
    p["asym"] = float(WARNE["Hold"]) * float(WARNE["Imp_Amp"])
    p["ma"]   = float(WARNE["Hold"])
    p["init"] = float(WARNE["Initial"])
    p["lpap"] = build_warne_lp52(year_len)
    p["ltep"] = [k_spring]
    p["harm"] = [float(h) for h in range(1, n_harm + 1)]

    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (fn, src) in enumerate(BAL4_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = year_len - ADA_YEAR_BASE
    resp = f"""-FSTART                        0.1
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
LEGS                           4
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
"""
    (d / "lt.exe.resp").write_text(resp)

    tr_s, tr_e = ("1880.0", "1953.0") if train_half == "H1" else ("1953.0", "2026.0")
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
    if refine:
        env_e = env.copy()
        env_e["REFINE"] = "FALSE"
        env_e["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    leg1 = None
    for i, (fn, _) in enumerate(BAL4_LEGS, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2026.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        m_tr = (t < MID_YEAR) if train_half == "H1" else (t >= MID_YEAR)
        m_ho = ~m_tr
        legs_out[fn] = {"TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho])}
        if i == 1:
            leg1 = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}

    p_post = json.loads((d / "lt.exe.p").read_text())
    return {
        "tag": tag, "train_half": train_half, "year_len": year_len, "n_harm": n_harm,
        "bal_TR": legs_out["baltic_3pt_na.dat"]["TR"],
        "bal_HO": legs_out["baltic_3pt_na.dat"]["HO"],
        "mean4_TR": float(np.mean([v["TR"] for v in legs_out.values()])),
        "mean4_HO": float(np.mean([v["HO"] for v in legs_out.values()])),
        "legs": legs_out, "leg1": leg1,
        "p_post": {
            "year": p_post["year"], "delB": p_post["delB"], "ma": p_post["ma"],
            "asym": p_post["asym"], "ltep": p_post["ltep"],
            "lpap_top": [[p_post["lpap"][j][0], p_post["lpap"][j][1], p_post["lpap"][j][2]]
                         for j in [1, 0, 6, 34, 4, 7, 5, 8]],  # Drac, Trop, Anom, Drac-nod, Mf, Mf-an, 2F, 18.61y
        },
    }


def main():
    legs = load_bal4()
    k_mlr = float(WARNE["LTE_Freq"])

    # =========================================================================
    # PART 1: FINE ANNUAL TIME-BASE (YEAR) SWEEP ON H1<->H2 CROSS-HALF OOS
    # =========================================================================
    print("=== PART 1: ANNUAL TIME-BASE (YEAR) SWEEP ON H1 (1880-1953) <-> H2 (1953-2026) ===")
    yr_grid = np.linspace(365.238, 365.264, 53)
    # Also include exact astronomical reference years
    ref_years = {
        "Tropical":    365.242189,
        "Warne_MLR":   365.2495755,
        "Julian":      365.250000,
        "Sidereal":    365.256363,
        "Anomalistic": 365.259636,
    }
    sweep_rows = []
    for yr in yr_grid:
        row = {"year_len": float(yr)}
        for H in [1, 6, 16]:
            h12_list, h21_list = [], []
            for fn, (t, y) in legs.items():
                D = build_warne_forcing(t, yr)
                m1 = t < MID_YEAR
                m2 = t >= MID_YEAR
                _, ho12, _ = eval_sin_ols(D, y, m1, m2, H, k_mlr)
                _, ho21, _ = eval_sin_ols(D, y, m2, m1, H, k_mlr)
                h12_list.append(ho12); h21_list.append(ho21)
            row[f"H{H}_12"] = float(np.mean(h12_list))
            row[f"H{H}_21"] = float(np.mean(h21_list))
            row[f"H{H}_sym"] = 0.5 * (row[f"H{H}_12"] + row[f"H{H}_21"])
        sweep_rows.append(row)

    for H in [1, 6, 16]:
        best = max(sweep_rows, key=lambda r: r[f"H{H}_sym"])
        print(f"  Best YEAR at H={H:<2d}: {best['year_len']:.5f} d | H1->H2={best[f'H{H}_12']:+.3f}, H2->H1={best[f'H{H}_21']:+.3f}, Sym={best[f'H{H}_sym']:+.3f}")

    print("\n  Exact Astronomical Reference Years (4-Leg Cross-Half Sym HO = 0.5*(H1->H2 + H2->H1)):")
    ref_results = {}
    for name, yr in ref_years.items():
        r_ref = {"year_len": yr}
        for H in [1, 6, 16]:
            h12, h21 = [], []
            for fn, (t, y) in legs.items():
                D = build_warne_forcing(t, yr)
                m1, m2 = t < MID_YEAR, t >= MID_YEAR
                _, c12, _ = eval_sin_ols(D, y, m1, m2, H, k_mlr)
                _, c21, _ = eval_sin_ols(D, y, m2, m1, H, k_mlr)
                h12.append(c12); h21.append(c21)
            r_ref[f"H{H}_12"] = float(np.mean(h12))
            r_ref[f"H{H}_21"] = float(np.mean(h21))
            r_ref[f"H{H}_sym"] = 0.5 * (r_ref[f"H{H}_12"] + r_ref[f"H{H}_21"])
        ref_results[name] = r_ref
        print(f"    {name:<12s} ({yr:.6f} d) | H=1: {r_ref['H1_sym']:+.3f} | H=6: {r_ref['H6_sym']:+.3f} ({r_ref['H6_12']:+.3f}/{r_ref['H6_21']:+.3f}) | H=16: {r_ref['H16_sym']:+.3f}")

    # =========================================================================
    # PART 2: TROPICAL (27.321582 d) VS SIDEREAL (27.321662 d) + SECULAR DRIFT
    # =========================================================================
    print("\n=== PART 2: TROPICAL vs SIDEREAL 27.3216d & MEEUS CH.47 SECULAR DRIFT (T^2) ===")
    p2_cases = [
        ("Tropical_27.321582_noT2",  365.2495755, 27.321582, False),
        ("Sidereal_27.321662_noT2",  365.2495755, 27.321662, False),
        ("Tropical_27.321582_withT2", 365.2495755, 27.321582, True),
        ("Sidereal_27.321662_withT2", 365.2495755, 27.321662, True),
        ("TropYr_Trop27_withT2",     365.242189,  27.321582, True),
        ("SidYr_Sid27_withT2",       365.256363,  27.321662, True),
    ]
    p2_out = []
    for cname, yr, pt, sec in p2_cases:
        row = {"case": cname, "year_len": yr, "p_trop": pt, "secular_T2": sec}
        for H in [1, 6, 16]:
            h12, h21 = [], []
            for fn, (t, y) in legs.items():
                D = build_warne_forcing(t, yr, p_trop=pt, include_secular=sec)
                m1, m2 = t < MID_YEAR, t >= MID_YEAR
                _, c12, _ = eval_sin_ols(D, y, m1, m2, H, k_mlr)
                _, c21, _ = eval_sin_ols(D, y, m2, m1, H, k_mlr)
                h12.append(c12); h21.append(c21)
            row[f"H{H}_12"] = float(np.mean(h12))
            row[f"H{H}_21"] = float(np.mean(h21))
            row[f"H{H}_sym"] = 0.5 * (row[f"H{H}_12"] + row[f"H{H}_21"])
        p2_out.append(row)
        print(f"  {cname:<28s} | H=1: {row['H1_sym']:+.4f} | H=6: {row['H6_sym']:+.4f} ({row['H6_12']:+.3f}/{row['H6_21']:+.3f}) | H=16: {row['H16_sym']:+.4f}")

    # =========================================================================
    # PART 3: INDEPENDENT H1 vs H2 lt.exe REFINE STATIONARITY AUDIT (BAL4)
    # =========================================================================
    print("\n=== PART 3: INDEPENDENT H1 (1880-1953) vs H2 (1953-2026) lt.exe REFINE AUDIT ===")
    specs = [
        ("STAT_H1_WarneYr", "H1", 365.2495755, 6),
        ("STAT_H2_WarneYr", "H2", 365.2495755, 6),
        ("STAT_H1_TropYr",  "H1", 365.2421890, 6),
        ("STAT_H2_TropYr",  "H2", 365.2421890, 6),
    ]
    p3_out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda s: run_ada_half(*s), specs):
            p3_out[r["tag"]] = r
            print(f"  {r['tag']:<18s} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} | 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f} | post year_corr={r['p_post']['year']:+.6f}")

    # Compare H1 vs H2 polished constituent phases at WarneYr to measure non-stationarity / implied clock drift!
    print("\n--- H1 vs H2 Polished Parameter & Phase Drift (WarneYr = 365.2495755 d, Delta t = 73 yr) ---")
    p1 = p3_out["STAT_H1_WarneYr"]["p_post"]
    p2 = p3_out["STAT_H2_WarneYr"]["p_post"]
    names8 = ["Draconic 27.21d", "Tropical 27.32d", "Anom 27.55d", "Drac-nod 27.09d",
              "Mf 13.66d", "Mf-anom 13.78d", "2F 13.61d", "Node 18.61yr"]
    drift_rows = []
    for nm, r1, r2 in zip(names8, p1["lpap_top"], p2["lpap_top"]):
        P_d = r1[0]
        a1, ph1 = r1[1], r1[2]
        a2, ph2 = r2[1], r2[2]
        # Account for sign flip if amp changed sign
        if a1 * a2 < 0:
            a2 = -a2; ph2 = wrap_pi(ph2 + np.pi)
        dph = wrap_pi(ph2 - ph1)
        # Implied Delta YEAR over 73 yr: dph = 2*pi * 73 * dY / P_d  =>  dY = dph * P_d / (2*pi * 73)
        dy_imp = dph * abs(P_d) / (2.0 * np.pi * 73.0)
        drift_rows.append({
            "name": nm, "P": P_d, "amp_H1": a1, "amp_H2": a2,
            "ph_H1": ph1, "ph_H2": ph2, "dph_rad": dph, "implied_dYear": dy_imp,
        })
        print(f"  {nm:<16s} | A: {a1:+.4f} vs {a2:+.4f} | dPhi={dph:+.3f} rad ({np.degrees(dph):+5.1f} deg) | implied dYear={dy_imp:+.5f} d")

    out_path = OUT_DIR / "clock_stationarity_results.json"
    out_path.write_text(json.dumps({
        "year_sweep": sweep_rows,
        "ref_years": ref_results,
        "trop_vs_sid_secular": p2_out,
        "half_refine": p3_out,
        "phase_drift_H1_vs_H2": drift_rows,
    }, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
