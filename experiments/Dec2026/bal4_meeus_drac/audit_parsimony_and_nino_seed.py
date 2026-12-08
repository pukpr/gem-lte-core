#!/usr/bin/env python3
"""
Plausibility & Parsimony Audit (Baltic BAL4) + Equatorial Parity Comparison + NINO34 MLR Warm Seed
==================================================================================================
1. Plausibility & Parsimony of Baltic Free-Form LPAP:
   - Astronomical Doodson/Meeus Ch. 47 origin & variance share of the 18 WARNE lines (and post-REFINE).
   - Top-K parsimony pruning curve (K = 1, 2, 3, 5, 8, 12, 18) on BAL4 (full monthly resolution).
2. Baltic Odd-Parity vs NINO34 Even-Parity MEEUS Spectral Audit:
   - Direct amplitude/variance comparison across the same lunar basis periods showing spherical-harmonic
     latitude-parity inversion (P_2^1 sin(2*dec) at 58N vs P_2^0 (3*sin^2(dec)-1) at 0N).
3. Testing the LTE_MLR Free-Form LPAP "Warm Seed" on NINO34 (nino34.dat, 1880-2000 TR / 2000-2025 HO):
   - Negative control: Baltic Draconic odd-parity seed on NINO34.
   - Equatorial even-parity 8-line MLR warm seed -> pure-Python LTE_MLR -> lt.exe (DLOD_REF TRUE,
     NM=1, H=1..4 / 1..6, REFINE=TRUE) vs native TIDES=MEEUS_R3 & TIDES=MEEUS_MAIN on NINO34.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/bal4_meeus_drac"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
SEED_P = json.loads((BAL4_DIR / "lt.exe.p").read_text())
NINO_SEED_P = json.loads((ROOT / "Feb2026/nino34/lt.exe.p").read_text())
WARNE = json.loads((ROOT / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())
NINO34_DAT = (DATA_DIR / "nino34.dat").resolve()

BAL4_LEGS = [
    ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
    ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
    ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
]

# Astronomical identity table for the 18 matched WARNE periods
ASTRO_META = {
    27.2122: ("Draconic (F, sin β)",        "Odd (lat/dec)"),
    27.3217: ("Tropical (L, sin δ)",        "Odd (declination)"),
    27.5545: ("Anomalistic (M', a/r³)",     "Even (distance)"),
    27.0927: ("Draconic-nodal (F+Ω)",       "Odd (lat/dec)"),
    13.6608: ("Mf fortnightly (2L, sin²δ)", "Even (declination)"),
    13.7773: ("Mf-anom (2L−M')",            "Even (dec×dist)"),
    13.6061: ("2F fortnightly (sin²β)",     "Even (latitude)"),
    13.6334: ("Mf-nodal (F+L)",             "Even (dec×lat)"),
    9.1085:  ("3F/3L ter-monthly",          "Odd/Cross (3L)"),
    9.1207:  ("Mt-nodal (2L+M'−Ω)",         "Even (cross)"),
    9.1330:  ("Mt (2L+M', r⁻³sin²δ)",       "Even (cross)"),
    6793.5:  ("Lunar Node Ω (18.61 yr)",    "Long-period"),
    3396.7:  ("Semi-Node 2Ω (9.30 yr)",     "Long-period"),
    3232.6:  ("Lunar Perigee ϖ (8.85 yr)",  "Long-period"),
    2190.4:  ("Perigee+Node (6.00 yr)",     "Long-period"),
    2120.9:  ("2ϖ−Ω beat (5.81 yr)",        "Long-period"),
    1656.3:  ("2ϖ+Ω beat (4.54 yr)",        "Long-period"),
    1616.3:  ("Semi-Perigee 2ϖ (4.43 yr)",  "Long-period"),
}


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def lookup_astro(P):
    best_k = min(ASTRO_META.keys(), key=lambda k: abs(k - abs(P)))
    if abs(best_k - abs(P)) / max(1.0, abs(P)) < 0.01:
        return ASTRO_META[best_k]
    return ("Other", "Other")


def build_warne_lp52_ranked():
    """Return full 52-slot WARNE LPAP and list of matched (slot_idx, P, amp, ph) sorted by |amp|."""
    lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    dt = float(WARNE["DeltaTime"])
    yr = float(WARNE["Year"])
    used = set()
    entries = []
    for per, amp, ph in zip(WARNE["Periods"], WARNE["PeriodsAmp"], WARNE["PeriodsPhase"]):
        P = float(per)
        diffs = [abs(abs(row[0]) - P) / P for row in lp52]
        j = int(np.argmin(diffs))
        if diffs[j] < 0.0005 and j not in used:
            used.add(j)
            P_lt = lp52[j][0]
            t_mid = 1950.0
            ph_w_mid = 2.0 * np.pi * (t_mid + dt) * yr / P + float(ph)
            if P_lt > 0:
                ph_lt = (ph_w_mid - 2.0 * np.pi * t_mid * yr / P_lt + np.pi) % (2.0 * np.pi) - np.pi
                a_lt = float(amp)
            else:
                ph_lt = (-(ph_w_mid - 2.0 * np.pi * t_mid * yr / abs(P_lt)) + np.pi) % (2.0 * np.pi) - np.pi
                a_lt = -float(amp)
            lp52[j][1] = a_lt
            lp52[j][2] = ph_lt
            entries.append((j, P_lt, a_lt, ph_lt))
    entries.sort(key=lambda x: abs(x[2]), reverse=True)
    return lp52, entries


def run_bal4_topk(k_top, entries, ltep1, refine=False, n_harm=6):
    tag = f"PARS_K{k_top:02d}_{'REF' if refine else 'Z1'}"
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    for j, P_lt, a_lt, ph_lt in entries[:k_top]:
        lp52[j][1] = a_lt
        lp52[j][2] = ph_lt

    p = json.loads(json.dumps(SEED_P))
    for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
              "sem1", "sem2", "cw1", "cw2", "IR", "mp", "mb", "besk", "shfT", "year"]:
        p[k] = 0.0
    p["delB"] = 0.0833333333
    p["asym"] = float(WARNE["Hold"]) * float(WARNE["Imp_Amp"])
    p["ma"]   = float(WARNE["Hold"])
    p["init"] = float(WARNE["Initial"])
    p["lpap"] = lp52
    p["ltep"] = [float(ltep1)]
    p["harm"] = [float(h) for h in range(1, n_harm + 1)]

    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (fn, src) in enumerate(BAL4_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    resp = f"""-FSTART                        0.1
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           0.00732710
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
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1880.0", "TRAIN_END": "2000.0",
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

    trs, hos = [], []
    bal_tr = bal_ho = float("nan")
    for i, (fn, _) in enumerate(BAL4_LEGS, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2026.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        m_tr, m_ho = t < 2000.0, t >= 2000.0
        tr_i, ho_i = corr(o[m_tr], m[m_tr]), corr(o[m_ho], m[m_ho])
        trs.append(tr_i); hos.append(ho_i)
        if i == 1:
            bal_tr, bal_ho = tr_i, ho_i
    return {
        "k_top": k_top, "refine": refine, "n_harm": n_harm,
        "bal_TR": bal_tr, "bal_HO": bal_ho,
        "mean4_TR": float(np.mean(trs)), "mean4_HO": float(np.mean(hos)),
    }


def run_nino34_lt(tag, tides_mode, lp52=None, ltep1=1.0, n_harm=6, ma=0.05, asym=1.0,
                  delb=0.8333, init_val=0.0, refine=True, dlod_ref=True, nm=1,
                  use_nino_seed=False, year_corr=0.0):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(NINO34_DAT, d / "nino34.dat")

    if use_nino_seed:
        p = json.loads(json.dumps(NINO_SEED_P))
        p["besk"] = 0.0
        p["IR"] = 0.0
        p["init"] = init_val
        p["ltep"] = [float(ltep1)] if nm == 1 else [float(ltep1), float(ltep1) * 1.618]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
        if lp52 is not None:
            p["lpap"] = lp52
    else:
        p = json.loads(json.dumps(SEED_P))
        for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
                  "sem1", "sem2", "cw1", "cw2", "IR", "mp", "mb", "besk", "shfT", "year"]:
            p[k] = 0.0
        p["delB"] = delb
        p["asym"] = asym
        p["ma"]   = ma
        p["init"] = init_val
        if lp52 is not None:
            p["lpap"] = lp52
        p["ltep"] = [float(ltep1)] if nm == 1 else [float(ltep1), float(ltep1) * 1.618]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]

    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    nh_str = " ".join(["1"] * n_harm)
    resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  nino34.dat
MAXH                           32
NH                             "{nh_str}"
NM                             {nm}
YEAR                           {year_corr:.8f}
IDATE                          1882.0
INIT_DATE                      1882.0
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          {tides_mode}
DLOD_REF                       {"TRUE" if dlod_ref else "FALSE"}
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                {"0.0" if use_nino_seed else "296.0"}
TREND                          TRUE
ACCEL                          FALSE
F9                             0
"""
    (d / "lt.exe.resp").write_text(resp)
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1882.0", "TRAIN_END": "2000.0",
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "3", "REFINE_ITERS": "10", "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    if refine:
        env_e = env.copy()
        env_e["REFINE"] = "FALSE"
        env_e["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(d / "lte_results.csv", delimiter=",")
    ok = (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
    t, m, o, f = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
    m_tr, m_ho = t < 2000.0, t >= 2000.0
    return {
        "tag": tag, "tides": tides_mode, "nm": nm, "n_harm": n_harm, "refine": refine,
        "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
        "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(), "F": f.tolist(),
    }


def extract_meeus_spectrum(t_vec, f_vec, periods):
    """Fit sin/cos amplitudes of a tidal forcing series at the given lunar periods."""
    yr = 365.2422
    cols = []
    for P in periods:
        ang = 2.0 * np.pi * t_vec * yr / P
        cols.append(np.sin(ang)); cols.append(np.cos(ang))
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, f_vec - np.mean(f_vec), rcond=None)
    amps = [float(np.hypot(coef[2*i], coef[2*i+1])) for i in range(len(periods))]
    phs  = [float(np.arctan2(coef[2*i+1], coef[2*i])) for i in range(len(periods))]
    tot = sum(a*a for a in amps) + 1e-24
    return [{"P": float(P), "amp": a, "phase": ph, "var_pct": 100.0 * a*a / tot}
            for P, a, ph in zip(periods, amps, phs)]


def main():
    # =========================================================================
    # PART 1: BALTIC TIDAL FACTOR PLAUSIBILITY & PARSIMONY
    # =========================================================================
    print("=== PART 1: BALTIC FREE-FORM LPAP PLAUSIBILITY & PARSIMONY ===")
    _, entries = build_warne_lp52_ranked()
    tot_v = sum(e[2]**2 for e in entries)
    # Also read post-REFINE amplitudes from FF_S2_H6_2000/lt.exe.p
    p_ref = json.loads((OUT_DIR / "FF_S2_H6_2000/lt.exe.p").read_text())["lpap"]

    table_18 = []
    cum_pct = 0.0
    parity_var = {"Odd": 0.0, "Even": 0.0, "Long-period": 0.0}
    for rank, (j, P_lt, a_lt, ph_lt) in enumerate(entries, 1):
        pct = 100.0 * (a_lt**2) / tot_v
        cum_pct += pct
        name, par = lookup_astro(P_lt)
        if par.startswith("Odd"):
            parity_var["Odd"] += pct
        elif par.startswith("Even"):
            parity_var["Even"] += pct
        else:
            parity_var["Long-period"] += pct
        a_post = float(p_ref[j][1])
        table_18.append({
            "rank": rank, "slot": j, "P": P_lt, "amp_seed": a_lt, "amp_post": a_post,
            "var_pct": pct, "cum_pct": cum_pct, "astro": name, "parity": par,
        })
        if rank <= 12:
            print(f"  #{rank:2d} P={abs(P_lt):9.4f} d | A_seed={a_lt:+.4f} A_ref={a_post:+.4f} "
                  f"| var={pct:5.2f}% (cum {cum_pct:5.1f}%) | {name:<26s} [{par}]")
    print(f"  Parity variance share (Baltic WARNE_18): Odd={parity_var['Odd']:.1f}%, Even={parity_var['Even']:.1f}%, Long-period={parity_var['Long-period']:.1f}%")

    # Top-K parsimony pruning curve on BAL4 (full monthly resolution, 2000-2025)
    k_spring = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)
    print("\n--- Top-K Parsimony Pruning on BAL4 (2000-2025, Full Monthly Resolution) ---")
    ks = [1, 2, 3, 5, 8, 12, 18]
    pars_z1, pars_ref = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_z1  = [ex.submit(run_bal4_topk, k, entries, k_spring, False, 1) for k in ks]
        f_ref = [ex.submit(run_bal4_topk, k, entries, k_spring, True,  6) for k in ks]
        for fut in f_z1:
            r = fut.result(); pars_z1.append(r)
            print(f"  Zero-Shot H=1  Top-{r['k_top']:2d} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} | 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f}")
        for fut in f_ref:
            r = fut.result(); pars_ref.append(r)
            print(f"  REFINE    H=6  Top-{r['k_top']:2d} | baltic_3pt TR={r['bal_TR']:+.3f} HO={r['bal_HO']:+.3f} | 4-Leg TR/HO={r['mean4_TR']:+.3f}/{r['mean4_HO']:+.3f}")

    # =========================================================================
    # PART 2: BALTIC ODD-PARITY VS NINO34 EVEN-PARITY MEEUS SPECTRAL AUDIT
    # =========================================================================
    print("\n=== PART 2: BALTIC ODD-PARITY vs NINO34 EVEN-PARITY MEEUS AUDIT ===")
    # Extract MEEUS_R3 and MEEUS_MAIN raw forcing on nino34.dat via TEST_ONLY=TRUE (ma=1.0 => F = raw forcing!)
    r_m3_raw = run_nino34_lt("NINO_M3_BASELINE", "MEEUS_R3", ltep1=1.0, n_harm=6,
                             init_val=0.0, refine=True, dlod_ref=False, nm=1, use_nino_seed=True)
    r_mm_raw = run_nino34_lt("NINO_MM_BASELINE", "MEEUS_MAIN", ltep1=1.0, n_harm=6,
                             init_val=0.285217144, refine=True, dlod_ref=False, nm=2, use_nino_seed=True)
    print(f"  [NINO34 Native MEEUS_R3   NM=1 H=6 REFINE] TR={r_m3_raw['TR']:+.3f} HO={r_m3_raw['HO']:+.3f}")
    print(f"  [NINO34 Native MEEUS_MAIN NM=2 H=6 REFINE] TR={r_mm_raw['TR']:+.3f} HO={r_mm_raw['HO']:+.3f}")

    # Compare the raw Meeus Ch. 47 equatorial forcing (MEEUS_R3) vs Baltic WARNE_18 across key lunar periods
    key_P = [27.21222, 27.32166, 27.55455, 13.66083, 13.63342, 13.60611, 13.77727, 9.13295, 9.12069, 6793.48, 3232.61]
    t_n = np.array(r_m3_raw["t"])
    # Recompute raw MEEUS_R3 forcing directly in Python (exact formula: (a/r)^3 * (3sin^2(dec)-1)) for clean spectrum
    T_jc = ((2451544.5 + (t_n - 2000.0) * 365.25) - 2451545.0) / 36525.0
    D2R = np.pi / 180.0
    L  = (218.3164477 + 481267.88123421 * T_jc) * D2R
    Mm = (134.9633964 + 477198.8675055 * T_jc) * D2R
    FF = (93.272095   + 483202.0175233 * T_jc) * D2R
    DD = (297.8501921 + 445267.1114034 * T_jc) * D2R
    lam = L + (6.288774*np.sin(Mm) + 1.274027*np.sin(2*DD-Mm) + 0.658314*np.sin(2*DD) + 0.213618*np.sin(2*Mm)) * D2R
    bet = (5.128122*np.sin(FF) + 0.280602*np.sin(Mm+FF) + 0.277693*np.sin(Mm-FF)) * D2R
    dist = 385000.56 - 20905.355*np.cos(Mm) - 3699.111*np.cos(2*DD-Mm) - 2955.968*np.cos(2*DD)
    eps = 23.439291 * D2R
    sdec = np.sin(bet)*np.cos(eps) + np.cos(bet)*np.sin(eps)*np.sin(lam)
    f_eq_r3 = ((385000.56 / dist)**3) * (3.0 * sdec**2 - 1.0)
    spec_eq = extract_meeus_spectrum(t_n, f_eq_r3, key_P)

    # Baltic WARNE_18 variance share on the same key periods
    bal_map = {round(abs(e[1]), 2): (e[2]**2 / tot_v * 100.0) for e in entries}
    parity_comp = []
    print("\n  Period (d)   | Astronomical Line         | Baltic WARNE_18 | NINO34 MEEUS_R3")
    for s in spec_eq:
        nm_a, par_a = lookup_astro(s["P"])
        b_pct = bal_map.get(round(s["P"], 2), 0.0)
        parity_comp.append({"P": s["P"], "astro": nm_a, "parity": par_a, "baltic_pct": b_pct, "nino_pct": s["var_pct"]})
        print(f"  {s['P']:10.4f} d | {nm_a:<25s} | {b_pct:14.2f}% | {s['var_pct']:14.2f}%")

    # =========================================================================
    # PART 3: TESTING THE LTE_MLR FREE-FORM LPAP "WARM SEED" ON NINO34
    # =========================================================================
    print("\n=== PART 3: TESTING LTE_MLR FREE-FORM LPAP WARM SEED ON NINO34 (1882-2000 TR / 2000-2025 HO) ===")
    # (A) Negative Control: Baltic Draconic odd-parity WARNE_18 seed directly on NINO34
    warne_lp52, _ = build_warne_lp52_ranked()
    r_nino_drac = run_nino34_lt("NINO_DRAC_NEGCTRL", "DEFAULT", lp52=warne_lp52,
                                ltep1=k_spring, n_harm=6, ma=float(WARNE["Hold"]),
                                asym=float(WARNE["Hold"])*float(WARNE["Imp_Amp"]),
                                delb=0.0833333, init_val=float(WARNE["Initial"]),
                                refine=True, dlod_ref=True, nm=1, use_nino_seed=False, year_corr=0.00732710)
    print(f"  [Negative Control: Baltic Draconic LPAP on NINO34]  TR={r_nino_drac['TR']:+.3f} HO={r_nino_drac['HO']:+.3f}")

    # (B) Build a clean 8-line Equatorial Even-Parity MLR Warm Seed from MEEUS_R3 spectrum!
    #     (Top-8 even-parity lines: 13.6608, 27.5545, 13.6334, 9.1330, 13.7773, 9.1207, 6793.5, 3232.6 d)
    eq_lp52 = [[float(row[0]), 0.0, 0.0] for row in SEED_P["lpap"]]
    eq_keep = [13.66083, 27.55455, 13.63342, 9.13295, 13.77727, 9.12069, 6793.48, 3232.61]
    eq_spec_map = {round(s["P"], 2): s for s in spec_eq}
    # Normalize amplitudes so RMS ~ 0.35
    raw_amps = [eq_spec_map[round(P, 2)]["amp"] for P in eq_keep]
    scale_eq = 0.35 / np.sqrt(sum(a*a for a in raw_amps) + 1e-12)
    for P in eq_keep:
        s = eq_spec_map[round(P, 2)]
        diffs = [abs(abs(row[0]) - P) / P for row in eq_lp52]
        j = int(np.argmin(diffs))
        P_lt = eq_lp52[j][0]
        if P_lt > 0:
            eq_lp52[j][1] = float(s["amp"] * scale_eq)
            eq_lp52[j][2] = float(s["phase"])
        else:
            eq_lp52[j][1] = -float(s["amp"] * scale_eq)
            eq_lp52[j][2] = -float(s["phase"])

    # Pure-Python LTE_MLR warm-seed scan on NINO34 training set ONLY (1882-2000) to select (Imp_Stride, Hold, k)!
    sys.path.insert(0, str(ROOT / "Dec2026/wismar_baltic_aperture"))
    import LTE_MLR as mlr
    dn = np.loadtxt(NINO34_DAT)
    ok_n = (dn[:, 0] >= 1882.0) & (dn[:, 0] <= 2026.0)
    tn, yn = dn[ok_n, 0], dn[ok_n, 1]
    tr_n = tn < 2000.0
    ho_n = tn >= 2000.0

    # Precompute the 8-line equatorial forcing series
    f8 = np.zeros_like(tn)
    for row in eq_lp52:
        if row[1] != 0.0:
            f8 += row[1] * np.sin(2.0 * np.pi * tn * 365.2422 / row[0] + row[2])

    best_tr = -1.0
    best_cfg = None
    for stride in [2, 3, 4, 5, 6]:   # boreal spring/early summer ENSO predictability barrier
        for hold in [0.02, 0.05, 0.10, 0.20]:
            D = np.zeros_like(tn)
            dp = 0.0
            for i in range(len(tn)):
                imp = 1.0 if (i % 12 == stride) else 0.0
                dp = (1.0 - hold) * dp + imp * f8[i]
                D[i] = dp
            sd = np.std(D) + 1e-12
            for k_rad in [0.5, 1.0, 2.0, 4.0]:
                k_val = k_rad / sd
                fit = mlr.fit_sinusoidal_regression(
                    D[tr_n], yn[tr_n], N_list=[1, 2, 3, 4], k=k_val,
                    intercept=True, add_linear_x=True, ridge=0.01
                )["predict"](D)
                r_tr = corr(yn[tr_n], fit[tr_n])
                if r_tr > best_tr:
                    best_tr = r_tr
                    best_cfg = (stride, hold, k_rad, k_val, corr(yn[ho_n], fit[ho_n]), fit.tolist(), D.tolist())

    st_b, ho_b, krad_b, kval_b, mlr_nino_ho, mlr_nino_mod, _ = best_cfg
    # Map stride (i%12 == st_b) to delB in lt.exe: peak of |sin(pi*(t - delB))| is at (delB + 0.5)%1
    t_hit = float(tn[st_b] % 1.0)
    delb_nino = (t_hit - 0.5) % 1.0
    ltep1_nino = kval_b / (2.0 * np.pi)
    print(f"  [Pure-Python 8-Line Equatorial MLR Warm Seed on NINO34] stride={st_b} (peak={t_hit:.3f}, delB={delb_nino:.4f}), hold={ho_b}, k*std={krad_b:.1f} rad -> TR={best_tr:+.3f} HO={mlr_nino_ho:+.3f}")

    # Now port that EXACT 8-line Equatorial MLR Warm Seed into lt.exe (DLOD_REF TRUE, NM=1 H=4, NM=1 H=6, NM=2 H=6)!
    r_nino_ws4 = run_nino34_lt("NINO_EQ8_WS_NM1_H4", "DEFAULT", lp52=eq_lp52,
                               ltep1=ltep1_nino, n_harm=4, ma=ho_b, asym=1.0,
                               delb=delb_nino, init_val=0.0, refine=True, dlod_ref=True, nm=1)
    r_nino_ws6 = run_nino34_lt("NINO_EQ8_WS_NM1_H6", "DEFAULT", lp52=eq_lp52,
                               ltep1=ltep1_nino, n_harm=6, ma=ho_b, asym=1.0,
                               delb=delb_nino, init_val=0.0, refine=True, dlod_ref=True, nm=1)
    r_nino_ws2 = run_nino34_lt("NINO_EQ8_WS_NM2_H6", "DEFAULT", lp52=eq_lp52,
                               ltep1=ltep1_nino, n_harm=6, ma=ho_b, asym=1.0,
                               delb=delb_nino, init_val=0.0, refine=True, dlod_ref=True, nm=2)

    print(f"  [lt.exe 8-Line Eq MLR Warm Seed NM=1 H=4 REFINE]    TR={r_nino_ws4['TR']:+.3f} HO={r_nino_ws4['HO']:+.3f}")
    print(f"  [lt.exe 8-Line Eq MLR Warm Seed NM=1 H=6 REFINE]    TR={r_nino_ws6['TR']:+.3f} HO={r_nino_ws6['HO']:+.3f}")
    print(f"  [lt.exe 8-Line Eq MLR Warm Seed NM=2 H=6 REFINE]    TR={r_nino_ws2['TR']:+.3f} HO={r_nino_ws2['HO']:+.3f}")

    # Save everything cleanly (strip bulky F arrays)
    def slim(r):
        return {k: v for k, v in r.items() if k != "F"}

    out = {
        "baltic_table_18": table_18,
        "baltic_parity_var": parity_var,
        "parsimony_z1": pars_z1,
        "parsimony_ref6": pars_ref,
        "parity_comparison": parity_comp,
        "nino34_benchmarks": {
            "meeus_r3": slim(r_m3_raw),
            "meeus_main": slim(r_mm_raw),
            "baltic_drac_negctrl": slim(r_nino_drac),
            "mlr_eq8_python": {
                "stride": st_b, "hold": ho_b, "k_rad": krad_b, "delB": delb_nino,
                "TR": best_tr, "HO": mlr_nino_ho, "t": tn.tolist(), "obs": yn.tolist(), "mod": mlr_nino_mod,
            },
            "lt_eq8_nm1_h4": slim(r_nino_ws4),
            "lt_eq8_nm1_h6": slim(r_nino_ws6),
            "lt_eq8_nm2_h6": slim(r_nino_ws2),
        },
    }
    out_path = OUT_DIR / "parsimony_and_nino_seed_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
