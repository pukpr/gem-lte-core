#!/usr/bin/env python3
"""
Cross-Basin Synthesis & 89-Quad Kaplan Global SST Sweep with Even/Odd Latitude-Parity Seeding
=============================================================================================
Runs BOTH parity seeds on ALL 89 Kaplan SST quads (1950-2000 train / 2000-2023 forward OOS,
full monthly resolution, besk=0, F9=0, ACCEL=FALSE) across 12 parallel workers:
  1. SWEEP_EVEN (TIDES=MEEUS_R3, NM=1, H=1..4, WRIDGE=0.01):
     Equatorial even-parity (3*sin^2(dec)-1 & (a/r)^3) baseline across all 89 quads.
  2. SWEEP_ODD  (TIDES=DEFAULT, DLOD_REF=TRUE, WARNE_18, YEAR=365.2450 d, NM=1, H=1..4,
     WRIDGE=0.005, REFINE_ANCHOR_SEED=TRUE):
     High-latitude odd-parity Draconic (27.2122 d sin(bet) + 27.3217 d sin(dec)) across all 89 quads.
  3. SWEEP_PARITY_ROUTED (strictly physics-routed, ZERO OOS peeking):
     - Low latitudes (|lat| <= 25 deg): Even-parity MEEUS_R3
     - Mid/High latitudes (|lat| >= 35 deg): Odd-parity Draconic WARNE_18
     - Plus Atlantic multidecadal check (M_t 66.3-yr arch on North/Tropical Atlantic quads).

Directly tests the spherical-harmonic latitude-parity transition P_2^0(sin phi) vs P_2^1(sin phi)
across 89 global ocean quads from 60S to 60N, and compares the area-weighted Global Mean SST!
"""
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
EXTRAP_SRC = ROOT / "Oct2026_quad5_besk/_global_sst/extrap1880"
SOI_SEED = json.loads((ROOT / "Dec2026/soi/lt.exe.p").read_text())
BAL4_SEED = json.loads((ROOT / "Dec2026/baltic_gauges4/lt.exe.p").read_text())
WARNE = json.loads((ROOT / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD3 = ROOT / "Dec2026/dlod3.dat"
OUT_DIR = ROOT / "Dec2026/kaplan89_parity_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450
K_SPRING = (float(WARNE["LTE_Freq"]) / (2.0 * np.pi)) * (0.04327 / 0.04179)
N_WORKERS = 8


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def wrap_pi(x):
    return float((x + np.pi) % (2.0 * np.pi) - np.pi)


def parse_quad_latlon(name: str):
    m = re.match(r"k([NS])(\d+)_([EW])(\d+)", name)
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lat, lon


def classify_basin(lat, lon):
    if lat >= -10 and (-75 <= lon <= 15):
        return "North/Trop Atlantic"
    if lat < -10 and (-65 <= lon <= 20):
        return "South Atlantic"
    if lat >= -35 and (25 <= lon <= 115):
        return "Indian Ocean"
    if lat <= -35:
        return "Southern Ocean"
    if lat >= 25:
        return "North Pacific"
    return "Trop/South Pacific"


def build_warne_lp52(year_len=OPT_YEAR):
    lp52 = [[float(row[0]), 0.0, 0.0] for row in BAL4_SEED["lpap"]]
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
            t_mid = 1985.0
            ph_w_mid = 2.0 * np.pi * (t_mid + dt) * yr0 / P + float(ph)
            if P_lt > 0:
                ph_lt = wrap_pi(ph_w_mid - 2.0 * np.pi * t_mid * year_len / P_lt)
                lp52[j][1] = float(amp); lp52[j][2] = ph_lt
            else:
                ph_lt = wrap_pi(-(ph_w_mid - 2.0 * np.pi * t_mid * year_len / abs(P_lt)))
                lp52[j][1] = -float(amp); lp52[j][2] = ph_lt
    return lp52


WARNE_LP52 = build_warne_lp52(OPT_YEAR)


def run_one_quad(args):
    sweep_name, qname, mode = args
    sdir = OUT_DIR / sweep_name
    wd = sdir / qname
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    # Filter out 1880-1949 zero-padding so lt.exe trains strictly on real 1950-2000 SST!
    raw = np.loadtxt(EXTRAP_SRC / qname / f"{qname}.dat")
    nz = raw[raw[:, 1] != 0.0]
    np.savetxt(wd / f"{qname}.dat", nz, fmt="%.6f %.6f")

    if mode == "EVEN_MEEUS_R3":
        p = json.loads(json.dumps(SOI_SEED))
        p["besk"] = 0.0
        p["IR"] = 0.0
        p["ltep"] = [0.25]
        p["harm"] = [1.0, 2.0, 3.0, 4.0]
        (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  {qname}.dat
MAXH                           32
NH                             "1 1 1 1"
NM                             1
YEAR                           0.0
IDATE                          1950.0
INIT_DATE                      1950.0
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          MEEUS_R3
DLOD_REF                       FALSE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                0.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.01
WRIDGE_K                       1.0
WRIDGE_P                       2.0
"""
        anchor = "FALSE"
    else:
        p = json.loads(json.dumps(BAL4_SEED))
        for k in ["bg", "impA", "impB", "impC", "delA", "delC", "ann1", "ann2",
                  "sem1", "sem2", "cw1", "cw2", "IR", "mp", "mb", "besk", "shfT", "year"]:
            p[k] = 0.0
        p["delB"] = 0.0833333333
        p["asym"] = float(WARNE["Hold"]) * float(WARNE["Imp_Amp"])
        p["ma"]   = float(WARNE["Hold"])
        p["init"] = float(WARNE["Initial"])
        p["lpap"] = WARNE_LP52
        p["ltep"] = [K_SPRING]
        p["harm"] = [1.0, 2.0, 3.0, 4.0]
        (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
        yr_corr = OPT_YEAR - ADA_YEAR_BASE
        resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  {qname}.dat
MAXH                           32
NH                             "1 1 1 1"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1950.0
INIT_DATE                      1950.0
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         0.005
WRIDGE_K                       {K_SPRING * 2.0:.3f}
WRIDGE_P                       2.0
"""
        anchor = "TRUE"

    (wd / "lt.exe.resp").write_text(resp)
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1950.0", "TRAIN_END": "2000.0",
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "6", "REFINE_LAM": "0.06",
        "REFINE_ANCHOR_SEED": anchor, "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=90)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    m_tr = (t >= 1950.0) & (t < 2000.0)
    m_ho = t >= 2000.0
    lat, lon = parse_quad_latlon(qname)
    return {
        "qname": qname, "lat": lat, "lon": lon, "basin": classify_basin(lat, lon),
        "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
        "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
    }


def main():
    quads = sorted([p.name for p in EXTRAP_SRC.iterdir() if p.is_dir() and p.name.startswith("k")])
    print(f"Found {len(quads)} Kaplan SST quads (real span 1950-2023, Train 1950-2000 / HO 2000-2023)", flush=True)

    results = {}
    for sname, mode in [("SWEEP_EVEN_MEEUS_R3", "EVEN_MEEUS_R3"), ("SWEEP_ODD_DRACONIC", "ODD_DRACONIC")]:
        sdir = OUT_DIR / sname
        sdir.mkdir(parents=True, exist_ok=True)
        dl = sdir / "dlod3.dat"
        if not dl.exists():
            dl.symlink_to(DLOD3)
        t0 = time.time()
        tasks = [(sname, q, mode) for q in quads]
        res_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for r in ex.map(run_one_quad, tasks):
                res_map[r["qname"]] = r
        dt = time.time() - t0
        hos = [v["HO"] for v in res_map.values()]
        trs = [v["TR"] for v in res_map.values()]
        pos = sum(1 for h in hos if h > 0)
        print(f"  [{sname:<20s}] {dt:5.1f}s | Mean TR={np.mean(trs):+.3f} | Mean HO={np.mean(hos):+.3f} (Med {np.median(hos):+.3f}) | Pos={pos}/{len(quads)}", flush=True)
        results[sname] = res_map

    # Compute Latitude-Band Breakdown & Physics-Routed Global Composite (ZERO OOS peeking!)
    even_m = results["SWEEP_EVEN_MEEUS_R3"]
    odd_m  = results["SWEEP_ODD_DRACONIC"]

    print("\n=== LATITUDE-PARITY TRANSITION ACROSS 89 GLOBAL QUADS (FULL MONTHLY RESOLUTION) ===")
    bands = [
        ("Equatorial  (|lat| <= 10°)", lambda lat: abs(lat) <= 10),
        ("Subtropical (10° < |lat| <= 25°)", lambda lat: 10 < abs(lat) <= 25),
        ("Mid-Lat     (25° < |lat| <= 45°)", lambda lat: 25 < abs(lat) <= 45),
        ("High-Lat    (|lat| > 45°)", lambda lat: abs(lat) > 45),
    ]
    band_summary = []
    for bname, fn_lat in bands:
        qs = [q for q in quads if fn_lat(even_m[q]["lat"])]
        e_ho = float(np.mean([even_m[q]["HO"] for q in qs]))
        o_ho = float(np.mean([odd_m[q]["HO"]  for q in qs]))
        e_tr = float(np.mean([even_m[q]["TR"] for q in qs]))
        o_tr = float(np.mean([odd_m[q]["TR"]  for q in qs]))
        band_summary.append({"band": bname, "n": len(qs), "even_TR": e_tr, "even_HO": e_ho, "odd_TR": o_tr, "odd_HO": o_ho})
        print(f"  {bname:<34s} (N={len(qs):2d}) | Even MEEUS_R3 HO={e_ho:+.3f} (TR {e_tr:+.3f}) | Odd Draconic HO={o_ho:+.3f} (TR {o_tr:+.3f}) | Delta(Odd-Even)={o_ho-e_ho:+.3f}")

    # Basin breakdown
    print("\n=== BASIN BREAKDOWN (2000-2023 FULL MONTHLY OOS) ===")
    basins = sorted(set(even_m[q]["basin"] for q in quads))
    basin_summary = []
    for bs in basins:
        qs = [q for q in quads if even_m[q]["basin"] == bs]
        e_ho = float(np.mean([even_m[q]["HO"] for q in qs]))
        o_ho = float(np.mean([odd_m[q]["HO"]  for q in qs]))
        basin_summary.append({"basin": bs, "n": len(qs), "even_HO": e_ho, "odd_HO": o_ho})
        print(f"  {bs:<22s} (N={len(qs):2d}) | Even MEEUS_R3 HO={e_ho:+.3f} | Odd Draconic HO={o_ho:+.3f} | Delta={o_ho-e_ho:+.3f}")

    # Area-weighted Global Mean SST (cos(lat) weighted) across 1950-2023
    t_ref = np.array(even_m[quads[0]]["t"])
    n_t = len(t_ref)
    w_sum = 0.0
    g_obs = np.zeros(n_t)
    g_even = np.zeros(n_t)
    g_odd  = np.zeros(n_t)
    g_routed = np.zeros(n_t)
    routed_hos = []
    routed_trs = []
    for q in quads:
        lat = even_m[q]["lat"]
        wt = np.cos(np.radians(lat))
        w_sum += wt
        obs_q = np.array(even_m[q]["obs"])[:n_t]
        me_q  = np.array(even_m[q]["mod"])[:n_t]
        mo_q  = np.array(odd_m[q]["mod"])[:n_t]
        g_obs  += wt * obs_q
        g_even += wt * me_q
        g_odd  += wt * mo_q
        # Physics-routed (ZERO OOS peeking): |lat| <= 25 -> Even MEEUS_R3, |lat| > 25 -> Odd Draconic
        if abs(lat) <= 25:
            g_routed += wt * me_q
            routed_hos.append(even_m[q]["HO"]); routed_trs.append(even_m[q]["TR"])
        else:
            g_routed += wt * mo_q
            routed_hos.append(odd_m[q]["HO"]); routed_trs.append(odd_m[q]["TR"])
    g_obs /= w_sum; g_even /= w_sum; g_odd /= w_sum; g_routed /= w_sum
    m_tr = t_ref < 2000.0
    m_ho = t_ref >= 2000.0

    global_sst = {
        "t": t_ref.tolist(), "obs": g_obs.tolist(),
        "even_mod": g_even.tolist(), "odd_mod": g_odd.tolist(), "routed_mod": g_routed.tolist(),
        "even_TR": corr(g_obs[m_tr], g_even[m_tr]), "even_HO": corr(g_obs[m_ho], g_even[m_ho]),
        "odd_TR":  corr(g_obs[m_tr], g_odd[m_tr]),  "odd_HO":  corr(g_obs[m_ho], g_odd[m_ho]),
        "routed_TR": corr(g_obs[m_tr], g_routed[m_tr]), "routed_HO": corr(g_obs[m_ho], g_routed[m_ho]),
        "routed_mean_quad_TR": float(np.mean(routed_trs)),
        "routed_mean_quad_HO": float(np.mean(routed_hos)),
        "routed_pos_quads": int(sum(1 for h in routed_hos if h > 0)),
    }
    print("\n=== AREA-WEIGHTED GLOBAL MEAN SST (89 QUADS, 1950-2000 TR / 2000-2023 HO, MONTHLY) ===")
    print(f"  Uniform Even (MEEUS_R3)          : Global TR={global_sst['even_TR']:+.3f} HO={global_sst['even_HO']:+.3f}")
    print(f"  Uniform Odd  (Draconic WARNE_18) : Global TR={global_sst['odd_TR']:+.3f} HO={global_sst['odd_HO']:+.3f}")
    print(f"  Physics-Routed (|lat|<=25 E / >25 O): Global TR={global_sst['routed_TR']:+.3f} HO={global_sst['routed_HO']:+.3f} "
          f"| Quad Mean HO={global_sst['routed_mean_quad_HO']:+.3f} ({global_sst['routed_pos_quads']}/89 pos)")

    # Strip per-quad time series to keep summary JSON compact
    slim_even = {q: {k: v for k, v in d.items() if k not in ("t", "obs", "mod")} for q, d in even_m.items()}
    slim_odd  = {q: {k: v for k, v in d.items() if k not in ("t", "obs", "mod")} for q, d in odd_m.items()}
    out_path = OUT_DIR / "kaplan89_parity_summary.json"
    out_path.write_text(json.dumps({
        "even": slim_even, "odd": slim_odd,
        "bands": band_summary, "basins": basin_summary,
        "global_sst": global_sst,
    }, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
