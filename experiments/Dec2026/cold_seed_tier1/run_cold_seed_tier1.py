#!/usr/bin/env python3
"""100% Cold-Seeded, Zero-Climate-Leakage Replication of Tier 1 Rolling 10-Year TVT Winners
(`NAO6`, `PAC5+IODE`, `BAL4`) Across All 14 Decades (1880-2020, 100% Deterministic, Zero MCMC).

Every single family and every single decade starts from the EXACT SAME universal solid-Earth
dLOD-only ephemeris seed (`cold_dlod_z52.p`, verified dLOD CC = +0.9913, ZERO climate data
ever seen by the seed) + the universal seasonal-impulse gate (`bg=0.33, impA=-3.25, impB=-2.30,
asym=6.26`) + `REFINE_ANCHOR_SEED=TRUE` (keeping dLOD anchored at +0.96–0.99). All climate
scalars (`delA/B, IR, ann1/2, sem1/2, cw1/2, offs, year, ...`) and all 10 multi-year nodal/perigee
terms are wiped neutral.

For every family x decade (excluding contiguous 20-yr [10y Sealed Test + 10y Val] block),
scans the same climate-blind 3-sheet Modest (W5, NM=2, MAXH=30) grid:
  - L1_005: ltep = [0.05, -0.01]
  - L2_020: ltep = [0.20, -0.05]
  - L3_030: ltep = [0.30, +0.25]
and evaluates:
  1. Each fixed cold sheet (zero selection)
  2. Validation-selected TVT (strictly by 10-yr Val CC, zero peeking at Sealed Test)
  3. 3-sheet equal-weight ensemble (phase-interference cancellation, zero selection)
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/cold_seed_tier1"
DATA_DIR = ROOT / "Dec2026/data"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
NAO_FAM = ROOT / "Oct2026_generator/legs/nao_family/data"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"

COLD_SEED = json.loads((OUT_DIR / "cold_dlod_z52.p").read_text())
COLD_SEED.update({"bg": 0.33, "impA": -3.25, "impB": -2.30, "asym": 6.26})

OUT_DIR.mkdir(parents=True, exist_ok=True)
if not (OUT_DIR / "dlod3.dat").exists():
    (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

FAMILIES = {
    "NAO6": [
        ("NAO",     "nao.dat",              (DATA_DIR / "nao.dat").resolve()),
        ("NAO_GIB", "nao_gib.dat",          NAO_FAM / "nao_gib.dat"),
        ("AZ_REYK", "azores_reykjavik.dat", NAO_FAM / "azores_reykjavik.dat"),
        ("AZORES",  "azores.dat",           NAO_FAM / "azores.dat"),
        ("GIB",     "gibraltar.dat",        NAO_FAM / "gibraltar.dat"),
        ("REYK",    "reykjavik.dat",        NAO_FAM / "reykjavik.dat"),
    ],
    "PAC5_IODE": [
        ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
        ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
        ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
        ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
        ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
        ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
    ],
    "BAL4": [
        ("BALTIC",     "baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
        ("STOCKHOLM",  "stockholm.dat",     BAL4_DIR / "stockholm.dat"),
        ("HELSINKI",   "helsinki.dat",      BAL4_DIR / "helsinki.dat"),
        ("WARNEMUNDE", "warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
    ],
}

SHEETS = [
    ("L1_005", [0.05, -0.01]),
    ("L2_020", [0.20, -0.05]),
    ("L3_030", [0.30,  0.25]),
]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def make_resp(nlegs):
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


def is_done(d):
    csv_p = d / "lte_results.1.csv"
    w_p = d / "lt.exe.windings.1.json"
    return csv_p.exists() and w_p.exists() and csv_p.stat().st_size > 50000


def setup_nleg(d, leg_specs, p_root, p_legs):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(len(leg_specs)))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((_, fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


def run_one(d, excl_s, excl_e):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "TRUE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def score_run(d, fam_name, te_s, te_e, va_s, va_e, ex_s, ex_e):
    nlegs = len(FAMILIES[fam_name])
    legs_tr, legs_va, legs_te, legs_ex = [], [], [], []
    for i in range(1, nlegs + 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        ex = (t >= ex_s) & (t < ex_e)
        legs_tr.append(float(np.corrcoef(o[tr], m[tr])[0, 1]))
        legs_va.append(float(np.corrcoef(o[va], m[va])[0, 1]))
        legs_te.append(float(np.corrcoef(o[te], m[te])[0, 1]))
        legs_ex.append(float(np.corrcoef(o[ex], m[ex])[0, 1]))
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    dlod = float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])

    if fam_name == "PAC5_IODE":
        tr_v, va_v, te_v, ex_v = np.mean(legs_tr), np.mean(legs_va), np.mean(legs_te), np.mean(legs_ex)
    else:
        tr_v, va_v, te_v, ex_v = legs_tr[0], legs_va[0], legs_te[0], legs_ex[0]

    return {
        "tr": round(float(tr_v), 4), "va": round(float(va_v), 4),
        "te10": round(float(te_v), 4), "ex20": round(float(ex_v), 4),
        "leg1_te10": round(float(legs_te[0]), 4), "leg1_ex20": round(float(legs_ex[0]), 4),
        "dlod": round(dlod, 4),
        "per_leg_te10": [round(x, 4) for x in legs_te],
    }


def score_ensemble(dirs, fam_name, te_s, te_e, ex_s, ex_e):
    nlegs = len(FAMILIES[fam_name])
    legs_tr, legs_te, legs_ex = [], [], []
    for i in range(1, nlegs + 1):
        ms = []
        t_ref = o_ref = tr_ref = None
        for d in dirs:
            a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
            ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
            t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
            tr = (t < ex_s) | (t > ex_e)
            ms.append((m - m[tr].mean()) / (m[tr].std() + 1e-12))
            t_ref, o_ref, tr_ref = t, o, tr
        m_ens = np.mean(ms, axis=0)
        te = (t_ref >= te_s) & (t_ref < te_e)
        ex = (t_ref >= ex_s) & (t_ref < ex_e)
        legs_tr.append(float(np.corrcoef(o_ref[tr_ref], m_ens[tr_ref])[0, 1]))
        legs_te.append(float(np.corrcoef(o_ref[te], m_ens[te])[0, 1]))
        legs_ex.append(float(np.corrcoef(o_ref[ex], m_ens[ex])[0, 1]))
    if fam_name == "PAC5_IODE":
        return round(float(np.mean(legs_tr)), 4), round(float(np.mean(legs_te)), 4), round(float(np.mean(legs_ex)), 4)
    return round(float(legs_tr[0]), 4), round(float(legs_te[0]), 4), round(float(legs_ex[0]), 4)


def run_job(args):
    fam_name, dec, sname, ltep_pair = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    leg_specs = FAMILIES[fam_name]
    d = OUT_DIR / f"cold_{fam_name}_{te_s}_{sname}"
    if not is_done(d):
        p_m = json.loads(json.dumps(COLD_SEED))
        p_m["ltep"] = list(ltep_pair)
        setup_nleg(d, leg_specs, p_m, [p_m] * len(leg_specs))
        run_one(d, ex_s, ex_e)
    return fam_name, te_s, sname, score_run(d, fam_name, te_s, te_e, va_s, va_e, ex_s, ex_e)


if __name__ == "__main__":
    t0 = time.time()
    jobs = [
        (fam, dec, sn, lp)
        for fam in ("NAO6", "PAC5_IODE", "BAL4")
        for dec in DECADES
        for sn, lp in SHEETS
    ]
    print(f"=== 100% COLD-SEED TIER 1 REPLICATION: 3 Families x 14 Decades x 3 Cold Sheets = {len(jobs)} runs (14 workers) ===", flush=True)
    res_map = {fam: {d[0]: {} for d in DECADES} for fam in FAMILIES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for fam, yr, sn, sc in ex.map(run_job, jobs):
            res_map[fam][yr][sn] = sc
    print(f"\nAll {len(jobs)} runs finished in {time.time() - t0:.1f}s\n", flush=True)

    summary = {}
    for fam in ("NAO6", "PAC5_IODE", "BAL4"):
        fam_rows = []
        for dec in DECADES:
            te_s, te_e, va_s, va_e, ex_s, ex_e = dec
            sheets = res_map[fam][te_s]
            best_sn = max([s[0] for s in SHEETS], key=lambda sn: sheets[sn]["va"])
            ens_dirs = [OUT_DIR / f"cold_{fam}_{te_s}_{sn}" for sn, _ in SHEETS]
            etr, ete, eex = score_ensemble(ens_dirs, fam, te_s, te_e, ex_s, ex_e)
            fam_rows.append({
                "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e,
                "sheets": sheets, "tvt_sheet": best_sn, "tvt": sheets[best_sn],
                "ens_tr": etr, "ens_te10": ete, "ens_ex20": eex,
            })
        summary[fam] = fam_rows

        print(f"=== {fam} (100% COLD-SEEDED, 14 DECADES, dLOD={np.mean([r['tvt']['dlod'] for r in fam_rows]):+.4f}) ===")
        for label, fn in (
            [(f"Fixed {sn}", lambda r, s=sn: (r["sheets"][s]["tr"], r["sheets"][s]["te10"], r["sheets"][s]["ex20"])) for sn, _ in SHEETS]
            + [("TVT Val-Selected", lambda r: (r["tvt"]["tr"], r["tvt"]["te10"], r["tvt"]["ex20"])),
               ("3-Sheet Ensemble", lambda r: (r["ens_tr"], r["ens_te10"], r["ens_ex20"]))]
        ):
            vals = [fn(r) for r in fam_rows]
            print(f"  {label:<18} | TR={np.mean([v[0] for v in vals]):+.4f} | "
                  f"TE10={np.mean([v[1] for v in vals]):+.4f} ({sum(v[1]>0 for v in vals):2d}/14) | "
                  f"EX20={np.mean([v[2] for v in vals]):+.4f} ({sum(v[2]>0 for v in vals):2d}/14)")
        print()

    out_json = OUT_DIR / "cold_seed_tier1.json"
    out_json.write_text(json.dumps({"wall_time_s": round(time.time() - t0, 1), "summary": summary}, indent=2) + "\n")
    print(f"Saved: {out_json}", flush=True)
