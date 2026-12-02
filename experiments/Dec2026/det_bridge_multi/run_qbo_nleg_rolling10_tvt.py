#!/usr/bin/env python3
"""100% Cold-Seeded, 100% Deterministic (Zero-MCMC) Rolling 10-Year Sealed-Test TVT Audit
for QBO Monthly N-Leg across Stratospheric Pressure Levels (70 -> 15 hPa) + High-Res 5-Day ERA5:
  - QBO1 (N=1): KIT30 (30 hPa monthly) alone
  - QBO6 (N=6): KIT70, KIT50, KIT40, KIT30, KIT20, KIT15 (6 monthly pressure levels, 1953-2026)
  - QBO9 (N=9): QBO6 + ERA30, ERA50, ERA70 (3 high-res 5-day ERA5 levels, 73 samples/yr, 1979-2026)

7 non-overlapping 10-year Sealed Test windows covering 1955-2025:
  [1955-1965], [1965-1975], [1975-1985], [1985-1995], [1995-2005], [2005-2015], [2015-2025].
Each window excludes a 15-year contiguous block (10y Sealed Test + adjacent 5y Validation).
Every run starts from the EXACT SAME unbiased cold draconic seed (27.212221 d = 3.0, 13.606110 d = 0.2,
all other lpap = 0), so ALL 7 windows are 100% leak-free!
TVT selects the winning winding/dispersion config strictly by Validation CC (zero peeking at Sealed Test!).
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
DATA_DIR = ROOT / "Dec2026/data"
SRC_QBO9 = ROOT / "Oct2026_generator/legs/qbo9_kit_era_ex2015_2021"
OUT_DIR  = ROOT / "Dec2026/det_bridge_multi/qbo_nleg_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

base_p = json.loads((SRC_QBO9 / "result.p").read_text())

KIT_LEGS = [
    ("KIT70", "kit_qbo_u70.dat", 12.0),
    ("KIT50", "kit_qbo_u50.dat", 12.0),
    ("KIT40", "kit_qbo_u40.dat", 12.0),
    ("KIT30", "kit_qbo_u30.dat", 12.0),
    ("KIT20", "kit_qbo_u20.dat", 12.0),
    ("KIT15", "kit_qbo_u15.dat", 12.0),
]
ERA_LEGS = [
    ("ERA30", "era_qbo_u30_point0E_5day.dat", 73.0),
    ("ERA50", "era_qbo_u50_point0E_5day.dat", 73.0),
    ("ERA70", "era_qbo_u70_point0E_5day.dat", 73.0),
]

FAMILIES = {
    "QBO1": [("KIT30", "kit_qbo_u30.dat", 12.0)],
    "QBO6": KIT_LEGS,
    "QBO9": KIT_LEGS + ERA_LEGS,
}

# 4 deterministic winding/dispersion candidates for TVT Validation selection
CANDIDATES = [
    ("M1_imp",  -0.80, [2],            -0.82, -0.42, +1.00),
    ("M3_neut", -0.11, [16, 23],       -0.50, -0.40, +0.50),
    ("M3_imp",  -0.11, [16, 23],       -0.82, -0.42, +1.00),
    ("M4_imp",  -0.11, [2, 9, 16, 23], -0.82, -0.42, +1.00),
]

# 7 non-overlapping 10-year Sealed Test windows (1955-2025) + adjacent 5-year Validation
WINDOWS = [
    (1955, 1965, 1965, 1970, 1955, 1970),
    (1965, 1975, 1975, 1980, 1965, 1980),
    (1975, 1985, 1985, 1990, 1975, 1990),
    (1985, 1995, 1995, 2000, 1985, 2000),
    (1995, 2005, 2005, 2010, 1995, 2010),
    (2005, 2015, 2015, 2020, 2005, 2020),
    (2015, 2025, 2010, 2015, 2010, 2025),
]


def corr(a, b):
    if len(a) < 6 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def make_cold_draconic_p(ltep_v, hlist, delA, delB, asym):
    p = json.loads(json.dumps(base_p))
    for k in ["offs", "impC", "ann1", "ann2", "sem1", "sem2", "year", "ma", "mp", "shfT", "init", "ztilt", "ssaA", "ssaP", "mb"]:
        p[k] = 0.0
    p["bg"] = 0.1
    p["impA"] = 0.25
    p["impB"] = 0.25
    p["delA"] = delA
    p["delB"] = delB
    p["asym"] = asym
    p["IR"] = 0.75
    p["rho"] = 1.0
    p["ztau"] = 1.0
    p["zdist"] = 1.0
    for row in p["lpap"]:
        per = row[0]
        if abs(per - 27.212220815) < 1e-4:
            row[1] = 3.0; row[2] = 0.0
        elif abs(per - 13.6061104075) < 1e-4:
            row[1] = 0.2; row[2] = 0.0
        else:
            row[1] = 0.0; row[2] = 0.0
    p["ltep"] = [ltep_v]
    p["harm"] = [float(h) for h in hlist]
    return p


def run_job(job):
    fam_name, win, cand = job
    te_s, te_e, va_s, va_e, ex_s, ex_e = win
    cname, ltep_v, hlist, da, db, asy = cand
    leg_specs = FAMILIES[fam_name]
    nlegs = len(leg_specs)
    slug = f"{fam_name}_{te_s}_{cname}"
    d = OUT_DIR / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    for idx, (_, fname, spy) in enumerate(leg_specs, 1):
        shutil.copy2((DATA_DIR / fname).resolve(), d / fname)
        if nlegs > 1:
            (d / f"lt.exe.resp.{idx}").write_text(
                f"CLIMATE_INDEX                  {fname}\n"
                f"SAMPLING                       {spy}\n"
            )

    nh_str = " ".join(["1"] * len(hlist))
    leg_line = (
        f"LEGS                           1\nCLIMATE_INDEX                  {leg_specs[0][1]}\nSAMPLING                       {leg_specs[0][2]}\n"
        if nlegs == 1 else
        f"LEGS                           {nlegs}\n"
    )
    (d / "lt.exe.resp").write_text(
        f"FSTART                         0.01\n"
        f"FLIP                           0.01\n"
        f"FILTER                         0.0\n"
        f"SPREAD_MIN                     0.000001\n"
        f"SPREAD_MAX                     0.25\n"
        f"MAXH                           24\n"
        f'NH                             "{nh_str}"\n'
        f"NM                             1\n"
        f"YEAR                           0.00405305\n"
        f"-LOCKF                         TRUE\n"
        f"UNCOMPENSATED                  TRUE\n"
        f"{leg_line}"
        f"SELECT_TOP                     3\n"
        f"IMPULSE_EXACT                  TRUE\n"
        f"INIT_DATE                      1953.0\n"
        f"IDATE                          1953.0\n"
        f"STRICT_IDATE                   TRUE\n"
    )
    (d / "lt.exe.p").write_text(json.dumps(make_cold_draconic_p(ltep_v, hlist, da, db, asy), indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "TRUE", "EXCLUDE": "true",
        "TRAIN_START": str(ex_s), "TRAIN_END": str(ex_e),
        "F9": "1", "LOCKA": "FALSE", "LOCKT": "FALSE",
        "METRIC": "CC", "TREND": "true", "ACCEL": "FALSE",
        "TIDE_LEGACY": "FALSE", "NUMBER_OF_PROCESSORS": "2",
        "TIMEOUT": "0", "TEST_ONLY": "FALSE",
        "REFINE": "TRUE", "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "TRUE", "REFINE_LAM": "0.50",
        "REFINE_ITERS": "80", "REFINE_STAGE1": "0",
    })
    t0 = time.time()
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dt = time.time() - t0

    legs_out = {}
    for idx, (nm, _, _) in enumerate(leg_specs, 1):
        csv_p = d / ("lte_results.csv" if nlegs == 1 else f"lte_results.{idx}.csv")
        arr = np.loadtxt(csv_p, delimiter=",")
        t, m, y = arr[:, 0], arr[:, 1], arr[:, 2]
        ok = (y != 0.0) & (t >= 1953.0) & (t <= 2026.5)
        tr = ok & ((t < ex_s) | (t > ex_e))
        va = ok & (t >= va_s) & (t < va_e)
        te = ok & (t >= te_s) & (t < te_e)
        r_tr = corr(m[tr], y[tr])
        r_va = corr(m[va], y[va])
        r_te = corr(m[te], y[te])
        rmse_sd = float(np.sqrt(np.mean((m[te] - y[te]) ** 2)) / np.std(y[ok])) if np.sum(te) > 4 else float("nan")
        legs_out[nm] = {
            "tr": round(r_tr, 4) if np.isfinite(r_tr) else None,
            "val": round(r_va, 4) if np.isfinite(r_va) else None,
            "test": round(r_te, 4) if np.isfinite(r_te) else None,
            "rmse_sd": round(rmse_sd, 3) if np.isfinite(rmse_sd) else None,
        }

    kit_names = [nm for nm, _, _ in leg_specs if nm.startswith("KIT")]
    kit_tr = float(np.nanmean([legs_out[k]["tr"] for k in kit_names if legs_out[k]["tr"] is not None]))
    kit_va = float(np.nanmean([legs_out[k]["val"] for k in kit_names if legs_out[k]["val"] is not None]))
    kit_te = float(np.nanmean([legs_out[k]["test"] for k in kit_names if legs_out[k]["test"] is not None]))
    k30_te = legs_out["KIT30"]["test"]
    return {
        "slug": slug, "family": fam_name, "window": f"{te_s}-{te_e}",
        "te_s": te_s, "te_e": te_e, "va_s": va_s, "va_e": va_e,
        "cand": cname, "time_s": round(dt, 1),
        "kit_tr": round(kit_tr, 4), "kit_val": round(kit_va, 4), "kit_test": round(kit_te, 4),
        "kit30_test": k30_te, "legs": legs_out,
    }


t_all = time.time()
jobs = [(f, w, c) for f in ("QBO1", "QBO6", "QBO9") for w in WINDOWS for c in CANDIDATES]
print(f"=== OVERNIGHT QBO N-LEG ROLLING 10-YR TVT AUDIT ({len(jobs)} deterministic cold-seed jobs, 4x2=8 cores) ===", flush=True)

raw_results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(run_job, jobs):
        raw_results.append(r)
        print(f"  {r['slug']:<22} ({r['time_s']:5.1f}s) | KIT TR={r['kit_tr']:+.4f} VAL={r['kit_val']:+.4f} TEST={r['kit_test']:+.4f} | KIT30 Test={r['kit30_test']:+.4f}", flush=True)

# Aggregate TVT winners (selected STRICTLY by KIT Validation CC, zero peeking at Sealed Test!)
summary = {}
for fam in ("QBO1", "QBO6", "QBO9"):
    win_rows = []
    for w in WINDOWS:
        te_s = w[0]
        cands = [r for r in raw_results if r["family"] == fam and r["te_s"] == te_s]
        best_v = max(cands, key=lambda x: x["kit_val"])
        m3_imp = next(x for x in cands if x["cand"] == "M3_imp")
        win_rows.append({"window": best_v["window"], "te_s": te_s, "te_e": w[1],
                         "tvt": best_v, "m3_imp": m3_imp, "all_cands": cands})
    summary[fam] = win_rows

print("\n=== FINAL 7-WINDOW (1955-2025) SUMMARY: QBO1 vs QBO6 (Monthly) vs QBO9 (+5-day ERA5) ===")
for fam in ("QBO1", "QBO6", "QBO9"):
    rows = summary[fam]
    tvt_tr = np.mean([r["tvt"]["kit_tr"] for r in rows])
    tvt_te = np.mean([r["tvt"]["kit_test"] for r in rows])
    tvt_30 = np.mean([r["tvt"]["kit30_test"] for r in rows])
    m3_te  = np.mean([r["m3_imp"]["kit_test"] for r in rows])
    m3_30  = np.mean([r["m3_imp"]["kit30_test"] for r in rows])
    pos    = sum(r["tvt"]["kit_test"] > 0 for r in rows)
    print(f"  {fam:<5}: TVT Mean TR={tvt_tr:+.4f} | KIT Mean Test={tvt_te:+.4f} ({pos}/7 >0) | KIT30 Test={tvt_30:+.4f} || Fixed M3_imp: KIT={m3_te:+.4f}, KIT30={m3_30:+.4f}")

    # Also print post-1985 (4 windows where ERA5 fully overlaps training & test!)
    p85 = [r for r in rows if r["te_s"] >= 1985]
    print(f"         1985-2025 (4 ERA-era windows): TVT KIT Test={np.mean([r['tvt']['kit_test'] for r in p85]):+.4f} | KIT30={np.mean([r['tvt']['kit30_test'] for r in p85]):+.4f} | M3_imp KIT={np.mean([r['m3_imp']['kit_test'] for r in p85]):+.4f}")

out_json = OUT_DIR / "qbo_nleg_rolling10_tvt.json"
out_json.write_text(json.dumps({
    "wall_time_s": round(time.time() - t_all, 1),
    "summary": summary,
}, indent=2) + "\n")
print(f"\nTotal wall time: {time.time() - t_all:.1f}s | Saved: {out_json}", flush=True)
