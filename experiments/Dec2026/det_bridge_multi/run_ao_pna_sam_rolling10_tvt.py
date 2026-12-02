#!/usr/bin/env python3
"""Rolling 10-Year Sealed-Test TVT Audit for Shorter-Interval Extratropical / Annular Modes (1960-2020, 6 Decades):
Tests each mode ALONE (1-Leg) vs. PARTNERED (2-Leg) with a long-record (1880-2024) related index:
  1. AO  (1950-2026): AO alone (1-Leg) vs. AO + NAO   (2-Leg, Atlantic Z52 seed)
  2. PNA (1950-2026): PNA alone (1-Leg) vs. PNA + PDO (2-Leg, Pacific Z52 seed)
  3. SAM (1957-2026): SAM alone (1-Leg) vs. SAM + NINO4 (2-Leg, Pacific Z52 seed)

6 non-overlapping 10-year Sealed Test windows covering 1960-2020:
  [1960-1970], [1970-1980], [1980-1990], [1990-2000], [2000-2010], [2010-2020].
Each window excludes a 15-year contiguous block (10y Sealed Test + adjacent 5y Validation).
100% deterministic (zero MCMC): Modest (W5/NM2) + 6-sheet 1D ltep3 TVT scan (W10/NM3) + Val early-stopped polish.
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
OUT_DIR  = ROOT / "Dec2026/det_bridge_multi/ao_pna_sam_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
SEED_ATL = ROOT / "Dec2026/baltic_070_poly_mathieu/lt.exe.p"
SEED_PAC = ROOT / "Dec2026/ip3_z52_poly/lt.exe.p"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

MODES = {
    "AO": {
        "target": ("AO", "ao.dat", (DATA_DIR / "ao.dat").resolve()),
        "partner": ("NAO", "nao.dat", (DATA_DIR / "nao.dat").resolve()),
        "seed": SEED_ATL,
        "idate_1leg": 1950.0,
    },
    "PNA": {
        "target": ("PNA", "pna.dat", (ROOT / "Feb2026/pna/pna.dat").resolve()),
        "partner": ("PDO", "pdo.dat", (DATA_DIR / "pdo.dat").resolve()),
        "seed": SEED_PAC,
        "idate_1leg": 1950.0,
    },
    "SAM": {
        "target": ("SAM", "sam.dat", (ROOT / "Feb2026/sam/sam.dat").resolve()),
        "partner": ("NINO4", "nino4.dat", (DATA_DIR / "nino4.dat").resolve()),
        "seed": SEED_PAC,
        "idate_1leg": 1957.0,
    },
}

# 6 non-overlapping 10-year Sealed Test windows (1960-2020) + adjacent 5-year Validation
WINDOWS = [
    (1960, 1970, 1970, 1975, 1960, 1975),
    (1970, 1980, 1980, 1985, 1970, 1985),
    (1980, 1990, 1990, 1995, 1980, 1995),
    (1990, 2000, 2000, 2005, 1990, 2005),
    (2000, 2010, 2010, 2015, 2000, 2015),
    (2010, 2020, 2005, 2010, 2005, 2020),
]


def make_resp(nlegs, idate, modest=True, single_fn=None):
    maxh = 30 if modest else 45
    nh = '"1 1 1 1 1"' if modest else '"1 1 1 1 1 1 1 1 1 1"'
    nm = 2 if modest else 3
    leg_block = (
        f"LEGS                           1\nLEG_WINDINGS                   FALSE\nCLIMATE_INDEX                  {single_fn}\n"
        if nlegs == 1 else
        f"LEGS                           {nlegs}\nLEG_WINDINGS                   TRUE\nLEG_P                          PARAMS\n"
    )
    return f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {maxh}
NH                             {nh}
NM                             {nm}
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          {idate:.1f}
INIT_DATE                      {idate:.1f}
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
{leg_block}TIDES                          POLY
POLY_TIER                      Z52
"""


def setup_dir(d, leg_specs, p_root, p_legs, idate, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    nlegs = len(leg_specs)
    (d / "lt.exe.resp").write_text(make_resp(nlegs, idate, modest=modest, single_fn=leg_specs[0][1] if nlegs == 1 else None))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((_, fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
        if nlegs > 1:
            (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
            (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


def run_one(d, excl_s, excl_e, rounds, iters):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def score_leg1(d, nlegs, t_start, te_s, te_e, va_s, va_e, ex_s, ex_e):
    csv_p = d / ("lte_results.csv" if nlegs == 1 else "lte_results.1.csv")
    a = np.loadtxt(csv_p, delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= t_start) & (a[:, 0] <= 2026.5)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < ex_s) | (t > ex_e)
    va = (t >= va_s) & (t < va_e)
    te = (t >= te_s) & (t < te_e)
    return (
        round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
        round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
    )


def upgrade_p(p_root_m, p_leg_m, l3):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(HI_HARM)
    return p


def run_mode_window(args):
    mode_name, nlegs, win = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = win
    mcfg = MODES[mode_name]
    leg_specs = [mcfg["target"]] if nlegs == 1 else [mcfg["target"], mcfg["partner"]]
    idate = mcfg["idate_1leg"] if nlegs == 1 else 1880.0
    t_start = mcfg["idate_1leg"]
    p_seed_base = json.loads(mcfg["seed"].read_text())
    tag = f"{mode_name}_{nlegs}leg_{te_s}"

    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"{tag}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_dir(dm, leg_specs, p_m, [p_m] * nlegs, idate, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6)
    m_tr, m_va, m_te = score_leg1(dm, nlegs, t_start, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 6-sheet deterministic TVT scan (W10, NM=3, MAXH=45)
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [p_r_fit] if nlegs == 1 else [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in (1, 2)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{tag}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_dir(ds, leg_specs, pr_h, pl_h, idate, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        s_tr, s_va, s_te = score_leg1(ds, nlegs, t_start, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({"ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te, "dir": ds})

    best_val = max(sheets, key=lambda x: x["val"])

    # 3. Stage 2 polish (r=2, iters=6) + Val early stopping
    dp = OUT_DIR / f"{tag}_polish"
    src = best_val["dir"]
    p_src_r = json.loads((src / "lt.exe.p").read_text())
    p_src_l = [p_src_r] if nlegs == 1 else [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in (1, 2)]
    setup_dir(dp, leg_specs, p_src_r, p_src_l, idate, modest=False)
    run_one(dp, ex_s, ex_e, rounds=2, iters=6)
    p_tr, p_va, p_te = score_leg1(dp, nlegs, t_start, te_s, te_e, va_s, va_e, ex_s, ex_e)

    if p_va >= best_val["val"]:
        es_tr, es_va, es_te, es_src = p_tr, p_va, p_te, "polish"
    else:
        es_tr, es_va, es_te, es_src = best_val["tr"], best_val["val"], best_val["test"], "stage1"

    return {
        "mode": mode_name, "nlegs": nlegs, "partner": mcfg["partner"][0] if nlegs == 2 else "None",
        "window": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e, "va_s": va_s, "va_e": va_e,
        "modest_tr": m_tr, "modest_val": m_va, "modest_test": m_te,
        "tvt_ltep3": best_val["ltep3"],
        "s1_tr": best_val["tr"], "s1_val": best_val["val"], "s1_test": best_val["test"],
        "pol_tr": p_tr, "pol_val": p_va, "pol_test": p_te,
        "es_tr": es_tr, "es_val": es_va, "es_test": es_te, "es_src": es_src,
    }


t0 = time.time()
jobs = [(m, nl, w) for m in ("AO", "PNA", "SAM") for nl in (1, 2) for w in WINDOWS]
print(f"=== AO, PNA, SAM ROLLING 10-YR TVT AUDIT ({len(jobs)} jobs: 3 modes x 1-leg/2-leg x 6 windows, 8 workers) ===", flush=True)
raw = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(run_mode_window, jobs):
        raw.append(r)
        print(f"  {r['mode']:<3} ({r['nlegs']}L, +{r['partner']:<5}) {r['window']} | Modest TR={r['modest_tr']:+.3f} TE={r['modest_test']:+.4f} | TVT-ES TR={r['es_tr']:+.3f} TE={r['es_test']:+.4f}", flush=True)

summary = {}
print("\n=== FINAL 6-DECADE (1960-2020) SUMMARY: 1-LEG ALONE vs 2-LEG PARTNERED ===")
for m in ("AO", "PNA", "SAM"):
    summary[m] = {}
    for nl in (1, 2):
        rows = sorted([r for r in raw if r["mode"] == m and r["nlegs"] == nl], key=lambda x: x["te_s"])
        summary[m][f"{nl}leg"] = rows
        mtr = np.mean([r["modest_tr"] for r in rows]); mte = np.mean([r["modest_test"] for r in rows]); mp = sum(r["modest_test"] > 0 for r in rows)
        etr = np.mean([r["es_tr"]     for r in rows]); ete = np.mean([r["es_test"]     for r in rows]); ep = sum(r["es_test"]     > 0 for r in rows)
        ptr = np.mean([r["pol_tr"]    for r in rows]); pte = np.mean([r["pol_test"]    for r in rows]); pp = sum(r["pol_test"]    > 0 for r in rows)
        ptnr = rows[0]["partner"]
        print(f"  {m:<3} {nl}-Leg (+{ptnr:<5}): Modest TR={mtr:+.3f} Test={mte:+.4f} ({mp}/6) | TVT-ES TR={etr:+.3f} Test={ete:+.4f} ({ep}/6) | Pol TR={ptr:+.3f} Test={pte:+.4f} ({pp}/6)")

out_json = OUT_DIR / "ao_pna_sam_rolling10_tvt.json"
out_json.write_text(json.dumps({"wall_time_s": round(time.time() - t0, 1), "summary": summary}, indent=2) + "\n")
print(f"\nTotal wall time: {time.time() - t0:.1f}s | Saved: {out_json}", flush=True)
