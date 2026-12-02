#!/usr/bin/env python3
"""Automated 100% Deterministic (Zero-RNG, Zero-MCMC, Zero-Holdout-Peeking)
Modest (W5, NM=2, MAXH=30) -> High-Winding (W10, NM=3, MAXH=45) Bridge on:
  1. PAC3 (3-leg): pdo.dat, nino4.dat, nino3.dat
  2. ATL4 (4-leg): baltic_3pt_na.dat, nao.dat, amo.dat, tna.dat

Pipeline per family (1960-1970 leak-free holdout, REFINE_ANNF=TRUE, MATHIEU_ANN=TRUE):
  Step 0: Modest baseline (W5, NM=2, MAXH=30) — deterministic LM refinement
  Step 1: 12-sheet deterministic 1D ltep3 scan in [0.02..0.24] (even symmetry, 8 parallel workers)
  Step 2: Deterministic LM polish on GentleReg (arg max mean_TR - 0.5*ltep3) AND Max-TR (arg max mean_TR)
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_dbm")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
OUT_DIR = ROOT / "Dec2026/det_bridge_multi"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"

OUT_DIR.mkdir(parents=True, exist_ok=True)
if not (OUT_DIR / "dlod3.dat").exists():
    (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

GRID_POS = [round(x, 2) for x in np.arange(0.02, 0.241, 0.02)]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]

FAMILIES = {
    "PAC3": {
        "legs": ["pdo.dat", "nino4.dat", "nino3.dat"],
        "names": ["PDO", "NINO4", "NINO3"],
        "seed_root": ROOT / "Dec2026/ip3_z52_poly/lt.exe.p",
    },
    "ATL4": {
        "legs": ["baltic_3pt_na.dat", "nao.dat", "amo.dat", "tna.dat"],
        "names": ["Baltic_3pt_na", "NAO", "AMO", "TNA"],
        "seed_root": ROOT / "Dec2026/baltic_070_poly_mathieu/lt.exe.p",
    },
}


def make_resp(nlegs, modest=True):
    maxh = 30 if modest else 45
    nh = '"1 1 1 1 1"' if modest else '"1 1 1 1 1 1 1 1 1 1"'
    nm = 2 if modest else 3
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


def setup_dir(d, fam_cfg, modest=True):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(len(fam_cfg["legs"]), modest=modest))
    for i, fn in enumerate(fam_cfg["legs"], 1):
        shutil.copy2((DATA_DIR / fn).resolve(), d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")


def run_lt(d, rounds, iters, nproc=8):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": str(nproc), "TIMEOUT": "0",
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


def eval_dir(d, fam_cfg):
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    dlod = float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])
    legs_out = []
    for i, name in enumerate(fam_cfg["names"], 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < 1960.0) | (t > 1970.0)
        ho = (t >= 1960.0) & (t <= 1970.0)
        p_leg = json.loads((d / f"lt.exe.p.{i}").read_text())
        legs_out.append({
            "name": name,
            "tr": round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
            "ho": round(float(np.corrcoef(o[ho], m[ho])[0, 1]), 4),
            "annF": round(float(p_leg.get("annF", 1.0)), 6),
            "ltep": [round(float(x), 4) for x in p_leg["ltep"]],
        })
    return {
        "mean_tr": round(float(np.mean([x["tr"] for x in legs_out])), 4),
        "mean_ho": round(float(np.mean([x["ho"] for x in legs_out])), 4),
        "dlod": round(dlod, 4),
        "legs": legs_out,
    }


def make_modest_seed_p(p_root):
    p = json.loads(json.dumps(p_root))
    p["ltep"] = [float(p_root["ltep"][0]), float(p_root["ltep"][1])]
    p["harm"] = list(MOD_HARM)
    return p


def upgrade_to_hi_p(p_mod_root, p_mod_leg, ltep3):
    p = json.loads(json.dumps(p_mod_root))
    for k, v in p_mod_leg.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_mod_leg["ltep"][0]), float(p_mod_leg["ltep"][1]), float(ltep3)]
    p["harm"] = list(HI_HARM)
    return p


all_results = {}

for fam_name, fam_cfg in FAMILIES.items():
    print(f"\n======================================================================", flush=True)
    print(f"FAMILY {fam_name}: {', '.join(fam_cfg['names'])}", flush=True)
    print(f"======================================================================", flush=True)
    work = OUT_DIR / fam_name
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "dlod3.dat").exists():
        (work / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

    # Step 0: Modest baseline (W5, NM=2, MAXH=30)
    t0 = time.time()
    d_mod = work / "step0_modest"
    setup_dir(d_mod, fam_cfg, modest=True)
    p_seed_root = json.loads(fam_cfg["seed_root"].read_text())
    p_mod_seed = make_modest_seed_p(p_seed_root)
    (d_mod / "lt.exe.p").write_text(json.dumps(p_mod_seed, indent=2) + "\n")
    for i in range(1, len(fam_cfg["legs"]) + 1):
        (d_mod / f"lt.exe.p.{i}").write_text(json.dumps(p_mod_seed, indent=2) + "\n")
    run_lt(d_mod, rounds=3, iters=8, nproc=8)
    t_mod = time.time() - t0
    res_mod = eval_dir(d_mod, fam_cfg)
    res_mod["time_s"] = round(t_mod, 1)
    print(f"  [Step 0 Modest W5/NM2, {t_mod:.1f}s] Mean TR={res_mod['mean_tr']:+.4f} Mean HO={res_mod['mean_ho']:+.4f} | dLOD={res_mod['dlod']:+.4f}", flush=True)
    for lg in res_mod["legs"]:
        print(f"    {lg['name']:<14}: TR={lg['tr']:+.4f} HO={lg['ho']:+.4f} annF={lg['annF']:.5f}", flush=True)

    # Load fitted modest root + leg params for blind upgrade
    p_m_root = json.loads((d_mod / "lt.exe.p").read_text())
    p_m_legs = [json.loads((d_mod / f"lt.exe.p.{i}").read_text()) for i in range(1, len(fam_cfg["legs"]) + 1)]

    # Step 1: 12-sheet deterministic 1D ltep3 scan (parallel across 8 workers)
    t1 = time.time()
    def eval_sheet(l3):
        ds = work / f"s_{l3:.2f}"
        setup_dir(ds, fam_cfg, modest=False)
        (ds / "lt.exe.p").write_text(json.dumps(upgrade_to_hi_p(p_m_root, p_m_legs[0], l3), indent=2) + "\n")
        for i, pl in enumerate(p_m_legs, 1):
            (ds / f"lt.exe.p.{i}").write_text(json.dumps(upgrade_to_hi_p(p_m_root, pl, l3), indent=2) + "\n")
        run_lt(ds, rounds=1, iters=2, nproc=1)
        ev = eval_dir(ds, fam_cfg)
        ev["ltep3"] = l3
        ev["tag"] = ds.name
        return ev

    scan = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(eval_sheet, l3) for l3 in GRID_POS]
        for f in futs:
            scan.append(f.result())
    scan.sort(key=lambda r: r["ltep3"])
    t_scan = time.time() - t1
    print(f"\n  [Step 1 12-Sheet Scan, {t_scan:.1f}s]", flush=True)
    for r in scan:
        lstr = " | ".join(f"{x['name']}:{x['tr']:+.3f}/{x['ho']:+.3f}" for x in r["legs"])
        print(f"    ltep3={r['ltep3']:.2f} | Mean TR={r['mean_tr']:+.4f} HO={r['mean_ho']:+.4f} | dLOD={r['dlod']:+.4f} || {lstr}", flush=True)

    # Select GentleReg and Max-TR strictly from Mean TR (zero holdout peeking!)
    best_tr  = max(scan, key=lambda r: r["mean_tr"])
    best_reg = max(scan, key=lambda r: r["mean_tr"] - 0.5 * r["ltep3"])
    print(f"  -> Max-TR sheet:    ltep3={best_tr['ltep3']:.2f} (Mean TR={best_tr['mean_tr']:+.4f})", flush=True)
    print(f"  -> GentleReg sheet: ltep3={best_reg['ltep3']:.2f} (Mean TR={best_reg['mean_tr']:+.4f})", flush=True)

    # Step 2: Polish both selected sheets deterministically
    def polish(src_row, label):
        tp = time.time()
        dp = work / f"step2_polish_{label}"
        setup_dir(dp, fam_cfg, modest=False)
        src = work / src_row["tag"]
        shutil.copy2(src / "lt.exe.p", dp / "lt.exe.p")
        for i in range(1, len(fam_cfg["legs"]) + 1):
            shutil.copy2(src / f"lt.exe.p.{i}", dp / f"lt.exe.p.{i}")
        run_lt(dp, rounds=4, iters=10, nproc=8)
        dt = time.time() - tp
        ev = eval_dir(dp, fam_cfg)
        ev["time_s"] = round(dt, 1)
        ev["ltep3_init"] = src_row["ltep3"]
        return ev

    p_reg = polish(best_reg, "gentleReg")
    p_tr  = polish(best_tr, "maxTR") if best_tr["tag"] != best_reg["tag"] else dict(p_reg)

    for lbl, ev in [("GentleReg", p_reg), ("Max-TR", p_tr)]:
        print(f"\n  [Step 2 Polished {lbl}, {ev['time_s']:.1f}s (ltep3_init={ev['ltep3_init']:.2f})] Mean TR={ev['mean_tr']:+.4f} Mean HO={ev['mean_ho']:+.4f} | dLOD={ev['dlod']:+.4f}", flush=True)
        for lg in ev["legs"]:
            print(f"    {lg['name']:<14}: TR={lg['tr']:+.4f} HO={lg['ho']:+.4f} annF={lg['annF']:.5f} ltep={lg['ltep']}", flush=True)

    all_results[fam_name] = {
        "modest": res_mod, "scan_s": round(t_scan, 1), "scan": scan,
        "gentleReg": p_reg, "maxTR": p_tr,
    }

# 2-Panel Summary Figure
plt.rcParams.update({"font.size": 9.2, "figure.dpi": 170})
fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), gridspec_kw={"wspace": 0.25})
for ax, fam_name, title in [
    (axes[0], "PAC3", "A. PAC3 3-Leg (PDO, NINO4, NINO3)"),
    (axes[1], "ATL4", "B. ATL4 4-Leg (Baltic_3pt_na, NAO, AMO, TNA)"),
]:
    res = all_results[fam_name]
    sc = res["scan"]
    xs = [r["ltep3"] for r in sc]
    ax.plot(xs, [r["mean_tr"] for r in sc], "o-", color="#1f77b4", lw=1.9, label="Stage 1 Mean TR (12 sheets, 0 RNG)")
    ax.plot(xs, [r["mean_ho"] for r in sc], "s--", color="#e6550d", lw=1.7, label="Stage 1 Mean Leak-Free 1960–70 HO")
    ax.axhline(res["modest"]["mean_tr"], color="#7f8c8d", ls=":", lw=1.2, label=f"Modest (W5/NM2) Mean TR={res['modest']['mean_tr']:+.3f}")
    ax.axhline(res["modest"]["mean_ho"], color="#95a5a6", ls="-.", lw=1.1, label=f"Modest (W5/NM2) Mean HO={res['modest']['mean_ho']:+.3f}")
    pg, pm = res["gentleReg"], res["maxTR"]
    ax.scatter([pg["ltep3_init"]], [pg["mean_ho"]], color="#27ae60", s=130, marker="*", zorder=8,
               label=f"GentleReg Polish: TR={pg['mean_tr']:+.3f}, HO={pg['mean_ho']:+.3f}")
    ax.scatter([pm["ltep3_init"]], [pm["mean_tr"]], color="#8e44ad", s=95, marker="D", zorder=8,
               label=f"Max-TR Polish: TR={pm['mean_tr']:+.3f}, HO={pm['mean_ho']:+.3f}")
    ax.axhline(0.0, color="#222222", lw=0.7)
    ax.set_xlabel("Positive 3rd-Mode Sheet $\\mathrm{ltep}_3 > 0$ (Even Symmetry)")
    ax.set_ylabel("Multi-Leg Mean Correlation $r$")
    ax.set_title(f"{title} — Scan {res['scan_s']:.0f}s", fontweight="bold")
    ax.set_ylim(-0.15, 0.82)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

out_png = OUT_DIR / "det_bridge_pac3_atl4.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)

out_json = OUT_DIR / "det_bridge_pac3_atl4.json"
out_json.write_text(json.dumps(all_results, indent=2) + "\n")
print("Saved:", out_json)
