#!/usr/bin/env python3
"""100% Deterministic (Train, Validation, Test) Modest -> High-Winding Bridge on PAC3 & ATL4:
  - TRAIN: 1880.0 .. 1960.0  (EXCLUDE=FALSE, TRAIN_START=1880.0, TRAIN_END=1960.0)
  - VAL:   > 1970.0          (selects ltep3 sheet AND Stage 2 LM early-stopping rounds in {0,1,2,4})
  - TEST:  1960.0 .. 1970.0  (100% SEALED, untouched until final evaluation!)

Compares:
  1. Modest baseline (W5, NM=2, MAXH=30) trained on 1880-1960
  2. High-Winding (W10, NM=3, MAXH=45) selected by TRAIN CC (1880-1960)
  3. High-Winding (W10, NM=3, MAXH=45) selected by VAL CC (>1970) + deterministic VAL early-stopping!
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_tvt")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
OUT_DIR = ROOT / "Dec2026/det_bridge_multi/tvt"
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


def run_lt_pre1960(d, rounds, iters, nproc=8):
    """Fit STRICTLY on Train = 1880.0 .. 1960.0 (EXCLUDE=FALSE)."""
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1880.0", "TRAIN_END": "1960.0",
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


def eval_tvt(d, fam_cfg):
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    dlod = float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])
    legs_out = []
    for i, name in enumerate(fam_cfg["names"], 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = t < 1960.0
        va = t > 1970.0
        te = (t >= 1960.0) & (t <= 1970.0)
        p_leg = json.loads((d / f"lt.exe.p.{i}").read_text())
        legs_out.append({
            "name": name,
            "tr": round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
            "val": round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
            "test": round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
            "annF": round(float(p_leg.get("annF", 1.0)), 6),
        })
    return {
        "mean_tr":   round(float(np.mean([x["tr"]   for x in legs_out])), 4),
        "mean_val":  round(float(np.mean([x["val"]  for x in legs_out])), 4),
        "mean_test": round(float(np.mean([x["test"] for x in legs_out])), 4),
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


all_res = {}

for fam_name, fam_cfg in FAMILIES.items():
    print(f"\n======================================================================", flush=True)
    print(f"TVT BRIDGE — {fam_name}: {', '.join(fam_cfg['names'])}  (Train<1960 | Val>1970 | Test 1960-70)", flush=True)
    print(f"======================================================================", flush=True)
    work = OUT_DIR / fam_name
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "dlod3.dat").exists():
        (work / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

    # Step 0: Modest baseline trained STRICTLY on pre-1960
    t0 = time.time()
    d_mod = work / "step0_modest"
    setup_dir(d_mod, fam_cfg, modest=True)
    p_seed_root = json.loads(fam_cfg["seed_root"].read_text())
    p_mod_seed = make_modest_seed_p(p_seed_root)
    (d_mod / "lt.exe.p").write_text(json.dumps(p_mod_seed, indent=2) + "\n")
    for i in range(1, len(fam_cfg["legs"]) + 1):
        (d_mod / f"lt.exe.p.{i}").write_text(json.dumps(p_mod_seed, indent=2) + "\n")
    run_lt_pre1960(d_mod, rounds=3, iters=8, nproc=8)
    t_mod = time.time() - t0
    res_mod = eval_tvt(d_mod, fam_cfg)
    res_mod["time_s"] = round(t_mod, 1)
    print(f"  [Modest W5/NM2, {t_mod:.1f}s] TR={res_mod['mean_tr']:+.4f} | VAL(>70)={res_mod['mean_val']:+.4f} | SEALED TEST(60-70)={res_mod['mean_test']:+.4f} | dLOD={res_mod['dlod']:+.4f}", flush=True)
    for lg in res_mod["legs"]:
        print(f"    {lg['name']:<14}: TR={lg['tr']:+.4f} VAL={lg['val']:+.4f} TEST={lg['test']:+.4f} annF={lg['annF']:.5f}", flush=True)

    p_m_root = json.loads((d_mod / "lt.exe.p").read_text())
    p_m_legs = [json.loads((d_mod / f"lt.exe.p.{i}").read_text()) for i in range(1, len(fam_cfg["legs"]) + 1)]

    # Step 1: 12-sheet deterministic 1D ltep3 scan trained STRICTLY on pre-1960
    t1 = time.time()
    def eval_sheet(l3):
        ds = work / f"s_{l3:.2f}"
        setup_dir(ds, fam_cfg, modest=False)
        (ds / "lt.exe.p").write_text(json.dumps(upgrade_to_hi_p(p_m_root, p_m_legs[0], l3), indent=2) + "\n")
        for i, pl in enumerate(p_m_legs, 1):
            (ds / f"lt.exe.p.{i}").write_text(json.dumps(upgrade_to_hi_p(p_m_root, pl, l3), indent=2) + "\n")
        run_lt_pre1960(ds, rounds=1, iters=2, nproc=1)
        ev = eval_tvt(ds, fam_cfg)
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
    print(f"\n  [Step 1 12-Sheet Scan on Train<1960, {t_scan:.1f}s]", flush=True)
    for r in scan:
        print(f"    ltep3={r['ltep3']:.2f} | TR={r['mean_tr']:+.4f} | VAL(>70)={r['mean_val']:+.4f} | TEST(60-70)={r['mean_test']:+.4f} | dLOD={r['dlod']:+.4f}", flush=True)

    # Select winner strictly by VAL (>1970) vs strictly by TR (<1960) — ZERO peeking at TEST (1960-70)!
    win_val = max(scan, key=lambda r: r["mean_val"])
    win_tr  = max(scan, key=lambda r: r["mean_tr"])
    print(f"  -> Selected by VAL(>1970): ltep3={win_val['ltep3']:.2f} (VAL={win_val['mean_val']:+.4f}, TR={win_val['mean_tr']:+.4f}, SEALED TEST={win_val['mean_test']:+.4f})", flush=True)
    print(f"  -> Selected by TR(<1960):  ltep3={win_tr['ltep3']:.2f} (VAL={win_tr['mean_val']:+.4f}, TR={win_tr['mean_tr']:+.4f}, SEALED TEST={win_tr['mean_test']:+.4f})", flush=True)

    # Step 2: Deterministic VAL-early-stopped polish on the VAL-selected sheet (rounds in {0, 1, 2, 4})
    polish_trace = [dict(win_val, polish_rounds=0, time_s=0.0)]
    for n_rnd in (1, 2, 4):
        tp = time.time()
        dp = work / f"polish_val_r{n_rnd}"
        setup_dir(dp, fam_cfg, modest=False)
        src = work / win_val["tag"]
        shutil.copy2(src / "lt.exe.p", dp / "lt.exe.p")
        for i in range(1, len(fam_cfg["legs"]) + 1):
            shutil.copy2(src / f"lt.exe.p.{i}", dp / f"lt.exe.p.{i}")
        run_lt_pre1960(dp, rounds=n_rnd, iters=8, nproc=8)
        ev = eval_tvt(dp, fam_cfg)
        ev["polish_rounds"] = n_rnd
        ev["ltep3"] = win_val["ltep3"]
        ev["time_s"] = round(time.time() - tp, 1)
        polish_trace.append(ev)
        print(f"    Polish r={n_rnd} ({ev['time_s']:.1f}s): TR={ev['mean_tr']:+.4f} | VAL(>70)={ev['mean_val']:+.4f} | SEALED TEST(60-70)={ev['mean_test']:+.4f} | dLOD={ev['dlod']:+.4f}", flush=True)

    # Pick final model strictly by highest VAL (>1970) across polish_trace (deterministic early stopping!)
    best_final = max(polish_trace, key=lambda r: r["mean_val"])
    print(f"\n  >>> FINAL TVT WINNER (r={best_final['polish_rounds']}, ltep3={best_final['ltep3']:.2f}, selected ONLY by VAL>1970):", flush=True)
    print(f"      TR={best_final['mean_tr']:+.4f} | VAL(>70)={best_final['mean_val']:+.4f} | SEALED TEST(60-70)={best_final['mean_test']:+.4f} | dLOD={best_final['dlod']:+.4f}", flush=True)
    for lg in best_final["legs"]:
        print(f"      {lg['name']:<14}: TR={lg['tr']:+.4f} VAL={lg['val']:+.4f} SEALED TEST={lg['test']:+.4f} annF={lg['annF']:.5f}", flush=True)

    all_res[fam_name] = {
        "modest": res_mod, "scan_s": round(t_scan, 1), "scan": scan,
        "win_tr": win_tr, "win_val_s1": win_val,
        "polish_trace": polish_trace, "best_final": best_final,
    }

# 2-Panel TVT Plot
plt.rcParams.update({"font.size": 9.1, "figure.dpi": 170})
fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.1), gridspec_kw={"wspace": 0.24})
for ax, fam_name, title in [
    (axes[0], "PAC3", "A. PAC3 (PDO, NINO4, NINO3)"),
    (axes[1], "ATL4", "B. ATL4 (Baltic_3pt_na, NAO, AMO, TNA)"),
]:
    res = all_res[fam_name]
    sc = res["scan"]
    xs = [r["ltep3"] for r in sc]
    ax.plot(xs, [r["mean_tr"] for r in sc],   "o-",  color="#7f8c8d", lw=1.4, alpha=0.75, label="Train (<1960)")
    ax.plot(xs, [r["mean_val"] for r in sc],  "s-",  color="#2980b9", lw=2.0, label="Validation (>1970) — Selector")
    ax.plot(xs, [r["mean_test"] for r in sc], "^--", color="#e6550d", lw=1.8, label="Sealed Test (1960–70)")
    ax.axhline(res["modest"]["mean_test"], color="#c0392b", ls=":", lw=1.2,
               label=f"Modest Baseline Sealed Test = {res['modest']['mean_test']:+.3f}")
    bf = res["best_final"]
    ax.axvline(bf["ltep3"], color="#27ae60", ls="--", lw=1.1, alpha=0.8)
    ax.scatter([bf["ltep3"]], [bf["mean_test"]], color="#27ae60", s=140, marker="*", zorder=9,
               label=f"TVT Winner (r={bf['polish_rounds']}): Val={bf['mean_val']:+.3f}, Test={bf['mean_test']:+.3f}")
    ax.axhline(0.0, color="#222222", lw=0.7)
    ax.set_xlabel("Positive 3rd-Mode Sheet $\\mathrm{ltep}_3 > 0$")
    ax.set_ylabel("Multi-Leg Mean Correlation $r$")
    ax.set_title(f"{title} — Train<1960 | Val>1970 | Sealed Test 1960–70", fontweight="bold")
    ax.set_ylim(-0.22, 0.88)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="center right", fontsize=7.6, framealpha=0.94)

out_png = OUT_DIR / "tvt_bridge_pac3_atl4.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)

out_json = OUT_DIR / "tvt_bridge_pac3_atl4.json"
out_json.write_text(json.dumps(all_res, indent=2) + "\n")
print("Saved:", out_json)
