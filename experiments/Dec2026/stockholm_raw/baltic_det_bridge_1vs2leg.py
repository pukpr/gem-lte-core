#!/usr/bin/env python3
"""Automated 100% Deterministic (Zero-RNG, Zero-MCMC) Modest -> High-Winding Bridge
for baltic_3pt_na.dat:
  Config A: baltic_3pt_na.dat ALONE (1-leg)
  Config B: baltic_3pt_na.dat AS LEG 2 (2-leg co-fit with Leg 1 = stockholm_raw_na.dat)

Exploits exact even symmetry (ltep3 > 0 only: 12 sheets in [0.02..0.24] across 8 parallel workers).
Tests TWO fully automated, zero-peeking sheet selectors:
  1. Max-TR selector (picks highest training CC sheet, then deterministic LM polish)
  2. Gentle-Plateau / Regularized selector (picks highest penalized score: TR - 0.5*|ltep3|, favoring
     low-winding-depth high-generalization sheets, then deterministic LM polish)
Evaluates strictly on leak-free 1960-1970 holdout + dLOD CC + wall-clock runtime.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_b12")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL_SRC = ROOT / "Dec2026/baltic_gauges4"
STO_DIR = ROOT / "Dec2026/stockholm_raw"
MODEST_DIR = STO_DIR / "guided_2leg/ho_60_70"
WORK = STO_DIR / "det_bridge_1vs2"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BALTIC_NA = ROOT / "Dec2026/data/baltic_3pt_na.dat"

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
(WORK / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

# Load STRICTLY the Modest (W5, NM=2, MAXH=30) parameters (zero peeking at High-W!)
p_mod_root = json.loads((MODEST_DIR / "lt.exe.p").read_text())
p_mod_bal  = json.loads((MODEST_DIR / "lt.exe.p.1").read_text())
p_mod_sto  = json.loads((MODEST_DIR / "lt.exe.p.2").read_text())

UNIFORM_HARM = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [round(x, 2) for x in np.arange(0.02, 0.241, 0.02)]  # 12 positive sheets (even symmetry!)

RESP_1LEG = """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1 1 1 1 1 1 1 1 1 1"
NM                             3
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
LEGS                           1
LEG_WINDINGS                   FALSE
TIDES                          POLY
POLY_TIER                      Z52
CLIMATE_INDEX                  baltic_3pt_na.dat
"""

RESP_2LEG = """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1 1 1 1 1 1 1 1 1 1"
NM                             3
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
LEGS                           2
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def make_p_from_modest(p_leg, ltep3):
    p = json.loads(json.dumps(p_mod_root))
    for k, v in p_leg.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg["ltep"][0]), float(p_leg["ltep"][1]), float(ltep3)]
    p["harm"] = list(UNIFORM_HARM)
    return p


def score_csv(csv_path, tmin=1880.0):
    a = np.loadtxt(csv_path, delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= tmin) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 1960.0) | (t > 1970.0)
    ho = (t >= 1960.0) & (t <= 1970.0)
    return float(np.corrcoef(o[tr], m[tr])[0, 1]), float(np.corrcoef(o[ho], m[ho])[0, 1]), m, o, tr, ho


def score_dlod(d):
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    return float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])


def run_sheet(cfg, ltep3):
    tag = f"{cfg}_s_{ltep3:.2f}"
    d = WORK / tag
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_SRC / "dlod_ref.dat", d / "dlod_ref.dat")
    shutil.copy2(BALTIC_NA.resolve(), d / "baltic_3pt_na.dat")

    if cfg == "1leg":
        (d / "lt.exe.resp").write_text(RESP_1LEG)
        (d / "lt.exe.p").write_text(json.dumps(make_p_from_modest(p_mod_bal, ltep3), indent=2) + "\n")
    else:
        shutil.copy2(STO_DIR / "stockholm_raw_na.dat", d / "stockholm_raw_na.dat")
        (d / "lt.exe.resp").write_text(RESP_2LEG)
        (d / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  stockholm_raw_na.dat\n")
        (d / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")
        (d / "lt.exe.p").write_text(json.dumps(make_p_from_modest(p_mod_bal, ltep3), indent=2) + "\n")
        (d / "lt.exe.p.1").write_text(json.dumps(make_p_from_modest(p_mod_sto, ltep3), indent=2) + "\n")
        (d / "lt.exe.p.2").write_text(json.dumps(make_p_from_modest(p_mod_bal, ltep3), indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "1", "REFINE_ITERS": "2",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    dlod = score_dlod(d)
    if cfg == "1leg":
        b_tr, b_ho, _, _, _, _ = score_csv(d / "lte_results.csv", 1880.0)
        return {"ltep3": ltep3, "bal_tr": round(b_tr, 4), "bal_ho": round(b_ho, 4),
                "sto_tr": None, "sto_ho": None, "dlod": round(dlod, 4), "tag": tag}
    else:
        s_tr, s_ho, _, _, _, _ = score_csv(d / "lte_results.1.csv", 1889.0)
        b_tr, b_ho, _, _, _, _ = score_csv(d / "lte_results.2.csv", 1880.0)
        return {"ltep3": ltep3, "bal_tr": round(b_tr, 4), "bal_ho": round(b_ho, 4),
                "sto_tr": round(s_tr, 4), "sto_ho": round(s_ho, 4), "dlod": round(dlod, 4), "tag": tag}


def polish_sheet(cfg, src_tag, label):
    t0 = time.time()
    d = WORK / f"{cfg}_polish_{label}"
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_SRC / "dlod_ref.dat", d / "dlod_ref.dat")
    shutil.copy2(BALTIC_NA.resolve(), d / "baltic_3pt_na.dat")
    src = WORK / src_tag
    if cfg == "1leg":
        (d / "lt.exe.resp").write_text(RESP_1LEG)
        shutil.copy2(src / "lt.exe.p", d / "lt.exe.p")
    else:
        shutil.copy2(STO_DIR / "stockholm_raw_na.dat", d / "stockholm_raw_na.dat")
        (d / "lt.exe.resp").write_text(RESP_2LEG)
        (d / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  stockholm_raw_na.dat\n")
        (d / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")
        shutil.copy2(src / "lt.exe.p", d / "lt.exe.p")
        shutil.copy2(src / "lt.exe.p.1", d / "lt.exe.p.1")
        shutil.copy2(src / "lt.exe.p.2", d / "lt.exe.p.2")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "8", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "4", "REFINE_ITERS": "10",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    dt = time.time() - t0
    dlod = score_dlod(d)
    if cfg == "1leg":
        b_tr, b_ho, mb, ob, trb, hob = score_csv(d / "lte_results.csv", 1880.0)
        p_out = json.loads((d / "lt.exe.p").read_text())
        s_tr, s_ho = None, None
    else:
        s_tr, s_ho, _, _, _, _ = score_csv(d / "lte_results.1.csv", 1889.0)
        b_tr, b_ho, mb, ob, trb, hob = score_csv(d / "lte_results.2.csv", 1880.0)
        p_out = json.loads((d / "lt.exe.p.2").read_text())

    # 40/60 blend with Modest baltic
    _, _, m_mod, _, _, _ = score_csv(MODEST_DIR / "lte_results.1.csv", 1880.0)
    m_bld = 0.4 * m_mod + 0.6 * mb
    bld_ho = float(np.corrcoef(ob[hob], m_bld[hob])[0, 1])

    return {
        "cfg": cfg, "selector": label, "time_s": round(dt, 1),
        "bal_tr": round(b_tr, 4), "bal_ho": round(b_ho, 4), "bal_blend_ho": round(bld_ho, 4),
        "sto_tr": round(s_tr, 4) if s_tr is not None else None,
        "sto_ho": round(s_ho, 4) if s_ho is not None else None,
        "dlod": round(dlod, 4),
        "ltep": [round(float(x), 4) for x in p_out["ltep"]],
        "annF": round(float(p_out.get("annF", 1.0)), 6),
    }


results = {}
for cfg in ("1leg", "2leg"):
    t_s = time.time()
    print(f"\n=== CONFIG {cfg.upper()}: 12-SHEET DETERMINISTIC SCAN (ltep3 in 0.02..0.24, 8 workers) ===", flush=True)
    scan = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_sheet, cfg, l3) for l3 in GRID_POS]
        for f in futs:
            scan.append(f.result())
    scan.sort(key=lambda r: r["ltep3"])
    t_scan = time.time() - t_s
    print(f"  Scan finished in {t_scan:.1f}s!", flush=True)
    for r in scan:
        s_str = f" | Sto TR={r['sto_tr']:+.4f} HO={r['sto_ho']:+.4f}" if r["sto_tr"] is not None else ""
        print(f"  ltep3={r['ltep3']:.2f} | Baltic TR={r['bal_tr']:+.4f} HO={r['bal_ho']:+.4f}{s_str} | dLOD={r['dlod']:+.4f}")

    # Selector 1: Pure Max-TR (zero holdout peeking)
    best_tr = max(scan, key=lambda r: r["bal_tr"])
    # Selector 2: Gentle-Plateau / Regularized (TR - 0.5*ltep3, zero holdout peeking!)
    best_reg = max(scan, key=lambda r: r["bal_tr"] - 0.5 * r["ltep3"])

    print(f"  -> Max-TR sheet: ltep3={best_tr['ltep3']:.2f} (TR={best_tr['bal_tr']:+.4f})")
    print(f"  -> Gentle-Reg sheet: ltep3={best_reg['ltep3']:.2f} (TR={best_reg['bal_tr']:+.4f}, pen={best_reg['bal_tr']-0.5*best_reg['ltep3']:+.4f})")

    p_tr = polish_sheet(cfg, best_tr["tag"], "maxTR")
    p_reg = polish_sheet(cfg, best_reg["tag"], "gentleReg") if best_reg["tag"] != best_tr["tag"] else dict(p_tr, selector="gentleReg")
    print(f"  POLISHED Max-TR   ({p_tr['time_s']:.1f}s): Baltic TR={p_tr['bal_tr']:+.4f} HO={p_tr['bal_ho']:+.4f} (40/60 Blend HO={p_tr['bal_blend_ho']:+.4f}) | dLOD={p_tr['dlod']:+.4f}" +
          (f" | Sto TR={p_tr['sto_tr']:+.4f} HO={p_tr['sto_ho']:+.4f}" if p_tr["sto_tr"] is not None else ""))
    print(f"  POLISHED GentleReg({p_reg['time_s']:.1f}s): Baltic TR={p_reg['bal_tr']:+.4f} HO={p_reg['bal_ho']:+.4f} (40/60 Blend HO={p_reg['bal_blend_ho']:+.4f}) | dLOD={p_reg['dlod']:+.4f}" +
          (f" | Sto TR={p_reg['sto_tr']:+.4f} HO={p_reg['sto_ho']:+.4f}" if p_reg["sto_tr"] is not None else ""))
    results[cfg] = {"scan_s": round(t_scan, 1), "scan": scan, "maxTR": p_tr, "gentleReg": p_reg}

# Plot 2-Panel Comparison (1-Leg Alone vs 2-Leg with Stockholm as Leg 1)
plt.rcParams.update({"font.size": 9.2, "figure.dpi": 170})
fig, axes = plt.subplots(1, 2, figsize=(14.8, 4.9), gridspec_kw={"wspace": 0.25})
for ax, cfg, title in [
    (axes[0], "1leg", "A. `baltic_3pt_na.dat` ALONE (1-Leg)"),
    (axes[1], "2leg", "B. `baltic_3pt_na.dat` AS LEG 2 (Leg 1 = `stockholm_raw_na`)"),
]:
    sc = results[cfg]["scan"]
    xs = [r["ltep3"] for r in sc]
    ax.plot(xs, [r["bal_tr"] for r in sc], "o-", color="#1f77b4", lw=1.9, label="Stage 1 Baltic TR (12 sheets, 0 RNG)")
    ax.plot(xs, [r["bal_ho"] for r in sc], "s--", color="#e6550d", lw=1.7, label="Stage 1 Baltic Leak-Free 1960–70 HO")
    ax.axhline(0.5303, color="#7f8c8d", ls=":", lw=1.2, label="Modest Seed (W5/NM2) TR=+0.530")
    ax.axhline(0.1178, color="#95a5a6", ls="-.", lw=1.1, label="Modest Seed (W5/NM2) HO=+0.118")
    p_g = results[cfg]["gentleReg"]
    p_m = results[cfg]["maxTR"]
    ax.scatter([abs(p_g["ltep"][2])], [p_g["bal_ho"]], color="#27ae60", s=130, marker="*", zorder=8,
               label=f"GentleReg Polish: TR={p_g['bal_tr']:+.3f}, HO={p_g['bal_ho']:+.3f}")
    ax.scatter([abs(p_m["ltep"][2])], [p_m["bal_tr"]], color="#8e44ad", s=100, marker="D", zorder=8,
               label=f"Max-TR Polish: TR={p_m['bal_tr']:+.3f}, HO={p_m['bal_ho']:+.3f}")
    ax.axhline(0.0, color="#222222", lw=0.7)
    ax.set_xlabel("Positive 3rd-Mode Sheet $\\mathrm{ltep}_3 > 0$ (Even Symmetry)")
    ax.set_ylabel("Baltic Correlation $r$")
    ax.set_title(f"{title} — Scan {results[cfg]['scan_s']:.0f}s", fontweight="bold")
    ax.set_ylim(-0.28, 0.80)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

out_png = STO_DIR / "baltic_det_bridge_1vs2leg.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)
(STO_DIR / "baltic_det_bridge_1vs2leg.json").write_text(json.dumps(results, indent=2) + "\n")
print("Saved:", STO_DIR / "baltic_det_bridge_1vs2leg.json")
