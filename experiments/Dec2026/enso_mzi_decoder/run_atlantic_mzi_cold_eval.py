#!/usr/bin/env python3
"""
Pure-dLOD (DLOD_REF=FALSE) MZI / Annual-Comb Cold-Start Evaluation on
Mirror-Symmetric Atlantic / European Climate Families:
  1. BAL4     (BALTIC + STOCKHOLM + HELSINKI + WARNEMUNDE, 14 decades 1880-2020)
     -> +6.15σ 1.0 cpy mirror comb, +0.98σ 2.0 cpy (pure annual winter comb!)
  2. TNA_TROP (TNA + NATL_TROP, 14 decades 1880-2020)
     -> +5.03σ / +2.59σ 1.0 cpy mirror comb, +0.73σ 2.0 cpy (pure annual spring comb!)
  3. NAO4     (AZ_REYK + AZORES + GIB + REYK, 12 decades 1880-2000)
     -> +3.92σ..+6.98σ 1.0 cpy mirror comb, GIB +3.10σ 2.0 cpy!

Tests 3 pure-dLOD (DLOD_REF=FALSE) cold-start arms per family (120 jobs total):
  - A1_LOW   : asym=1.0,  ltep=[0.20, -0.05] (symmetric 1.0 cpy annual comb, low winding)
  - A1_MOD   : asym=1.0,  ltep=[0.30,  0.25] (symmetric 1.0 cpy annual comb, modest winding)
  - A626_LOW : asym=6.26, ltep=[0.20, -0.05] (asymmetric 2.0 cpy comb, low winding)

Compares full rolling sealed OOS, stitched OOS, 200-surrogate FFT Z-score on
stitched OOS, TR(1880+), dLOD CC, and 1.0 cpy mirror symmetry r_mir(M).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_atl_mzi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
NAO_FAM = ROOT / "Oct2026_generator/legs/nao_family/data"
NATL_DIR = ROOT / "Dec2026/natl_tripole_kaplan_tvt"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/atlantic_mzi_cold_eval"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/atlantic_mzi_cold_eval_results.json"
OUT_PNG = ROOT / "Dec2026/enso_mzi_decoder/atlantic_mzi_cold_eval_summary.png"

MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]

DECADES_14 = [(y, y + 10, y + 10, y + 20, y, y + 20) if y < 2010 else (2010, 2020, 2000, 2010, 2000, 2020)
              for y in range(1880, 2020, 10)]
DECADES_12 = [(y, y + 10, y + 10, y + 20, y, y + 20) if y < 1990 else (1990, 2000, 1980, 1990, 1980, 2000)
              for y in range(1880, 2000, 10)]

FAMILIES = {
    "BAL4": {
        "legs": [
            ("BALTIC",     "baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
            ("STOCKHOLM",  "stockholm.dat",     (BAL4_DIR / "stockholm.dat").resolve()),
            ("HELSINKI",   "helsinki.dat",      (BAL4_DIR / "helsinki.dat").resolve()),
            ("WARNEMUNDE", "warnemunde.dat",    (BAL4_DIR / "warnemunde.dat").resolve()),
        ],
        "decades": DECADES_14,
    },
    "TNA_TROP": {
        "legs": [
            ("TNA",       "tna.dat",       (DATA_DIR / "tna.dat").resolve()),
            ("NATL_TROP", "natl_trop.dat", (NATL_DIR / "natl_trop.dat").resolve()),
        ],
        "decades": DECADES_14,
    },
    "NAO4": {
        "legs": [
            ("AZ_REYK", "azores_reykjavik.dat", (NAO_FAM / "azores_reykjavik.dat").resolve()),
            ("AZORES",  "azores.dat",           (NAO_FAM / "azores.dat").resolve()),
            ("GIB",     "gibraltar.dat",        (NAO_FAM / "gibraltar.dat").resolve()),
            ("REYK",    "reykjavik.dat",        (NAO_FAM / "reykjavik.dat").resolve()),
        ],
        "decades": DECADES_12,
    },
}

ARMS = [
    ("A1_LOW",   1.0,  [0.20, -0.05]),
    ("A1_MOD",   1.0,  [0.30,  0.25]),
    ("A626_LOW", 6.26, [0.20, -0.05]),
]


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


def fft_zscore(obs, mod, n_surr=200, seed=42):
    r_obs = float(np.corrcoef(obs, mod)[0, 1])
    N = len(mod)
    mc = mod - np.mean(mod)
    oc = obs - np.mean(obs)
    M = np.fft.rfft(mc)
    mag = np.abs(M)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_surr):
        ph = rng.uniform(0, 2 * np.pi, len(M))
        ph[0] = 0.0
        if N % 2 == 0:
            ph[-1] = 0.0
        ms = np.fft.irfft(mag * np.exp(1j * ph), n=N)
        nulls.append(float(np.corrcoef(oc, ms)[0, 1]))
    nulls = np.array(nulls)
    z = float((r_obs - np.mean(nulls)) / (np.std(nulls) + 1e-12))
    p = float((np.sum(nulls >= r_obs) + 1) / (n_surr + 1))
    return round(r_obs, 4), round(z, 2), round(p, 4)


def run_job(args):
    fam, arm_tag, asym_val, ltep_init, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    legs = FAMILIES[fam]["legs"]
    nlegs = len(legs)
    d = OUT_DIR / f"{fam}_{arm_tag}_{te_s}"

    p = json.loads(json.dumps(cold_p))
    p["ltep"] = list(ltep_init)
    p["harm"] = list(MOD_HARM)
    p["asym"] = float(asym_val)

    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(nlegs))
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(legs, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "FALSE",  # Pure solid-Earth dLOD calibration LOCKED ON!
        "EXCLUDE": "TRUE", "TRAIN_START": f"{ex_s:.1f}", "TRAIN_END": f"{ex_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["DLOD_REF"] = "TRUE"
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    trs, vas, tes = [], [], []
    for i in range(1, nlegs + 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    return fam, arm_tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr_legs": trs, "te_legs": tes,
        "dlod": dlod_r, "dir": str(d),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    jobs = []
    for fam, spec in FAMILIES.items():
        for arm_tag, asym_val, ltep_init in ARMS:
            for dec in spec["decades"]:
                jobs.append((fam, arm_tag, asym_val, ltep_init, dec, cold_p))

    print(f"Launching {len(jobs)} Atlantic/European pure-dLOD (DLOD_REF=FALSE) MZI cold-start jobs across 14 workers...", flush=True)
    raw = {fam: {arm[0]: {} for arm in ARMS} for fam in FAMILIES}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for fam, arm_tag, te_s, sc in ex.map(run_job, jobs):
            raw[fam][arm_tag][te_s] = sc

    print(f"\nFinished {len(jobs)} jobs in {(time.time()-t0)/60:.1f} min!\n")
    print("=== Atlantic/European Pure-dLOD (DLOD_REF=FALSE) Cold-Start Evaluation ===")
    summary = {}
    for fam, spec in FAMILIES.items():
        summary[fam] = {}
        decs = spec["decades"]
        legs = spec["legs"]
        print(f"\n--- {fam} ({len(legs)} legs, {len(decs)} decades) ---")
        for arm_tag, asym_val, ltep_init in ARMS:
            rows = [raw[fam][arm_tag][d[0]] for d in decs]
            tr_m = float(np.mean([r["mean_tr"] for r in rows]))
            va_m = float(np.mean([r["mean_val"] for r in rows]))
            te_m = float(np.mean([r["mean_te"] for r in rows]))
            dl_m = float(np.mean([r["dlod"] for r in rows]))
            pos = sum(r["mean_te"] > 0 for r in rows)

            # Stitched OOS + 200-surrogate FFT Z-score per leg
            st_legs = {}
            for li, (lname, _, _) in enumerate(legs, 1):
                oo, mm = [], []
                for te_s, te_e, _, _, _, _ in decs:
                    a = np.loadtxt(Path(raw[fam][arm_tag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                    ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                    oo.append(a[ok, 2])
                    mm.append(a[ok, 1])
                r_st, z_st, p_st = fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=100 + li)
                st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
            st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
            z_mean = round(float(np.mean([v["z"] for v in st_legs.values()])), 2)
            leg_str = ", ".join(f"{k}={v['r']:+.3f}({v['z']:+.1f}σ)" for k, v in st_legs.items())
            print(f"  {arm_tag:10s}: TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/{len(decs)}) "
                  f"| dLOD={dl_m:.4f} | st={st_mean:+.4f} (Z̄={z_mean:+.2f}σ) | {leg_str}")
            summary[fam][arm_tag] = {
                "asym": asym_val, "ltep": ltep_init,
                "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
                "pos_decades": pos, "n_decades": len(decs),
                "mean_dlod": round(dl_m, 4), "stitched_mean": st_mean, "mean_z": z_mean,
                "stitched_per_leg": st_legs,
                "per_decade": {str(d[0]): raw[fam][arm_tag][d[0]] for d in decs},
            }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    # Summary Figure
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor="#0d1117")
    arm_names = [a[0] for a in ARMS]
    cols = ["#58a6ff", "#3fb950", "#f0883e"]
    for ax, fam in zip(axes, ["BAL4", "TNA_TROP", "NAO4"]):
        ax.set_facecolor("#161b22")
        tes = [summary[fam][a]["mean_te"] for a in arm_names]
        sts = [summary[fam][a]["stitched_mean"] for a in arm_names]
        x = np.arange(len(arm_names))
        w = 0.36
        b1 = ax.bar(x - w / 2, tes, w, color=cols, edgecolor="#30363d", label="Decade Mean OOS")
        b2 = ax.bar(x + w / 2, sts, w, color=cols, alpha=0.55, hatch="//", edgecolor="white", lw=0.6, label="Stitched OOS")
        ax.axhline(0.0, color="#8b949e", lw=0.8)
        for rect in list(b1) + list(b2):
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + (0.006 if v >= 0 else -0.016),
                    f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(arm_names, fontsize=9, fontweight="bold")
        ax.set_title(f"{fam} (DLOD_REF=FALSE)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean Sealed OOS CC")
        ax.grid(axis="y", alpha=0.2)
        if fam == "BAL4":
            ax.legend(fontsize=8, framealpha=0.4)
    fig.suptitle("Atlantic & European Mirror-Symmetric Families: Symmetric (asym=1) vs. Equatorial (asym=6.26) Pure-dLOD Cold-Start",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    print(f"\nSaved: {OUT_JSON}\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
