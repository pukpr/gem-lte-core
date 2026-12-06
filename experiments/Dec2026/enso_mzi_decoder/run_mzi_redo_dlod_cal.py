#!/usr/bin/env python3
"""
Redo of MZI-Seeded 6-Leg & 7-Leg Indo-Pacific Cold-Start Optimization
with True dLOD Calibration Locked ON (DLOD_REF=FALSE)
=====================================================================
Tests three 100% cold-seeded (cold_dlod_z52.p, ZERO warm climate seed) arms
across all 14 decades (1880–2020, 20-yr contiguous [10y Sealed Test + 10y Val]
holdout), all with DLOD_REF=FALSE (true dLOD calibration locked ON!):

  - Arm A (MZI_HOMO_CAL): Direct redo of blind TAO-MZI ltep=[0.314, 0.788]
      with DLOD_REF=FALSE + REFINE_HOMOTOPY=TRUE on 6-leg (NINOx+PDO+IODE).
  - Arm B (PATH1_FRINGE_TVT): Fringe-resolved 1D scan around blind MZI peak
      k1=0.30, k2 in {0.74, 0.78, 0.82, 0.86, 0.90} with DLOD_REF=FALSE +
      REFINE_ANCHOR_SEED=TRUE, winning fringe selected strictly by 6-leg Val CC.
  - Arm C (PATH2_7LEG_GULF): 7-leg cross-basin co-fit adding un-smeared
      North Atlantic GULF (30°N–45°N, +3.41σ linear readout of F_LTE) as Leg 7
      alongside NINOx+PDO+IODE, starting from low-winding ltep=[0.20, -0.05]
      with DLOD_REF=FALSE + REFINE_ANCHOR_SEED=TRUE.

Compares all three head-to-head against COLD_NEUTRAL (+0.1666) and WARM_PAC5_IODE (+0.2408).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_mzi_redo")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
GULF_DAT = ROOT / "Dec2026/natl_tripole_kaplan_tvt/natl_gulf.dat"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
COLD_JSON = ROOT / "Dec2026/cold_seed_tier1/cold_seed_tier1.json"
WARM_JSON = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/mzi_redo_dlod_cal"

LEGS_6 = [
    ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
    ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
    ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
]
LEGS_7 = LEGS_6 + [("GULF", "natl_gulf.dat", GULF_DAT.resolve())]

MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
FRINGE_K2 = [0.74, 0.78, 0.82, 0.86, 0.90]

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


def run_single(d: Path, leg_specs, p_init, ex_s, ex_e, homotopy=False, eval_only=False):
    if not eval_only:
        d.mkdir(parents=True, exist_ok=True)
        lt_link = d / "lt.exe"
        if not lt_link.exists():
            lt_link.symlink_to(ENSO_OPT)
        shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
        (d / "lt.exe.resp").write_text(make_resp(len(leg_specs)))
        (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
        for i, (_, fn, src) in enumerate(leg_specs, 1):
            shutil.copy2(src, d / fn)
            (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
            (d / f"lt.exe.p.{i}").write_text(json.dumps(p_init, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "FALSE",  # TRUE dLOD calibration LOCKED ON for training!
        "EXCLUDE": "TRUE", "TRAIN_START": f"{ex_s:.1f}", "TRAIN_END": f"{ex_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05",
        "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "TRUE" if homotopy else "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
    })
    if not eval_only:
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["DLOD_REF"] = "TRUE"  # Evaluate trained lt.exe.p without overwriting lpap!
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def score_first6(d: Path, te_s, te_e, va_s, va_e, ex_s, ex_e):
    trs, vas, tes = [], [], []
    for i in range(1, 7):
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
    return {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr": trs, "val": vas, "te": tes, "dlod": dlod_r, "dir": str(d),
    }


def run_job(args):
    tag, leg_specs, ltep_init, homotopy, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    p = json.loads(json.dumps(cold_p))
    p["ltep"] = list(ltep_init)
    p["harm"] = list(MOD_HARM)
    d = OUT_DIR / f"{tag}_{te_s}"
    eval_only = os.environ.get("EVAL_ONLY", "0") == "1"
    run_single(d, leg_specs, p, ex_s, ex_e, homotopy=homotopy, eval_only=eval_only)
    sc = score_first6(d, te_s, te_e, va_s, va_e, ex_s, ex_e)
    sc.update({"tag": tag, "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e})
    return sc


def stitch_legs(dirs_by_dec):
    stitched = {}
    for i, (ln, _, _) in enumerate(LEGS_6, 1):
        ts, ms, os_ = [], [], []
        for te_s, te_e, d_str in sorted(dirs_by_dec):
            if te_s < 1890:
                continue
            a = np.loadtxt(Path(d_str) / f"lte_results.{i}.csv", delimiter=",")
            ok = (a[:, 2] != 0.0) & (a[:, 0] >= te_s) & (a[:, 0] < te_e)
            ts.append(a[ok, 0]); ms.append(a[ok, 1]); os_.append(a[ok, 2])
        tc, mc, oc = np.concatenate(ts), np.concatenate(ms), np.concatenate(os_)
        stitched[ln] = round(float(np.corrcoef(mc, oc)[0, 1]), 4)
    return stitched


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT_DIR / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    cold_p = json.loads(COLD_SEED.read_text())
    jobs = []
    # Arm A: MZI_HOMO_CAL (blind [0.314, 0.788], DLOD_REF=FALSE, REFINE_HOMOTOPY=TRUE)
    for dec in DECADES:
        jobs.append(("MZI_HOMO_CAL", LEGS_6, [0.314, 0.788], True, dec, cold_p))
    # Arm B: PATH1_FRINGE (k1=0.30, k2 in {0.74, 0.78, 0.82, 0.86, 0.90}, DLOD_REF=FALSE)
    for k2 in FRINGE_K2:
        for dec in DECADES:
            jobs.append((f"P1_k2_{k2:.2f}", LEGS_6, [0.30, k2], False, dec, cold_p))
    # Arm C: PATH2_7LEG_GULF (7 legs + GULF, low-winding [0.20, -0.05], DLOD_REF=FALSE)
    for dec in DECADES:
        jobs.append(("P2_7LEG_GULF", LEGS_7, [0.20, -0.05], False, dec, cold_p))

    print(f"Launching {len(jobs)} jobs (DLOD_REF=FALSE locked ON!) across 14 workers...")
    by_tag = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for res in ex.map(run_job, jobs):
            by_tag.setdefault(res["tag"], []).append(res)
    for k in by_tag:
        by_tag[k].sort(key=lambda r: r["te_s"])

    print(f"\nFinished all {len(jobs)} jobs in {time.time() - t0:.1f}s!\n")

    # Assemble Arm B (Path 1) VAL-selected TVT + best fixed sheet + 5-sheet ensemble
    p1_tvt_rows = []
    p1_tvt_dirs = []
    for idx_d, dec in enumerate(DECADES):
        cands = [by_tag[f"P1_k2_{k2:.2f}"][idx_d] for k2 in FRINGE_K2]
        best = max(cands, key=lambda c: c["mean_val"])
        p1_tvt_rows.append(best)
        p1_tvt_dirs.append((best["te_s"], best["te_e"], best["dir"]))

    # Load Cold Neutral & Warm benchmarks
    cj = json.loads(COLD_JSON.read_text())
    cold_te_list = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    cold_mean = float(np.mean(cold_te_list))
    cold_pos = sum(1 for v in cold_te_list if v > 0)

    wj = json.loads(WARM_JSON.read_text())["PAC5_IODE"]
    warm_te_list = [float(r["modest"]["mean_test"]) for r in wj]
    warm_mean = float(np.mean(warm_te_list))

    print("=== 14-Decade 6-Leg Sealed OOS Redo (DLOD_REF=FALSE Locked ON!) ===")
    summary = {
        "COLD_NEUTRAL_L2": {"mean_te": round(cold_mean, 4), "pos": f"{cold_pos}/14", "pct_warm": round(100 * cold_mean / warm_mean, 1)},
        "WARM_BENCH": {"mean_te": round(warm_mean, 4), "pos": "14/14"},
    }
    print(f"  {'COLD_NEUTRAL (ref)':22s}: TE={cold_mean:+.4f} ({cold_pos}/14, {100*cold_mean/warm_mean:.1f}% of warm)")

    for label, rows in [
        ("ArmA_MZI_HOMO_CAL", by_tag["MZI_HOMO_CAL"]),
        ("ArmB_PATH1_TVT", p1_tvt_rows),
        ("ArmC_PATH2_7LEG_GULF", by_tag["P2_7LEG_GULF"]),
    ] + [(f"  P1_fixed_k2={k2:.2f}", by_tag[f"P1_k2_{k2:.2f}"]) for k2 in FRINGE_K2]:
        mtr = float(np.mean([r["mean_tr"] for r in rows]))
        mte = float(np.mean([r["mean_te"] for r in rows]))
        npos = sum(1 for r in rows if r["mean_te"] > 0)
        mdlod = float(np.mean([r["dlod"] for r in rows]))
        st = stitch_legs([(r["te_s"], r["te_e"], r["dir"]) for r in rows])
        summary[label.strip()] = {
            "mean_tr": round(mtr, 4), "mean_te": round(mte, 4), "pos": f"{npos}/14",
            "pct_warm": round(100 * mte / warm_mean, 1), "dlod": round(mdlod, 4),
            "stitched_1890_2020": st,
        }
        print(
            f"  {label:22s}: TR={mtr:+.4f} TE={mte:+.4f} ({npos:2d}/14, {100*mte/warm_mean:5.1f}% of warm) | "
            f"dLOD={mdlod:.4f} | N34_st={st['NINO34']:+.3f}, N4_st={st['NINO4']:+.3f}, IODE_st={st['IODE']:+.3f}"
        )

    print(f"  {'WARM_BENCH (ref)':22s}: TE={warm_mean:+.4f} (14/14)")

    (OUT_DIR / "mzi_redo_dlod_cal_results.json").write_text(json.dumps({"summary": summary, "by_tag": by_tag}, indent=2))

    # Summary Figure
    fig, axes = plt.subplots(2, 1, figsize=(14.8, 8.6), dpi=140, facecolor="#060b14")
    fig.subplots_adjust(left=0.065, right=0.97, top=0.88, bottom=0.10, hspace=0.36)
    fig.suptitle(
        "Redo With True dLOD Calibration Locked ON (DLOD_REF=FALSE): Paths 1 & 2 vs. Cold Neutral & Warm Seed",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.955
    )
    sA = summary["ArmA_MZI_HOMO_CAL"]
    sB = summary["ArmB_PATH1_TVT"]
    sC = summary["ArmC_PATH2_7LEG_GULF"]
    fig.text(
        0.5, 0.915,
        f"6-Leg Sealed OOS (14 Decades): Cold={cold_mean:+.3f} | Arm A MZI+Homo={sA['mean_te']:+.3f} (dLOD {sA['dlod']:.3f}) | "
        f"Arm B Path1 Fringe TVT={sB['mean_te']:+.3f} | Arm C Path2 7-Leg+GULF={sC['mean_te']:+.3f} ({sC['pos']}) | Warm={warm_mean:+.3f}",
        color="#94a3b8", fontsize=9.0, ha="center"
    )

    ax1 = axes[0]; ax1.set_facecolor("#0b1324")
    decs = [f"{d[0]}-{d[1]}" for d in DECADES]
    x = np.arange(len(decs)); w = 0.20
    ax1.bar(x - 1.5*w, cold_te_list, width=w, color="#64748b", alpha=0.8, label=f"Cold Neutral ({cold_mean:+.3f})")
    ax1.bar(x - 0.5*w, [r["mean_te"] for r in p1_tvt_rows], width=w, color="#fb923c", alpha=0.9, label=f"Path 1 Fringe TVT ({sB['mean_te']:+.3f})")
    ax1.bar(x + 0.5*w, [r["mean_te"] for r in by_tag["P2_7LEG_GULF"]], width=w, color="#34d399", alpha=0.95, label=f"Path 2 7-Leg + GULF ({sC['mean_te']:+.3f})")
    ax1.bar(x + 1.5*w, warm_te_list, width=w, color="#38bdf8", alpha=0.75, label=f"Warm PAC5+IODE ({warm_mean:+.3f})")
    ax1.axhline(0, color="#475569", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(decs, rotation=30, ha="right", color="#cbd5e1", fontsize=8.4)
    ax1.set_ylabel("6-Leg Mean OOS CC", color="#e2e8f0", fontsize=9.5)
    ax1.set_title("(A) 14-Decade Rolling 10-Yr Sealed OOS Across All Arms (DLOD_REF=FALSE)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    ax1.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax1.legend(loc="lower right", ncol=4, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)
    for sp in ax1.spines.values(): sp.set_color("#334155")

    ax2 = axes[1]; ax2.set_facecolor("#0b1324")
    bar_labels = ["Cold Neutral\n[0.20,-0.05]", "Arm A\nMZI+Homo\n[0.31,0.79]"] + [f"Path 1\nk2={k2:.2f}" for k2 in FRINGE_K2] + ["Path 1\nVAL-TVT", "Path 2\n7-Leg+GULF", "Warm Seed\nBenchmark"]
    bar_vals = [cold_mean, sA["mean_te"]] + [summary[f"P1_fixed_k2={k2:.2f}"]["mean_te"] for k2 in FRINGE_K2] + [sB["mean_te"], sC["mean_te"], warm_mean]
    bar_cols = ["#64748b", "#f87171"] + ["#fb923c"]*len(FRINGE_K2) + ["#facc15", "#34d399", "#38bdf8"]
    xb = np.arange(len(bar_labels))
    ax2.bar(xb, bar_vals, color=bar_cols, alpha=0.92, edgecolor="#0f172a", width=0.62)
    for i, v in enumerate(bar_vals):
        ax2.text(i, v + (0.008 if v >= 0 else -0.022), f"{v:+.3f}", color="#f8fafc", fontsize=8.0, ha="center", fontweight="bold")
    ax2.axhline(cold_mean, color="#94a3b8", lw=0.8, ls=":", alpha=0.7)
    ax2.axhline(warm_mean, color="#38bdf8", lw=0.9, ls="--", alpha=0.7)
    ax2.axhline(0, color="#475569", lw=0.8)
    ax2.set_xticks(xb); ax2.set_xticklabels(bar_labels, color="#cbd5e1", fontsize=8.0)
    ax2.set_ylabel("14-Decade Mean 6-Leg OOS CC", color="#e2e8f0", fontsize=9.5)
    ax2.set_title("(B) Overall 14-Decade Mean 6-Leg Sealed OOS Comparison (All Cold Arms Use DLOD_REF=FALSE)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    ax2.tick_params(colors="#cbd5e1", labelsize=8.5)
    for sp in ax2.spines.values(): sp.set_color("#334155")

    out_png = OUT_DIR / "mzi_redo_dlod_cal_summary.png"
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
