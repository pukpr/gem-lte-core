#!/usr/bin/env python3
"""
Modest-Winding + Equatorial Asymmetry (asym) Mirror-Symmetry Ablation
=====================================================================
Tests whether pairing modest/low windings ([0.20, -0.05] and [0.15, 0.35])
with equatorial semi-annual/impulse-comb asymmetry (asym in {2.0, 4.0, 6.26})
preserves 1.0 cpy conjugate mirror symmetry (avoiding high-winding Bessel
over-modulation) AND improves 14-decade 6-leg sealed OOS over COLD_NEUTRAL (+0.1666).

6 arms x 14 decades = 84 jobs across 14 CPU workers:
  1. LOW_A2_ANC   : ltep=[0.20, -0.05], asym=2.0,  DLOD_REF=TRUE  (anchored dLOD)
  2. LOW_A4_ANC   : ltep=[0.20, -0.05], asym=4.0,  DLOD_REF=TRUE  (anchored dLOD)
  3. LOW_A626_ANC : ltep=[0.20, -0.05], asym=6.26, DLOD_REF=TRUE  (anchored dLOD)
  4. LOW_A626_CAL : ltep=[0.20, -0.05], asym=6.26, DLOD_REF=FALSE (pure dLOD=1.000)
  5. MOD_A4_ANC   : ltep=[0.15,  0.35], asym=4.0,  DLOD_REF=TRUE  (anchored dLOD)
  6. MOD_A626_CAL : ltep=[0.15,  0.35], asym=6.26, DLOD_REF=FALSE (pure dLOD=1.000)
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_mod_asym")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
COLD_JSON = ROOT / "Dec2026/cold_seed_tier1/cold_seed_tier1.json"
WARM_JSON = ROOT / "Dec2026/det_bridge_multi/pac5_iode_rolling10_tvt/pac5_iode_rolling10_tvt.json"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/modest_winding_asym"

LEGS_6 = [
    ("NINO4",  "nino4.dat",  (DATA_DIR / "nino4.dat").resolve()),
    ("NINO34", "nino34.dat", (DATA_DIR / "nino34.dat").resolve()),
    ("NINO3",  "nino3.dat",  (DATA_DIR / "nino3.dat").resolve()),
    ("NINO12", "nino12.dat", (DATA_DIR / "nino12.dat").resolve()),
    ("PDO",    "pdo.dat",    (DATA_DIR / "pdo.dat").resolve()),
    ("IODE",   "iode.dat",   (DATA_DIR / "iode.dat").resolve()),
]
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))

ARMS = [
    ("LOW_A2_ANC",   [0.20, -0.05], 2.0,  "TRUE"),
    ("LOW_A4_ANC",   [0.20, -0.05], 4.0,  "TRUE"),
    ("LOW_A626_ANC", [0.20, -0.05], 6.26, "TRUE"),
    ("LOW_A626_CAL", [0.20, -0.05], 6.26, "FALSE"),
    ("MOD_A4_ANC",   [0.15,  0.35], 4.0,  "TRUE"),
    ("MOD_A626_CAL", [0.15,  0.35], 6.26, "FALSE"),
]


def make_resp():
    return """-FSTART                        0.1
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
LEGS                           6
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def comb_metrics(t, x):
    x = x - np.mean(x)
    win = np.hanning(len(x))
    dt = np.median(np.diff(t))
    freqs = np.fft.rfftfreq(len(x), d=dt)
    X = np.fft.rfft(x * win)
    amp = np.abs(X)
    df_grid = np.linspace(0.08, 0.45, 200)
    lo = np.interp(1.0 - df_grid, freqs, amp)
    hi = np.interp(1.0 + df_grid, freqs, amp)
    r_mir = float(np.corrcoef(lo, hi)[0, 1])
    shift = int(round(1.0 / (freqs[1] - freqs[0])))
    idxs = np.where((freqs >= 0.08) & (freqs <= 0.45))[0]
    X0, Xp, Xm = X[idxs], X[idxs + shift], np.conj(X[shift - idxs])
    coh_p = float(np.abs(np.vdot(X0, Xp)) / (np.linalg.norm(X0) * np.linalg.norm(Xp) + 1e-12))
    coh_m = float(np.abs(np.vdot(X0, Xm)) / (np.linalg.norm(X0) * np.linalg.norm(Xm) + 1e-12))
    return round(r_mir, 4), round(coh_p, 4), round(coh_m, 4)


def run_job(args):
    tag, ltep_init, asym_val, dlod_ref_flag, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    p = json.loads(json.dumps(cold_p))
    p["ltep"] = list(ltep_init)
    p["harm"] = list(MOD_HARM)
    p["asym"] = float(asym_val)

    d = OUT_DIR / f"{tag}_{te_s}"
    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp())
    (d / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(LEGS_6, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p, indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": dlod_ref_flag,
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
    mir_m, mir_f, coh_p, coh_m = 0.0, 0.0, 0.0, 0.0
    for i in range(1, 7):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o, f = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
        tr = (t < ex_s) | (t > ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        trs.append(round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4))
        vas.append(round(float(np.corrcoef(o[va], m[va])[0, 1]), 4))
        tes.append(round(float(np.corrcoef(o[te], m[te])[0, 1]), 4))
        if i == 2:  # NINO3.4 mirror symmetry check
            mir_m, coh_p, coh_m = comb_metrics(t, m)
            mir_f, _, _ = comb_metrics(t, f)
    dc = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    pf = json.loads((d / "lt.exe.p").read_text())
    return tag, te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "dlod": dlod_r,
        "mir_m": mir_m, "mir_f": mir_f, "coh_p": coh_p, "coh_m": coh_m,
        "final_asym": round(float(pf.get("asym", 0.0)), 3),
        "final_ltep": [round(float(v), 4) for v in pf.get("ltep", [])],
        "dir": str(d),
    }


def stitched_legs(dirs_by_dec):
    res = {}
    for leg_i, (name, _, _) in enumerate(LEGS_6, 1):
        oo, mm = [], []
        for te_s, te_e, _, _, _, _ in DECADES:
            a = np.loadtxt(Path(dirs_by_dec[te_s]) / f"lte_results.{leg_i}.csv", delimiter=",")
            ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
            oo.append(a[ok, 2])
            mm.append(a[ok, 1])
        res[name] = round(float(np.corrcoef(np.concatenate(oo), np.concatenate(mm))[0, 1]), 4)
    return res


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    jobs = [(tag, ltep_init, asym_val, dlod_flag, dec, cold_p)
            for tag, ltep_init, asym_val, dlod_flag in ARMS
            for dec in DECADES]

    print(f"Launching {len(jobs)} modest-winding + asym mirror-symmetry jobs across 14 workers...", flush=True)
    by_arm = {tag: {} for tag, _, _, _ in ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for tag, te_s, sc in ex.map(run_job, jobs):
            by_arm[tag][te_s] = sc

    cj = json.loads(COLD_JSON.read_text())
    cold_te = [r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]
    wj = json.loads(WARM_JSON.read_text())
    warm_te = [r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]

    print(f"\nFinished {len(jobs)} jobs in {time.time() - t0:.1f}s!\n")
    print("=== Modest-Winding + Equatorial asym Mirror-Symmetry Ablation (14 Decades, 6-Leg Sealed OOS) ===")
    print(f"  COLD_NEUTRAL (ref) : TE={np.mean(cold_te):+.4f} ({sum(x>0 for x in cold_te)}/14, {100*np.mean(cold_te)/np.mean(warm_te):5.1f}% of warm)")
    summary = {}
    for tag, ltep_init, asym_val, dlod_flag in ARMS:
        rows = [by_arm[tag][d[0]] for d in DECADES]
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        mm_m = float(np.mean([r["mir_m"] for r in rows]))
        mf_m = float(np.mean([r["mir_f"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st = stitched_legs({d[0]: by_arm[tag][d[0]]["dir"] for d in DECADES})
        st_m = float(np.mean(list(st.values())))
        pct = 100.0 * te_m / float(np.mean(warm_te))
        print(f"  {tag:14s} : TR={tr_m:+.4f} VAL={va_m:+.4f} TE={te_m:+.4f} ({pos:2d}/14, {pct:5.1f}%) "
              f"| dLOD={dl_m:.4f} | r_mir(M)={mm_m:+.3f} (F:{mf_m:+.3f}) | st={st_m:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
        summary[tag] = {
            "ltep_init": ltep_init, "asym_init": asym_val, "dlod_ref": dlod_flag,
            "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4), "mean_te": round(te_m, 4),
            "pos_decades": pos, "pct_of_warm": round(pct, 1),
            "mean_dlod": round(dl_m, 4), "mean_mir_m": round(mm_m, 4), "mean_mir_f": round(mf_m, 4),
            "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
            "per_decade": {str(d[0]): by_arm[tag][d[0]] for d in DECADES},
        }
    print(f"  WARM_BENCH (ref)   : TE={np.mean(warm_te):+.4f} (14/14, 100.0% of warm)")

    out_json = ROOT / "Dec2026/enso_mzi_decoder/modest_winding_asym_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    # Quick scatter + bar summary PNG
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
    tags = [t for t, _, _, _ in ARMS]
    tes = [summary[t]["mean_te"] for t in tags]
    mirs = [summary[t]["mean_mir_m"] for t in tags]
    cols = ["#58a6ff", "#79c0ff", "#a5d6ff", "#3fb950", "#d29922", "#f78166"]
    bars = ax1.bar(tags, tes, color=cols, edgecolor="#30363d")
    ax1.axhline(float(np.mean(cold_te)), color="#8b949e", ls="--", lw=1.4, label=f"COLD_NEUTRAL (+{np.mean(cold_te):.3f})")
    ax1.axhline(float(np.mean(warm_te)), color="#39d353", ls=":", lw=1.4, label=f"WARM_BENCH (+{np.mean(warm_te):.3f})")
    for b, v in zip(bars, tes):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:+.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("14-Decade 6-Leg Sealed OOS (Modest Windings + asym)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("6-Leg Mean Sealed OOS CC")
    ax1.tick_params(axis="x", rotation=22)
    ax1.legend(fontsize=8, framealpha=0.3)
    ax1.grid(axis="y", alpha=0.2)

    # Right: Mirror symmetry r_mir(M) vs Sealed OOS (including high-winding reference points!)
    ax2.scatter(mirs, tes, c=cols, s=110, edgecolors="white", lw=0.8, zorder=4)
    for t, xm, yt in zip(tags, mirs, tes):
        ax2.annotate(t, (xm, yt), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    # Add high-winding reference points from earlier runs
    ax2.scatter([0.953, 0.481], [0.1389, 0.0776], c=["#bc8cff", "#ff7b72"], marker="D", s=95, edgecolors="white", zorder=4)
    ax2.annotate("P1_k2=0.90 (A=1)", (0.953, 0.1389), textcoords="offset points", xytext=(-95, -14), fontsize=8, color="#bc8cff")
    ax2.annotate("MZI_090 (A=6.26)", (0.481, 0.0776), textcoords="offset points", xytext=(6, -12), fontsize=8, color="#ff7b72")
    ax2.set_title("1.0 cpy Mirror Symmetry r_mir(M) vs. Sealed OOS", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Model NINO3.4 1.0 cpy Mirror Symmetry r_mir(M)")
    ax2.set_ylabel("6-Leg Mean Sealed OOS CC")
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    out_png = ROOT / "Dec2026/enso_mzi_decoder/modest_winding_asym_summary.png"
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved: {out_json}\nSaved: {out_png}")


if __name__ == "__main__":
    main()
