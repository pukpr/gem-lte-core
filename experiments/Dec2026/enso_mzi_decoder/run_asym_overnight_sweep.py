#!/usr/bin/env python3
"""
Comprehensive Overnight 2-Stage Sweep for Equatorial asym-Based Manifolds
=========================================================================
Explores the 4D cold-start manifold space (100% cold_dlod_z52.p, DLOD_REF=FALSE
pure solid-Earth dLOD calibration locked ON, ZERO warm climate seed):

  Stage 1 (Broad Screen: 120 configs x 4 representative decades {1900,1930,1960,1990} = 480 jobs):
    - Grid A (100 configs):
        asym    in {2.0, 4.0, 6.26, 9.0, 12.0}
        winding in {[0.12,-0.03], [0.20,-0.05], [0.25,0.10], [0.20,0.45], [0.30,0.75]}
        delB    in {0.00, -0.16, -0.33, -0.50}
        (impA=impB=-1.0, besk=0.20)
    - Grid B (20 configs, stronger comb amplitude):
        asym    in {2.0, 4.0, 6.26, 9.0, 12.0}
        delB    in {0.00, -0.16, -0.33, -0.50}
        winding = [0.20, -0.05], impA=impB=-2.5, besk=0.23

  Stage 2 (Full 14-Decade 1880-2020 Verification):
    - Selects Top 12 configs STRICTLY by Stage-1 Validation CC (subject to
      mean TR >= 0.65 and mean dLOD >= 0.95 — ZERO peeking at Sealed Test!).
    - Runs remaining 10 decades for each Top-12 config (120 jobs).
    - Computes full 14-decade 6-leg Sealed OOS, 1890-2020 Stitched OOS,
      1.0 cpy mirror symmetry r_mir(M), and generates summary heatmaps +
      winner 6-leg 1960-1970 holdout plot.

Checkpointed & resumable: skips any job whose lte_results.6.csv already exists.
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_asym_overnight")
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
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder/asym_overnight_sweep"
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/asym_overnight_sweep_results.json"
OUT_PNG = ROOT / "Dec2026/enso_mzi_decoder/asym_overnight_sweep_summary.png"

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
DEC_MAP = {d[0]: d for d in DECADES}
STAGE1_YEARS = [1900, 1930, 1960, 1990]

ASYM_VALS = [2.0, 4.0, 6.26, 9.0, 12.0]
WINDINGS = [
    ("W1_012", [0.12, -0.03]),
    ("W2_020", [0.20, -0.05]),
    ("W3_025", [0.25,  0.10]),
    ("W4_045", [0.20,  0.45]),
    ("W5_075", [0.30,  0.75]),
]
DELB_VALS = [0.00, -0.16, -0.33, -0.50]


def build_configs():
    cfgs = []
    # Grid A: 5 asym x 5 winding x 4 delB = 100 configs (standard cold comb)
    for asym in ASYM_VALS:
        for wtag, ltep in WINDINGS:
            for delB in DELB_VALS:
                cid = f"A{asym:g}_{wtag}_B{abs(delB):.2f}_I10"
                cfgs.append({
                    "id": cid, "grid": "A", "asym": asym, "wtag": wtag,
                    "ltep": ltep, "delB": delB, "imp": -1.0, "besk": 0.20,
                })
    # Grid B: 5 asym x 4 delB = 20 configs (stronger comb amplitude at W2_020)
    for asym in ASYM_VALS:
        for delB in DELB_VALS:
            cid = f"A{asym:g}_W2_020_B{abs(delB):.2f}_I25"
            cfgs.append({
                "id": cid, "grid": "B", "asym": asym, "wtag": "W2_020",
                "ltep": [0.20, -0.05], "delB": delB, "imp": -2.5, "besk": 0.23,
            })
    return cfgs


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


def comb_mirror(t, x):
    x = x - np.mean(x)
    win = np.hanning(len(x))
    dt = np.median(np.diff(t))
    freqs = np.fft.rfftfreq(len(x), d=dt)
    amp = np.abs(np.fft.rfft(x * win))
    df_grid = np.linspace(0.08, 0.45, 200)
    lo = np.interp(1.0 - df_grid, freqs, amp)
    hi = np.interp(1.0 + df_grid, freqs, amp)
    return round(float(np.corrcoef(lo, hi)[0, 1]), 4)


def run_job(args):
    cfg, dec, cold_p = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    d = OUT_DIR / f"{cfg['id']}_{te_s}"
    done_marker = d / "lte_results.6.csv"
    dlod_csv = d / "dlod_compare.csv"

    if not (done_marker.exists() and dlod_csv.exists() and done_marker.stat().st_size > 20000):
        p = json.loads(json.dumps(cold_p))
        p["ltep"] = list(cfg["ltep"])
        p["harm"] = list(MOD_HARM)
        p["asym"] = float(cfg["asym"])
        p["delB"] = float(cfg["delB"])
        p["impA"] = float(cfg["imp"])
        p["impB"] = float(cfg["imp"])
        p["besk"] = float(cfg["besk"])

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
    mir_m = 0.0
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
        if i == 2:
            mir_m = comb_mirror(t, m)
    dc = np.loadtxt(dlod_csv, delimiter=",", skiprows=1)
    dlod_r = round(float(np.corrcoef(dc[:, 1], dc[:, 2])[0, 1]), 4)
    return cfg["id"], te_s, {
        "mean_tr": round(float(np.mean(trs)), 4),
        "mean_val": round(float(np.mean(vas)), 4),
        "mean_te": round(float(np.mean(tes)), 4),
        "tr_legs": trs, "te_legs": tes,
        "dlod": dlod_r, "mir_m": mir_m, "dir": str(d),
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


def make_summary_plot(cfgs, s1_agg, s2_summary, cold_mean, warm_mean):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")

    # Panel A: Heatmap of Stage-1 Val CC over (asym x winding), max over delB (Grid A)
    wtags = [w[0] for w in WINDINGS]
    mat_aw = np.full((len(ASYM_VALS), len(wtags)), np.nan)
    for r, asym in enumerate(ASYM_VALS):
        for c, wt in enumerate(wtags):
            vals = [s1_agg[f"A{asym:g}_{wt}_B{abs(db):.2f}_I10"]["s1_val"] for db in DELB_VALS]
            mat_aw[r, c] = max(vals)
    im1 = axes[0].imshow(mat_aw, cmap="viridis", aspect="auto")
    axes[0].set_xticks(range(len(wtags)))
    axes[0].set_xticklabels(wtags, rotation=20, fontsize=8.5)
    axes[0].set_yticks(range(len(ASYM_VALS)))
    axes[0].set_yticklabels([f"asym={a:g}" for a in ASYM_VALS], fontsize=8.5)
    axes[0].set_title("(A) Stage-1 Best Val CC: asym × Winding", fontsize=10.5, fontweight="bold")
    for r in range(len(ASYM_VALS)):
        for c in range(len(wtags)):
            axes[0].text(c, r, f"{mat_aw[r, c]:+.3f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: Heatmap of Stage-1 Val CC over (asym x delB), max over winding (Grid A)
    mat_ab = np.full((len(ASYM_VALS), len(DELB_VALS)), np.nan)
    for r, asym in enumerate(ASYM_VALS):
        for c, db in enumerate(DELB_VALS):
            vals = [s1_agg[f"A{asym:g}_{wt}_B{abs(db):.2f}_I10"]["s1_val"] for wt in wtags]
            mat_ab[r, c] = max(vals)
    im2 = axes[1].imshow(mat_ab, cmap="plasma", aspect="auto")
    axes[1].set_xticks(range(len(DELB_VALS)))
    axes[1].set_xticklabels([f"delB={d:+.2f}" for d in DELB_VALS], fontsize=8.5)
    axes[1].set_yticks(range(len(ASYM_VALS)))
    axes[1].set_yticklabels([f"asym={a:g}" for a in ASYM_VALS], fontsize=8.5)
    axes[1].set_title("(B) Stage-1 Best Val CC: asym × delB", fontsize=10.5, fontweight="bold")
    for r in range(len(ASYM_VALS)):
        for c in range(len(DELB_VALS)):
            axes[1].text(c, r, f"{mat_ab[r, c]:+.3f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel C: Stage-2 Full 14-Decade Sealed OOS Leaderboard (Top 12)
    ranked = sorted(s2_summary.items(), key=lambda kv: kv[1]["mean_te14"], reverse=True)
    labels = [k for k, _ in ranked]
    vals = [v["mean_te14"] for _, v in ranked]
    y_pos = np.arange(len(labels))
    cols = ["#3fb950" if v >= cold_mean else "#58a6ff" if v >= 0.139 else "#8b949e" for v in vals]
    axes[2].barh(y_pos, vals, color=cols, edgecolor="#30363d")
    axes[2].invert_yaxis()
    axes[2].axvline(cold_mean, color="#d29922", ls="--", lw=1.3, label=f"COLD_NEUTRAL (+{cold_mean:.3f})")
    axes[2].axvline(warm_mean, color="#39d353", ls=":", lw=1.3, label=f"WARM_BENCH (+{warm_mean:.3f})")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels, fontsize=7.8)
    axes[2].set_xlabel("14-Decade 6-Leg Mean Sealed OOS CC")
    axes[2].set_title("(C) Stage-2 Top-12 Full 14-Decade OOS", fontsize=10.5, fontweight="bold")
    for yp, v in zip(y_pos, vals):
        axes[2].text(v + 0.004, yp, f"{v:+.3f}", va="center", fontsize=7.8, fontweight="bold")
    axes[2].legend(fontsize=7.8, loc="lower right", framealpha=0.4)
    axes[2].grid(axis="x", alpha=0.2)

    fig.suptitle("Overnight 2-Stage Equatorial asym Manifold Sweep (Pure dLOD: DLOD_REF=FALSE)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod3_link = OUT_DIR / "dlod3.dat"
    if not dlod3_link.exists():
        dlod3_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    cold_p = json.loads(COLD_SEED.read_text())

    cfgs = build_configs()
    cfg_map = {c["id"]: c for c in cfgs}
    print(f"=== STAGE 1: Screening {len(cfgs)} configs x 4 folds ({len(cfgs)*4} jobs) with DLOD_REF=FALSE ===", flush=True)

    s1_jobs = [(c, DEC_MAP[yr], cold_p) for c in cfgs for yr in STAGE1_YEARS]
    s1_raw = {c["id"]: {} for c in cfgs}
    done_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for cid, yr, sc in ex.map(run_job, s1_jobs):
            s1_raw[cid][yr] = sc
            done_cnt += 1
            if done_cnt % 40 == 0 or done_cnt == len(s1_jobs):
                print(f"  Stage 1 progress: {done_cnt}/{len(s1_jobs)} jobs ({(time.time()-t0)/60:.1f} min)", flush=True)

    s1_agg = {}
    for c in cfgs:
        cid = c["id"]
        rows = [s1_raw[cid][yr] for yr in STAGE1_YEARS]
        s1_agg[cid] = {
            **c,
            "s1_tr": round(float(np.mean([r["mean_tr"] for r in rows])), 4),
            "s1_val": round(float(np.mean([r["mean_val"] for r in rows])), 4),
            "s1_te": round(float(np.mean([r["mean_te"] for r in rows])), 4),
            "s1_dlod": round(float(np.mean([r["dlod"] for r in rows])), 4),
            "s1_mir": round(float(np.mean([r["mir_m"] for r in rows])), 4),
        }

    # Checkpoint Stage 1
    OUT_JSON.write_text(json.dumps({"stage1": s1_agg, "stage2": {}}, indent=2) + "\n")

    # Select Top 12 STRICTLY by Stage-1 Validation CC (with TR >= 0.65 and dLOD >= 0.95)
    eligible = [v for v in s1_agg.values() if v["s1_tr"] >= 0.65 and v["s1_dlod"] >= 0.95]
    eligible.sort(key=lambda v: v["s1_val"], reverse=True)
    top12_ids = [v["id"] for v in eligible[:12]]
    # Always include LOW_A626_CAL baseline (A6.26_W2_020_B0.00_I10) for reference
    base_id = "A6.26_W2_020_B0.00_I10"
    if base_id not in top12_ids and base_id in cfg_map:
        top12_ids[-1] = base_id

    print("\n=== STAGE 1 TOP 12 (Selected STRICTLY by Val CC, TR >= 0.65, dLOD >= 0.95) ===", flush=True)
    for rank, cid in enumerate(top12_ids, 1):
        v = s1_agg[cid]
        print(f"  #{rank:2d} {cid:26s}: s1_TR={v['s1_tr']:+.4f} s1_VAL={v['s1_val']:+.4f} "
              f"(s1_TE={v['s1_te']:+.4f}) dLOD={v['s1_dlod']:.4f} r_mir={v['s1_mir']:+.3f}", flush=True)

    # Stage 2: Run remaining 10 decades for Top 12
    rem_years = [d[0] for d in DECADES if d[0] not in STAGE1_YEARS]
    s2_jobs = [(cfg_map[cid], DEC_MAP[yr], cold_p) for cid in top12_ids for yr in rem_years]
    print(f"\n=== STAGE 2: Full 14-Decade Verification of Top {len(top12_ids)} ({len(s2_jobs)} remaining jobs) ===", flush=True)

    s2_raw = {cid: dict(s1_raw[cid]) for cid in top12_ids}
    done2 = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for cid, yr, sc in ex.map(run_job, s2_jobs):
            s2_raw[cid][yr] = sc
            done2 += 1
            if done2 % 20 == 0 or done2 == len(s2_jobs):
                print(f"  Stage 2 progress: {done2}/{len(s2_jobs)} jobs ({(time.time()-t0)/60:.1f} min total)", flush=True)

    cj = json.loads(COLD_JSON.read_text())
    cold_mean = float(np.mean([r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]))
    wj = json.loads(WARM_JSON.read_text())
    warm_mean = float(np.mean([r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]))

    s2_summary = {}
    for cid in top12_ids:
        rows = [s2_raw[cid][d[0]] for d in DECADES]
        te14 = float(np.mean([r["mean_te"] for r in rows]))
        tr14 = float(np.mean([r["mean_tr"] for r in rows]))
        va14 = float(np.mean([r["mean_val"] for r in rows]))
        dl14 = float(np.mean([r["dlod"] for r in rows]))
        mr14 = float(np.mean([r["mir_m"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st = stitched_legs({d[0]: s2_raw[cid][d[0]]["dir"] for d in DECADES})
        st_m = float(np.mean(list(st.values())))
        s2_summary[cid] = {
            **cfg_map[cid],
            "mean_tr14": round(tr14, 4), "mean_val14": round(va14, 4),
            "mean_te14": round(te14, 4), "pos_decades": pos,
            "pct_of_warm": round(100.0 * te14 / warm_mean, 1),
            "mean_dlod14": round(dl14, 4), "mean_mir14": round(mr14, 4),
            "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
            "per_decade": {str(d[0]): s2_raw[cid][d[0]] for d in DECADES},
        }

    print(f"\n=== FINAL STAGE-2 LEADERBOARD (14 Decades, 6-Leg Sealed OOS, DLOD_REF=FALSE) ===")
    print(f"  COLD_NEUTRAL (ref) : TE={cold_mean:+.4f} (12/14, {100*cold_mean/warm_mean:5.1f}% of warm)")
    for cid, v in sorted(s2_summary.items(), key=lambda kv: kv[1]["mean_te14"], reverse=True):
        st = v["stitched_per_leg"]
        print(f"  {cid:26s}: TR={v['mean_tr14']:+.4f} VAL={v['mean_val14']:+.4f} TE={v['mean_te14']:+.4f} "
              f"({v['pos_decades']:2d}/14, {v['pct_of_warm']:5.1f}%) | dLOD={v['mean_dlod14']:.4f} r_mir={v['mean_mir14']:+.3f} "
              f"| st={v['stitched_mean']:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
    print(f"  WARM_BENCH (ref)   : TE={warm_mean:+.4f} (14/14, 100.0% of warm)")
    print(f"Total elapsed: {(time.time()-t0)/60:.1f} min")

    OUT_JSON.write_text(json.dumps({"stage1": s1_agg, "stage2": s2_summary}, indent=2) + "\n")
    make_summary_plot(cfgs, s1_agg, s2_summary, cold_mean, warm_mean)
    print(f"Saved: {OUT_JSON}\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
