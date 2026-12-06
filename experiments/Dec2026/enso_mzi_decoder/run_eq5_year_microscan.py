#!/usr/bin/env python3
"""
Fine-Resolution YEAR Resonance Micro-Scan on EQ5_A626_CAL (Pure dLOD)
=====================================================================
Scans 6 fine-resolution YEAR points tightly bracketing 0.00405305:
  {0.0030, 0.0035, 0.0038, 0.0043, 0.0046, 0.0050} (84 jobs across 14 workers)
Merges with the 5 coarse points {0.0000, 0.0020, 0.00405305, 0.0078, 0.01417}
and renders a clean white-background 11-point YEAR resonance curve PNG.
"""

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_year_micro")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import run_atlantic_mzi_cold_eval as atl
import run_eq5_pure_cold_eval as eq5
import run_eq5_year_finetune as eyf

ROOT = eq5.ROOT
OUT_JSON = ROOT / "Dec2026/enso_mzi_decoder/eq5_year_microscan_results.json"
OUT_PNG = ROOT / "Dec2026/enso_mzi_decoder/eq5_year_resonance_curve.png"

MICRO_GRID = [
    ("Y_0.0030", 0.00300000),
    ("Y_0.0035", 0.00350000),
    ("Y_0.0038", 0.00380000),
    ("Y_0.0043", 0.00430000),
    ("Y_0.0046", 0.00460000),
    ("Y_0.0050", 0.00500000),
]


def main():
    t0 = time.time()
    eyf.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cold_p = json.loads(eq5.COLD_SEED.read_text())

    jobs = [(ytag, yval, dec, cold_p) for ytag, yval in MICRO_GRID for dec in eq5.DECADES]
    print(f"Launching {len(jobs)} fine-resolution YEAR micro-scan jobs across 14 workers...", flush=True)
    raw = {yt: {} for yt, _ in MICRO_GRID}
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for ytag, te_s, sc in ex.map(eyf.run_job, jobs):
            raw[ytag][te_s] = sc

    # Merge with coarse results
    merged = json.loads(eyf.OUT_JSON.read_text())
    for ytag, yval in MICRO_GRID:
        rows = [raw[ytag][d[0]] for d in eq5.DECADES]
        tr_m = float(np.mean([r["mean_tr"] for r in rows]))
        va_m = float(np.mean([r["mean_val"] for r in rows]))
        te_m = float(np.mean([r["mean_te"] for r in rows]))
        dl_m = float(np.mean([r["dlod"] for r in rows]))
        cm_m = float(np.mean([r["coh_m"] for r in rows]))
        rl_m = float(np.mean([r["r_log_mir"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st_legs = {}
        for li, (lname, _, _) in enumerate(eq5.LEGS_5, 1):
            oo, mm = [], []
            for te_s, te_e, _, _, _, _ in eq5.DECADES:
                a = np.loadtxt(Path(raw[ytag][te_s]["dir"]) / f"lte_results.{li}.csv", delimiter=",")
                ok = (a[:, 0] >= te_s) & (a[:, 0] < te_e) & (a[:, 2] != 0.0)
                oo.append(a[ok, 2]); mm.append(a[ok, 1])
            r_st, z_st, p_st = atl.fft_zscore(np.concatenate(oo), np.concatenate(mm), n_surr=200, seed=500 + li)
            st_legs[lname] = {"r": r_st, "z": z_st, "p": p_st}
        st_mean = round(float(np.mean([v["r"] for v in st_legs.values()])), 4)
        z_mean = round(float(np.mean([v["z"] for v in st_legs.values()])), 2)
        merged[ytag] = {
            "year_val": yval, "mean_tr": round(tr_m, 4), "mean_val": round(va_m, 4),
            "mean_te": round(te_m, 4), "pos_decades": pos, "mean_dlod": round(dl_m, 4),
            "mean_coh_m": round(cm_m, 3), "mean_log_mir_r": round(rl_m, 3),
            "stitched_mean": st_mean, "mean_z": z_mean, "stitched_per_leg": st_legs,
        }

    ordered = sorted(merged.items(), key=lambda kv: kv[1]["year_val"])
    print(f"\nFinished micro-scan in {(time.time()-t0)/60:.1f} min!\n")
    print("=== Complete 11-Point YEAR Resonance Scan on EQ5_A626_CAL (Pure dLOD: DLOD_REF=FALSE) ===")
    for k, v in ordered:
        n34 = v["stitched_per_leg"]["NINO34"]
        iode = v["stitched_per_leg"]["IODE"]
        print(f"  {k:14s} (YEAR={v['year_val']:.5f}): TR={v['mean_tr']:+.4f} VAL={v['mean_val']:+.4f} "
              f"TE={v['mean_te']:+.4f} ({v['pos_decades']:2d}/14) | dLOD={v['mean_dlod']:.4f} "
              f"| st={v['stitched_mean']:+.4f} (Z̄={v['mean_z']:+.2f}σ) | N34={n34['r']:+.3f}({n34['z']:+.1f}σ) IODE={iode['r']:+.3f}")

    OUT_JSON.write_text(json.dumps(dict(ordered), indent=2) + "\n")

    # White-background resonance curve figure
    plt.rcdefaults()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), facecolor="white")
    ys = np.array([v["year_val"] for _, v in ordered])
    tes = np.array([v["mean_te"] for _, v in ordered])
    sts = np.array([v["stitched_mean"] for _, v in ordered])
    n34s = np.array([v["stitched_per_leg"]["NINO34"]["r"] for _, v in ordered])
    zs = np.array([v["mean_z"] for _, v in ordered])

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.axvline(0.00405305, color="#e74c3c", ls="--", lw=1.1, alpha=0.75, label="YEAR = 0.00405305")
        ax.axhline(0.0, color="#bdc3c7", lw=0.7)
        ax.grid(True, ls=":", lw=0.6, color="#cccccc")

    ax1.plot(ys * 1000, tes, "o-", color="#d95319", lw=1.8, ms=6.5, label="14-Dec Mean Sealed OOS")
    ax1.plot(ys * 1000, sts, "s-", color="#1f77b4", lw=1.8, ms=6.0, label="140-Yr Stitched 5-Leg OOS")
    ax1.plot(ys * 1000, n34s, "^--", color="#2c3e50", lw=1.3, ms=5.5, label="NINO3.4 Stitched OOS")
    ax1.set_xlabel("YEAR Offset × 10³ (days/yr above 365.2422 d)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Out-of-Sample Correlation (r)", fontsize=10)
    ax1.set_title("(A) Full YEAR Resonance Profile (0.0000 – 0.0142)", loc="left", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel B: Zoomed micro-scan [0.0020 .. 0.0078] with Mean FFT Z-score
    zm = (ys >= 0.0018) & (ys <= 0.0080)
    ax2.plot(ys[zm] * 1000, zs[zm], "D-", color="#8e44ad", lw=2.0, ms=7.0, label="5-Leg Mean FFT Z-Score (σ)")
    ax2.axhline(2.0, color="#27ae60", ls=":", lw=1.1, label="2σ threshold")
    for x, z, t_ in zip(ys[zm] * 1000, zs[zm], tes[zm]):
        ax2.annotate(f"{z:+.2f}σ\n({t_:+.3f})", (x, z), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=7.8, fontweight="bold", color="#222222")
    ax2.set_xlabel("YEAR Offset × 10³ (days/yr above 365.2422 d)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("5-Leg Mean 200-Surrogate FFT Z-Score (σ)", fontsize=10)
    ax2.set_title("(B) Micro-Scan Zoom (0.0020 – 0.0078): Resonance Width", loc="left", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("EQ5_A626_CAL (Pure dLOD Cold-Start): YEAR Aliasing Resonance Micro-Scan",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    print(f"Saved: {OUT_JSON}\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
