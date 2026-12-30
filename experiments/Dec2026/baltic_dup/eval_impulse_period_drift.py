#!/usr/bin/env python3
"""
Isolating Slight Drift in the Annual Impulse Period (IMPULSE_FREQ ~ 1.000 +- 0.01 cpy)
======================================================================================
Part 1: Fine Native Ada IMPULSE_FREQ scan [0.992, 1.008] cpy on baltic_dup/post (4 gauges,
        HO 1960-1970) — both frozen-param TEST_ONLY and re-centered REFINE (so delB & lpap
        can adjust for the shifted period!).
Part 2: Rolling 60-year (1880-2025) complex-demodulation phase drift & folded mirror-symmetry
        carrier drift f_c*(t) on Observed Baltic 3-gauge, Stockholm, SOI, and Native Ada Model.

Produces:
  - baltic_impulse_period_drift.png
  - baltic_impulse_period_drift.json

Color convention: Model in RED, Observed Data in BLUE.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_chandler_folded_and_dualgate import folded_spectrum

BDIR = Path(__file__).resolve().parent
POST_DIR = BDIR / "post"
SOI_PATH = BDIR.parent / "soi_xlsm_exact_ada" / "soi_colG.dat"
WORK_DIR = Path("/tmp/baltic_imp_freq_scan")
YR = 365.2422

BASE_ENV = {
    **os.environ,
    "EXCLUDE": "TRUE",
    "TRAIN_START": "1960.0",
    "TRAIN_END": "1970.0",
    "TREND": "TRUE",
    "ACCEL": "TRUE",
    "F9": "1",
    "POLY_N5_RIDGE": "0.5",
    "MATHIEU_ANN": "TRUE",
    "REFINE_ANNF": "TRUE",
    "NUMBER_OF_PROCESSORS": "1",
    "TIMEOUT": "0",
    "REFINE_ROUNDS": "1",
    "REFINE_ITERS": "5",
    "REFINE_LAM": "0.05",
    "REFINE_HARM_SCREEN": "TRUE",
}


def parse_eval(text):
    legs = {}
    for m in re.finditer(r"^CC\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+\d+", text, re.M):
        legs[int(m.group(3))] = {"ho": float(m.group(1)), "tr": float(m.group(2))}
    dlod_m = re.findall(r"([-\d.]+):dLOD:", text)
    return legs, (float(dlod_m[-1]) if dlod_m else 0.0)


def run_ada_freq(freq, do_refine=False):
    sdir = WORK_DIR / f"f_{freq:.5f}_{'ref' if do_refine else 'eval'}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(POST_DIR, sdir, symlinks=True)
    env = {**BASE_ENV, "IMPULSE_FREQ": f"{freq:.7f}", "CW_GATE_ALPHA": "0.0"}
    if do_refine:
        with open(sdir / "fit.log", "w") as f:
            subprocess.run("./lt.exe", cwd=sdir, env={**env, "REFINE": "TRUE", "DLOD_REF": "TRUE"},
                           stdout=f, stderr=f, check=True)
    with open(sdir / "eval.log", "w") as f:
        subprocess.run("./lt.exe", cwd=sdir, env={**env, "TEST_ONLY": "TRUE"},
                       stdout=f, stderr=f, check=True)
    legs, dlod = parse_eval((sdir / "eval.log").read_text())
    p0 = json.loads((sdir / "lt.exe.p").read_text())
    return {
        "freq": round(freq, 6),
        "period_days": round(YR / freq, 3),
        "b3_tr": round(legs[1]["tr"], 5),
        "b3_ho": round(legs[1]["ho"], 5),
        "mean4_tr": round(float(np.mean([legs[i]["tr"] for i in (1, 2, 3, 4)])), 5),
        "mean4_ho": round(float(np.mean([legs[i]["ho"] for i in (1, 2, 3, 4)])), 5),
        "hel_ho": round(legs[2]["ho"], 4),
        "stk_ho": round(legs[3]["ho"], 4),
        "wrn_ho": round(legs[4]["ho"], 4),
        "delB": round(float(p0["delB"]), 4),
        "dlod": round(dlod, 4),
    }


def rolling_drift(tv, yv, win_yr=60.0, step_yr=5.0):
    """Track (1) unwrapped annual phase drift (days) at 1.000 cpy and
    (2) rolling peak mirror-symmetry carrier f_c*(t) in [0.92, 1.08] cpy."""
    df_g = np.linspace(0.05, 0.45, 160)
    fc_g = np.linspace(0.92, 1.08, 81)
    t_centers, ph_rad, fc_peaks, coh_peaks = [], [], [], []
    t0 = tv[0]
    while t0 + win_yr <= tv[-1] + 1e-6:
        m = (tv >= t0) & (tv <= t0 + win_yr)
        tw, yw = tv[m], yv[m]
        if len(tw) >= 400:
            # Complex demodulation at 1.0000 cpy
            yc = yw - np.mean(yw)
            c1 = np.sum(yc * np.exp(-2j * np.pi * 1.0000 * tw))
            ph_rad.append(float(np.angle(c1)))
            cohs = [folded_spectrum(tw, yw, fc, df_g)["coh"] for fc in fc_g]
            idx = int(np.argmax(cohs))
            fc_peaks.append(float(fc_g[idx]))
            coh_peaks.append(float(cohs[idx]))
            t_centers.append(float(t0 + 0.5 * win_yr))
        t0 += step_yr
    ph_unw = np.unwrap(np.array(ph_rad))
    # Convert phase shift (rad) into equivalent calendar-day shift relative to mean
    ph_days = (ph_unw - np.mean(ph_unw)) * (YR / (2.0 * np.pi))
    # Linear slope of phase (days per century) -> implied frequency offset df = -dphi/(2pi*dt)
    tc = np.array(t_centers)
    slope_d_per_yr = float(np.polyfit(tc, ph_days, 1)[0])
    implied_df_cpy = -slope_d_per_yr / YR
    return {
        "t_center": [round(x, 1) for x in tc],
        "phase_days": [round(x, 2) for x in ph_days],
        "fc_peak": [round(x, 4) for x in fc_peaks],
        "coh_peak": [round(x, 3) for x in coh_peaks],
        "phase_slope_days_per_century": round(slope_d_per_yr * 100.0, 2),
        "implied_f_ann_cpy": round(1.0 + implied_df_cpy, 5),
        "implied_period_days": round(YR / (1.0 + implied_df_cpy), 3),
    }


def main():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)
    (WORK_DIR / "dlod3.dat").symlink_to((BDIR / "dlod3.dat").resolve())

    # Part 1A: Fast frozen-param TEST_ONLY scan (17 frequencies around 1.000 cpy)
    freqs_eval = [0.992, 0.994, 0.996, 0.997, 0.998, 0.999, 0.9995, 0.9998,
                  1.0000, 1.0002, 1.0005, 1.001, 1.002, 1.003, 1.004, 1.006, 1.008]
    print("=== 1A. FROZEN-PARAM NATIVE ADA IMPULSE_FREQ SCAN (TEST_ONLY) ===")
    eval_scan = []
    for fq in freqs_eval:
        r = run_ada_freq(fq, do_refine=False)
        eval_scan.append(r)
        print(f"  f={fq:.4f} ({r['period_days']:7.3f} d) | B3 TR/HO={r['b3_tr']:.4f}/{r['b3_ho']:+.4f} | Mean4 TR/HO={r['mean4_tr']:.4f}/{r['mean4_ho']:+.4f}")

    # Part 1B: Re-centered REFINE scan at 7 key frequencies around 1.000 cpy
    freqs_ref = [0.996, 0.998, 0.999, 1.000, 1.001, 1.002, 1.004]
    print("\n=== 1B. RE-CENTERED NATIVE ADA REFINE SCAN (delB + lpap + windings allowed to adjust) ===")
    ref_scan = []
    for fq in freqs_ref:
        r = run_ada_freq(fq, do_refine=(fq != 1.000))
        ref_scan.append(r)
        print(f"  f={fq:.4f} ({r['period_days']:7.3f} d) | B3 TR/HO={r['b3_tr']:.4f}/{r['b3_ho']:+.4f} | "
              f"Mean4 TR/HO={r['mean4_tr']:.4f}/{r['mean4_ho']:+.4f} | delB={r['delB']:+.4f} | dLOD={r['dlod']:.4f}", flush=True)

    # Part 2: Rolling 60-year Phase & Mirror-Carrier Drift Audit
    post1 = np.loadtxt(POST_DIR / "lte_results.1.csv", delimiter=",")
    post3 = np.loadtxt(POST_DIR / "lte_results.3.csv", delimiter=",")
    m1 = (post1[:, 0] >= 1880.0) & (post1[:, 0] <= 2025.0) & (post1[:, 2] != 0)
    m3 = (post3[:, 0] >= 1889.0) & (post3[:, 0] <= 2025.0) & (post3[:, 2] != 0)
    t1, y_b3_mod, y_b3 = post1[m1, 0], post1[m1, 1], post1[m1, 2]
    t3, y_stk = post3[m3, 0], post3[m3, 2]

    soi = np.loadtxt(SOI_PATH)
    ms = (soi[:, 0] >= 1880.0) & (soi[:, 0] <= 2025.0)
    ts, y_soi = soi[ms, 0], soi[ms, 1]

    print("\n=== 2. ROLLING 60-YEAR ANNUAL PHASE & CARRIER DRIFT (1880-2025) ===")
    drifts = {
        "baltic3_data": rolling_drift(t1, y_b3),
        "baltic3_ada_model": rolling_drift(t1, y_b3_mod),
        "stockholm_data": rolling_drift(t3, y_stk),
        "soi_data": rolling_drift(ts, y_soi),
    }
    for nm, dr in drifts.items():
        print(f"  {nm:20s}: phase_drift = {dr['phase_slope_days_per_century']:+6.2f} d/century "
              f"-> implied f_ann = {dr['implied_f_ann_cpy']:.5f} cpy ({dr['implied_period_days']:.3f} d) | "
              f"rolling fc* range = [{min(dr['fc_peak']):.3f}, {max(dr['fc_peak']):.3f}] cpy")

    out = {"eval_scan": eval_scan, "refine_scan": ref_scan, "rolling_drift": drifts}
    (BDIR / "baltic_impulse_period_drift.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 4 Panels — IMPULSE_FREQ Sensitivity (Frozen & Refined) + Rolling Phase/Carrier Drift
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, LBLUE, RED, ORANGE, GRAY = "#1f6feb", "#60a5fa", "#d62728", "#d97706", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.7)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    fig = plt.figure(figsize=(15.5, 10.6), dpi=140)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.22, top=0.89)

    # Panel A: Frozen-Param TEST_ONLY IMPULSE_FREQ Scan (sharpness of annual lock!)
    axA = fig.add_subplot(gs[0, 0])
    fe = [r["freq"] for r in eval_scan]
    axA.axvline(1.000, color=GRAY, lw=1.0, ls="--", label="Exact Tropical Year (1.0000 cpy)")
    axA.plot(fe, [r["b3_tr"] for r in eval_scan], color=BLUE, lw=1.6, marker="o", ms=3.8, label="Baltic 3-gauge TR (frozen params)")
    axA.plot(fe, [r["mean4_ho"] for r in eval_scan], color=RED, lw=1.6, marker="s", ms=3.8, label="4-Gauge Mean HO 1960–70 (frozen)")
    axA.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axA.set_xlabel("IMPULSE_FREQ (cpy)", fontsize=9.0, color=INK)
    axA.set_ylabel("Correlation (r)", fontsize=9.0, color=INK)
    axA.set_title("A. Native Ada Frozen-Param Sensitivity to Annual Impulse Frequency",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axA.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: Re-Centered REFINE IMPULSE_FREQ Scan
    axB = fig.add_subplot(gs[0, 1])
    fr = [r["freq"] for r in ref_scan]
    axB.axvline(1.000, color=GRAY, lw=1.0, ls="--", label="Exact 1.0000 cpy (TR=0.756, HO=+0.218)")
    axB.plot(fr, [r["b3_tr"] for r in ref_scan], color=BLUE, lw=1.7, marker="o", ms=4.5, label="Baltic 3-gauge TR (after REFINE)")
    axB.plot(fr, [r["mean4_tr"] for r in ref_scan], color=LBLUE, lw=1.3, ls="--", marker="^", ms=3.8, label="4-Gauge Mean TR (after REFINE)")
    axB.plot(fr, [r["mean4_ho"] for r in ref_scan], color=RED, lw=1.7, marker="s", ms=4.5, label="4-Gauge Mean HO 1960–70 (after REFINE)")
    axB.plot(fr, [r["b3_ho"] for r in ref_scan], color=ORANGE, lw=1.3, ls=":", marker="d", ms=3.8, label="Baltic 3-gauge HO 1960–70")
    axB.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axB.set_xlabel("IMPULSE_FREQ (cpy)  [0.996 = 366.7 d, 1.004 = 363.8 d]", fontsize=8.8, color=INK)
    axB.set_ylabel("Correlation (r)", fontsize=9.0, color=INK)
    axB.set_title("B. Re-Centered Native Ada REFINE Scan Across IMPULSE_FREQ",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axB.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Rolling 60-yr Annual Phase Drift (Days) — Baltic Data vs Ada Model vs SOI
    axC = fig.add_subplot(gs[1, 0])
    db = drifts["baltic3_data"]
    dm = drifts["baltic3_ada_model"]
    ds = drifts["stockholm_data"]
    dso = drifts["soi_data"]
    axC.plot(db["t_center"], db["phase_days"], color=BLUE, lw=1.7, marker="o", ms=3.5,
             label=f"Observed Baltic 3g ({db['phase_slope_days_per_century']:+.1f} d/cent → {db['implied_f_ann_cpy']:.4f} cpy)")
    axC.plot(ds["t_center"], ds["phase_days"], color=LBLUE, lw=1.3, ls="--",
             label=f"Observed Stockholm ({ds['phase_slope_days_per_century']:+.1f} d/cent → {ds['implied_f_ann_cpy']:.4f} cpy)")
    axC.plot(dm["t_center"], dm["phase_days"], color=RED, lw=1.6, marker="s", ms=3.2,
             label=f"Native Ada baltic_dup ({dm['phase_slope_days_per_century']:+.1f} d/cent → {dm['implied_f_ann_cpy']:.4f} cpy)")
    axC.plot(dso["t_center"], dso["phase_days"], color=ORANGE, lw=1.3, ls="-.",
             label=f"Observed SOI ({dso['phase_slope_days_per_century']:+.1f} d/cent → {dso['implied_f_ann_cpy']:.4f} cpy)")
    axC.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axC.set_xlabel("60-Year Window Center Year", fontsize=9.0, color=INK)
    axC.set_ylabel("Unwrapped Annual Phase Shift (days)", fontsize=9.0, color=INK)
    axC.set_title("C. Rolling 60-Year Annual Phase Drift (Slope = Effective Period Offset)",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axC.legend(loc="best", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: Rolling 60-yr Peak Folded Mirror-Symmetry Carrier f_c*(t) in [0.92, 1.08] cpy
    axD = fig.add_subplot(gs[1, 1])
    axD.axhline(1.000, color=GRAY, lw=1.0, ls="--", label="Exact 1.000 cpy")
    axD.plot(db["t_center"], db["fc_peak"], color=BLUE, lw=1.6, marker="o", ms=3.5, label="Observed Baltic 3g peak f_c*(t)")
    axD.plot(dm["t_center"], dm["fc_peak"], color=RED, lw=1.5, marker="s", ms=3.2, label="Native Ada baltic_dup peak f_c*(t)")
    axD.plot(dso["t_center"], dso["fc_peak"], color=ORANGE, lw=1.35, ls="-.", label="Observed SOI peak f_c*(t)")
    axD.set_ylim(0.915, 1.085)
    axD.set_xlabel("60-Year Window Center Year", fontsize=9.0, color=INK)
    axD.set_ylabel("Peak Mirror-Symmetry Carrier f_c* (cpy)", fontsize=9.0, color=INK)
    axD.set_title("D. Rolling 60-Year Folded Mirror-Symmetry Carrier Drift (0.92–1.08 cpy)",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axD.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    fig.suptitle("Isolating Slight Annual Impulse Period Drift: Native Ada IMPULSE_FREQ Scan & 60-Year Rolling Phase Audit",
                 fontsize=12.4, fontweight="bold", color=INK, y=0.96)
    out_png = BDIR / "baltic_impulse_period_drift.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
