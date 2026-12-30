#!/usr/bin/env python3
"""
Ultra-Fine 1950-Centered Annual Impulse Micro-Drift Scan in Native Ada (baltic_dup/post)
========================================================================================
Uses T_Shifted = 1950.0 + IMPULSE_FREQ * (Time - 1950.0) so 1950 phase is anchored
while testing micro-drifts from +-0.00005 cpy (+-0.018 d/yr, sidereal/anomalistic scale)
up to +-0.0040 cpy (+-1.46 d/yr, +-3.5 months edge-to-edge across 1880-2025).

Produces:
  - baltic_micro_drift_centered.png
  - baltic_micro_drift_centered.json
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

BDIR = Path(__file__).resolve().parent
POST_DIR = BDIR / "post"
WORK_DIR = Path("/tmp/baltic_micro_drift_1950")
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


def run_freq(freq, do_refine=False):
    sdir = WORK_DIR / f"f_{freq:.6f}_{'ref' if do_refine else 'ev'}"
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
    return {
        "freq": round(freq, 6),
        "df_cpy": round(freq - 1.0, 6),
        "period_days": round(YR / freq, 4),
        "edge_shift_days": round((freq - 1.0) * 72.5 * YR, 2),
        "b3_tr": round(legs[1]["tr"], 5),
        "b3_ho": round(legs[1]["ho"], 5),
        "hel_ho": round(legs[2]["ho"], 4),
        "stk_ho": round(legs[3]["ho"], 4),
        "wrn_ho": round(legs[4]["ho"], 4),
        "mean4_tr": round(float(np.mean([legs[i]["tr"] for i in (1, 2, 3, 4)])), 5),
        "mean4_ho": round(float(np.mean([legs[i]["ho"] for i in (1, 2, 3, 4)])), 5),
        "dlod": round(dlod, 4),
    }


def main():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)
    (WORK_DIR / "dlod3.dat").symlink_to((BDIR / "dlod3.dat").resolve())

    # 25 ultra-fine centered frequencies (includes Sidereal 0.999961 & Anomalistic 0.999952)
    dfs = [
        -0.0040, -0.0030, -0.0020, -0.0015, -0.0010, -0.0008, -0.0005, -0.0003,
        -0.0002, -0.0001, -0.000048, -0.000039, 0.0,
        +0.00005, +0.0001, +0.0002, +0.0003, +0.0005, +0.0008, +0.0010, +0.0015,
        +0.0020, +0.0030, +0.0040,
    ]
    print("=== 1950-CENTERED ULTRA-FINE MICRO-DRIFT SCAN (TEST_ONLY, Frozen Params) ===")
    ev_rows = []
    for df in dfs:
        r = run_freq(1.0 + df, do_refine=False)
        ev_rows.append(r)
        print(
            f"  df={df:+.6f} (T={r['period_days']:8.4f} d, edge={r['edge_shift_days']:+6.1f} d) | "
            f"B3 TR/HO={r['b3_tr']:.4f}/{r['b3_ho']:+.4f} | Mean4 TR/HO={r['mean4_tr']:.4f}/{r['mean4_ho']:+.4f}",
            flush=True,
        )

    # Targeted REFINE at 6 micro-drift offsets where month-shifts begin to bite
    ref_dfs = [-0.0020, -0.0010, -0.0005, 0.0, +0.0005, +0.0010, +0.0020]
    print("\n=== 1950-CENTERED MICRO-DRIFT REFINEMENT (REFINE=TRUE) ===")
    ref_rows = []
    for df in ref_dfs:
        r = run_freq(1.0 + df, do_refine=(df != 0.0))
        ref_rows.append(r)
        print(
            f"  df={df:+.6f} (T={r['period_days']:8.4f} d, edge={r['edge_shift_days']:+6.1f} d) | "
            f"B3 TR/HO={r['b3_tr']:.4f}/{r['b3_ho']:+.4f} | Hel={r['hel_ho']:+.3f} Stk={r['stk_ho']:+.3f} Wrn={r['wrn_ho']:+.3f} | "
            f"Mean4 TR/HO={r['mean4_tr']:.4f}/{r['mean4_ho']:+.4f} | dLOD={r['dlod']:.4f}",
            flush=True,
        )

    out = {"eval_scan": ev_rows, "refine_scan": ref_rows}
    (BDIR / "baltic_micro_drift_centered.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 2-Panel Ultra-Fine 1950-Centered Micro-Drift Comparison
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, LBLUE, RED, ORANGE, GRAY = "#1f6feb", "#60a5fa", "#d62728", "#d97706", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.7)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=140)
    fig.subplots_adjust(wspace=0.22, top=0.84)

    # Panel A: Frozen-param 1950-centered scan
    x_ev = [r["df_cpy"] * 1e3 for r in ev_rows]  # in millicycles/yr (1 mcpy = 0.365 d/yr)
    axA.axvline(0.0, color=GRAY, lw=1.0, ls="--", label="Exact Tropical Year (0.0 mcpy = 365.242 d)")
    axA.axvline(-0.039, color=ORANGE, lw=0.9, ls=":", alpha=0.85, label="Sidereal Year (−0.039 mcpy = 365.256 d)")
    axA.plot(x_ev, [r["b3_tr"] for r in ev_rows], color=BLUE, lw=1.7, marker="o", ms=3.8, label="Baltic 3-gauge TR (frozen)")
    axA.plot(x_ev, [r["mean4_tr"] for r in ev_rows], color=LBLUE, lw=1.2, ls="--", label="4-Gauge Mean TR (frozen)")
    axA.plot(x_ev, [r["mean4_ho"] for r in ev_rows], color=RED, lw=1.7, marker="s", ms=3.8, label="4-Gauge Mean HO 1960–70 (frozen)")
    axA.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axA.set_xlabel("Frequency Offset Δf (millicycles/yr)  [+1 mcpy = −0.365 d/yr, +26.5 d edge shift]", fontsize=8.6, color=INK)
    axA.set_ylabel("Correlation (r)", fontsize=9.0, color=INK)
    axA.set_title("A. 1950-Centered Ultra-Fine Scan (Frozen Params, TEST_ONLY)",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axA.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: After REFINE
    x_rf = [r["df_cpy"] * 1e3 for r in ref_rows]
    axB.axvline(0.0, color=GRAY, lw=1.0, ls="--", label="Exact Tropical Year (TR=0.756, Mean4 HO=+0.218)")
    axB.plot(x_rf, [r["b3_tr"] for r in ref_rows], color=BLUE, lw=1.7, marker="o", ms=4.5, label="Baltic 3-gauge TR (after REFINE)")
    axB.plot(x_rf, [r["mean4_tr"] for r in ref_rows], color=LBLUE, lw=1.3, ls="--", marker="^", ms=3.8, label="4-Gauge Mean TR (after REFINE)")
    axB.plot(x_rf, [r["mean4_ho"] for r in ref_rows], color=RED, lw=1.7, marker="s", ms=4.5, label="4-Gauge Mean HO 1960–70 (after REFINE)")
    axB.plot(x_rf, [r["b3_ho"] for r in ref_rows], color=ORANGE, lw=1.3, ls=":", marker="d", ms=3.8, label="Baltic 3-gauge HO 1960–70")
    axB.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axB.set_xlabel("Frequency Offset Δf (millicycles/yr)  [±2 mcpy = ±0.73 d/yr, ±53 d edge shift]", fontsize=8.6, color=INK)
    axB.set_ylabel("Correlation (r)", fontsize=9.0, color=INK)
    axB.set_title("B. 1950-Centered Micro-Drift After Native Ada REFINE",
                  loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    axB.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    fig.suptitle("Ultra-Fine 1950-Centered Annual Impulse Micro-Drift Test on Native Ada baltic_dup (4 Gauges)",
                 fontsize=12.2, fontweight="bold", color=INK, y=0.95)
    out_png = BDIR / "baltic_micro_drift_centered.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
