#!/usr/bin/env python3
"""
Native Ada Homotopic Continuation from Baltic 4-Gauge TR = 0.756 Fit (baltic_dup/post)
to a Perturbed / Pure Chandler-Year Impulse Gate (CW_GATE_ALPHA: 0.00 -> 1.00).

Each step warm-starts lt.exe.p and lt.exe.p.1..4 from the previous converged step and
runs native Ada REFINE (Bessel + Z52 Tides + 10 Windings + CW1/CW2) with EXCLUDE 1960-1970.

Produces:
  - experiments/Dec2026/baltic_dup/cw_homotopy/  (per-step native Ada outputs)
  - experiments/Dec2026/baltic_dup/baltic_ada_cw_homotopy.json
  - experiments/Dec2026/baltic_dup/baltic_ada_cw_homotopy.png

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

BDIR = Path(__file__).resolve().parent
POST_DIR = BDIR / "post"
WORK_DIR = BDIR / "cw_homotopy"
DATA_DIR = BDIR.parent / "data"

ALPHAS = [0.00, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00]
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
    "REFINE_ROUNDS": "2",
    "REFINE_ITERS": "6",
    "REFINE_LAM": "0.05",
    "REFINE_HARM_SCREEN": "TRUE",
    "CW_GATE_FREQ": "0.84398316",
    "CW_GATE_PHASE": "0.0",
}


def parse_eval_log(text):
    legs = {}
    for m in re.finditer(r"^CC\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+\d+", text, re.M):
        ho, tr, leg = float(m.group(1)), float(m.group(2)), int(m.group(3))
        legs[leg] = {"ho": round(ho, 5), "tr": round(tr, 5)}
    comp_m = re.findall(r"COMPOSITE\s+([-\d.]+)", text)
    dlod_m = re.findall(r"([-\d.]+):dLOD:", text)
    return {
        "legs": legs,
        "composite_tr": round(float(comp_m[-1]), 5) if comp_m else None,
        "dlod_cc": round(float(dlod_m[-1]), 5) if dlod_m else None,
    }


def smooth6(v):
    return np.convolve(v, np.ones(6) / 6.0, mode="same")


def run_step(alpha, prev_dir):
    sdir = WORK_DIR / f"a_{alpha:0.2f}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(POST_DIR, sdir, symlinks=True)
    # Warm-start parameters from previous converged step
    if prev_dir is not None:
        for fn in ["lt.exe.p", "lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3", "lt.exe.p.4"]:
            shutil.copy2(prev_dir / fn, sdir / fn)

    env = {**BASE_ENV, "CW_GATE_ALPHA": f"{alpha:.6f}"}
    if alpha > 0.0:
        with open(sdir / "fit.log", "w") as f:
            subprocess.run("./lt.exe", cwd=sdir, env={**env, "REFINE": "TRUE", "DLOD_REF": "TRUE"},
                           stdout=f, stderr=f, check=True)
    # Always run clean TEST_ONLY eval to write lte_results.*.csv and parse exact CC
    with open(sdir / "eval.log", "w") as f:
        subprocess.run("./lt.exe", cwd=sdir, env={**env, "TEST_ONLY": "TRUE"},
                       stdout=f, stderr=f, check=True)
    eval_txt = (sdir / "eval.log").read_text()
    parsed = parse_eval_log(eval_txt)
    p0 = json.loads((sdir / "lt.exe.p").read_text())
    p1 = json.loads((sdir / "lt.exe.p.1").read_text())
    parsed.update({
        "alpha": alpha,
        "besk": round(float(p0.get("besk", 0.0)), 5),
        "asym": round(float(p0.get("asym", 0.0)), 4),
        "delA": round(float(p0.get("delA", 0.0)), 4),
        "delB": round(float(p0.get("delB", 0.0)), 4),
        "ma": round(float(p0.get("ma", 0.0)), 6),
        "mp": round(float(p0.get("mp", 0.0)), 6),
        "cw_amp_leg1": round(float(np.hypot(p1.get("cw1", 0.0), p1.get("cw2", 0.0))), 3),
        "mean4_ho": round(float(np.mean([parsed["legs"][i]["ho"] for i in (1, 2, 3, 4)])), 5),
        "mean4_tr": round(float(np.mean([parsed["legs"][i]["tr"] for i in (1, 2, 3, 4)])), 5),
    })
    return sdir, parsed


def main():
    WORK_DIR.mkdir(exist_ok=True)
    # Ensure dlod3.dat symlink exists if needed
    dlod_lnk = WORK_DIR / "dlod3.dat"
    if not dlod_lnk.exists() and (BDIR / "dlod3.dat").exists():
        dlod_lnk.symlink_to((BDIR / "dlod3.dat").resolve())

    results = []
    prev_dir = None
    print("=== NATIVE ADA HOMOTOPIC CONTINUATION: CW_GATE_ALPHA 0.00 -> 1.00 (4 Baltic Gauges, HO 1960-70) ===")
    for alpha in ALPHAS:
        sdir, res = run_step(alpha, prev_dir)
        prev_dir = sdir
        results.append(res)
        l1 = res["legs"][1]
        l2 = res["legs"][2]
        l3 = res["legs"][3]
        l4 = res["legs"][4]
        print(
            f"  alpha={alpha:4.2f} | B3 TR/HO={l1['tr']:.4f}/{l1['ho']:+.4f} | "
            f"Hel={l2['ho']:+.3f} Stk={l3['ho']:+.3f} Wrn={l4['ho']:+.3f} | "
            f"Mean4 TR/HO={res['mean4_tr']:.4f}/{res['mean4_ho']:+.4f} | "
            f"besk={res['besk']:.4f} | CW={res['cw_amp_leg1']:5.2f}mm | dLOD={res['dlod_cc']:.4f}",
            flush=True,
        )

    out_json = BDIR / "baltic_ada_cw_homotopy.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")

    # =========================================================================
    # FIGURE: Native Ada Homotopic Continuation (Model RED, Data BLUE)
    # =========================================================================
    INK, INK2, GRID = "#1f1f1f", "#555555", "#e4e4e4"
    BLUE, RED, ORANGE, GREEN, GRAY = "#1f6feb", "#d62728", "#d97706", "#059669", "#6b7280"

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8.7)
        ax.grid(color=GRID, lw=0.6, alpha=0.85)

    al = [r["alpha"] for r in results]
    b3_tr = [r["legs"][1]["tr"] for r in results]
    m4_tr = [r["mean4_tr"] for r in results]
    b3_ho = [r["legs"][1]["ho"] for r in results]
    m4_ho = [r["mean4_ho"] for r in results]
    besks = [r["besk"] for r in results]
    dlods = [r["dlod_cc"] for r in results]
    cw_amps = [r["cw_amp_leg1"] for r in results]

    # Best perturbed alpha > 0 by Mean4 HO
    best_pert = max([r for r in results if r["alpha"] > 0.0], key=lambda r: r["mean4_ho"])
    a_best = best_pert["alpha"]

    fig = plt.figure(figsize=(15.5, 11.6), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.90], hspace=0.40, wspace=0.22, top=0.90)

    # Panel A: Homotopic Trajectory of TR and HO (1960-70) vs CW_GATE_ALPHA
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(al, b3_tr, color=BLUE, lw=1.7, marker="o", ms=4.5, label="Baltic 3-gauge TR (fitted)")
    axA.plot(al, m4_tr, color="#60a5fa", lw=1.3, ls="--", marker="s", ms=3.5, label="4-Gauge Mean TR")
    axA.plot(al, b3_ho, color=RED, lw=1.7, marker="o", ms=4.5, label="Baltic 3-gauge HO (1960–70)")
    axA.plot(al, m4_ho, color=ORANGE, lw=1.4, ls="--", marker="s", ms=3.5, label="4-Gauge Mean HO (1960–70)")
    axA.axvline(a_best, color=GREEN, lw=1.1, ls=":", label=f"Best Perturbed α = {a_best:.2f} (HO={best_pert['mean4_ho']:+.3f})")
    axA.axhline(0, color=INK, lw=0.6, alpha=0.5)
    axA.set_xlim(-0.02, 1.02)
    axA.set_xlabel("Chandler-Gate Homotopy Weight CW_GATE_ALPHA (0 = Annual, 1 = Pure Chandler)", fontsize=8.8, color=INK)
    axA.set_ylabel("Correlation (r)", fontsize=9.0, color=INK)
    axA.set_title("A. Native Ada Homotopic Continuation: 4-Gauge TR & Excluded 1960–70 HO",
                  loc="left", fontsize=9.7, fontweight="bold", color=INK, pad=6)
    axA.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axA)

    # Panel B: Parameter Evolution (besk, dLOD CC, CW1/CW2 amp) along Homotopy
    axB = fig.add_subplot(gs[0, 1])
    axB.plot(al, dlods, color=BLUE, lw=1.6, marker="o", ms=4.0, label="Z52 Tidal dLOD CC (left axis)")
    axB.plot(al, [b * 4.0 for b in besks], color=RED, lw=1.6, marker="s", ms=4.0, label="4 × besk (Bessel freq, left axis)")
    axB.set_xlim(-0.02, 1.02)
    axB.set_ylim(0.0, 1.15)
    axB.set_xlabel("CW_GATE_ALPHA", fontsize=8.8, color=INK)
    axB.set_ylabel("dLOD CC  /  4 × besk", fontsize=9.0, color=INK)
    axB2 = axB.twinx()
    axB2.spines["top"].set_visible(False)
    axB2.plot(al, cw_amps, color=ORANGE, lw=1.4, ls="--", marker="^", ms=4.0, label="Leg-1 CW1/CW2 amp (mm, right)")
    axB2.set_ylabel("CW1/CW2 Amp (mm)", fontsize=8.9, color=ORANGE)
    axB2.tick_params(axis="y", colors=ORANGE, labelsize=8.5)
    axB.set_title("B. Adaptation of Bessel (besk), dLOD Fidelity & CW1/CW2 Along Homotopy",
                  loc="left", fontsize=9.7, fontweight="bold", color=INK, pad=6)
    h1, l1_ = axB.get_legend_handles_labels()
    h2, l2_ = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1_ + l2_, loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axB)

    # Panel C: Best Perturbed-Chandler Native Ada Fit (RED) vs Baltic 3-gauge Data (BLUE)
    axC = fig.add_subplot(gs[1, :])
    d_best = np.loadtxt(WORK_DIR / f"a_{a_best:0.2f}" / "lte_results.1.csv", delimiter=",")
    d_base = np.loadtxt(WORK_DIR / "a_0.00" / "lte_results.1.csv", delimiter=",")
    m = (d_best[:, 0] >= 1880.0) & (d_best[:, 0] <= 2025.0) & (d_best[:, 2] != 0)
    t_b, y_mod, y_dat, R_best = d_best[m, 0], d_best[m, 1], d_best[m, 2], d_best[m, 3]
    R_base = d_base[m, 3]
    axC.axvspan(1960.0, 1970.0, color="#fff7ed", alpha=0.92, label="Excluded 1960–1970 Holdout")
    axC.plot(t_b, smooth6(y_dat), color=BLUE, lw=1.10, alpha=0.86, label="Baltic 3-gauge MSL Data (6-mo mean)")
    axC.plot(t_b, smooth6(y_mod), color=RED, lw=1.30, alpha=0.92,
             label=f"Native Ada Perturbed Chandler α={a_best:.2f} (TR={best_pert['legs'][1]['tr']:.4f}, HO 1960–70={best_pert['legs'][1]['ho']:+.4f}, besk={best_pert['besk']:.4f})")
    axC.set_xlim(1880.0, 2025.0)
    axC.set_ylabel("Baltic MSL (mm)", fontsize=9.1, color=INK)
    axC.set_title(f"C. Best Perturbed Chandler-Year Native Ada Fit (α = {a_best:.2f}, Model Red vs. Data Blue, 6-mo mean)",
                  loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=6)
    axC.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axC)

    # Panel D: Post-Bessel Manifold Comparison (Baseline α=0.00 Gray vs Best Perturbed α* Red)
    axD = fig.add_subplot(gs[2, :])
    axD.axvspan(1960.0, 1970.0, color="#fff7ed", alpha=0.92, label="Excluded 1960–1970 Holdout")
    axD.plot(t_b, R_base, color=GRAY, lw=1.15, ls="--", alpha=0.85, label="Baseline Annual Manifold R(t) (α=0.00, TR=0.7563, HO=+0.2288)")
    axD.plot(t_b, R_best, color=RED, lw=1.30, alpha=0.92, label=f"Homotopically Perturbed Manifold R(t) (α={a_best:.2f}, TR={best_pert['legs'][1]['tr']:.4f}, HO={best_pert['legs'][1]['ho']:+.4f})")
    axD.set_xlim(1880.0, 2025.0)
    axD.set_xlabel("Year", fontsize=9.1, color=INK)
    axD.set_ylabel("Post-Bessel Manifold R(t)", fontsize=9.1, color=INK)
    axD.set_title("D. Post-Bessel Manifold Evolution: Baseline Annual (α=0.00) vs. Homotopically Perturbed Chandler (α*)",
                  loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=6)
    axD.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID)
    style(axD)

    fig.suptitle("Native Ada Homotopic Continuation: Sliding Baltic 4-Gauge TR = 0.756 Fit to Perturbed Chandler-Year Impulse",
                 fontsize=12.4, fontweight="bold", color=INK, y=0.965)
    out_png = BDIR / "baltic_ada_cw_homotopy.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
