#!/usr/bin/env python3
"""
Test Question (2): Filter-Opening Continuation (Filtered -> Unfiltered Homotopy!)
Starts on heavily filtered SOI+NINO3.4+PDO (F9 = 6 -> 3 -> 1 -> 0 -> -1), chaining
each stage's converged .p (shared Z52 tidal manifold + windings) into the next
less-filtered stage, strictly holding out 1940-1970 (EXCLUDE=TRUE)!

Also compares:
  - Direct unfiltered (F9 = -1) control from Stage 3I
  - Filter-opening continuation (F9 = 6 -> 3 -> 1 -> 0 -> -1) on EqDwell_G6_FlipNodal (L3_030, L4_050)
    and S1_dLOD_FlipNodal (L2_020, L3_030)
  - Generates manifold_comparison_and_mt_arc.png comparing:
      A. Exact Ada baseline R_SOI(t) vs Cold-Start EqDwell Ada R(t) manifold
      B. The 120.4-yr Mt(9.133d) secular arc before vs after removing Mt
      C. Filter-Opening Continuation ladder (F9 = 6 -> 3 -> 1 -> 0 -> -1) on Blind 1940-1970 CV
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY_DIR = Path(__file__).resolve().parent
DEC_DIR = STUDY_DIR.parent
EXP_DIR = DEC_DIR.parent
ENSO_OPT = EXP_DIR / "Feb2026" / "enso_opt"
DLOD3 = DEC_DIR / "dlod3.dat"
DLOD_REF = DEC_DIR / "baltic_gauges4" / "dlod_ref.dat"
DATA_DIR = DEC_DIR / "data"
SOI_DAT = DEC_DIR / "soi_xlsm_exact_ada" / "soi_colG.dat"
SEED_DIR = STUDY_DIR / "cold_dlod_eqdwell_seeds"
OUT_DIR = STUDY_DIR / "cold_dlod_soi_runs" / "filter_opening_cont"
OUT_PNG = STUDY_DIR / "manifold_comparison_and_mt_arc.png"

from build_dlod_eqdwell_seeds import Z52_SPECS, build_z52_basis, match_lpap_to_z52
from stage3i_deterministic_pareto_homotopy_grid import PAC7_LEGS, make_resp, prep_seed
from tidal_bench import load_ephemeris_grid, integrate_ada_ar2, corr, norm_z

# Use 3-leg core Pacific (SOI, NINO34, PDO) so 4-stage filter ladder runs fast (~60-90s total!)
PAC3_LEGS = [
    ("SOI",    "soi_colG.dat", SOI_DAT),
    ("NINO34", "nino34.dat",   (DATA_DIR / "nino34.dat").resolve()),
    ("PDO",    "pdo.dat",      (DATA_DIR / "pdo.dat").resolve()),
]


def run_filter_ladder(cfg):
    tag, seed_name, zero_mt, ltep, lam, f9_schedule = cfg
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")

    p_init = prep_seed(seed_name, ltep, zero_mt)
    (d / "lt.exe.resp").write_text(make_resp(len(PAC3_LEGS)))
    (d / "lt.exe.p").write_text(json.dumps(p_init, indent=2) + "\n")
    for i, (_, fn, src) in enumerate(PAC3_LEGS, 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p_init, indent=2) + "\n")

    # Also load raw unfiltered SOI for honest unfiltered scoring at every filter stage!
    soi_raw = np.loadtxt(SOI_DAT)
    stage_log = []
    t0 = time.time()

    for s_idx, f9 in enumerate(f9_schedule):
        env = os.environ.copy()
        env.update({
            "EXCLUDE": "TRUE",
            "TRAIN_START": "1940.0",
            "TRAIN_END": "1970.0",
            "TREND": "FALSE",
            "ACCEL": "FALSE",
            "F9": str(f9),
            "WRIDGE": "0.01",
            "POLY_N5_RIDGE": "0.5",
            "MATHIEU_ANN": "TRUE",
            "REFINE_ANNF": "TRUE",
            "PARETO": "TRUE",
            "REFINE": "TRUE",
            "REFINE_PARETO": "TRUE",
            "REFINE_HOMOTOPY": "TRUE",
            "REFINE_ROUNDS": "3",
            "REFINE_ITERS": "8",
            "REFINE_LAM": f"{lam:.4f}",
            "REFINE_ANCHOR_SEED": "TRUE",
            "REFINE_HARM_SCREEN": "TRUE",
            "REFINE_APPLY": "TRUE",
            "NUMBER_OF_PROCESSORS": "1",
            "TIMEOUT": "0",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        # Evaluate current stage on UNFILTERED SOI (F9=-1, TEST_ONLY=TRUE) without modifying .p!
        env_e = env.copy()
        env_e.update({"F9": "-1", "REFINE": "FALSE", "TEST_ONLY": "TRUE"})
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        a1 = np.loadtxt(d / "lte_results.1.csv", delimiter=",")
        mk = (a1[:, 0] >= 1883.66) & (a1[:, 0] <= 2017.46)
        t1, m1, o1, r1 = a1[mk, 0], a1[mk, 1], a1[mk, 2], a1[mk, 3]
        cv = (t1 > 1940.0) & (t1 < 1970.0)
        tr = ~cv
        a2 = np.loadtxt(d / "lte_results.2.csv", delimiter=",")
        mk2 = (a2[:, 0] >= 1883.66) & (a2[:, 0] <= 2017.46)
        cv2 = (a2[mk2, 0] > 1940.0) & (a2[mk2, 0] < 1970.0)
        n34_cv = corr(a2[mk2, 2][cv2], a2[mk2, 1][cv2])

        stage_log.append({
            "f9": f9,
            "soi_tr": round(corr(o1[tr], m1[tr]), 4),
            "soi_cv40": round(corr(o1[cv], m1[cv]), 4),
            "soi_full": round(corr(o1, m1), 4),
            "n34_cv40": round(n34_cv, 4),
        })
        # Note: Ada automatically writes updated lt.exe.p / lt.exe.p.{i} in-place during REFINE_APPLY=TRUE!

    dt = time.time() - t0
    last = stage_log[-1]
    print(f"  [{tag:<34}] ({dt:4.1f}s) Final F9=-1: SOI Tr={last['soi_tr']:.4f} BlindCV={last['soi_cv40']:+.4f} Full={last['soi_full']:.4f} | N34_CV={last['n34_cv40']:+.4f}", flush=True)
    for st in stage_log:
        print(f"      stage F9={st['f9']:>2d} -> Unfilt SOI Tr={st['soi_tr']:.4f}, BlindCV={st['soi_cv40']:+.4f}, Full={st['soi_full']:.4f}", flush=True)
    return tag, {"tag": tag, "elapsed_s": round(dt, 1), "stages": stage_log, "final": last, "dir": str(d)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    ladder = [5, 2, 0, -1]
    direct = [-1]
    jobs = [
        ("EqDwell_L3_Direct_Unfilt",      "EqDwell_G6_FlipNodal", True,  [0.30,  0.25], 0.05, direct),
        ("EqDwell_L3_FilterOpen_5_2_0_m1","EqDwell_G6_FlipNodal", True,  [0.30,  0.25], 0.05, ladder),
        ("EqDwell_L4_Direct_Unfilt",      "EqDwell_G6_FlipNodal", True,  [0.50, -0.15], 0.05, direct),
        ("EqDwell_L4_FilterOpen_5_2_0_m1","EqDwell_G6_FlipNodal", True,  [0.50, -0.15], 0.05, ladder),
        ("FlipDLOD_L2_Direct_Unfilt",     "S1_dLOD_FlipNodal",    False, [0.20, -0.05], 0.25, direct),
        ("FlipDLOD_L2_FilterOpen_5_2_0_m1","S1_dLOD_FlipNodal",   False, [0.20, -0.05], 0.25, ladder),
    ]
    print("Running 6 paired Direct-Unfiltered vs Filter-Opening (F9=5->2->0->-1) jobs in parallel...")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for tag, res in ex.map(run_filter_ladder, jobs):
            results[tag] = res

    (OUT_DIR / "filter_opening_summary.json").write_text(json.dumps(results, indent=2) + "\n")

    # --- Generate 3-Panel Manifold Comparison & Mt Arc Figure ---
    ep = load_ephemeris_grid()
    t_g, O_ada_raw = ep["t"], ep["O_Mf_Ada_raw"]
    R_ada = integrate_ada_ar2(t_g, O_ada_raw, scale_to_ada=False, lag=3)
    m_g = (t_g >= 1883.66) & (t_g <= 2017.46)
    tg = t_g[m_g]
    ra_z = norm_z(R_ada[m_g])

    # Load best cold-start Ada manifold (EqDwell_G6_FlipNodal L4_050 from Stage 3I)
    d_eq = STUDY_DIR / "cold_dlod_soi_runs" / "det_pareto_grid" / "EqDwell_G6_FlipNodal__L4_050__lam05__f9_-1"
    a_eq = np.loadtxt(d_eq / "lte_results.1.csv", delimiter=",")
    mk_e = (a_eq[:, 0] >= 1883.66) & (a_eq[:, 0] <= 2017.46)
    t_eq, r_eq = a_eq[mk_e, 0], a_eq[mk_e, 3]
    # Align sign to R_ada for visual comparison
    r_ada_on_eq = np.interp(t_eq, tg, ra_z)
    sgn_eq = 1.0 if corr(r_eq, r_ada_on_eq) >= 0 else -1.0
    r_eq_z = sgn_eq * norm_z(r_eq)

    # Also build climate-blind EqDwell_G6_FlipNodal WITH vs WITHOUT Mt (9.133d) to show the 120.4-yr arc!
    p_seed = json.loads((SEED_DIR / "EqDwell_G6_FlipNodal.p").read_text())
    S_s, C_s = build_z52_basis(t_g + 6.10 / 365.2422)
    O_with_mt = np.zeros_like(t_g)
    O_no_mt = np.zeros_like(t_g)
    for (j_z, per, amp, ph) in match_lpap_to_z52(p_seed["lpap"]):
        if Z52_SPECS[j_z][5] == 0 and abs(per) < 60.0:
            term = amp * (np.cos(ph) * S_s[:, j_z] + np.sin(ph) * C_s[:, j_z])
            O_with_mt += term
            if Z52_SPECS[j_z][0] not in (6, 7, 10, 42):
                O_no_mt += term
    R_with_mt = integrate_ada_ar2(t_g, norm_z(O_with_mt), scale_to_ada=True, lag=3)[m_g]
    R_no_mt = integrate_ada_ar2(t_g, norm_z(O_no_mt), scale_to_ada=True, lag=3)[m_g]

    fig, axes = plt.subplots(3, 1, figsize=(15.0, 10.5), gridspec_kw={"hspace": 0.40})
    fig.suptitle(
        "Manifold Comparison vs. Exact Ada Baseline, the 120.4-Yr Mt (9.133 d) Alias Arc, & Filter-Opening Continuation",
        fontsize=11.8, fontweight="bold", y=0.97
    )

    # Panel A: Climate-Blind EqDwell_G6_FlipNodal WITH vs WITHOUT Mt(9.133d) vs Exact Ada R_SOI
    ax = axes[0]
    ax.plot(tg, R_ada[m_g], color="#1f5aa6", lw=1.2, alpha=0.90, label=f"Exact Ada Baseline R_SOI (std={R_ada[m_g].std():.2f})")
    ax.plot(tg, R_with_mt, color="#7f7f7f", lw=1.1, ls="--", alpha=0.80,
            label=f"Climate-Blind EqDwell_G6 WITH Mt(9.133d): r(R_Ada)={corr(R_ada[m_g], R_with_mt):+.3f}, std={R_with_mt.std():.2f} (120.4-yr arc!)")
    ax.plot(tg, R_no_mt, color="#d62728", lw=1.2, alpha=0.92,
            label=f"Climate-Blind EqDwell_G6 WITHOUT Mt(9.133d): r(R_Ada)={corr(R_ada[m_g], R_no_mt):+.3f}, std={R_no_mt.std():.2f}")
    ax.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35)
    ax.set_xlim(1883.7, 2017.5)
    ax.set_ylabel("Manifold R(t)")
    ax.set_title("A. Why Removing Mt (9.1330 d) Eliminates the 120.4-Yr Secular Arc: 365.2422 / 9.13295 = 39.9917 (Alias = 0.0083/yr)", fontsize=9.6, loc="left")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax.grid(True, alpha=0.25)

    # Panel B: Optimized Stage 3I Cold-Start Ada Manifold (IIR DECAY=48) vs Exact Ada Baseline R_SOI (AR2)
    ax = axes[1]
    ax.plot(t_eq, r_ada_on_eq, color="#1f5aa6", lw=1.1, alpha=0.88, label="Exact Ada Baseline R_SOI (z-scored, AR2)")
    ax.plot(t_eq, r_eq_z, color="#d62728", lw=1.1, alpha=0.90,
            label=f"Stage 3I Cold-Start EqDwell Ada Manifold (IIR DECAY=48): r = {corr(r_eq_z, r_ada_on_eq):+.3f}")
    ax.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.35, label="Blind 1940–1970 Hold-Out")
    ax.set_xlim(1883.7, 2017.5)
    ax.set_ylabel("Manifold R(t) (z)")
    ax.set_title("B. Converged Cold-Start Ada Z52 Manifold (RED) vs. Exact Ada Baseline R_SOI (BLUE): Similar 3.8-Yr Mf Cadence, Different Envelope", fontsize=9.6, loc="left")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax.grid(True, alpha=0.25)

    # Panel C: Filter-Opening Continuation (F9 = 5 -> 2 -> 0 -> -1) vs Direct Unfiltered (F9 = -1)
    ax = axes[2]
    pairs = [
        ("EqDwell L3_030", "EqDwell_L3_Direct_Unfilt", "EqDwell_L3_FilterOpen_5_2_0_m1"),
        ("EqDwell L4_050", "EqDwell_L4_Direct_Unfilt", "EqDwell_L4_FilterOpen_5_2_0_m1"),
        ("FlipDLOD L2_020", "FlipDLOD_L2_Direct_Unfilt", "FlipDLOD_L2_FilterOpen_5_2_0_m1"),
    ]
    x = np.arange(len(pairs))
    w = 0.34
    d_cv = [results[k1]["final"]["soi_cv40"] for _, k1, _ in pairs]
    f_cv = [results[k2]["final"]["soi_cv40"] for _, _, k2 in pairs]
    ax.bar(x - w / 2, d_cv, width=w, color="#1f5aa6", alpha=0.82, label="Direct Unfiltered (F9 = -1)")
    ax.bar(x + w / 2, f_cv, width=w, color="#d62728", alpha=0.90, label="Filter-Opening Ladder (F9 = 5 → 2 → 0 → -1)")
    for xi, dv, fv in zip(x, d_cv, f_cv):
        ax.text(xi - w / 2, dv + (0.01 if dv >= 0 else -0.025), f"{dv:+.3f}", ha="center", va="bottom" if dv >= 0 else "top", fontsize=8.2, color="#1f5aa6")
        ax.text(xi + w / 2, fv + (0.01 if fv >= 0 else -0.025), f"{fv:+.3f}", ha="center", va="bottom" if fv >= 0 else "top", fontsize=8.2, color="#d62728", fontweight="bold")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=9.0)
    ax.set_ylabel("Strict Blind 1940–70 SOI CV")
    ax.set_title("C. Filter-Opening Continuation (F9 = 5 → 2 → 0 → −1) vs. Direct Unfiltered (F9 = −1) on 3-Leg Pacific (SOI+NINO3.4+PDO)", fontsize=9.6, loc="left")
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.93)
    ax.grid(True, axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.06, right=0.975, top=0.91, bottom=0.06)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nSaved manifold comparison figure: {OUT_PNG}")


if __name__ == "__main__":
    main()
