#!/usr/bin/env python3
"""
Experiment 8: Baltic MSL (4-Gauge Bessel Seed) PARETO=TRUE Overfitting Stress-Test
              on the 1940-1970 Blind Hold-Out
===================================================================================
Uses the exact 4-gauge Baltic Bessel seed model from experiments/Dec2026/baltic_gauges4
(Gist ccbb6adf98bd148266b55edd70ce0bfa #4: Baltic 3-gauge mean, Helsinki, Stockholm,
Warnemunde; TIDES=POLY, POLY_TIER=Z52, LEGS=4, LEG_P=PARAMS with Bessel besk + cw1/cw2).

Part 1 (Native Compiled Ada lt.exe, 4-Leg Simultaneous Co-Fit, EXCLUDE=TRUE 1940-1970):
  B0. Baseline Frozen Seed (TEST_ONLY=TRUE, OLS fitted strictly outside 1940-1970)
  B1. Standard Refine (PARETO=OFF, lam=1.0, rounds=4)
  B2. Standard Refine (PARETO=ON,  lam=1.0, rounds=4)
  B3. Aggressive Low-Damp Refine (PARETO=OFF, lam=1e-3, rounds=8, iters=10)
  B4. Aggressive Low-Damp Refine (PARETO=ON,  lam=1e-3, rounds=8, iters=10)
  B5. Max-Unconstrained Refine (PARETO=OFF, lam=1e-5, REFINE_LEG_DYN=TRUE, rounds=8)
  B6. Max-Unconstrained Refine (PARETO=ON,  lam=1e-5, REFINE_LEG_DYN=TRUE, rounds=8)
  Evaluated on BOTH unfiltered monthly AND 6-month moving-average (matching Gist #4)!

Part 2 (Winding Overfitting Ladder NM = 13 -> 250, 28 -> 502 DOF on Frozen Post-Bessel Manifold):
  Compares PARETO=OFF vs PARETO=ON (exact 1/p low-to-high winding cascade) on 1-Leg
  (baltic_3pt) and 4-Leg pooled co-fit (all 4 Baltic gauges) with strict 1940-1970 hold-out!
"""
import json
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidal_bench import STUDY_DIR, DEC_DIR, corr

ROOT = DEC_DIR.parent.parent
SEED_DIR = DEC_DIR / "baltic_gauges4"
RUN_ROOT = STUDY_DIR / "baltic_pareto_runs"
OUT_JSON = STUDY_DIR / "exp8_baltic_pareto_overfit_summary.json"
OUT_PNG = STUDY_DIR / "exp8_baltic_pareto_overfit.png"

GAUGES = [
    (1, "Baltic_3pt", "baltic_3pt.dat"),
    (2, "Helsinki",   "helsinki.dat"),
    (3, "Stockholm",  "stockholm.dat"),
    (4, "Warnemunde", "warnemunde.dat"),
]


def smooth6(x):
    """6-month centered boxcar matching the Gist #4 Baltic stacked chart."""
    k = np.ones(6, dtype=float) / 6.0
    return np.convolve(x, k, mode="same")


def run_ada_baltic_case(tag, do_refine, pareto_flag, lam, rounds, iters, leg_dyn=False):
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    work = RUN_ROOT / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # Ensure dlod3.dat symlink one directory up
    dlod_link = work.parent / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "experiments/Feb2026/dlod3.dat")

    # Copy exact 4-gauge Baltic Bessel seed files
    for fname in ("lt.exe.p", "lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3", "lt.exe.p.4",
                  "lt.exe.resp.1", "lt.exe.resp.2", "lt.exe.resp.3", "lt.exe.resp.4",
                  "baltic_3pt.dat", "helsinki.dat", "stockholm.dat", "warnemunde.dat"):
        shutil.copy(SEED_DIR / fname, work / fname)
    (work / "lt.exe").symlink_to(ROOT / "experiments/Feb2026/enso_opt")

    # Configure strict 1940-1970 blind hold-out (EXCLUDE=TRUE) on all 4 legs!
    resp = (SEED_DIR / "lt.exe.resp").read_text().rstrip() + (
        "\nTRAIN_START                    1940.0\n"
        "TRAIN_END                      1970.0\n"
        "EXCLUDE                        TRUE\n"
    )
    (work / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "TEST_ONLY": "TRUE",
        "REFINE": "TRUE" if do_refine else "FALSE",
        "PARETO": "TRUE" if pareto_flag else "FALSE",
        "REFINE_PARETO": "TRUE" if pareto_flag else "FALSE",
        "REFINE_LAM": str(lam),
        "REFINE_LEG_LAM": str(min(lam, 1e-4)),
        "REFINE_LEG_DYN": "TRUE" if leg_dyn else "FALSE",
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_APPLY": "TRUE",
        "NUMBER_OF_PROCESSORS": "4",
        "TIMEOUT": "180",
    })
    t0 = time.time()
    p1 = subprocess.run(["./lt.exe"], cwd=work, env=env, capture_output=True, text=True, timeout=360)
    if do_refine:
        env2 = env.copy()
        env2["REFINE"] = "FALSE"
        env2["PARETO"] = "FALSE"
        env2["REFINE_PARETO"] = "FALSE"
        p2 = subprocess.run(["./lt.exe"], cwd=work, env=env2, capture_output=True, text=True, timeout=90)
        rc = (p1.returncode, p2.returncode)
    else:
        rc = (p1.returncode, 0)
    dt = time.time() - t0

    # Parse all 4 legs' lte_results.{1..4}.csv
    leg_metrics = {}
    leg1_series = None
    for leg_i, gname, _ in GAUGES:
        arr = np.loadtxt(work / f"lte_results.{leg_i}.csv", delimiter=",")
        tt, mm, gg, ff = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        cv = (tt > 1940.0) & (tt < 1970.0)
        tr = ~cv
        mm6, gg6 = smooth6(mm), smooth6(gg)
        leg_metrics[gname] = {
            "raw_tr": round(corr(mm[tr], gg[tr]), 4),
            "raw_cv": round(corr(mm[cv], gg[cv]), 4),
            "raw_gap": round(corr(mm[tr], gg[tr]) - corr(mm[cv], gg[cv]), 4),
            "sm6_tr": round(corr(mm6[tr], gg6[tr]), 4),
            "sm6_cv": round(corr(mm6[cv], gg6[cv]), 4),
            "sm6_gap": round(corr(mm6[tr], gg6[tr]) - corr(mm6[cv], gg6[cv]), 4),
        }
        if leg_i == 1:
            leg1_series = (tt, mm, gg, ff)

    # Check dLOD retention if dlod_compare.csv was written
    dlod_r = None
    dlod_file = work / "dlod_compare.csv"
    if dlod_file.exists():
        try:
            da = np.loadtxt(dlod_file, delimiter=",", skiprows=1)
            dlod_r = round(corr(da[:, 1], da[:, 2]), 4)
        except Exception:
            pass

    mean_raw_tr = round(float(np.mean([leg_metrics[g]["raw_tr"] for _, g, _ in GAUGES])), 4)
    mean_raw_cv = round(float(np.mean([leg_metrics[g]["raw_cv"] for _, g, _ in GAUGES])), 4)
    mean_sm6_tr = round(float(np.mean([leg_metrics[g]["sm6_tr"] for _, g, _ in GAUGES])), 4)
    mean_sm6_cv = round(float(np.mean([leg_metrics[g]["sm6_cv"] for _, g, _ in GAUGES])), 4)

    return {
        "tag": tag,
        "do_refine": do_refine,
        "pareto": pareto_flag,
        "lam": lam,
        "leg_dyn": leg_dyn,
        "rc": rc,
        "elapsed_s": round(dt, 1),
        "dlod_r": dlod_r,
        "mean_raw_tr": mean_raw_tr,
        "mean_raw_cv": mean_raw_cv,
        "mean_sm6_tr": mean_sm6_tr,
        "mean_sm6_cv": mean_sm6_cv,
        "legs": leg_metrics,
        "leg1_series": leg1_series,
    }


def main():
    print("=== PART 1: NATIVE COMPILED ADA lt.exe (4-GAUGE BALTIC BESSEL SEED, EXCLUDE=TRUE 1940-1970) ===")
    cases = [
        ("B0_frozen_seed",      False, False, 1.0,  0, 0, False),
        ("B1_ref_parOFF_1e0",   True,  False, 1.0,  2, 4, False),
        ("B2_ref_parON_1e0",    True,  True,  1.0,  2, 4, False),
        ("B3_ref_parOFF_1e-2",  True,  False, 1e-2, 2, 4, False),
        ("B4_ref_parON_1e-2",   True,  True,  1e-2, 2, 4, False),
    ]

    print(f"{'Case':20s} | {'PAR':>3s} {'lam':>5s} {'Dyn':>3s} | {'3pt Raw Tr/CV':>14s} {'3pt 6m Tr/CV':>14s} | {'4-Gauge 6m Tr/CV':>16s} {'Gap':>6s} | {'dLOD':>6s} {'s':>4s}")
    print("-" * 108)

    ada_rows = []
    saved_leg1 = {}
    for tag, do_ref, pf, lam, rnds, itrs, ldyn in cases:
        r = run_ada_baltic_case(tag, do_ref, pf, lam, rnds, itrs, ldyn)
        b3 = r["legs"]["Baltic_3pt"]
        gap6 = r["mean_sm6_tr"] - r["mean_sm6_cv"]
        print(
            f"{tag:20s} | {'ON' if pf else 'OFF':>3s} {lam:5.0e} {'Y' if ldyn else 'N':>3s} | "
            f"{b3['raw_tr']:6.4f}/{b3['raw_cv']:6.4f}  {b3['sm6_tr']:6.4f}/{b3['sm6_cv']:6.4f}  | "
            f"{r['mean_sm6_tr']:6.4f}/{r['mean_sm6_cv']:6.4f}   {gap6:+6.3f} | "
            f"{str(r['dlod_r']):>6s} {r['elapsed_s']:4.1f}"
        )
        ada_rows.append({k: v for k, v in r.items() if k != "leg1_series"})
        saved_leg1[tag] = (r, r["leg1_series"])

    # =========================================================================
    # PART 2: FROZEN POST-BESSEL MANIFOLD WINDING OVERFITTING LADDER
    #         NM = 13 -> 250 (28 -> 502 DOF): PARETO=OFF vs PARETO=ON
    #         (1-Leg Baltic_3pt vs 4-Leg Pooled Co-Fit, strict 1940-1970 CV!)
    # =========================================================================
    # Extract exact post-Bessel manifold & 13 native windings from B0_frozen_seed!
    b0_dir = RUN_ROOT / "B0_frozen_seed"
    w1 = json.loads((b0_dir / "lt.exe.windings.1.json").read_text())
    k13_native = sorted([abs(float(row[0])) for row in w1["k_amp_phase"]])

    # Load all 4 gauges' (t, y, R_post_bessel) from B0_frozen_seed
    leg_data = []
    for leg_i, gname, _ in GAUGES:
        arr = np.loadtxt(b0_dir / f"lte_results.{leg_i}.csv", delimiter=",")
        tt, gg, ff = arr[:, 0], arr[:, 2], arr[:, 3]
        cv = (tt > 1940.0) & (tt < 1970.0)
        tr = ~cv
        # Z-score each gauge on training set only for balanced 4-leg pooling
        mu_g = float(np.mean(gg[tr]))
        sd_g = float(np.std(gg[tr]))
        leg_data.append((gname, tt, (gg - mu_g) / sd_g, ff, tr, cv))

    # Build nested winding pool: 13 native Baltic windings first + extra dense k up to 15.0 cyc/R
    rng = np.random.default_rng(17)
    k_max_nat = max(k13_native)
    extra_k = [float(k) for k in np.linspace(0.08, max(16.0, 2.0 * k_max_nat), 280)
               if all(abs(k - ka) > 0.015 for ka in k13_native)]
    rng.shuffle(extra_k)

    print("\n=== PART 2: FROZEN POST-BESSEL MANIFOLD WINDING OVERFITTING (NM=13..250, 1940-1970 HOLD-OUT) ===")
    print(f"{'NM':>4s} {'DOF':>4s} | {'1L Off Raw Tr/CV':>17s} {'1L Off 6m Tr/CV':>16s} | {'1L PAR 6m Tr/CV':>16s} | {'4L Off 6m CV':>12s} {'4L PAR 6m CV':>12s}")
    print("-" * 102)

    nm_list = [13, 25, 50, 100, 150, 200, 250]
    w_rows = []

    _, t1, y1, R1, tr1, cv1 = leg_data[0]
    y1_6 = smooth6(y1)

    for nm in nm_list:
        k_use = k13_native + sorted(extra_k[:nm - len(k13_native)])
        dof = 2 + 2 * nm

        def build_X_for(R):
            cols = [np.ones_like(R), R]
            for k in k_use:
                ang = 2.0 * np.pi * k * R
                cols.append(np.sin(ang))
                cols.append(np.cos(ang))
            return np.column_stack(cols)

        X1_all = build_X_for(R1)
        # Pooled 4-leg training design matrix
        X4_tr = np.vstack([build_X_for(Rl)[trl] for _, _, _, Rl, trl, _ in leg_data])
        y4_tr = np.concatenate([yl[trl] for _, _, yl, _, trl, _ in leg_data])

        # Standard OLS (PARETO=OFF): 1-Leg & 4-Leg
        b1_off = np.linalg.solve(X1_all[tr1].T @ X1_all[tr1] + 1e-8 * np.eye(dof), X1_all[tr1].T @ y1[tr1])
        p1_off = X1_all @ b1_off
        p1_off_6 = smooth6(p1_off)

        b4_off = np.linalg.solve(X4_tr.T @ X4_tr + 1e-8 * np.eye(dof), X4_tr.T @ y4_tr)
        p4_off_6 = smooth6(X1_all @ b4_off)

        # Exact 1/p Pareto Cascade (PARETO=ON)
        p_steps = list(range(1, min(nm, 15) + 1))
        if nm > 15:
            p_steps += sorted(set(list(np.linspace(20, nm, 12, dtype=int)) + [nm]))

        def run_pareto(pooled_4leg=False):
            M_acc = np.zeros_like(y1)
            sc = 0.0
            for p_idx in p_steps:
                nc = 2 + 2 * p_idx
                Xm = X1_all[:, :nc]
                Xt = X4_tr[:, :nc] if pooled_4leg else Xm[tr1]
                yt = y4_tr if pooled_4leg else y1[tr1]
                bp = np.linalg.solve(Xt.T @ Xt + 1e-8 * np.eye(nc), Xt.T @ yt)
                pm = Xm @ bp
                mu = float(np.mean(pm[tr1]))
                sd = max(float(np.std(pm[tr1])), 1e-12)
                wp = 1.0 / float(p_idx)
                M_acc += wp * (pm - mu) / sd
                sc += wp
            return M_acc / sc

        p1_par = run_pareto(False)
        p1_par_6 = smooth6(p1_par)
        p4_par_6 = smooth6(run_pareto(True))

        row = {
            "nm": nm, "dof": dof,
            "l1_off_raw_tr": round(corr(y1[tr1], p1_off[tr1]), 4),
            "l1_off_raw_cv": round(corr(y1[cv1], p1_off[cv1]), 4),
            "l1_off_sm6_tr": round(corr(y1_6[tr1], p1_off_6[tr1]), 4),
            "l1_off_sm6_cv": round(corr(y1_6[cv1], p1_off_6[cv1]), 4),
            "l1_par_sm6_tr": round(corr(y1_6[tr1], p1_par_6[tr1]), 4),
            "l1_par_sm6_cv": round(corr(y1_6[cv1], p1_par_6[cv1]), 4),
            "l4_off_sm6_cv": round(corr(y1_6[cv1], p4_off_6[cv1]), 4),
            "l4_par_sm6_cv": round(corr(y1_6[cv1], p4_par_6[cv1]), 4),
        }
        w_rows.append(row)
        print(
            f"{nm:4d} {dof:4d} | {row['l1_off_raw_tr']:6.4f}/{row['l1_off_raw_cv']:6.4f}     "
            f"{row['l1_off_sm6_tr']:6.4f}/{row['l1_off_sm6_cv']:6.4f}    | "
            f"{row['l1_par_sm6_tr']:6.4f}/{row['l1_par_sm6_cv']:6.4f}    | "
            f"{row['l4_off_sm6_cv']:12.4f} {row['l4_par_sm6_cv']:12.4f}"
        )

    OUT_JSON.write_text(json.dumps({
        "native_ada_4leg_baltic": ada_rows,
        "winding_overfit_ladder": w_rows,
    }, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")

    # --- 4-Panel Publication Figure (Model RED, Observed BLUE, Full 1880-2023 Interval!) ---
    fig = plt.figure(figsize=(15.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.15], hspace=0.40, wspace=0.22,
                          left=0.06, right=0.975, top=0.92, bottom=0.06)
    fig.suptitle(
        "Baltic MSL (4-Gauge Bessel Seed) PARETO=TRUE Overfitting Stress-Test on 1940–1970 Blind Hold-Out",
        fontsize=12.8, fontweight="bold"
    )

    # Panel A: Native Ada 4-Gauge 6-Month Mean Train vs Blind 1940-1970 CV
    axA = fig.add_subplot(gs[0, 0])
    xA = np.arange(len(ada_rows))
    w = 0.25
    b1 = axA.bar(xA - w, [r["mean_sm6_tr"] for r in ada_rows], w, color="#ff9800", label="4-Gauge 6-mo Train (excl. 1940–70)")
    b2 = axA.bar(xA,     [r["mean_sm6_cv"] for r in ada_rows], w, color="#d62728", label="4-Gauge 6-mo Blind CV (1940–70)")
    b3 = axA.bar(xA + w, [r["legs"]["Baltic_3pt"]["raw_cv"] for r in ada_rows], w, color="#1f5aa6", label="Baltic 3-pt Unfiltered Blind CV")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.012, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=90)
    axA.set_xticks(xA)
    axA.set_xticklabels(["B0\nSeed", "B1\nOFF\n1.0", "B2\nON\n1.0", "B3\nOFF\n1e-2", "B4\nON\n1e-2"], fontsize=8.0)
    axA.set_ylabel("Correlation r")
    axA.set_ylim(-0.05, 0.96)
    axA.axhline(0, color="#333333", lw=0.6)
    axA.set_title("A. Native Ada lt.exe 4-Gauge Bessel (EXCLUDE 1940–70): PARETO=OFF vs. ON", fontsize=9.6, loc="left")
    axA.legend(loc="lower right", fontsize=7.3, framealpha=0.92)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Winding Overfitting Ladder (28 -> 502 DOF): PARETO=OFF vs PARETO=ON
    axB = fig.add_subplot(gs[0, 1])
    dofs = [r["dof"] for r in w_rows]
    axB.plot(dofs, [r["l1_off_sm6_tr"] for r in w_rows], "o--", color="#ff9800", lw=1.6, ms=5, label="1-Leg PARETO=OFF 6-mo Train")
    axB.plot(dofs, [r["l1_off_sm6_cv"] for r in w_rows], "o-",  color="#1f5aa6", lw=2.0, ms=5.5, label="1-Leg PARETO=OFF 6-mo Blind CV")
    axB.plot(dofs, [r["l1_par_sm6_cv"] for r in w_rows], "D-",  color="#d62728", lw=2.3, ms=6.2, label="1-Leg PARETO=ON 6-mo Blind CV")
    axB.plot(dofs, [r["l4_off_sm6_cv"] for r in w_rows], "s:",  color="#7f7f7f", lw=1.5, ms=5, label="4-Leg Pooled PARETO=OFF Blind CV")
    axB.plot(dofs, [r["l4_par_sm6_cv"] for r in w_rows], "^-",  color="#2ca02c", lw=1.8, ms=5.5, label="4-Leg Pooled PARETO=ON Blind CV")
    axB.axhline(0, color="#333333", lw=0.6)
    axB.set_xlabel("Winding Parameter Count (DOF = 2 + 2·NM)")
    axB.set_ylabel("6-Month Smoothed Correlation r")
    axB.set_ylim(-0.10, 0.98)
    axB.set_title("B. Baltic Winding Overfitting (NM = 13 → 250): PARETO=TRUE Lock", fontsize=9.6, loc="left")
    axB.legend(loc="lower left", fontsize=7.3, framealpha=0.92)
    axB.grid(True, alpha=0.25)

    # Panel C: Per-Gauge Breakdown (Baltic 3-pt, Helsinki, Stockholm, Warnemunde) — B0 Seed vs B4 (PAR=ON) vs B5 (Max OFF)
    axC = fig.add_subplot(gs[1, :])
    gnames = [g for _, g, _ in GAUGES]
    xC = np.arange(len(gnames))
    wC = 0.16
    compare_tags = [
        ("B0_frozen_seed",     "#7f7f7f", "B0 Seed (Frozen)"),
        ("B1_ref_parOFF_1e0",  "#1f5aa6", "B1 PARETO=OFF (lam=1.0)"),
        ("B2_ref_parON_1e0",   "#2ca02c", "B2 PARETO=ON (lam=1.0)"),
        ("B3_ref_parOFF_1e-2", "#ff7f0e", "B3 PARETO=OFF (lam=1e-2)"),
        ("B4_ref_parON_1e-2",  "#d62728", "B4 PARETO=ON (lam=1e-2)"),
    ]
    for idx_c, (tg, col, lbl) in enumerate(compare_tags):
        rec = next(r for r in ada_rows if r["tag"] == tg)
        vals = [rec["legs"][g]["sm6_cv"] for g in gnames]
        bars = axC.bar(xC + (idx_c - 2) * wC, vals, wC, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axC.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0) + 0.012, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.0)
    axC.set_xticks(xC)
    axC.set_xticklabels(["Baltic 3-Gauge Mean", "Helsinki (#14)", "Stockholm (#78)", "Warnemünde (#11)"], fontsize=8.8)
    axC.set_ylabel("6-Month Blind CV r (1940–1970)")
    axC.set_ylim(-0.05, 0.72)
    axC.axhline(0, color="#333333", lw=0.6)
    axC.set_title("C. Per-Gauge Strict Blind 1940–1970 Hold-Out Correlation Across All 4 Baltic Stations", fontsize=9.8, loc="left")
    axC.legend(loc="upper right", ncol=5, fontsize=7.5, framealpha=0.92)
    axC.grid(True, axis="y", alpha=0.25)

    # Panel D: Full-Interval Baltic 3-Gauge Mean Time-Series (6-mo smoothed) — Observed BLUE vs B2 PARETO=ON RED
    axD = fig.add_subplot(gs[2, :])
    r_b4, (t_b4, m_b4, g_b4, _) = saved_leg1["B2_ref_parON_1e0"]
    axD.plot(t_b4, smooth6(g_b4), color="#1f5aa6", lw=0.90, alpha=0.88, label="Observed Baltic 3-Gauge Mean (6-mo, mm)")
    axD.plot(t_b4, smooth6(m_b4), color="#d62728", lw=1.00, alpha=0.92,
             label=f"Native Ada B2 (PARETO=TRUE, lam=1.0): 6-mo Train={r_b4['legs']['Baltic_3pt']['sm6_tr']:.4f}, Blind CV(1940–70)={r_b4['legs']['Baltic_3pt']['sm6_cv']:.4f}")
    axD.axvspan(1940.0, 1970.0, color="#dddddd", alpha=0.40, label="Blind Hold-Out Window (1940–1970)")
    axD.set_xlim(float(t_b4.min()), float(t_b4.max()))
    axD.set_xlabel("Year")
    axD.set_ylabel("Baltic MSL (mm)")
    axD.set_title("D. Full-Interval Baltic 3-Gauge Mean (1880–2023): Observed (BLUE) vs. Native Ada PARETO=TRUE Model (RED)", fontsize=9.8, loc="left")
    axD.legend(loc="upper left", ncol=3, fontsize=7.9, framealpha=0.92)
    axD.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
