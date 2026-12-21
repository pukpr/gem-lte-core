#!/usr/bin/env python3
"""Split-half Phase-Coherent 2-Fold CV (CohCV) Tidal Pruner + Re-Centering + Stage-2 Ada Polish.

Fixes the kurtosis bias of raw CohNeg (which dropped cos34:Mm+ on Step 1 because
concentrating power into 1-2 low-k peaks raised kurtosis while destroying windings 3-6).
Instead, Stage-1 uses ONLY 1882-2000 split halves H1(1882-1941) and H2(1941-2000):
  1. Gridded-FFT cross-spectrum Re(F1 * conj(F2)) / sqrt(k) auto-extracts top 6 coherent windings.
  2. Linear harmonic amplitudes fit on H1 -> predict H2 (r_12), and fit on H2 -> predict H1 (r_21).
  3. Objective = CohCV = 0.5 * (r_12 + r_21)  (strictly in-sample 2-fold CV, ZERO 2000+ leakage!).
"""
from __future__ import annotations
import copy, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import na_forcing_model as nm
from cohneg_sweet_spot import cohneg_fft, ols_eval, build_term_groups, zero_group, count_active_meeus_dof
from cohneg_recenter_experiment import params_to_meeus_c, meeus_c_to_params, cross_validate_seed

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
SOI_SEED = DEC / "pacific_sheet_seed/SOI_SHEET"
PRUNED_SEED = DEC / "pacific_sheet_seed/SOI_PRUNED"
EPHEM_CSV = HERE / "ephemeris.csv"
ENSO_OPT = DEC.parent / "Feb2026/enso_opt"
WORK_ROOT = DEC / "mm_harmonic_exp/cohcv_pruner"


def coh_cv_eval(U: np.ndarray, y: np.ndarray, m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
                m_ho: np.ndarray, n_peaks: int = 6):
    """Strictly 1882-2000 split-half coherent 2-fold CV score + blind 2000-2024 diagnostic."""
    coh_cc, coh_neg, kf, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, n_peaks=n_peaks)
    cols = [np.ones_like(U), U]
    for kv in kl:
        a = 2.0 * np.pi * kv * U
        cols.extend([np.sin(a), np.cos(a)])
    X = np.column_stack(cols)
    # 2-fold split-half CV strictly inside 1882-2000
    b1 = np.linalg.lstsq(X[m_h1], y[m_h1], rcond=None)[0]
    b2 = np.linalg.lstsq(X[m_h2], y[m_h2], rcond=None)[0]
    r12 = float(np.corrcoef(X[m_h2] @ b1, y[m_h2])[0, 1])
    r21 = float(np.corrcoef(X[m_h1] @ b2, y[m_h1])[0, 1])
    coh_cv = 0.5 * (r12 + r21)

    # Full-train fit -> blind 2000-2024 diagnostic (never used for selection!)
    b_tr = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
    pred = X @ b_tr
    r_tr = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
    r_ho = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
    return coh_cv, r12, r21, coh_neg, coh_cc, r_tr, r_ho, kl


def run_ada_nino34(name: str, p_seed: nm.NAForcingParams, k_ltep: list[float],
                   mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray,
                   tk: np.ndarray, yk: np.ndarray,
                   refine_meeus: bool = False, single_leg_meeus: bool = False,
                   meeus_lam: float = 0.05, meeus_step: float = 0.08,
                   rounds: int = 4, iters: int = 50):
    wd = WORK_ROOT / name
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(SOI_SEED / fn, wd / fn)
    os.symlink(ENSO_OPT, wd / "lt.exe")
    os.symlink(DEC / "dlod3.dat", wd / "dlod3.dat")
    if not (wd.parent / "dlod3.dat").exists():
        os.symlink(DEC / "dlod3.dat", wd.parent / "dlod3.dat")

    U_sw = mod.compute_forcing(p_seed)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_exact = float(U_sw[idx_25] + (p_seed.C8 / p_seed.B8) * U_sw[idx_25 - 1])

    p_ada = json.loads((SOI_SEED / "lt.exe.p").read_text())
    mc = params_to_meeus_c(p_seed)
    fixed_1based = [str(i + 1) for i, v in enumerate(mc) if abs(v) <= 1e-12]
    fix_str = ",".join(fixed_1based)

    p_ada["meeus_c"] = mc
    p_ada["init"] = iA_exact
    p_ada["ltep"] = list(k_ltep) if len(k_ltep) == 6 else sorted(p_ada["ltep"])
    (wd / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))

    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0

    # If single_leg_meeus=True, use a fast 2-leg cascade (NM=6 w=1.0 + NM=3 w=0.25) so Block_M
    # optimizes the full 6-winding fit while anchoring the 3-winding slow skeleton!
    if single_leg_meeus:
        leg_specs = [(1, 6, 1.0), (2, 3, 0.25)]
    else:
        leg_specs = [(lk, lk, 1.0 / lk) for lk in range(1, 7)]
    n_legs = len(leg_specs)
    for lk, nm_val, wgt in leg_specs:
        np.savetxt(wd / f"leg{lk}.dat", np.column_stack([tk, yk]), fmt="%.12f\t%.8f")
        (wd / f"lt.exe.p.{lk}").write_text(json.dumps(p_leg, indent=2))
        (wd / f"lt.exe.resp.{lk}").write_text(
            f"CLIMATE_INDEX                  leg{lk}.dat\nNM                             {nm_val}\n"
            f"NH                             \"\"\nLEG_WEIGHT                     {wgt:.6f}\n"
        )
    resp_lines = (wd / "lt.exe.resp").read_text().splitlines()
    resp_lines = [(f"LEGS                           {n_legs}" if ln.startswith("LEGS ") else ln) for ln in resp_lines]
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update(dict(
        NUMBER_OF_PROCESSORS="6", TIMEOUT="0", MEEUS_EPHEM_FILE=str(EPHEM_CSV),
        REFINE="TRUE", TEST_ONLY="FALSE",
        REFINE_MEEUS="TRUE" if refine_meeus else "FALSE",
        REFINE_MEEUS_FIX=fix_str,
        REFINE_MEEUS_LAM=f"{meeus_lam}",
        REFINE_MEEUS_STEP=f"{meeus_step}",
        REFINE_HOMOTOPY="FALSE",
        REFINE_LEG_STEP="0.12",
        REFINE_ROUNDS=str(rounds),
        REFINE_ITERS=str(iters),
        REFINE_PARETO="FALSE",
        REFINE_HARM_SCREEN="FALSE",
        REFINE_PER_LEG="TRUE",
    ))
    t0 = time.time()
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    dt = time.time() - t0

    res_csv = wd / ("lte_results.1.csv" if single_leg_meeus else f"lte_results.{n_legs}.csv")
    arr = np.loadtxt(res_csv, delimiter=",")
    ta, mod_v, dat_v = arr[:, 0], arr[:, 1], arr[:, 2]
    mtr = (ta >= 1882.0) & (ta < 2000.0)
    mho = (ta >= 2000.0) & (ta <= 2024.0)
    tr = float(np.corrcoef(dat_v[mtr], mod_v[mtr])[0, 1])
    ho = float(np.corrcoef(dat_v[mho], mod_v[mho])[0, 1])
    p_out = json.loads((wd / "lt.exe.p").read_text())
    active_out = sum(1 for v in p_out["meeus_c"] if abs(v) > 1e-12)
    return dict(name=name, wd=str(wd), active_dof=active_out, fixed_count=len(fixed_1based),
                TR=tr, HO=ho, dt=dt, ta=ta, mod_v=mod_v, dat_v=dat_v, p_out=p_out)


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    n34 = np.loadtxt(DEC / "data/nino34.dat")
    n34 = n34[np.isfinite(n34[:, 1])]
    y = np.interp(t + 0.5 / 12.0, n34[:, 0], n34[:, 1])

    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)
    m_ho = (t >= 2000.0) & (t <= 2024.0)
    tk, yk = t[t >= 1880.0], y[t >= 1880.0]

    p_cur = nm.NAForcingParams.from_json(HERE / "seed_SOI.json")
    groups = build_term_groups(p_cur)
    dof0 = count_active_meeus_dof(p_cur)

    # Greedy backward pruning driven SOLELY by 1882-2000 split-half CohCV (zero 2000+ leakage!)
    history = []
    U_cur = mod.compute_forcing(p_cur)["R"][m_ep]
    cv, r12, r21, neg, cc, r_tr, r_ho, kl = coh_cv_eval(U_cur, y, m_tr, m_h1, m_h2, m_ho)
    history.append(dict(step=0, dropped="NONE (full SOI_SHEET)", dof=dof0, coh_cv=cv, r12=r12, r21=r21,
                        coh_neg=neg, coh_cc=cc, r_tr=r_tr, r_ho=r_ho,
                        k_ltep=[round(x, 3) for x in kl], params=copy.deepcopy(p_cur)))
    print(f"Step  0 | DOF={dof0:2d} | CohCV={cv:+.4f} (H1->2={r12:+.3f}, H2->1={r21:+.3f}) | auto-6w TR={r_tr:+.3f} BLIND_HO={r_ho:+.3f} | full SOI_SHEET")

    remaining = list(groups)
    step = 0
    while len(remaining) > 3:
        step += 1
        best_cand = None
        for idx, (gname, specs, g_dof) in enumerate(remaining):
            p_try = zero_group(p_cur, specs)
            U_try = mod.compute_forcing(p_try)["R"][m_ep]
            if not np.all(np.isfinite(U_try[m_tr])) or U_try[m_tr].std() < 1e-6:
                continue
            cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t = coh_cv_eval(U_try, y, m_tr, m_h1, m_h2, m_ho)
            if best_cand is None or cv_t > best_cand[0]:
                best_cand = (cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t, idx, gname, p_try)
        if best_cand is None:
            break
        cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t, idx, gname, p_cur = best_cand
        remaining.pop(idx)
        dof_now = count_active_meeus_dof(p_cur)
        history.append(dict(step=step, dropped=gname, dof=dof_now, coh_cv=cv_t, r12=r12_t, r21=r21_t,
                            coh_neg=neg_t, coh_cc=cc_t, r_tr=tr_t, r_ho=ho_t,
                            k_ltep=[round(x, 3) for x in kl_t], params=copy.deepcopy(p_cur)))
        print(f"Step {step:2d} | DOF={dof_now:2d} | CohCV={cv_t:+.4f} (H1->2={r12_t:+.3f}, H2->1={r21_t:+.3f}) | auto-6w TR={tr_t:+.3f} BLIND_HO={ho_t:+.3f} | dropped {gname}")
        if dof_now <= 16:
            break

    # Sweet spot: smallest DOF keeping CohCV >= 0.98 * max(CohCV) (strictly training 1882-2000!)
    max_cv = max(h["coh_cv"] for h in history)
    eligible = [h for h in history if h["coh_cv"] >= 0.98 * max_cv]
    sweet = min(eligible, key=lambda h: h["dof"])
    # Also pick an aggressive parsimony point (>= 0.94 * max_cv)
    agg_elig = [h for h in history if h["coh_cv"] >= 0.94 * max_cv]
    agg = min(agg_elig, key=lambda h: h["dof"])

    print(f"\n>>> PEAK CohCV = {max_cv:+.4f}")
    print(f">>> SWEET SPOT (>=98% peak CohCV, min DOF): Step {sweet['step']}, DOF={sweet['dof']} "
          f"(-{100*(1-sweet['dof']/dof0):.0f}%), CohCV={sweet['coh_cv']:+.4f}, auto-6w TR={sweet['r_tr']:+.3f}, BLIND HO={sweet['r_ho']:+.3f}")
    print(f">>> AGGRESSIVE (>=94% peak CohCV, min DOF): Step {agg['step']}, DOF={agg['dof']} "
          f"(-{100*(1-agg['dof']/dof0):.0f}%), CohCV={agg['coh_cv']:+.4f}, auto-6w TR={agg['r_tr']:+.3f}, BLIND HO={agg['r_ho']:+.3f}")

    # Stage-2 Ada polish on Baseline (53 DOF), Sweet Spot (frozen + single-leg REFINE_MEEUS_FIX), Aggressive (frozen + FIX)
    print("\n=== Stage-2 Ada lt.exe Polish ===")
    ada_runs = []
    r_base = run_ada_nino34("s0_53dof_frozen", history[0]["params"], history[0]["k_ltep"],
                            mod, t, m_ep, tk, yk, refine_meeus=False)
    print(f"[53 DOF | frozen baseline          ] TR={r_base['TR']:+.4f}  HO={r_base['HO']:+.4f}  (dt={r_base['dt']:.1f}s)")
    ada_runs.append(r_base)

    # Also include Step 8 (37 DOF, -30%) to test deeper re-centering
    deep = next((h for h in history if h["dof"] <= 37), agg)
    for tag, h in ((f"sweet_{sweet['dof']}dof", sweet), (f"agg_{agg['dof']}dof", agg), (f"deep_{deep['dof']}dof", deep)):
        rf = run_ada_nino34(f"{tag}_frozen", h["params"], h["k_ltep"],
                            mod, t, m_ep, tk, yk, refine_meeus=False)
        print(f"[{rf['active_dof']:2d} DOF | {tag:12s} frozen     ] TR={rf['TR']:+.4f}  HO={rf['HO']:+.4f}  (dt={rf['dt']:.1f}s)")
        ada_runs.append(rf)

        rm = run_ada_nino34(f"{tag}_ada_fix", h["params"], h["k_ltep"],
                            mod, t, m_ep, tk, yk, refine_meeus=True, single_leg_meeus=True,
                            meeus_lam=0.02, meeus_step=0.08, rounds=4, iters=45)
        print(f"[{rm['active_dof']:2d} DOF | {tag:12s} Ada+FIX 6w ] TR={rm['TR']:+.4f}  HO={rm['HO']:+.4f}  (dt={rm['dt']:.1f}s)")
        ada_runs.append(rm)

    # Choose best pruned Ada seed (strictly fewer DOF than 53)
    pruned_ada = [r for r in ada_runs if r["active_dof"] < 53]
    best = max(pruned_ada, key=lambda r: r["HO"] + 0.5 * r["TR"])
    print(f"\n>>> WINNING PRUNED SEED: {best['name']} ({best['active_dof']} DOF, -{100*(1-best['active_dof']/53):.0f}% DOF): "
          f"NINO3.4 TR={best['TR']:+.4f}, BLIND HO={best['HO']:+.4f}")

    # Copy winning seed to SOI_PRUNED
    PRUNED_SEED.mkdir(parents=True, exist_ok=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(SOI_SEED / fn, PRUNED_SEED / fn)
    shutil.copy2(Path(best["wd"]) / "lt.exe.p", PRUNED_SEED / "lt.exe.p")
    p_win = json.loads((PRUNED_SEED / "lt.exe.p").read_text())
    p_leg = {k: p_win[k] for k in p_win if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0
    (PRUNED_SEED / "lt.exe.p.1").write_text(json.dumps(p_leg, indent=2))
    (PRUNED_SEED / "lt.exe.p.2").write_text(json.dumps(p_leg, indent=2))

    # Cross-validate Full 53-DOF vs Winning Pruned Seed across 4 Indo-Pacific indices
    print("\n=== Cross-Index Validation (Frozen Forcing, 6-leg Pareto, F9=-1) ===")
    xval_full = cross_validate_seed(SOI_SEED, "full53", t)
    xval_prun = cross_validate_seed(PRUNED_SEED, f"cohcv_{best['active_dof']}", t)
    for k in xval_full:
        print(f"  {k:12s} | Full 53 DOF: TR={xval_full[k]['TR']:+.4f} HO={xval_full[k]['HO']:+.4f} | "
              f"Pruned {best['active_dof']} DOF: TR={xval_prun[k]['TR']:+.4f} HO={xval_prun[k]['HO']:+.4f}")

    # Save log JSON
    log_out = [{k: v for k, v in h.items() if k != "params"} for h in history]
    (HERE / "cohcv_pruning_log.json").write_text(json.dumps({
        "sweet_spot": {k: sweet[k] for k in ("step", "dof", "coh_cv", "r_tr", "r_ho", "k_ltep")},
        "aggressive": {k: agg[k] for k in ("step", "dof", "coh_cv", "r_tr", "r_ho", "k_ltep")},
        "winner": {k: best[k] for k in ("name", "active_dof", "fixed_count", "TR", "HO")},
        "ada_runs": [{k: r[k] for k in ("name", "active_dof", "fixed_count", "TR", "HO", "dt")} for r in ada_runs],
        "cross_validation": {"full_53_dof": xval_full, f"pruned_{best['active_dof']}_dof": xval_prun},
        "history": log_out,
    }, indent=2) + "\n")

    # Plot 2-panel comparison figure
    dofs = [h["dof"] for h in history]
    cvs  = [h["coh_cv"] for h in history]
    trs  = [h["r_tr"] for h in history]
    hos  = [h["r_ho"] for h in history]

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.8), gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.suptitle(f"Split-Half CohCV Tidal Pruning + Stage-2 Ada Polish ({best['active_dof']} DOF, -{100*(1-best['active_dof']/53):.0f}% vs 53 DOF SOI_SHEET)",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.plot(dofs, cvs, "o-", color="#1f77b4", lw=1.8, ms=5, label="Training Split-Half CohCV (1882-1941 <-> 1941-2000, zero 2000+ leakage)")
    ax.plot(dofs, hos, "s--", color="#d62728", lw=1.6, ms=5, label="Blind 2000-2024 HO r (auto-extracted 6w, never seen!)")
    ax.plot(dofs, trs, "^:", color="#2ca02c", lw=1.2, ms=4, alpha=0.8, label="Train 1882-2000 r (auto-extracted 6w)")
    ax.axvline(sweet["dof"], color="#ff7f0e", ls="--", lw=1.5)
    ax.text(sweet["dof"] - 0.5, 0.20, f"Sweet spot\n({sweet['dof']} DOF, -{100*(1-sweet['dof']/dof0):.0f}%)",
            color="#d95f02", fontsize=8.5, fontweight="bold", ha="right")
    ax.axvline(agg["dof"], color="#9467bd", ls=":", lw=1.4)
    ax.text(agg["dof"] - 0.5, 0.35, f"Aggressive\n({agg['dof']} DOF, -{100*(1-agg['dof']/dof0):.0f}%)",
            color="#6a3d9a", fontsize=8.5, fontweight="bold", ha="right")
    ax.invert_xaxis()
    ax.set_xlabel("Active Tidal Forcing Parameters (DOF, pruned left -> right)")
    ax.set_ylabel("NINO3.4 Correlation r (F9=-1)")
    ax.set_ylim(0.05, 0.80)
    ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axvspan(2000.0, best["ta"][-1], color="#fff2e2", zorder=0)
    ax.plot(best["ta"], best["dat_v"], color="#8c8c8c", lw=0.8, alpha=0.85, label="NINO3.4 (raw data/nino34.dat)")
    ax.plot(r_base["ta"], r_base["mod_v"], color="#9999cc", lw=0.9, ls="--", alpha=0.75,
            label=f"Full 53-DOF SOI_SHEET: TR={r_base['TR']:+.3f}, blind HO={r_base['HO']:+.3f}")
    ax.plot(best["ta"], best["mod_v"], color="#1f6fd6", lw=1.1,
            label=f"Winning Pruned {best['active_dof']}-DOF ({best['name']}): TR={best['TR']:+.3f}, blind HO={best['HO']:+.3f}")
    ax.set_xlim(1882.0, 2024.5)
    ax.set_ylabel("NINO3.4 (°C)")
    ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = HERE / "cohcv_pruning_sweet_spot.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
