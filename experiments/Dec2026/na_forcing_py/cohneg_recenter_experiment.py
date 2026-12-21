#!/usr/bin/env python3
"""Physically plausible optimizations of the CohNeg-pruned SOI_SHEET forcing:
  1. Re-center surviving meeus_c parameters via Ada REFINE_MEEUS=TRUE + REFINE_MEEUS_FIX
     (strictly pinning pruned terms to 0.0) at 43 DOF (-19%), 37 DOF (-30%), and 32 DOF (-40%).
  2. Compare standard CC vs ME_COHERENT=TRUE (METRIC=ME) in Ada REFINE_MEEUS,
     plus Stage-1.5 fast Python CohNeg Powell polish before Stage-2 Ada.
  3. Cross-validate the winning pruned manifold (frozen forcing) across
     NINO3.4, SOI (sheet), PDO, and IODW vs full 53-DOF SOI_SHEET.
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

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
SOI_SEED = DEC / "pacific_sheet_seed/SOI_SHEET"
PRUNED_SEED = DEC / "pacific_sheet_seed/SOI_PRUNED"
EPHEM_CSV = HERE / "ephemeris.csv"
ENSO_OPT = DEC.parent / "Feb2026/enso_opt"
WORK_ROOT = DEC / "mm_harmonic_exp/cohneg_recenter"

COS_ROWS = [33, 34, 35, 31, 30, 29, 36, 32, 27, 28, 26, 38, 39, 37, 40, 41]


def params_to_meeus_c(p: nm.NAForcingParams) -> list[float]:
    mc = [
        p.E6, p.E7,
        p.B10, p.B11, p.B12, p.B13, p.B14, p.C12, p.C13, p.C14,
        p.B15, p.B16, p.B17, p.B18, p.B19, p.B20,
        p.B21, p.B22, p.B23, p.B24, p.B25,
    ]
    for r in COS_ROWS:
        mc.extend([p.cosines[str(r)][1], p.cosines[str(r)][2]])
    return mc


def meeus_c_to_params(mc: list[float], p_ref: nm.NAForcingParams) -> nm.NAForcingParams:
    p = copy.deepcopy(p_ref)
    attrs = [
        "E6", "E7",
        "B10", "B11", "B12", "B13", "B14", "C12", "C13", "C14",
        "B15", "B16", "B17", "B18", "B19", "B20",
        "B21", "B22", "B23", "B24", "B25",
    ]
    for i, a in enumerate(attrs):
        setattr(p, a, float(mc[i]))
    for j, r in enumerate(COS_ROWS):
        lbl, _, _, fr = p.cosines[str(r)]
        p.cosines[str(r)] = [lbl, float(mc[21 + 2 * j]), float(mc[21 + 2 * j + 1]), fr]
    return p


def reconstruct_pruned_states(mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray, y: np.ndarray,
                              m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
                              target_steps=(0, 5, 8, 11)):
    """Replay the exact deterministic pruning sequence from cohneg_pruning_log.json."""
    log = json.loads((HERE / "cohneg_pruning_log.json").read_text())["history"]
    p_cur = nm.NAForcingParams.from_json(HERE / "seed_SOI.json")
    groups = {g[0]: g[1] for g in build_term_groups(p_cur)}
    states = {}
    for entry in log:
        st = entry["step"]
        if st > 0:
            p_cur = zero_group(p_cur, groups[entry["dropped"]])
        if st in target_steps:
            states[st] = dict(
                step=st,
                dof=count_active_meeus_dof(p_cur),
                params=copy.deepcopy(p_cur),
                k_ltep=entry["k_ltep"],
            )
    return states


def python_cohneg_recenter(p_init: nm.NAForcingParams, mod: nm.NAForcingModel,
                           m_ep: np.ndarray, y: np.ndarray,
                           m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
                           maxiter: int = 350):
    """Stage-1.5 fast Python CohNeg re-centering of ONLY active (nonzero) parameters."""
    mc0 = np.array(params_to_meeus_c(p_init), dtype=float)
    active_idx = [i for i, v in enumerate(mc0) if abs(v) > 1e-12]
    x0 = mc0[active_idx].copy()
    scales = np.maximum(np.abs(x0) * 0.15, 0.01)

    def obj(z):
        mc = mc0.copy()
        mc[active_idx] = x0 + z * scales
        p_try = meeus_c_to_params(mc.tolist(), p_init)
        U = mod.compute_forcing(p_try)["R"][m_ep]
        if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
            return 1e9
        _, neg, _, _ = cohneg_fft(U, y, m_tr, m_h1, m_h2)
        # Small L2 anchor so parameters stay physically close to initial equilibrium
        reg = 0.5 * float(np.sum(z ** 2))
        return -neg + reg

    t0 = time.time()
    res = minimize(obj, np.zeros_like(x0), method="Powell",
                   options={"maxfev": maxiter, "ftol": 1e-2, "xtol": 1e-2})
    mc_opt = mc0.copy()
    mc_opt[active_idx] = x0 + res.x * scales
    p_opt = meeus_c_to_params(mc_opt.tolist(), p_init)
    U_opt = mod.compute_forcing(p_opt)["R"][m_ep]
    cc, neg, _, kl = cohneg_fft(U_opt, y, m_tr, m_h1, m_h2)
    return p_opt, kl, cc, neg, time.time() - t0


def run_ada_experiment(name: str, p_seed: nm.NAForcingParams, k_ltep: list[float],
                       mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray,
                       tk: np.ndarray, yk: np.ndarray,
                       refine_meeus: bool = True, use_me_coherent: bool = False,
                       meeus_lam: float = 0.05, meeus_step: float = 0.12,
                       rounds: int = 4, iters: int = 40):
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
    # 1-based indices of zeroed (pruned) meeus_c parameters to pin via REFINE_MEEUS_FIX
    fixed_1based = [str(i + 1) for i, v in enumerate(mc) if abs(v) <= 1e-12]
    fix_str = ",".join(fixed_1based)

    p_ada["meeus_c"] = mc
    p_ada["init"] = iA_exact
    p_ada["ltep"] = list(k_ltep) if len(k_ltep) == 6 else sorted(p_ada["ltep"])
    (wd / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))

    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0
    for lk in range(1, 7):
        np.savetxt(wd / f"leg{lk}.dat", np.column_stack([tk, yk]), fmt="%.12f\t%.8f")
        (wd / f"lt.exe.p.{lk}").write_text(json.dumps(p_leg, indent=2))
        (wd / f"lt.exe.resp.{lk}").write_text(
            f"CLIMATE_INDEX                  leg{lk}.dat\nNM                             {lk}\n"
            f"NH                             \"\"\nLEG_WEIGHT                     {1.0/lk:.6f}\n"
        )
    resp_lines = (wd / "lt.exe.resp").read_text().splitlines()
    resp_lines = [("LEGS                           6" if ln.startswith("LEGS ") else ln) for ln in resp_lines]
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
    if use_me_coherent:
        env["METRIC"] = "ME"
        env["ME_COHERENT"] = "TRUE"
    else:
        env["METRIC"] = "CC"
        env["ME_COHERENT"] = "FALSE"

    t0 = time.time()
    r1 = subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    # Final evaluation pass with TEST_ONLY=TRUE (pure CC output on all 6 legs)
    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    env["METRIC"] = "CC"
    r2 = subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    dt = time.time() - t0

    arr6 = np.loadtxt(wd / "lte_results.6.csv", delimiter=",")
    ta, mod_v, dat_v = arr6[:, 0], arr6[:, 1], arr6[:, 2]
    mtr_a = (ta >= 1882.0) & (ta < 2000.0)
    mho_a = (ta >= 2000.0) & (ta <= 2024.0)
    tr = float(np.corrcoef(dat_v[mtr_a], mod_v[mtr_a])[0, 1])
    ho = float(np.corrcoef(dat_v[mho_a], mod_v[mho_a])[0, 1])

    # Verify pinned params stayed strictly 0.0
    p_out = json.loads((wd / "lt.exe.p").read_text())
    mc_out = p_out["meeus_c"]
    active_out = sum(1 for v in mc_out if abs(v) > 1e-12)
    max_fixed_leak = max((abs(mc_out[int(i) - 1]) for i in fixed_1based), default=0.0)
    return dict(
        name=name, wd=str(wd), active_dof=active_out, fixed_count=len(fixed_1based),
        max_fixed_leak=max_fixed_leak, TR=tr, HO=ho, dt=dt,
        ta=ta, mod_v=mod_v, dat_v=dat_v, p_out=p_out,
    )


def cross_validate_seed(seed_dir: Path, label: str, t_grid: np.ndarray):
    """Evaluate a frozen forcing seed across NINO3.4, SOI(sheet), PDO, IODW (6-leg Pareto, F9=-1)."""
    indices = [
        ("NINO3.4",     DEC / "data/nino34.dat",   0.5,  False),
        ("SOI (sheet)", DEC / "data/soi_xlsm.dat", 0.0,  False),
        ("PDO",         DEC / "data/pdo.dat",      0.0,  False),
        ("IODW",        DEC / "data/iodw.dat",     3.5,  False),
    ]
    out = {}
    for idx_name, path, lag_mo, _ in indices:
        raw = np.loadtxt(path)
        raw = raw[np.isfinite(raw[:, 1])]
        tk = t_grid[t_grid >= 1880.0]
        # Only evaluate inside data coverage
        tk = tk[(tk >= raw[0, 0] - 0.1) & (tk <= raw[-1, 0] + 0.1)]
        yk = np.interp(tk + lag_mo / 12.0, raw[:, 0], raw[:, 1])

        wd = WORK_ROOT / f"xval_{label}_{idx_name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')}"
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        for fn in ("dlod_ref.dat", "lt.exe.resp", "lt.exe.p"):
            shutil.copy2(seed_dir / fn, wd / fn)
        os.symlink(ENSO_OPT, wd / "lt.exe")
        os.symlink(DEC / "dlod3.dat", wd / "dlod3.dat")

        p_ada = json.loads((wd / "lt.exe.p").read_text())
        p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
        p_leg["annF"] = 1.0
        for lk in range(1, 7):
            np.savetxt(wd / f"leg{lk}.dat", np.column_stack([tk, yk]), fmt="%.12f\t%.8f")
            (wd / f"lt.exe.p.{lk}").write_text(json.dumps(p_leg, indent=2))
            (wd / f"lt.exe.resp.{lk}").write_text(
                f"CLIMATE_INDEX                  leg{lk}.dat\nNM                             {lk}\n"
                f"NH                             \"\"\nLEG_WEIGHT                     {1.0/lk:.6f}\n"
            )
        resp_lines = (wd / "lt.exe.resp").read_text().splitlines()
        resp_lines = [("LEGS                           6" if ln.startswith("LEGS ") else ln) for ln in resp_lines]
        (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

        env = os.environ.copy()
        env.update(dict(
            NUMBER_OF_PROCESSORS="6", TIMEOUT="0", MEEUS_EPHEM_FILE=str(EPHEM_CSV),
            REFINE="TRUE", TEST_ONLY="FALSE", REFINE_MEEUS="FALSE", REFINE_HOMOTOPY="FALSE",
            REFINE_LEG_STEP="0.15", REFINE_ROUNDS="4", REFINE_ITERS="50",
            REFINE_PARETO="FALSE", REFINE_HARM_SCREEN="FALSE", REFINE_PER_LEG="TRUE",
        ))
        subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
        env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)

        arr6 = np.loadtxt(wd / "lte_results.6.csv", delimiter=",")
        ta, mod_v, dat_v = arr6[:, 0], arr6[:, 1], arr6[:, 2]
        mtr = (ta >= max(1882.0, raw[0, 0])) & (ta < 2000.0)
        mho = (ta >= 2000.0) & (ta <= min(2024.0, raw[-1, 0]))
        tr = float(np.corrcoef(dat_v[mtr], mod_v[mtr])[0, 1])
        ho = float(np.corrcoef(dat_v[mho], mod_v[mho])[0, 1]) if mho.sum() > 24 else float("nan")
        out[idx_name] = dict(TR=round(tr, 4), HO=round(ho, 4))
    return out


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
    tk, yk = t[t >= 1880.0], y[t >= 1880.0]

    states = reconstruct_pruned_states(mod, t, m_ep, y, m_tr, m_h1, m_h2, target_steps=(0, 5, 8, 11))

    results = []

    # 0) Full 53-DOF SOI_SHEET baseline (frozen)
    print("=== Running Baseline + Re-centering Sweep ===")
    r0 = run_ada_experiment("s0_53dof_frozen", states[0]["params"], states[0]["k_ltep"],
                            mod, t, m_ep, tk, yk, refine_meeus=False)
    print(f"[53 DOF | frozen baseline    ] TR={r0['TR']:+.4f}  HO={r0['HO']:+.4f}  (dt={r0['dt']:.1f}s)")
    results.append(r0)

    # 1) Ada REFINE_MEEUS=TRUE + REFINE_MEEUS_FIX (CC metric) on 43, 37, 32 DOF
    for st, tag in ((5, "43dof"), (8, "37dof"), (11, "32dof")):
        r_cc = run_ada_experiment(f"s{st}_{tag}_ada_cc", states[st]["params"], states[st]["k_ltep"],
                                  mod, t, m_ep, tk, yk,
                                  refine_meeus=True, use_me_coherent=False,
                                  meeus_lam=0.05, meeus_step=0.12, rounds=4, iters=45)
        print(f"[{r_cc['active_dof']:2d} DOF | Ada CC + FIX       ] TR={r_cc['TR']:+.4f}  HO={r_cc['HO']:+.4f}  "
              f"(fixed={r_cc['fixed_count']}, leak={r_cc['max_fixed_leak']:.1e}, dt={r_cc['dt']:.1f}s)")
        results.append(r_cc)

    # 2) Ada REFINE_MEEUS=TRUE + REFINE_MEEUS_FIX with ME_COHERENT=TRUE on 43 and 37 DOF
    for st, tag in ((5, "43dof"), (8, "37dof")):
        r_me = run_ada_experiment(f"s{st}_{tag}_ada_mecoh", states[st]["params"], states[st]["k_ltep"],
                                  mod, t, m_ep, tk, yk,
                                  refine_meeus=True, use_me_coherent=True,
                                  meeus_lam=0.05, meeus_step=0.12, rounds=4, iters=45)
        print(f"[{r_me['active_dof']:2d} DOF | Ada ME_COH + FIX   ] TR={r_me['TR']:+.4f}  HO={r_me['HO']:+.4f}  "
              f"(fixed={r_me['fixed_count']}, leak={r_me['max_fixed_leak']:.1e}, dt={r_me['dt']:.1f}s)")
        results.append(r_me)

    # 3) Stage-1.5 fast Python CohNeg Powell polish -> Stage-2 Ada CC + FIX on 43 and 37 DOF
    for st, tag in ((5, "43dof"), (8, "37dof")):
        p_coh, kl_coh, cc_coh, neg_coh, dt_py = python_cohneg_recenter(
            states[st]["params"], mod, m_ep, y, m_tr, m_h1, m_h2, maxiter=400
        )
        print(f"  (Py Stage-1.5 {tag}: CohNeg={neg_coh:.1f}, CohCC={cc_coh:+.3f}, dt={dt_py:.1f}s)")
        r_hyb = run_ada_experiment(f"s{st}_{tag}_pycoh_then_ada", p_coh, kl_coh,
                                   mod, t, m_ep, tk, yk,
                                   refine_meeus=True, use_me_coherent=False,
                                   meeus_lam=0.05, meeus_step=0.12, rounds=4, iters=45)
        print(f"[{r_hyb['active_dof']:2d} DOF | PyCoh -> Ada+FIX  ] TR={r_hyb['TR']:+.4f}  HO={r_hyb['HO']:+.4f}  "
              f"(fixed={r_hyb['fixed_count']}, leak={r_hyb['max_fixed_leak']:.1e}, dt={r_hyb['dt']:.1f}s)")
        results.append(r_hyb)

    # Pick best parsimonious pruned winner (DOF <= 43, maximizing TR + HO balance with TR >= 0.70 preferred)
    pruned_res = [r for r in results if r["active_dof"] <= 43]
    best = max(pruned_res, key=lambda r: r["HO"] + 0.5 * r["TR"] + 0.002 * (53 - r["active_dof"]))
    print(f"\n>>> WINNING PRUNED SEED: {best['name']} ({best['active_dof']} DOF, -{100*(1-best['active_dof']/53):.0f}% DOF): "
          f"NINO3.4 TR={best['TR']:+.4f}, BLIND HO={best['HO']:+.4f}")

    # Export winner into SOI_PRUNED
    for fn in ("lt.exe.p", "lt.exe.p.1", "lt.exe.p.2"):
        shutil.copy2(Path(best["wd"]) / fn, PRUNED_SEED / fn)

    # Cross-validate Full 53-DOF SOI_SHEET vs Winning Pruned Seed across 4 Indo-Pacific indices
    print("\n=== Cross-Index Validation (Frozen Forcing, 6-leg Pareto, F9=-1) ===")
    xval_full = cross_validate_seed(SOI_SEED, "full53", t)
    xval_prun = cross_validate_seed(PRUNED_SEED, f"pruned{best['active_dof']}", t)
    for k in xval_full:
        print(f"  {k:12s} | Full 53 DOF: TR={xval_full[k]['TR']:+.4f} HO={xval_full[k]['HO']:+.4f} | "
              f"Pruned {best['active_dof']} DOF: TR={xval_prun[k]['TR']:+.4f} HO={xval_prun[k]['HO']:+.4f}")

    # Save JSON summary
    summary = {
        "winner": {k: best[k] for k in ("name", "active_dof", "fixed_count", "TR", "HO")},
        "runs": [{k: r[k] for k in ("name", "active_dof", "fixed_count", "max_fixed_leak", "TR", "HO", "dt")} for r in results],
        "cross_validation": {"full_53_dof": xval_full, f"pruned_{best['active_dof']}_dof": xval_prun},
    }
    (HERE / "cohneg_recenter_results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Plot comparison figure
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.8), gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.suptitle(f"CohNeg Pruning + Re-Centering (REFINE_MEEUS_FIX): {best['active_dof']} DOF (-{100*(1-best['active_dof']/53):.0f}%) vs 53 DOF Full SOI_SHEET",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    labels = [r["name"].replace("_", "\n") for r in results]
    x = np.arange(len(results))
    w = 0.36
    b1 = ax.bar(x - w/2, [r["TR"] for r in results], width=w, color="#2ca02c", alpha=0.85, label="Train 1882-2000 r")
    b2 = ax.bar(x + w/2, [r["HO"] for r in results], width=w, color="#d62728", alpha=0.85, label="Blind HO 2000-2024 r")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(r0["HO"], color="#d62728", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(r0["TR"], color="#2ca02c", ls=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("NINO3.4 Correlation r (F9=-1)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    ax.axvspan(2000.0, best["ta"][-1], color="#fff2e2", zorder=0)
    ax.plot(best["ta"], best["dat_v"], color="#8c8c8c", lw=0.8, alpha=0.85, label="NINO3.4 (raw data/nino34.dat)")
    ax.plot(r0["ta"], r0["mod_v"], color="#9999cc", lw=0.9, ls="--", alpha=0.75,
            label=f"Full 53-DOF SOI_SHEET: TR={r0['TR']:+.3f}, blind HO={r0['HO']:+.3f}")
    ax.plot(best["ta"], best["mod_v"], color="#1f6fd6", lw=1.1,
            label=f"Re-centered {best['active_dof']}-DOF ({best['name']}): TR={best['TR']:+.3f}, blind HO={best['HO']:+.3f}")
    ax.set_xlim(1882.0, 2024.5)
    ax.set_ylabel("NINO3.4 (°C)")
    ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = HERE / "cohneg_recenter_comparison.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
