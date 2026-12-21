#!/usr/bin/env python3
"""Phase-Coherent Split-Half NegEntropy (CohCV) Evaluation on the Atlantic Basin:
  - AMO-family: AMO VO (amo_ersst_vo.dat), AMO (amo.dat), TNA (tna.dat)
  - High-latitude / atmospheric: NAO (nao.dat)
  - Baltic Sea Level: Baltic MSL (baltic.dat) & Baltic 3pt NA (baltic_3pt_na.dat)

Tests:
  1. Basis & Operator screen (strictly inside 1882-2000 via CohCV, zero 2000+ leakage):
     AMO_SHEET (51 DOF), SOI_SHEET (53 DOF), TnoNa (pure Mm), across U(t) vs dU/dt.
  2. Split-half CohCV backward tidal pruning on AMO VO, Joint AMO+TNA, NAO, and Baltic MSL
     to compare which tidal factors survive in the Atlantic/high-latitude vs Equatorial Pacific.
  3. Stage-2 Ada lt.exe polish (frozen forcing + CohCV auto-extracted windings, F9=-1)
     on AMO VO, TNA, NAO, and Baltic MSL.
"""
from __future__ import annotations
import copy, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_mm_py"))

import na_forcing_model as nm
import na_forcing_tnona_model as tnm
from cohneg_sweet_spot import cohneg_fft, build_term_groups, zero_group, count_active_meeus_dof
from cohcv_pruner import coh_cv_eval
from cohneg_recenter_experiment import params_to_meeus_c

AMO_SEED = DEC / "atlantic_seed/AMO_SHEET"
SOI_SEED = DEC / "pacific_sheet_seed/SOI_SHEET"
EPHEM_CSV = HERE / "ephemeris.csv"
ENSO_OPT = DEC.parent / "Feb2026/enso_opt"
WORK_ROOT = DEC / "mm_harmonic_exp/atlantic_negentropy"


def load_index(fname: str, t_grid: np.ndarray, lag_mo: float = 0.0):
    raw = np.loadtxt(DEC / "data" / fname)
    raw = raw[np.isfinite(raw[:, 1])]
    y = np.interp(t_grid + lag_mo / 12.0, raw[:, 0], raw[:, 1])
    t_end = float(min(2024.0, raw[-1, 0]))
    return y, t_end


def cohcv_prune_single(p_init: nm.NAForcingParams, mod: nm.NAForcingModel,
                       m_ep: np.ndarray, y: np.ndarray,
                       m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray, m_ho: np.ndarray,
                       use_deriv: bool = False, n_peaks: int = 5):
    p_cur = copy.deepcopy(p_init)
    groups = build_term_groups(p_cur)
    dof0 = count_active_meeus_dof(p_cur)

    def get_U(p):
        R = mod.compute_forcing(p)["R"][m_ep]
        if use_deriv:
            dR = np.gradient(R)
            return dR
        return R

    U_cur = get_U(p_cur)
    cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U_cur, y, m_tr, m_h1, m_h2, m_ho, n_peaks=n_peaks)
    hist = [dict(step=0, dropped="NONE", dof=dof0, coh_cv=cv, r12=r12, r21=r21,
                 coh_neg=neg, coh_cc=cc, r_tr=tr, r_ho=ho,
                 k_ltep=[round(x, 3) for x in kl], params=copy.deepcopy(p_cur))]

    rem = list(groups)
    step = 0
    while len(rem) > 3:
        step += 1
        best = None
        for idx, (gname, specs, _) in enumerate(rem):
            p_try = zero_group(p_cur, specs)
            U_try = get_U(p_try)
            if not np.all(np.isfinite(U_try[m_tr])) or U_try[m_tr].std() < 1e-6:
                continue
            cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t = coh_cv_eval(
                U_try, y, m_tr, m_h1, m_h2, m_ho, n_peaks=n_peaks
            )
            if best is None or cv_t > best[0]:
                best = (cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t, idx, gname, p_try)
        if best is None:
            break
        cv_t, r12_t, r21_t, neg_t, cc_t, tr_t, ho_t, kl_t, idx, gname, p_cur = best
        rem.pop(idx)
        dof_now = count_active_meeus_dof(p_cur)
        hist.append(dict(step=step, dropped=gname, dof=dof_now, coh_cv=cv_t, r12=r12_t, r21=r21_t,
                         coh_neg=neg_t, coh_cc=cc_t, r_tr=tr_t, r_ho=ho_t,
                         k_ltep=[round(x, 3) for x in kl_t], params=copy.deepcopy(p_cur)))
        if dof_now <= 14:
            break
    # Also record surviving terms at end
    surviving = [g[0] for g in rem]
    return hist, surviving


def run_ada_frozen(name: str, seed_dir: Path, p_seed: nm.NAForcingParams, k_ltep: list[float],
                   mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray,
                   y: np.ndarray, t_end: float, n_legs: int = 5):
    wd = WORK_ROOT / name
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(seed_dir / fn, wd / fn)
    os.symlink(ENSO_OPT, wd / "lt.exe")
    os.symlink(DEC / "dlod3.dat", wd / "dlod3.dat")
    if not (wd.parent / "dlod3.dat").exists():
        os.symlink(DEC / "dlod3.dat", wd.parent / "dlod3.dat")

    U_sw = mod.compute_forcing(p_seed)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_exact = float(U_sw[idx_25] + (p_seed.C8 / p_seed.B8) * U_sw[idx_25 - 1])

    p_ada = json.loads((seed_dir / "lt.exe.p").read_text())
    p_ada["meeus_c"] = params_to_meeus_c(p_seed)
    p_ada["init"] = iA_exact
    # Ensure ltep has at least n_legs entries
    ks = sorted(k_ltep)
    if len(ks) < n_legs:
        ks = sorted(p_ada["ltep"])[:n_legs]
    p_ada["ltep"] = ks[:n_legs]
    (wd / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))

    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0

    mask_k = (t >= 1880.0) & (t <= t_end + 0.05)
    tk, yk = t[mask_k], y[mask_k]
    for lk in range(1, n_legs + 1):
        np.savetxt(wd / f"leg{lk}.dat", np.column_stack([tk, yk]), fmt="%.12f\t%.8f")
        (wd / f"lt.exe.p.{lk}").write_text(json.dumps(p_leg, indent=2))
        (wd / f"lt.exe.resp.{lk}").write_text(
            f"CLIMATE_INDEX                  leg{lk}.dat\nNM                             {lk}\n"
            f"NH                             \"\"\nLEG_WEIGHT                     {1.0/lk:.6f}\n"
        )
    resp_lines = (wd / "lt.exe.resp").read_text().splitlines()
    resp_lines = [(f"LEGS                           {n_legs}" if ln.startswith("LEGS ") else ln) for ln in resp_lines]
    # Ensure F9=-1 (unfiltered)
    resp_lines = [("F9                             -1" if ln.startswith("F9 ") else ln) for ln in resp_lines]
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update(dict(
        NUMBER_OF_PROCESSORS="6", TIMEOUT="0", MEEUS_EPHEM_FILE=str(EPHEM_CSV),
        REFINE="TRUE", TEST_ONLY="FALSE", REFINE_MEEUS="FALSE", REFINE_HOMOTOPY="FALSE",
        REFINE_LEG_STEP="0.15", REFINE_ROUNDS="4", REFINE_ITERS="50",
        REFINE_PARETO="FALSE", REFINE_HARM_SCREEN="FALSE", REFINE_PER_LEG="TRUE",
    ))
    t0 = time.time()
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    dt = time.time() - t0

    arr = np.loadtxt(wd / f"lte_results.{n_legs}.csv", delimiter=",")
    ta, mod_v, dat_v = arr[:, 0], arr[:, 1], arr[:, 2]
    mtr = (ta >= 1882.0) & (ta < 2000.0)
    mho = (ta >= 2000.0) & (ta <= min(2024.0, t_end))
    tr = float(np.corrcoef(dat_v[mtr], mod_v[mtr])[0, 1])
    ho = float(np.corrcoef(dat_v[mho], mod_v[mho])[0, 1])
    return dict(name=name, TR=tr, HO=ho, dt=dt, ta=ta, mod_v=mod_v, dat_v=dat_v)


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    p_amo = nm.NAForcingParams.from_json(HERE / "seed_AMO.json")
    p_soi = nm.NAForcingParams.from_json(HERE / "seed_SOI.json")
    U_amo = mod.compute_forcing(p_amo)["R"][m_ep]
    U_soi = mod.compute_forcing(p_soi)["R"][m_ep]

    # TnoNa forcing on the exact same ephemeris grid
    p_tn = json.loads((DEC / "na_forcing_mm_py/seed_tnona.json").read_text())
    res_tn = tnm.forward(mod.t, mod.K * 400000.0, mod.J, p_tn)
    U_tno = res_tn["U"][m_ep]

    bases = [
        ("AMO_SHEET (51 DOF)", U_amo, False, p_amo, AMO_SEED),
        ("AMO_SHEET dU/dt",    np.gradient(U_amo), True, p_amo, AMO_SEED),
        ("SOI_SHEET (53 DOF)", U_soi, False, p_soi, SOI_SEED),
        ("SOI_SHEET dU/dt",    np.gradient(U_soi), True, p_soi, SOI_SEED),
        ("TnoNa (pure Mm)",    U_tno, False, None, None),
        ("TnoNa dU/dt",        np.gradient(U_tno), True, None, None),
    ]

    targets = [
        ("AMO VO",        "amo_ersst_vo.dat",  5),
        ("AMO (raw)",     "amo.dat",           5),
        ("TNA",           "tna.dat",           5),
        ("NAO",           "nao.dat",           5),
        ("Baltic MSL",    "baltic.dat",        5),
        ("Baltic 3pt NA", "baltic_3pt_na.dat", 5),
    ]

    print("=== 1. Basis & Operator Screen (Strictly 1882-2000 CohCV, Zero 2000+ Leakage) ===")
    screen_summary = {}
    for tname, fname, npk in targets:
        y, t_end = load_index(fname, t, lag_mo=0.0)
        m_ho = (t >= 2000.0) & (t <= t_end)
        print(f"\n--- {tname} ({fname}, t_end={t_end:.1f}) ---")
        screen_summary[tname] = {}
        for bname, U_b, is_d, _, _ in bases:
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U_b, y, m_tr, m_h1, m_h2, m_ho, n_peaks=npk)
            screen_summary[tname][bname] = dict(
                coh_cv=round(cv, 4), r12=round(r12, 4), r21=round(r21, 4),
                coh_neg=round(neg, 1), r_tr=round(tr, 4), r_ho=round(ho, 4),
                k_ltep=[round(x, 3) for x in kl],
            )
            print(f"  {bname:20s} | CohCV={cv:+.4f} (H1->2={r12:+.3f}, H2->1={r21:+.3f}) | "
                  f"auto-{npk}w TR={tr:+.3f} BLIND_HO={ho:+.3f}")

    # 2. Split-Half CohCV Backward Pruning on AMO VO, TNA, NAO, Baltic MSL
    print("\n=== 2. Split-Half CohCV Backward Tidal Pruning (1882-2000) ===")
    prune_specs = [
        ("AMO VO",     "amo_ersst_vo.dat",  p_amo, AMO_SEED, False, 5),
        ("TNA",        "tna.dat",           p_amo, AMO_SEED, False, 5),
        ("NAO (AMO)",  "nao.dat",           p_amo, AMO_SEED, False, 5),
        ("NAO (SOI)",  "nao.dat",           p_soi, SOI_SEED, False, 5),
        ("Baltic MSL", "baltic.dat",        p_amo, AMO_SEED, False, 5),
        ("Baltic 3pt", "baltic_3pt_na.dat", p_amo, AMO_SEED, False, 5),
    ]

    prune_results = {}
    sweet_seeds = {}
    for label, fname, p0, sdir, is_d, npk in prune_specs:
        y, t_end = load_index(fname, t, lag_mo=0.0)
        m_ho = (t >= 2000.0) & (t <= t_end)
        hist, surv = cohcv_prune_single(p0, mod, m_ep, y, m_tr, m_h1, m_h2, m_ho, use_deriv=is_d, n_peaks=npk)
        max_cv = max(h["coh_cv"] for h in hist)
        elig = [h for h in hist if h["coh_cv"] >= 0.96 * max_cv]
        sweet = min(elig, key=lambda h: h["dof"])
        h0 = hist[0]
        print(f"\n[{label:11s}] Full {h0['dof']} DOF: CohCV={h0['coh_cv']:+.4f}, TR={h0['r_tr']:+.3f}, HO={h0['r_ho']:+.3f}")
        print(f"             Sweet {sweet['dof']:2d} DOF (-{100*(1-sweet['dof']/h0['dof']):.0f}%): "
              f"CohCV={sweet['coh_cv']:+.4f}, TR={sweet['r_tr']:+.3f}, BLIND_HO={sweet['r_ho']:+.3f}")
        print(f"             First 5 dropped : {[h['dropped'] for h in hist[1:6]]}")
        print(f"             Core <=16 DOF   : {surv}")
        prune_results[label] = dict(
            full={k: h0[k] for k in ("dof", "coh_cv", "r_tr", "r_ho", "k_ltep")},
            sweet={k: sweet[k] for k in ("step", "dof", "coh_cv", "r_tr", "r_ho", "k_ltep")},
            first5_dropped=[h["dropped"] for h in hist[1:6]],
            core_surviving=surv,
            history=[{k: h[k] for k in ("step", "dropped", "dof", "coh_cv", "r_tr", "r_ho")} for h in hist],
        )
        sweet_seeds[label] = (h0, sweet, fname, sdir, npk)

    # 3. Stage-2 Ada lt.exe polish (frozen forcing + CohCV auto-windings) on AMO VO, TNA, NAO, Baltic MSL
    print("\n=== 3. Stage-2 Ada lt.exe Polish (Frozen Forcing + CohCV Auto-Windings, F9=-1) ===")
    ada_summary = {}
    ada_series = {}
    for label in ("AMO VO", "TNA", "NAO (AMO)", "Baltic MSL"):
        h0, sweet, fname, sdir, npk = sweet_seeds[label]
        y, t_end = load_index(fname, t, lag_mo=0.0)
        tag = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
        r_full = run_ada_frozen(f"{tag}_full", sdir, h0["params"], h0["k_ltep"], mod, t, m_ep, y, t_end, n_legs=npk)
        r_sw   = run_ada_frozen(f"{tag}_sweet", sdir, sweet["params"], sweet["k_ltep"], mod, t, m_ep, y, t_end, n_legs=npk)
        print(f"  {label:11s} | Full {h0['dof']:2d} DOF: TR={r_full['TR']:+.4f} HO={r_full['HO']:+.4f} | "
              f"Pruned {sweet['dof']:2d} DOF (-{100*(1-sweet['dof']/h0['dof']):.0f}%): TR={r_sw['TR']:+.4f} HO={r_sw['HO']:+.4f}")
        ada_summary[label] = dict(
            full_dof=h0["dof"], full_TR=round(r_full["TR"], 4), full_HO=round(r_full["HO"], 4),
            sweet_dof=sweet["dof"], sweet_TR=round(r_sw["TR"], 4), sweet_HO=round(r_sw["HO"], 4),
        )
        ada_series[label] = (r_full, r_sw, h0["dof"], sweet["dof"])

    # Save JSON
    out_json = HERE / "atlantic_negentropy_results.json"
    out_json.write_text(json.dumps({
        "basis_screen": screen_summary,
        "pruning": prune_results,
        "stage2_ada": ada_summary,
    }, indent=2) + "\n")
    print("\nSaved", out_json)

    # 4. Plot 4x2 summary figure: Left = CohCV vs Blind HO pruning curve; Right = Stage-2 Ada time series
    fig, axes = plt.subplots(4, 2, figsize=(15, 13.5), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.suptitle("Phase-Coherent Split-Half NegEntropy (CohCV) — Atlantic Basin, NAO & Baltic MSL (F9 = -1)",
                 fontsize=13, fontweight="bold")

    for row, label in enumerate(("AMO VO", "TNA", "NAO (AMO)", "Baltic MSL")):
        pr = prune_results[label]
        hist = pr["history"]
        dofs = [h["dof"] for h in hist]
        cvs  = [h["coh_cv"] for h in hist]
        hos  = [h["r_ho"] for h in hist]
        trs  = [h["r_tr"] for h in hist]
        sw_dof = pr["sweet"]["dof"]

        ax = axes[row, 0]
        ax.plot(dofs, cvs, "o-", color="#1f77b4", lw=1.6, ms=4, label="Train CohCV (1882-1941 <-> 1941-2000)")
        ax.plot(dofs, hos, "s--", color="#d62728", lw=1.4, ms=4, label="Blind HO 2000-2024 (auto-5w)")
        ax.plot(dofs, trs, "^:", color="#2ca02c", lw=1.1, ms=3.5, alpha=0.8, label="Train 1882-2000 (auto-5w)")
        ax.axvline(sw_dof, color="#ff7f0e", ls="--", lw=1.3)
        ax.invert_xaxis()
        ax.set_title(f"{label} — Pruning Curve (Sweet spot: {sw_dof} DOF)", fontsize=10, fontweight="bold")
        ax.set_ylabel("r")
        if row == 3:
            ax.set_xlabel("Active Tidal DOF (pruned left -> right)")
        if row == 0:
            ax.legend(loc="lower left", fontsize=7.5, frameon=False)
        ax.grid(True, alpha=0.3)

        r_full, r_sw, d_full, d_sw = ada_series[label]
        ax2 = axes[row, 1]
        ax2.axvspan(2000.0, r_full["ta"][-1], color="#fff2e2", zorder=0)
        ax2.plot(r_full["ta"], r_full["dat_v"], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{label} data")
        ax2.plot(r_full["ta"], r_full["mod_v"], color="#9999cc", lw=0.85, ls="--", alpha=0.75,
                 label=f"Full {d_full} DOF: TR={r_full['TR']:+.3f}, HO={r_full['HO']:+.3f}")
        ax2.plot(r_sw["ta"], r_sw["mod_v"], color="#1f6fd6", lw=1.05,
                 label=f"Pruned {d_sw} DOF: TR={r_sw['TR']:+.3f}, HO={r_sw['HO']:+.3f}")
        ax2.set_xlim(1882.0, 2024.5)
        ax2.set_title(f"{label} — Stage-2 Ada lt.exe (Frozen Forcing + CohCV Auto-Windings)", fontsize=10, fontweight="bold")
        if row == 3:
            ax2.set_xlabel("Year (shaded: blind holdout 2000-2024)")
        ax2.legend(loc="upper left", fontsize=7.8, frameon=False)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = HERE / "atlantic_negentropy_eval.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
