#!/usr/bin/env python3
"""High-Latitude Tidal Basis NegEntropy (CohCV) Test for NAO, Baltic MSL, and AO.

Tests:
  A. Physically motivated high-latitude subsets of AMO_SHEET (zero retuning):
     - HL-Decl-15 : K/L + dec(cos, cos2) + tropical(27.32d) + nodal(18.6y)
     - HL-Ultra-19: + Mf(13.66d) + nodal/2(9.3y) + B11,B12,C13,C14
     - HL-Core-25 : + Mf'(13.63d) + Mt(9.13d) + evective(27.09d)
     - HL-Full-51 : Full AMO_SHEET baseline
  B. Joint Multi-Index Split-Half CohCV backward pruning on (NAO + Baltic MSL)
     strictly inside 1882-2000 (zero 2000+ leakage!) to isolate the shared
     high-latitude North Atlantic / Baltic tidal core.
  C. Delayed-differential operator screen:
     U_dd(t) = (1 - alpha) * U(t) + alpha * (U(t) - U(t - tau)) / std_ratio
     over alpha in {0.0, 0.25, 0.5, 0.75, 1.0} and tau in {1, 2, 3, 6, 12} mo,
     selected strictly on 1882-2000 CohCV.
  D. Stage-2 Ada lt.exe polish (frozen forcing + CohCV auto-windings, F9=-1)
     on NAO, Baltic MSL, Baltic 3pt NA, and AO.
"""
from __future__ import annotations
import copy, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import na_forcing_model as nm
from cohneg_sweet_spot import build_term_groups, zero_group, count_active_meeus_dof
from cohcv_pruner import coh_cv_eval
from atlantic_negentropy_eval import load_index, run_ada_frozen

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
AMO_SEED = DEC / "atlantic_seed/AMO_SHEET"
EPHEM_CSV = HERE / "ephemeris.csv"
HL_SEED_DIR = DEC / "atlantic_seed/HL_PRUNED"


def make_subset(p_base: nm.NAForcingParams, keep_cos_rows: set[int],
                keep_poly: set[str], keep_dec: set[str]) -> nm.NAForcingParams:
    p = copy.deepcopy(p_base)
    for attr in ("B10", "B11", "B12", "C12", "B13", "C13", "B14", "C14"):
        if attr not in keep_poly:
            setattr(p, attr, 0.0)
    if "abs_sin" not in keep_dec:
        p.B21 = 0.0
    if "cos" not in keep_dec:
        p.B22 = 0.0; p.B23 = 0.0
    if "cos2" not in keep_dec:
        p.B24 = 0.0; p.B25 = 0.0
    for r in nm.ALL_COS_ROWS:
        if r not in keep_cos_rows:
            lbl, _, _, fr = p.cosines[str(r)]
            p.cosines[str(r)] = [lbl, 0.0, 0.0, fr]
    return p


def joint_cohcv_prune(p_init: nm.NAForcingParams, mod: nm.NAForcingModel,
                      m_ep: np.ndarray, ys: dict[str, tuple[np.ndarray, np.ndarray]],
                      m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
                      n_peaks: int = 5):
    """Joint split-half CohCV backward pruning across multiple indices (strictly 1882-2000)."""
    p_cur = copy.deepcopy(p_init)
    groups = build_term_groups(p_cur)
    dof0 = count_active_meeus_dof(p_cur)

    def eval_all(p):
        U = mod.compute_forcing(p)["R"][m_ep]
        if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
            return None
        per = {}
        for name, (y, m_ho) in ys.items():
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=n_peaks)
            per[name] = dict(coh_cv=cv, r_tr=tr, r_ho=ho, k_ltep=[round(x, 3) for x in kl])
        joint_cv = float(np.mean([per[k]["coh_cv"] for k in ys]))
        joint_ho = float(np.mean([per[k]["r_ho"] for k in ys]))
        return joint_cv, joint_ho, per

    jcv, jho, per = eval_all(p_cur)
    hist = [dict(step=0, dropped="NONE", dof=dof0, joint_cv=jcv, joint_ho=jho,
                 per=per, params=copy.deepcopy(p_cur))]
    rem = list(groups)
    step = 0
    while len(rem) > 3:
        step += 1
        best = None
        for idx, (gname, specs, _) in enumerate(rem):
            p_try = zero_group(p_cur, specs)
            ev = eval_all(p_try)
            if ev is None:
                continue
            if best is None or ev[0] > best[0]:
                best = (ev[0], ev[1], ev[2], idx, gname, p_try)
        if best is None:
            break
        jcv, jho, per, idx, gname, p_cur = best
        rem.pop(idx)
        dof_now = count_active_meeus_dof(p_cur)
        hist.append(dict(step=step, dropped=gname, dof=dof_now, joint_cv=jcv, joint_ho=jho,
                         per=per, params=copy.deepcopy(p_cur)))
        if dof_now <= 14:
            break
    return hist, [g[0] for g in rem]


def delay_diff_screen(U: np.ndarray, y: np.ndarray, m_tr: np.ndarray, m_h1: np.ndarray,
                      m_h2: np.ndarray, m_ho: np.ndarray, n_peaks: int = 5):
    """Screen delayed-differential operator U_dd(t) = (1-a)*U(t) + a*s*(U(t) - U(t-tau))
    strictly inside 1882-2000 by CohCV."""
    best = None
    u_std = float(U[m_tr].std()) + 1e-12
    for tau in (1, 2, 3, 6, 12):
        dU = np.zeros_like(U)
        dU[tau:] = U[tau:] - U[:-tau]
        dU[:tau] = dU[tau]
        d_std = float(dU[m_tr].std()) + 1e-12
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            if alpha == 0.0 and tau > 1:
                continue
            U_dd = (1.0 - alpha) * (U / u_std) + alpha * (dU / d_std)
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U_dd, y, m_tr, m_h1, m_h2, m_ho, n_peaks=n_peaks)
            if best is None or cv > best["coh_cv"]:
                best = dict(alpha=alpha, tau_mo=tau, coh_cv=round(cv, 4),
                            r_tr=round(tr, 4), r_ho=round(ho, 4))
    return best


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    p_amo = nm.NAForcingParams.from_json(HERE / "seed_AMO.json")

    # Load targets
    target_files = [
        ("NAO",           "nao.dat"),
        ("Baltic MSL",    "baltic.dat"),
        ("Baltic 3pt NA", "baltic_3pt_na.dat"),
        ("AO",            "ao.dat"),
    ]
    data = {}
    for name, fn in target_files:
        y, t_end = load_index(fn, t, lag_mo=0.0)
        m_ho = (t >= 2000.0) & (t <= t_end)
        data[name] = (y, m_ho, t_end)

    # A. Physically motivated High-Latitude subsets (zero retuning)
    # Cosine rows: 27=Mf, 28=nodal/2, 32=nodal, 37=Mf', 38=evective, 39=tropical, 40=Mt
    subsets = [
        ("HL-Full-51 (AMO_SHEET)", p_amo),
        ("HL-Core-28 (decl+trop+Mf+nodal+Mt)",
         make_subset(p_amo, {27, 28, 32, 37, 38, 39, 40}, {"B11", "B12", "C12", "C13", "C14"}, {"cos", "cos2"})),
        ("HL-Ultra-22 (decl+trop+Mf+nodal)",
         make_subset(p_amo, {27, 28, 32, 39}, {"B11", "B12", "C13", "C14"}, {"cos", "cos2"})),
        ("HL-Decl-16 (decl+trop+nodal)",
         make_subset(p_amo, {32, 39}, {"B11", "C13", "C14"}, {"cos", "cos2"})),
    ]

    print("=== A. Physically Motivated High-Latitude Subsets (Zero Retuning, Auto-5w) ===")
    subset_summary = {}
    for sname, ps in subsets:
        dof = count_active_meeus_dof(ps)
        U = mod.compute_forcing(ps)["R"][m_ep]
        print(f"\n[{sname} | active DOF={dof}]")
        subset_summary[sname] = {"dof": dof, "targets": {}}
        for tname, (y, m_ho, _) in data.items():
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
            subset_summary[sname]["targets"][tname] = dict(
                coh_cv=round(cv, 4), r_tr=round(tr, 4), r_ho=round(ho, 4), k_ltep=[round(x, 3) for x in kl]
            )
            print(f"  {tname:14s} | CohCV={cv:+.4f} | auto-5w TR={tr:+.3f} BLIND_HO={ho:+.3f}")

    # B. Joint Multi-Index CohCV Backward Pruning on NAO + Baltic MSL (strictly 1882-2000!)
    print("\n=== B. Joint Multi-Index CohCV Pruning on (NAO + Baltic MSL) ===")
    joint_ys = {k: (data[k][0], data[k][1]) for k in ("NAO", "Baltic MSL")}
    jhist, jcore = joint_cohcv_prune(p_amo, mod, m_ep, joint_ys, m_tr, m_h1, m_h2, n_peaks=5)
    for h in jhist:
        p_nao = h["per"]["NAO"]
        p_bal = h["per"]["Baltic MSL"]
        print(f"Step {h['step']:2d} | DOF={h['dof']:2d} | JointCV={h['joint_cv']:+.4f} | "
              f"NAO: CV={p_nao['coh_cv']:+.3f} HO={p_nao['r_ho']:+.3f} | "
              f"Baltic: CV={p_bal['coh_cv']:+.3f} HO={p_bal['r_ho']:+.3f} | drop {h['dropped']}")
    print(f"Joint <=16 DOF core: {jcore}")

    max_jcv = max(h["joint_cv"] for h in jhist)
    elig = [h for h in jhist if h["joint_cv"] >= 0.97 * max_jcv]
    jsweet = min(elig, key=lambda h: h["dof"])
    # Also find most parsimonious >= 0.90 * max_jcv
    elig_p = [h for h in jhist if h["joint_cv"] >= 0.90 * max_jcv]
    jpars = min(elig_p, key=lambda h: h["dof"])
    print(f"\n>>> JOINT SWEET SPOT (>=97% peak JointCV): Step {jsweet['step']}, DOF={jsweet['dof']} (-{100*(1-jsweet['dof']/51):.0f}%), "
          f"JointCV={jsweet['joint_cv']:+.4f}, NAO HO={jsweet['per']['NAO']['r_ho']:+.3f}, Baltic HO={jsweet['per']['Baltic MSL']['r_ho']:+.3f}")
    print(f">>> JOINT PARSIMONIOUS (>=90% peak JointCV): Step {jpars['step']}, DOF={jpars['dof']} (-{100*(1-jpars['dof']/51):.0f}%), "
          f"JointCV={jpars['joint_cv']:+.4f}, NAO HO={jpars['per']['NAO']['r_ho']:+.3f}, Baltic HO={jpars['per']['Baltic MSL']['r_ho']:+.3f}")

    # C. Delayed-Differential Operator Screen on Joint Sweet Spot & HL-Core-28
    print("\n=== C. Delayed-Differential Operator Screen (1882-2000 CohCV) ===")
    U_jsw = mod.compute_forcing(jsweet["params"])["R"][m_ep]
    dd_summary = {}
    for tname, (y, m_ho, _) in data.items():
        base_cv, _, _, _, _, base_tr, base_ho, _ = coh_cv_eval(U_jsw, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
        dd = delay_diff_screen(U_jsw, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
        dd_summary[tname] = {"direct": dict(coh_cv=round(base_cv, 4), r_tr=round(base_tr, 4), r_ho=round(base_ho, 4)),
                             "best_dd": dd}
        print(f"  {tname:14s} | Direct: CV={base_cv:+.4f} HO={base_ho:+.3f} | "
              f"Best DD (a={dd['alpha']:.2f}, tau={dd['tau_mo']:2d}m): CV={dd['coh_cv']:+.4f} TR={dd['r_tr']:+.3f} HO={dd['r_ho']:+.3f}")

    # D. Stage-2 Ada lt.exe Polish on NAO, Baltic MSL, Baltic 3pt NA, AO
    # Compare Full 51-DOF AMO_SHEET vs Joint Sweet Spot vs Joint Parsimonious
    print("\n=== D. Stage-2 Ada lt.exe Polish (Frozen Forcing + CohCV Auto-Windings, F9=-1) ===")
    ada_res = {}
    ada_series = {}
    for tname, (y, m_ho, t_end) in data.items():
        tag = tname.lower().replace(" ", "_")
        # Re-extract auto-5w for each seed
        U_full = mod.compute_forcing(p_amo)["R"][m_ep]
        _, _, _, _, _, _, _, kl_full = coh_cv_eval(U_full, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
        _, _, _, _, _, _, _, kl_jsw = coh_cv_eval(U_jsw, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
        U_jpr = mod.compute_forcing(jpars["params"])["R"][m_ep]
        _, _, _, _, _, _, _, kl_jpr = coh_cv_eval(U_jpr, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)

        r_full = run_ada_frozen(f"hl_{tag}_full51", AMO_SEED, p_amo, kl_full, mod, t, m_ep, y, t_end, n_legs=5)
        r_jsw  = run_ada_frozen(f"hl_{tag}_jsw{jsweet['dof']}", AMO_SEED, jsweet["params"], kl_jsw, mod, t, m_ep, y, t_end, n_legs=5)
        r_jpr  = run_ada_frozen(f"hl_{tag}_jpr{jpars['dof']}", AMO_SEED, jpars["params"], kl_jpr, mod, t, m_ep, y, t_end, n_legs=5)
        print(f"  {tname:14s} | Full 51: TR={r_full['TR']:+.4f} HO={r_full['HO']:+.4f} | "
              f"Joint {jsweet['dof']} DOF: TR={r_jsw['TR']:+.4f} HO={r_jsw['HO']:+.4f} | "
              f"Pars {jpars['dof']} DOF: TR={r_jpr['TR']:+.4f} HO={r_jpr['HO']:+.4f}")
        ada_res[tname] = dict(
            full51=dict(TR=round(r_full["TR"], 4), HO=round(r_full["HO"], 4)),
            joint_sweet=dict(dof=jsweet["dof"], TR=round(r_jsw["TR"], 4), HO=round(r_jsw["HO"], 4)),
            joint_pars=dict(dof=jpars["dof"], TR=round(r_jpr["TR"], 4), HO=round(r_jpr["HO"], 4)),
        )
        ada_series[tname] = (r_full, r_jsw, r_jpr)

    # Save JSON
    out_json = HERE / "high_lat_negentropy_results.json"
    out_json.write_text(json.dumps({
        "subsets": subset_summary,
        "joint_pruning": {
            "sweet": dict(step=jsweet["step"], dof=jsweet["dof"], joint_cv=round(jsweet["joint_cv"], 4),
                          per=jsweet["per"]),
            "parsimonious": dict(step=jpars["step"], dof=jpars["dof"], joint_cv=round(jpars["joint_cv"], 4),
                                 per=jpars["per"]),
            "core_le16": jcore,
            "history": [dict(step=h["step"], dropped=h["dropped"], dof=h["dof"],
                             joint_cv=round(h["joint_cv"], 4), joint_ho=round(h["joint_ho"], 4),
                             nao_cv=round(h["per"]["NAO"]["coh_cv"], 4), nao_ho=round(h["per"]["NAO"]["r_ho"], 4),
                             bal_cv=round(h["per"]["Baltic MSL"]["coh_cv"], 4), bal_ho=round(h["per"]["Baltic MSL"]["r_ho"], 4))
                        for h in jhist],
        },
        "delay_diff": dd_summary,
        "stage2_ada": ada_res,
    }, indent=2) + "\n")
    print("\nSaved", out_json)

    # Plot summary figure: Top = Joint Pruning Curve; Bottom 3 rows = NAO, Baltic MSL, AO Stage-2 Ada
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 13.5), gridspec_kw={"height_ratios": [1.15, 1.0, 1.0, 1.0]})
    fig.suptitle("High-Latitude Joint (NAO + Baltic MSL) CohCV Pruning & Stage-2 Ada Polish (F9 = -1)",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    dofs = [h["dof"] for h in jhist]
    ax.plot(dofs, [h["joint_cv"] for h in jhist], "o-", color="#1f77b4", lw=1.8, ms=4.5, label="Joint Train CohCV (NAO + Baltic MSL, 1882-2000)")
    ax.plot(dofs, [h["per"]["NAO"]["r_ho"] for h in jhist], "s--", color="#d62728", lw=1.4, ms=4, label="NAO Blind HO 2000-2023 (auto-5w)")
    ax.plot(dofs, [h["per"]["Baltic MSL"]["r_ho"] for h in jhist], "^--", color="#2ca02c", lw=1.4, ms=4, label="Baltic MSL Blind HO 2000-2024 (auto-5w)")
    ax.axvline(jsweet["dof"], color="#ff7f0e", ls="--", lw=1.4)
    ax.axvline(jpars["dof"], color="#9467bd", ls=":", lw=1.4)
    ax.text(jsweet["dof"] - 0.5, 0.36, f"Joint Sweet\n({jsweet['dof']} DOF)", color="#d95f02", fontsize=8.5, fontweight="bold", ha="right")
    ax.text(jpars["dof"] - 0.5, 0.25, f"Parsimonious\n({jpars['dof']} DOF)", color="#6a3d9a", fontsize=8.5, fontweight="bold", ha="right")
    ax.invert_xaxis()
    ax.set_xlabel("Active Tidal Forcing DOF (pruned left -> right)")
    ax.set_ylabel("Correlation r")
    ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    ax.grid(True, alpha=0.3)

    for idx, tname in enumerate(("NAO", "Baltic MSL", "AO"), start=1):
        r_full, r_jsw, r_jpr = ada_series[tname]
        ax = axes[idx]
        ax.axvspan(2000.0, r_full["ta"][-1], color="#fff2e2", zorder=0)
        ax.plot(r_full["ta"], r_full["dat_v"], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{tname} data")
        ax.plot(r_full["ta"], r_full["mod_v"], color="#9999cc", lw=0.85, ls="--", alpha=0.7,
                label=f"Full 51 DOF: TR={r_full['TR']:+.3f}, HO={r_full['HO']:+.3f}")
        ax.plot(r_jsw["ta"], r_jsw["mod_v"], color="#1f6fd6", lw=1.05,
                label=f"Joint {jsweet['dof']} DOF: TR={r_jsw['TR']:+.3f}, HO={r_jsw['HO']:+.3f}")
        ax.plot(r_jpr["ta"], r_jpr["mod_v"], color="#d95f02", lw=0.95, alpha=0.85,
                label=f"Pars {jpars['dof']} DOF: TR={r_jpr['TR']:+.3f}, HO={r_jpr['HO']:+.3f}")
        ax.set_xlim(1882.0, 2024.5)
        ax.set_ylabel(tname)
        if idx == 3:
            ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")
        ax.legend(loc="upper left", fontsize=8.0, frameon=False)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = HERE / "high_lat_negentropy_eval.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
