#!/usr/bin/env python3
"""Stage-2 Ada lt.exe polish on the 2 best high-latitude candidates:
  1. HL-Step3-45DOF (-12% DOF): AMO_SHEET minus (Drac, evective, Mm+), keeping nodal + nodal/2
  2. HL-Decl-19DOF  (-63% DOF): K/L + dec(cos, cos2) + tropical(27.32d) + nodal(18.6y) + B11,C13,C14
Compared against Full 51-DOF AMO_SHEET across NAO, Baltic MSL, Baltic 3pt NA, and AMO VO (F9 = -1).
"""
from __future__ import annotations
import copy, json, os, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import na_forcing_model as nm
from cohneg_sweet_spot import build_term_groups, zero_group, count_active_meeus_dof
from cohcv_pruner import coh_cv_eval
from atlantic_negentropy_eval import load_index, run_ada_frozen
from high_lat_negentropy_eval import make_subset
from cohneg_recenter_experiment import params_to_meeus_c

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
AMO_SEED = DEC / "atlantic_seed/AMO_SHEET"
EPHEM_CSV = HERE / "ephemeris.csv"


def export_seed(dst: Path, p_seed: nm.NAForcingParams, k_ltep: list[float],
                mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray):
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(AMO_SEED / fn, dst / fn)
    U = mod.compute_forcing(p_seed)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_exact = float(U[idx_25] + (p_seed.C8 / p_seed.B8) * U[idx_25 - 1])
    p_ada = json.loads((AMO_SEED / "lt.exe.p").read_text())
    p_ada["meeus_c"] = params_to_meeus_c(p_seed)
    p_ada["init"] = iA_exact
    p_ada["ltep"] = sorted(k_ltep)
    (dst / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))
    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0
    for lk in (1, 2, 3):
        (dst / f"lt.exe.p.{lk}").write_text(json.dumps(p_leg, indent=2))


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    p_full = nm.NAForcingParams.from_json(HERE / "seed_AMO.json")
    groups = {g[0]: g[1] for g in build_term_groups(p_full)}

    # Candidate 1: Step 3 (45 DOF) — drop Drac, evective, Mm+ (keeping nodal + nodal/2!)
    p_s3 = copy.deepcopy(p_full)
    for gname in ("cos26:Drac", "cos38:evective", "cos34:Mm+"):
        p_s3 = zero_group(p_s3, groups[gname])

    # Candidate 2: HL-Decl-19DOF (-63% DOF) — K/L + dec(cos, cos2) + tropical + nodal + B11,C13,C14
    p_d19 = make_subset(p_full, {32, 39}, {"B11", "C13", "C14"}, {"cos", "cos2"})

    cands = [
        ("Full-51",       p_full, count_active_meeus_dof(p_full)),
        ("HL-Step3-45",   p_s3,   count_active_meeus_dof(p_s3)),
        ("HL-Decl-19",    p_d19,  count_active_meeus_dof(p_d19)),
    ]

    targets = [
        ("NAO",           "nao.dat"),
        ("Baltic MSL",    "baltic.dat"),
        ("Baltic 3pt NA", "baltic_3pt_na.dat"),
        ("AMO VO",        "amo_ersst_vo.dat"),
    ]

    print("=== Stage-2 Ada lt.exe Polish: Full-51 vs HL-Step3-45 vs HL-Decl-19 (F9 = -1) ===")
    summary = {}
    series = {}
    nao_ks = {}

    for tname, fname in targets:
        y, t_end = load_index(fname, t, lag_mo=0.0)
        m_ho = (t >= 2000.0) & (t <= t_end)
        tag = tname.lower().replace(" ", "_")
        summary[tname] = {}
        series[tname] = {}
        print(f"\n--- {tname} ({fname}) ---")
        for cname, p_c, dof in cands:
            U = mod.compute_forcing(p_c)["R"][m_ep]
            cv, _, _, _, _, s1_tr, s1_ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=5)
            if tname == "NAO":
                nao_ks[cname] = kl
            r_ada = run_ada_frozen(f"best_{tag}_{cname.lower().replace('-', '_')}",
                                   AMO_SEED, p_c, kl, mod, t, m_ep, y, t_end, n_legs=5)
            print(f"  {cname:12s} ({dof:2d} DOF) | Stage-1 CohCV={cv:+.3f} (TR={s1_tr:+.3f}, HO={s1_ho:+.3f}) "
                  f"| Stage-2 Ada: TR={r_ada['TR']:+.4f}  BLIND_HO={r_ada['HO']:+.4f}  (dt={r_ada['dt']:.1f}s)")
            summary[tname][cname] = dict(
                dof=dof, coh_cv=round(cv, 4),
                s1_TR=round(s1_tr, 4), s1_HO=round(s1_ho, 4),
                ada_TR=round(r_ada["TR"], 4), ada_HO=round(r_ada["HO"], 4),
                k_ltep=[round(x, 3) for x in kl],
            )
            series[tname][cname] = r_ada

    # Export both high-latitude seeds
    export_seed(DEC / "atlantic_seed/HL_STEP3_45", p_s3, nao_ks["HL-Step3-45"], mod, t, m_ep)
    export_seed(DEC / "atlantic_seed/HL_DECL_19",  p_d19, nao_ks["HL-Decl-19"], mod, t, m_ep)

    out_json = HERE / "high_lat_stage2_best.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSaved", out_json)

    # 4-row time-series comparison plot
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 13.0), sharex=True)
    fig.suptitle("Stage-2 Ada lt.exe Polish: High-Latitude Candidates (HL-Step3-45 & HL-Decl-19) vs Full 51-DOF AMO_SHEET (F9 = -1)",
                 fontsize=12.5, fontweight="bold")

    colors = {"Full-51": ("#8888bb", "--", 0.85), "HL-Step3-45": ("#1f6fd6", "-", 1.1), "HL-Decl-19": ("#d95f02", "-", 1.0)}
    for row, (tname, _) in enumerate(targets):
        ax = axes[row]
        r0 = series[tname]["Full-51"]
        ax.axvspan(2000.0, r0["ta"][-1], color="#fff2e2", zorder=0)
        ax.plot(r0["ta"], r0["dat_v"], color="#9a9a9a", lw=0.75, alpha=0.85, label=f"{tname} data")
        for cname, _, dof in cands:
            r = series[tname][cname]
            col, ls, lw = colors[cname]
            ax.plot(r["ta"], r["mod_v"], color=col, ls=ls, lw=lw, alpha=0.9,
                    label=f"{cname} ({dof} DOF): TR={r['TR']:+.3f}, BLIND HO={r['HO']:+.3f}")
        ax.set_xlim(1882.0, 2024.5)
        ax.set_ylabel(tname)
        ax.legend(loc="upper left", fontsize=8.3, ncol=2, frameon=False)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Year (shaded: blind holdout 2000-2024)")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = HERE / "high_lat_stage2_best.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
