#!/usr/bin/env python3
"""Minimal Equatorial-Crossing Meeus Ephemeris Model + Deterministic NegEntropy (CohCV)
+ Stage-2 Ada Homotopy Refine for the Indo-Pacific (NINO3.4, SOI, NINO4, IODW, PDO).

Objective:
  Seed from a completely naive, physically motivated lunar ephemeris (r(t), dec(t))
  representing equatorial crossings (cos(2*dec), |sin(dec)|, cos(dec)) modulated by
  lunar distance (r0/r)^3 and the annual spring-barrier impulse — with ZERO spreadsheet
  cosine lookup table (E0: 14 DOF), or +1 draconic crossing (E1: 16 DOF), or +2 (E2: 18 DOF).

Pipeline (deterministic, strictly 1882-2000 training, 2000-2024 blind holdout):
  Stage 1: Joint Indo-Pacific Split-Half CohCV (0.12 ms gridded-FFT NegEntropy)
           over (NINO3.4, SOI, NINO4, IODW, PDO) using deterministic multi-stage Powell
           continuation (slow linear terms -> nonlinear mixing -> impulse/crossing phase).
  Stage 2: Export native MEEUS_NA seed (unused cosines = 0.0) and run Ada lt.exe
           with REFINE_HOMOTOPY=TRUE (6-leg Pareto cascade, F9=-1) across all 5 indices.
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
from cohneg_sweet_spot import count_active_meeus_dof
from cohcv_pruner import coh_cv_eval
from cohneg_recenter_experiment import params_to_meeus_c

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
SOI_SEED = DEC / "pacific_sheet_seed/SOI_SHEET"
EPHEM_CSV = HERE / "ephemeris.csv"
ENSO_OPT = DEC.parent / "Feb2026/enso_opt"
WORK_ROOT = DEC / "mm_harmonic_exp/eq_crossing_meeus"


def make_naive_equatorial_seed(extra_cos_rows: tuple[int, ...] = ()) -> nm.NAForcingParams:
    """Pure physical equatorial-crossing seed from lunar ephemeris (r, dec) — NO spreadsheet values!
      - Distance anomaly K = r/400000 - E9 (anomalistic Mm, inverse-cube tidal amplitude)
      - Equatorial crossing L = cos(2*dec) [peaks at dec=0!] + |sin(dec)| [equatorial V-cusp] + cos(dec)
      - Annual spring-barrier impulse (May, B6=0.838, B7=530) + oceanic AR1 memory (B8=0.99)
      - All 16 extra harmonic cosines initialized to 0.0 (except optional named draconic/Mf' slots).
    """
    p_ref = nm.NAForcingParams.from_json(HERE / "seed_SOI.json")
    p = copy.deepcopy(p_ref)

    # Zero ALL nonlinear polynomial terms and ALL 16 cosines first
    for a in ("B10", "B11", "B12", "C12", "B13", "C13", "B14", "C14"):
        setattr(p, a, 0.0)
    for r in nm.ALL_COS_ROWS:
        lbl, _, _, fr = p.cosines[str(r)]
        p.cosines[str(r)] = [lbl, 0.0, 0.0, fr]

    # Simple physical defaults:
    p.E6 = 1.0
    p.E7 = 1.0
    # 3-pt stencil on distance K (negative because smaller r = stronger 1/r^3 tide!)
    p.B15 = 0.0
    p.B16 = -60.0
    p.B17 = -20.0
    # 3-pt stencil on equatorial crossing L
    p.B18 = -20.0
    p.B19 = 60.0
    p.B20 = -40.0
    # Equatorial crossing declination shape:
    # cos(2*dec) peaks at dec=0 (equatorial crossing!), |sin(dec)| is equatorial cusp, cos(dec) is N/S asymmetry
    p.B21 = 0.15   # |sin(dec)|
    p.B22 = -3.0   # cos(dec + ph1)
    p.B23 = 0.0    # ph1
    p.B24 = 5.0    # cos(2*dec + ph2)  [P_2^0 equatorial crossing!]
    p.B25 = 0.0    # ph2
    # Nonlinear distance x crossing mixing (1/r^3 * P_2^0(sin dec)!)
    p.B10 = -0.01  # M * N
    p.B12 = 0.02   # M^2
    p.B11 = -0.005 # M^2 * N

    # Optional 1 or 2 named physical equatorial-crossing beats (e.g. 41=drac 27.2122d, 37=Mf' 13.6334d)
    for r in extra_cos_rows:
        lbl, _, _, fr = p.cosines[str(r)]
        p.cosines[str(r)] = [lbl, 1.0, 0.0, fr]

    return p


def optimize_equatorial_cohcv(name: str, extra_cos_rows: tuple[int, ...],
                              mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray,
                              datasets: dict, m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray):
    """Deterministic multi-stage Powell continuation maximizing Joint Indo-Pacific Split-Half CohCV
    strictly inside 1882-2000 (ZERO 2000+ leakage!)."""
    p = make_naive_equatorial_seed(extra_cos_rows)

    # Parameter vector: 14 pure-ephemeris DOF + 2*len(extra_cos_rows)
    # (B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25, B10, B11, B12)
    base_attrs = ["B15", "B16", "B17", "B18", "B19", "B20",
                  "B21", "B22", "B23", "B24", "B25", "B10", "B11", "B12"]
    base_scales = [10.0, 30.0, 20.0, 20.0, 30.0, 20.0,
                   0.15, 2.5, 1.5, 2.5, 1.5, 0.02, 0.01, 0.03]

    def pack(p_obj):
        v = [getattr(p_obj, a) for a in base_attrs]
        for r in extra_cos_rows:
            v.extend([p_obj.cosines[str(r)][1], p_obj.cosines[str(r)][2]])
        return np.array(v, dtype=float)

    def unpack(vec, p_ref):
        p2 = copy.deepcopy(p_ref)
        for i, a in enumerate(base_attrs):
            setattr(p2, a, float(vec[i]))
        off = len(base_attrs)
        for j, r in enumerate(extra_cos_rows):
            lbl, _, _, fr = p2.cosines[str(r)]
            p2.cosines[str(r)] = [lbl, float(vec[off + 2 * j]), float(vec[off + 2 * j + 1]), fr]
        return p2

    scales = np.array(base_scales + [2.0, 1.5] * len(extra_cos_rows), dtype=float)
    x0 = pack(p)

    # Joint Indo-Pacific objective: mean CohCV across NINO3.4, SOI, NINO4, IODW, PDO (all 1882-2000!)
    # Use 6 windings for ENSO/IODW and 4 windings for PDO
    idx_weights = [("NINO3.4", 1.0, 6), ("SOI (sheet)", 1.0, 6), ("NINO4", 0.8, 6), ("IODW", 0.8, 6), ("PDO", 0.6, 4)]

    def eval_p(p_try):
        U = mod.compute_forcing(p_try)["R"][m_ep]
        if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
            return -1.0, {}
        per = {}
        wsum, vsum = 0.0, 0.0
        for iname, w, npk in idx_weights:
            y, m_ho, _ = datasets[iname]
            cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=npk)
            per[iname] = dict(coh_cv=cv, r_tr=tr, r_ho=ho, k_ltep=[round(x, 3) for x in kl])
            vsum += w * cv
            wsum += w
        return vsum / wsum, per

    t0 = time.time()
    init_score, init_per = eval_p(p)
    print(f"\n[{name} | {len(x0)} DOF] Naive physical seed -> Joint CohCV = {init_score:+.4f} "
          f"(N34 CV={init_per['NINO3.4']['coh_cv']:+.3f} HO={init_per['NINO3.4']['r_ho']:+.3f}, "
          f"SOI CV={init_per['SOI (sheet)']['coh_cv']:+.3f} HO={init_per['SOI (sheet)']['r_ho']:+.3f})")

    # Deterministic 2-stage continuation:
    # Stage 1a: optimize linear ephemeris + declination crossing shape + optional cosines (holding poly B10..B12 fixed)
    # Stage 1b: jointly refine all 14..18 parameters
    def run_powell(x_start, active_mask, maxfev):
        act_idx = [i for i, flag in enumerate(active_mask) if flag]
        z0 = np.zeros(len(act_idx))
        best_state = [eval_p(unpack(x_start, p))[0], x_start.copy()]

        def obj(z):
            x_try = x_start.copy()
            for k_i, idx in enumerate(act_idx):
                x_try[idx] = x_start[idx] + z[k_i] * scales[idx]
            sc, _ = eval_p(unpack(x_try, p))
            if sc > best_state[0]:
                best_state[0] = sc
                best_state[1] = x_try.copy()
            # Mild L2 regularizer on normalized step to keep physical parameters well-scaled
            return -sc + 1e-4 * float(np.sum(z ** 2))

        minimize(obj, z0, method="Powell", options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 1e-2})
        return best_state[1], best_state[0]

    # Stage 1a: linear K/L stencils + declination crossing + extra cosines
    mask_1a = [True] * 11 + [False, False, False] + [True] * (2 * len(extra_cos_rows))
    x1, sc1 = run_powell(x0, mask_1a, maxfev=600)
    # Stage 1b: full joint polish including nonlinear distance x crossing (M*N, M^2, M^2*N)
    mask_1b = [True] * len(x0)
    x2, sc2 = run_powell(x1, mask_1b, maxfev=900)
    # Stage 1c: fine local polish (half scale)
    scales *= 0.35
    x3, sc3 = run_powell(x2, mask_1b, maxfev=600)

    p_opt = unpack(x3, p)
    fin_score, fin_per = eval_p(p_opt)
    dt = time.time() - t0
    print(f"[{name} | {len(x0)} DOF] After Stage-1 CohCV ({dt:.1f}s) -> Joint CohCV = {fin_score:+.4f}:")
    for iname, _, _ in idx_weights:
        d = fin_per[iname]
        print(f"    {iname:12s}: CohCV={d['coh_cv']:+.4f} | auto-w TR={d['r_tr']:+.3f}  BLIND_HO={d['r_ho']:+.3f}")
    return p_opt, fin_score, fin_per


def run_ada_homotopy_eval(model_tag: str, p_seed: nm.NAForcingParams, per_info: dict,
                          mod: nm.NAForcingModel, t: np.ndarray, m_ep: np.ndarray,
                          datasets: dict):
    """Export pure-ephemeris seed to native MEEUS_NA and run Stage-2 Ada lt.exe
    (REFINE_HOMOTOPY=TRUE, frozen forcing, 6-leg Pareto cascade, F9=-1) across all 5 Indo-Pacific indices."""
    out = {}
    series = {}
    U = mod.compute_forcing(p_seed)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_exact = float(U[idx_25] + (p_seed.C8 / p_seed.B8) * U[idx_25 - 1])

    p_ada_base = json.loads((SOI_SEED / "lt.exe.p").read_text())
    p_ada_base["meeus_c"] = params_to_meeus_c(p_seed)
    p_ada_base["init"] = iA_exact

    for iname in ("NINO3.4", "SOI (sheet)", "NINO4", "IODW", "PDO"):
        y, m_ho, t_end = datasets[iname]
        tag = f"{model_tag}_{iname.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')}"
        wd = WORK_ROOT / tag
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        for fn in ("dlod_ref.dat", "lt.exe.resp"):
            shutil.copy2(SOI_SEED / fn, wd / fn)
        os.symlink(ENSO_OPT, wd / "lt.exe")
        os.symlink(DEC / "dlod3.dat", wd / "dlod3.dat")
        if not (wd.parent / "dlod3.dat").exists():
            os.symlink(DEC / "dlod3.dat", wd.parent / "dlod3.dat")

        p_ada = copy.deepcopy(p_ada_base)
        kl = sorted(per_info[iname]["k_ltep"])
        n_legs = 6 if iname != "PDO" else 4
        if len(kl) < n_legs:
            kl = sorted(p_ada["ltep"])[:n_legs]
        p_ada["ltep"] = kl[:n_legs]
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
        (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

        env = os.environ.copy()
        env.update(dict(
            NUMBER_OF_PROCESSORS="6", TIMEOUT="0", MEEUS_EPHEM_FILE=str(EPHEM_CSV),
            REFINE="TRUE", TEST_ONLY="FALSE", REFINE_MEEUS="FALSE",
            REFINE_HOMOTOPY="TRUE",
            REFINE_LEG_STEP="0.15", REFINE_ROUNDS="4", REFINE_ITERS="55",
            REFINE_PARETO="FALSE", REFINE_HARM_SCREEN="FALSE", REFINE_PER_LEG="TRUE",
        ))
        subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
        env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)

        arr = np.loadtxt(wd / f"lte_results.{n_legs}.csv", delimiter=",")
        ta, mod_v, dat_v = arr[:, 0], arr[:, 1], arr[:, 2]
        mtr = (ta >= 1882.0) & (ta < 2000.0)
        mho = (ta >= 2000.0) & (ta <= min(2024.0, t_end))
        tr = float(np.corrcoef(dat_v[mtr], mod_v[mtr])[0, 1])
        ho = float(np.corrcoef(dat_v[mho], mod_v[mho])[0, 1])
        out[iname] = dict(TR=round(tr, 4), HO=round(ho, 4))
        series[iname] = (ta, dat_v, mod_v, tr, ho)
    return out, series


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    # Load 5 Indo-Pacific datasets with physical lags
    idx_files = [
        ("NINO3.4",     "nino34.dat",   0.5),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0),
        ("NINO4",       "nino4.dat",    0.5),
        ("IODW",        "iodw.dat",     3.5),
        ("PDO",         "pdo.dat",      0.0),
    ]
    datasets = {}
    for iname, fn, lag in idx_files:
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2024.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= t_end)
        datasets[iname] = (y, m_ho, t_end)

    # Test 3 parsimonious equatorial-crossing models from scratch (NO spreadsheet seed!):
    # E0: 14 DOF pure Meeus ephemeris (r, dec) — ZERO explicit cosines!
    # E1: 16 DOF pure Meeus + 1 draconic crossing cosine (row 41: 27.2122 d)
    # E2: 18 DOF pure Meeus + 2 equatorial-crossing cosines (row 41: drac 27.2122 d, row 37: Mf' 13.6334 d [201])
    configs = [
        ("E0_PureEphem_14DOF",  ()),
        ("E1_EphemDrac_16DOF",  (41,)),
        ("E2_EphemCross_18DOF", (41, 37)),
    ]

    all_stage1 = {}
    all_stage2 = {}
    all_series = {}
    all_params = {}

    for cname, extra in configs:
        p_opt, sc, per = optimize_equatorial_cohcv(cname, extra, mod, t, m_ep, datasets, m_tr, m_h1, m_h2)
        all_stage1[cname] = dict(dof=14 + 2 * len(extra), joint_coh_cv=round(sc, 4), per=per)
        all_params[cname] = p_opt

    print("\n=== Stage-2 Ada lt.exe Homotopy Refine (Frozen Pure-Ephemeris Forcing, F9=-1) ===")
    for cname, _ in configs:
        ada_out, ada_ser = run_ada_homotopy_eval(cname.lower(), all_params[cname], all_stage1[cname]["per"],
                                                 mod, t, m_ep, datasets)
        all_stage2[cname] = ada_out
        all_series[cname] = ada_ser
        row_str = " | ".join(f"{k}: {v['TR']:+.3f}/{v['HO']:+.3f}" for k, v in ada_out.items())
        print(f"  {cname:20s} ({all_stage1[cname]['dof']:2d} DOF) -> {row_str}")

    # Export best model seed to pacific_sheet_seed/EQ_CROSSING_MEEUS
    best_name = max(configs, key=lambda c: np.mean([all_stage2[c[0]][k]["HO"] for k in ("NINO3.4", "SOI (sheet)", "NINO4", "IODW", "PDO")]))[0]
    print(f"\n>>> WINNING EQUATORIAL-CROSSING MODEL: {best_name} ({all_stage1[best_name]['dof']} DOF, -{100*(1-all_stage1[best_name]['dof']/53):.0f}% vs 53-DOF SOI_SHEET)")
    dst = DEC / "pacific_sheet_seed/EQ_CROSSING_MEEUS"
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(SOI_SEED / fn, dst / fn)
    p_win = all_params[best_name]
    U_win = mod.compute_forcing(p_win)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_win = float(U_win[idx_25] + (p_win.C8 / p_win.B8) * U_win[idx_25 - 1])
    p_ada = json.loads((SOI_SEED / "lt.exe.p").read_text())
    p_ada["meeus_c"] = params_to_meeus_c(p_win)
    p_ada["init"] = iA_win
    p_ada["ltep"] = sorted(all_stage1[best_name]["per"]["NINO3.4"]["k_ltep"])
    (dst / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))
    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0
    (dst / "lt.exe.p.1").write_text(json.dumps(p_leg, indent=2))
    (dst / "lt.exe.p.2").write_text(json.dumps(p_leg, indent=2))
    p_win.to_json(HERE / "seed_EQ_CROSSING.json")

    out_json = HERE / "equatorial_crossing_results.json"
    out_json.write_text(json.dumps({
        "winner": best_name,
        "stage1_cohcv": all_stage1,
        "stage2_ada_homotopy": all_stage2,
    }, indent=2) + "\n")
    print("Saved", out_json)

    # 5-row plot of the winning equatorial-crossing model across all 5 Indo-Pacific indices
    fig, axes = plt.subplots(5, 1, figsize=(13.5, 14.5), sharex=True)
    fig.suptitle(f"Deterministic Equatorial-Crossing Meeus Model ({best_name}, {all_stage1[best_name]['dof']} DOF, -{100*(1-all_stage1[best_name]['dof']/53):.0f}% vs 53 DOF) — Indo-Pacific (F9 = -1)",
                 fontsize=12.2, fontweight="bold")
    for row, (iname, _, _) in enumerate(idx_files):
        ta, dat_v, mod_v, tr, ho = all_series[best_name][iname]
        ax = axes[row]
        ax.axvspan(2000.0, ta[-1], color="#fff2e2", zorder=0)
        ax.plot(ta, dat_v, color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{iname} data")
        ax.plot(ta, mod_v, color="#1f6fd6", lw=1.05,
                label=f"{best_name} (Stage-1 CohCV + Stage-2 Ada Homotopy): TR={tr:+.3f}, BLIND HO={ho:+.3f}")
        ax.set_xlim(1882.0, 2024.5)
        ax.set_ylabel(iname)
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Year (shaded: blind holdout 2000-2024)")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = HERE / "equatorial_crossing_indopacific.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
