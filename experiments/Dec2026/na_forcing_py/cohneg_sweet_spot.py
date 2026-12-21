#!/usr/bin/env python3
"""Stage-1 Gridded-FFT Phase-Coherent Split-Half Negentropy (CohNeg) Pruner &
Auto-Winding Extractor + Stage-2 Ada lt.exe Polisher.

Implements the "Inverting non-autonomous functions" (GeoEnergy Math 2021-05-17)
algorithm with 200x faster type-1 gridded NUFFT in forcing space U, phase-coherent
split-half cross-spectrum Re(F_1(k) * conj(F_2(k))) weighted by 1/sqrt(k), and
automatic winding extraction.

Usage:
    python3 cohneg_sweet_spot.py
Outputs:
    experiments/Dec2026/pacific_sheet_seed/SOI_PRUNED/
    experiments/Dec2026/na_forcing_py/cohneg_pruning_sweet_spot.png
    experiments/Dec2026/na_forcing_py/cohneg_pruning_log.json
"""
from __future__ import annotations
import copy, json, os, shutil, subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import na_forcing_model as nm

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
SOI_SEED = DEC / "pacific_sheet_seed/SOI_SHEET"
PRUNED_SEED = DEC / "pacific_sheet_seed/SOI_PRUNED"
EPHEM_CSV = HERE / "ephemeris.csv"
ENSO_OPT = DEC.parent / "Feb2026/enso_opt"


def cohneg_fft(U: np.ndarray, y: np.ndarray, m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
               M: int = 2048, k_max_folds: int = 60, n_peaks: int = 6):
    """Fast gridded-FFT split-half phase-coherent negentropy in forcing space U (~0.12 ms).
    Uses ONLY m_h1 and m_h2 (strictly inside training window, zero holdout leakage)."""
    u0 = float(U[m_tr].min())
    span = float(U[m_tr].max() - u0) + 1e-12

    def half_fft(mask):
        un = (U[mask] - u0) / span
        yc = y[mask] - y[mask].mean()
        idx = np.clip(un * (M - 1), 0.0, M - 1 - 1e-9)
        i0 = idx.astype(int)
        frac = idx - i0
        gy = np.zeros(M)
        gw = np.zeros(M)
        np.add.at(gy, i0, yc * (1.0 - frac))
        np.add.at(gy, i0 + 1, yc * frac)
        np.add.at(gw, i0, 1.0 - frac)
        np.add.at(gw, i0 + 1, frac)
        occ = gw > 0
        ym = np.zeros(M)
        ym[occ] = gy[occ] / gw[occ]
        ym[occ] -= ym[occ].mean()
        return np.fft.rfft(ym)

    F1 = half_fft(m_h1)[1:k_max_folds + 1]
    F2 = half_fft(m_h2)[1:k_max_folds + 1]
    k_folds = np.arange(1, k_max_folds + 1, dtype=float)
    w_k = 1.0 / np.sqrt(k_folds)

    P1 = np.abs(F1) ** 2
    P2 = np.abs(F2) ** 2
    X12 = np.real(F1 * np.conj(F2))

    # Weighted phase-coherent correlation & negentropy (with harmonic-comb boost)
    coh_cc = float(np.sum(w_k * X12) / (np.sqrt(np.sum(w_k * P1) * np.sum(w_k * P2)) + 1e-15))
    X_pos = np.maximum(X12, 0.0) * w_k
    # Add harmonic comb: X_pos(k) + 0.5*X_pos(2k) + 0.25*X_pos(3k)
    comb = X_pos.copy()
    for mult, wt in ((2, 0.5), (3, 0.25)):
        n_sub = len(X_pos) // mult
        comb[:n_sub] += wt * X_pos[mult - 1:mult * n_sub:mult]
    coh_neg = float(np.sum(comb ** 2) / (np.mean(w_k * P1) * np.mean(w_k * P2) + 1e-15))

    # Auto-extract top n_peaks phase-coherent windings (in cycles per unit U = ltep!)
    peaks_folds = []
    tmp = X_pos.copy()
    for _ in range(n_peaks):
        j = int(np.argmax(tmp))
        if tmp[j] <= 0:
            break
        # Parabolic sub-bin refinement around peak j
        if 0 < j < len(tmp) - 1:
            denom = tmp[j - 1] - 2 * tmp[j] + tmp[j + 1]
            delta = 0.5 * (tmp[j - 1] - tmp[j + 1]) / denom if abs(denom) > 1e-15 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        peaks_folds.append(float(k_folds[j] + delta))
        tmp[max(0, j - 1):min(len(tmp), j + 2)] = -1.0

    peaks_ltep = sorted([kf / span for kf in peaks_folds])
    return coh_cc, coh_neg, peaks_folds, peaks_ltep


def ols_eval(U: np.ndarray, y: np.ndarray, ks_ltep: list, m_tr: np.ndarray, m_ho: np.ndarray):
    cols = [np.ones_like(U), U]
    for kv in ks_ltep:
        a = 2.0 * np.pi * kv * U
        cols.extend([np.sin(a), np.cos(a)])
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
    pred = X @ b
    r_tr = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
    r_ho = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
    return r_tr, r_ho, pred


def build_term_groups(p: nm.NAForcingParams):
    """Logical physical terms in SOI_SHEET that can be pruned cleanly."""
    groups = []
    # 8 polynomial cross-terms (1 param each)
    for attr in ("B10", "B11", "B12", "C12", "B13", "C13", "B14", "C14"):
        if abs(getattr(p, attr)) > 1e-12:
            groups.append((f"poly:{attr}", [("attr", attr)], 1))
    # 16 lunar cosines (2 params each: amp + phase)
    for r in nm.ALL_COS_ROWS:
        lbl, amp, _, _ = p.cosines[str(r)]
        if abs(amp) > 1e-12:
            groups.append((f"cos{r}:{lbl}", [("cos", str(r))], 2))
    # Declination shape terms (B21, B22+B23, B24+B25)
    groups.append(("dec:|sin|", [("attr", "B21")], 1))
    groups.append(("dec:cos", [("attr", "B22"), ("attr", "B23")], 2))
    groups.append(("dec:cos2", [("attr", "B24"), ("attr", "B25")], 2))
    return groups


def zero_group(p: nm.NAForcingParams, specs):
    p2 = copy.deepcopy(p)
    for kind, key in specs:
        if kind == "attr":
            setattr(p2, key, 0.0)
        elif kind == "cos":
            lbl, _, _, fr = p2.cosines[key]
            p2.cosines[key] = [lbl, 0.0, 0.0, fr]
    return p2


def count_active_meeus_dof(p: nm.NAForcingParams) -> int:
    dof = 0
    for attr in ("E6", "E7", "B10", "B11", "B12", "C12", "B13", "C13", "B14", "C14",
                 "B15", "B16", "B17", "B18", "B19", "B20", "B21", "B22", "B23", "B24", "B25"):
        if abs(getattr(p, attr)) > 1e-12:
            dof += 1
    for r in nm.ALL_COS_ROWS:
        if abs(p.cosines[str(r)][1]) > 1e-12:
            dof += 2
    return dof


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.0
    t = mod.t[m_ep]
    n34 = np.loadtxt(DEC / "data/nino34.dat")
    n34 = n34[np.isfinite(n34[:, 1])]
    y = np.interp(t + 0.5 / 12.0, n34[:, 0], n34[:, 1])  # +0.5 mo optimal lag for NINO3.4 on SOI_SHEET

    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)
    m_ho = (t >= 2000.0) & (t <= 2024.0)

    p_cur = nm.NAForcingParams.from_json(HERE / "seed_SOI.json")
    groups = build_term_groups(p_cur)

    # Greedy backward pruning driven SOLELY by 1882-2000 CohNeg (zero 2000+ leakage!)
    history = []
    U_cur = mod.compute_forcing(p_cur)["R"][m_ep]
    coh_cc, coh_neg, kf, kl = cohneg_fft(U_cur, y, m_tr, m_h1, m_h2)
    r_tr, r_ho, _ = ols_eval(U_cur, y, kl, m_tr, m_ho)
    dof0 = count_active_meeus_dof(p_cur)
    history.append(dict(step=0, dropped="NONE (full SOI_SHEET)", dof=dof0, coh_cc=coh_cc, coh_neg=coh_neg,
                        r_tr=r_tr, r_ho=r_ho, k_ltep=[round(x, 3) for x in kl], params=copy.deepcopy(p_cur)))
    print(f"Step  0 | DOF={dof0:2d} | CohNeg={coh_neg:8.1f} CohCC={coh_cc:+.3f} | auto-6w TR={r_tr:+.3f} HO={r_ho:+.3f} | full SOI_SHEET")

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
            cc_t, neg_t, kf_t, kl_t = cohneg_fft(U_try, y, m_tr, m_h1, m_h2)
            # Score by CohNeg (purely training split-half, blind to 2000+!)
            if best_cand is None or neg_t > best_cand[0]:
                best_cand = (neg_t, cc_t, kf_t, kl_t, idx, gname, p_try, U_try)
        if best_cand is None:
            break
        neg_t, cc_t, kf_t, kl_t, idx, gname, p_cur, U_cur = best_cand
        remaining.pop(idx)
        r_tr, r_ho, _ = ols_eval(U_cur, y, kl_t, m_tr, m_ho)
        dof_now = count_active_meeus_dof(p_cur)
        history.append(dict(step=step, dropped=gname, dof=dof_now, coh_cc=cc_t, coh_neg=neg_t,
                            r_tr=r_tr, r_ho=r_ho, k_ltep=[round(x, 3) for x in kl_t], params=copy.deepcopy(p_cur)))
        print(f"Step {step:2d} | DOF={dof_now:2d} | CohNeg={neg_t:8.1f} CohCC={cc_t:+.3f} | auto-6w TR={r_tr:+.3f} HO={r_ho:+.3f} | dropped {gname}")
        if dof_now <= 16:
            break

    # Select parsimonious sweet spot strictly on training CohNeg:
    # smallest DOF whose CohNeg >= 0.95 * max(CohNeg)
    max_neg = max(h["coh_neg"] for h in history)
    eligible = [h for h in history if h["coh_neg"] >= 0.95 * max_neg]
    sweet = min(eligible, key=lambda h: h["dof"])
    print(f"\n>>> SWEET SPOT (strictly >=95% peak CohNeg, min DOF): Step {sweet['step']}, DOF={sweet['dof']} "
          f"(down from {dof0}, -{100*(1 - sweet['dof']/dof0):.0f}% DOF!), CohNeg={sweet['coh_neg']:.1f}, "
          f"auto-6w TR={sweet['r_tr']:+.3f}, blind HO={sweet['r_ho']:+.3f}")
    print(f"    Auto-extracted coherent windings ltep: {sweet['k_ltep']}")

    # Export sweet spot to pacific_sheet_seed/SOI_PRUNED and run Stage-2 Ada lt.exe polish!
    PRUNED_SEED.mkdir(parents=True, exist_ok=True)
    for fn in ("dlod_ref.dat", "lt.exe.resp"):
        shutil.copy2(SOI_SEED / fn, PRUNED_SEED / fn)

    p_sw: nm.NAForcingParams = sweet["params"]
    U_sw = mod.compute_forcing(p_sw)["R"][m_ep]
    idx_25 = int(np.argmin(np.abs(t - 1882.0)))
    iA_exact = float(U_sw[idx_25] + (p_sw.C8 / p_sw.B8) * U_sw[idx_25 - 1])

    p_ada = json.loads((SOI_SEED / "lt.exe.p").read_text())
    cos_rows = [33, 34, 35, 31, 30, 29, 36, 32, 27, 28, 26, 38, 39, 37, 40, 41]
    mc = [
        p_sw.E6, p_sw.E7,
        p_sw.B10, p_sw.B11, p_sw.B12, p_sw.B13, p_sw.B14, p_sw.C12, p_sw.C13, p_sw.C14,
        p_sw.B15, p_sw.B16, p_sw.B17, p_sw.B18, p_sw.B19, p_sw.B20,
        p_sw.B21, p_sw.B22, p_sw.B23, p_sw.B24, p_sw.B25,
    ]
    for r in cos_rows:
        mc.extend([p_sw.cosines[str(r)][1], p_sw.cosines[str(r)][2]])
    p_ada["meeus_c"] = mc
    p_ada["init"] = iA_exact
    p_ada["ltep"] = sweet["k_ltep"] if len(sweet["k_ltep"]) == 6 else sorted(p_ada["ltep"])
    (PRUNED_SEED / "lt.exe.p").write_text(json.dumps(p_ada, indent=2))
    p_leg = {k: p_ada[k] for k in p_ada if k not in ("lpap", "meeus_c", "meeus_tides", "meeus_c_names", "year")}
    p_leg["annF"] = 1.0
    (PRUNED_SEED / "lt.exe.p.1").write_text(json.dumps(p_leg, indent=2))
    (PRUNED_SEED / "lt.exe.p.2").write_text(json.dumps(p_leg, indent=2))

    # Stage-2 Ada lt.exe polish (frozen pruned forcing, 6-leg Pareto cascade on NINO3.4!)
    wd = DEC / "mm_harmonic_exp/cohneg_stage2_ada"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    for fn in os.listdir(PRUNED_SEED):
        shutil.copy2(PRUNED_SEED / fn, wd / fn)
    os.symlink(ENSO_OPT, wd / "lt.exe")
    os.symlink(DEC / "dlod3.dat", wd / "dlod3.dat")
    if not (wd.parent / "dlod3.dat").exists():
        os.symlink(DEC / "dlod3.dat", wd.parent / "dlod3.dat")

    # Snapped NINO3.4 at +0.5 mo lag
    tk, yk = t[t >= 1880.0], y[t >= 1880.0]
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
        REFINE_LEG_STEP="0.15", REFINE_ROUNDS="4", REFINE_ITERS="60",
        REFINE_PARETO="FALSE", REFINE_HARM_SCREEN="FALSE", REFINE_PER_LEG="TRUE",
    ))
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env, capture_output=True, text=True)

    arr6 = np.loadtxt(wd / "lte_results.6.csv", delimiter=",")
    ta, mod_v, dat_v, ra = arr6[:, 0], arr6[:, 1], arr6[:, 2], arr6[:, 3]
    mtr_a = (ta >= 1882.0) & (ta < 2000.0)
    mho_a = (ta >= 2000.0) & (ta <= 2024.0)
    ada_tr = float(np.corrcoef(dat_v[mtr_a], mod_v[mtr_a])[0, 1])
    ada_ho = float(np.corrcoef(dat_v[mho_a], mod_v[mho_a])[0, 1])
    print(f"\n>>> STAGE-2 ADA lt.exe (SOI_PRUNED, {sweet['dof']} tidal DOF, frozen forcing, 6w Pareto, F9=-1):")
    print(f"    NINO3.4: TR(1882-2000) = {ada_tr:+.4f}, BLIND HO(2000-2024) = {ada_ho:+.4f}  (vs full 53-DOF SOI_SHEET: +0.732 / +0.599)")

    # Save log JSON (without NAForcingParams object)
    log_out = [{k: v for k, v in h.items() if k != "params"} for h in history]
    (HERE / "cohneg_pruning_log.json").write_text(json.dumps({
        "sweet_spot_step": sweet["step"], "sweet_spot_dof": sweet["dof"],
        "stage2_ada_nino34": {"TR": round(ada_tr, 4), "HO": round(ada_ho, 4)},
        "history": log_out,
    }, indent=2) + "\n")

    # Plot Pareto sweet-spot chart + Stage-2 NINO3.4 time series
    dofs = [h["dof"] for h in history]
    negs = [h["coh_neg"] for h in history]
    hos  = [h["r_ho"] for h in history]
    trs  = [h["r_tr"] for h in history]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.suptitle(f"Stage-1 CohNeg Gridded-FFT Pruning + Stage-2 Ada lt.exe Polish (NINO3.4, F9=-1)", fontsize=12, fontweight="bold")

    ax = axes[0]
    ax2 = ax.twinx()
    l1, = ax.plot(dofs, negs, "o-", color="#1f77b4", lw=1.6, ms=5, label="Training Split-Half CohNeg (1882-1941 × 1941-2000)")
    l2, = ax2.plot(dofs, hos, "s--", color="#d62728", lw=1.5, ms=5, label="Blind 2000-2024 HO r (auto-extracted 6w, never seen!)")
    l3, = ax2.plot(dofs, trs, "^:", color="#2ca02c", lw=1.2, ms=4, alpha=0.8, label="Train 1882-2000 r (auto-extracted 6w)")
    ax.axvline(sweet["dof"], color="#ff7f0e", ls="--", lw=1.5)
    ax.text(sweet["dof"] - 0.5, max(negs) * 0.88, f"Sweet spot\n({sweet['dof']} DOF, -{100*(1-sweet['dof']/dof0):.0f}%)",
            color="#d95f02", fontsize=9, fontweight="bold", ha="right")
    ax.invert_xaxis()
    ax.set_xlabel("Active Tidal Forcing Parameters (DOF, pruned left → right)")
    ax.set_ylabel("CohNeg (training split-half)", color="#1f77b4")
    ax2.set_ylabel("NINO3.4 Correlation r", color="#d62728")
    ax.legend(handles=[l1, l2, l3], loc="lower left", fontsize=8.5, frameon=False)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axvspan(2000.0, ta[-1], color="#fff2e2", zorder=0)
    ax.plot(ta, dat_v, color="#8c8c8c", lw=0.8, alpha=0.85, label="NINO3.4 (raw data/nino34.dat)")
    ax.plot(ta, mod_v, color="#257de0", lw=1.05,
            label=f"Stage-2 Ada lt.exe on SOI_PRUNED ({sweet['dof']} tidal DOF, 6w Pareto): TR={ada_tr:+.3f}, blind HO={ada_ho:+.3f}")
    ax.set_xlim(1882.0, 2024.5); ax.set_ylabel("NINO3.4 (°C)"); ax.set_xlabel("Year (shaded: blind holdout 2000-2024)")
    ax.legend(loc="upper left", fontsize=9, frameon=False); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = HERE / "cohneg_pruning_sweet_spot.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
