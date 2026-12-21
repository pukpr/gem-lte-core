#!/usr/bin/env python3
"""Canonical Balance with TnoNa (https://gist.github.com/pukpr/fbaf3cc779aa5d29d9b98418679ee6b2):
Joint Indo-Pacific Split-Half CohCV Pruning + Minor-Factor Re-Centering.

Evaluates which of TnoNa's 10 minor cosines (and minor polynomial/declination terms) are
genuinely required to lock a strong training metric AND preserve blind 2000-2024 + post-xlsm
2018-2025 future skill across NINO3.4, SOI, NINO4, IODW, and PDO.

Strictly 1882-1941 <-> 1941-2000 split-half CohCV drives all pruning and re-centering
(ZERO leakage from 2000-2025!).
"""
from __future__ import annotations
import copy, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

import na_forcing_model as nm
import na_forcing_tnona_model as tnm
from cohcv_pruner import coh_cv_eval
from canonical_equatorial_meeus import polish_windings_ols

SEED_TNONA = HERE / "seed_tnona.json"
EPHEM_CSV = DEC / "na_forcing_py/ephemeris.csv"


def count_tnona_dof(p: dict) -> tuple[int, int]:
    """Return (total_forcing_dof, active_minor_cosines)."""
    # Core ephemeris + impulse + AR2 params
    core_keys = ("B1", "B2", "B3", "B4", "B8", "C8", "B9", "C9",
                 "B10", "C10", "B11", "C11", "B12", "C12", "B13", "C13", "B14",
                 "B15", "B16", "B17", "B18", "B19", "B20", "B21", "B22", "B23", "B24", "B25")
    dof = sum(1 for k in core_keys if abs(float(p.get(k, 0.0))) > 1e-12)
    # 1 active impulse month (May = "33")
    dof += sum(1 for v in p["imp_map"].values() if abs(float(v)) > 1e-12)
    n_cos = 0
    for k, v in p["cosines"].items():
        if abs(float(v[1])) > 1e-12:
            dof += 2
            n_cos += 1
    return dof, n_cos


def build_tnona_groups(p: dict):
    """Prunable minor tidal factors in TnoNa (10 minor cosines + minor poly/FIR terms)."""
    groups = []
    for k in sorted(p["cosines"].keys(), key=int):
        lbl, amp, _, fr = p["cosines"][k]
        if abs(float(amp)) > 1e-12:
            groups.append((f"cos{k}:{lbl}", [("cos", k)], 2))
    # Minor declination/FIR/poly terms (keep core B16, B19, B14, C11..C13, B8, C8, B1)
    for k in ("B2", "B3", "B4", "B15", "B17", "B18", "B20", "B21"):
        if abs(float(p.get(k, 0.0))) > 1e-12:
            groups.append((f"core:{k}", [("key", k)], 1))
    groups.append(("dec:cos", [("key", "B22"), ("key", "B23")], 2))
    groups.append(("dec:cos2", [("key", "B24"), ("key", "B25")], 2))
    return groups


def zero_tnona_group(p: dict, specs):
    p2 = copy.deepcopy(p)
    for kind, key in specs:
        if kind == "cos":
            lbl, _, _, fr = p2["cosines"][key]
            p2["cosines"][key] = [lbl, 0.0, 0.0, fr]
        elif kind == "key":
            p2[key] = 0.0
    return p2


def eval_tnona_all(p: dict, mod: nm.NAForcingModel, m_ep: np.ndarray, t: np.ndarray,
                   datasets: dict, m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray):
    U = tnm.forward(mod.t, mod.K * 400000.0, mod.J, p)["U"][m_ep]
    if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
        return -1.0, {}, U
    per = {}
    vsum, wsum = 0.0, 0.0
    for iname, (y, m_ho, m_fut, npk, w) in datasets.items():
        cv, r12, r21, neg, cc, tr, ho, kl = coh_cv_eval(U, y, m_tr, m_h1, m_h2, m_ho, n_peaks=npk)
        # Also evaluate post-xlsm future (2018-2025) using strictly 1882-2000 OLS fit!
        cols = [np.ones_like(U), U]
        for kv in kl:
            a = 2.0 * np.pi * kv * U
            cols.extend([np.sin(a), np.cos(a)])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
        pred = X @ b
        fut = float(np.corrcoef(pred[m_fut], y[m_fut])[0, 1]) if m_fut.sum() >= 24 else float("nan")
        per[iname] = dict(coh_cv=cv, r_tr=tr, r_ho=ho, r_fut=fut, k_ltep=[round(x, 3) for x in kl])
        vsum += w * cv
        wsum += w
    return vsum / wsum, per, U


def recenter_active_cosines(p_init: dict, mod: nm.NAForcingModel, m_ep: np.ndarray, t: np.ndarray,
                            datasets: dict, m_tr: np.ndarray, m_h1: np.ndarray, m_h2: np.ndarray,
                            maxfev: int = 350):
    """Lightly re-center ONLY the surviving minor cosines strictly on 1882-2000 Joint CohCV."""
    active_ks = [k for k in sorted(p_init["cosines"].keys(), key=int) if abs(float(p_init["cosines"][k][1])) > 1e-12]
    if not active_ks:
        return copy.deepcopy(p_init)
    x0 = []
    sc = []
    for k in active_ks:
        amp, ph = float(p_init["cosines"][k][1]), float(p_init["cosines"][k][2])
        x0.extend([amp, ph])
        sc.extend([max(abs(amp) * 0.20, 0.02), 0.25])
    x0 = np.array(x0, dtype=float)
    sc = np.array(sc, dtype=float)

    def unpack(x):
        p2 = copy.deepcopy(p_init)
        for i, k in enumerate(active_ks):
            lbl, _, _, fr = p2["cosines"][k]
            p2["cosines"][k] = [lbl, float(x[2 * i]), float(x[2 * i + 1]), fr]
        return p2

    best = [eval_tnona_all(p_init, mod, m_ep, t, datasets, m_tr, m_h1, m_h2)[0], x0.copy()]

    def obj(z):
        x_try = x0 + z * sc
        val, _, _ = eval_tnona_all(unpack(x_try), mod, m_ep, t, datasets, m_tr, m_h1, m_h2)
        if val > best[0]:
            best[0] = val
            best[1] = x_try.copy()
        return -val + 5e-4 * float(np.sum(z ** 2))

    minimize(obj, np.zeros_like(x0), method="Powell", options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 2e-2})
    return unpack(best[1])


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.5
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    idx_files = [
        ("NINO3.4",     "nino34.dat",   0.5, 6, 1.0),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 6, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 6, 0.8),
        ("IODW",        "iodw.dat",     3.5, 6, 0.8),
        ("PDO",         "pdo.dat",      0.0, 4, 0.6),
    ]
    datasets = {}
    for iname, fn, lag, npk, w in idx_files:
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2025.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= min(2024.0, t_end))
        m_fut = (t >= 2018.0) & (t <= t_end)
        datasets[iname] = (y, m_ho, m_fut, npk, w)

    p0 = json.loads(SEED_TNONA.read_text())
    p_cur = copy.deepcopy(p0)
    groups = build_tnona_groups(p_cur)

    print("=== Joint Indo-Pacific Split-Half CohCV Pruning of TnoNa (Zero 2000+ Leakage) ===")
    history = []
    jcv, per, _ = eval_tnona_all(p_cur, mod, m_ep, t, datasets, m_tr, m_h1, m_h2)
    dof0, ncos0 = count_tnona_dof(p_cur)
    history.append(dict(step=0, dropped="NONE (full TnoNa)", dof=dof0, n_cos=ncos0,
                        joint_cv=jcv, per=per, params=copy.deepcopy(p_cur)))
    print(f"Step  0 | DOF={dof0:2d} (cos={ncos0:2d}) | JointCV={jcv:+.4f} | "
          f"N34: TR={per['NINO3.4']['r_tr']:+.3f} HO={per['NINO3.4']['r_ho']:+.3f} FUT18={per['NINO3.4']['r_fut']:+.3f} | "
          f"SOI: TR={per['SOI (sheet)']['r_tr']:+.3f} HO={per['SOI (sheet)']['r_ho']:+.3f}")

    rem = list(groups)
    step = 0
    while len(rem) > 2:
        step += 1
        best = None
        for idx, (gname, specs, _) in enumerate(rem):
            p_try = zero_tnona_group(p_cur, specs)
            cv_t, per_t, _ = eval_tnona_all(p_try, mod, m_ep, t, datasets, m_tr, m_h1, m_h2)
            if best is None or cv_t > best[0]:
                best = (cv_t, per_t, idx, gname, p_try)
        if best is None:
            break
        cv_t, per_t, idx, gname, p_cur = best
        rem.pop(idx)
        dof_now, ncos_now = count_tnona_dof(p_cur)
        history.append(dict(step=step, dropped=gname, dof=dof_now, n_cos=ncos_now,
                            joint_cv=cv_t, per=per_t, params=copy.deepcopy(p_cur)))
        print(f"Step {step:2d} | DOF={dof_now:2d} (cos={ncos_now:2d}) | JointCV={cv_t:+.4f} | "
              f"N34: TR={per_t['NINO3.4']['r_tr']:+.3f} HO={per_t['NINO3.4']['r_ho']:+.3f} FUT18={per_t['NINO3.4']['r_fut']:+.3f} | "
              f"SOI: TR={per_t['SOI (sheet)']['r_tr']:+.3f} HO={per_t['SOI (sheet)']['r_ho']:+.3f} | drop {gname}")
        if dof_now <= 20:
            break

    # Select Canonical Balance Sweet Spot strictly on training JointCV (>=97% of peak JointCV, min DOF)
    max_cv = max(h["joint_cv"] for h in history)
    elig = [h for h in history if h["joint_cv"] >= 0.97 * max_cv]
    sweet = min(elig, key=lambda h: h["dof"])
    elig_lean = [h for h in history if h["joint_cv"] >= 0.90 * max_cv]
    lean = min(elig_lean, key=lambda h: h["dof"])

    surv_cos_sweet = [f"cos{k}:{v[0]}" for k, v in sorted(sweet["params"]["cosines"].items(), key=lambda x: int(x[0])) if abs(v[1]) > 1e-12]
    surv_cos_lean  = [f"cos{k}:{v[0]}" for k, v in sorted(lean["params"]["cosines"].items(), key=lambda x: int(x[0])) if abs(v[1]) > 1e-12]

    print(f"\n>>> CANONICAL BALANCE SWEET SPOT (>=97% peak JointCV): Step {sweet['step']}, DOF={sweet['dof']} (-{100*(1-sweet['dof']/dof0):.0f}%), "
          f"cos={sweet['n_cos']}/{ncos0}, JointCV={sweet['joint_cv']:+.4f}")
    print(f"    Surviving minor cosines: {surv_cos_sweet}")
    print(f">>> LEAN CANONICAL (>=90% peak JointCV): Step {lean['step']}, DOF={lean['dof']} (-{100*(1-lean['dof']/dof0):.0f}%), "
          f"cos={lean['n_cos']}/{ncos0}, JointCV={lean['joint_cv']:+.4f}")
    print(f"    Surviving minor cosines: {surv_cos_lean}")

    # Test light re-centering of surviving minor cosines on Lean state (strictly 1882-2000!)
    t0 = time.time()
    p_lean_rec = recenter_active_cosines(lean["params"], mod, m_ep, t, datasets, m_tr, m_h1, m_h2, maxfev=350)
    cv_rec, per_rec, _ = eval_tnona_all(p_lean_rec, mod, m_ep, t, datasets, m_tr, m_h1, m_h2)
    print(f">>> LEAN + Re-Centered Cosines ({time.time()-t0:.1f}s): JointCV={cv_rec:+.4f}, "
          f"N34: TR={per_rec['NINO3.4']['r_tr']:+.3f} HO={per_rec['NINO3.4']['r_ho']:+.3f} FUT18={per_rec['NINO3.4']['r_fut']:+.3f}")

    # Stage-2 winding polish on Full TnoNa vs Sweet Spot vs Lean vs Lean-Recentered across all 5 indices
    print("\n=== Stage-2 Frozen-Forcing Winding Polish (1882-2000 Train -> Blind 2000-2024 & Future 2018-2025) ===")
    compare_models = [
        (f"Full TnoNa ({dof0} DOF, {ncos0} cos)", p0, history[0]["per"]),
        (f"TnoNa-Sweet ({sweet['dof']} DOF, {sweet['n_cos']} cos)", sweet["params"], sweet["per"]),
        (f"TnoNa-Lean ({lean['dof']} DOF, {lean['n_cos']} cos)", lean["params"], lean["per"]),
        (f"TnoNa-Lean-Rec ({lean['dof']} DOF, {lean['n_cos']} cos)", p_lean_rec, per_rec),
    ]
    stage2_table = {}
    series_plot = {}
    for mlabel, pm, pper in compare_models:
        U_m = tnm.forward(mod.t, mod.K * 400000.0, mod.J, pm)["U"][m_ep]
        stage2_table[mlabel] = {}
        series_plot[mlabel] = {}
        row_bits = []
        for iname, _, _, npk, _ in idx_files:
            y, m_ho, m_fut, _, _ = datasets[iname]
            tr2, ho2, pred2, ks2 = polish_windings_ols(U_m, y, pper[iname]["k_ltep"], m_tr, m_ho)
            fut2 = float(np.corrcoef(pred2[m_fut], y[m_fut])[0, 1]) if m_fut.sum() >= 24 else float("nan")
            stage2_table[mlabel][iname] = dict(TR=round(tr2, 4), HO=round(ho2, 4), FUT18=round(fut2, 4))
            series_plot[mlabel][iname] = (y, pred2, tr2, ho2, fut2)
            row_bits.append(f"{iname}:{tr2:+.3f}/{ho2:+.3f}")
        print(f"  {mlabel:36s} | " + " | ".join(row_bits))

    # Save canonical TnoNa-Sweet JSON seed + full results JSON
    (HERE / "seed_tnona_canonical.json").write_text(json.dumps(sweet["params"], indent=2) + "\n")
    out_json = HERE / "tnona_canonical_balance.json"
    out_json.write_text(json.dumps({
        "sweet_spot": dict(step=sweet["step"], dof=sweet["dof"], n_cos=sweet["n_cos"],
                           joint_cv=round(sweet["joint_cv"], 4), surviving_cosines=surv_cos_sweet),
        "lean": dict(step=lean["step"], dof=lean["dof"], n_cos=lean["n_cos"],
                     joint_cv=round(lean["joint_cv"], 4), surviving_cosines=surv_cos_lean),
        "stage2_comparison": stage2_table,
        "history": [dict(step=h["step"], dropped=h["dropped"], dof=h["dof"], n_cos=h["n_cos"],
                         joint_cv=round(h["joint_cv"], 4),
                         n34_tr=round(h["per"]["NINO3.4"]["r_tr"], 4),
                         n34_ho=round(h["per"]["NINO3.4"]["r_ho"], 4),
                         n34_fut=round(h["per"]["NINO3.4"]["r_fut"], 4),
                         soi_ho=round(h["per"]["SOI (sheet)"]["r_ho"], 4))
                    for h in history],
    }, indent=2) + "\n")
    print("\nSaved", out_json)

    # Plot: Top = Pareto Pruning Curve; Bottom 5 rows = Full TnoNa vs TnoNa-Sweet across 5 Indo-Pacific indices
    fig = plt.figure(figsize=(14, 15.8))
    gs = fig.add_gridspec(6, 1, height_ratios=[1.25, 1, 1, 1, 1, 1])
    fig.suptitle(f"Canonical Balance with TnoNa: {sweet['dof']} DOF ({sweet['n_cos']} minor cosines, -{100*(1-sweet['dof']/dof0):.0f}% DOF) vs Full TnoNa ({dof0} DOF) — Indo-Pacific (F9 = -1)",
                 fontsize=12.0, fontweight="bold")

    ax0 = fig.add_subplot(gs[0])
    dofs = [h["dof"] for h in history]
    ax0.plot(dofs, [h["joint_cv"] for h in history], "o-", color="#1f77b4", lw=1.8, ms=4.5, label="Joint Indo-Pacific Train CohCV (1882-2000)")
    ax0.plot(dofs, [h["per"]["NINO3.4"]["r_ho"] for h in history], "s--", color="#d62728", lw=1.5, ms=4.5, label="NINO3.4 Blind HO 2000-2024 (auto-6w)")
    ax0.plot(dofs, [h["per"]["SOI (sheet)"]["r_ho"] for h in history], "^--", color="#2ca02c", lw=1.3, ms=4, label="SOI Blind HO 2000-2017 (auto-6w)")
    ax0.plot(dofs, [h["per"]["NINO3.4"]["r_fut"] for h in history], "d:", color="#ff7f0e", lw=1.3, ms=4, label="NINO3.4 Post-xlsm Future 2018-2025")
    ax0.axvline(sweet["dof"], color="#d95f02", ls="--", lw=1.5)
    ax0.axvline(lean["dof"], color="#9467bd", ls=":", lw=1.4)
    ax0.text(sweet["dof"] - 0.3, 0.25, f"Sweet\n({sweet['dof']} DOF,\n{sweet['n_cos']} cos)", color="#d95f02", fontsize=8.5, fontweight="bold", ha="right")
    ax0.text(lean["dof"] - 0.3, 0.08, f"Lean\n({lean['dof']} DOF,\n{lean['n_cos']} cos)", color="#6a3d9a", fontsize=8.5, fontweight="bold", ha="right")
    ax0.invert_xaxis()
    ax0.set_xlabel("Active TnoNa Forcing Parameters (DOF, pruned left -> right)")
    ax0.set_ylabel("Correlation r")
    ax0.legend(loc="lower left", fontsize=8.2, frameon=False)
    ax0.grid(True, alpha=0.3)

    lbl_full = f"Full TnoNa ({dof0} DOF, {ncos0} cos)"
    lbl_sw   = f"TnoNa-Sweet ({sweet['dof']} DOF, {sweet['n_cos']} cos)"
    for row, (iname, _, _, _, _) in enumerate(idx_files, start=1):
        ax = fig.add_subplot(gs[row])
        y, p_f, tr_f, ho_f, fut_f = series_plot[lbl_full][iname]
        _, p_s, tr_s, ho_s, fut_s = series_plot[lbl_sw][iname]
        m_plot = (t >= 1882.0) & (t <= 2025.0)
        ax.axvspan(2000.0, 2018.0, color="#fff2e2", zorder=0)
        ax.axvspan(2018.0, 2025.0, color="#fde4cf", zorder=0)
        ax.plot(t[m_plot], y[m_plot], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{iname} data")
        ax.plot(t[m_plot], p_f[m_plot], color="#8888bb", lw=0.85, ls="--", alpha=0.75,
                label=f"{lbl_full}: TR={tr_f:+.3f}, HO={ho_f:+.3f}")
        ax.plot(t[m_plot], p_s[m_plot], color="#1f6fd6", lw=1.05,
                label=f"{lbl_sw}: TR={tr_s:+.3f}, HO={ho_s:+.3f}" + (f", 2018-25={fut_s:+.3f}" if np.isfinite(fut_s) else ""))
        ax.set_xlim(1882.0, 2025.0)
        ax.set_ylabel(iname)
        ax.legend(loc="upper left", fontsize=8.2, frameon=False)
        ax.grid(True, alpha=0.3)
        if row == len(idx_files):
            ax.set_xlabel("Year (light shade: 2000-2017 blind HO; darker shade: 2018-2025 post-xlsm future)")

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = HERE / "tnona_canonical_balance.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
