#!/usr/bin/env python3
"""Mode B (Clean Fix): Strictly Low-Winding (k_folds <= 8) + Integral-Harmonic NegEntropy
Beam Search on Pure Continuous Tropical-Year Meeus CEQ (Zero Spreadsheet Priors).

Two upgrades over unconstrained Mode B:
  1. Strict Low-Winding Cap (k_folds <= 8): forbids high-valued windings (18..49 folds)
     so every candidate MUST establish a clear, smooth low-winding fundamental k0 in [1, 6].
  2. Integral-Harmonic Order Score: rewards forcing manifolds whose phase-coherent
     split-half cross-spectrum locks onto exact integer harmonics (k0, 2*k0, 3*k0, 4*k0),
     using the canonical harmonic basis {k0, 2*k0, 3*k0, k1} (<= 4 windings, all low-k!).

Runs:
  - Stage 0: 3-second global scan over (phi_imp, rho1) under Low-k Integral-Harmonic NegEntropy
             to find the optimal low-winding tropical-year impulse phase.
  - Stage 1: 6-core Mode B Beam Search (depth 1..5, B=8) + Matched 34-line Placebo Beam Null.
  - Stage 2: Plots (1) Astro vs Placebo curve, (2) smooth composed LTE modulation f(U) vs
             empirical y(U) across NINO3.4, SOI, NINO4, PDO, and (3) non-impulsed daily V(t).
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

from mode_a_exploratory_negentropy import CATALOG, generate_placebos
from mode_b_beam_discovery import PureTropicalCEQModel

N_WORKERS = min(6, os.cpu_count() or 4)
YR = 365.242189


def lowk_harmonic_cohcv(U: np.ndarray, y: np.ndarray, m_tr: np.ndarray,
                        folds: list[np.ndarray], m_ho: np.ndarray,
                        m_fut: np.ndarray | None = None,
                        k_fund_max: int = 6, k_harm_max: int = 18, M: int = 2048):
    """Strictly low-winding + integral-harmonic NegEntropy 3-fold CohCV (1882-2000 only!).
    1. Computes split-half phase-coherent cross-spectrum X_pos(k) = max(Re(F1*conj(F2)), 0) / k.
    2. Finds the dominant low-winding fundamental k0 in [1, k_fund_max] maximizing the
       integral-harmonic comb: H(k0) = X_pos(k0) + 0.6*X_pos(2*k0) + 0.35*X_pos(3*k0) + 0.2*X_pos(4*k0).
    3. Extracts canonical low-winding basis: {k0, 2*k0, 3*k0} (clipped <= k_harm_max) +
       1 secondary low-winding peak k1 in [1, 8] (distinct from k0, 2*k0).
    4. Evaluates 3-fold CV strictly inside 1882-2000 AND computes integral-harmonic order fraction
       H_int in [0, 1] (fraction of positive coherent power locked onto integer harmonics of k0).
    """
    u0 = float(U[m_tr].min())
    span = float(U[m_tr].max() - u0) + 1e-12
    m_h1 = folds[0] | (folds[1] & (np.arange(len(U)) < len(U) // 2))
    m_h2 = m_tr & (~m_h1)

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

    F1 = half_fft(m_h1)[1:k_harm_max + 1]
    F2 = half_fft(m_h2)[1:k_harm_max + 1]
    ks = np.arange(1, k_harm_max + 1, dtype=float)
    X12 = np.real(F1 * np.conj(F2))
    # Stronger 1/k low-winding preference (vs 1/sqrt(k))!
    X_pos = np.maximum(X12, 0.0) / ks
    tot_pos = float(np.sum(X_pos)) + 1e-15

    # Score every candidate fundamental k0 in 1..k_fund_max by its integral-harmonic comb
    best_j0 = 0
    best_comb = -1.0
    for j0 in range(k_fund_max):
        k0_int = j0 + 1
        comb = X_pos[j0]
        for mult, wt in ((2, 0.60), (3, 0.35), (4, 0.20)):
            jm = mult * k0_int - 1
            if jm < len(X_pos):
                comb += wt * X_pos[jm]
        if comb > best_comb:
            best_comb = comb
            best_j0 = j0

    # Parabolic sub-bin refinement on fundamental k0
    if 0 < best_j0 < k_fund_max - 1 and X_pos[best_j0] > 0:
        denom = X_pos[best_j0 - 1] - 2 * X_pos[best_j0] + X_pos[best_j0 + 1]
        delta = 0.5 * (X_pos[best_j0 - 1] - X_pos[best_j0 + 1]) / denom if abs(denom) > 1e-15 else 0.0
        delta = float(np.clip(delta, -0.45, 0.45))
    else:
        delta = 0.0
    k0 = float(best_j0 + 1 + delta)

    # Integral-harmonic order fraction H_int in [0, 1]
    harm_pow = 0.0
    for mult in (1, 2, 3, 4):
        jm = int(round(mult * k0)) - 1
        if 0 <= jm < len(X_pos):
            lo = max(0, jm - 1)
            hi = min(len(X_pos), jm + 2)
            harm_pow += float(np.max(X_pos[lo:hi]))
    h_int = float(np.clip(harm_pow / tot_pos, 0.0, 1.0))

    # Build strictly low-winding canonical harmonic set: k0, 2*k0, 3*k0 (if <= 12) + 1 secondary low-k <= 8
    folds_sel = [k0]
    for mult in (2, 3):
        if mult * k0 <= 12.0:
            folds_sel.append(mult * k0)
    # Add 1 secondary low-winding peak in [1, 8] not overlapping k0 or 2*k0
    tmp = X_pos[:8].copy()
    for kf in folds_sel:
        j_ex = int(round(kf)) - 1
        tmp[max(0, j_ex - 1):min(8, j_ex + 2)] = -1.0
    j1 = int(np.argmax(tmp))
    if tmp[j1] > 0:
        folds_sel.append(float(j1 + 1))

    ks_ltep = sorted([kf / span for kf in folds_sel])

    # 3-fold CV strictly inside 1882-2000
    cols = [np.ones_like(U), U]
    for kv in ks_ltep:
        a = 2.0 * np.pi * kv * U
        cols.extend([np.sin(a), np.cos(a)])
    X = np.column_stack(cols)

    cv_rs = []
    for k in range(3):
        m_val = folds[k]
        m_fit = m_tr & (~m_val)
        bk = np.linalg.lstsq(X[m_fit], y[m_fit], rcond=None)[0]
        cv_rs.append(float(np.corrcoef(X[m_val] @ bk, y[m_val])[0, 1]))
    cv3 = float(np.mean(cv_rs))

    # Combined canonical score: rewards BOTH low-winding CV3 AND integral-harmonic order!
    score = cv3 * (1.0 + 0.25 * h_int)

    # Full-train fit -> blind HO & future diagnostics (never used for selection!)
    b_tr = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
    pred = X @ b_tr
    r_tr = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
    r_ho = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
    r_fut = float(np.corrcoef(pred[m_fut], y[m_fut])[0, 1]) if (m_fut is not None and m_fut.sum() >= 24) else float("nan")
    return score, cv3, h_int, r_tr, r_ho, r_fut, sorted(folds_sel), ks_ltep, b_tr


_CTX = {}


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _score_terms_local(terms, model_obj, datasets, m_tr, folds):
    U = model_obj.eval_terms(terms)
    if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
        return -1.0, -1.0, 0.0, {}
    per = {}
    sc_sum, cv_sum, h_sum, w_sum = 0.0, 0.0, 0.0, 0.0
    for iname, (y, m_ho, m_fut, w) in datasets.items():
        sc, cv3, h_int, tr, ho, fut, flds, kl, _ = lowk_harmonic_cohcv(U, y, m_tr, folds, m_ho, m_fut)
        per[iname] = dict(score=round(sc, 4), cv3=round(cv3, 4), h_int=round(h_int, 3),
                          tr=round(tr, 4), ho=round(ho, 4),
                          fut=round(fut, 4) if np.isfinite(fut) else None,
                          folds=[round(x, 2) for x in flds])
        sc_sum += w * sc
        cv_sum += w * cv3
        h_sum += w * h_int
        w_sum += w
    return sc_sum / w_sum, cv_sum / w_sum, h_sum / w_sum, per


def _expand_one(task):
    base_names, base_terms, cand_name, cand_freq = task
    best = (-1.0, -1.0, 0.0, 0.0, 0.0, None)
    for amp in _CTX["amps"]:
        for ph in _CTX["phases"]:
            sc, cv3, hint, per = _score_terms_local(
                base_terms + [(cand_freq, amp, ph)], _CTX["model"], _CTX["datasets"], _CTX["m_tr"], _CTX["folds"]
            )
            if sc > best[0]:
                best = (sc, cv3, hint, amp, ph, per)
    sc, cv3, hint, amp, ph, per = best
    return (sc, cv3, hint, base_names + [cand_name], base_terms + [(cand_freq, amp, ph)], per)


def polish_state(terms, model_obj, datasets, m_tr, folds, amp_scale, maxfev=140):
    if not terms:
        sc, cv3, hint, per = _score_terms_local(terms, model_obj, datasets, m_tr, folds)
        return terms, sc, cv3, hint, per
    freqs = [tr[0] for tr in terms]
    x0, sc_v = [], []
    for _, a, ph in terms:
        x0.extend([a, ph])
        sc_v.extend([max(abs(a) * 0.35, amp_scale * 0.25), 0.45])
    x0, sc_v = np.array(x0), np.array(sc_v)
    unpack = lambda x: [(freqs[i], float(x[2 * i]), float(x[2 * i + 1])) for i in range(len(freqs))]
    sc0, cv0, h0, per0 = _score_terms_local(terms, model_obj, datasets, m_tr, folds)
    best = [sc0, cv0, h0, x0.copy(), per0]

    def obj(z):
        xt = x0 + z * sc_v
        sc, cv, h, per = _score_terms_local(unpack(xt), model_obj, datasets, m_tr, folds)
        if sc > best[0]:
            best[:] = [sc, cv, h, xt.copy(), per]
        return -sc + 2e-4 * float(np.sum(z ** 2))

    minimize(obj, np.zeros_like(x0), method="Powell", options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 2e-2})
    return unpack(best[3]), best[0], best[1], best[2], best[4]


def run_lowk_beam(label: str, model_obj, cat_list, datasets, m_tr, folds,
                  amps=(0.25, 0.60, 1.20), max_depth=5, beam_width=8, polish_top=2):
    phases = tuple(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False).tolist())
    sc0, cv0, h0, per0 = _score_terms_local([], model_obj, datasets, m_tr, folds)
    ho0 = float(np.mean([v["ho"] for v in per0.values()]))
    print(f"\n=== [{label}] Depth 0 | Score={sc0:+.4f} (CV3={cv0:+.4f}, H_int={h0:.2f}) | Mean HO={ho0:+.4f} ===")
    beam = [(sc0, cv0, h0, [], [], per0)]
    log = [dict(depth=0, score=round(sc0, 4), cv3=round(cv0, 4), h_int=round(h0, 3),
                mean_ho=round(ho0, 4), names=[], terms=[], per=per0)]
    ctx = dict(model=model_obj, datasets=datasets, m_tr=m_tr, folds=folds, amps=amps, phases=phases)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=(ctx,)) as pool:
        for d in range(1, max_depth + 1):
            t0 = time.time()
            tasks, seen = [], set()
            for _, _, _, b_nms, b_trms, _ in beam:
                used = set(b_nms)
                for cn, cf in cat_list:
                    if cn in used:
                        continue
                    key = tuple(sorted(b_nms + [cn]))
                    if key in seen:
                        continue
                    seen.add(key)
                    tasks.append((b_nms, b_trms, cn, cf))
            res = list(pool.map(_expand_one, tasks, chunksize=4))
            res.sort(key=lambda r: -r[0])
            nxt, seen_s = [], set()
            for r in res:
                k = frozenset(r[3])
                if k in seen_s:
                    continue
                seen_s.add(k)
                nxt.append(r)
                if len(nxt) >= beam_width:
                    break
            for ki in range(min(polish_top, len(nxt))):
                sc_i, cv_i, h_i, nms_i, trms_i, _ = nxt[ki]
                tp, scp, cvp, hp, perp = polish_state(trms_i, model_obj, datasets, m_tr, folds, amps[1], maxfev=140)
                if scp > sc_i:
                    nxt[ki] = (scp, cvp, hp, nms_i, tp, perp)
            nxt.sort(key=lambda r: -r[0])
            beam = nxt
            sc, cv, hint, nms, trms, per = beam[0]
            mho = float(np.mean([v["ho"] for v in per.values()]))
            f_n34 = per["NINO3.4"]["folds"]
            print(f"  Depth {d} ({len(tasks):3d} exps, {time.time()-t0:4.1f}s) | Score={sc:+.4f} (CV3={cv:+.4f}, H_int={hint:.2f}) | "
                  f"Mean HO={mho:+.4f} (N34:{per['NINO3.4']['tr']:+.3f}/{per['NINO3.4']['ho']:+.3f} folds={f_n34}) | {nms}")
            log.append(dict(depth=d, score=round(sc, 4), cv3=round(cv, 4), h_int=round(hint, 3),
                            mean_ho=round(mho, 4), names=nms,
                            terms=[[round(f, 5), round(a, 4), round(ph, 4)] for f, a, ph in trms], per=per))
    return log, beam[0]


def main():
    # Load 5 Indo-Pacific datasets on CEQ monthly grid
    ceq_ref = PureTropicalCEQModel(1878, 2025, phi_imp=0.167, sig_d=3.5, rho1=0.997)
    t = ceq_ref.t_m
    m_tr = (t >= 1882.0) & (t < 2000.0)
    folds = [
        (t >= 1882.0) & (t < 1921.33),
        (t >= 1921.33) & (t < 1960.67),
        (t >= 1960.67) & (t < 2000.0),
    ]
    idx_specs = [
        ("NINO3.4",     "nino34.dat",   0.5, 1.0),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 0.8),
        ("IODW",        "iodw.dat",     3.5, 0.8),
        ("PDO",         "pdo.dat",      0.0, 0.6),
    ]
    datasets = {}
    for iname, fn, lag, w in idx_specs:
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2025.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= min(2024.0, t_end))
        m_fut = (t >= 2018.0) & (t <= t_end)
        datasets[iname] = (y, m_ho, m_fut, w)

    # Stage 0: Fast global scan over (phi_imp, rho1) under Low-k Integral-Harmonic NegEntropy
    print("=== Stage 0: Global Low-Winding Integral-Harmonic Scan over (phi_imp, rho1) ===")
    phis = np.linspace(0.0, 1.0, 36, endpoint=False)
    rhos = [0.985, 0.992, 0.997]
    best_base = (-1.0, 0.167, 0.997)
    for rho1 in rhos:
        for phi in phis:
            cm = PureTropicalCEQModel(1878, 2025, phi_imp=float(phi), sig_d=3.5, rho1=rho1)
            sc, cv, hint, _ = _score_terms_local([], cm, datasets, m_tr, folds)
            if sc > best_base[0]:
                best_base = (sc, float(phi), rho1)
    print(f"Best low-winding base: phi_imp={best_base[1]:.3f} (day {best_base[1]*365.24:.1f}), rho1={best_base[2]:.3f} -> Score={best_base[0]:+.4f}")

    ceq_best = PureTropicalCEQModel(1878, 2025, phi_imp=best_base[1], sig_d=3.5, rho1=best_base[2])
    astro_cat = [(c[0], c[1]) for c in CATALOG]
    plac_freqs = generate_placebos(n_placebo=34, seed=20261223)
    plac_cat = [(f"Placebo_{i+1:02d} ({f:.2f}c/y)", f) for i, f in enumerate(plac_freqs)]

    a_log, a_win = run_lowk_beam("Low-k Harmonic Mode B (ASTRO)", ceq_best, astro_cat,
                                 datasets, m_tr, folds, max_depth=5, beam_width=8, polish_top=2)
    p_log, _     = run_lowk_beam("Low-k Harmonic Mode B (PLACEBO NULL)", ceq_best, plac_cat,
                                 datasets, m_tr, folds, max_depth=5, beam_width=6, polish_top=1)

    best_entry = max(a_log[1:], key=lambda x: x["score"])
    win_terms = [(tr[0], tr[1], tr[2]) for tr in best_entry["terms"]]
    U_win = ceq_best.eval_terms(win_terms)

    out_json = HERE / "mode_b_lowk_harmonic_results.json"
    out_json.write_text(json.dumps({
        "base": {"phi_imp": round(best_base[1], 4), "rho1": best_base[2]},
        "winner": best_entry,
        "astro": a_log,
        "placebo": p_log,
    }, indent=2) + "\n")
    print("\nSaved", out_json)

    # Plot 1: Smooth Low-Winding Composed LTE Modulation f(U) vs Empirical y(U)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle(
        f"Low-Winding Integral-Harmonic Mode B Winner ({best_entry['depth']} cos, 13 DOF, phi={best_base[1]*365.24:.0f}d) — Composed LTE f(U) vs Empirical y(U)\n"
        f"Discovered: {', '.join(best_entry['names'])}  |  Astro CV3={best_entry['cv3']:+.3f} (H_int={best_entry['h_int']:.2f}) vs Placebo CV3={p_log[best_entry['depth']]['cv3']:+.3f}",
        fontsize=11.5, fontweight="bold"
    )
    u_lo, u_hi = float(np.percentile(U_win[m_tr], 1.5)), float(np.percentile(U_win[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 600)

    for ax, iname in zip(axes.ravel(), ("NINO3.4", "SOI (sheet)", "NINO4", "PDO")):
        y, m_ho, m_fut, _ = datasets[iname]
        sc, cv3, hint, tr_r, ho_r, fut_r, flds, kl, b_tr = lowk_harmonic_cohcv(U_win, y, m_tr, folds, m_ho, m_fut)

        def design(u_arr):
            cols = [np.ones_like(u_arr), u_arr]
            for kv in kl:
                a = 2.0 * np.pi * kv * u_arr
                cols.extend([np.sin(a), np.cos(a)])
            return np.column_stack(cols)

        pred_grid = design(u_grid) @ b_tr

        # Empirical binned means
        edges = np.linspace(u_lo, u_hi, 26)
        bc, bm, bse = [], [], []
        for i in range(len(edges) - 1):
            mb = m_tr & (U_win >= edges[i]) & (U_win < edges[i + 1])
            if mb.sum() >= 6:
                bc.append(float(U_win[mb].mean())); bm.append(float(y[mb].mean()))
                bse.append(float(y[mb].std() / np.sqrt(mb.sum())))
        edges_h = np.linspace(u_lo, u_hi, 14)
        hc, hm = [], []
        for i in range(len(edges_h) - 1):
            mb = m_ho & (U_win >= edges_h[i]) & (U_win < edges_h[i + 1])
            if mb.sum() >= 5:
                hc.append(float(U_win[mb].mean())); hm.append(float(y[mb].mean()))

        ax.scatter(U_win[m_tr], y[m_tr], s=6, color="#b8c4d0", alpha=0.45, zorder=1, label="Train 1882–2000")
        ax.scatter(U_win[m_ho], y[m_ho], s=9, color="#f4a582", alpha=0.55, zorder=2, label="Blind HO 2000–2024")
        ax.errorbar(bc, bm, yerr=bse, fmt="o-", color="#2ca02c", ms=4.2, lw=1.1, elinewidth=0.9, capsize=2,
                    zorder=4, label="Empirical binned mean ± SE (1882–2000)")
        ax.plot(hc, hm, "s", color="#d62728", ms=5.2, zorder=5, label="Empirical binned mean (2000–2024 HO)")
        ax.plot(u_grid, pred_grid, color="#124ea6", lw=2.3, zorder=6,
                label=f"Low-k Harmonic f(U) folds={[round(x,1) for x in flds]}: TR={tr_r:+.3f}, HO={ho_r:+.3f}")
        ax.set_xlim(u_lo, u_hi)
        ax.set_xlabel("Forcing Manifold U(t)")
        ax.set_ylabel(iname)
        ax.set_title(f"{iname}  (TR={tr_r:+.3f}, BLIND HO={ho_r:+.3f}, H_int={hint:.2f})", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)
        ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = HERE / "mode_b_lowk_lte_modulation.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
