#!/usr/bin/env python3
"""Upgraded Canonical Continuous-Time Equatorial-Crossing Model (CEQ-NL):
Adds AR2 oceanic filter + impulse DC offset b0 + M*N / M^2 / M^2*N nonlinear distance x
declination mixing to PureTropicalCEQModel, then runs Low-Winding Integral-Harmonic
NegEntropy (k_fund <= 6, exact 1:2:3 harmonics) + Mode B Beam Search (1..5 lunar lines)
to push low-winding training skill TR > 0.60 while keeping a smooth canonical f(U)!
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

from canonical_ceq10 import meeus_moon_exact
from mode_a_exploratory_negentropy import CATALOG
from mode_b_lowk_harmonic import lowk_harmonic_cohcv

N_WORKERS = min(6, os.cpu_count() or 4)
YR = 365.242189


class CEQNonlinearModel:
    """Continuous-time tropical-year Meeus Ch. 47 equatorial-crossing model with:
      - Nonlinear distance x crossing potential: V = M + cN*N + cMN*M*N + cM2*M^2 + cM2N*M^2*N
      - Sub-day tropical-year impulse gate (phi_imp, sig_d, b0 DC offset)
      - 2nd-order oceanic memory (AR2 rho1, rho2 + 1-mo tap1)
      - Arbitrary additive lunar lines injected into M or N.
    """
    def __init__(self, y_start: int = 1878, y_end: int = 2025):
        self.y_start = y_start
        n_days = int((y_end - y_start + 1) * YR)
        self.t_d = y_start + np.arange(n_days) / YR
        t_jul = 2000.0 + (self.t_d - 2000.0) * (YR / 365.25)
        r_km, dec, _ = meeus_moon_exact(t_jul)

        d_raw = (385000.56 / r_km) ** 3 - 1.0
        q2_raw = np.cos(2.0 * dec)
        qs_raw = np.abs(np.sin(dec))
        q1_raw = np.cos(dec)
        q1s_raw = np.sin(dec)

        self.d = (d_raw - d_raw.mean()) / d_raw.std()
        self.q2 = (q2_raw - q2_raw.mean()) / q2_raw.std()
        self.qs = (qs_raw - qs_raw.mean()) / qs_raw.std()
        self.q1c = (q1_raw - q1_raw.mean()) / q1_raw.std()
        self.q1s = (q1s_raw - q1s_raw.mean()) / q1s_raw.std()

        self.frac_d = self.t_d - np.floor(self.t_d)
        n_mo = (y_end - y_start) * 12 + 1
        self.t_m = y_start + np.arange(n_mo) / 12.0
        self.n_mo = n_mo
        self.idx_m = np.clip(np.floor((self.t_d - y_start) * 12.0 + 0.5).astype(int), 0, n_mo - 1)

    def forward(self, core_p: np.ndarray, extra_terms: list[tuple[float, float, float]] = ()) -> np.ndarray:
        """core_p (11 physical DOF):
           [phi_imp, log_sig_d, b0, rho1, rho2, tap1, cN, cMN, cM2, cM2N, ws]
        """
        phi_imp, log_sig_d, b0, rho1, rho2, tap1, cN, cMN, cM2, cM2N, ws = core_p
        phi = phi_imp % 1.0
        sig_yr = np.exp(np.clip(log_sig_d, np.log(1.0), np.log(25.0))) / YR

        # Sparse active daily window (ker > 1e-3) for 20x speed!
        diff = (self.frac_d - phi + 0.5) % 1.0 - 0.5
        act = np.abs(diff) < 3.8 * sig_yr
        ker = np.exp(-0.5 * (diff[act] / sig_yr) ** 2)
        t_a = self.t_d[act]
        idx_a = self.idx_m[act]

        M = self.d[act].copy()
        N = self.q2[act] + ws * self.qs[act]
        for freq, amp, ph in extra_terms:
            if abs(amp) > 1e-12:
                N = N + amp * np.cos(2.0 * np.pi * freq * t_a + ph)

        V = M + cN * N + cMN * (M * N) + cM2 * (M * M) + cM2N * (M * M * N)
        yr_w = float(sig_yr * YR * np.sqrt(2.0 * np.pi)) + 1e-12
        Q = np.bincount(idx_a, weights=ker * (V + b0), minlength=self.n_mo) / yr_w

        # 1-mo FIR tap + AR2 oceanic leaky integrator
        t1 = float(np.clip(tap1, -0.45, 0.45))
        r1 = float(np.clip(rho1, 0.90, 0.9992))
        r2 = float(np.clip(rho2, -0.30, 0.30))
        if r1 + r2 >= 0.9995:
            r2 = 0.9995 - r1
        return lfilter([1.0 - t1, t1], [1.0, -r1, -r2], Q)


_CTX = {}


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _eval_joint(core_p, terms, model_obj, datasets, m_tr, folds):
    U = model_obj.forward(core_p, terms)
    if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
        return -1.0, -1.0, -1.0, {}
    per = {}
    sc_s, cv_s, tr_s, w_s = 0.0, 0.0, 0.0, 0.0
    for iname, (y, m_ho, w) in datasets.items():
        sc, cv3, hint, tr, ho, _, flds, _, _ = lowk_harmonic_cohcv(U, y, m_tr, folds, m_ho)
        per[iname] = dict(score=round(sc, 4), cv3=round(cv3, 4), h_int=round(hint, 3),
                          tr=round(tr, 4), ho=round(ho, 4), folds=[round(x, 2) for x in flds])
        # Balance CV3 + TR + integral-harmonic order strictly inside 1882-2000!
        sc_s += w * (0.55 * sc + 0.45 * tr * (1.0 + 0.15 * hint))
        cv_s += w * cv3
        tr_s += w * tr
        w_s += w
    return sc_s / w_s, cv_s / w_s, tr_s / w_s, per


def _expand_task(task):
    base_names, base_terms, cname, cfreq = task
    best = (-1.0, -1.0, -1.0, 0.0, 0.0, None)
    for amp in _CTX["amps"]:
        for ph in _CTX["phases"]:
            sc, cv, tr, per = _eval_joint(
                _CTX["core_p"], base_terms + [(cfreq, amp, ph)],
                _CTX["model"], _CTX["datasets"], _CTX["m_tr"], _CTX["folds"]
            )
            if sc > best[0]:
                best = (sc, cv, tr, amp, ph, per)
    sc, cv, tr, amp, ph, per = best
    return (sc, cv, tr, base_names + [cname], base_terms + [(cfreq, amp, ph)], per)


def main():
    t0_all = time.time()
    ceq = CEQNonlinearModel(1878, 2025)
    t = ceq.t_m
    m_tr = (t >= 1882.0) & (t < 2000.0)
    folds = [
        (t >= 1882.0) & (t < 1921.33),
        (t >= 1921.33) & (t < 1960.67),
        (t >= 1960.67) & (t < 2000.0),
    ]
    specs = [
        ("NINO3.4",     "nino34.dat",   0.5, 1.2),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 1.0),
        ("PDO",         "pdo.dat",      0.0, 0.6),
    ]
    datasets = {}
    for iname, fn, lag, w in specs:
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        m_ho = (t >= 2000.0) & (t <= min(2024.0, raw[-1, 0]))
        datasets[iname] = (y, m_ho, w)

    # Stage 1: Global deterministic scan over (phi_imp, b0, rho1) with nonlinear M*N base
    print("=== Stage 1a: Global Low-Winding Scan for CEQ-NL (AR2 + M*N + b0) ===")
    phis = np.linspace(0.0, 1.0, 36, endpoint=False)
    b0s = [0.0, 0.35]
    rhos = [0.985, 0.993]
    cands = []
    for b0 in b0s:
        for rho1 in rhos:
            for phi in phis:
                cp = np.array([phi, np.log(4.0), b0, rho1, 0.0, 0.0, 0.5, -0.15, 0.15, -0.05, 0.15])
                sc, cv, tr, per = _eval_joint(cp, [], ceq, datasets, m_tr, folds)
                cands.append((sc, cp, per))
    cands.sort(key=lambda x: -x[0])
    top3 = []
    for sc, cp, per in cands:
        if all(min(abs(cp[0] - s[1][0]), 1.0 - abs(cp[0] - s[1][0])) > 25.0 / 365.24 for s in top3):
            top3.append((sc, cp, per))
            print(f"  phi={cp[0]:.3f} (day {cp[0]*YR:5.1f}), b0={cp[2]:.2f}, rho1={cp[3]:.3f} | "
                  f"Score={sc:+.4f} | N34: TR={per['NINO3.4']['tr']:+.3f} HO={per['NINO3.4']['ho']:+.3f} folds={per['NINO3.4']['folds']}")
        if len(top3) >= 3:
            break

    # Stage 1b: 11-DOF Powell polish of CEQ-NL core from top 3 starts
    print("\n=== Stage 1b: 11-DOF CEQ-NL Core Powell Polish (Zero Cosines Yet) ===")
    core_scales = np.array([0.04, 0.5, 0.35, 0.012, 0.12, 0.20, 0.5, 0.25, 0.25, 0.15, 0.35])
    best_core = (-1.0, None, None)
    for k_i, (sc0, cp0, _) in enumerate(top3, start=1):
        best_s = [sc0, cp0.copy()]
        def obj(z):
            cp_try = cp0 + z * core_scales
            sc, _, _, _ = _eval_joint(cp_try, [], ceq, datasets, m_tr, folds)
            if sc > best_s[0]:
                best_s[0] = sc; best_s[1] = cp_try.copy()
            return -sc + 2e-4 * float(np.sum(z ** 2))
        minimize(obj, np.zeros(11), method="Powell", options={"maxfev": 450, "ftol": 1e-3, "xtol": 2e-2})
        sc_f, cv_f, tr_f, per_f = _eval_joint(best_s[1], [], ceq, datasets, m_tr, folds)
        print(f"  Start #{k_i}: Score={sc_f:+.4f} (CV3={cv_f:+.3f}) | "
              f"N34: TR={per_f['NINO3.4']['tr']:+.3f} HO={per_f['NINO3.4']['ho']:+.3f} folds={per_f['NINO3.4']['folds']} | "
              f"SOI: TR={per_f['SOI (sheet)']['tr']:+.3f} HO={per_f['SOI (sheet)']['ho']:+.3f}")
        if sc_f > best_core[0]:
            best_core = (sc_f, best_s[1].copy(), per_f)

    core_p = best_core[1]

    # Stage 2: 6-core Mode B Beam Search adding 1..5 physical lunar lines to CEQ-NL
    print("\n=== Stage 2: 6-Core Low-Winding Integral-Harmonic Mode B on CEQ-NL (Depth 1..5) ===")
    astro_cat = [(c[0], c[1]) for c in CATALOG]
    amps = (0.25, 0.65, 1.30)
    phases = tuple(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False).tolist())
    beam = [(best_core[0], 0.0, 0.0, [], [], best_core[2])]
    ctx = dict(core_p=core_p, model=ceq, datasets=datasets, m_tr=m_tr, folds=folds, amps=amps, phases=phases)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=(ctx,)) as pool:
        for d in range(1, 6):
            t1 = time.time()
            tasks, seen = [], set()
            for _, _, _, bnms, btrms, _ in beam:
                used = set(bnms)
                for cn, cf in astro_cat:
                    if cn in used: continue
                    key = tuple(sorted(bnms + [cn]))
                    if key in seen: continue
                    seen.add(key)
                    tasks.append((bnms, btrms, cn, cf))
            res = list(pool.map(_expand_task, tasks, chunksize=4))
            res.sort(key=lambda r: -r[0])
            nxt, seen_s = [], set()
            for r in res:
                k = frozenset(r[3])
                if k in seen_s: continue
                seen_s.add(k)
                nxt.append(r)
                if len(nxt) >= 8: break
            beam = nxt
            sc, cv, tr, nms, trms, per = beam[0]
            print(f"  Depth {d} ({len(tasks):3d} exps, {time.time()-t1:4.1f}s) | Score={sc:+.4f} | "
                  f"N34: TR={per['NINO3.4']['tr']:+.3f} HO={per['NINO3.4']['ho']:+.3f} folds={per['NINO3.4']['folds']} | "
                  f"SOI: TR={per['SOI (sheet)']['tr']:+.3f} HO={per['SOI (sheet)']['ho']:+.3f} | {nms}")

    # Stage 3: Joint Polish of (11 core_p + 5 discovered lunar lines = 21 total physical DOF!)
    print("\n=== Stage 3: Joint 21-DOF Polish of CEQ-NL + 5 Discovered Lunar Lines (Strictly 1882-2000) ===")
    win_nms = beam[0][3]
    win_trms = beam[0][4]
    freqs = [tr[0] for tr in win_trms]
    x0 = list(core_p)
    sc_v = list(0.5 * core_scales)
    for _, a, ph in win_trms:
        x0.extend([a, ph])
        sc_v.extend([max(abs(a) * 0.35, 0.25), 0.45])
    x0, sc_v = np.array(x0), np.array(sc_v)

    def unpack_all(x):
        cp = x[:11]
        trms = [(freqs[i], float(x[11 + 2 * i]), float(x[12 + 2 * i])) for i in range(len(freqs))]
        return cp, trms

    sc_init, _, _, _ = _eval_joint(core_p, win_trms, ceq, datasets, m_tr, folds)
    best_j = [sc_init, x0.copy()]

    def obj_j(z):
        xt = x0 + z * sc_v
        cp_t, trms_t = unpack_all(xt)
        sc, _, _, _ = _eval_joint(cp_t, trms_t, ceq, datasets, m_tr, folds)
        if sc > best_j[0]:
            best_j[0] = sc; best_j[1] = xt.copy()
        return -sc + 2e-4 * float(np.sum(z ** 2))

    minimize(obj_j, np.zeros_like(x0), method="Powell", options={"maxfev": 800, "ftol": 1e-3, "xtol": 2e-2})
    cp_fin, trms_fin = unpack_all(best_j[1])
    sc_fin, cv_fin, tr_fin, per_fin = _eval_joint(cp_fin, trms_fin, ceq, datasets, m_tr, folds)
    print(f"Final CEQ-NL-5cos (21 total DOF, -60% vs 53-DOF SOI_SHEET) [{time.time()-t0_all:.1f}s]:")
    print(f"  Discovered lines: {win_nms}")
    for iname, _, _, _ in specs:
        d = per_fin[iname]
        print(f"  {iname:12s} | folds={d['folds']} | H_int={d['h_int']:.2f} | TR={d['tr']:+.3f}  BLIND_HO={d['ho']:+.3f}")

    # Save JSON + Plot 2x2 smooth low-winding f(U) vs empirical y(U)
    out_json = HERE / "ceq_nl_lowk_results.json"
    out_json.write_text(json.dumps({
        "dof": 21,
        "core_p": [round(float(x), 5) for x in cp_fin],
        "names": win_nms,
        "terms": [[round(f, 5), round(a, 4), round(ph, 4)] for f, a, ph in trms_fin],
        "results": per_fin,
    }, indent=2) + "\n")

    U_fin = ceq.forward(cp_fin, trms_fin)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle(
        f"Upgraded CEQ-NL + 5 Blindly-Discovered Lines (21 Total DOF, -60% vs 53 DOF) — Low-Winding Harmonic f(U)\n"
        f"AR2 + M*N Mixing + {', '.join(win_nms)}  (Strictly 1882–2000 Fit; Zero Winding Optimization)",
        fontsize=11.4, fontweight="bold"
    )
    u_lo, u_hi = float(np.percentile(U_fin[m_tr], 1.5)), float(np.percentile(U_fin[m_tr], 98.5))
    u_grid = np.linspace(u_lo, u_hi, 600)

    for ax, (iname, _, _, _) in zip(axes.ravel(), specs):
        y, m_ho, _ = datasets[iname]
        sc, cv3, hint, tr_r, ho_r, _, flds, kl, b_tr = lowk_harmonic_cohcv(U_fin, y, m_tr, folds, m_ho)
        def design(u_arr):
            cols = [np.ones_like(u_arr), u_arr]
            for kv in kl:
                a = 2.0 * np.pi * kv * u_arr; cols.extend([np.sin(a), np.cos(a)])
            return np.column_stack(cols)
        pred_grid = design(u_grid) @ b_tr
        edges = np.linspace(u_lo, u_hi, 26)
        bc, bm, bse = [], [], []
        for i in range(len(edges) - 1):
            mb = m_tr & (U_fin >= edges[i]) & (U_fin < edges[i + 1])
            if mb.sum() >= 6:
                bc.append(float(U_fin[mb].mean())); bm.append(float(y[mb].mean()))
                bse.append(float(y[mb].std() / np.sqrt(mb.sum())))
        edges_h = np.linspace(u_lo, u_hi, 14)
        hc, hm = [], []
        for i in range(len(edges_h) - 1):
            mb = m_ho & (U_fin >= edges_h[i]) & (U_fin < edges_h[i + 1])
            if mb.sum() >= 5:
                hc.append(float(U_fin[mb].mean())); hm.append(float(y[mb].mean()))

        ax.scatter(U_fin[m_tr], y[m_tr], s=6, color="#b8c4d0", alpha=0.45, zorder=1, label="Train 1882–2000")
        ax.scatter(U_fin[m_ho], y[m_ho], s=9, color="#f4a582", alpha=0.55, zorder=2, label="Blind HO 2000–2024")
        ax.errorbar(bc, bm, yerr=bse, fmt="o-", color="#2ca02c", ms=4.2, lw=1.1, elinewidth=0.9, capsize=2,
                    zorder=4, label="Empirical binned mean ± SE (1882–2000)")
        ax.plot(hc, hm, "s", color="#d62728", ms=5.2, zorder=5, label="Empirical binned mean (2000–2024 HO)")
        ax.plot(u_grid, pred_grid, color="#124ea6", lw=2.4, zorder=6,
                label=f"Harmonic f(U) folds={[round(x,1) for x in flds]}: TR={tr_r:+.3f}, HO={ho_r:+.3f}")
        ax.set_xlim(u_lo, u_hi)
        ax.set_xlabel("Forcing Manifold U(t)")
        ax.set_ylabel(iname)
        ax.set_title(f"{iname}  (TR={tr_r:+.3f}, BLIND HO={ho_r:+.3f}, H_int={hint:.2f})", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)
        ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = HERE / "ceq_nl_lowk_modulation.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
