#!/usr/bin/env python3
"""Mode B: Purely Exploratory From-Scratch Combinatorial NegEntropy Beam Search
(3-Fold Split-Half CohCV, ZERO LTE Winding Optimization) with Matched Placebo Beam Null.

Three independent blind-discovery tracks (all strictly 1882-2000 3-fold CohCV, ZERO 2000+ leakage):
  Track 1 — Indo-Pacific TnoNa-ZeroCos (0/10 cosines -> depth 1..8, beam B=10):
            Tests blind rediscovery of TnoNa's equatorial-crossing factors from 0 cosines
            across (NINO3.4, SOI, NINO4, IODW, PDO) vs a matched 34-line random-placebo beam.
  Track 2 — Indo-Pacific Pure Continuous Tropical-Year Meeus CEQ (0 cosines -> depth 1..6, B=8):
            Starts from exact daily Meeus Ch. 47 (r0/r)^3 + 0.5*cos(2*dec) + tropical-year
            spring impulse and blindly discovers 1..6 additive tidal factors vs placebo beam.
  Track 3 — Atlantic + High-Latitude AMO-ZeroCos (0/16 cosines -> depth 1..6, B=8):
            Starts from pure K/L + dec(cos, cos2) backbone (zero cosines) across
            (AMO VO, TNA, NAO, Baltic MSL) vs matched placebo beam.

Uses multiprocessing across 6 cores + scipy.signal.lfilter vectorization.
"""
from __future__ import annotations
import copy, json, os, sys, time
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

import na_forcing_model as nm
import na_forcing_tnona_model as tnm
from cohneg_sweet_spot import cohneg_fft
from canonical_equatorial_meeus import polish_windings_ols
from canonical_ceq10 import meeus_moon_exact
from mode_a_exploratory_negentropy import CATALOG, coh_cv_3fold, generate_placebos

EPHEM_CSV = DEC / "na_forcing_py/ephemeris.csv"
N_WORKERS = min(6, os.cpu_count() or 4)


# ---------------------------------------------------------------------------
# Fast Vectorized Forward Evaluators (0.15 ms per candidate!)
# ---------------------------------------------------------------------------
class TnoNaZeroCosModel:
    """Exact TnoNa backbone with ALL 10 cosines zeroed; accepts arbitrary list of (freq, amp, phase)
    injected into channel N (and optionally M for anom/Mm) using exact lfilter."""
    def __init__(self, t_all: np.ndarray, r_km_all: np.ndarray, dec_all: np.ndarray):
        p = json.loads((HERE / "seed_tnona.json").read_text())
        for k in p["cosines"]:
            p["cosines"][k][1] = 0.0
            p["cosines"][k][2] = 0.0
        self.t = t_all
        self.n = len(t_all)
        self.p = p
        base = tnm.forward(t_all, r_km_all, dec_all, p)
        self.M0 = base["M"].copy()
        self.N0 = base["N"].copy()
        self.O0 = base["O"].copy()
        self.P = base["P"].copy()
        self.U0 = base["U"].copy()
        self.sl_o = slice(2, self.n - 1)
        Mp = self.M0[1:self.n - 2]
        self.dO_dN = (p["B10"] + p["B11"] / ((1.0 + p["B12"] * Mp) ** p["B13"])) + Mp * p["C11"] + (Mp ** 2) * p["C12"]
        self.b1, self.b2, self.b8 = p["B1"], p["B2"], p["B8"]
        self.w0 = 1.0 - self.b1 - self.b2
        self.a_filt = np.array([1.0, -self.b8])

    def eval_terms(self, terms: list[tuple[float, float, float]]) -> np.ndarray:
        if not terms:
            return self.U0
        n = self.n
        c_sum = np.zeros(n)
        for freq, amp, ph in terms:
            if abs(amp) > 1e-12:
                c_sum += amp * np.cos(2.0 * np.pi * freq * self.t + ph)
        dNp = self.p["A51"] * c_sum[1:n - 2]
        Q = np.zeros(n)
        Q[self.sl_o] = (self.O0[self.sl_o] + self.dO_dN * dNp + self.p["B3"]) * self.P[self.sl_o] + self.p["B4"]
        rhs = np.zeros(n)
        rhs[5:n - 1] = Q[5:n - 1] * self.w0 + Q[4:n - 2] * self.b1 + Q[3:n - 3] * self.b2
        rhs[5] += self.b8 * self.p["R_init_6"]
        R = np.zeros(n)
        R[4] = self.p["R_init_6"]
        R[5:n - 1] = lfilter([1.0], self.a_filt, rhs[5:n - 1])
        U = np.zeros(n)
        med = np.median(np.vstack([R[4:n - 2], R[5:n - 1], R[6:n]]), axis=0)
        U[5:n - 1] = self.p["C9"] * med + self.p["C8"] * R[5:n - 1] + self.p["C10"]
        return U


class PureTropicalCEQModel:
    """Continuous daily Meeus Ch. 47 (r0/r)^3 + 0.5*cos(2*dec) with exact TROPICAL-YEAR
    impulse gate (365.242189 d/yr, phi=0.167 March broad plateau, rho1=0.997) + additive tidal terms."""
    def __init__(self, y_start: int = 1878, y_end: int = 2025, phi_imp: float = 0.167,
                 sig_d: float = 3.5, rho1: float = 0.997):
        self.y_start = y_start
        n_days = int((y_end - y_start + 1) * 365.242189)
        # Exact tropical-year grid for impulse phase; convert to Julian year for Meeus Ch. 47
        self.t_d_trop = y_start + np.arange(n_days) / 365.242189
        t_d_jul = 2000.0 + (self.t_d_trop - 2000.0) * (365.242189 / 365.25)
        r_km, dec, _ = meeus_moon_exact(t_d_jul)
        d_raw = (385000.56 / r_km) ** 3 - 1.0
        q2_raw = np.cos(2.0 * dec)
        self.d = (d_raw - d_raw.mean()) / d_raw.std()
        self.q2 = (q2_raw - q2_raw.mean()) / q2_raw.std()
        self.V0 = self.d + 0.5 * self.q2

        n_mo = (y_end - y_start) * 12 + 1
        self.t_m = y_start + np.arange(n_mo) / 12.0
        frac_d = self.t_d_trop - np.floor(self.t_d_trop)
        sig_yr = sig_d / 365.242189
        diff = (frac_d - phi_imp + 0.5) % 1.0 - 0.5
        self.ker = np.exp(-0.5 * (diff / sig_yr) ** 2)
        self.yr_w = float(sig_yr * 365.242189 * np.sqrt(2.0 * np.pi)) + 1e-12
        self.idx_m = np.clip(np.floor((self.t_d_trop - y_start) * 12.0 + 0.5).astype(int), 0, n_mo - 1)
        self.a_filt = np.array([1.0, -rho1])
        self.Q0 = np.bincount(self.idx_m, weights=self.ker * self.V0, minlength=n_mo) / self.yr_w
        self.U0 = lfilter([1.0], self.a_filt, self.Q0)
        # Keep only daily points where ker > 1e-3 for 20x faster cosine addition!
        self.act = self.ker > 1e-3
        self.t_act = self.t_d_trop[self.act]
        self.k_act = self.ker[self.act]
        self.idx_act = self.idx_m[self.act]
        self.n_mo = n_mo

    def eval_terms(self, terms: list[tuple[float, float, float]]) -> np.ndarray:
        if not terms:
            return self.U0
        c_act = np.zeros_like(self.t_act)
        for freq, amp, ph in terms:
            if abs(amp) > 1e-12:
                c_act += amp * np.cos(2.0 * np.pi * freq * self.t_act + ph)
        dQ = np.bincount(self.idx_act, weights=self.k_act * c_act, minlength=self.n_mo) / self.yr_w
        return lfilter([1.0], self.a_filt, self.Q0 + dQ)


class AMOZeroCosModel:
    """Exact AMO_SHEET K/L + declination backbone with ALL 16 cosines zeroed."""
    def __init__(self, mod: nm.NAForcingModel):
        p = nm.NAForcingParams.from_json(DEC / "na_forcing_py/seed_AMO.json")
        for r in nm.ALL_COS_ROWS:
            lbl, _, _, fr = p.cosines[str(r)]
            p.cosines[str(r)] = [lbl, 0.0, 0.0, fr]
        self.t = mod.t
        self.n = len(mod.t)
        self.p = p
        base = mod.compute_forcing(p)
        self.M0 = base["M"].copy()
        self.N0 = base["N"].copy()
        self.O0 = base["O"].copy()
        self.P = base["P"].copy()
        self.R0 = base["R"].copy()
        M = self.M0
        self.dO_dN_lin = p.E7 + p.B10 * M + p.B11 * (M ** 2) + p.B13 * (M ** 3) + p.C13 * (M ** 4)
        self.a_filt = np.array([1.0, -p.B8, -p.C8])

    def eval_terms(self, terms: list[tuple[float, float, float]]) -> np.ndarray:
        if not terms:
            return self.R0
        n = self.n
        dN = np.zeros(n)
        for freq, amp, ph in terms:
            if abs(amp) > 1e-12:
                dN += amp * np.cos(2.0 * np.pi * freq * self.t + ph)
        dO = self.dO_dN_lin * dN + self.p.C12 * (2.0 * self.N0 * dN + dN * dN)
        Q = (self.O0 + dO + self.p.B3) * self.P + self.p.B4
        p = self.p
        rhs = np.zeros(n)
        rhs[5:n - 1] = Q[5:n - 1] * (1.0 - p.B1 - p.B2) + Q[4:n - 2] * p.B1 + Q[6:n] * p.B2
        rhs[5] += p.B8 * p.R_init_4 + p.C8 * p.R_init_3
        rhs[6] += p.C8 * p.R_init_4
        R = np.zeros(n)
        R[3] = p.R_init_3
        R[4] = p.R_init_4
        R[5:n - 1] = lfilter([1.0], self.a_filt, rhs[5:n - 1])
        return R


# ---------------------------------------------------------------------------
# Worker context for parallel beam expansion
# ---------------------------------------------------------------------------
_CTX = {}


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _score_terms_local(terms, model_obj, datasets, m_ep, m_tr, folds):
    U_full = model_obj.eval_terms(terms)
    U = U_full[m_ep] if len(U_full) != len(m_tr) else U_full
    if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
        return -1.0, {}
    per = {}
    vsum, wsum = 0.0, 0.0
    for iname, (y, m_ho, m_fut, npk, w) in datasets.items():
        cv3, tr, ho, fut = coh_cv_3fold(U, y, m_tr, folds, m_ho, m_fut, n_peaks=npk)
        per[iname] = dict(cv3=round(cv3, 4), tr=round(tr, 4), ho=round(ho, 4),
                          fut=round(fut, 4) if np.isfinite(fut) else None)
        vsum += w * cv3
        wsum += w
    return vsum / wsum, per


def _expand_one_task(task):
    """Expand a single (state_idx, base_names, base_terms, cand_name, cand_freq) over amp x phase grid."""
    base_names, base_terms, cand_name, cand_freq = task
    model_obj = _CTX["model"]
    datasets = _CTX["datasets"]
    m_ep = _CTX["m_ep"]
    m_tr = _CTX["m_tr"]
    folds = _CTX["folds"]
    amps = _CTX["amps"]
    phases = _CTX["phases"]

    best_sc = -1.0
    best_amp, best_ph = 0.0, 0.0
    best_per = None
    for amp in amps:
        for ph in phases:
            terms = base_terms + [(cand_freq, amp, ph)]
            sc, per = _score_terms_local(terms, model_obj, datasets, m_ep, m_tr, folds)
            if sc > best_sc:
                best_sc = sc
                best_amp, best_ph = amp, ph
                best_per = per
    return (best_sc, base_names + [cand_name], base_terms + [(cand_freq, best_amp, best_ph)], best_per)


def polish_beam_state(names, terms, model_obj, datasets, m_ep, m_tr, folds, amp_scale, maxfev=180):
    """Fast local Powell polish of ONLY (amp, phase) of the discovered terms strictly on 1882-2000 CV3."""
    if not terms:
        return terms, *_score_terms_local(terms, model_obj, datasets, m_ep, m_tr, folds)
    freqs = [tr[0] for tr in terms]
    x0 = []
    sc_vec = []
    for _, a, ph in terms:
        x0.extend([a, ph])
        sc_vec.extend([max(abs(a) * 0.35, amp_scale * 0.25), 0.45])
    x0 = np.array(x0, dtype=float)
    sc_vec = np.array(sc_vec, dtype=float)

    def unpack(x):
        return [(freqs[i], float(x[2 * i]), float(x[2 * i + 1])) for i in range(len(freqs))]

    sc0, per0 = _score_terms_local(terms, model_obj, datasets, m_ep, m_tr, folds)
    best = [sc0, x0.copy(), per0]

    def obj(z):
        x_try = x0 + z * sc_vec
        sc, per = _score_terms_local(unpack(x_try), model_obj, datasets, m_ep, m_tr, folds)
        if sc > best[0]:
            best[0] = sc
            best[1] = x_try.copy()
            best[2] = per
        return -sc + 2e-4 * float(np.sum(z ** 2))

    minimize(obj, np.zeros_like(x0), method="Powell", options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 2e-2})
    return unpack(best[1]), best[0], best[2]


def run_beam_search(track_name: str, model_obj, catalog_list: list[tuple[str, float]],
                    datasets: dict, m_ep: np.ndarray, m_tr: np.ndarray, folds: list[np.ndarray],
                    amps: tuple[float, ...], max_depth: int = 6, beam_width: int = 8,
                    polish_top: int = 2):
    phases = tuple(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False).tolist())
    base_sc, base_per = _score_terms_local([], model_obj, datasets, m_ep, m_tr, folds)
    mean_ho0 = float(np.mean([v["ho"] for v in base_per.values()]))
    print(f"\n=== [{track_name}] Depth 0 (0 cosines) | CV3={base_sc:+.4f} | Mean Blind HO={mean_ho0:+.4f} ===")

    beam = [(base_sc, [], [], base_per)]
    depth_log = [dict(depth=0, cv3=round(base_sc, 4), mean_ho=round(mean_ho0, 4),
                      names=[], terms=[], per=base_per)]

    ctx = dict(model=model_obj, datasets=datasets, m_ep=m_ep, m_tr=m_tr,
               folds=folds, amps=amps, phases=phases)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=(ctx,)) as pool:
        for d in range(1, max_depth + 1):
            t0 = time.time()
            tasks = []
            seen_pairs = set()
            for _, b_names, b_terms, _ in beam:
                used = set(b_names)
                for cname, cfreq in catalog_list:
                    if cname in used:
                        continue
                    key = tuple(sorted(b_names + [cname]))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    tasks.append((b_names, b_terms, cname, cfreq))

            results = list(pool.map(_expand_one_task, tasks, chunksize=4))
            results.sort(key=lambda r: -r[0])

            # Keep top beam_width distinct frequency sets
            next_beam = []
            seen_sets = set()
            for sc, nms, trms, per in results:
                key = frozenset(nms)
                if key in seen_sets:
                    continue
                seen_sets.add(key)
                next_beam.append((sc, nms, trms, per))
                if len(next_beam) >= beam_width:
                    break

            # Lightly polish top polish_top states (strictly on 1882-2000 CV3)
            for k_i in range(min(polish_top, len(next_beam))):
                sc_i, nms_i, trms_i, _ = next_beam[k_i]
                trms_p, sc_p, per_p = polish_beam_state(
                    nms_i, trms_i, model_obj, datasets, m_ep, m_tr, folds,
                    amp_scale=amps[1], maxfev=140
                )
                if sc_p > sc_i:
                    next_beam[k_i] = (sc_p, nms_i, trms_p, per_p)
            next_beam.sort(key=lambda r: -r[0])
            beam = next_beam

            top_sc, top_nms, top_trms, top_per = beam[0]
            mean_ho = float(np.mean([v["ho"] for v in top_per.values()]))
            ho_str = " | ".join(f"{k}:{v['ho']:+.3f}" for k, v in list(top_per.items())[:3])
            print(f"  Depth {d} ({len(tasks):3d} exps, {time.time()-t0:4.1f}s) | Best CV3={top_sc:+.4f} | "
                  f"Mean HO={mean_ho:+.4f} ({ho_str}) | {top_nms}")
            depth_log.append(dict(
                depth=d, cv3=round(top_sc, 4), mean_ho=round(mean_ho, 4),
                names=top_nms,
                terms=[[round(f, 5), round(a, 4), round(ph, 4)] for f, a, ph in top_trms],
                per=top_per,
            ))
    return depth_log, beam[0]


def main():
    t_start = time.time()
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.5
    t_m_eph = mod.t[m_ep]
    m_tr_eph = (t_m_eph >= 1882.0) & (t_m_eph < 2000.0)
    folds_eph = [
        (t_m_eph >= 1882.0) & (t_m_eph < 1921.33),
        (t_m_eph >= 1921.33) & (t_m_eph < 1960.67),
        (t_m_eph >= 1960.67) & (t_m_eph < 2000.0),
    ]

    def load_ds(t_grid, specs):
        out = {}
        for iname, fn, lag, npk, w in specs:
            raw = np.loadtxt(DEC / "data" / fn)
            raw = raw[np.isfinite(raw[:, 1])]
            y = np.interp(t_grid + lag / 12.0, raw[:, 0], raw[:, 1])
            t_end = float(min(2025.0, raw[-1, 0]))
            m_ho = (t_grid >= 2000.0) & (t_grid <= min(2024.0, t_end))
            m_fut = (t_grid >= 2018.0) & (t_grid <= t_end)
            out[iname] = (y, m_ho, m_fut, npk, w)
        return out

    ip_specs = [
        ("NINO3.4",     "nino34.dat",   0.5, 6, 1.0),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 6, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 6, 0.8),
        ("IODW",        "iodw.dat",     3.5, 6, 0.8),
        ("PDO",         "pdo.dat",      0.0, 4, 0.6),
    ]
    atl_specs = [
        ("AMO VO",     "amo_ersst_vo.dat", 0.0, 5, 1.0),
        ("TNA",        "tna.dat",          0.0, 5, 0.8),
        ("NAO",        "nao.dat",          0.0, 5, 1.0),
        ("Baltic MSL", "baltic.dat",       0.0, 5, 0.8),
    ]

    ip_ds_eph = load_ds(t_m_eph, ip_specs)
    atl_ds_eph = load_ds(t_m_eph, atl_specs)

    astro_cat = [(c[0], c[1]) for c in CATALOG]
    plac_freqs = generate_placebos(n_placebo=34, seed=20261222)
    placebo_cat = [(f"Placebo_{i+1:02d} ({f:.2f}c/y)", f) for i, f in enumerate(plac_freqs)]

    # -----------------------------------------------------------------------
    # TRACK 1: Indo-Pacific TnoNa-ZeroCos (0/10 cosines -> depth 1..8)
    # -----------------------------------------------------------------------
    tn_model = TnoNaZeroCosModel(mod.t, mod.K * 400000.0, mod.J)
    t1_astro, t1_win = run_beam_search(
        "Track 1: Indo-Pacific TnoNa-ZeroCos (ASTRO)", tn_model, astro_cat,
        ip_ds_eph, m_ep, m_tr_eph, folds_eph, amps=(0.08, 0.22, 0.45), max_depth=8, beam_width=10, polish_top=2
    )
    t1_plac, _ = run_beam_search(
        "Track 1: Indo-Pacific TnoNa-ZeroCos (PLACEBO NULL)", tn_model, placebo_cat,
        ip_ds_eph, m_ep, m_tr_eph, folds_eph, amps=(0.08, 0.22, 0.45), max_depth=6, beam_width=6, polish_top=1
    )

    # -----------------------------------------------------------------------
    # TRACK 2: Indo-Pacific Pure Continuous Tropical-Year Meeus CEQ (depth 1..6)
    # -----------------------------------------------------------------------
    ceq_model = PureTropicalCEQModel(1878, 2025, phi_imp=0.167, sig_d=3.5, rho1=0.997)
    t_m_ceq = ceq_model.t_m
    m_tr_ceq = (t_m_ceq >= 1882.0) & (t_m_ceq < 2000.0)
    folds_ceq = [
        (t_m_ceq >= 1882.0) & (t_m_ceq < 1921.33),
        (t_m_ceq >= 1921.33) & (t_m_ceq < 1960.67),
        (t_m_ceq >= 1960.67) & (t_m_ceq < 2000.0),
    ]
    m_all_ceq = np.ones(len(t_m_ceq), dtype=bool)
    ip_ds_ceq = load_ds(t_m_ceq, ip_specs)

    t2_astro, t2_win = run_beam_search(
        "Track 2: Pure Tropical Meeus CEQ (ASTRO)", ceq_model, astro_cat,
        ip_ds_ceq, m_all_ceq, m_tr_ceq, folds_ceq, amps=(0.25, 0.60, 1.20), max_depth=6, beam_width=8, polish_top=2
    )
    t2_plac, _ = run_beam_search(
        "Track 2: Pure Tropical Meeus CEQ (PLACEBO NULL)", ceq_model, placebo_cat,
        ip_ds_ceq, m_all_ceq, m_tr_ceq, folds_ceq, amps=(0.25, 0.60, 1.20), max_depth=6, beam_width=6, polish_top=1
    )

    # -----------------------------------------------------------------------
    # TRACK 3: Atlantic + High-Latitude AMO-ZeroCos (0/16 cosines -> depth 1..6)
    # -----------------------------------------------------------------------
    amo_model = AMOZeroCosModel(mod)
    t3_astro, t3_win = run_beam_search(
        "Track 3: Atlantic+HighLat AMO-ZeroCos (ASTRO)", amo_model, astro_cat,
        atl_ds_eph, m_ep, m_tr_eph, folds_eph, amps=(0.8, 2.5, 5.5), max_depth=6, beam_width=8, polish_top=2
    )
    t3_plac, _ = run_beam_search(
        "Track 3: Atlantic+HighLat AMO-ZeroCos (PLACEBO NULL)", amo_model, placebo_cat,
        atl_ds_eph, m_ep, m_tr_eph, folds_eph, amps=(0.8, 2.5, 5.5), max_depth=6, beam_width=6, polish_top=1
    )

    # -----------------------------------------------------------------------
    # Save complete JSON report
    # -----------------------------------------------------------------------
    out_json = HERE / "mode_b_beam_results.json"
    out_json.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t_start, 1),
        "track1_tnona_zerocos": {"astro": t1_astro, "placebo": t1_plac},
        "track2_pure_ceq":      {"astro": t2_astro, "placebo": t2_plac},
        "track3_atlantic_amo":  {"astro": t3_astro, "placebo": t3_plac},
    }, indent=2) + "\n")
    print(f"\nSaved {out_json} (total elapsed: {(time.time()-t_start)/60:.1f} min)")

    # -----------------------------------------------------------------------
    # Plot 3x2 Summary Figure: Left = Astro vs Placebo CV3 & Mean Blind HO;
    # Right = Best discovered model time series on headline index (NINO3.4 / AMO VO / NAO)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.0), gridspec_kw={"width_ratios": [1.05, 1.35]})
    fig.suptitle("Mode B: From-Scratch NegEntropy Combinatorial Beam Search (Zero Winding Opt) — Astronomical vs Placebo Null",
                 fontsize=13, fontweight="bold")

    tracks = [
        ("Track 1: Indo-Pacific TnoNa-ZeroCos (0 -> 8 cos)", t1_astro, t1_plac, tn_model, t1_win, t_m_eph, m_ep, m_tr_eph, ip_ds_eph, "NINO3.4"),
        ("Track 2: Pure Tropical Meeus CEQ (0 -> 6 cos)",    t2_astro, t2_plac, ceq_model, t2_win, t_m_ceq, m_all_ceq, m_tr_ceq, ip_ds_ceq, "NINO3.4"),
        ("Track 3: Atlantic + High-Lat AMO-ZeroCos (0 -> 6 cos)", t3_astro, t3_plac, amo_model, t3_win, t_m_eph, m_ep, m_tr_eph, atl_ds_eph, "AMO VO"),
    ]

    for row, (title, a_log, p_log, m_obj, win, t_g, m_e, m_t, ds, head_idx) in enumerate(tracks):
        ax = axes[row, 0]
        da = [x["depth"] for x in a_log]
        dp = [x["depth"] for x in p_log]
        ax.plot(da, [x["cv3"] for x in a_log], "o-", color="#1f77b4", lw=1.8, ms=5, label="Astro Beam Train CV3 (1882-2000)")
        ax.plot(dp, [x["cv3"] for x in p_log], "o:", color="#7f7f7f", lw=1.3, ms=4, label="Placebo Beam Train CV3 (1882-2000)")
        ax.plot(da, [x["mean_ho"] for x in a_log], "s--", color="#d62728", lw=1.6, ms=5, label="Astro Beam Mean Blind HO (2000-2024)")
        ax.plot(dp, [x["mean_ho"] for x in p_log], "s:", color="#c49c94", lw=1.2, ms=4, label="Placebo Beam Mean Blind HO (2000-2024)")
        ax.axhline(0.0, color="black", lw=0.6)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Joint r")
        if row == 2:
            ax.set_xlabel("Discovered Tidal Factors (Depth, from 0 cosines)")
        if row == 0:
            ax.legend(loc="lower right", fontsize=7.6, frameon=False)
        ax.grid(True, alpha=0.3)

        # Right panel: Headline index time-series using best depth's forcing (strictly 1882-2000 OLS!)
        ax2 = axes[row, 1]
        best_entry = max(a_log[1:], key=lambda x: x["cv3"])
        win_terms = [(tr[0], tr[1], tr[2]) for tr in best_entry["terms"]]
        U_full = m_obj.eval_terms(win_terms)
        U = U_full[m_e] if len(U_full) != len(t_g) else U_full
        y, m_ho, m_fut, npk, _ = ds[head_idx]
        m_h1 = (t_g >= 1882.0) & (t_g < 1941.0)
        m_h2 = (t_g >= 1941.0) & (t_g < 2000.0)
        _, _, _, kl = cohneg_fft(U, y, m_t, m_h1, m_h2, n_peaks=npk)
        tr_r, ho_r, pred, _ = polish_windings_ols(U, y, kl, m_t, m_ho)
        m_pl = (t_g >= 1882.0) & (t_g <= 2024.5)
        ax2.axvspan(2000.0, 2024.5, color="#fff2e2", zorder=0)
        ax2.plot(t_g[m_pl], y[m_pl], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{head_idx} data")
        ax2.plot(t_g[m_pl], pred[m_pl], color="#1f6fd6", lw=1.05,
                 label=f"Blind Mode B ({best_entry['depth']} cos): TR={tr_r:+.3f}, BLIND HO={ho_r:+.3f}")
        ax2.set_xlim(1882.0, 2024.5)
        ax2.set_title(f"{head_idx} — Discovered: {', '.join(best_entry['names'][:4])}" + ("..." if len(best_entry['names']) > 4 else ""),
                      fontsize=9.2, fontweight="bold")
        if row == 2:
            ax2.set_xlabel("Year (shaded: blind holdout 2000-2024)")
        ax2.legend(loc="upper left", fontsize=8.2, frameon=False)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = HERE / "mode_b_beam_discovery.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
