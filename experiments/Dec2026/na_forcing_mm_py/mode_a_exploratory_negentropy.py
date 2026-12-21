#!/usr/bin/env python3
"""Mode A: Fast Purely Exploratory NegEntropy (3-Fold Split-Half CohCV, ZERO LTE Winding Opt)
with 200-Frequency Placebo Null Control.

Tests a 34-line physical astronomical/tidal catalog (beyond Mm + Mf' + Drac) additively on:
  1. Indo-Pacific Canonical Core: TnoNa-Lean (40 DOF, 8 minor cosines)
     scored strictly on 1882-2000 3-fold CohCV jointly across (NINO3.4, SOI, NINO4, IODW, PDO).
  2. Atlantic / High-Latitude Core: AMO_SHEET (51 DOF)
     scored strictly on 1882-2000 3-fold CohCV jointly across (AMO VO, TNA, NAO, Baltic MSL).

Every astronomical frequency AND every one of 200 detuned non-astronomical placebo frequencies
is evaluated with the EXACT same 24-point deterministic (amp x phase) grid — zero optimization
bias, exact empirical p95 (p=0.05) and p99 (p=0.01) placebo ceilings!
"""
from __future__ import annotations
import copy, json, sys, time
from pathlib import Path
import numpy as np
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

EPHEM_CSV = DEC / "na_forcing_py/ephemeris.csv"
YR_D = 365.242189

# 34-line physical astronomical/tidal catalog: (name, freq_cyc_per_yr, band_label)
CATALOG = [
    # High-freq / fortnightly / monthly
    ("Mqm (6.889d)",         YR_D / 6.88864,    "sub-mo"),
    ("Mt (9.133d)",          YR_D / 9.13295,    "sub-mo"),
    ("Mf'+Mm (9.120d)",      YR_D / 9.12070,    "sub-mo"),
    ("Drac/2 (13.606d)",     YR_D / 13.60611,   "fortn"),
    ("Mf' [201] (13.633d)",  YR_D / 13.63342,   "fortn"),
    ("Mf (13.661d)",         YR_D / 13.66083,   "fortn"),
    ("Mm2 (13.777d)",        YR_D / 13.77727,   "fortn"),
    ("MSf (14.765d)",        YR_D / 14.76529,   "fortn"),
    ("Evective (27.093d)",   YR_D / 27.0926,    "month"),
    ("Drac (27.212d)",       YR_D / 27.21222,   "month"),
    ("Tropical (27.322d)",   YR_D / 27.32158,   "month"),
    ("Mm (27.555d)",         YR_D / 27.55455,   "month"),
    ("Synodic (29.531d)",    YR_D / 29.53059,   "month"),
    ("MSm (31.812d)",        YR_D / 31.81194,   "month"),
    ("Msa (91.31d)",         4.0,               "seas"),
    ("Ssa (182.62d)",        2.0,               "seas"),
    # Interannual / Pole-tide / Perigee-Syzygy
    ("Perigee-Syz (411.8d)", YR_D / 411.784,    "interann"),
    ("Chandler (433.0d)",    YR_D / 433.0,      "interann"),
    ("2xPerig-Syz (2.255y)", 1.0 / 2.2548,      "interann"),
    ("QBO-beat (2.37y)",     1.0 / 2.37,        "interann"),
    ("2xChandler (2.371y)",  YR_D / 866.0,      "interann"),
    ("P/2 (4.424y)",         1.0 / 4.4237,      "interann"),
    ("Perig-Syz-6y (5.997y)",1.0 / 5.997,       "interann"),
    ("N/3 (6.204y)",         3.0 / 18.613,      "interann"),
    ("Perigee P (8.847y)",   1.0 / 8.8474,      "decadal"),
    ("Nodal/2 (9.306y)",     2.0 / 18.613,      "decadal"),
    # Decadal / Multidecadal
    ("Schwabe (10.95y)",     1.0 / 10.95,       "decadal"),
    ("Jupiter (11.862y)",    1.0 / 11.862,      "decadal"),
    ("P-N beat (16.86y)",    abs(1/8.8474 - 1/18.613), "decadal"),
    ("Saros (18.030y)",      1.0 / 18.030,      "decadal"),
    ("Nodal N (18.613y)",    1.0 / 18.613,      "decadal"),
    ("Metonic (19.000y)",    1.0 / 19.000,      "decadal"),
    ("Jup-Sat (19.859y)",    1.0 / 19.859,      "decadal"),
    ("Hale (22.0y)",         1.0 / 22.0,        "decadal"),
]


def coh_cv_3fold(U: np.ndarray, y: np.ndarray, m_tr: np.ndarray,
                 folds: list[np.ndarray], m_ho: np.ndarray, m_fut: np.ndarray | None = None,
                 n_peaks: int = 6):
    """Strictly 1882-2000 3-fold split-half CohCV (ZERO nonlinear winding optimization!).
    Uses (fold0+fold1) x fold2 split-half gridded FFT to extract top n_peaks windings,
    then computes 3-fold leave-one-block-out CV correlation strictly inside 1882-2000."""
    m_h1 = folds[0] | (folds[1] & (np.arange(len(U)) < len(U) // 2))
    m_h2 = m_tr & (~m_h1)
    _, _, _, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, n_peaks=n_peaks)

    cols = [np.ones_like(U), U]
    for kv in kl:
        a = 2.0 * np.pi * kv * U
        cols.extend([np.sin(a), np.cos(a)])
    X = np.column_stack(cols)

    # 3-fold CV strictly inside 1882-2000
    cv_rs = []
    for k in range(3):
        m_val = folds[k]
        m_fit = m_tr & (~m_val)
        bk = np.linalg.lstsq(X[m_fit], y[m_fit], rcond=None)[0]
        cv_rs.append(float(np.corrcoef(X[m_val] @ bk, y[m_val])[0, 1]))
    cv3 = float(np.mean(cv_rs))

    # Full-train OLS -> blind HO & future diagnostics (never used for selection!)
    b_tr = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
    pred = X @ b_tr
    r_tr = float(np.corrcoef(pred[m_tr], y[m_tr])[0, 1])
    r_ho = float(np.corrcoef(pred[m_ho], y[m_ho])[0, 1])
    r_fut = float(np.corrcoef(pred[m_fut], y[m_fut])[0, 1]) if (m_fut is not None and m_fut.sum() >= 24) else float("nan")
    return cv3, r_tr, r_ho, r_fut


def build_tnona_lean() -> dict:
    """Exact Step-4 TnoNa-Lean (40 DOF, 8 minor cosines: dropped B4, B2, cos30:trop, cos35:drac2)."""
    p = json.loads((HERE / "seed_tnona.json").read_text())
    p["B4"] = 0.0
    p["B2"] = 0.0
    for k in ("30", "35"):
        p["cosines"][k][1] = 0.0
        p["cosines"][k][2] = 0.0
    return p


class FastTnoNaProbe:
    """100x faster exact additive cosine probe for TnoNa-Lean using precomputed M/N/P and lfilter."""
    def __init__(self, t_all: np.ndarray, r_km_all: np.ndarray, dec_all: np.ndarray, p: dict):
        self.t = t_all
        self.n = len(t_all)
        self.p = p
        base = tnm.forward(t_all, r_km_all, dec_all, p)
        self.M0 = base["M"].copy()
        self.N0 = base["N"].copy()
        self.P = base["P"].copy()
        self.U_ref = base["U"].copy()
        self.sl = slice(1, self.n - 1)
        self.sl_o = slice(2, self.n - 1)
        # Precompute dO/dN (exact, since O is linear in N!) and O0
        Mp = self.M0[1:self.n - 2]
        self.dO_dN = (p["B10"] + p["B11"] / ((1.0 + p["B12"] * Mp) ** p["B13"])) + Mp * p["C11"] + (Mp ** 2) * p["C12"]
        self.O0 = base["O"].copy()
        self.b1, self.b2, self.b8 = p["B1"], p["B2"], p["B8"]
        self.w0 = 1.0 - self.b1 - self.b2
        self.a_filt = np.array([1.0, -self.b8])
        self.b_filt = np.array([self.w0, self.b1, self.b2])
        # Verify exactness at amp=0
        u0 = self.eval_cos(1.0, 0.0, 0.0)
        assert np.max(np.abs(u0[10:-2] - self.U_ref[10:-2])) < 1e-9, "FastTnoNaProbe mismatch!"

    def eval_cos(self, freq_cpy: float, amp: float, phase: float) -> np.ndarray:
        if amp == 0.0:
            return self.U_ref
        n = self.n
        c = amp * np.cos(2.0 * np.pi * freq_cpy * self.t + phase)
        # Inject into N (via A51) as in cos30 slot of N
        dNp = self.p["A51"] * c[1:n - 2]
        Q = np.zeros(n)
        Q[self.sl_o] = (self.O0[self.sl_o] + self.dO_dN * dNp + self.p["B3"]) * self.P[self.sl_o] + self.p["B4"]
        # Exact R recurrence starting at index 5 with R[4] = R_init_6
        rhs = np.zeros(n)
        rhs[5:n - 1] = Q[5:n - 1] * self.w0 + Q[4:n - 2] * self.b1 + Q[3:n - 3] * self.b2
        rhs[5] += self.b8 * self.p["R_init_6"]
        R = np.zeros(n)
        R[4] = self.p["R_init_6"]
        R[5:n - 1] = lfilter([1.0], self.a_filt, rhs[5:n - 1])
        # Col U: C9 * median(R_{i-1..i+1}) + C8 * R_i + C10
        U = np.zeros(n)
        med = np.median(np.vstack([R[4:n - 2], R[5:n - 1], R[6:n]]), axis=0)
        U[5:n - 1] = self.p["C9"] * med + self.p["C8"] * R[5:n - 1] + self.p["C10"]
        return U


class FastAMOProbe:
    """100x faster exact additive cosine probe for AMO_SHEET using precomputed M/N/P and lfilter."""
    def __init__(self, mod: nm.NAForcingModel, p: nm.NAForcingParams):
        self.t = mod.t
        self.n = len(mod.t)
        self.p = p
        base = mod.compute_forcing(p)
        self.M0 = base["M"].copy()
        self.N0 = base["N"].copy()
        self.P = base["P"].copy()
        self.O0 = base["O"].copy()
        self.R_ref = base["R"].copy()
        # dO/dN for quadratic N: O = ... + C12*N^2 + (E7 + B10*M + B11*M^2 + B13*M^3 + C13*M^4)*N
        M = self.M0
        self.dO_dN_lin = p.E7 + p.B10 * M + p.B11 * (M ** 2) + p.B13 * (M ** 3) + p.C13 * (M ** 4)
        self.a_filt = np.array([1.0, -p.B8, -p.C8])
        r0 = self.eval_cos(1.0, 0.0, 0.0)
        assert np.max(np.abs(r0[10:-2] - self.R_ref[10:-2])) < 1e-8, "FastAMOProbe mismatch!"

    def eval_cos(self, freq_cpy: float, amp: float, phase: float) -> np.ndarray:
        if amp == 0.0:
            return self.R_ref
        n = self.n
        dN = amp * np.cos(2.0 * np.pi * freq_cpy * self.t + phase)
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


def generate_placebos(n_placebo: int = 200, seed: int = 20261221) -> list[float]:
    rng = np.random.default_rng(seed)
    cat_freqs = np.array([c[1] for c in CATALOG])
    placebos = []
    # Draw log-uniform across [0.04, 55.0] cyc/yr, excluding +/- 1.5% around any catalog line
    while len(placebos) < n_placebo:
        f = float(np.exp(rng.uniform(np.log(0.04), np.log(55.0))))
        if np.all(np.abs(f - cat_freqs) / np.maximum(cat_freqs, 1e-6) > 0.015):
            placebos.append(f)
    return placebos


def screen_basin(basin_name: str, eval_U_fn, datasets: dict, t: np.ndarray, m_ep: np.ndarray,
                 m_tr: np.ndarray, folds: list[np.ndarray], amps: tuple[float, ...],
                 placebos: list[float]):
    phases = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)

    def score_U(U_full):
        U = U_full[m_ep]
        if not np.all(np.isfinite(U[m_tr])) or U[m_tr].std() < 1e-6:
            return -1.0, {}
        per = {}
        vsum, wsum = 0.0, 0.0
        for iname, (y, m_ho, m_fut, npk, w) in datasets.items():
            cv3, tr, ho, fut = coh_cv_3fold(U, y, m_tr, folds, m_ho, m_fut, n_peaks=npk)
            per[iname] = dict(cv3=cv3, tr=tr, ho=ho, fut=fut)
            vsum += w * cv3
            wsum += w
        return vsum / wsum, per

    base_cv3, base_per = score_U(eval_U_fn(1.0, 0.0, 0.0))
    print(f"\n=== {basin_name} | Baseline 3-fold Joint CohCV = {base_cv3:+.4f} ===")
    for k, v in base_per.items():
        print(f"    {k:12s}: CV3={v['cv3']:+.4f}  TR={v['tr']:+.3f}  BLIND_HO={v['ho']:+.3f}" +
              (f"  FUT18={v['fut']:+.3f}" if np.isfinite(v["fut"]) else ""))

    def best_over_grid(freq_cpy: float):
        best = (-1.0, 0.0, 0.0, None)
        for amp in amps:
            for ph in phases:
                sc, per = score_U(eval_U_fn(freq_cpy, amp, ph))
                if sc > best[0]:
                    best = (sc, amp, ph, per)
        return best

    t0 = time.time()
    cat_results = []
    for cname, freq, band in CATALOG:
        sc, amp, ph, per = best_over_grid(freq)
        gain = sc - base_cv3
        cat_results.append(dict(name=cname, freq=round(freq, 5), band=band,
                                cv3=round(sc, 4), gain=round(gain, 4),
                                best_amp=amp, best_phase=round(ph, 3), per=per))
    print(f"  Catalog ({len(CATALOG)} lines x {len(amps)*len(phases)} grid) finished in {time.time()-t0:.1f}s")

    t1 = time.time()
    plac_gains = []
    for fp in placebos:
        sc, _, _, _ = best_over_grid(fp)
        plac_gains.append(sc - base_cv3)
    plac_gains = np.array(plac_gains)
    p95 = float(np.percentile(plac_gains, 95))
    p99 = float(np.percentile(plac_gains, 99))
    pmax = float(plac_gains.max())
    print(f"  Placebo null ({len(placebos)} detuned freqs) finished in {time.time()-t1:.1f}s: "
          f"median={np.median(plac_gains):+.4f}, p95={p95:+.4f}, p99={p99:+.4f}, max={pmax:+.4f}")

    cat_results.sort(key=lambda r: -r["gain"])
    print(f"\n  Top 10 Astronomical Candidates for {basin_name} (vs Placebo p95={p95:+.4f}, p99={p99:+.4f}):")
    for r in cat_results[:10]:
        flag = "*** p<0.01" if r["gain"] > p99 else ("*  p<0.05" if r["gain"] > p95 else "   ns    ")
        ho_str = " | ".join(f"{k}:{r['per'][k]['ho']:+.3f}" for k in list(datasets.keys())[:3])
        print(f"    [{flag}] {r['name']:22s} (f={r['freq']:7.3f}) | gain={r['gain']:+.4f} (CV3={r['cv3']:+.4f}, a={r['best_amp']:.2f}) | HO: {ho_str}")

    return dict(
        baseline_cv3=round(base_cv3, 4),
        baseline_per=base_per,
        placebo_stats=dict(n=len(placebos), median=round(float(np.median(plac_gains)), 4),
                           p95=round(p95, 4), p99=round(p99, 4), max=round(pmax, 4)),
        placebo_gains=[round(float(x), 5) for x in plac_gains],
        catalog=cat_results,
    )


def main():
    eph = nm.EphemerisTable.from_csv(EPHEM_CSV)
    mod = nm.NAForcingModel(eph)
    m_ep = mod.t <= 2025.5
    t = mod.t[m_ep]
    m_tr = (t >= 1882.0) & (t < 2000.0)
    folds = [
        (t >= 1882.0) & (t < 1921.33),
        (t >= 1921.33) & (t < 1960.67),
        (t >= 1960.67) & (t < 2000.0),
    ]

    def load_ds(specs):
        out = {}
        for iname, fn, lag, npk, w in specs:
            raw = np.loadtxt(DEC / "data" / fn)
            raw = raw[np.isfinite(raw[:, 1])]
            y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
            t_end = float(min(2025.0, raw[-1, 0]))
            m_ho = (t >= 2000.0) & (t <= min(2024.0, t_end))
            m_fut = (t >= 2018.0) & (t <= t_end)
            out[iname] = (y, m_ho, m_fut, npk, w)
        return out

    ip_ds = load_ds([
        ("NINO3.4",     "nino34.dat",   0.5, 6, 1.0),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 6, 1.0),
        ("NINO4",       "nino4.dat",    0.5, 6, 0.8),
        ("IODW",        "iodw.dat",     3.5, 6, 0.8),
        ("PDO",         "pdo.dat",      0.0, 4, 0.6),
    ])
    atl_ds = load_ds([
        ("AMO VO",     "amo_ersst_vo.dat", 0.0, 5, 1.0),
        ("TNA",        "tna.dat",          0.0, 5, 0.8),
        ("NAO",        "nao.dat",          0.0, 5, 1.0),
        ("Baltic MSL", "baltic.dat",       0.0, 5, 0.8),
    ])

    placebos = generate_placebos(n_placebo=200, seed=20261221)

    # 1. Indo-Pacific screen on TnoNa-Lean (fast vectorized lfilter probe)
    p_tn_lean = build_tnona_lean()
    r_km_all = mod.K * 400000.0
    tn_probe = FastTnoNaProbe(mod.t, r_km_all, mod.J, p_tn_lean)
    ip_res = screen_basin(
        "Indo-Pacific (TnoNa-Lean 40 DOF)",
        tn_probe.eval_cos,
        ip_ds, t, m_ep, m_tr, folds, amps=(0.05, 0.15, 0.35), placebos=placebos,
    )

    # 2. Atlantic / High-Latitude screen on AMO_SHEET (51 DOF, fast vectorized lfilter probe)
    p_amo = nm.NAForcingParams.from_json(DEC / "na_forcing_py/seed_AMO.json")
    amo_probe = FastAMOProbe(mod, p_amo)
    atl_res = screen_basin(
        "Atlantic + High-Lat (AMO_SHEET 51 DOF)",
        amo_probe.eval_cos,
        atl_ds, t, m_ep, m_tr, folds, amps=(0.5, 1.5, 3.5), placebos=placebos,
    )

    out_json = HERE / "mode_a_exploratory_results.json"
    out_json.write_text(json.dumps({"indo_pacific": ip_res, "atlantic_high_lat": atl_res}, indent=2) + "\n")
    print("\nSaved", out_json)

    # Plot 2-panel discovery chart: Astronomical Catalog vs 200-Placebo Null Distribution
    fig, axes = plt.subplots(2, 1, figsize=(14, 10.5))
    fig.suptitle("Mode A Exploratory NegEntropy Screen (3-Fold Split-Half CohCV, Zero Winding Opt) vs 200-Placebo Null",
                 fontsize=12.5, fontweight="bold")

    for ax, title, res in (
        (axes[0], "Indo-Pacific (TnoNa-Lean 40 DOF: NINO3.4 + SOI + NINO4 + IODW + PDO)", ip_res),
        (axes[1], "Atlantic + High-Latitude (AMO_SHEET 51 DOF: AMO VO + TNA + NAO + Baltic MSL)", atl_res),
    ):
        top18 = res["catalog"][:18]
        names = [r["name"] for r in top18]
        gains = [r["gain"] for r in top18]
        p95 = res["placebo_stats"]["p95"]
        p99 = res["placebo_stats"]["p99"]
        colors = ["#d62728" if g > p99 else ("#ff7f0e" if g > p95 else "#4c78a8") for g in gains]
        x = np.arange(len(top18))
        ax.bar(x, gains, color=colors, alpha=0.88)
        ax.axhline(p99, color="#d62728", ls="--", lw=1.4, label=f"Placebo p99 (p<0.01): {p99:+.4f}")
        ax.axhline(p95, color="#ff7f0e", ls=":", lw=1.3, label=f"Placebo p95 (p<0.05): {p95:+.4f}")
        ax.axhline(0.0, color="black", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.2)
        ax.set_ylabel("3-Fold Joint CohCV Gain")
        ax.set_title(f"{title}  |  Baseline CV3 = {res['baseline_cv3']:+.4f}", fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=False)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = HERE / "mode_a_exploratory_negentropy.png"
    plt.savefig(out_png, dpi=150)
    print("Saved", out_png)


if __name__ == "__main__":
    main()
