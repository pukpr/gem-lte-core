#!/usr/bin/env python3
"""Can the MEEUS_MAIN line clusters be reproduced by phase modulation (Jacobi-Anger / Bessel expansion) instead of
the 39-parameter polynomial + cosine formula?

Physics: a carrier whose argument carries a slow solar term,  sin(k (m(t) + a cos(2 pi t + p) + ...)),  expands as
sum_n J_n(k a) sin(k m(t) + n (2 pi t + p)) ... : sidebands of every lunar line at +-n cpy, with Bessel weights,
from ONE wavenumber and one amplitude instead of a separate coefficient per product term.  The solar lines are put
in the argument BEFORE the expansion; the pure annual harmonics (and DC) are then regressed out (the "filter").

Target: full MEEUS_MAIN, daily, 1962-2019 (decompose_meeus_main.py variant D).
Inputs: the linear distance / declination stencils M, N of the same formula (variant A's ingredients).
Models (each + the annual-harmonic filter, 1..6 cpy + DC, 13 regressors, not counted as physics DOF):
  LIN      y ~ M, N
  POLY     y ~ the formula's 10 monomials of M, N      (its polynomial, coefficients refit)
  PM0      y ~ M, N, sin(k u), cos(k u),  u = m + alpha n                              (no solar term in u)
  PMS      ... u = m + alpha n + a cos(2 pi t + p) + b cos(4 pi t + q)                (annual + semiannual)
  PMSN     ... PMS + c cos(2 pi t / 18.613 + r) in u                                  (+ nodal)
  PMS2     PMS with a second wavenumber k2 sharing u
  PMNP     ... u = m + alpha n + c cos(2 pi t / 18.613 + r) + d cos(2 pi t / 8.847 + s)  (nodal + apsidal, no solar)
  PMNP2    PMNP with a second wavenumber
m, n are M, N standardized.  Fit on every 2nd day; scored on all days.
    python3 jacobi_anger_test.py rd3.csv   -> jacobi_anger.json, jacobi_anger_spectra.png"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import decompose_meeus_main as dm

HERE = Path(__file__).resolve().parent
TXT, TXT2, GRID, BLUE, GRAY, LINE = "#191919", "#666666", "#e6e6e6", "#257de0", "#9a9a9a", "#b0b0b0"
w = (dm.t >= 1962.0) & (dm.t <= 2019.0)
t = dm.t[w]
y = dm.V["D  full MEEUS_MAIN"][w]
M, N = dm.M_lin[w], dm.N_lin[w]
z = lambda x: (x - x.mean()) / x.std()
m, n = z(M), z(N)
P2 = 2 * np.pi
ANN = np.column_stack([np.ones_like(t)] + [f(P2 * h * t) for h in range(1, 7) for f in (np.cos, np.sin)])
fit_idx = np.arange(0, len(t), 2)
NODE = 18.612958
APS = 8.847


def ols(X, yy, idx=fit_idx):
    beta, *_ = np.linalg.lstsq(X[idx], yy[idx], rcond=None)
    return X @ beta


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def u_of(p, kind):
    u = m + p[0] * n
    if kind in ("PMS", "PMSN", "PMS2"):
        u = u + p[1] * np.cos(P2 * t + p[2]) + p[3] * np.cos(2 * P2 * t + p[4])
    if kind == "PMSN":
        u = u + p[5] * np.cos(P2 * t / NODE + p[6])
    if kind in ("PMNP", "PMNP2"):                                  # nodal + apsidal, no solar term
        u = u + p[1] * np.cos(P2 * t / NODE + p[2]) + p[3] * np.cos(P2 * t / APS + p[4])
    return u


NP = {"PM0": 1, "PMS": 5, "PMSN": 7, "PMS2": 5, "PMNP": 5, "PMNP2": 5}           # parameters inside u


def design(p, kind):
    u = u_of(p, kind)
    k = p[NP[kind]]
    cols = [M, N, np.sin(k * u), np.cos(k * u)]
    if kind in ("PMS2", "PMNP2"):
        k2 = p[NP[kind] + 1]
        cols += [np.sin(k2 * u), np.cos(k2 * u)]
    return np.column_stack(cols + [ANN])


def resid(p, kind):
    X = design(p, kind)
    return (ols(X, y) - y)[fit_idx]


def fit_pm(kind, seeds=40, rng=np.random.default_rng(1)):
    best = None
    nk = 2 if kind in ("PMS2", "PMNP2") else 1
    for _ in range(seeds):
        p0 = list(rng.normal(0, 0.5, NP[kind]))
        for j in range(2, NP[kind], 2):
            p0[j] = rng.uniform(-np.pi, np.pi)
        p0 += list(rng.uniform(0.2, 3.0, nk))
        try:
            s = least_squares(resid, p0, args=(kind,), max_nfev=400)
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    X = design(best.x, kind)
    return best.x, ols(X, y), X.shape[1] - ANN.shape[1] + len(best.x)


res, fits = {}, {}
lin = ols(np.column_stack([M, N, ANN]), y)
fits["LIN"] = (lin, 2)
mono = [M, N, M * M, M ** 3, M ** 4, M * M * N, M ** 3 * N, M ** 4 * N, M * N, N * N]
fits["POLY"] = (ols(np.column_stack(mono + [ANN]), y), len(mono))
for kind in ("PM0", "PMS", "PMSN", "PMS2", "PMNP", "PMNP2"):
    p, yh, dof = fit_pm(kind)
    fits[kind] = (yh, dof)
    res.setdefault("params", {})[kind] = [float(v) for v in p]
    print(kind, "params", np.round(p, 3), flush=True)

annf = ols(ANN, y)                                                # the filter alone
yv = y - annf
s_ = 1 / 27.321582252


def clusters(x):
    xx = (x - x.mean()) * np.hanning(len(x))
    nn = 1 << int(np.ceil(np.log2(len(x) * 8)))
    A = np.abs(np.fft.rfft(xx, nn)); f = np.fft.rfftfreq(nn, 1.0)
    jf = np.argmin(np.abs(f - 2 * s_)); A = A / A[jf - 20: jf + 20].max()
    out = {}
    for nm, f0 in (("Mf", 2 * s_), ("Mm", s_ - 1 / (8.847 * 365.242189))):
        mm = np.abs(f - f0) < 0.006
        a = A[mm]
        out[nm] = int(((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] > 0.01)).sum())
    return out, f, A


cl_target, fT, AT = clusters(y)
res["target_clusters"] = cl_target
res["models"] = {}
print(f"target MEEUS_MAIN: clusters {cl_target}")
print(f"{'model':6s} {'DOF':>4s} {'r':>7s} {'r (beyond annual filter)':>26s}  clusters")
for k, (yh, dof) in fits.items():
    c, _, _ = clusters(yh)
    rr, rv = r(yh, y), r(yh - annf, yv)
    res["models"][k] = {"dof": dof, "r": round(rr, 4), "r_beyond_filter": round(rv, 4), "clusters": c}
    print(f"{k:6s} {dof:4d} {rr:7.4f} {rv:26.4f}  {c}")
res["note"] = ("MEEUS_MAIN itself has 39 parameters (21 in M, N and the polynomial, 18 in its cosines); DOF here "
               "count physics parameters, the 13 annual-filter regressors are excluded for every model.")
json.dump(res, open(HERE / "jacobi_anger.json", "w"), indent=1)

# ---- figure: Mf / Mm neighbourhoods, target vs LIN, POLY, best PM
show = ["POLY", "PMS", "PMNP"]
fig, axs = plt.subplots(len(show), 2, figsize=(14, 9), sharex="col", sharey=True)
for i, k in enumerate(show):
    _, f, A = clusters(fits[k][0])
    for j, f0 in enumerate((2 * s_, s_)):
        ax = axs[i, j]
        mm = np.abs(fT - f0) < 0.006
        ax.semilogy((fT[mm] - f0) * 365.25, AT[mm], color=GRAY, lw=0.8, label="MEEUS_MAIN (target)")
        ax.semilogy((f[mm] - f0) * 365.25, A[mm], color=BLUE, lw=0.9, label=k)
        ax.set_ylim(1e-3, 2)
        ax.set_title(f"{k}  ({fits[k][1]} DOF, r = {res['models'][k]['r']:.3f})  around {'Mf' if j == 0 else 'tropical month'}",
                     loc="left", fontsize=10, color=TXT)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=8); ax.grid(axis="y", color=GRID, lw=0.6)
        if i == 0 and j == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper left")
for ax in axs[-1]:
    ax.set_xlabel("frequency offset (cycles/year)", fontsize=9, color=TXT2)
fig.suptitle("Phase modulation inside one sinusoid (PMS: annual+semiannual in the argument; PMNP: nodal+apsidal) vs the refit polynomial, "
             "daily 1962–2019", x=0.01, ha="left", fontsize=12, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(HERE / "jacobi_anger_spectra.png", dpi=140)
