#!/usr/bin/env python3
"""Do the multiple lines around Mf / Mm in the MEEUS_MAIN forcing have the signature of phase modulation?

Phase modulation of a carrier by a slow cycle W with index beta gives lines at carrier + n W for every n, with
amplitudes |J_n(beta)|, equal for +n and -n; amplitude modulation gives n = +-1 only; a linear (equilibrium) tide
has only its own physical lines.  Over 600 years (1700-2300, daily, every 2nd day used) the grid
carrier + n N + j P  (N = 18.6-yr node, P = 8.85-yr perigee, n, j = -3..3) is fully resolved (closest pair
2N vs P: 0.0055 cpy; 2/T = 0.0033 cpy), so exact sinusoids at every grid point are fitted by least squares.

Series:  gravity  (a/r)^3 (3 sin^2 dec - 1)          physical zonal tide
         A        MEEUS_MAIN linear stencil only      (decompose_meeus_main variant A)
         C        + polynomial, no cosines            (variant C)
         D        full MEEUS_MAIN                     (variant D)
         PMNP     sin(k (m + alpha n + c cos(N t + r) + d cos(P t + s))) + linear, refit on 1700-2300
                  (jacobi_anger_test.py model: nodal + apsidal phase modulation, 10 parameters)
Amplitudes are normalized to each series' own Mf line.
    ./meeus_rd3 1700 2300 > rd3_long.csv ; python3 phase_mod_lines.py rd3_long.csv
    -> phase_mod_lines.json, phase_mod_lines.png"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import jv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import decompose_meeus_main as dm                         # reads the rd3 csv given on the command line

HERE = Path(__file__).resolve().parent
TXT, TXT2 = "#191919", "#666666"
YR = 365.242189
TROP, ANOM, DRAC = 27.321582252, 27.554549886, 27.212220815
s_ = 1 / TROP
fP = s_ - 1 / ANOM                                          # perigee rate (cycles/day), 8.85 yr
fN = 1 / DRAC - s_                                          # node rate, 18.6 yr
CAR = {"Mf": 2 * s_, "Mm": s_ - fP}
R = range(-3, 4)

idx = np.arange(0, len(dm.t), 2)
td = (dm.t[idx] - dm.t[0]) * 365.25                         # days
ty = dm.t[idx]
grav = ((385000.0 / (dm.K0 * 400000.0)) ** 3 * (3 * np.sin(dm.D0) ** 2 - 1))[idx]
S = {"gravity": grav, "A linear stencil": dm.V["A  linear distance/declination stencil only (E6·M + E7·N)"][idx],
     "C + polynomial": dm.V["C  full polynomial (M²…M⁴, M·N, N²), no cosine terms"][idx],
     "D full MEEUS_MAIN": dm.V["D  full MEEUS_MAIN"][idx]}

# ---- PMNP refit on the long span (start from the 1962-2019 solution)
z = lambda x: (x - x.mean()) / x.std()
Ml, Nl = dm.M_lin[idx], dm.N_lin[idx]
m, n = z(Ml), z(Nl)
P2 = 2 * np.pi
ANN = np.column_stack([np.ones_like(ty)] + [f(P2 * h * ty) for h in range(1, 7) for f in (np.cos, np.sin)])
p0 = json.loads((HERE / "jacobi_anger.json").read_text())["params"]["PMNP"]


def pm_design(p):
    u = m + p[0] * n + p[1] * np.cos(P2 * ty / 18.612958 + p[2]) + p[3] * np.cos(P2 * ty / 8.847 + p[4])
    return np.column_stack([Ml, Nl, np.sin(p[5] * u), np.cos(p[5] * u), ANN])


y = S["D full MEEUS_MAIN"]
sub = np.arange(0, len(ty), 3)


def pm_res(p):
    X = pm_design(p)
    b, *_ = np.linalg.lstsq(X[sub], y[sub], rcond=None)
    return X[sub] @ b - y[sub]


sol = least_squares(pm_res, p0, max_nfev=300)
X = pm_design(sol.x)
b, *_ = np.linalg.lstsq(X, y, rcond=None)
S["PMNP phase-mod model"] = X @ b
r_pm = float(np.corrcoef(S["PMNP phase-mod model"], y)[0, 1])
print("PMNP long-span params", np.round(sol.x, 3), " r with D =", round(r_pm, 4), flush=True)

# ---- harmonic regression on the grid
freqs = [(c, nn, jj, f0 + nn * fN + jj * fP) for c, f0 in CAR.items() for nn in R for jj in R]
G = np.column_stack([np.ones_like(td)] + [g(P2 * f * td) for *_, f in freqs for g in (np.cos, np.sin)])


def amps(x):
    beta, *_ = np.linalg.lstsq(G, x - x.mean(), rcond=None)
    c = beta[1::2] - 1j * beta[2::2]
    out = {(cc, nn, jj): c[i] for i, (cc, nn, jj, _) in enumerate(freqs)}
    ref = abs(out[("Mf", 0, 0)])
    return {k: v / ref for k, v in out.items()}


AMP = {k: amps(v) for k, v in S.items()}

# ---- Bessel test on the generated part (D - A, each normalized to its own Mf): nodal axis j = 0, apsidal n = 0
gen = {k: AMP["D full MEEUS_MAIN"][k] - AMP["A linear stencil"][k] for k in AMP["A linear stencil"]}
res = {"pmnp_long_params": [float(v) for v in sol.x], "pmnp_r_with_D": r_pm, "tables": {}, "bessel": {}}
for car in CAR:
    for axis, key in (("node N", lambda q: (car, q, 0)), ("perigee P", lambda q: (car, 0, q))):
        row = {nm: [round(abs(AMP[nm][key(q)]), 4) for q in R] for nm in AMP}
        row["generated D - A"] = [round(abs(gen[key(q)]), 4) for q in R]
        res["tables"][f"{car} along {axis}"] = row
        g = np.array([abs(gen[key(q)]) for q in R])
        # fit |gen_n| = C |J_n(beta)| for n = +-1..3 (the carrier n = 0 is not generated-only)
        nn = np.array([q for q in R if q != 0])
        gg = np.array([g[q + 3] for q in R if q != 0])
        best = None
        for beta in np.linspace(0.05, 3.0, 296):
            Jb = np.abs(jv(np.abs(nn), beta))
            C = (Jb @ gg) / (Jb @ Jb)
            e = float(np.sum((gg - C * Jb) ** 2))
            if best is None or e < best[0]:
                best = (e, beta, C)
        pred = best[2] * np.abs(jv(np.abs(nn), best[1]))
        sym = [round(float(g[3 + q] / g[3 - q]), 2) if g[3 - q] > 1e-9 else None for q in (1, 2, 3)]
        res["bessel"][f"{car} along {axis}"] = {
            "beta": round(float(best[1]), 3), "C": round(float(best[2]), 4),
            "observed n=-3..3 (no 0)": [round(float(v), 4) for v in gg], "bessel fit": [round(float(v), 4) for v in pred],
            "R2": round(1 - best[0] / float(np.sum((gg - gg.mean()) ** 2)), 3), "+n/-n ratio n=1,2,3": sym}
json.dump(res, open(HERE / "phase_mod_lines.json", "w"), indent=1)
for k, v in res["tables"].items():
    print("\n" + k + "   (n or j = -3 .. 3)")
    for nm, a in v.items():
        print(f"  {nm:22s} " + " ".join(f"{x:7.4f}" for x in a))
print()
for k, v in res["bessel"].items():
    print(k, v)

# ---- figure: |amplitude| on the (n, j) grid around Mf and Mm, log scale
names = ["gravity", "A linear stencil", "D full MEEUS_MAIN", "PMNP phase-mod model"]
fig, axs = plt.subplots(2, 4, figsize=(16, 8.4))
for i, car in enumerate(CAR):
    for j, nm in enumerate(names):
        ax = axs[i, j]
        M_ = np.array([[abs(AMP[nm][(car, nn, jj)]) for nn in R] for jj in R])
        im = ax.imshow(np.log10(np.maximum(M_, 1e-4)), origin="lower", cmap="Blues", vmin=-4, vmax=0,
                       extent=(-3.5, 3.5, -3.5, 3.5))
        for jj in R:
            for nn in R:
                v = M_[jj + 3, nn + 3]
                if v >= 0.01:
                    ax.text(nn, jj, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.1 else TXT)
        ax.set_title(f"{nm}\naround {car}", loc="left", fontsize=9, color=TXT)
        ax.set_xticks(list(R)); ax.set_yticks(list(R))
        ax.tick_params(labelsize=7, colors=TXT2)
        if i == 1:
            ax.set_xlabel("n  (× node, 18.6 yr)", fontsize=8, color=TXT2)
        if j == 0:
            ax.set_ylabel("j  (× perigee, 8.85 yr)", fontsize=8, color=TXT2)
cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
cb.set_label("log10 |amplitude| relative to Mf", fontsize=8, color=TXT2)
fig.suptitle("Lines at carrier + n·N + j·P, 1700–2300 (fully resolved): physical tide vs MEEUS_MAIN vs a phase-modulation model",
             x=0.01, ha="left", fontsize=12, color=TXT)
fig.savefig(HERE / "phase_mod_lines.png", dpi=140, bbox_inches="tight")
