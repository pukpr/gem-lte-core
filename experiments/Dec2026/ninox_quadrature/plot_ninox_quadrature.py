#!/usr/bin/env python3
"""NINO3.4 vs NINO4/NINO3/NINO1+2 (+EMI, Tahiti/Darwin): lag-correlation + IR_LAG/shift co-fit summary."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
OUT = EXP / "ninox_quadrature"
IP9 = EXP / "indopac9_meeus_main/IP9_NM1_H7_REF"
FILES = {"NINO4": IP9 / "nino4_1882.dat", "NINO3": IP9 / "nino3_1882.dat", "NINO1+2": IP9 / "nino12_1882.dat",
         "EMI": EXP / "data/emi.dat", "Tahiti-Darwin": None}
COL = {"NINO4": "#0891b2", "NINO3": "#059669", "NINO1+2": "#d97706", "EMI": "#7c3aed", "Tahiti-Darwin": "#dc2626"}


def load(p):
    a = np.loadtxt(p)
    return dict(zip(np.round(a[:, 0] * 12).astype(int), a[:, 1]))


def hp(x, k=60):
    return x - np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    n34 = load(IP9 / "nino34_1882.dat")
    d = {k: load(p) for k, p in FILES.items() if p}
    tah, dar = load(IP9 / "tahiti.dat"), load(IP9 / "darwin.dat")
    ci = sorted(set(tah) & set(dar))
    tv = np.array([tah[i] for i in ci]); dv = np.array([dar[i] for i in ci])
    d["Tahiti-Darwin"] = dict(zip(ci, (tv - tv.mean()) / tv.std() - (dv - dv.mean()) / dv.std()))
    grid = [i for i in range(round(1882 * 12), round(2018.8 * 12) + 1) if i in n34 and all(i in v for v in d.values())]
    y0 = hp(np.array([n34[i] for i in grid]))
    lags = list(range(-12, 13))

    runs = {r["tag"]: r for r in json.loads((OUT / "ninox_quadrature_results.json").read_text())["runs"]}
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#334155"})
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})

    # A: lagged HP correlation
    a = ax[0]
    for k in d:
        y = hp(np.array([d[k][i] for i in grid]))
        rs = [corr(y0[:len(y0) - L], y[L:]) if L >= 0 else corr(y0[-L:], y[:len(y) + L]) for L in lags]
        a.plot(lags, rs, color=COL[k], lw=1.8, label=k)
    a.axhline(0, color="#94a3b8", lw=0.7); a.axvline(0, color="#64748b", ls="--", lw=0.9)
    a.set_xlabel("lag (mo): + = index lags NINO3.4"); a.set_ylabel("HP (<5 yr) r(NINO3.4(t), X(t+lag))")
    a.set_title("A. Observed lagged correlation (1882-2018)", loc="left", fontweight="bold")
    a.grid(True, ls=":", color="#cbd5e1"); a.legend(fontsize=8)

    # B: 4-leg HP HO by case
    b = ax[1]
    cases = ["NX4_LAG0_IR12", "NX4_LAG0_IR6", "NX4_LAG0_IR3", "NX4_SHIFT_W1_E1_IR6", "NX4_SHIFT_W2_E2_IR6"]
    legs = ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]
    w = 0.16
    cm = plt.cm.viridis(np.linspace(0.1, 0.9, len(cases)))
    for j, c in enumerate(cases):
        b.bar(np.arange(4) + (j - 2) * w, [runs[c]["legs"][l]["HP_HO"] for l in legs], w, color=cm[j],
              label=c.replace("NX4_", ""))
    b.set_xticks(range(4)); b.set_xticklabels(legs)
    b.set_ylabel("HP (<5 yr) holdout r, 2000-2022")
    b.set_title("B. 4-leg NINOx: IR_LAG / shift effect", loc="left", fontweight="bold")
    b.grid(True, axis="y", ls=":", color="#cbd5e1"); b.legend(fontsize=7.5, ncol=2)

    # C: 7-leg
    c = ax[2]
    cases7 = ["NX7_LAG0_IR12", "NX7_LAG0_IR6", "NX7_LAG0_IR3"]
    legs7 = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "EMI", "Darwin", "Tahiti"]
    w = 0.26
    for j, cs in enumerate(cases7):
        c.bar(np.arange(7) + (j - 1) * w, [runs[cs]["legs"][l]["HP_HO"] for l in legs7], w,
              color=["#1d4ed8", "#dc2626", "#64748b"][j], label=cs.replace("NX7_", ""))
    c.set_xticks(range(7)); c.set_xticklabels(legs7, rotation=25)
    c.set_ylabel("HP (<5 yr) holdout r, 2000-2022")
    c.set_title("C. 7-leg (+EMI, Darwin, Tahiti): IR_LAG effect", loc="left", fontweight="bold")
    c.grid(True, axis="y", ls=":", color="#cbd5e1"); c.legend(fontsize=8)

    fig.suptitle("NINO3.4 vs NINO4 / NINO3 / NINO1+2 / EMI / Tahiti-Darwin: lag, IR and quadrature diagnostic",
                 x=0.06, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "ninox_quadrature_diagnostic.png", dpi=140)
    print("saved")


if __name__ == "__main__":
    main()
