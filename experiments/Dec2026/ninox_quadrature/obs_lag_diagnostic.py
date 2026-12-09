#!/usr/bin/env python3
"""
Empirical IR / Lag / Quadrature Diagnostic of NINO3.4 vs
NINO4, NINO3, NINO1+2, EMI, Darwin, Tahiti, and Tahiti-Darwin (SOI dipole).
"""
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
IP9 = EXP / "Dec2026/indopac9_meeus_main/IP9_NM1_H7_REF"

FILES = {
    "NINO3.4": IP9 / "nino34_1882.dat",
    "NINO4":   IP9 / "nino4_1882.dat",
    "NINO3":   IP9 / "nino3_1882.dat",
    "NINO1+2": IP9 / "nino12_1882.dat",
    "EMI":     EXP / "Dec2026/data/emi.dat",
    "Darwin":  IP9 / "darwin.dat",
    "Tahiti":  IP9 / "tahiti.dat",
    "SOI":     EXP / "Dec2026/data/soi.dat",
}


def load_monthly(p):
    a = np.loadtxt(p)
    # key by integer month index = round(t * 12)
    t, y = a[:, 0], a[:, 1]
    idx = np.round(t * 12).astype(int)
    return dict(zip(idx, y)), float(t.min()), float(t.max()), len(t)


def hp(x, k=60):
    sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]
    return x - sm


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def skew(x):
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 3))


def main():
    data = {}
    print("=== DATA SPANS ===")
    for k, p in FILES.items():
        d, t0, t1, n = load_monthly(p)
        data[k] = d
        print(f"  {k:<10s}: {t0:.2f} .. {t1:.2f}  (n={n})")

    # Build Tahiti - Darwin standardized dipole
    common_td = sorted(set(data["Tahiti"]) & set(data["Darwin"]))
    t_vals = np.array([data["Tahiti"][i] for i in common_td])
    d_vals = np.array([data["Darwin"][i] for i in common_td])
    td_z = (t_vals - t_vals.mean()) / t_vals.std() - (d_vals - d_vals.mean()) / d_vals.std()
    data["Tah-Dar"] = dict(zip(common_td, td_z))

    # Common grid 1882.0 .. 2022.92
    i0 = round(1882.0 * 12)
    i1 = round(2022.95 * 12)
    grid = [i for i in range(i0, i1 + 1) if all(i in data[k] for k in ["NINO3.4", "NINO4", "NINO3", "NINO1+2", "EMI", "Darwin", "Tahiti"])]
    t = np.array(grid) / 12.0
    mos = np.array([i % 12 for i in grid])
    print(f"\nCommon 1882-2022 grid: {t[0]:.3f} .. {t[-1]:.3f} (n={len(grid)})")

    series = {k: np.array([data[k][i] for i in grid]) for k in ["NINO3.4", "NINO4", "NINO3", "NINO1+2", "EMI", "Darwin", "Tahiti", "Tah-Dar", "SOI"] if all(i in data[k] for i in grid)}
    hp_ser = {k: hp(v) for k, v in series.items()}

    n34 = hp_ser["NINO3.4"]
    lags = list(range(-12, 13))

    print("\n=== HIGH-PASS (<5 YR) LAGGED CORRELATION r(NINO3.4(t), X(t + lag_mo)) ===")
    print("  (+lag = X LAGS NINO3.4;  -lag = X LEADS NINO3.4)")
    header = f"{'Index':<10s} | {'lag=-9':>6s} {'lag=-6':>6s} {'lag=-3':>6s} {'lag=-1':>6s} {'lag=0':>6s} {'lag=+1':>6s} {'lag=+3':>6s} {'lag=+6':>6s} {'lag=+9':>6s} | {'Peak(lag)':>13s} | {'Skew':>6s} | {'SeasR':>5s}"
    print(header)
    print("-" * len(header))

    for k, y in hp_ser.items():
        rs = {}
        for L in lags:
            if L >= 0:
                rs[L] = corr(n34[:len(n34) - L] if L > 0 else n34, y[L:])
            else:
                rs[L] = corr(n34[-L:], y[:len(y) + L])
        best_L = max(lags, key=lambda L: abs(rs[L]))
        # Seasonal std ratio
        mstds = [np.std(y[mos == m]) for m in range(12)]
        sratio = max(mstds) / min(mstds)
        print(
            f"{k:<10s} | {rs[-9]:+6.3f} {rs[-6]:+6.3f} {rs[-3]:+6.3f} {rs[-1]:+6.3f} {rs[0]:+6.3f} "
            f"{rs[1]:+6.3f} {rs[3]:+6.3f} {rs[6]:+6.3f} {rs[9]:+6.3f} | "
            f"{rs[best_L]:+6.3f} ({best_L:+2d}m) | {skew(y):+6.3f} | {sratio:5.2f}"
        )

    print("\n=== RESIDUAL QUADRATURE: r(NINO3.4(t), [X - beta*NINO3.4](t + lag_mo)) ===")
    print("  (After removing instantaneous lag-0 NINO3.4 projection, does X carry a 90-deg quadrature/derivative signal?)")
    header2 = f"{'Index':<10s} | {'beta0':>6s} | {'lag=-6':>6s} {'lag=-3':>6s} {'lag=-2':>6s} {'lag=+2':>6s} {'lag=+3':>6s} {'lag=+6':>6s} | {'PeakQuad(lag)':>14s}"
    print(header2)
    print("-" * len(header2))
    for k, y in hp_ser.items():
        if k == "NINO3.4":
            continue
        beta0 = np.dot(y, n34) / np.dot(n34, n34)
        res = y - beta0 * n34
        rs = {}
        for L in lags:
            if L >= 0:
                rs[L] = corr(n34[:len(n34) - L] if L > 0 else n34, res[L:])
            else:
                rs[L] = corr(n34[-L:], res[:len(res) + L])
        best_L = max(lags, key=lambda L: abs(rs[L]))
        print(
            f"{k:<10s} | {beta0:+6.3f} | {rs[-6]:+6.3f} {rs[-3]:+6.3f} {rs[-2]:+6.3f} "
            f"{rs[2]:+6.3f} {rs[3]:+6.3f} {rs[6]:+6.3f} | {rs[best_L]:+6.3f} ({best_L:+2d}m)"
        )

    print("\n=== SEASONAL LAG-0 HP CORRELATION WITH NINO3.4 (DJF / MAM / JJA / SON) ===")
    for k, y in hp_ser.items():
        if k == "NINO3.4":
            continue
        seas = {}
        for sn, mset in [("DJF", (11, 0, 1)), ("MAM", (2, 3, 4)), ("JJA", (5, 6, 7)), ("SON", (8, 9, 10))]:
            sm = np.isin(mos, mset)
            seas[sn] = corr(n34[sm], y[sm])
        print(f"  {k:<10s}: DJF={seas['DJF']:+.3f}  MAM={seas['MAM']:+.3f}  JJA={seas['JJA']:+.3f}  SON={seas['SON']:+.3f}")


if __name__ == "__main__":
    main()
