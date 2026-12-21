#!/usr/bin/env python3
"""Bit-exact Python port of experiments/Dec2026/na_forcing_mm.xlsm::main
(the Mm-dominant Harmonics Generator of the Ocean, GeoEnergy Math 2021-12-15).

Reproduces Excel columns K..U to machine precision (<1e-12), including:
  - Lunar range K = R/400000 with multiplicative nodal modulation (row 29)
  - Declination theta L + 7 lunar cosines in N (rows 28, 30, 31, 32, 34, 35)
  - Rational gravitational potential O = poly(M_{t-1}, N_{t-1}) + (C1 + E7*N)/(C2 + E6*M)^C3 - C1/C2^C3
  - Dual annual + semi-annual impulse P
  - 1st-order integrator R with 3-tap input FIR (B1, B2)
  - 3-point median filter U = C9 * MEDIAN(R_{t-1}, R_t, R_{t+1}) + C10
  - 7 harmonic windings (1..6 * k1 + 15.11 * k1) + spike-shaping harmonic (row 46)
  - 9-month triangular smoother T
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
DEFAULT_XLSM = DEC / "na_forcing_mm.xlsm"
DEFAULT_EPHEM = DEC / "na_forcing_py/ephemeris.csv"
DEFAULT_SEED = HERE / "seed_mm_main.json"


def extract_seed_from_xlsm(xlsm_path: Path = DEFAULT_XLSM, out_json: Path = DEFAULT_SEED) -> dict:
    import openpyxl
    wb = openpyxl.load_workbook(xlsm_path, data_only=True, read_only=True)
    ws = wb["main"]
    cells = {}
    R_init_6 = None
    for r_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=55, max_col=21, values_only=True), 1):
        for c_idx in range(5):
            if row[c_idx] is not None:
                cells[(r_idx, c_idx + 1)] = row[c_idx]
        if r_idx == 6:
            R_init_6 = float(row[17])
    wb.close()

    def c(r, col, default=0.0):
        v = cells.get((r, col), default)
        return default if v is None else float(v)

    p = {
        "B1": c(1, 2), "C1": c(1, 3),
        "B2": c(2, 2), "C2": c(2, 3),
        "B3": c(3, 2), "C3": c(3, 3),
        "B4": c(4, 2), "E4": c(4, 5),
        "B5": c(5, 2), "C5": c(5, 3),
        "B6": c(6, 2), "C6": c(6, 3), "E6": c(6, 5),
        "B7": c(7, 2), "C7": c(7, 3), "E7": c(7, 5),
        "B8": c(8, 2),
        "B9": c(9, 2), "C9": c(9, 3), "E9": c(9, 5),
        "B10": c(10, 2), "C10": c(10, 3), "E10": c(10, 5),
        "B11": c(11, 2), "C11": c(11, 3),
        "B12": c(12, 2), "C12": c(12, 3), "E12": c(12, 5),
        "B13": c(13, 2), "B14": c(14, 2),
        "B15": c(15, 2), "B16": c(16, 2), "B17": c(17, 2),
        "B18": c(18, 2), "B19": c(19, 2), "B20": c(20, 2),
        "B21": c(21, 2), "B22": c(22, 2), "B23": c(23, 2),
        "B24": c(24, 2), "B25": c(25, 2),
        "A51": c(51, 1, 1.0),
        "R_init_6": R_init_6,
        "cosines": {
            str(r): [str(cells.get((r, 1), f"r{r}")), c(r, 2), c(r, 3), c(r, 4)]
            for r in (27, 28, 29, 30, 31, 32, 33, 34, 35)
        },
        "B37": c(37, 2), "B38": c(38, 2),
        "windings": [[c(r, 2), c(r, 3), c(r, 4)] for r in range(39, 46)],
        "spike": [c(46, 2), c(46, 3), c(46, 4), c(46, 5)],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(p, indent=2))
    return p


def forward(t: np.ndarray, r_km: np.ndarray, dec: np.ndarray, p: dict) -> dict:
    """Exact forward pass matching na_forcing_mm.xlsm::main columns K..U.
    Assumes t[0] = 1880.08333333333 (row 2), so row 5 = index 3 (1880.33333333333)."""
    n = len(t)
    K = r_km / 400000.0
    J = dec

    # Col L: DeclinTheta
    L = (np.abs(np.sin(J)) - p["E10"]) * p["B21"] + np.cos(J + p["B23"]) * p["B22"] + np.cos(2.0 * J + p["B25"]) * p["B24"]

    def cos_row(r_str, idx):
        _, amp, ph, fr = p["cosines"][r_str]
        return amp * np.cos(2.0 * np.pi * fr * t[idx] + ph)

    # Col M (rows 3..n-1 -> indices 1..n-2)
    M = np.zeros(n, dtype=float)
    sl = slice(1, n - 1)
    Km = K - p["E9"]
    fir_K = Km[0:n - 2] * p["B15"] + Km[1:n - 1] * p["B16"] + Km[2:n] * p["B17"]
    M[sl] = fir_K * (1.0 + cos_row("29", sl)) + cos_row("33", sl) + cos_row("27", sl)

    # Col N
    N = np.zeros(n, dtype=float)
    fir_L = p["B18"] * L[0:n - 2] + p["B19"] * L[1:n - 1] + p["B20"] * L[2:n]
    N[sl] = p["A51"] * (
        fir_L + cos_row("32", sl) + cos_row("30", sl) + cos_row("28", sl)
        + cos_row("31", sl) + cos_row("34", sl) + cos_row("35", sl)
    )

    # Col O: rational potential + lagged polynomial (rows 4..n-1 -> indices 2..n-2)
    O = np.zeros(n, dtype=float)
    sl_o = slice(2, n - 1)
    M_prev = M[1:n - 2]
    N_prev = N[1:n - 2]
    O[sl_o] = (
        p["C11"] * M_prev + p["C12"] * N_prev
        + p["B14"] * (M_prev ** 3) + p["B13"] * (M_prev ** 3) * N_prev
        + p["B12"] * (M_prev ** 2) + p["B11"] * (M_prev ** 2) * N_prev
        + p["B10"] * M_prev * N_prev
        + (p["C1"] + p["E7"] * N[sl_o]) / ((p["C2"] + p["E6"] * M[sl_o]) ** p["C3"])
        - p["C1"] / (p["C2"] ** p["C3"])
    )

    # Col P: dual annual + semi-annual impulse
    P = np.zeros(n, dtype=float)
    P[sl_o] = (
        p["B5"] * (np.abs(np.sin(np.pi * (t[sl_o] - p["B6"]))) ** p["B7"])
        + p["C5"] * np.sin(2.0 * np.pi * (t[sl_o] - p["C6"]))
        * (np.abs(np.sin(2.0 * np.pi * (t[sl_o] - p["C6"]))) ** p["C7"])
    )

    # Col Q: Forcing
    Q = np.zeros(n, dtype=float)
    Q[sl_o] = (O[sl_o] + p["B3"]) * P[sl_o] + p["B4"]

    # Col R: 1st-order integrator with 3-tap input FIR (starts at row 6 = index 4)
    R = np.zeros(n, dtype=float)
    R[4] = p["R_init_6"]
    b1, b2, b8 = p["B1"], p["B2"], p["B8"]
    w0 = 1.0 - b1 - b2
    for i in range(5, n - 1):
        R[i] = b8 * R[i - 1] + Q[i] * w0 + Q[i - 1] * b1 + Q[i - 2] * b2

    # Col U: 3-point median filter on R
    U = np.zeros(n, dtype=float)
    c9, c10 = p["C9"], p["C10"]
    for i in range(4, n - 2):
        U[i] = c9 * np.median(R[i - 1:i + 2]) + c10

    # Col S: 7 harmonic sinusoids + DC/linear + sharp spike harmonic
    S = p["B37"] * U + p["B38"]
    for amp, k_rad, ph in p["windings"]:
        S = S + amp * np.sin(k_rad * U + ph)
    sp_a, sp_k, sp_ph, sp_pow = p["spike"]
    S = S + sp_a * (np.abs(np.sin(sp_k * U + sp_ph)) ** sp_pow)

    # Col T: 9-month triangular average of S
    T = np.zeros(n, dtype=float)
    e12 = p["E12"]
    for i in range(4, n - 5):
        T[i] = e12 * (0.5 * np.mean(S[i - 1:i + 2]) + 0.25 * np.mean(S[i - 4:i - 1]) + 0.25 * np.mean(S[i + 2:i + 5]))

    return {"K": K, "L": L, "M": M, "N": N, "O": O, "P": P, "Q": Q, "R": R, "U": U, "S": S, "T": T}


if __name__ == "__main__":
    import openpyxl
    p = extract_seed_from_xlsm()
    ep = pd.read_csv(DEFAULT_EPHEM)
    t_ep = ep["date"].values
    r_ep = ep["lunar_dist_km"].values
    d_ep = ep["lunar_decl_rad"].values
    out = forward(t_ep, r_ep, d_ep, p)

    # Verify bit-exact against na_forcing_mm.xlsm::main rows 45..1650 (indices 43..1648)
    wb = openpyxl.load_workbook(DEFAULT_XLSM, data_only=True, read_only=True)
    ws = wb["main"]
    xl = {k: [] for k in ("G", "R", "U", "S", "T")}
    for row in ws.iter_rows(min_row=2, max_row=1660, max_col=21, values_only=True):
        if row[5] is None:
            continue
        def fv(x): return np.nan if not isinstance(x, (int, float)) else float(x)
        xl["G"].append(fv(row[6])); xl["R"].append(fv(row[17])); xl["U"].append(fv(row[20]))
        xl["S"].append(fv(row[18])); xl["T"].append(fv(row[19]))
    wb.close()
    for k in ("R", "U", "S", "T"):
        v_xl = np.array(xl[k])[43:1649]
        v_py = out[k][43:1649]
        diff = v_py - v_xl
        print(f"Col {k}: max|diff|={np.max(np.abs(diff)):.3e}, rms={np.sqrt(np.mean(diff**2)):.3e}, r={np.corrcoef(v_py, v_xl)[0,1]:.15f}")
    G_xl = np.array(xl["G"])
    print(f"Verify B75 CORREL(T_py[44:1650], G_xl[43:1649]) = {np.corrcoef(out['T'][44:1650], G_xl[43:1649])[0,1]:.10f}")
