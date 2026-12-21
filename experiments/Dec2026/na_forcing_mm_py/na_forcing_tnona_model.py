#!/usr/bin/env python3
"""Bit-exact Python port of experiments/Dec2026/na_forcing_mm.xlsm::TnoNa
(the 98.1% Pure-Mm Harmonics Generator of the Ocean, GeoEnergy Math 2021-12-15).

Reproduces Excel columns K..U, S, T to machine precision:
  - CORREL(O, Pure Mm) = 0.98064
  - Pure May delta impulse (C4 = -22.312 at month 4 / X=33)
  - Near-flat sample-and-hold integrator (B8 = 0.999) + 3-tap FIR (B1, B2)
  - U = C9 * MEDIAN(R_{t-1..t+1}) + C8 * R_t + C10
  - 6 strong-folding LTE windings (208..7236 rad/unit U)
  - B75 = 0.8827 (1883-2017), A75 = 0.9178 (1970-2017)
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
DEFAULT_SEED = HERE / "seed_tnona.json"


def extract_seed_from_xlsm(xlsm_path: Path = DEFAULT_XLSM, out_json: Path = DEFAULT_SEED) -> dict:
    import openpyxl
    wb = openpyxl.load_workbook(xlsm_path, data_only=True, read_only=True)
    ws = wb["TnoNa"]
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

    # Monthly impulse lookup table from Col Y formula (X = INT(100*(F - FLOOR(F, 1))))
    imp_map = {
        33: c(4, 3), 16: c(3, 3), 25: c(5, 3), 41: c(22, 3),
        50: c(14, 3), 58: c(15, 3), 66: c(16, 3), 75: c(17, 3),
        83: c(18, 3), 91: c(19, 3), 0: c(20, 3), 8: c(21, 3),
    }

    p = {
        "B1": c(1, 2), "B2": c(2, 2), "B3": c(3, 2), "B4": c(4, 2),
        "B8": c(8, 2), "C8": c(8, 3),
        "B9": c(9, 2), "C9": c(9, 3), "E9": c(9, 5),
        "B10": c(10, 2), "C10": c(10, 3), "E10": c(10, 5),
        "B11": c(11, 2), "C11": c(11, 3),
        "B12": c(12, 2), "C12": c(12, 3), "E12": c(12, 5),
        "B13": c(13, 2), "C13": c(13, 3),
        "B14": c(14, 2),
        "B15": c(15, 2), "B16": c(16, 2), "B17": c(17, 2),
        "B18": c(18, 2), "B19": c(19, 2), "B20": c(20, 2),
        "B21": c(21, 2), "B22": c(22, 2), "B23": c(23, 2),
        "B24": c(24, 2), "B25": c(25, 2),
        "A51": c(51, 1, 1.0),
        "R_init_6": R_init_6,
        "imp_map": {str(k): v for k, v in imp_map.items()},
        "cosines": {
            str(r): [str(cells.get((r, 1), f"r{r}")), c(r, 2), c(r, 3), c(r, 4)]
            for r in range(26, 36)
        },
        "B37": c(37, 2), "B38": c(38, 2),
        "windings": [[c(r, 2), c(r, 3), c(r, 4)] for r in range(39, 47)],
        "spikes": [[c(r, 2), c(r, 3), c(r, 4), c(r, 5)] for r in (47, 48)],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(p, indent=2))
    return p


def forward(t: np.ndarray, r_km: np.ndarray, dec: np.ndarray, p: dict) -> dict:
    """Exact forward pass matching na_forcing_mm.xlsm::TnoNa columns K..U, S, T."""
    n = len(t)
    K = r_km / 400000.0
    J = dec

    L = (np.abs(np.sin(J)) - p["E10"]) * p["B21"] + np.cos(J + p["B23"]) * p["B22"] + np.cos(2.0 * J + p["B25"]) * p["B24"]

    def cos_row(r_str, idx):
        _, amp, ph, fr = p["cosines"][r_str]
        return amp * np.cos(2.0 * np.pi * fr * t[idx] + ph)

    # Col M (rows 3..n-1 -> indices 1..n-2)
    M = np.zeros(n, dtype=float)
    sl = slice(1, n - 1)
    Km = K - p["E9"]
    fir_K = Km[0:n - 2] * p["B15"] + Km[1:n - 1] * p["B16"] + Km[2:n] * p["B17"]
    M[sl] = fir_K * (1.0 + cos_row("29", sl)) + cos_row("27", sl) + cos_row("30", sl)

    # Col N
    N = np.zeros(n, dtype=float)
    fir_L = p["B18"] * L[0:n - 2] + p["B19"] * L[1:n - 1] + p["B20"] * L[2:n]
    N[sl] = p["A51"] * (
        fir_L + cos_row("32", sl) + cos_row("30", sl) + cos_row("33", sl)
        + cos_row("28", sl) + cos_row("31", sl) + cos_row("26", sl)
        + cos_row("34", sl) + cos_row("35", sl)
    )

    # Col O (rows 4..n-1 -> indices 2..n-2; uses M_{i-1}, N_{i-1})
    O = np.zeros(n, dtype=float)
    sl_o = slice(2, n - 1)
    Mp = M[1:n - 2]
    Np = N[1:n - 2]
    O[sl_o] = (
        p["B14"] * Mp
        + (p["B10"] + p["B11"] / ((1.0 + p["B12"] * Mp) ** p["B13"])) * Np
        + Mp * Np * p["C11"]
        + (Mp ** 2) * Np * p["C12"]
        + (Mp ** 2) * p["C13"]
    )

    # Col P = Col Y: exact monthly lookup via X = int(100 * (F - floor(F)))
    X_mo = np.floor(100.0 * (t - np.floor(t)) + 1e-9).astype(int)
    P = np.zeros(n, dtype=float)
    for k_str, val in p["imp_map"].items():
        if val != 0.0:
            P[X_mo == int(k_str)] = val

    # Col Q
    Q = np.zeros(n, dtype=float)
    Q[sl_o] = (O[sl_o] + p["B3"]) * P[sl_o] + p["B4"]

    # Col R: 1st-order integrator with 3-tap FIR (starts at row 6 = index 4)
    R = np.zeros(n, dtype=float)
    R[4] = p["R_init_6"]
    b1, b2, b8 = p["B1"], p["B2"], p["B8"]
    w0 = 1.0 - b1 - b2
    for i in range(5, n - 1):
        R[i] = b8 * R[i - 1] + Q[i] * w0 + Q[i - 1] * b1 + Q[i - 2] * b2

    # Col U: C9 * MEDIAN(R_{i-1..i+1}) + C8 * R_i + C10
    U = np.zeros(n, dtype=float)
    c8, c9, c10 = p["C8"], p["C9"], p["C10"]
    for i in range(4, n - 2):
        U[i] = c9 * np.median(R[i - 1:i + 2]) + c8 * R[i] + c10

    # Col S: 6 active windings + linear/DC + optional spikes
    S = p["B37"] * U + p["B38"]
    for amp, k_rad, ph in p["windings"]:
        if amp != 0.0:
            S = S + amp * np.sin(k_rad * U + ph)
    for sp_a, sp_k, sp_ph, sp_pow in p["spikes"]:
        if sp_a != 0.0:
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
    out = forward(ep["date"].values, ep["lunar_dist_km"].values, ep["lunar_decl_rad"].values, p)

    wb = openpyxl.load_workbook(DEFAULT_XLSM, data_only=True, read_only=True)
    ws = wb["TnoNa"]
    xl = {k: [] for k in ("G", "O", "R", "U", "S", "T")}
    for row in ws.iter_rows(min_row=2, max_row=1660, max_col=21, values_only=True):
        if row[5] is None:
            continue
        def fv(x): return np.nan if not isinstance(x, (int, float)) else float(x)
        xl["G"].append(fv(row[6])); xl["O"].append(fv(row[14])); xl["R"].append(fv(row[17]))
        xl["U"].append(fv(row[20])); xl["S"].append(fv(row[18])); xl["T"].append(fv(row[19]))
    wb.close()
    for k in ("O", "R", "U", "S", "T"):
        v_xl = np.array(xl[k])[43:1649]
        v_py = out[k][43:1649]
        diff = v_py - v_xl
        print(f"Col {k}: max|diff|={np.max(np.abs(diff)):.3e}, rms={np.sqrt(np.mean(diff**2)):.3e}, r={np.corrcoef(v_py, v_xl)[0,1]:.15f}")
    G_xl = np.array(xl["G"])
    print(f"Verify B75 CORREL(T_py[43:1649], G_xl[43:1649]) = {np.corrcoef(out['T'][43:1649], G_xl[43:1649])[0,1]:.10f}")
    print(f"Verify A75 CORREL(T_py[1078:1649], G_xl[1078:1649]) = {np.corrcoef(out['T'][1078:1649], G_xl[1078:1649])[0,1]:.10f}")
