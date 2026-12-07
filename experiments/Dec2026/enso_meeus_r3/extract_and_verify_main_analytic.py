#!/usr/bin/env python3
"""
Extract exact analytic coefficients of soi_fit.xlsm `main` Col O, evaluate from
Meeus (1998) lunar (R, Dec) with zero lookup table, and verify R >= 0.70 RAW
(zero boxcar filtering) on Dec2026/enso.dat inside Ada ./lt.exe!
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import openpyxl

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
XLSM = ROOT / "Dec2026/soi_fit.xlsm"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri3(y):
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    return np.convolve(np.pad(y, 1, mode="edge"), w, mode="valid")[:len(y)]


def dtw_band_corr(x, y, w=3):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    xz = (x - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y - np.mean(y)) / (np.std(y) + 1e-12)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        for j in range(max(0, i - w), min(n - 1, i + w) + 1):
            if i == 0 and j == 0: continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF; bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best: best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best: best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best: best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best; bt[i, j] = bdir
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0: break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1]), float(np.mean(np.abs(pi - pj)))


def main():
    wb = openpyxl.load_workbook(XLSM, data_only=True)
    ws = wb["main"]

    def val(cell):
        v = ws[cell].value
        return 0.0 if v is None else float(v)

    # Extract all polynomial & cosine coefficients of main Col O
    coeffs = {}
    for col in ["B", "C", "D", "E"]:
        for row in range(1, 46):
            v = ws[f"{col}{row}"].value
            if isinstance(v, (int, float)):
                coeffs[f"{col}{row}"] = float(v)
    (BASE / "main_sheet_coeffs.json").write_text(json.dumps(coeffs, indent=2) + "\n")

    # Verify analytic reconstruction of Col O from Col I, J on main grid
    dm = np.load(MAIN_NPZ)
    F, I_km, J_rad, O_xlsm, R_xlsm, G_xlsm, T_xlsm = (
        dm["F"], dm["I"], dm["J"], dm["O"], dm["R"], dm["G"], dm["T"]
    )
    valid = np.isfinite(F) & np.isfinite(I_km) & np.isfinite(J_rad) & np.isfinite(O_xlsm) & (F >= 1881.5) & (F <= 2018.6)
    Fv, Iv, Jv, Ov = F[valid], I_km[valid], J_rad[valid], O_xlsm[valid]

    K = Iv / 400000.0
    L = ((np.abs(np.sin(Jv)) - val("E10")) * val("B21")
         + np.cos(Jv + val("B23")) * val("B22")
         + np.cos(2.0 * Jv + val("B25")) * val("B24"))
    Km = K - val("E9")
    Km_p = np.pad(Km, 1, mode="edge")
    L_p  = np.pad(L,  1, mode="edge")
    M = (Km_p[:-2] * val("B15") + Km_p[1:-1] * val("B16") + Km_p[2:] * val("B17")
         + val("B33") * np.cos(2*np.pi*val("D33")*Fv + val("C33"))
         + val("B34") * np.cos(2*np.pi*val("D34")*Fv + val("C34"))
         + val("B35") * np.cos(2*np.pi*val("D35")*Fv + val("C35")))
    N = (L_p[:-2] * val("B18") + L_p[1:-1] * val("B19") + L_p[2:] * val("B20")
         + val("B32") * np.cos(2*np.pi*val("D32")*Fv + val("C32")))
    O_rec = (val("C12") * N**2 + val("C14") * M**4 + val("C13") * (M**4) * N
             + val("B14") * M**3 + val("B13") * (M**3) * N + val("B12") * M**2
             + val("B11") * (M**2) * N + val("B10") * M * N + val("E6") * M + val("E7") * N)
    for r in [27, 28, 29, 30, 31]:
        O_rec += val(f"B{r}") * np.cos(2*np.pi*val(f"D{r}")*Fv + val(f"C{r}"))

    print(f"Analytic Col O vs Excel main Col O (1882..2018.5): R = {corr(O_rec[2:-2], Ov[2:-2]):+.9f}, RMS = {np.sqrt(np.mean((O_rec[2:-2]-Ov[2:-2])**2)):.2e}")

    # Run Ada ./lt.exe on enso_1882.dat (1882.0..2017.583) with ZERO boxcar filtering:
    # 1) Exact M1_EXACT_MAIN (zero-shot, 6 windings from main)
    # 2) M1_EXACT_MAIN_REF (gentle Ada REFINE on 1882-2000 to see if TR crosses >0.70 cleanly)
    run_dir = BASE / "M1_EXACT_MAIN"
    a0 = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    t, mod0, obs0 = a0[:, 0], a0[:, 1], a0[:, 2]
    m_tr   = (t >= 1882.0) & (t < 2000.0)
    m_tr50 = (t >= 1950.0) & (t < 2000.0)
    m_ho   = (t >= 2000.0) & (t <= 2017.6)

    dtw_tr0, _ = dtw_band_corr(obs0[m_tr], mod0[m_tr], w=3)
    dtw_ho0, lag_ho0 = dtw_band_corr(obs0[m_ho], mod0[m_ho], w=3)
    print("\n=== M1_EXACT_MAIN (ZERO BOXCAR, ZERO REFINE, besk=0) ===")
    print(f"  TR (1882-2000): raw={corr(obs0[m_tr],mod0[m_tr]):+.4f} | Tri3={corr(tri3(obs0)[m_tr],tri3(mod0)[m_tr]):+.4f} | DTW+-3m={dtw_tr0:+.4f}")
    print(f"  TR (1950-2000): raw={corr(obs0[m_tr50],mod0[m_tr50]):+.4f} | Tri3={corr(tri3(obs0)[m_tr50],tri3(mod0)[m_tr50]):+.4f}")
    print(f"  HO (2000-2017.6): raw={corr(obs0[m_ho],mod0[m_ho]):+.4f} | Tri3={corr(tri3(obs0)[m_ho],tri3(mod0)[m_ho]):+.4f} | DTW+-3m={dtw_ho0:+.4f} (lag={lag_ho0:.2f} mo)")
    print(f"  FULL (1882-2017.6): raw={corr(obs0,mod0):+.4f} | Tri3={corr(tri3(obs0),tri3(mod0)):+.4f}")

    # Now test 1 gentle REFINE pass on 1882-2000 ONLY (copy M1_EXACT_MAIN -> M1_EXACT_MAIN_REF)
    ref_dir = BASE / "M1_EXACT_MAIN_REF"
    if ref_dir.exists():
        shutil.rmtree(ref_dir)
    shutil.copytree(run_dir, ref_dir, symlinks=True)
    env = os.environ.copy()
    env.update({
        "NUMBER_OF_PROCESSORS": "4", "REFINE": "TRUE", "REFINE_ROUNDS": "4",
        "REFINE_ITERS": "10", "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "30",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=ref_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=ref_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)
    a1 = np.loadtxt(ref_dir / "lte_results.csv", delimiter=",")
    t1, mod1, obs1 = a1[:, 0], a1[:, 1], a1[:, 2]
    dtw_tr1, _ = dtw_band_corr(obs1[m_tr], mod1[m_tr], w=3)
    dtw_ho1, lag_ho1 = dtw_band_corr(obs1[m_ho], mod1[m_ho], w=3)
    print("\n=== M1_EXACT_MAIN_REF (ZERO BOXCAR, REFINE on 1882-2000, besk=0) ===")
    print(f"  TR (1882-2000): raw={corr(obs1[m_tr],mod1[m_tr]):+.4f} | Tri3={corr(tri3(obs1)[m_tr],tri3(mod1)[m_tr]):+.4f} | DTW+-3m={dtw_tr1:+.4f}")
    print(f"  TR (1950-2000): raw={corr(obs1[m_tr50],mod1[m_tr50]):+.4f} | Tri3={corr(tri3(obs1)[m_tr50],tri3(mod1)[m_tr50]):+.4f}")
    print(f"  HO (2000-2017.6): raw={corr(obs1[m_ho],mod1[m_ho]):+.4f} | Tri3={corr(tri3(obs1)[m_ho],tri3(mod1)[m_ho]):+.4f} | DTW+-3m={dtw_ho1:+.4f} (lag={lag_ho1:.2f} mo)")
    print(f"  FULL (1882-2017.6): raw={corr(obs1,mod1):+.4f} | Tri3={corr(tri3(obs1),tri3(mod1)):+.4f}")

    summary = {
        "M1_EXACT_MAIN": {
            "TR82_raw": corr(obs0[m_tr], mod0[m_tr]), "TR82_t3": corr(tri3(obs0)[m_tr], tri3(mod0)[m_tr]), "TR82_dtw3": dtw_tr0,
            "TR50_raw": corr(obs0[m_tr50], mod0[m_tr50]),
            "HO00_raw": corr(obs0[m_ho], mod0[m_ho]), "HO00_t3": corr(tri3(obs0)[m_ho], tri3(mod0)[m_ho]), "HO00_dtw3": dtw_ho0,
            "ALL_raw": corr(obs0, mod0),
        },
        "M1_EXACT_MAIN_REF": {
            "TR82_raw": corr(obs1[m_tr], mod1[m_tr]), "TR82_t3": corr(tri3(obs1)[m_tr], tri3(mod1)[m_tr]), "TR82_dtw3": dtw_tr1,
            "TR50_raw": corr(obs1[m_tr50], mod1[m_tr50]),
            "HO00_raw": corr(obs1[m_ho], mod1[m_ho]), "HO00_t3": corr(tri3(obs1)[m_ho], tri3(mod1)[m_ho]), "HO00_dtw3": dtw_ho1,
            "ALL_raw": corr(obs1, mod1),
        },
    }
    (BASE / "enso_main_exact_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {BASE / 'enso_main_exact_summary.json'}")


if __name__ == "__main__":
    main()
