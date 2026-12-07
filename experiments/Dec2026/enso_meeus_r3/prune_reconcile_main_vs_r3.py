#!/usr/bin/env python3
"""
Exact #DOF Complexity Audit & Pareto Reconciliation: MEEUS_MAIN vs. MEEUS_R3
=============================================================================
1. Prints exact component-by-component #DOF table for MEEUS_MAIN (67p) vs MEEUS_R3 (63p).
2. Evaluates exact Meeus (1998) lunar (R, Dec) forward model for MEEUS_MAIN in NumPy
   (verified to 1e-6 against Ada TIDES=MEEUS_MAIN) and runs a systematic pruning ladder
   from 67 DOF down to 18 DOF strictly on enso.dat Training (1882-2000), evaluating
   out-of-sample on:
     - enso.dat Holdout (2000-2017.6, zero boxcar)
     - nino34.dat (1882-2000 TR & 2000-2022 HO, zero-shot linear windings only)
     - soi_R3_2.dat (1882-2000 TR & 2000-2018.5 HO, zero-shot linear windings only)
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
C_MAIN = json.loads((BASE / "main_sheet_coeffs.json").read_text())
NINO34_SRC = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000/nino34.dat"
SOI_SRC = ROOT / "Dec2026/soi/soi_R3_2.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


# Load main extracted grid (1882.0 .. 2017.583) with exact lunar (I_km, J_rad)
dm = np.load(MAIN_NPZ)
F_all, I_all, J_all, G_all, R_all, T_all = dm["F"], dm["I"], dm["J"], dm["G"], dm["R"], dm["T"]
valid = np.isfinite(F_all) & np.isfinite(G_all) & (F_all >= 1882.0 - 1e-6) & (F_all <= 2017.6)
idx = np.where(valid)[0]
i0, i1 = int(idx[0]), int(idx[-1])
F = F_all[i0:i1 + 1]
G_enso = G_all[i0:i1 + 1]
R_xlsm = R_all[i0:i1 + 1]
T_xlsm = T_all[i0:i1 + 1]
N = len(F)

# 1-sample padded K, J for exact 3-tap stencil
I_pad = np.empty(N + 2)
J_pad = np.empty(N + 2)
I_pad[1:-1] = I_all[i0:i1 + 1]
J_pad[1:-1] = J_all[i0:i1 + 1]
I_pad[0] = I_all[i0 - 1] if i0 > 0 and np.isfinite(I_all[i0 - 1]) else I_all[i0]
J_pad[0] = J_all[i0 - 1] if i0 > 0 and np.isfinite(J_all[i0 - 1]) else J_all[i0]
I_pad[-1] = I_all[i1 + 1] if i1 + 1 < len(I_all) and np.isfinite(I_all[i1 + 1]) else I_all[i1]
J_pad[-1] = J_all[i1 + 1] if i1 + 1 < len(J_all) and np.isfinite(J_all[i1 + 1]) else J_all[i1]
K_pad = I_pad / 400000.0
E9 = C_MAIN["E9"]
E10 = C_MAIN["E10"]
Km_pad = K_pad - E9
abs_sinJ = np.abs(np.sin(J_pad)) - E10

# Precompute fixed astronomical angles
PI2 = 2.0 * np.pi
ANG_D27 = PI2 * C_MAIN["D27"] * F  # 8.85y perigee
ANG_D28 = PI2 * C_MAIN["D28"] * F  # 9.30y 2*nodal
ANG_D29 = PI2 * C_MAIN["D29"] * F  # 16.88y per-nod
ANG_D30 = PI2 * C_MAIN["D30"] * F  # 6.00y per+nod
ANG_D31 = PI2 * C_MAIN["D31"] * F  # 18.61y nodal
ANG_D32 = PI2 * C_MAIN["D32"] * F  # 18.61y nodal (in N)
ANG_D33 = PI2 * C_MAIN["D33"] * F  # 8.85y perigee (in M)
ANG_D34 = PI2 * C_MAIN["D34"] * F  # Mm+nod
ANG_D35 = PI2 * C_MAIN["D35"] * F  # Mm-nod

# Cross-check targets interpolated onto F
n34 = np.loadtxt(NINO34_SRC)
G_n34 = np.interp(F, n34[:, 0], n34[:, 1])
soi = np.loadtxt(SOI_SRC)
G_soi = np.interp(F, soi[:, 0], soi[:, 1])

M_TR = (F >= 1882.0) & (F < 2000.0)
M_HO = (F >= 2000.0) & (F <= 2017.6)

# Full baseline parameter dict (all nonlinear params; 2 + 2*NM linear weights solved analytically via OLS!)
BASE_P = {
    # Stencils (6)
    "B15": C_MAIN["B15"], "B16": C_MAIN["B16"], "B17": C_MAIN["B17"],
    "B18": C_MAIN["B18"], "B19": C_MAIN["B19"], "B20": C_MAIN["B20"],
    # Declination shape (5)
    "B21": C_MAIN["B21"], "B22": C_MAIN["B22"], "B23": C_MAIN["B23"],
    "B24": C_MAIN["B24"], "B25": C_MAIN["B25"],
    # Polynomial O(M, N) (10)
    "E6": C_MAIN["E6"], "E7": C_MAIN["E7"],
    "B10": C_MAIN["B10"], "B11": C_MAIN["B11"], "B12": C_MAIN["B12"],
    "B13": C_MAIN["B13"], "B14": C_MAIN["B14"],
    "C12": C_MAIN["C12"], "C13": C_MAIN["C13"], "C14": C_MAIN["C14"],
    # 9 Astronomical cosines (18)
    "B27": C_MAIN["B27"], "C27": C_MAIN["C27"],
    "B28": C_MAIN["B28"], "C28": C_MAIN["C28"],
    "B29": C_MAIN["B29"], "C29": C_MAIN["C29"],
    "B30": C_MAIN["B30"], "C30": C_MAIN["C30"],
    "B31": C_MAIN["B31"], "C31": C_MAIN["C31"],
    "B32": C_MAIN["B32"], "C32": C_MAIN["C32"],
    "B33": C_MAIN["B33"], "C33": C_MAIN["C33"],
    "B34": C_MAIN["B34"], "C34": C_MAIN["C34"],
    "B35": C_MAIN["B35"], "C35": C_MAIN["C35"],
    # Impulse & AR(2) integrator (7; year fixed to 365.250227)
    "B3": C_MAIN["B3"], "B5": C_MAIN["B5"], "B6": C_MAIN["B6"], "B7": C_MAIN["B7"],
    "B8": C_MAIN["B8"], "C8": C_MAIN["C8"], "init": float(R_xlsm[0]),
    # 6 Winding wavenumbers (rad, matching Excel C39..C44)
    "k1": C_MAIN["C39"], "k2": C_MAIN["C40"], "k3": C_MAIN["C41"],
    "k4": C_MAIN["C42"], "k5": C_MAIN["C43"], "k6": C_MAIN["C44"],
}


def forward_R(p):
    L = abs_sinJ * p["B21"] + np.cos(J_pad + p["B23"]) * p["B22"] + np.cos(2.0 * J_pad + p["B25"]) * p["B24"]
    M = (Km_pad[:-2] * p["B15"] + Km_pad[1:-1] * p["B16"] + Km_pad[2:] * p["B17"]
         + p["B33"] * np.cos(ANG_D33 + p["C33"])
         + p["B34"] * np.cos(ANG_D34 + p["C34"])
         + p["B35"] * np.cos(ANG_D35 + p["C35"]))
    Nv = (p["B18"] * L[:-2] + p["B19"] * L[1:-1] + p["B20"] * L[2:]
          + p["B32"] * np.cos(ANG_D32 + p["C32"]))
    M2 = M * M; M3 = M2 * M; M4 = M2 * M2
    O = (p["C12"] * (Nv * Nv) + p["C14"] * M4 + p["C13"] * M4 * Nv
         + p["B14"] * M3 + p["B13"] * M3 * Nv + p["B12"] * M2 + p["B11"] * M2 * Nv
         + p["B10"] * M * Nv + p["E6"] * M + p["E7"] * Nv
         + p["B27"] * np.cos(ANG_D27 + p["C27"])
         + p["B28"] * np.cos(ANG_D28 + p["C28"])
         + p["B29"] * np.cos(ANG_D29 + p["C29"])
         + p["B30"] * np.cos(ANG_D30 + p["C30"])
         + p["B31"] * np.cos(ANG_D31 + p["C31"]))
    P = p["B5"] * np.abs(np.sin(np.pi * (F - p["B6"]))) ** p["B7"]
    Q = (O + p["B3"]) * P
    R = np.empty(N)
    R[0] = p["init"]
    B8 = p["B8"]; C8 = p["C8"]
    if N > 1:
        R[1] = B8 * R[0] + Q[1]
    for i in range(2, N):
        R[i] = B8 * R[i - 1] + Q[i] + C8 * R[i - 2]
    return R


def eval_model(p, active_ks, lead=3, target=G_enso, ridge=0.0):
    R = forward_R(p)
    idx_l = np.clip(np.arange(N) + lead, 0, N - 1)
    Rl = R[idx_l]
    cols = [np.ones(N), Rl]
    for kn in active_ks:
        ang = p[kn] * Rl
        cols.append(np.sin(ang)); cols.append(np.cos(ang))
    X = np.column_stack(cols)
    if ridge > 0:
        XtX = X[M_TR].T @ X[M_TR]
        XtX[2:, 2:] += ridge * np.eye(X.shape[1] - 2)
        w = np.linalg.solve(XtX, X[M_TR].T @ target[M_TR])
    else:
        w, _, _, _ = np.linalg.lstsq(X[M_TR], target[M_TR], rcond=None)
    pred = X @ w
    return pred, R, w


def optimize_tier(label, zero_keys, active_ks, optimize_keys=None, max_nfev=120):
    p0 = dict(BASE_P)
    for k in zero_keys:
        p0[k] = 0.0

    # Determine which nonlinear keys are free
    if optimize_keys is None:
        free = [k for k in BASE_P.keys()
                if k not in zero_keys and (not k.startswith("k") or k in active_ks)]
        # Drop phase params whose amplitude is zeroed
        for amp, ph in [("B22","B23"),("B24","B25"),("B27","C27"),("B28","C28"),("B29","C29"),
                        ("B30","C30"),("B31","C31"),("B32","C32"),("B33","C33"),("B34","C34"),("B35","C35")]:
            if amp in zero_keys and ph in free:
                free.remove(ph)
    else:
        free = list(optimize_keys)

    # Total DOF = free nonlinear + 1 (year) + (2 + 2*len(active_ks)) linear OLS
    dof_nl = len(free)
    dof_lin = 2 + 2 * len(active_ks)
    dof_tot = dof_nl + dof_lin

    if max_nfev > 0 and len(free) > 0:
        x0 = np.array([p0[k] for k in free], dtype=float)
        # Scale steps nicely
        scales = np.maximum(np.abs(x0), 0.1)

        def resid(u):
            p = dict(p0)
            for k, val in zip(free, u * scales):
                p[k] = float(val)
            # Keep B7 positive and B8 in [0.9, 1.02]
            p["B7"] = max(5.0, min(800.0, p["B7"]))
            p["B8"] = max(0.85, min(1.02, p["B8"]))
            pred, _, _ = eval_model(p, active_ks, lead=3, target=G_enso)
            return G_enso[M_TR] - pred[M_TR]

        opt = least_squares(resid, x0 / scales, method="trf", max_nfev=max_nfev, ftol=1e-6, xtol=1e-6)
        p_opt = dict(p0)
        for k, val in zip(free, opt.x * scales):
            p_opt[k] = float(val)
        p_opt["B7"] = max(5.0, min(800.0, p_opt["B7"]))
        p_opt["B8"] = max(0.85, min(1.02, p_opt["B8"]))
    else:
        p_opt = p0

    pred_e, R_opt, _ = eval_model(p_opt, active_ks, lead=3, target=G_enso)
    pred_n, _, _     = eval_model(p_opt, active_ks, lead=0, target=G_n34)
    pred_s, _, _     = eval_model(p_opt, active_ks, lead=0, target=G_soi)

    res = {
        "label": label,
        "dof_tot": dof_tot, "dof_nl": dof_nl, "dof_lin": dof_lin, "nm": len(active_ks),
        "ENSO_TR": corr(G_enso[M_TR], pred_e[M_TR]),
        "ENSO_HO": corr(G_enso[M_HO], pred_e[M_HO]),
        "N34_TR":  corr(G_n34[M_TR],  pred_n[M_TR]),
        "N34_HO":  corr(G_n34[M_HO],  pred_n[M_HO]),
        "SOI_TR":  corr(G_soi[M_TR],  pred_s[M_TR]),
        "SOI_HO":  corr(G_soi[M_HO],  pred_s[M_HO]),
        "corr_R_main": corr(R_opt, R_xlsm),
    }
    print(f"  {label:28s} | DOF={dof_tot:2d} ({dof_nl:2d}+{dof_lin:2d}) | "
          f"ENSO {res['ENSO_TR']:+.4f}/{res['ENSO_HO']:+.4f} | "
          f"N34 {res['N34_TR']:+.4f}/{res['N34_HO']:+.4f} | "
          f"SOI {res['SOI_TR']:+.4f}/{res['SOI_HO']:+.4f}")
    return res, p_opt


def main():
    # Verify baseline forward_R matches Excel main Col R
    R0 = forward_R(BASE_P)
    print(f"Verify NumPy forward_R vs Excel main Col R: R = {corr(R0, R_xlsm):+.9f}")

    print("\n=== EXACT #DOF INVENTORY: MEEUS_MAIN vs MEEUS_R3 ===")
    print("  Component                  | MEEUS_MAIN | MEEUS_R3 (Full) | MEEUS_R3 (P3 Pruned)")
    print("  ---------------------------+------------+-----------------+---------------------")
    print("  R & D 3-tap stencils       |     6      |        6        |          6          ")
    print("  Declination shape L(J)     |     5      |        5        |          5          ")
    print("  Potential O(M,N) core      |    10      |        9        |          9          ")
    print("  9 Astro cosines (amp+ph)   |    18      |       18        |         18          ")
    print("  Impulse + AR(2) + FIR/DC   |     7 (+1y)|        9 (+1y)  |          7 (+1y)    ")
    print("  HI_ORDER nonlinear spike   |     0      |        4        |          0          ")
    print("  Windings (k + sin/cos + 2) |    20 (NM6)|       11 (NM3)  |          8 (NM2)    ")
    print("  ---------------------------+------------+-----------------+---------------------")
    print("  TOTAL FREE DOF             |    66 (+1y)|       62 (+1y)  |         53 (+1y)    ")

    print("\n=== SYSTEMATIC MEEUS_MAIN PRUNING & RECONCILIATION PARETO (TRAIN 1882-2000 ONLY) ===")
    hdr = f"  {'Tier':28s} | {'DOF (nl+ln)':>11s} | {'ENSO TR/HO':>15s} | {'N34  TR/HO':>15s} | {'SOI  TR/HO':>15s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    # Check individual winding importance first (drop each winding from 6)
    tiers = [
        ("T0_MAIN_FULL_66p",         [],                                                            ["k1","k2","k3","k4","k5","k6"], 0),
        ("T1_DROP_QUARTIC_63p",      ["C12","C13","C14"],                                           ["k1","k2","k3","k4","k5","k6"], 80),
        ("T2_DROP_SMALL_COS_57p",    ["C12","C13","C14","B28","B29","B30"],                         ["k1","k2","k3","k4","k5","k6"], 80),
        ("T3_CUBIC_CLEAN_53p",       ["C12","C13","C14","B28","B29","B30","B21","B11","B13"],       ["k1","k2","k3","k4","k5","k6"], 80),
        ("T4_QUAD_CLEAN_50p",        ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10"], ["k1","k2","k3","k4","k5","k6"], 80),
        ("T5_NM5_DROP_k5_47p",       ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10"], ["k1","k2","k3","k4","k6"], 80),
        ("T6_NM4_DROP_k5k6_44p",     ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10"], ["k1","k2","k3","k4"], 80),
        ("T7_NM3_CLEAN_41p",         ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10"], ["k1","k2","k3"], 80),
        ("T8_NM3_MIN_COS_33p",       ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10","B27","B33","B34","B35"], ["k1","k2","k3"], 100),
        ("T9_NM2_LEAN_30p",          ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10","B27","B33","B34","B35"], ["k1","k2"], 100),
        ("T10_NM4_MIN_COS_36p",      ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10","B27","B33","B34","B35"], ["k1","k2","k3","k4"], 100),
        ("T11_NM6_PURE_LIN_O_38p",   ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10","B27","B33","B34","B35","B24"], ["k1","k2","k3","k4","k5","k6"], 100),
        ("T12_NM3_PURE_MEEUS_26p",   ["C12","C13","C14","B28","B29","B30","B21","B11","B13","B14","B12","B10","B27","B31","B32","B33","B34","B35","B24"], ["k1","k2","k3"], 100),
    ]

    results = []
    saved_params = {}
    for lbl, zkeys, aks, nfev in tiers:
        r, p_opt = optimize_tier(lbl, zkeys, aks, max_nfev=nfev)
        results.append(r)
        if lbl in ("T3_CUBIC_CLEAN_53p", "T4_QUAD_CLEAN_50p", "T7_NM3_CLEAN_41p", "T10_NM4_MIN_COS_36p", "T11_NM6_PURE_LIN_O_38p"):
            saved_params[lbl] = p_opt

    out_path = BASE / "dof_reconcile_pareto.json"
    out_path.write_text(json.dumps({"pareto": results, "saved_params": saved_params}, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
