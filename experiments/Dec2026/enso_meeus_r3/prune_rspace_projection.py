#!/usr/bin/env python3
"""
Exact R-Space Linear Projection Pruning for TIDES=MEEUS_MAIN
=============================================================
Because the AR(2) integrator R = L[O] is strictly linear in the coefficients of
O(M, N), projecting the integrated basis L[X_o] onto R_xlsm on 1882-2000 avoids
low-frequency integrator phase drift and reveals the TRUE irreducible #DOF of
MEEUS_MAIN vs MEEUS_R3 across enso.dat, nino34.dat, and soi_R3_2.dat!
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
C_MAIN = json.loads((BASE / "main_sheet_coeffs.json").read_text())
NINO34_SRC = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000/nino34.dat"
SOI_SRC = ROOT / "Dec2026/soi/soi_R3_2.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main():
    dm = np.load(MAIN_NPZ)
    F_all, I_all, J_all, O_all, R_all, G_all = dm["F"], dm["I"], dm["J"], dm["O"], dm["R"], dm["G"]
    valid = np.isfinite(F_all) & np.isfinite(G_all) & (F_all >= 1882.0 - 1e-6) & (F_all <= 2017.6)
    idx = np.where(valid)[0]
    i0, i1 = int(idx[0]), int(idx[-1])
    F = F_all[i0:i1 + 1]
    R_xlsm = R_all[i0:i1 + 1]
    G_enso = G_all[i0:i1 + 1]
    N = len(F)

    I_pad = np.empty(N + 2); J_pad = np.empty(N + 2)
    I_pad[1:-1] = I_all[i0:i1 + 1]; J_pad[1:-1] = J_all[i0:i1 + 1]
    I_pad[0] = I_all[i0 - 1] if i0 > 0 and np.isfinite(I_all[i0 - 1]) else I_all[i0]
    J_pad[0] = J_all[i0 - 1] if i0 > 0 and np.isfinite(J_all[i0 - 1]) else J_all[i0]
    I_pad[-1] = I_all[i1 + 1] if i1 + 1 < len(I_all) and np.isfinite(I_all[i1 + 1]) else I_all[i1]
    J_pad[-1] = J_all[i1 + 1] if i1 + 1 < len(J_all) and np.isfinite(J_all[i1 + 1]) else J_all[i1]

    Km_pad = I_pad / 400000.0 - C_MAIN["E9"]
    abs_sinJ = np.abs(np.sin(J_pad)) - C_MAIN["E10"]

    n34 = np.loadtxt(NINO34_SRC); G_n34 = np.interp(F, n34[:, 0], n34[:, 1])
    soi = np.loadtxt(SOI_SRC);    G_soi = np.interp(F, soi[:, 0], soi[:, 1])
    M_TR = (F >= 1882.0) & (F < 2000.0)
    M_HO = (F >= 2000.0) & (F <= 2017.6)

    PI2 = 2.0 * np.pi
    L = (abs_sinJ * C_MAIN["B21"]
         + np.cos(J_pad + C_MAIN["B23"]) * C_MAIN["B22"]
         + np.cos(2.0 * J_pad + C_MAIN["B25"]) * C_MAIN["B24"])
    M = (Km_pad[:-2] * C_MAIN["B15"] + Km_pad[1:-1] * C_MAIN["B16"] + Km_pad[2:] * C_MAIN["B17"]
         + C_MAIN["B33"] * np.cos(PI2 * C_MAIN["D33"] * F + C_MAIN["C33"])
         + C_MAIN["B34"] * np.cos(PI2 * C_MAIN["D34"] * F + C_MAIN["C34"])
         + C_MAIN["B35"] * np.cos(PI2 * C_MAIN["D35"] * F + C_MAIN["C35"]))
    Nv = (C_MAIN["B18"] * L[:-2] + C_MAIN["B19"] * L[1:-1] + C_MAIN["B20"] * L[2:]
          + C_MAIN["B32"] * np.cos(PI2 * C_MAIN["D32"] * F + C_MAIN["C32"]))

    P_imp = C_MAIN["B5"] * np.abs(np.sin(np.pi * (F - C_MAIN["B6"]))) ** C_MAIN["B7"]
    B3, B8, C8, r0 = C_MAIN["B3"], C_MAIN["B8"], C_MAIN["C8"], float(R_xlsm[0])

    def L_op(vec, init_v=0.0):
        Q = vec * P_imp
        R = np.empty(N)
        R[0] = init_v
        R[1] = B8 * R[0] + Q[1]
        for i in range(2, N):
            R[i] = B8 * R[i - 1] + Q[i] + C8 * R[i - 2]
        return R

    # Homogeneous + B3 background response
    R_bg = L_op(np.full(N, B3), init_v=r0)
    R_tgt = R_xlsm - R_bg

    M2 = M * M; M3 = M2 * M; M4 = M2 * M2
    raw_cols = {
        "M": M, "N": Nv, "MN": M * Nv, "M2": M2, "M2N": M2 * Nv,
        "M3": M3, "M3N": M3 * Nv, "M4": M4, "M4N": M4 * Nv, "N2": Nv * Nv,
        "c27": np.cos(PI2 * C_MAIN["D27"] * F), "s27": np.sin(PI2 * C_MAIN["D27"] * F),
        "c28": np.cos(PI2 * C_MAIN["D28"] * F), "s28": np.sin(PI2 * C_MAIN["D28"] * F),
        "c29": np.cos(PI2 * C_MAIN["D29"] * F), "s29": np.sin(PI2 * C_MAIN["D29"] * F),
        "c30": np.cos(PI2 * C_MAIN["D30"] * F), "s30": np.sin(PI2 * C_MAIN["D30"] * F),
        "c31": np.cos(PI2 * C_MAIN["D31"] * F), "s31": np.sin(PI2 * C_MAIN["D31"] * F),
    }
    int_cols = {k: L_op(v, 0.0) for k, v in raw_cols.items()}

    ks_all = [
        ("k1", C_MAIN["C39"]), ("k2", C_MAIN["C40"]), ("k3", C_MAIN["C41"]),
        ("k4", C_MAIN["C42"]), ("k5", C_MAIN["C43"]), ("k6", C_MAIN["C44"]),
    ]

    def eval_R(R, k_idxs):
        kl = [ks_all[i] for i in k_idxs]
        def fit_t(tgt, lead):
            Rl = R[np.clip(np.arange(N) + lead, 0, N - 1)]
            cols = [np.ones(N), Rl]
            for _, kv in kl:
                cols.append(np.sin(kv * Rl)); cols.append(np.cos(kv * Rl))
            X = np.column_stack(cols)
            w, _, _, _ = np.linalg.lstsq(X[M_TR], tgt[M_TR], rcond=None)
            pred = X @ w
            return corr(tgt[M_TR], pred[M_TR]), corr(tgt[M_HO], pred[M_HO])
        return (*fit_t(G_enso, 3), *fit_t(G_n34, 0), *fit_t(G_soi, 0))

    full_poly  = ["M", "N", "MN", "M2", "M2N", "M3", "M3N", "M4", "M4N", "N2"]
    cubic_poly = ["M", "N", "MN", "M2", "M2N", "M3", "M3N"]
    quad_poly  = ["M", "N", "MN", "M2", "M2N"]
    lin_poly   = ["M", "N"]
    cos_all = ["c27","s27","c28","s28","c29","s29","c30","s30","c31","s31"]
    cos_2   = ["c27","s27","c31","s31"]
    cos_1   = ["c31","s31"]

    cfgs = [
        ("R0_Full_Poly4+5Cos + NM6",     full_poly  + cos_all, [0,1,2,3,4,5]),
        ("R1_Full_Poly4+5Cos + NM2",     full_poly  + cos_all, [0,1]),
        ("R2_Cubic+5Cos + NM6",          cubic_poly + cos_all, [0,1,2,3,4,5]),
        ("R3_Cubic+5Cos + NM2",          cubic_poly + cos_all, [0,1]),
        ("R4_Cubic+2Cos(18.6,8.85)+NM6", cubic_poly + cos_2,   [0,1,2,3,4,5]),
        ("R5_Cubic+2Cos(18.6,8.85)+NM2", cubic_poly + cos_2,   [0,1]),
        ("R6_Cubic+1Cos(18.6) + NM2",    cubic_poly + cos_1,   [0,1]),
        ("R7_Quad+2Cos + NM2",           quad_poly  + cos_2,   [0,1]),
        ("R8_Quad+1Cos + NM2",           quad_poly  + cos_1,   [0,1]),
        ("R9_Lin(M,N)+1Cos + NM2",       lin_poly   + cos_1,   [0,1]),
    ]

    print("=== R-SPACE LINEAR PROJECTION PRUNING (FITTING L[X_o] -> R_xlsm ON 1882-2000 ONLY) ===")
    print(f"  {'Tier':30s} | {'DOF':>3s} {'r(R)':>7s} {'rmsR':>6s} | {'ENSO TR/HO':>15s} | {'N34  TR/HO':>15s} | {'SOI  TR/HO':>15s}")
    print("  " + "-" * 104)
    out = []
    for lbl, cols_k, k_idxs in cfgs:
        Xr = np.column_stack([int_cols[c] for c in cols_k])
        wo, _, _, _ = np.linalg.lstsq(Xr[M_TR], R_tgt[M_TR], rcond=None)
        R_hat = R_bg + Xr @ wo
        r_r = corr(R_hat, R_xlsm)
        rms_r = float(np.sqrt(np.mean((R_hat - R_xlsm) ** 2)))
        e_tr, e_ho, n_tr, n_ho, s_tr, s_ho = eval_R(R_hat, k_idxs)
        dof = 26 + len(cols_k) + 2 + 3 * len(k_idxs)
        print(f"  {lbl:30s} | {dof:3d} {r_r:+.4f} {rms_r:.4f} | {e_tr:+.4f}/{e_ho:+.4f} | {n_tr:+.4f}/{n_ho:+.4f} | {s_tr:+.4f}/{s_ho:+.4f}")
        out.append({
            "label": lbl, "dof": dof, "nm": len(k_idxs), "r_R": r_r, "rms_R": rms_r,
            "ENSO_TR": e_tr, "ENSO_HO": e_ho, "N34_TR": n_tr, "N34_HO": n_ho, "SOI_TR": s_tr, "SOI_HO": s_ho,
        })

    (BASE / "dof_rspace_pareto.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {BASE / 'dof_rspace_pareto.json'}")


if __name__ == "__main__":
    main()
