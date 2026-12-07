#!/usr/bin/env python3
"""
Exact Two-Stage #DOF Pruning & Reconciliation for TIDES=MEEUS_MAIN
==================================================================
Stage A: Winding pruning (NM = 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0) on exact R_main(t).
Stage B: Exact linear OLS re-projection of reduced O(M, N) basis onto O_main(t)
         (preventing AR(2) integrator phase drift!), followed by full forward R(t)
         integration and out-of-sample evaluation on enso.dat, nino34.dat, soi_R3_2.dat!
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
    O_xlsm = O_all[i0:i1 + 1]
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

    def integrate_O(O_vec):
        Q = (O_vec + B3) * P_imp
        R = np.empty(N)
        R[0] = r0
        R[1] = B8 * R[0] + Q[1]
        for i in range(2, N):
            R[i] = B8 * R[i - 1] + Q[i] + C8 * R[i - 2]
        return R

    ks_all = [
        ("k1 (16.3)",   C_MAIN["C39"]),
        ("k2 (114.0)",  C_MAIN["C40"]),
        ("k3 (42.9)",   C_MAIN["C41"]),
        ("k4 (343.1)",  C_MAIN["C42"]),
        ("k5 (2045.3)", C_MAIN["C43"]),
        ("k6 (400.4)",  C_MAIN["C44"]),
    ]

    def eval_R(R, k_list):
        def fit_t(tgt, lead):
            Rl = R[np.clip(np.arange(N) + lead, 0, N - 1)]
            cols = [np.ones(N), Rl]
            for _, kv in k_list:
                cols.append(np.sin(kv * Rl)); cols.append(np.cos(kv * Rl))
            X = np.column_stack(cols)
            w, _, _, _ = np.linalg.lstsq(X[M_TR], tgt[M_TR], rcond=None)
            pred = X @ w
            return corr(tgt[M_TR], pred[M_TR]), corr(tgt[M_HO], pred[M_HO])
        e_tr, e_ho = fit_t(G_enso, 3)
        n_tr, n_ho = fit_t(G_n34,  0)
        s_tr, s_ho = fit_t(G_soi,  0)
        return e_tr, e_ho, n_tr, n_ho, s_tr, s_ho

    print("=== STAGE A: EXACT WINDING ABLATION ON MEEUS_MAIN (NM = 6 -> 0, ZERO DRIFT) ===")
    print(f"  {'Winding Subset':26s} | {'NM':>2s} {'DOF':>3s} | {'ENSO TR/HO':>15s} | {'N34  TR/HO':>15s} | {'SOI  TR/HO':>15s}")
    print("  " + "-" * 86)
    stage_a = []
    # Leave-one-out from 6, then progressive greedy drop
    subsets = [
        ("All 6 (k1..k6)",         [0, 1, 2, 3, 4, 5]),
        ("Drop k5 (2045)",         [0, 1, 2, 3, 5]),
        ("Drop k6 (400)",          [0, 1, 2, 3, 4]),
        ("Drop k4 (343)",          [0, 1, 2, 4, 5]),
        ("Drop k3 (43)",           [0, 1, 3, 4, 5]),
        ("Drop k2 (114)",          [0, 2, 3, 4, 5]),
        ("Drop k1 (16)",           [1, 2, 3, 4, 5]),
        ("NM=4 (k1,k2,k3,k4)",     [0, 1, 2, 3]),
        ("NM=3 (k1,k2,k3)",        [0, 1, 2]),
        ("NM=3 (k1,k2,k6)",        [0, 1, 5]),
        ("NM=2 (k1,k2)",           [0, 1]),
        ("NM=1 (k1)",              [0]),
        ("NM=0 (Linear R only)",   []),
    ]
    for lbl, idxs in subsets:
        kl = [ks_all[i] for i in idxs]
        dof = 46 + 2 + 3 * len(kl)  # 46 fixed tidal/imp/AR2 + 2 lin + 3*NM
        e_tr, e_ho, n_tr, n_ho, s_tr, s_ho = eval_R(R_xlsm, kl)
        print(f"  {lbl:26s} | {len(kl):2d} {dof:3d} | {e_tr:+.4f}/{e_ho:+.4f} | {n_tr:+.4f}/{n_ho:+.4f} | {s_tr:+.4f}/{s_ho:+.4f}")
        stage_a.append({"label": lbl, "nm": len(kl), "dof": dof,
                        "ENSO_TR": e_tr, "ENSO_HO": e_ho, "N34_TR": n_tr, "N34_HO": n_ho, "SOI_TR": s_tr, "SOI_HO": s_ho})

    # Stage B: Exact OLS re-projection of reduced O(M, N) bases onto O_xlsm (on M_TR only!)
    print("\n=== STAGE B: EXACT O(M,N) RE-PROJECTION PRUNING (OLS ON 1882-2000 ONLY) ===")
    M2 = M * M; M3 = M2 * M; M4 = M2 * M2
    basis_cols = {
        "M": M, "N": Nv, "MN": M * Nv, "M2": M2, "M2N": M2 * Nv,
        "M3": M3, "M3N": M3 * Nv, "M4": M4, "M4N": M4 * Nv, "N2": Nv * Nv,
        "c27": np.cos(PI2 * C_MAIN["D27"] * F), "s27": np.sin(PI2 * C_MAIN["D27"] * F),
        "c28": np.cos(PI2 * C_MAIN["D28"] * F), "s28": np.sin(PI2 * C_MAIN["D28"] * F),
        "c29": np.cos(PI2 * C_MAIN["D29"] * F), "s29": np.sin(PI2 * C_MAIN["D29"] * F),
        "c30": np.cos(PI2 * C_MAIN["D30"] * F), "s30": np.sin(PI2 * C_MAIN["D30"] * F),
        "c31": np.cos(PI2 * C_MAIN["D31"] * F), "s31": np.sin(PI2 * C_MAIN["D31"] * F),
    }
    full_poly = ["M", "N", "MN", "M2", "M2N", "M3", "M3N", "M4", "M4N", "N2"]
    cubic_poly = ["M", "N", "MN", "M2", "M2N", "M3", "M3N"]
    quad_poly = ["M", "N", "MN", "M2"]
    lin_poly = ["M", "N"]
    cos_all = ["c27","s27","c28","s28","c29","s29","c30","s30","c31","s31"]
    cos_2   = ["c27","s27","c31","s31"]  # only 8.85y perigee + 18.6y nodal
    cos_1   = ["c31","s31"]              # only 18.6y nodal

    o_configs = [
        ("O0_Full_Poly4+5Cos + NM6",   full_poly  + cos_all, [0,1,2,3,4,5]),
        ("O1_Cubic+5Cos + NM6",        cubic_poly + cos_all, [0,1,2,3,4,5]),
        ("O2_Cubic+2Cos(18.6,8.85)+NM6", cubic_poly + cos_2, [0,1,2,3,4,5]),
        ("O3_Quad+2Cos + NM6",         quad_poly  + cos_2,   [0,1,2,3,4,5]),
        ("O4_Cubic+2Cos + NM4",        cubic_poly + cos_2,   [0,1,2,3]),
        ("O5_Cubic+2Cos + NM3",        cubic_poly + cos_2,   [0,1,2]),
        ("O6_Cubic+1Cos(18.6) + NM3",  cubic_poly + cos_1,   [0,1,2]),
        ("O7_Quad+1Cos(18.6) + NM3",   quad_poly  + cos_1,   [0,1,2]),
        ("O8_Quad+2Cos + NM2(k1,k2)",  quad_poly  + cos_2,   [0,1]),
        ("O9_Linear(M,N)+1Cos + NM3",  lin_poly   + cos_1,   [0,1,2]),
    ]
    print(f"  {'Reduced O + NM Tier':30s} | {'DOF':>3s} {'r(O)':>6s} {'r(R)':>6s} | {'ENSO TR/HO':>15s} | {'N34  TR/HO':>15s} | {'SOI  TR/HO':>15s}")
    print("  " + "-" * 102)
    stage_b = []
    # Fixed upstream DOF = 6(stencils) + 5(L) + 8(M/N 4 cosines) + 7(imp+AR2) = 26
    for lbl, cols_k, k_idxs in o_configs:
        Xo = np.column_stack([basis_cols[c] for c in cols_k])
        wo, _, _, _ = np.linalg.lstsq(Xo[M_TR], O_xlsm[M_TR], rcond=None)
        O_hat = Xo @ wo
        R_hat = integrate_O(O_hat)
        kl = [ks_all[i] for i in k_idxs]
        dof = 26 + len(cols_k) + 2 + 3 * len(kl)
        e_tr, e_ho, n_tr, n_ho, s_tr, s_ho = eval_R(R_hat, kl)
        r_o = corr(O_hat, O_xlsm)
        r_r = corr(R_hat, R_xlsm)
        print(f"  {lbl:30s} | {dof:3d} {r_o:+.3f} {r_r:+.3f} | {e_tr:+.4f}/{e_ho:+.4f} | {n_tr:+.4f}/{n_ho:+.4f} | {s_tr:+.4f}/{s_ho:+.4f}")
        stage_b.append({
            "label": lbl, "dof": dof, "nm": len(kl), "n_o_cols": len(cols_k),
            "r_O": r_o, "r_R": r_r,
            "ENSO_TR": e_tr, "ENSO_HO": e_ho, "N34_TR": n_tr, "N34_HO": n_ho, "SOI_TR": s_tr, "SOI_HO": s_ho,
        })

    (BASE / "dof_reconcile_clean.json").write_text(json.dumps({"stage_a": stage_a, "stage_b": stage_b}, indent=2) + "\n")
    print(f"\nSaved {BASE / 'dof_reconcile_clean.json'}")


if __name__ == "__main__":
    main()
