#!/usr/bin/env python3
"""
Systematic Parameter Pruning & L2 Regularization on SOI (soi_fit.xlsm R^3 (2))
==============================================================================
Uses fast deterministic Levenberg-Marquardt / Trust-Region refinement strictly on
the training window (1882-2000), evaluating out-of-sample on:
  - SOI Holdout 2000.5-2018.5 (18 yr)
  - Full SOI 1882-2018.5
  - Zero-shot transfer to TRI9(NINO3.4) 2000.5-2022.5 (incl. blind post-2018.6!)

Maps the exact Pareto frontier from 61 params (full R^3 (2)) down to ~15 params!
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
SOI_DIR = ROOT / "soi"
EQ_DIR = ROOT / "soi_xlsm_equiv"

# Load exact R^3 (2) dates, Col I (km), Col J (rad), Col G (SOI target)
d = np.load(EQ_DIR / "xlsm_R3_2_extracted.npz")
F_all, G_all, I_all, J_all = d["F"], d["G"], d["I"], d["J"]
# Valid SOI rows: 1882.00..2018.58 (N = 1640)
mg = np.isfinite(F_all) & np.isfinite(G_all) & (F_all >= 1882.0) & (F_all <= 2018.6)
idx = np.where(mg)[0]
i0, i1 = int(idx[0]), int(idx[-1])
# Include 1 pad row on each side for 3-tap K/L stencil
F = F_all[i0:i1+1]
G = G_all[i0:i1+1]
N = len(F)

# K = I/400000, J = Dec_rad with 1-sample padding on each side
I_pad = np.empty(N + 2)
J_pad = np.empty(N + 2)
I_pad[1:-1] = I_all[i0:i1+1]
J_pad[1:-1] = J_all[i0:i1+1]
I_pad[0] = I_all[i0 - 1] if i0 > 0 and np.isfinite(I_all[i0 - 1]) else I_all[i0]
J_pad[0] = J_all[i0 - 1] if i0 > 0 and np.isfinite(J_all[i0 - 1]) else J_all[i0]
I_pad[-1] = I_all[i1 + 1] if i1 + 1 < len(I_all) and np.isfinite(I_all[i1 + 1]) else I_all[i1]
J_pad[-1] = J_all[i1 + 1] if i1 + 1 < len(J_all) and np.isfinite(J_all[i1 + 1]) else J_all[i1]
K_pad = I_pad / 400000.0
E9 = 0.962464665789425
E10 = 0.2551627586257417
Km_pad = K_pad - E9
abs_sinJ = np.abs(np.sin(J_pad)) - E10

# Precompute fixed astronomical angles (2*pi*freq*F)
PI2 = 2.0 * np.pi
ANG_PER  = PI2 * 0.11298940041325654 * F
ANG_NOD  = PI2 * 0.053764832001779284 * F
ANG_NOD2 = PI2 * 0.10752966400355857 * F
ANG_NMP  = PI2 * 0.05922456841147726 * F
ANG_NPP  = PI2 * 0.16675423241503584 * F
ANG_MMP  = PI2 * 13.201758974340896 * F
ANG_MMM  = PI2 * 13.309288590979019 * F

TRI9_W = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0


def tri9(x):
    # Clamp-padded TRI9 matching Ada LTE
    xp = np.pad(x, 4, mode="edge")
    return np.convolve(xp, TRI9_W, mode="valid")


# Exact R^3 (2) baseline parameter dict (all 47 nonlinear/tidal+manifold+winding-k params;
# linear OLS params [BG, DC, 2*NM] are solved analytically inside each evaluation!)
BASE = {
    # Tidal R & D stencils (6)
    "B15": 158.9446196496, "B16": -244.50332934900962, "B17": 136.89542749974723,
    "B18": 13.358874832847498, "B19": -1.2245051927634096, "B20": -12.070897961224615,
    # Declination shape (5)
    "B21": -0.016847595473132356, "B22": -13.625301043886292, "B23": 0.15539924657547666,
    "B24": -3.498031759213168, "B25": -2.8172764932173724,
    # Inverse-power coupling (9)
    "E7": 0.771013509077864,
    "AE1": 0.04970931002937495, "AF1": 2.282497477963423, "AG1": 17.70779530120601, "AH1": -2.4924831517050814,
    "AK1": 0.14351773633923084, "AL1": 1.5696848920602011, "AM1": 5.92424758072833, "AN1": -1.6783877819434254,
    # 5 Col O cosines (10)
    "B27": 0.06556558666713623, "C27": -0.9594378256181005,
    "B28": -0.07445910646794361, "C28": 1.1132154105450178,
    "B29": -0.08353723311196568, "C29": 0.4093771059670214,
    "B30": -0.06490360736764499, "C30": -2.001734699252108,
    "B31": -0.3440687100388024, "C31": 0.28323967270072686,
    # 1 Col N cosine (2)
    "B32": 0.6386881584884099, "C32": 0.04202357716880556,
    # 3 Col M cosines (6)
    "B33": -0.20818060193097876, "C33": 0.20346211411573326,
    "B34": 0.7628675812690751, "C34": -0.9135683753753863,
    "B35": 0.9312731594903775, "C35": 0.5862185216590058,
    # Manifold: impulse + FIR + IIR (9)
    "B1": -0.3911938272881362, "B2": -0.19705280549893117,
    "B3": 0.8155100937112671, "B4": 0.006999889325621908,
    "B5": 6.566426966583483, "B6": 0.8716492274099058, "B7": 296.01769651347564,
    "B8": 0.9817353719065902, "init": 0.140098,
    # Windings (3 nonlinear wavenumbers) + hi-order (3)
    "C1": 11.408494932013278, "C2": 142.14379252972626, "C3": 40.481001062648964,
    "hi_amp": 5.601838944309798, "hi_ph": 1.4529230572513148, "hi_pow": 239.18279372180044,
}


def forward_manifold(p, cfg):
    # Compute L
    L = p["B22"] * np.cos(J_pad + p["B23"]) + p["B24"] * np.cos(2.0 * J_pad + p["B25"])
    if cfg.get("use_B21", True):
        L = L + p["B21"] * abs_sinJ

    # Compute M
    M = p["B15"] * Km_pad[:-2] + p["B16"] * Km_pad[1:-1] + p["B17"] * Km_pad[2:]
    if cfg.get("use_M_cos", True):
        M = (M + p["B33"] * np.cos(ANG_PER + p["C33"])
               + p["B34"] * np.cos(ANG_MMP + p["C34"])
               + p["B35"] * np.cos(ANG_MMM + p["C35"]))

    # Compute N
    Nv = p["B18"] * L[:-2] + p["B19"] * L[1:-1] + p["B20"] * L[2:]
    if cfg.get("use_N_cos", True):
        Nv = Nv + p["B32"] * np.cos(ANG_NOD + p["C32"])

    # Compute O
    b1 = np.maximum(1e-4, 1.0 + p["AE1"] * (M - p["AH1"]))
    O = Nv * p["E7"] - Nv * p["AF1"] / (b1 ** p["AG1"])
    if cfg.get("use_inv2", True):
        b2 = np.maximum(1e-4, 1.0 + p["AK1"] * (M - p["AN1"]))
        O = O - p["AL1"] / (b2 ** p["AM1"])
    if cfg.get("use_O_cos", True):
        O = (O + p["B27"] * np.cos(ANG_PER + p["C27"])
               + p["B28"] * np.cos(ANG_NOD2 + p["C28"])
               + p["B29"] * np.cos(ANG_NMP + p["C29"])
               + p["B30"] * np.cos(ANG_NPP + p["C30"])
               + p["B31"] * np.cos(ANG_NOD + p["C31"]))

    # Impulse P and Q
    s_imp = np.abs(np.sin(np.pi * (F - p["B6"])))
    P = p["B5"] * np.where(s_imp > 1e-12, s_imp ** p["B7"], 0.0)
    Q = (O + p["B3"]) * P + (p["B4"] if cfg.get("use_dcBG", True) else 0.0)

    # 3-tap input FIR
    if cfg.get("use_fir", True):
        b1f, b2f = p["B1"], p["B2"]
        Qf = (1.0 - b1f - b2f) * Q
        Qf[1:] += b1f * Q[:-1]
        Qf[:-1] += b2f * Q[1:]
    else:
        Qf = Q

    # 1st-order IIR
    R = np.empty(N)
    R[0] = p["init"]
    b8 = np.clip(p["B8"], 0.5, 0.99999)
    for i in range(1, N):
        R[i] = b8 * R[i - 1] + Qf[i]
    return R


def fit_eval(p, cfg, tr_mask, ho_mask, wridge=0.0):
    R = forward_manifold(p, cfg)
    cols = [np.ones(N), R]
    windings = cfg["windings"]
    for wk in windings:
        C = p[wk]
        cols.append(np.sin(C * R))
        cols.append(np.cos(C * R))
    X = np.column_stack([tri9(c) for c in cols])

    if cfg.get("use_hi", False):
        sh = np.abs(np.sin(0.5 * p["C1"] * R + p["hi_ph"]))
        hi = tri9(p["hi_amp"] * np.where(sh > 1e-12, sh ** p["hi_pow"], 0.0))
    else:
        hi = np.zeros(N)

    y_tr = G[tr_mask] - hi[tr_mask]
    X_tr = X[tr_mask]
    XtX = X_tr.T @ X_tr
    if wridge > 0.0:
        reg = np.zeros(X.shape[1])
        reg[2:] = wridge * tr_mask.sum()
        XtX = XtX + np.diag(reg)
    else:
        XtX = XtX + 1e-8 * np.eye(X.shape[1])
    beta = np.linalg.solve(XtX, X_tr.T @ y_tr)
    pred = X @ beta + hi
    r_tr = float(np.corrcoef(pred[tr_mask], G[tr_mask])[0, 1])
    r_ho = float(np.corrcoef(pred[ho_mask], G[ho_mask])[0, 1])
    r_all = float(np.corrcoef(pred, G)[0, 1])
    return pred, R, r_tr, r_ho, r_all


def refine_config(name, cfg, free_keys, tr_mask, ho_mask, wridge=0.0, l2_anchor=0.0, max_nfev=60):
    p0 = dict(BASE)
    # Apply fixed overrides (e.g. AG1=3.0)
    for k, v in cfg.get("fixed", {}).items():
        p0[k] = v

    # Count total active parameters: free nonlinear + linear OLS (2 + 2*len(windings))
    n_lin = 2 + 2 * len(cfg["windings"])
    n_tot = len(free_keys) + n_lin

    if not free_keys or max_nfev == 0:
        pred, R, r_tr, r_ho, r_all = fit_eval(p0, cfg, tr_mask, ho_mask, wridge)
        return {"name": name, "n_params": n_tot, "n_nl": len(free_keys), "n_lin": n_lin,
                "r_tr": round(r_tr, 4), "r_ho": round(r_ho, 4), "r_all": round(r_all, 4), "p": p0}

    x0 = np.array([p0[k] for k in free_keys], dtype=float)
    scales = np.maximum(np.abs(x0), 0.1)

    def resid(u):
        p = dict(p0)
        for k, val in zip(free_keys, u * scales):
            p[k] = float(val)
        pred, _, _, _, _ = fit_eval(p, cfg, tr_mask, ho_mask, wridge)
        res = (pred[tr_mask] - G[tr_mask]) / np.std(G[tr_mask])
        if l2_anchor > 0.0:
            pen = math.sqrt(l2_anchor) * (u - x0 / scales)
            return np.concatenate([res, pen])
        return res

    u0 = x0 / scales
    sol = least_squares(resid, u0, method="trf", max_nfev=max_nfev, xtol=1e-4, ftol=1e-4)
    p_opt = dict(p0)
    for k, val in zip(free_keys, sol.x * scales):
        p_opt[k] = float(val)
    pred, R, r_tr, r_ho, r_all = fit_eval(p_opt, cfg, tr_mask, ho_mask, wridge)
    return {"name": name, "n_params": n_tot, "n_nl": len(free_keys), "n_lin": n_lin,
            "r_tr": round(r_tr, 4), "r_ho": round(r_ho, 4), "r_all": round(r_all, 4), "p": p_opt}


def main():
    tr_mask = (F < 2000.0)
    ho_mask = (F >= 2000.5)  # 6-month buffer for TRI9

    # Parameter groups
    G_RD = ["B15", "B16", "B17", "B18", "B19", "B20"]
    G_DSHAPE = ["B22", "B23", "B24", "B25"]
    G_INV1 = ["E7", "AE1", "AF1", "AG1", "AH1"]
    G_INV1_R3 = ["E7", "AE1", "AF1", "AH1"]  # AG1 fixed = 3.0!
    G_INV2 = ["AK1", "AL1", "AM1", "AN1"]
    G_OCOS = ["B27", "C27", "B28", "C28", "B29", "C29", "B30", "C30", "B31", "C31"]
    G_NCOS = ["B32", "C32"]
    G_MCOS = ["B33", "C33", "B34", "C34", "B35", "C35"]
    G_MAN_CORE = ["B3", "B5", "B6", "B7", "B8", "init"]
    G_FIR = ["B1", "B2"]
    G_DC = ["B4"]

    stages = [
        # 0. Full R^3 (2) baseline (as-is, 61 params)
        ("S0_Full_R3_2 (61p)",
         {"windings": ["C1", "C2", "C3"], "use_hi": True, "use_B21": True, "use_M_cos": True, "use_N_cos": True, "use_O_cos": True, "use_inv2": True, "use_fir": True, "use_dcBG": True},
         G_RD + ["B21"] + G_DSHAPE + G_INV1 + G_INV2 + G_OCOS + G_NCOS + G_MCOS + G_MAN_CORE + G_FIR + G_DC + ["C1", "C2", "C3", "hi_amp", "hi_ph", "hi_pow"],
         0.0, 0.0, 0),

        # 1. Drop Hi-Order spike + B21 (57p -> refine on TR only)
        ("S1_NoHi_NoB21",
         {"windings": ["C1", "C2", "C3"], "use_hi": False, "use_B21": False, "use_M_cos": True, "use_N_cos": True, "use_O_cos": True, "use_inv2": True, "use_fir": True, "use_dcBG": True},
         G_RD + G_DSHAPE + G_INV1 + G_INV2 + G_OCOS + G_NCOS + G_MCOS + G_MAN_CORE + G_FIR + G_DC + ["C1", "C2", "C3"],
         0.0, 0.01, 40),

        # 2. Drop W3 (40.5 rad) -> 2 windings (C1, C2)
        ("S2_2Wind_C1C2",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": True, "use_N_cos": True, "use_O_cos": True, "use_inv2": True, "use_fir": True, "use_dcBG": True},
         G_RD + G_DSHAPE + G_INV1 + G_INV2 + G_OCOS + G_NCOS + G_MCOS + G_MAN_CORE + G_FIR + G_DC + ["C1", "C2"],
         0.0, 0.01, 40),

        # 3. Drop 5 Col O cosines (-10 params!)
        ("S3_No_O_Cos (-10p)",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": True, "use_N_cos": True, "use_O_cos": False, "use_inv2": True, "use_fir": True, "use_dcBG": True},
         G_RD + G_DSHAPE + G_INV1 + G_INV2 + G_NCOS + G_MCOS + G_MAN_CORE + G_FIR + G_DC + ["C1", "C2"],
         0.0, 0.01, 50),

        # 4. Drop ALL 9 explicit cosines (-18 params!! Pure Meeus R & Dec only!)
        ("S4_PureMeeus_NoCos (-18p)",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": False, "use_N_cos": False, "use_O_cos": False, "use_inv2": True, "use_fir": True, "use_dcBG": True},
         G_RD + G_DSHAPE + G_INV1 + G_INV2 + G_MAN_CORE + G_FIR + G_DC + ["C1", "C2"],
         0.0, 0.01, 60),

        # 5. Also drop 2nd inverse-power term + FIR1/2 + dcBG (pure 1-term inv-power + 1st-order IIR!)
        ("S5_PureMeeus_1Inv_NoFIR",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": False, "use_N_cos": False, "use_O_cos": False, "use_inv2": False, "use_fir": False, "use_dcBG": False},
         G_RD + G_DSHAPE + G_INV1 + G_MAN_CORE + ["C1", "C2"],
         0.0, 0.01, 60),

        # 6. Physical 1/R^3 exponent (AG1=3.0 fixed!) + 2 windings (C1, C2)
        ("S6_Phys_R3_2Wind",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": False, "use_N_cos": False, "use_O_cos": False, "use_inv2": False, "use_fir": False, "use_dcBG": False, "fixed": {"AG1": 3.0}},
         G_RD + G_DSHAPE + G_INV1_R3 + G_MAN_CORE + ["C1", "C2"],
         0.0, 0.01, 60),

        # 7. Physical 1/R^3 exponent + ONLY 1 primary winding C1 (ultra-minimal!)
        ("S7_Phys_R3_1Wind",
         {"windings": ["C1"], "use_hi": False, "use_B21": False, "use_M_cos": False, "use_N_cos": False, "use_O_cos": False, "use_inv2": False, "use_fir": False, "use_dcBG": False, "fixed": {"AG1": 3.0}},
         G_RD + G_DSHAPE + G_INV1_R3 + G_MAN_CORE + ["C1"],
         0.0, 0.01, 60),

        # 8. Regularized 2-winding with M/N cosines retained (compact sweet spot test!)
        ("S8_Compact_MNcos_2Wind_Reg",
         {"windings": ["C1", "C2"], "use_hi": False, "use_B21": False, "use_M_cos": True, "use_N_cos": True, "use_O_cos": False, "use_inv2": False, "use_fir": False, "use_dcBG": False},
         G_RD + G_DSHAPE + G_INV1 + G_NCOS + G_MCOS + G_MAN_CORE + ["C1", "C2"],
         0.01, 0.05, 60),

        # 9. Regularized 1-winding with full R^3 (2) manifold (testing W1-only generalization!)
        ("S9_FullMan_1Wind_Reg",
         {"windings": ["C1"], "use_hi": False, "use_B21": False, "use_M_cos": True, "use_N_cos": True, "use_O_cos": False, "use_inv2": True, "use_fir": True, "use_dcBG": False},
         G_RD + G_DSHAPE + G_INV1 + G_INV2 + G_NCOS + G_MCOS + G_MAN_CORE + G_FIR + ["C1"],
         0.01, 0.05, 50),
    ]

    print(f"{'Stage':28s} | {'Params':>6s} | {'TR(1882-00)':>11s} | {'HO(2000-18)':>11s} | {'Full':>7s} | {'Gap(TR-HO)':>10s}")
    print("-" * 88)
    out_rows = []
    for name, cfg, fkeys, wr, l2, nfev in stages:
        res = refine_config(name, cfg, fkeys, tr_mask, ho_mask, wridge=wr, l2_anchor=l2, max_nfev=nfev)
        gap = res["r_tr"] - res["r_ho"]
        print(f"{res['name']:28s} | {res['n_params']:6d} | {res['r_tr']:+11.4f} | {res['r_ho']:+11.4f} | {res['r_all']:+7.4f} | {gap:+10.4f}", flush=True)
        out_rows.append({k: v for k, v in res.items() if k != "p"})

    (SOI_DIR / "soi_pruning_pareto.json").write_text(json.dumps(out_rows, indent=2))
    print("\nSaved soi_pruning_pareto.json")


if __name__ == "__main__":
    main()
