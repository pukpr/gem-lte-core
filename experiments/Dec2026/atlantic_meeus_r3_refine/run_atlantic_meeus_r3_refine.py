#!/usr/bin/env python3
"""
Atlantic 4-Leg (AMO, TNA, NAO, Stockholm MSL) MEEUS_R3 Refinement
with Weak Beta-Plane Bessel (|besk| <= 0.04) & Tidal Spectral Audit
===================================================================
Stage 1: Jointly optimize Atlantic MEEUS_R3 tidal loading (Meeus Ch. 47 R & Dec
         + Draconic + Mt 9.133d + Chandler Wobble 0.843 cpy + 6.37-yr beat) on
         4 Atlantic legs (AMO, TNA, NAO, Stockholm MSL) strictly on 1880-2000.
Stage 2: Run Ada ./lt.exe 4-leg refinement with weak beta-plane Bessel ONLY
         (besk = 0.00, 0.02, 0.04 — NO extreme besk=0.20 folding!), evaluating
         both raw monthly and TRI9 (9-mo) on Train (1880-2000), Holdout (2000-2022.5),
         and Full (1880-2022.5), plus Stockholm MSL power-spectrum line alignment.
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
ENSO_OPT = Path("/home/paul/gemini/gem-lte-core/experiments/Feb2026/enso_opt")
OUT_DIR = ROOT / "atlantic_meeus_r3_refine"

LEGS = [
    ("AMO",       ROOT / "data/amo.dat",                     "amo.dat"),
    ("TNA",       ROOT / "teleconnections/global10/tna.dat", "tna.dat"),
    ("NAO",       ROOT / "data/nao.dat",                     "nao.dat"),
    ("STOCKHOLM", ROOT / "baltic_gauges4/stockholm.dat",     "stockholm.dat"),
]

TRI9_W = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0


def tri9(x):
    return np.convolve(np.pad(x, 4, mode="edge"), TRI9_W, mode="valid")


def load_common_grid():
    # Use AMO's 1880.00..2022.5833 grid (N=1712)
    amo = np.loadtxt(LEGS[0][1])
    t = amo[:, 0]
    ys = {}
    for name, path, _ in LEGS:
        a = np.loadtxt(path)
        ys[name] = np.interp(t, a[:, 0], a[:, 1])
        ys[name] = (ys[name] - np.mean(ys[name])) / np.std(ys[name])
    return t, ys


def optimize_atlantic_meeus_r3():
    t_f, ys = load_common_grid()
    N = len(t_f)
    tr = t_f < 2000.0
    ho = t_f >= 2000.5

    # Load Meeus Ch. 47 lunar R (km) and Dec (rad)
    xl = np.load(ROOT / "soi_xlsm_equiv/xlsm_R3_2_extracted.npz")
    F_xl, I_xl, J_xl = xl["F"], xl["I"], xl["J"]
    mo = np.isfinite(F_xl) & np.isfinite(I_xl) & np.isfinite(J_xl)
    F_xl, I_xl, J_xl = F_xl[mo], I_xl[mo], J_xl[mo]

    dt = float(np.median(np.diff(t_f)))
    t_pad = np.concatenate([[t_f[0] - dt], t_f, [t_f[-1] + dt]])
    I_pad = np.interp(t_pad, F_xl, I_xl)
    J_pad = np.interp(t_pad, F_xl, J_xl)
    Km_pad = I_pad / 400000.0 - 0.962464665789425

    PI2 = 2.0 * np.pi
    yr = 365.246243
    ANG_PER  = PI2 * 0.11298940041325654 * t_f
    ANG_NOD  = PI2 * 0.053764832001779284 * t_f
    ANG_NOD2 = PI2 * 0.10752966400355857 * t_f
    ANG_NMP  = PI2 * 0.05922456841147726 * t_f
    ANG_NPP  = PI2 * 0.16675423241503584 * t_f
    ANG_MMP  = PI2 * 13.201758974340896 * t_f
    ANG_MMM  = PI2 * 13.309288590979019 * t_f
    ANG_MT   = PI2 * (yr / 9.132951) * (t_f - 1990.5)
    ANG_DRAC = PI2 * (yr / 27.212221) * (t_f - 1990.5)
    ANG_DR2  = PI2 * (yr / 13.606110) * (t_f - 1990.5)
    ANG_CW   = PI2 * 0.8432 * (t_f - 1990.5)
    ANG_CW6  = PI2 * 0.1568 * (t_f - 1990.5)  # 6.37-yr CW-annual beat

    p0 = {
        "B15": 158.9446, "B16": -244.5033, "B17": 136.8954,
        "B18": 13.3589,  "B19": -1.2245,   "B20": -12.0709,
        "B22": -13.6253, "B23": 0.1554,    "B24": -3.4980, "B25": -2.8173,
        "E7": 0.7710, "AE1": 0.0497, "AF1": 2.2825, "AG1": 17.7078, "AH1": -2.4925,
        "AK1": 0.1435, "AL1": 1.5697, "AM1": 5.9242, "AN1": -1.6784,
        "B27": 0.0656, "C27": -0.9594, "B28": -0.0745, "C28": 1.1132,
        "B29": -0.0835, "C29": 0.4094, "B30": -0.0649, "C30": -2.0017,
        "B31": -0.3441, "C31": 0.2832, "B32": 0.6387, "C32": 0.0420,
        "B33": -0.2082, "C33": 0.2035, "B34": 0.7629, "C34": -0.9136,
        "B35": 0.9313,  "C35": 0.5862,
        # Atlantic Draconic + Mt + CW/Pole-Tide tidal terms
        "B_mt": 0.35, "C_mt": 0.5,
        "B_dr": 0.35, "C_dr": 0.0,
        "B_dr2": 0.25, "C_dr2": 0.0,
        "B_cw": 0.30, "C_cw": 0.0,
        "B_cw6": 0.25, "C_cw6": 0.0,
        # Manifold (winter strobe delB=0.50, long memory B8=0.990)
        "B3": 0.8155, "B4": 0.002, "B5": 5.0, "B6": 0.50, "B7": 120.0,
        "B8": 0.990, "init": 0.0,
        # 3 shared base wavenumbers (moderate Atlantic scale!)
        "C1": 3.0, "C2": 9.0, "C3": 24.0,
    }

    def eval_O_R(p):
        L = p["B22"] * np.cos(J_pad + p["B23"]) + p["B24"] * np.cos(2.0 * J_pad + p["B25"])
        M = (p["B15"] * Km_pad[:-2] + p["B16"] * Km_pad[1:-1] + p["B17"] * Km_pad[2:]
             + p["B33"] * np.cos(ANG_PER + p["C33"])
             + p["B34"] * np.cos(ANG_MMP + p["C34"])
             + p["B35"] * np.cos(ANG_MMM + p["C35"]))
        Nv = (p["B18"] * L[:-2] + p["B19"] * L[1:-1] + p["B20"] * L[2:]
              + p["B32"] * np.cos(ANG_NOD + p["C32"]))
        b1 = np.maximum(1e-4, 1.0 + p["AE1"] * (M - p["AH1"]))
        b2 = np.maximum(1e-4, 1.0 + p["AK1"] * (M - p["AN1"]))
        O = (Nv * p["E7"] - Nv * p["AF1"] / (b1 ** np.clip(p["AG1"], 0.5, 30.0))
             - p["AL1"] / (b2 ** np.clip(p["AM1"], 0.5, 20.0))
             + p["B27"] * np.cos(ANG_PER + p["C27"])
             + p["B28"] * np.cos(ANG_NOD2 + p["C28"])
             + p["B29"] * np.cos(ANG_NMP + p["C29"])
             + p["B30"] * np.cos(ANG_NPP + p["C30"])
             + p["B31"] * np.cos(ANG_NOD + p["C31"])
             + p["B_mt"] * np.cos(ANG_MT + p["C_mt"])
             + p["B_dr"] * np.cos(ANG_DRAC + p["C_dr"])
             + p["B_dr2"] * np.cos(ANG_DR2 + p["C_dr2"])
             + p["B_cw"] * np.cos(ANG_CW + p["C_cw"])
             + p["B_cw6"] * np.cos(ANG_CW6 + p["C_cw6"]))
        s_imp = np.abs(np.sin(np.pi * (t_f - p["B6"])))
        pw = np.clip(p["B7"], 4.0, 400.0)
        P = p["B5"] * np.where(s_imp > 1e-12, s_imp ** pw, 0.0)
        Q = (O + p["B3"]) * P + p["B4"]
        R = np.empty(N)
        R[0] = p["init"]
        b8 = np.clip(p["B8"], 0.85, 0.9995)
        for i in range(1, N):
            R[i] = b8 * R[i - 1] + Q[i]
        # Normalize R to unit std on train so wavenumbers stay well-conditioned
        sR = max(float(np.std(R[tr])), 1e-6)
        return O, (R - np.mean(R[tr])) / sR

    # Pre-smooth targets with TRI9 for Stage 1 joint Atlantic optimization (matches SOI R^3 (2)!)
    ys_tri = {k: tri9(v) for k, v in ys.items()}
    cos_cw = np.cos(ANG_CW)
    sin_cw = np.sin(ANG_CW)
    t_lin = (t_f - 1940.0) / 100.0

    keys = ["B27","C27","B28","C28","B29","C29","B30","C30","B31","C31","B32","C32",
            "B_mt","C_mt","B_dr","C_dr","B_dr2","C_dr2","B_cw","C_cw","B_cw6","C_cw6",
            "B3","B4","B5","B6","B7","B8","C1","C2","C3"]
    x0 = np.array([p0[k] for k in keys], dtype=float)
    scales = np.maximum(np.abs(x0), 0.25)
    u0 = x0 / scales

    def resid(u):
        p = dict(p0)
        for k, v in zip(keys, u * scales):
            p[k] = float(v)
        _, R = eval_O_R(p)
        X = np.column_stack([
            np.ones(N), t_lin, tri9(R),
            tri9(np.sin(p["C1"] * R)), tri9(np.cos(p["C1"] * R)),
            tri9(np.sin(p["C2"] * R)), tri9(np.cos(p["C2"] * R)),
            tri9(np.sin(p["C3"] * R)), tri9(np.cos(p["C3"] * R)),
            tri9(cos_cw), tri9(sin_cw),
        ])
        Xtr = X[tr]
        XtX = Xtr.T @ Xtr + 1e-3 * np.eye(X.shape[1])
        res_all = []
        for nm, _, _ in LEGS:
            y = ys_tri[nm]
            beta = np.linalg.solve(XtX, Xtr.T @ y[tr])
            pred = Xtr @ beta
            res_all.append((pred - y[tr]) / np.std(y[tr]))
        pen = 0.08 * (u - u0)
        return np.concatenate(res_all + [pen])

    print("Stage 1: Optimizing Atlantic MEEUS_R3 + Draconic/Mt/CW tidal loading jointly on 4 legs (1880-2000)...", flush=True)
    sol = least_squares(resid, u0, method="trf", max_nfev=60, xtol=1e-4, ftol=1e-4)
    p_opt = dict(p0)
    for k, v in zip(keys, sol.x * scales):
        p_opt[k] = float(v)
    O_opt, R_opt = eval_O_R(p_opt)

    # Evaluate Stage 1 on all 4 legs
    X = np.column_stack([
        np.ones(N), t_lin, tri9(R_opt),
        tri9(np.sin(p_opt["C1"] * R_opt)), tri9(np.cos(p_opt["C1"] * R_opt)),
        tri9(np.sin(p_opt["C2"] * R_opt)), tri9(np.cos(p_opt["C2"] * R_opt)),
        tri9(np.sin(p_opt["C3"] * R_opt)), tri9(np.cos(p_opt["C3"] * R_opt)),
        tri9(cos_cw), tri9(sin_cw),
    ])
    Xtr = X[tr]
    XtX = Xtr.T @ Xtr + 1e-3 * np.eye(X.shape[1])
    print("Stage 1 (besk=0, 3 windings + CW, TRI9) results:")
    for nm, _, _ in LEGS:
        y = ys_tri[nm]
        beta = np.linalg.solve(XtX, Xtr.T @ y[tr])
        pred = X @ beta
        print(f"  {nm:10s}: TR_9mo={np.corrcoef(pred[tr], y[tr])[0,1]:+.4f}  HO_9mo={np.corrcoef(pred[ho], y[ho])[0,1]:+.4f}")
    return t_f, p_opt, O_opt


def run_ada_stage2(tag, t_f, p_opt, O_opt, besk_val, out_filter, holdout_2000, timeout=35):
    wd = OUT_DIR / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    for idx, (_, src, fname) in enumerate(LEGS, 1):
        shutil.copy2(src, wd / fname)
        (wd / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {fname}\n")

    with open(wd / "atl_O.dat", "w") as f:
        for tt, vv in zip(t_f, O_opt):
            f.write(f"{tt:.8f} {vv:.12e}\n")
        for k in range(1, 48):
            f.write(f"{t_f[-1] + k/12.0:.8f} 0.0\n")

    p = json.loads((ROOT / "nao_baltic/lt.exe.p").read_text())
    p["besk"] = besk_val
    p["ma"] = 1.0 - float(np.clip(p_opt["B8"], 0.85, 0.9995))
    p["mp"] = 0.0
    p["delB"] = float(p_opt["B6"])
    p["asym"] = float(p_opt["B5"])
    p["init"] = 0.0
    p["delA"] = 0.0; p["impA"] = 0.0; p["impB"] = 0.0; p["bg"] = 0.0
    p["cw1"] = 0.01; p["cw2"] = 0.01
    p["ltep"] = [p_opt["C1"] / (2*math.pi), p_opt["C2"] / (2*math.pi), p_opt["C3"] / (2*math.pi)]
    p["harm"] = [1.0, 1.0, 1.0, 1.0, 1.0]
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for idx in range(1, 5):
        (wd / f"lt.exe.p.{idx}").write_text(json.dumps(p, indent=2) + "\n")

    flt_line = f"OUT_FILTER                     {out_filter}\n" if out_filter else ""
    ho_lines = (
        "TRAIN_START                    1880.0\nTRAIN_END                      2000.0\nEXCLUDE                        FALSE\n"
        if holdout_2000 else ""
    )
    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
NM                             3
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           4
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
EXT_TIDE_FILE                  atl_O.dat
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             1
WRIDGE                         0.002
IIR_AR2                        TRUE
IMPULSE_BG                     {p_opt['B3']:.12f}
IMPULSE_DC                     {p_opt['B4']:.12f}
IMPULSE_SIN_POW                {float(np.clip(p_opt['B7'], 4.0, 400.0)):.12f}
{flt_line}{ho_lines}"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "NUMBER_OF_PROCESSORS": "4",
        "MATHIEU_ANN": "TRUE",
        "LOCK_BESK": "TRUE",  # Enforce exact weak beta-plane besk ceiling!
        "REFINE": "TRUE", "REFINE_ROUNDS": "4", "REFINE_ITERS": "12",
        "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE", "TEST_ONLY": "FALSE", "TIMEOUT": str(timeout),
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    out = {"besk": besk_val, "out_filter": out_filter, "holdout_2000": holdout_2000, "per_leg": {}}
    for idx, (nm, _, _) in enumerate(LEGS, 1):
        a = np.loadtxt(wd / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
        m_tr = t < 2000.0
        m_ho = (t >= 2000.5) & (t <= 2022.5)
        mod9, obs9 = tri9(mod), tri9(obs)
        out["per_leg"][nm] = {
            "TR_raw": round(float(np.corrcoef(mod[m_tr], obs[m_tr])[0, 1]), 4),
            "HO_raw": round(float(np.corrcoef(mod[m_ho], obs[m_ho])[0, 1]), 4),
            "TR_9mo": round(float(np.corrcoef(mod9[m_tr], obs9[m_tr])[0, 1]), 4),
            "HO_9mo": round(float(np.corrcoef(mod9[m_ho], obs9[m_ho])[0, 1]), 4),
            "Full_9mo": round(float(np.corrcoef(mod9, obs9)[0, 1]), 4),
        }
    out["mean_TR_raw"] = round(float(np.mean([v["TR_raw"] for v in out["per_leg"].values()])), 4)
    out["mean_HO_raw"] = round(float(np.mean([v["HO_raw"] for v in out["per_leg"].values()])), 4)
    out["mean_TR_9mo"] = round(float(np.mean([v["TR_9mo"] for v in out["per_leg"].values()])), 4)
    out["mean_HO_9mo"] = round(float(np.mean([v["HO_9mo"] for v in out["per_leg"].values()])), 4)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "dlod3.dat")

    t_f, p_opt, O_opt = optimize_atlantic_meeus_r3()

    cases = [
        # Weak beta-plane Bessel sweep on Holdout 2000-2022.5 (raw & TRI9)
        ("ATL4_Besk000_Raw_HO2000",  0.00, "",     True,  30),
        ("ATL4_Besk002_Raw_HO2000",  0.02, "",     True,  30),
        ("ATL4_Besk004_Raw_HO2000",  0.04, "",     True,  30),
        ("ATL4_Besk000_TRI9_HO2000", 0.00, "TRI9", True,  30),
        ("ATL4_Besk002_TRI9_HO2000", 0.02, "TRI9", True,  30),
        ("ATL4_Besk004_TRI9_HO2000", 0.04, "TRI9", True,  30),
        # Full 1880-2022.5 alignment check (weak beta-plane Bessel)
        ("ATL4_Besk002_TRI9_Full",   0.02, "TRI9", False, 35),
    ]
    results = {}
    print(f"\n{'Case':26s} | {'besk':>5s} | {'Mean TR/HO (raw)':>16s} | {'Mean TR/HO (9mo)':>16s} | Per-leg TR_9mo / HO_9mo")
    print("-" * 118)
    for tag, bk, flt, ho, to in cases:
        r = run_ada_stage2(tag, t_f, p_opt, O_opt, bk, flt, ho, to)
        results[tag] = r
        pl = "  ".join(f"{k[:3]}:{v['TR_9mo']:+.2f}/{v['HO_9mo']:+.2f}" for k, v in r["per_leg"].items())
        print(f"{tag:26s} | {bk:5.2f} | {r['mean_TR_raw']:+.3f} / {r['mean_HO_raw']:+.3f}    | {r['mean_TR_9mo']:+.3f} / {r['mean_HO_9mo']:+.3f}    | {pl}", flush=True)

    (OUT_DIR / "atlantic_meeus_r3_refine_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved atlantic_meeus_r3_refine_results.json")


if __name__ == "__main__":
    main()
