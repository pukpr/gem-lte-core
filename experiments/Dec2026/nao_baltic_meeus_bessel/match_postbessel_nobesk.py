#!/usr/bin/env python3
"""
Can Bessel-Free MEEUS_R3 (besk = 0) Reproduce the Post-Bessel NAO/Baltic Manifold?
==================================================================================
1. Loads the target post-Bessel dLOD manifold F_target(t) from D2_dLOD_Z52_PostBessel_HO2000.
2. Adjusts MEEUS_R3's own parameters (besk = 0 STRICTLY!) via deterministic Trust-Region
   least squares on 1880-2000 to match F_target(t) directly (both via standard MEEUS_R3
   equations and with optional draconic/CW terms).
3. Evaluates the resulting Bessel-free MEEUS_R3 manifold on 2-leg NAO + Baltic MSL
   (baltic_3pt_na.dat) in Ada ./lt.exe (besk = 0 STRICTLY!) for Train 1880-2000 and
   Holdout 2000-2025.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
NB_DIR = ROOT / "nao_baltic_meeus_bessel"
ENSO_OPT = Path("/home/paul/gemini/gem-lte-core/experiments/Feb2026/enso_opt")

# Load target post-Bessel dLOD manifold (from D2_dLOD_Z52_PostBessel_HO2000, leg 1 NAO dates)
d2 = np.loadtxt(NB_DIR / "D2_dLOD_Z52_PostBessel_HO2000/lte_results.1.csv", delimiter=",")
t_f = d2[:, 0]
F_tgt = d2[:, 3]
N = len(t_f)

# Load Meeus Ch. 47 lunar R (km) and Dec (rad) via xlsm_R3_2_extracted.npz (covers 1880..2025+)
xl = np.load(ROOT / "soi_xlsm_equiv/xlsm_R3_2_extracted.npz")
F_xl, I_xl, J_xl = xl["F"], xl["I"], xl["J"]
mo = np.isfinite(F_xl) & np.isfinite(I_xl) & np.isfinite(J_xl)
F_xl, I_xl, J_xl = F_xl[mo], I_xl[mo], J_xl[mo]

dt = float(np.median(np.diff(t_f)))
t_pad = np.concatenate([[t_f[0] - dt], t_f, [t_f[-1] + dt]])
I_pad = np.interp(t_pad, F_xl, I_xl)
J_pad = np.interp(t_pad, F_xl, J_xl)
K_pad = I_pad / 400000.0
E9 = 0.962464665789425
E10 = 0.2551627586257417
Km_pad = K_pad - E9
abs_sinJ = np.abs(np.sin(J_pad)) - E10

PI2 = 2.0 * np.pi
ANG_PER  = PI2 * 0.11298940041325654 * t_f
ANG_NOD  = PI2 * 0.053764832001779284 * t_f
ANG_NOD2 = PI2 * 0.10752966400355857 * t_f
ANG_NMP  = PI2 * 0.05922456841147726 * t_f
ANG_NPP  = PI2 * 0.16675423241503584 * t_f
ANG_MMP  = PI2 * 13.201758974340896 * t_f
ANG_MMM  = PI2 * 13.309288590979019 * t_f
ANG_MT   = PI2 * (365.246243 / 9.132951) * (t_f - 1990.5)  # aliased 127.3-yr arch!

# Start from R^3 (2) baseline params
BASE = {
    "B15": 158.9446, "B16": -244.5033, "B17": 136.8954,
    "B18": 13.3589,  "B19": -1.2245,   "B20": -12.0709,
    "B22": -13.6253, "B23": 0.1554,    "B24": -3.4980, "B25": -2.8173,
    "E7": 0.7710,
    "AE1": 0.0497, "AF1": 2.2825, "AG1": 17.7078, "AH1": -2.4925,
    "AK1": 0.1435, "AL1": 1.5697, "AM1": 5.9242,  "AN1": -1.6784,
    "B27": 0.0656, "C27": -0.9594, "B28": -0.0745, "C28": 1.1132,
    "B29": -0.0835, "C29": 0.4094, "B30": -0.0649, "C30": -2.0017,
    "B31": -0.3441, "C31": 0.2832, "B32": 0.6387,  "C32": 0.0420,
    "B33": -0.2082, "C33": 0.2035, "B34": 0.7629,  "C34": -0.9136,
    "B35": 0.9313,  "C35": 0.5862,
    "B_mt": 0.0, "C_mt": 0.5,
    "B3": 0.8155, "B4": 0.0070, "B5": 6.5664, "B6": 0.50, "B7": 120.0,
    "B8": 0.992, "init": float(F_tgt[0]),
    "scale": 1.0, "offset": 0.0,
}


def eval_O_and_R(p, include_mt=False):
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
         + p["B31"] * np.cos(ANG_NOD + p["C31"]))
    if include_mt:
        O = O + p["B_mt"] * np.cos(ANG_MT + p["C_mt"])

    s_imp = np.abs(np.sin(np.pi * (t_f - p["B6"])))
    pw = np.clip(p["B7"], 2.0, 500.0)
    P = p["B5"] * np.where(s_imp > 1e-12, s_imp ** pw, 0.0)
    Q = (O + p["B3"]) * P + p["B4"]
    R = np.empty(N)
    R[0] = p["init"]
    b8 = np.clip(p["B8"], 0.80, 0.99999)
    for i in range(1, N):
        R[i] = b8 * R[i - 1] + Q[i]
    return O, R


def fit_manifold_match(tag, include_mt=False):
    tr = t_f < 2000.0
    ho = t_f >= 2000.0
    keys = ["B15","B16","B17","B18","B19","B20","B22","B23","B24","B25",
            "E7","AF1","AL1","B27","C27","B28","C28","B29","C29","B30","C30",
            "B31","C31","B32","C32","B33","C33","B34","C34","B35","C35",
            "B3","B4","B5","B6","B7","B8","init"]
    if include_mt:
        keys += ["B_mt", "C_mt"]
    p0 = dict(BASE)
    if include_mt:
        p0["B_mt"] = 0.5
    x0 = np.array([p0[k] for k in keys], dtype=float)
    scales = np.maximum(np.abs(x0), 0.2)
    u0 = x0 / scales
    tgt_tr = F_tgt[tr]
    tgt_std = float(np.std(tgt_tr))

    def resid(u):
        p = dict(p0)
        for k, v in zip(keys, u * scales):
            p[k] = float(v)
        _, R = eval_O_and_R(p, include_mt=include_mt)
        # Optimal affine alignment on train so scale/offset don't block correlation
        A = np.column_stack([R[tr], np.ones(tr.sum())])
        c = np.linalg.lstsq(A, tgt_tr, rcond=None)[0]
        R_al = c[0] * R[tr] + c[1]
        return (R_al - tgt_tr) / tgt_std

    sol = least_squares(resid, u0, method="trf", max_nfev=80, xtol=1e-4, ftol=1e-4)
    p_opt = dict(p0)
    for k, v in zip(keys, sol.x * scales):
        p_opt[k] = float(v)
    O_opt, R_opt = eval_O_and_R(p_opt, include_mt=include_mt)
    # Affine align on train
    A = np.column_stack([R_opt[tr], np.ones(tr.sum())])
    c = np.linalg.lstsq(A, tgt_tr, rcond=None)[0]
    R_al = c[0] * R_opt + c[1]
    cc_tr = float(np.corrcoef(R_al[tr], F_tgt[tr])[0, 1])
    cc_ho = float(np.corrcoef(R_al[ho], F_tgt[ho])[0, 1])
    cc_all = float(np.corrcoef(R_al, F_tgt)[0, 1])
    print(f"[{tag}] Manifold match to Post-Bessel dLOD F_tgt (besk=0!): TR={cc_tr:+.4f}  HO(2000-25)={cc_ho:+.4f}  Full={cc_all:+.4f}", flush=True)
    return p_opt, O_opt, R_opt, R_al, {"cc_man_tr": round(cc_tr, 4), "cc_man_ho": round(cc_ho, 4), "cc_man_all": round(cc_all, 4)}


def eval_in_ada(tag, p_opt, O_opt):
    wd = NB_DIR / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(ROOT / "data/nao.dat", wd / "nao.dat")
    shutil.copy2(ROOT / "data/baltic_3pt_na.dat", wd / "baltic_3pt_na.dat")
    (wd / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  nao.dat\n")
    (wd / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")

    # Write matched Col O (extended to 2026)
    with open(wd / "matched_O.dat", "w") as f:
        for tt, vv in zip(t_f, O_opt):
            f.write(f"{tt:.8f} {vv:.12e}\n")
        for k in range(1, 36):
            f.write(f"{t_f[-1] + k/12.0:.8f} 0.0\n")

    p_nb = json.loads((ROOT / "nao_baltic/lt.exe.p").read_text())
    p_nb["besk"] = 0.0  # STRICTLY NO BESSEL!
    p_nb["ma"] = 1.0 - float(np.clip(p_opt["B8"], 0.80, 0.99999))
    p_nb["mp"] = 0.0
    p_nb["delB"] = float(p_opt["B6"])
    p_nb["asym"] = float(p_opt["B5"])
    p_nb["init"] = float(p_opt["init"])
    p_nb["delA"] = 0.0; p_nb["impA"] = 0.0; p_nb["impB"] = 0.0; p_nb["bg"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(p_nb, indent=2) + "\n")
    for idx in [1, 2]:
        pi = json.loads((ROOT / f"nao_baltic/lt.exe.p.{idx}").read_text())
        pi["besk"] = 0.0
        pi["ma"] = p_nb["ma"]; pi["mp"] = 0.0; pi["delB"] = p_nb["delB"]; pi["asym"] = p_nb["asym"]; pi["init"] = p_nb["init"]
        (wd / f"lt.exe.p.{idx}").write_text(json.dumps(pi, indent=2) + "\n")

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1 1 1"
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
LEGS                           2
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
EXT_TIDE_FILE                  matched_O.dat
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             1
WRIDGE                         0.002
IIR_AR2                        TRUE
IMPULSE_BG                     {p_opt['B3']:.12f}
IMPULSE_DC                     {p_opt['B4']:.12f}
IMPULSE_SIN_POW                {float(np.clip(p_opt['B7'], 2.0, 500.0)):.12f}
TRAIN_START                    1880.0
TRAIN_END                      2000.0
EXCLUDE                        FALSE
"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "4", "MATHIEU_ANN": "TRUE", "LOCK_BESK": "TRUE",
                "REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
                "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
                "REFINE_HARM_SCREEN": "TRUE", "TEST_ONLY": "FALSE", "TIMEOUT": "20"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    res = {}
    for idx, nm in [(1, "NAO"), (2, "BALTIC_NA")]:
        a = np.loadtxt(wd / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
        res[nm] = {
            "Full": round(float(np.corrcoef(mod, obs)[0, 1]), 4),
            "TR":   round(float(np.corrcoef(mod[t < 2000], obs[t < 2000])[0, 1]), 4),
            "HO":   round(float(np.corrcoef(mod[t >= 2000], obs[t >= 2000])[0, 1]), 4),
        }
    res["mean_TR"] = round(float(np.mean([res["NAO"]["TR"], res["BALTIC_NA"]["TR"]])), 4)
    res["mean_HO"] = round(float(np.mean([res["NAO"]["HO"], res["BALTIC_NA"]["HO"]])), 4)
    print(f"  Ada (besk=0!) {tag}: NAO={res['NAO']['TR']:+.3f}/{res['NAO']['HO']:+.3f}  BAL={res['BALTIC_NA']['TR']:+.3f}/{res['BALTIC_NA']['HO']:+.3f}  Mean TR/HO={res['mean_TR']:+.3f}/{res['mean_HO']:+.3f}", flush=True)
    return res


def main():
    out = {}
    for tag, inc_mt in [
        ("NoBesk_MEEUS_R3_Match", False),
        ("NoBesk_MEEUS_R3_Mt_Match", True),
    ]:
        p_opt, O_opt, R_opt, R_al, m_stats = fit_manifold_match(tag, include_mt=inc_mt)
        ada_stats = eval_in_ada(tag, p_opt, O_opt)
        out[tag] = {"manifold_match": m_stats, "ada_eval": ada_stats}

    (NB_DIR / "nobesk_postbessel_match_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved nobesk_postbessel_match_results.json")


if __name__ == "__main__":
    main()
