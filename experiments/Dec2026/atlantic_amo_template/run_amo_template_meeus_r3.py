#!/usr/bin/env python3
"""
AMO-Templated Bessel-Free MEEUS_R3 (besk = 0) -> 3-Leg Atlantic (AMO, NAO, Baltic MSL)
======================================================================================
Stage 1: Fit Bessel-free MEEUS_R3 (T1: pure MEEUS_R3; T2: MEEUS_R3 + Mt 9.133 d)
         directly to AMO (amo.dat) on 1880-2000 so the manifold F(t) aligns with the
         Atlantic ~65-yr multidecadal oscillation without Bessel (besk = 0).
Stage 2: Transfer each AMO-templated Bessel-free manifold into Ada ./lt.exe (besk = 0!)
         on 3-leg Atlantic (AMO, NAO, Baltic MSL baltic_3pt_na.dat), evaluated strictly
         on Train 1880-2000 -> Holdout 2000-2022.5 (both lean modest-winding+CW and
         full nao_baltic NM=3 NH="1 1 1 1 1 1 1" + F9 + MATHIEU_ANN).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
ENSO_OPT = Path("/home/paul/gemini/gem-lte-core/experiments/Feb2026/enso_opt")
OUT_DIR = ROOT / "atlantic_amo_template"

amo = np.loadtxt(ROOT / "data/amo.dat")
t_f = amo[:, 0]
y_amo = amo[:, 1]
N = len(t_f)

# Load Meeus Ch. 47 lunar R (km) and Dec (rad)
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
Km_pad = K_pad - E9

PI2 = 2.0 * np.pi
ANG_PER  = PI2 * 0.11298940041325654 * t_f
ANG_NOD  = PI2 * 0.053764832001779284 * t_f
ANG_NOD2 = PI2 * 0.10752966400355857 * t_f
ANG_NMP  = PI2 * 0.05922456841147726 * t_f
ANG_NPP  = PI2 * 0.16675423241503584 * t_f
ANG_MMP  = PI2 * 13.201758974340896 * t_f
ANG_MMM  = PI2 * 13.309288590979019 * t_f
# Aliased Mt (9.133 d) at YEAR=365.246243 d -> 127.3-yr full / 63.6-yr half-cycle!
ANG_MT   = PI2 * (365.246243 / 9.132951) * (t_f - 1990.5)
# Also 2nd harmonic / 65-yr AMO beat from Mt' (9.1207 d -> 2*0.00786 = 0.0157 cpy -> 63.6 yr!)
ANG_MT2  = PI2 * (365.246243 / 9.120689) * (t_f - 1990.5)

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
    "B_mt": 0.0, "C_mt": 0.0, "B_mt2": 0.0, "C_mt2": 0.0,
    "B3": 0.8155, "B4": 0.0, "B5": 6.5664, "B6": 0.50, "B7": 120.0,
    "B8": 0.994, "init": 0.0,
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
        O = O + p["B_mt"] * np.cos(ANG_MT + p["C_mt"]) + p["B_mt2"] * np.cos(ANG_MT2 + p["C_mt2"])

    s_imp = np.abs(np.sin(np.pi * (t_f - p["B6"])))
    pw = np.clip(p["B7"], 2.0, 500.0)
    P = p["B5"] * np.where(s_imp > 1e-12, s_imp ** pw, 0.0)
    Q = (O + p["B3"]) * P + p["B4"]
    R = np.empty(N)
    R[0] = p["init"]
    b8 = np.clip(p["B8"], 0.85, 0.9999)
    for i in range(1, N):
        R[i] = b8 * R[i - 1] + Q[i]
    return O, R


def fit_amo_template(tag, include_mt=False):
    tr = t_f < 2000.0
    ho = t_f >= 2000.0
    # Smooth AMO slightly (3-yr MA) ONLY as the multidecadal template target on train!
    w37 = np.ones(37) / 37.0
    y_sm = np.convolve(np.pad(y_amo, 18, mode="edge"), w37, mode="valid")
    tgt_tr = y_sm[tr]
    tgt_std = float(np.std(tgt_tr))

    keys = ["B27","C27","B28","C28","B29","C29","B30","C30","B31","C31",
            "B32","C32","B3","B4","B5","B6","B7","B8","init"]
    if include_mt:
        keys += ["B_mt", "C_mt", "B_mt2", "C_mt2"]
    p0 = dict(BASE)
    if include_mt:
        p0["B_mt"] = 0.4
        p0["B_mt2"] = 0.2
    x0 = np.array([p0[k] for k in keys], dtype=float)
    scales = np.maximum(np.abs(x0), 0.2)
    u0 = x0 / scales

    def resid(u):
        p = dict(p0)
        for k, v in zip(keys, u * scales):
            p[k] = float(v)
        _, R = eval_O_and_R(p, include_mt=include_mt)
        # Fit R linearly (+ linear trend) to smoothed AMO on 1880-2000
        A = np.column_stack([R[tr], np.ones(tr.sum())])
        c = np.linalg.lstsq(A, tgt_tr, rcond=None)[0]
        pred_tr = c[0] * R[tr] + c[1]
        # Mild L2 anchor on tidal weights so it doesn't blow up
        pen = 0.05 * (u - u0)
        return np.concatenate([(pred_tr - tgt_tr) / tgt_std, pen])

    sol = least_squares(resid, u0, method="trf", max_nfev=80, xtol=1e-4, ftol=1e-4)
    p_opt = dict(p0)
    for k, v in zip(keys, sol.x * scales):
        p_opt[k] = float(v)
    O_opt, R_opt = eval_O_and_R(p_opt, include_mt=include_mt)
    A = np.column_stack([R_opt[tr], np.ones(tr.sum())])
    c = np.linalg.lstsq(A, tgt_tr, rcond=None)[0]
    R_pred = c[0] * R_opt + c[1]
    cc_tr = float(np.corrcoef(R_pred[tr], y_amo[tr])[0, 1])
    cc_ho = float(np.corrcoef(R_pred[ho], y_amo[ho])[0, 1])
    cc_all = float(np.corrcoef(R_pred, y_amo)[0, 1])
    cc_sm_ho = float(np.corrcoef(R_pred[ho], y_sm[ho])[0, 1])
    print(f"[{tag}] Linear Manifold -> AMO (besk=0!): TR={cc_tr:+.4f}  HO(2000-22)={cc_ho:+.4f} (3yr-sm HO={cc_sm_ho:+.4f})  Full={cc_all:+.4f}", flush=True)
    return p_opt, O_opt, R_opt, {"amo_lin_tr": round(cc_tr, 4), "amo_lin_ho": round(cc_ho, 4), "amo_lin_ho_3yr": round(cc_sm_ho, 4), "amo_lin_all": round(cc_all, 4)}


def run_ada_3leg(tag, p_opt, O_opt, mode="lean"):
    wd = OUT_DIR / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    legs = [
        ("AMO",       ROOT / "data/amo.dat",           "amo.dat"),
        ("NAO",       ROOT / "data/nao.dat",           "nao.dat"),
        ("BALTIC_NA", ROOT / "data/baltic_3pt_na.dat", "baltic_3pt_na.dat"),
    ]
    for idx, (_, src, fname) in enumerate(legs, 1):
        shutil.copy2(src, wd / fname)
        (wd / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {fname}\n")

    with open(wd / "amo_O.dat", "w") as f:
        for tt, vv in zip(t_f, O_opt):
            f.write(f"{tt:.8f} {vv:.12e}\n")
        for k in range(1, 48):
            f.write(f"{t_f[-1] + k/12.0:.8f} 0.0\n")

    p_nb = json.loads((ROOT / "nao_baltic/lt.exe.p").read_text())
    p_nb["besk"] = 0.0  # STRICTLY NO BESSEL!
    p_nb["ma"] = 1.0 - float(np.clip(p_opt["B8"], 0.85, 0.9999))
    p_nb["mp"] = 0.0
    p_nb["delB"] = float(p_opt["B6"])
    p_nb["asym"] = float(p_opt["B5"])
    p_nb["init"] = float(p_opt["init"])
    p_nb["delA"] = 0.0; p_nb["impA"] = 0.0; p_nb["impB"] = 0.0; p_nb["bg"] = 0.0
    p_nb["cw1"] = 0.01; p_nb["cw2"] = 0.01

    if mode == "lean":
        p_nb["ltep"] = [0.30, 0.25]
        p_nb["harm"] = [1.0]
        nm, nh, f9, mathieu, do_ref = 2, '"1"', 0, "FALSE", False
    else:
        p_nb["ltep"] = [0.228, -0.042, -0.200]
        p_nb["harm"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        nm, nh, f9, mathieu, do_ref = 3, '"1 1 1 1 1 1 1"', 1, "TRUE", True

    (wd / "lt.exe.p").write_text(json.dumps(p_nb, indent=2) + "\n")
    for idx in [1, 2, 3]:
        (wd / f"lt.exe.p.{idx}").write_text(json.dumps(p_nb, indent=2) + "\n")

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             {nh}
NM                             {nm}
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
LEGS                           3
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
EXT_TIDE_FILE                  amo_O.dat
DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             {f9}
WRIDGE                         0.01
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
    env.update({"NUMBER_OF_PROCESSORS": "4", "MATHIEU_ANN": mathieu, "LOCK_BESK": "TRUE"})
    if do_ref:
        env.update({"REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
                    "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
                    "REFINE_HARM_SCREEN": "TRUE", "TEST_ONLY": "FALSE", "TIMEOUT": "20"})
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    res = {}
    for idx, (nm_l, _, _) in enumerate(legs, 1):
        a = np.loadtxt(wd / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
        m_tr = t < 2000.0
        m_ho = (t >= 2000.0) & (t <= 2022.5)
        k9 = np.ones(9) / 9.0
        res[nm_l] = {
            "TR": round(float(np.corrcoef(mod[m_tr], obs[m_tr])[0, 1]), 4),
            "HO": round(float(np.corrcoef(mod[m_ho], obs[m_ho])[0, 1]), 4),
            "HO_9mo": round(float(np.corrcoef(np.convolve(mod[m_ho], k9, "valid"), np.convolve(obs[m_ho], k9, "valid"))[0, 1]), 4),
        }
    res["mean3_TR"] = round(float(np.mean([res[k]["TR"] for k in ["AMO", "NAO", "BALTIC_NA"]])), 4)
    res["mean3_HO"] = round(float(np.mean([res[k]["HO"] for k in ["AMO", "NAO", "BALTIC_NA"]])), 4)
    res["nb2_HO"]   = round(float(np.mean([res["NAO"]["HO"], res["BALTIC_NA"]["HO"]])), 4)
    print(f"  Ada ({mode:4s}, besk=0!) {tag:26s}: AMO={res['AMO']['TR']:+.3f}/{res['AMO']['HO']:+.3f}  NAO={res['NAO']['TR']:+.3f}/{res['NAO']['HO']:+.3f}  BAL={res['BALTIC_NA']['TR']:+.3f}/{res['BALTIC_NA']['HO']:+.3f}  | Mean3 HO={res['mean3_HO']:+.3f}, NB2 HO={res['nb2_HO']:+.3f}", flush=True)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "dlod3.dat")

    results = {}
    for t_name, inc_mt in [("T1_MEEUS_R3_AMO", False), ("T2_MEEUS_R3_Mt_AMO", True)]:
        p_opt, O_opt, R_opt, t_stats = fit_amo_template(t_name, include_mt=inc_mt)
        r_lean = run_ada_3leg(f"{t_name}_LeanCW", p_opt, O_opt, mode="lean")
        r_full = run_ada_3leg(f"{t_name}_FullRef", p_opt, O_opt, mode="full")
        results[t_name] = {"template": t_stats, "lean_cw": r_lean, "full_ref": r_full}

    (OUT_DIR / "amo_template_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved amo_template_results.json")


if __name__ == "__main__":
    main()
