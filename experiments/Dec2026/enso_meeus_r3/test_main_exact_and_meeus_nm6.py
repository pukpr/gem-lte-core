#!/usr/bin/env python3
"""
1. Verify exact Ada lt.exe replication of soi_fit.xlsm `main` (ma=1-B8, mp=C8, NM=6, LTE_LEAD=+3).
2. Test analytic TIDES=MEEUS_R3 (zero lookup table, besk=0, ZERO boxcar) on Dec2026/enso.dat
   with LTE_LEAD=+3, HI_ORDER, and greedy/LM 6-winding wavenumber discovery strictly on 1880-2000,
   then verify inside Ada ./lt.exe!
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
MAIN_NPZ = ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_extracted.npz"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())
CLEAN_DAT = BASE / "enso_clean.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def run_ada_exact(name: str, ext_file: Path, lte_lead: int, nm: int, ltep: list,
                  ma: float, mp: float, delB: float, asym: float,
                  imp_bg: float, imp_dc: float, imp_pow: float,
                  fir1: float, fir2: float, hi_amp: float = 0.0,
                  year_pert: float = 0.00803700, idate: float = 1880.25):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(CLEAN_DAT, run_dir / CLEAN_DAT.name)
    if ext_file is not None:
        shutil.copy2(ext_file, run_dir / ext_file.name)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["init"] = 0.0
    p["ma"] = float(ma)
    p["mp"] = float(mp)
    p["delB"] = float(delB)
    p["asym"] = float(asym)
    p["ltep"] = [float(v) for v in ltep[:nm]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "1"',
        f"NM                             {nm}",
        f"YEAR                           {year_pert:.8f}",
        f"DECAY                          48.0",
        f"DTW                            3",
        f"IDATE                          {idate:.4f}",
        f"INIT_DATE                      {idate:.4f}",
        f"STRICT_IDATE                   TRUE",
        f"THRESHOLD_ACTION               CATCHUP",
        f"PART                           FALSE",
        f"FILTER                         0.0",
        f"JERK                           0.0",
        f"LEGS                           1",
        f"LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  {CLEAN_DAT.name}",
        f"TIDES                          MEEUS_R3",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         0.0",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     {imp_bg:.12f}",
        f"IMPULSE_DC                     {imp_dc:.12f}",
        f"IMPULSE_SIN_POW                {imp_pow:.12f}",
        f"INPUT_FIR1                     {fir1:.12f}",
        f"INPUT_FIR2                     {fir2:.12f}",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    1880.2500",
        f"TRAIN_END                      2000.0000",
        f"EXCLUDE                        FALSE",
    ]
    if ext_file is not None:
        lines.append(f"EXT_TIDE_FILE                  {ext_file.name}")
    if abs(hi_amp) > 1e-9:
        lines += [
            f"HI_ORDER_AMP                   {hi_amp:.8f}",
            f"HI_ORDER_K                     0.907859180834375",
            f"HI_ORDER_PHASE                 1.452923057251315",
            f"HI_ORDER_POW                   239.182793721800437",
        ]
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "4", "REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)
    return np.loadtxt(run_dir / "lte_results.csv", delimiter=",")


def eval_arr(label, arr):
    t, mod, obs, man = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    m_tr   = (t >= 1880.25) & (t < 2000.0)
    m_tr50 = (t >= 1950.0)  & (t < 2000.0)
    m_ho   = (t >= 2000.0)  & (t <= 2017.6)
    print(f"  {label:28s} | TR80={corr(obs[m_tr],mod[m_tr]):+.4f} | TR50={corr(obs[m_tr50],mod[m_tr50]):+.4f} | "
          f"HO00={corr(obs[m_ho],mod[m_ho]):+.4f} | ALL={corr(obs,mod):+.4f}")


def main():
    dm = np.load(MAIN_NPZ)
    Fm, Rm, Gm, Tm = dm["F"], dm["R"], dm["G"], dm["T"]
    km = np.isfinite(Fm) & np.isfinite(Rm)
    ext_main_O = BASE / "main_colO.dat"

    k_main_ada = [w[1] / (2.0 * math.pi) for w in MAIN_PARAMS["windings_BCD"]]
    ma_main = 1.0 - float(MAIN_PARAMS["integration_B8"])
    mp_main = float(MAIN_PARAMS["integration_C8"])

    print("=== 1. EXACT ADA REPLICATION OF soi_fit.xlsm `main` (ZERO BOXCAR) ===")
    arr_m1 = run_ada_exact(
        "M1_EXACT_MAIN", ext_main_O, lte_lead=3, nm=6, ltep=k_main_ada,
        ma=ma_main, mp=mp_main,
        delB=float(MAIN_PARAMS["impulsePhase"]), asym=float(MAIN_PARAMS["impulseAmp"]),
        imp_bg=float(MAIN_PARAMS["ImpulseBG"]), imp_dc=0.0, imp_pow=float(MAIN_PARAMS["impulseWidth"]),
        fir1=0.0, fir2=0.0, year_pert=0.00803700,
    )
    ri = np.interp(arr_m1[:, 0], Fm[km], Rm[km])
    ti = np.interp(arr_m1[:, 0], Fm[np.isfinite(Fm)&np.isfinite(Tm)], Tm[np.isfinite(Fm)&np.isfinite(Tm)])
    print(f"  corr(Ada F, main Col R) = {corr(arr_m1[:,3], ri):+.6f}")
    print(f"  corr(Ada Mod, main Col T) = {corr(arr_m1[:,1], ti):+.6f}")
    eval_arr("M1_EXACT_MAIN (EXT Col O)", arr_m1)

    print("\n=== 2. ANALYTIC TIDES=MEEUS_R3 (ZERO BOXCAR) + LTE_LEAD=+3 + HI_ORDER ===")
    for hi in [0.0, 1.5, 2.5, 3.5]:
        nm = f"MEEUS_L3_HI_{hi:.1f}".replace(".", "d")
        arr = run_ada_exact(
            nm, None, lte_lead=3, nm=3, ltep=[1.815718, 22.622887, 6.442751],
            ma=0.0182646280934098, mp=0.0,
            delB=0.871649227409906, asym=6.56642696658348,
            imp_bg=0.815510093711267, imp_dc=0.006999889325622, imp_pow=296.0176965134756,
            fir1=-0.391193827288136, fir2=-0.197052805498931, hi_amp=hi,
        )
        eval_arr(nm, arr)

    # 3. Greedy 6-winding wavenumber discovery on analytic TIDES=MEEUS_R3 manifold F(t+3) strictly on 1880-2000!
    print("\n=== 3. GREEDY 6-WINDING DISCOVERY ON ANALYTIC MEEUS_R3 F(t+3) (TRAIN 1880-2000 ONLY) ===")
    arr_base = np.loadtxt(BASE / "MEEUS_L3_HI_0d0/lte_results.csv", delimiter=",")
    t, obs, F0 = arr_base[:, 0], arr_base[:, 2], arr_base[:, 3]
    # Shift F by LTE_LEAD = +3
    idx = np.clip(np.arange(len(F0)) + 3, 0, len(F0) - 1)
    F = F0[idx]
    m_tr = (t >= 1880.25) & (t < 2000.0)
    m_ho = (t >= 2000.0)  & (t <= 2017.6)

    def design(ks):
        cols = [np.ones_like(F), F]
        for k in ks:
            ang = 2.0 * np.pi * k * F
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
        return np.column_stack(cols)

    def fit_eval(ks):
        X = design(ks)
        w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
        pred = X @ w
        return corr(obs[m_tr], pred[m_tr]), corr(obs[m_ho], pred[m_ho]), pred

    ks = [1.815718, 6.442751, 22.622887]
    r_tr, r_ho, _ = fit_eval(ks)
    print(f"  Start 3 windings: TR80={r_tr:+.4f}, HO00={r_ho:+.4f}")

    # Greedily add up to 6 windings from k in [0.5 .. 350]
    k_grid = np.concatenate([np.linspace(0.5, 40.0, 400), np.linspace(40.5, 350.0, 620)])
    for step in range(3):
        best_k, best_r = None, -1.0
        for kc in k_grid:
            if any(abs(kc - k0) < 0.3 for k0 in ks):
                continue
            rt, _, _ = fit_eval(ks + [kc])
            if rt > best_r:
                best_r = rt; best_k = kc
        ks.append(float(best_k))
        # Fine LM polish on all ks strictly on m_tr
        def resid(kvec):
            X = design(kvec)
            w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
            return obs[m_tr] - X[m_tr] @ w
        opt = least_squares(resid, ks, bounds=(0.2, 400.0), max_nfev=80)
        ks = list(opt.x)
        r_tr, r_ho, _ = fit_eval(ks)
        print(f"  After +{step+1} winding (NM={len(ks)}): TR80={r_tr:+.4f}, HO00={r_ho:+.4f} | k={[round(k,2) for k in ks]}")

    # Verify discovered NM=6 inside Ada ./lt.exe!
    arr_nm6 = run_ada_exact(
        "MEEUS_L3_NM6_OPT", None, lte_lead=3, nm=6, ltep=ks,
        ma=0.0182646280934098, mp=0.0,
        delB=0.871649227409906, asym=6.56642696658348,
        imp_bg=0.815510093711267, imp_dc=0.006999889325622, imp_pow=296.0176965134756,
        fir1=-0.391193827288136, fir2=-0.197052805498931, hi_amp=0.0,
    )
    eval_arr("MEEUS_L3_NM6_OPT (Ada)", arr_nm6)


if __name__ == "__main__":
    main()
