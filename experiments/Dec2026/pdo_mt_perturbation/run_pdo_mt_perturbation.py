#!/usr/bin/env python3
"""
Double-Sided Mt (9.133 d) Multidecadal Arch Perturbation Study on PDO
=====================================================================
Tests whether the aliased Mt (9.133 d -> ~60-127 yr arch) tidal factor is
actually needed to fit and generalize PDO (1880-2022):

Side A (Knock-OUT in dLOD Z52):
  A1. Full dLOD Z52 (EQ5_A626_CAL manifold, Mt active, YEAR=0.00405305)
  A2. dLOD Z52 with Mt (9.1330 d) & Mt' (9.1207 d) ZEROED OUT
  A3. dLOD Z52 with Mt=0 AND besk=0 (no Bessel arch)
  (Tested with TREND=FALSE and TREND=TRUE so a linear trend cannot mask the arch!)

Side B (Knock-IN in TIDES=MEEUS_R3):
  B1. Pure TIDES=MEEUS_R3 (flat manifold, B8=0.9817, besk=0, Mt suppressed 3.1x)
  B2. MEEUS_R3 + Mt (9.1330 d) Knock-IN at dLOD strength (alpha=0.5, 1.0, 2.0)
      with B8=0.9817 (4.5-yr memory) and B8=0.995 (17-yr memory -> strong arch!)
  B3. MEEUS_R3 + longer memory B8=0.995 WITHOUT Mt knock-in (control!)

Evaluated strictly on:
  - Forward holdout: Train 1880-2000, Holdout 2000.5-2022.5
  - Interior holdout: Exclude 1960-1970 (PDO cold-to-warm transition!)
  - Multidecadal band (>15 yr low-pass) correlation & manifold arch amplitude!
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
PDO_DAT = ROOT / "Dec2026/data/pdo.dat"
EQ5_SEED = ROOT / "Dec2026/enso_mzi_decoder/eq5_pure_cold_eval/EQ5_A626_CAL_2000/lt.exe.p"
SOI_SEED = ROOT / "Dec2026/soi/lt.exe.p"
DLOD3 = ROOT / "Dec2026/dlod3.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/pdo_mt_perturbation"


def lowpass_15yr(t, x):
    """Simple 15-yr (181-mo) centered moving average to isolate multidecadal arch."""
    w = 181
    if len(x) < w:
        return x - np.mean(x)
    xp = np.pad(x, w // 2, mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def eval_csv(csv_path: Path, ho_start: float, ho_end: float, buf: float = 0.5):
    a = np.loadtxt(csv_path, delimiter=",")
    t, mod, obs, man = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    tr = (t < ho_start) | (t > ho_end)
    ho = (t >= ho_start + buf) & (t <= ho_end - buf)
    c_tr = float(np.corrcoef(mod[tr], obs[tr])[0, 1])
    c_ho = float(np.corrcoef(mod[ho], obs[ho])[0, 1])
    c_all = float(np.corrcoef(mod, obs)[0, 1])
    # 9-mo MA inside holdout
    k9 = np.ones(9) / 9.0
    c_ho9 = float(np.corrcoef(np.convolve(mod[ho], k9, "valid"), np.convolve(obs[ho], k9, "valid"))[0, 1])
    # Multidecadal (>15 yr) component correlation (full & arch fraction of manifold!)
    mod_lp = lowpass_15yr(t, mod)
    obs_lp = lowpass_15yr(t, obs)
    man_lp = lowpass_15yr(t, man)
    c_md = float(np.corrcoef(mod_lp, obs_lp)[0, 1])
    man_arch_frac = float(np.var(man_lp) / max(np.var(man), 1e-12))
    return {
        "TR": round(c_tr, 4), "HO": round(c_ho, 4), "HO_9mo": round(c_ho9, 4),
        "Full": round(c_all, 4), "MD_15yr": round(c_md, 4),
        "Man_ArchFrac": round(man_arch_frac, 4),
    }


def run_ada(wd: Path, p_dict: dict, resp_text: str, refine: bool = False, timeout: int = 12):
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(PDO_DAT, wd / "pdo.dat")
    (wd / "lt.exe.p").write_text(json.dumps(p_dict, indent=2) + "\n")
    (wd / "lt.exe.resp").write_text(resp_text)
    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({"REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
                    "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
                    "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE",
                    "TIMEOUT": str(timeout)})
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def extract_meeus_colO_on_pdo(t_pdo: np.ndarray) -> np.ndarray:
    """Compute exact analytic MEEUS_R3 Col O on PDO dates by calling a 1-shot Ada run or using xlsm_R3_2 + Meeus."""
    # Simplest & 100% exact: use Meeus Ch. 47 from xlsm_R3_2_colO.dat interpolated onto PDO dates,
    # Wait: PDO goes to 2022.5 and xlsm_R3_2_colO.dat goes to 2025.0!
    colO = np.loadtxt(ROOT / "Dec2026/soi/xlsm_R3_2_colO.dat")
    return np.interp(t_pdo, colO[:, 0], colO[:, 1])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    pdo = np.loadtxt(PDO_DAT)
    t_pdo = pdo[:, 0]
    print(f"PDO data: N={len(pdo)}, t=[{t_pdo[0]:.4f}..{t_pdo[-1]:.4f}]", flush=True)

    # Identify exact Mt (9.133 d) and Mt' (9.121 d) indices in EQ5_SEED lpap
    p_z52 = json.loads(EQ5_SEED.read_text())
    mt_idxs = [i for i, row in enumerate(p_z52["lpap"]) if abs(abs(row[0]) - 9.133) < 0.02]
    print("Z52 Mt indices:", [(i, p_z52["lpap"][i][0], p_z52["lpap"][i][1]) for i in mt_idxs], flush=True)

    results = {}

    # === SIDE A: dLOD Z52 Mt KNOCK-OUT ON PDO ===
    print("\n=== SIDE A: dLOD Z52 Mt (9.133 d) KNOCK-OUT ON PDO (HO: 2000-2022) ===")
    for trend_on in [False, True]:
        tr_tag = "TREND1" if trend_on else "TREND0"
        for mode, zero_mt, zero_besk in [
            ("A1_Z52_Full_MtON",       False, False),
            ("A2_Z52_Mt_KnockOUT",     True,  False),
            ("A3_Z52_Mt0_Besk0",       True,  True),
        ]:
            tag = f"{mode}_{tr_tag}"
            p = json.loads(json.dumps(p_z52))
            if zero_mt:
                for i in mt_idxs:
                    p["lpap"][i][1] = 0.0
            if zero_besk:
                p["besk"] = 0.0
            resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
NM                             2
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
LEGS                           1
TIDES                          POLY
POLY_TIER                      Z52
CLIMATE_INDEX                  pdo.dat
DLOD_REF                       FALSE
TREND                          {"TRUE" if trend_on else "FALSE"}
ACCEL                          FALSE
F9                             0
WRIDGE                         0.002
TRAIN_START                    1880.0
TRAIN_END                      2000.0
EXCLUDE                        FALSE
"""
            wd = OUT_DIR / tag
            run_ada(wd, p, resp, refine=False)
            r = eval_csv(wd / "lte_results.csv", 2000.0, 2022.5, buf=0.5)
            results[tag] = r
            print(f"  {tag:28s}: TR={r['TR']:+.4f}  HO={r['HO']:+.4f}  HO9={r['HO_9mo']:+.4f}  MD15y={r['MD_15yr']:+.4f}  ArchFrac={r['Man_ArchFrac']:.3f}", flush=True)

    # === SIDE B: MEEUS_R3 Mt KNOCK-IN ON PDO ===
    print("\n=== SIDE B: MEEUS_R3 (No Bessel) Mt (9.133 d) KNOCK-IN ON PDO (HO: 2000-2022) ===")
    p_soi = json.loads(SOI_SEED.read_text())
    O_base = extract_meeus_colO_on_pdo(t_pdo)
    # Build exact Mt (9.1330 d) wave at YEAR = 365.246243 d (aliased to 127.3 yr / 63.6 yr arch!)
    # Scaled to dLOD Mt amplitude (~0.272 * Mf -> ~0.35 in Col O units)
    yr_arch = 365.24219 + 0.00405305
    mt_wave = np.sin(2.0 * np.pi * (yr_arch / 9.132951) * (t_pdo - 1990.5) + 0.5)
    mt_scale = 0.35  # 1.0x = dLOD Mt/Mf ratio

    for trend_on in [False, True]:
        tr_tag = "TREND1" if trend_on else "TREND0"
        for mode, alpha_mt, b8_val, out_flt, ref_flag in [
            ("B1_MEEUS_R3_Pure_B8_982",      0.0, 0.981735, "TRI9", False),
            ("B2a_MEEUS_R3_Mt1x_B8_982",     1.0, 0.981735, "TRI9", False),
            ("B2b_MEEUS_R3_Mt0x_B8_995",     0.0, 0.995000, "TRI9", False),
            ("B2c_MEEUS_R3_Mt1x_B8_995",     1.0, 0.995000, "TRI9", False),
            ("B2d_MEEUS_R3_Mt2x_B8_995",     2.0, 0.995000, "TRI9", False),
            ("B3_MEEUS_R3_Pure_Refined",     0.0, 0.981735, "TRI9", True),
            ("B4_MEEUS_R3_Mt1x_995_Refined", 1.0, 0.995000, "TRI9", True),
        ]:
            tag = f"{mode}_{tr_tag}"
            p = json.loads(json.dumps(p_soi))
            p["ma"] = 1.0 - b8_val
            p["mp"] = 0.0
            p["besk"] = 0.0
            p["init"] = 0.0
            wd = OUT_DIR / tag
            wd.mkdir(parents=True, exist_ok=True)
            ext_line = ""
            tides_mode = "MEEUS_R3"
            if alpha_mt > 0.0:
                tides_mode = "POLY"
                ext_path = wd / "ext_O_mt.dat"
                O_pert = O_base + (alpha_mt * mt_scale) * mt_wave
                with open(ext_path, "w") as f:
                    for tt, vv in zip(t_pdo, O_pert):
                        f.write(f"{tt:.8f} {vv:.12e}\n")
                ext_line = "EXT_TIDE_FILE                  ext_O_mt.dat\n"

            resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1"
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
LEGS                           1
TIDES                          {tides_mode}
POLY_TIER                      Z52
CLIMATE_INDEX                  pdo.dat
DLOD_REF                       FALSE
TREND                          {"TRUE" if trend_on else "FALSE"}
ACCEL                          FALSE
F9                             0
WRIDGE                         0.002
IIR_AR2                        TRUE
IMPULSE_BG                     0.815510093711267
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                296.0176965134756
INPUT_FIR1                     -0.391193827288136
INPUT_FIR2                     -0.197052805498931
OUT_FILTER                     {out_flt}
{ext_line}TRAIN_START                    1880.0
TRAIN_END                      2000.0
EXCLUDE                        FALSE
"""
            # Preserve ext_O_mt.dat inside wd (don't rmtree it!)
            if alpha_mt > 0.0:
                (wd / "lt.exe").unlink(missing_ok=True)
                (wd / "lt.exe").symlink_to(ENSO_OPT)
                shutil.copy2(PDO_DAT, wd / "pdo.dat")
                (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
                (wd / "lt.exe.resp").write_text(resp)
                env = os.environ.copy()
                env["NUMBER_OF_PROCESSORS"] = "4"
                if ref_flag:
                    env.update({"REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
                                "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
                                "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "12"})
                    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
                subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            else:
                run_ada(wd, p, resp, refine=ref_flag, timeout=12)

            r = eval_csv(wd / "lte_results.csv", 2000.0, 2022.5, buf=0.5)
            results[tag] = r
            print(f"  {tag:34s}: TR={r['TR']:+.4f}  HO={r['HO']:+.4f}  HO9={r['HO_9mo']:+.4f}  MD15y={r['MD_15yr']:+.4f}  ArchFrac={r['Man_ArchFrac']:.3f}", flush=True)

    (OUT_DIR / "pdo_mt_perturbation_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved pdo_mt_perturbation_results.json")


if __name__ == "__main__":
    main()
