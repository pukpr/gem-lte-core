#!/usr/bin/env python3
"""
3-Leg Atlantic (Baltic MSL baltic_3pt_na.dat, NAO, TNA) Evaluation of
TIDES=MEEUS_R3 + Pole Tide / Chandler Wobble (CW) Modifications
=====================================================================
Tests whether TIDES=MEEUS_R3 applies to mid/high-latitude Atlantic indices
and measures the effect of:
  1. Strobe phase shift (Pacific May/Jun delB=0.872 -> Atlantic Jan/Feb winter delB=0.50)
  2. Native additive Chandler Wobble (cw1=cw2=0.01, 0.843 cpy pole tide in LTE)
  3. Manifold-level Pole Tide / CW forcing (0.8432 cpy injected into Col O, beating
     against the annual impulse to produce the 6.37-yr pole-tide beat inside F(t)!)
  4. Winding scale (SOI-scale NM=2 [1.82, 22.62] vs modest Atlantic [0.30, 0.25])
  5. Baseline comparison: dLOD DRAC13_CW_MOD (1.3x draconic + native CW + Jan strobe)

Evaluated strictly on:
  - Forward holdout: Train 1880-2000, Holdout 2000.5-2023.4 (23-yr OOS!)
  - Interior holdout: Exclude 1960-1970
"""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
SOI_SEED = ROOT / "Dec2026/soi/lt.exe.p"
COLD_SEED = ROOT / "Dec2026/cold_seed_tier1/cold_dlod_z52.p"
DLOD3 = ROOT / "Dec2026/dlod3.dat"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
OUT_DIR = ROOT / "Dec2026/atlantic_meeus_r3_cw"

LEGS = [
    ("BALTIC", ROOT / "Dec2026/data/baltic_3pt_na.dat", "baltic_3pt_na.dat"),
    ("NAO",    ROOT / "Dec2026/teleconnections/global10/nao.dat", "nao.dat"),
    ("TNA",    ROOT / "Dec2026/teleconnections/global10/tna.dat", "tna.dat"),
]

DRAC_PERIODS = [27.212, 13.606, 13.633, 6793.5, 3396.7, 2190.4]


def eval_3leg(wd: Path, ho_start: float, ho_end: float, buf: float = 0.5):
    per_leg = {}
    tr_l, ho_l, ho9_l = [], [], []
    for idx, (name, _, _) in enumerate(LEGS, 1):
        a = np.loadtxt(wd / f"lte_results.{idx}.csv", delimiter=",")
        t, mod, obs = a[:, 0], a[:, 1], a[:, 2]
        tr = (t < ho_start) | (t > ho_end)
        ho = (t >= ho_start + buf) & (t <= ho_end - buf)
        c_tr = float(np.corrcoef(mod[tr], obs[tr])[0, 1])
        c_ho = float(np.corrcoef(mod[ho], obs[ho])[0, 1])
        k9 = np.ones(9) / 9.0
        c_ho9 = float(np.corrcoef(np.convolve(mod[ho], k9, "valid"), np.convolve(obs[ho], k9, "valid"))[0, 1])
        per_leg[name] = {"TR": round(c_tr, 4), "HO": round(c_ho, 4), "HO_9mo": round(c_ho9, 4)}
        tr_l.append(c_tr); ho_l.append(c_ho); ho9_l.append(c_ho9)
    return {
        "mean_TR": round(float(np.mean(tr_l)), 4),
        "mean_HO": round(float(np.mean(ho_l)), 4),
        "mean_HO_9mo": round(float(np.mean(ho9_l)), 4),
        "per_leg": per_leg,
    }


def run_arm(tag: str, cfg: dict, ho_start: float, ho_end: float, exclude: bool):
    wd = OUT_DIR / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    for idx, (_, src, fname) in enumerate(LEGS, 1):
        shutil.copy2(src, wd / fname)
        (wd / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {fname}\n")

    if cfg["kind"] == "dlod_drac":
        p = json.loads(COLD_SEED.read_text())
        for row in p["lpap"]:
            per = abs(row[0])
            if any((per < 100 and abs(per - dp) < 0.05) or (per > 100 and abs(per - dp) < 2.0) for dp in DRAC_PERIODS):
                row[1] *= 1.30
        p["cw1"] = 0.01
        p["cw2"] = 0.01
        p["delB"] = 0.50
        p["asym"] = 1.0
        p["besk"] = 0.0
        p["ltep"] = [0.30, 0.25]
        p["harm"] = [1.0]
        tides_block = "TIDES                          POLY\nPOLY_TIER                      Z52\n"
        extra_block = ""
        nm = 2
        nh = '"1"'
    else:
        p = json.loads(SOI_SEED.read_text())
        p["besk"] = 0.0
        p["init"] = 0.0
        p["delB"] = cfg["delB"]
        p["ma"] = 1.0 - cfg.get("b8", 0.9817353719065902)
        p["mp"] = 0.0
        p["cw1"] = 0.01 if cfg.get("native_cw", False) else 0.0
        p["cw2"] = 0.01 if cfg.get("native_cw", False) else 0.0
        p["ltep"] = cfg["ltep"]
        p["harm"] = [1.0]
        nm = len(cfg["ltep"])
        nh = '"1"'

        cw_amp = cfg.get("manifold_cw_amp", 0.0)
        if cw_amp > 0.0:
            colO = np.loadtxt(ROOT / "Dec2026/soi/xlsm_R3_2_colO.dat")
            t_o = colO[:, 0]
            # Extend to 2026.5 if needed
            if t_o[-1] < 2026.0:
                t_ext = np.arange(t_o[-1] + 1/12, 2026.5, 1/12)
                t_o = np.concatenate([t_o, t_ext])
                o_v = np.concatenate([colO[:, 1], np.zeros_like(t_ext)])
            else:
                o_v = colO[:, 1].copy()
            # Inject pole-tide / Chandler Wobble (0.8432 cpy = 1.186 yr) into tidal forcing
            cw_wave = np.cos(2.0 * np.pi * 0.8432 * (t_o - 1990.5) + cfg.get("manifold_cw_ph", 0.0))
            o_pert = o_v + cw_amp * cw_wave
            with open(wd / "ext_O_cw.dat", "w") as f:
                for tt, vv in zip(t_o, o_pert):
                    f.write(f"{tt:.8f} {vv:.12e}\n")
            tides_block = "TIDES                          POLY\nPOLY_TIER                      Z52\nEXT_TIDE_FILE                  ext_O_cw.dat\n"
        else:
            tides_block = "TIDES                          MEEUS_R3\n"

        fir1 = -0.391193827288136 if cfg.get("use_fir", False) else 0.0
        fir2 = -0.197052805498931 if cfg.get("use_fir", False) else 0.0
        out_flt = f"OUT_FILTER                     {cfg['out_filter']}\n" if cfg.get("out_filter") else ""
        extra_block = (
            f"IIR_AR2                        TRUE\n"
            f"IMPULSE_BG                     0.815510093711267\n"
            f"IMPULSE_DC                     0.006999889325622\n"
            f"IMPULSE_SIN_POW                296.0176965134756\n"
            f"INPUT_FIR1                     {fir1}\n"
            f"INPUT_FIR2                     {fir2}\n"
            f"{out_flt}"
        )

    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    for idx in range(1, 4):
        (wd / f"lt.exe.p.{idx}").write_text(json.dumps(p, indent=2) + "\n")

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
{tides_block}DLOD_REF                       FALSE
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {cfg.get('wridge', 0.01)}
{extra_block}TRAIN_START                    {ho_start if exclude else 1880.0:.4f}
TRAIN_END                      {ho_end if exclude else ho_start:.4f}
EXCLUDE                        {"TRUE" if exclude else "FALSE"}
"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if cfg.get("refine", False):
        env.update({"REFINE": "TRUE", "REFINE_ROUNDS": "3", "REFINE_ITERS": "8",
                    "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
                    "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "15"})
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    return eval_3leg(wd, ho_start, ho_end, buf=0.5)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "dlod3.dat").exists():
        (OUT_DIR / "dlod3.dat").symlink_to(DLOD3)

    k1_soi = 11.408494932013278 / (2 * math.pi)
    k2_soi = 142.14379252972626 / (2 * math.pi)

    arms = [
        ("M1_MEEUS_May_NoCW_SOIw",     {"kind": "meeus", "delB": 0.87165, "ltep": [k1_soi, k2_soi], "native_cw": False, "manifold_cw_amp": 0.0, "out_filter": "",     "refine": False}),
        ("M1b_MEEUS_May_NoCW_ModW",    {"kind": "meeus", "delB": 0.87165, "ltep": [0.30, 0.25],     "native_cw": False, "manifold_cw_amp": 0.0, "out_filter": "",     "refine": False}),
        ("M2_MEEUS_Jan_NoCW_ModW",     {"kind": "meeus", "delB": 0.50,    "ltep": [0.30, 0.25],     "native_cw": False, "manifold_cw_amp": 0.0, "out_filter": "",     "refine": False}),
        ("M3_MEEUS_Jan_NativeCW",      {"kind": "meeus", "delB": 0.50,    "ltep": [0.30, 0.25],     "native_cw": True,  "manifold_cw_amp": 0.0, "out_filter": "",     "refine": False}),
        ("M4_MEEUS_Jan_ManifoldCW",    {"kind": "meeus", "delB": 0.50,    "ltep": [0.30, 0.25],     "native_cw": False, "manifold_cw_amp": 1.0, "out_filter": "",     "refine": False}),
        ("M5_MEEUS_Jan_BothCW_Ref",    {"kind": "meeus", "delB": 0.50,    "ltep": [0.30, 0.25],     "native_cw": True,  "manifold_cw_amp": 1.0, "out_filter": "",     "refine": True}),
        ("M5b_MEEUS_Jan_BothCW_TRI9",  {"kind": "meeus", "delB": 0.50,    "ltep": [0.30, 0.25],     "native_cw": True,  "manifold_cw_amp": 1.0, "out_filter": "TRI9", "refine": True}),
        ("M6_Baseline_dLOD_DRAC13_CW", {"kind": "dlod_drac", "refine": True}),
    ]

    results = {}
    print("=== ATLANTIC 3-LEG (BALTIC_NA, NAO, TNA) FORWARD HOLDOUT: 2000-2023 ===")
    for tag, cfg in arms:
        r = run_arm(f"{tag}_HO2000", cfg, 2000.0, 2023.4, exclude=False)
        results[f"{tag}_HO2000"] = r
        pl = {k: v["HO"] for k, v in r["per_leg"].items()}
        print(f"  {tag:28s}: TR={r['mean_TR']:+.4f}  HO={r['mean_HO']:+.4f}  HO9={r['mean_HO_9mo']:+.4f}  {pl}", flush=True)

    print("\n=== ATLANTIC 3-LEG (BALTIC_NA, NAO, TNA) INTERIOR HOLDOUT: 1960-1970 ===")
    for tag, cfg in [arms[1], arms[3], arms[5], arms[6], arms[7]]:
        r = run_arm(f"{tag}_HO1960", cfg, 1960.0, 1970.0, exclude=True)
        results[f"{tag}_HO1960"] = r
        pl = {k: v["HO"] for k, v in r["per_leg"].items()}
        print(f"  {tag:28s}: TR={r['mean_TR']:+.4f}  HO={r['mean_HO']:+.4f}  HO9={r['mean_HO_9mo']:+.4f}  {pl}", flush=True)

    (OUT_DIR / "atlantic_meeus_r3_cw_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved atlantic_meeus_r3_cw_results.json")


if __name__ == "__main__":
    main()
