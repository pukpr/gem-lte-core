#!/usr/bin/env python3
"""
IODE Reappraisal Tracks A & B (Detrended IODE, strictly 1880-2000 train / 2000-2022 holdout)
===========================================================================================
Track A: Keep working SOI MEEUS_R3 + IIR_AR2=TRUE intact; test fast harmonics, NM, and LTE_LEAD.
Track B: Standard LTE impulse (IIR_AR2=FALSE) with TIDES=MEEUS_R3 (besk=0, 0.04, 0.23) + fast decay.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/iode_reappraisal"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
IODE_DLOD_P = ROOT / "Dec2026/iode/lt.exe.p"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def highpass(y, cutoff_yr, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="high")
    return filtfilt(b, a, y)


def lowpass(y, cutoff_yr, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="low")
    return filtfilt(b, a, y)


def smooth9(y):
    return np.convolve(y, np.ones(9) / 9.0, mode="same")


def run_exp(name: str, cfg: dict, iode_detr: Path):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(iode_detr, run_dir / "iode_detr.dat")

    p_src = IODE_DLOD_P if cfg.get("use_iode_p", False) else SOI_P
    p = json.loads(p_src.read_text())
    p["besk"] = cfg.get("besk", 0.0)
    p["init"] = 0.0
    if "harm" in cfg:
        p["harm"] = [float(h) for h in cfg["harm"]]
    if "ltep" in cfg:
        p["ltep"] = [float(v) for v in cfg["ltep"]]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    iir_ar2 = cfg.get("iir_ar2", True)
    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "{cfg.get("nh", "1")}"',
        f"NM                             {cfg.get('nm', 3)}",
        f"YEAR                           {cfg.get('year', 0.00803700):.8f}",
        f"DECAY                          {cfg.get('decay', 48.0):.2f}",
        f"DTW                            3",
        f"IDATE                          1880.0",
        f"INIT_DATE                      1880.0",
        f"STRICT_IDATE                   TRUE",
        f"THRESHOLD_ACTION               CATCHUP",
        f"PART                           FALSE",
        f"FILTER                         0.0",
        f"JERK                           0.0",
        f"LEGS                           1",
        f"LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  iode_detr.dat",
        f"TIDES                          MEEUS_R3",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         {cfg.get('wridge', 0.002):.5f}",
        f"TRAIN_START                    {cfg.get('train_start', 1880.0):.4f}",
        f"TRAIN_END                      {cfg.get('train_end', 2000.0):.4f}",
        f"EXCLUDE                        {'TRUE' if cfg.get('exclude', False) else 'FALSE'}",
    ]
    if iir_ar2:
        lines += [
            f"IIR_AR2                        TRUE",
            f"IMPULSE_BG                     0.815510093711267",
            f"IMPULSE_DC                     0.006999889325622",
            f"IMPULSE_SIN_POW                296.0176965134756",
            f"INPUT_FIR1                     -0.391193827288136",
            f"INPUT_FIR2                     -0.197052805498931",
        ]
    else:
        lines += [f"IIR_AR2                        FALSE"]
    if "lte_lead" in cfg:
        lines += [f"LTE_LEAD                       {cfg['lte_lead']}"]
    if cfg.get("out_filter"):
        lines += [f"OUT_FILTER                     {cfg['out_filter']}"]

    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    log_out = ""
    if cfg.get("refine", False):
        env.update({
            "REFINE": "TRUE",
            "REFINE_ROUNDS": str(cfg.get("rounds", 4)),
            "REFINE_ITERS": str(cfg.get("iters", 12)),
            "REFINE_LAM": str(cfg.get("lam", 0.02)),
            "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE",
            "TEST_ONLY": "FALSE",
            "TIMEOUT": str(cfg.get("timeout", 25)),
        })
        p1 = subprocess.run(
            "ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        log_out += p1.stdout

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    p2 = subprocess.run(
        "ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
    )
    log_out += "\n=== TEST_ONLY ===\n" + p2.stdout
    (run_dir / "run.log").write_text(log_out)

    csv_path = run_dir / "lte_results.csv"
    if not csv_path.exists():
        return {"error": "missing lte_results.csv"}
    arr = np.loadtxt(csv_path, delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]

    obs_lp8 = lowpass(obs, 8.0); mod_lp8 = lowpass(mod, 8.0)
    obs_hp8 = highpass(obs, 8.0); mod_hp8 = highpass(mod, 8.0)
    obs_hp3 = highpass(obs, 3.0); mod_hp3 = highpass(mod, 3.0)
    obs_s9  = smooth9(obs);       mod_s9  = smooth9(mod)

    if cfg.get("exclude", False):
        m_ho = (tm >= cfg["train_start"]) & (tm <= cfg["train_end"])
        m_tr = ~m_ho
    else:
        m_tr = (tm >= cfg.get("train_start", 1880.0)) & (tm < cfg.get("train_end", 2000.0))
        m_ho = (tm >= cfg.get("train_end", 2000.0)) & (tm <= 2022.0)

    return {
        "TR_detr": corr(obs[m_tr], mod[m_tr]),
        "TR_lp8":  corr(obs_lp8[m_tr], mod_lp8[m_tr]),
        "TR_hp8":  corr(obs_hp8[m_tr], mod_hp8[m_tr]),
        "TR_hp3":  corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "HO_detr": corr(obs[m_ho], mod[m_ho]),
        "HO_hp8":  corr(obs_hp8[m_ho], mod_hp8[m_ho]),
        "HO_hp3":  corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_s9":   corr(obs_s9[m_ho], mod_s9[m_ho]),
    }


def main():
    iode_detr = BASE / "iode_detr.dat"
    exps = [
        # Track A: SOI MEEUS_R3 + IIR_AR2=TRUE (windings-only & refine + LTE_LEAD + harmonics)
        ("A0_SOI_IIR_LEAD0",   dict(iir_ar2=True, refine=False, lte_lead=0)),
        ("A1_SOI_IIR_LEADm3",  dict(iir_ar2=True, refine=False, lte_lead=-3)),
        ("A2_SOI_IIR_LEADp3",  dict(iir_ar2=True, refine=False, lte_lead=3)),
        ("A3_SOI_IIR_HARM5",   dict(iir_ar2=True, refine=False, nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.005)),
        ("A4_SOI_IIR_HARM10",  dict(iir_ar2=True, refine=False, nh="1 1 1 1 1 1 1 1 1 1",
                                    harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], wridge=0.008)),
        ("A5_SOI_IIR_H10_REF", dict(iir_ar2=True, refine=True, nh="1 1 1 1 1 1 1 1 1 1",
                                    harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], wridge=0.008)),
        # Track B: Standard LTE impulse (IIR_AR2=FALSE) with TIDES=MEEUS_R3
        ("B1_STD_IODEP_BES0_0",  dict(iir_ar2=False, use_iode_p=True, refine=False, besk=0.0,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, wridge=0.005)),
        ("B2_STD_IODEP_BES0_R",  dict(iir_ar2=False, use_iode_p=True, refine=True,  besk=0.0,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, wridge=0.005)),
        ("B3_STD_IODEP_WBES_R",  dict(iir_ar2=False, use_iode_p=True, refine=True,  besk=0.04,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, wridge=0.005)),
        ("B4_STD_IODEP_BES23_R", dict(iir_ar2=False, use_iode_p=True, refine=True,  besk=0.2304,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, wridge=0.005)),
        ("B5_STD_DECAY12_BES0",  dict(iir_ar2=False, use_iode_p=True, refine=True,  besk=0.0,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, decay=12.0, wridge=0.005)),
        ("B6_STD_DECAY12_WBES",  dict(iir_ar2=False, use_iode_p=True, refine=True,  besk=0.04,
                                      nh="1 1 1 1 1 1 1 1 1 1", year=0.00405305, decay=12.0, wridge=0.005)),
    ]

    results = {}
    print(f"{'Experiment':22s} | {'TR_detr':>7s} {'TR_lp8':>7s} {'TR_hp8':>7s} {'TR_hp3':>7s} | {'HO_detr':>7s} {'HO_hp8':>7s} {'HO_hp3':>7s} {'HO_s9':>7s}")
    print("-" * 100)
    for name, cfg in exps:
        res = run_exp(name, cfg, iode_detr)
        results[name] = res
        if "error" in res:
            print(f"{name:22s} | ERROR: {res['error']}")
        else:
            print(f"{name:22s} | {res['TR_detr']:+7.4f} {res['TR_lp8']:+7.4f} {res['TR_hp8']:+7.4f} {res['TR_hp3']:+7.4f} | "
                  f"{res['HO_detr']:+7.4f} {res['HO_hp8']:+7.4f} {res['HO_hp3']:+7.4f} {res['HO_s9']:+7.4f}")

    out_path = BASE / "iode_tracks_ab_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
