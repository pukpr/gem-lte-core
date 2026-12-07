#!/usr/bin/env python3
"""
Fine LTE_LEAD Sweep & Optimal-Lead Refinement on Detrended IODE + DMI Verification
==================================================================================
1. Sweep LTE_LEAD in {-6, -5, -4, -3, -2, -1, 0} zero-shot (besk=0, TREND=FALSE)
   on linear-detrended IODE (1880-2000 train / 2000-2022 holdout).
2. At optimal LTE_LEAD, test:
   - Zero-shot with 1, 5, and 10 harmonics
   - Ada REFINE=TRUE (with gentle WRIDGE=0.005)
   - Dual-holdout verification: HO 2000-2022 AND HO 1960-1970
   - Zero-shot transfer to detrended DMI (dmi_west_minus_east.dat)
   - Also check raw (trend-restored) vs detrended R so trend vs fast skill is crystal clear.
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


def run_case(name: str, data_path: Path, lte_lead: int, refine: bool = False,
             nh: str = "1", harm=None, wridge: float = 0.002,
             train_start: float = 1880.0, train_end: float = 2000.0, exclude: bool = False,
             out_filter: str = "", year_pert: float = 0.00803700,
             rounds: int = 4, iters: int = 10, lam: float = 0.02):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)
    fname = data_path.name
    shutil.copy2(data_path, run_dir / fname)

    p = json.loads(SOI_P.read_text())
    p["besk"] = 0.0
    p["init"] = 0.0
    if harm is not None:
        p["harm"] = [float(h) for h in harm]
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           45",
        f'NH                             "{nh}"',
        f"NM                             3",
        f"YEAR                           {year_pert:.8f}",
        f"DECAY                          48.0",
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
        f"CLIMATE_INDEX                  {fname}",
        f"TIDES                          MEEUS_R3",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         {wridge:.5f}",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     0.815510093711267",
        f"IMPULSE_DC                     0.006999889325622",
        f"IMPULSE_SIN_POW                296.0176965134756",
        f"INPUT_FIR1                     -0.391193827288136",
        f"INPUT_FIR2                     -0.197052805498931",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    {train_start:.4f}",
        f"TRAIN_END                      {train_end:.4f}",
        f"EXCLUDE                        {'TRUE' if exclude else 'FALSE'}",
    ]
    if out_filter:
        lines.append(f"OUT_FILTER                     {out_filter}")
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
            "REFINE_LAM": str(lam), "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "25",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    obs_lp8 = lowpass(obs, 8.0); mod_lp8 = lowpass(mod, 8.0)
    obs_hp8 = highpass(obs, 8.0); mod_hp8 = highpass(mod, 8.0)
    obs_hp3 = highpass(obs, 3.0); mod_hp3 = highpass(mod, 3.0)
    obs_s9  = smooth9(obs);       mod_s9  = smooth9(mod)

    if exclude:
        m_ho = (tm >= train_start) & (tm <= train_end)
        m_tr = ~m_ho
    else:
        m_tr = (tm >= train_start) & (tm < train_end)
        m_ho = (tm >= train_end) & (tm <= 2022.0)

    # Also check strict in-window detrended HO and blind post-2018.6
    m_b18 = (tm >= 2018.6) & (tm <= 2022.0)
    return {
        "lead": lte_lead,
        "TR_detr": corr(obs[m_tr], mod[m_tr]),
        "TR_lp8":  corr(obs_lp8[m_tr], mod_lp8[m_tr]),
        "TR_hp8":  corr(obs_hp8[m_tr], mod_hp8[m_tr]),
        "TR_hp3":  corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "HO_detr": corr(obs[m_ho], mod[m_ho]),
        "HO_hp8":  corr(obs_hp8[m_ho], mod_hp8[m_ho]),
        "HO_hp3":  corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_s9":   corr(obs_s9[m_ho], mod_s9[m_ho]),
        "BLIND_18_22": corr(obs[m_b18], mod[m_b18]),
    }


def main():
    iode_detr = BASE / "iode_detr.dat"
    dmi_detr = BASE / "dmi_detr.dat"

    print("=== 1. ZERO-SHOT LTE_LEAD SWEEP ON DETRENDED IODE (besk=0, TREND=FALSE) ===")
    print(f"{'Case':24s} | {'TR_detr':>7s} {'TR_lp8':>7s} {'TR_hp8':>7s} {'TR_hp3':>7s} | {'HO_detr':>7s} {'HO_hp8':>7s} {'HO_hp3':>7s} {'HO_s9':>7s} {'18-22':>7s}")
    print("-" * 108)

    lead_scan = {}
    best_lead = -3
    best_tr_hp3 = -9.0
    for ld in [-7, -6, -5, -4, -3, -2, -1, 0, 1]:
        nm = f"LEAD_scan_{ld:+d}".replace("+", "p").replace("-", "m")
        r = run_case(nm, iode_detr, ld, refine=False)
        lead_scan[str(ld)] = r
        print(f"{nm:24s} | {r['TR_detr']:+7.4f} {r['TR_lp8']:+7.4f} {r['TR_hp8']:+7.4f} {r['TR_hp3']:+7.4f} | "
              f"{r['HO_detr']:+7.4f} {r['HO_hp8']:+7.4f} {r['HO_hp3']:+7.4f} {r['HO_s9']:+7.4f} {r['BLIND_18_22']:+7.4f}")
        if r["TR_hp3"] > best_tr_hp3:
            best_tr_hp3 = r["TR_hp3"]
            best_lead = ld

    print(f"\n>>> Best training HP<3yr lead: LTE_LEAD = {best_lead} (TR_hp3 = {best_tr_hp3:+.4f})")

    print("\n=== 2. OPTIMAL-LEAD VARIANTS, REFINEMENT, HO1960 & DMI TRANSFER ===")
    print(f"{'Case':24s} | {'TR_detr':>7s} {'TR_lp8':>7s} {'TR_hp8':>7s} {'TR_hp3':>7s} | {'HO_detr':>7s} {'HO_hp8':>7s} {'HO_hp3':>7s} {'HO_s9':>7s} {'18-22':>7s}")
    print("-" * 108)

    variants = [
        ("OPT_ZS_H1",       dict(data=iode_detr, lead=best_lead, refine=False, nh="1")),
        ("OPT_ZS_H5",       dict(data=iode_detr, lead=best_lead, refine=False, nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.005)),
        ("OPT_ZS_H10",      dict(data=iode_detr, lead=best_lead, refine=False, nh="1 1 1 1 1 1 1 1 1 1",
                                 harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], wridge=0.008)),
        ("OPT_REF_H1",      dict(data=iode_detr, lead=best_lead, refine=True,  nh="1", wridge=0.005)),
        ("OPT_REF_H5",      dict(data=iode_detr, lead=best_lead, refine=True,  nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.008)),
        ("OPT_ZS_TRI9",     dict(data=iode_detr, lead=best_lead, refine=False, nh="1", out_filter="TRI9")),
        ("OPT_HO1960_ZS",   dict(data=iode_detr, lead=best_lead, refine=False, nh="1", train_start=1960.0, train_end=1970.0, exclude=True)),
        ("OPT_HO1960_REF",  dict(data=iode_detr, lead=best_lead, refine=True,  nh="1", wridge=0.005, train_start=1960.0, train_end=1970.0, exclude=True)),
        ("DMI_ZS_LEAD0",    dict(data=dmi_detr,  lead=0,         refine=False, nh="1")),
        ("DMI_ZS_LEADOPT",  dict(data=dmi_detr,  lead=best_lead, refine=False, nh="1")),
        ("DMI_REF_LEADOPT", dict(data=dmi_detr,  lead=best_lead, refine=True,  nh="1", wridge=0.005)),
    ]

    var_res = {}
    for nm, kw in variants:
        r = run_case(
            nm, kw["data"], kw["lead"], refine=kw["refine"],
            nh=kw.get("nh", "1"), harm=kw.get("harm"), wridge=kw.get("wridge", 0.002),
            train_start=kw.get("train_start", 1880.0), train_end=kw.get("train_end", 2000.0),
            exclude=kw.get("exclude", False), out_filter=kw.get("out_filter", ""),
        )
        var_res[nm] = r
        print(f"{nm:24s} | {r['TR_detr']:+7.4f} {r['TR_lp8']:+7.4f} {r['TR_hp8']:+7.4f} {r['TR_hp3']:+7.4f} | "
              f"{r['HO_detr']:+7.4f} {r['HO_hp8']:+7.4f} {r['HO_hp3']:+7.4f} {r['HO_s9']:+7.4f} {r['BLIND_18_22']:+7.4f}")

    out = {"best_lead": best_lead, "lead_scan": lead_scan, "variants": var_res}
    out_path = BASE / "iode_lead_verify.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
