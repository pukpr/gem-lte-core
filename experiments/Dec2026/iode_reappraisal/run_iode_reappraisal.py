#!/usr/bin/env python3
"""
IODE Fast-Term & Detrended Reappraisal with Analytic TIDES=MEEUS_R3
===================================================================
Evaluates 8 controlled Ada lt.exe configurations directly on linear-detrended
IODE (detrended using strictly the 1880-2000 training slope, zero leakage),
reporting Raw-detrended, LP>8yr, HP<8yr, HP<3yr, and 9-mo smoothed R on
both Training (1880-2000) and Holdout (2000-2022).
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
IODE_RAW = ROOT / "Dec2026/iode/iode.dat"
DMI_RAW = ROOT / "Dec2026/data/dmi_west_minus_east.dat"


def load_dat(p):
    arr = np.loadtxt(p)
    return arr[:, 0], arr[:, 1]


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


def write_detrended_dat(src_path: Path, dst_path: Path, t_end_train: float = 2000.0):
    t, y = load_dat(src_path)
    m_tr = (t >= 1880.0) & (t < t_end_train)
    c = np.polyfit(t[m_tr], y[m_tr], 1)
    y_detr = y - np.polyval(c, t)
    with open(dst_path, "w") as fh:
        for ti, yi in zip(t, y_detr):
            fh.write(f"{ti:.6f}\t{yi:.6f}\n")
    return t, y_detr, c


def run_config(name: str, cfg: dict, iode_detr_path: Path, dmi_detr_path: Path,
               train_start: float = 1880.0, train_end: float = 2000.0, exclude: bool = False):
    run_dir = BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "lt.exe").symlink_to(ENSO_OPT)

    cofit = cfg.get("cofit_dmi", False)
    shutil.copy2(iode_detr_path, run_dir / "iode_detr.dat")
    if cofit:
        shutil.copy2(dmi_detr_path, run_dir / "dmi_detr.dat")

    p = json.loads(SOI_P.read_text())
    p["besk"] = cfg.get("besk", 0.0)
    p["init"] = 0.0
    if "harm" in cfg:
        p["harm"] = [float(h) for h in cfg["harm"]]
    if cfg.get("init_semiann", False):
        p["sem1"] = 0.05
        p["sem2"] = 0.05
    if cfg.get("small_ltep", False):
        p["ltep"] = [0.4, 1.2, 3.5]

    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    if cofit:
        (run_dir / "lt.exe.p.1").write_text(json.dumps(p, indent=2) + "\n")
        (run_dir / "lt.exe.p.2").write_text(json.dumps(p, indent=2) + "\n")
        (run_dir / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  iode_detr.dat\n")
        (run_dir / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  dmi_detr.dat\n")

    nh_str = cfg.get("nh", "1")
    nm = cfg.get("nm", 3)
    year_pert = cfg.get("year", 0.00803700)
    decay = cfg.get("decay", 48.0)
    wridge = cfg.get("wridge", 0.002)
    imp_pow = cfg.get("imp_pow", 296.0176965134756)
    fir1 = cfg.get("fir1", -0.391193827288136)
    fir2 = cfg.get("fir2", -0.197052805498931)
    iir_ar2 = "TRUE" if cfg.get("iir_ar2", True) else "FALSE"

    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "{nh_str}"
NM                             {nm}
YEAR                           {year_pert:.8f}
DECAY                          {decay:.2f}
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           {2 if cofit else 1}
LEG_WINDINGS                   {"TRUE" if cofit else "FALSE"}
{"LEG_P                          PARAMS" if cofit else "CLIMATE_INDEX                  iode_detr.dat"}
TIDES                          MEEUS_R3
DLOD_REF                       FALSE
TREND                          FALSE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.5f}
IIR_AR2                        {iir_ar2}
IMPULSE_BG                     0.815510093711267
IMPULSE_DC                     0.006999889325622
IMPULSE_SIN_POW                {imp_pow:.6f}
INPUT_FIR1                     {fir1:.8f}
INPUT_FIR2                     {fir2:.8f}
TRAIN_START                    {train_start:.4f}
TRAIN_END                      {train_end:.4f}
EXCLUDE                        {"TRUE" if exclude else "FALSE"}
"""
    (run_dir / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    refine = cfg.get("refine", True)
    log_out = ""
    if refine:
        env.update({
            "REFINE": "TRUE",
            "REFINE_ROUNDS": str(cfg.get("rounds", 4)),
            "REFINE_ITERS": str(cfg.get("iters", 10)),
            "REFINE_LAM": str(cfg.get("lam", 0.02)),
            "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE",
            "TEST_ONLY": "FALSE",
            "TIMEOUT": str(cfg.get("timeout", 25)),
        })
        proc = subprocess.run(
            "ulimit -s unlimited && ./lt.exe", shell=True,
            cwd=run_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=120,
        )
        log_out += proc.stdout

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    proc = subprocess.run(
        "ulimit -s unlimited && ./lt.exe", shell=True,
        cwd=run_dir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=60,
    )
    log_out += "\n=== TEST_ONLY ===\n" + proc.stdout
    (run_dir / "run.log").write_text(log_out)

    csv_path = run_dir / ("lte_results.1.csv" if cofit else "lte_results.csv")
    if not csv_path.exists():
        return {"error": f"missing {csv_path.name}", "rc": proc.returncode}

    rows = []
    for line in csv_path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 3:
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                pass
    arr = np.array(rows)
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]

    # Band decompositions on full series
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

    # Also compute in-window linear-detrended HO (strictly zero trend in HO)
    ho_obs_d = obs[m_ho] - np.polyval(np.polyfit(tm[m_ho], obs[m_ho], 1), tm[m_ho])
    ho_mod_d = mod[m_ho] - np.polyval(np.polyfit(tm[m_ho], mod[m_ho], 1), tm[m_ho])

    res = {
        "TR_detr": corr(obs[m_tr], mod[m_tr]),
        "TR_lp8":  corr(obs_lp8[m_tr], mod_lp8[m_tr]),
        "TR_hp8":  corr(obs_hp8[m_tr], mod_hp8[m_tr]),
        "TR_hp3":  corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "TR_s9":   corr(obs_s9[m_tr], mod_s9[m_tr]),
        "HO_detr": corr(obs[m_ho], mod[m_ho]),
        "HO_inwin_detr": corr(ho_obs_d, ho_mod_d),
        "HO_hp8":  corr(obs_hp8[m_ho], mod_hp8[m_ho]),
        "HO_hp3":  corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_s9":   corr(obs_s9[m_ho], mod_s9[m_ho]),
    }
    return res


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    dlod_link = BASE / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")
    iode_detr = BASE / "iode_detr.dat"
    dmi_detr = BASE / "dmi_detr.dat"
    write_detrended_dat(IODE_RAW, iode_detr, 2000.0)
    write_detrended_dat(DMI_RAW, dmi_detr, 2000.0)

    configs = [
        ("C0_SOI_WARM_DETR", dict(
            refine=False, nh="1", nm=3, decay=48.0, wridge=0.002,
            imp_pow=296.0176965134756, fir1=-0.391193827288136, fir2=-0.197052805498931,
            year=0.00803700, besk=0.0,
        )),
        ("C1_SOI_REFINE_DETR", dict(
            refine=True, nh="1", nm=3, decay=48.0, wridge=0.002,
            imp_pow=296.0176965134756, fir1=-0.391193827288136, fir2=-0.197052805498931,
            year=0.00803700, besk=0.0,
        )),
        ("C2_NOFIR_FAST12", dict(
            refine=True, nh="1", nm=3, decay=12.0, wridge=0.002,
            imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.0, init_semiann=True,
        )),
        ("C3_HARM5_FAST12", dict(
            refine=True, nh="1 1 1 1 1", harm=[4, 8, 12, 16, 24], nm=3,
            decay=12.0, wridge=0.005, imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.0, init_semiann=True,
        )),
        ("C4_HARM10_FAST12", dict(
            refine=True, nh="1 1 1 1 1 1 1 1 1 1",
            harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], nm=3,
            decay=12.0, wridge=0.008, imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.0, init_semiann=True,
        )),
        ("C5_HARM10_DECAY48", dict(
            refine=True, nh="1 1 1 1 1 1 1 1 1 1",
            harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], nm=3,
            decay=48.0, wridge=0.008, imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.0, init_semiann=True,
        )),
        ("C6_HARM10_FAST12_WBES", dict(
            refine=True, nh="1 1 1 1 1 1 1 1 1 1",
            harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], nm=3,
            decay=12.0, wridge=0.008, imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.04, init_semiann=True,
        )),
        ("C7_COFIT_IODE_DMI", dict(
            refine=True, cofit_dmi=True, nh="1 1 1 1 1 1 1 1 1 1",
            harm=[4, 11, 12, 16, 13, 24, 18, 32, 36, 40], nm=3,
            decay=12.0, wridge=0.008, imp_pow=8.0, fir1=0.0, fir2=0.0,
            year=-0.0003, besk=0.0, init_semiann=True,
        )),
    ]

    results = {}
    print(f"{'Config':24s} | {'TR_detr':>7s} {'TR_hp8':>7s} {'TR_hp3':>7s} | {'HO_detr':>7s} {'HO_hp8':>7s} {'HO_hp3':>7s} {'HO_s9':>7s}")
    print("-" * 92)
    for name, cfg in configs:
        res = run_config(name, cfg, iode_detr, dmi_detr, 1880.0, 2000.0, False)
        results[name] = res
        if "error" in res:
            print(f"{name:24s} | ERROR: {res['error']}")
        else:
            print(f"{name:24s} | {res['TR_detr']:+7.4f} {res['TR_hp8']:+7.4f} {res['TR_hp3']:+7.4f} | "
                  f"{res['HO_detr']:+7.4f} {res['HO_hp8']:+7.4f} {res['HO_hp3']:+7.4f} {res['HO_s9']:+7.4f}")

    out_path = BASE / "iode_reappraisal_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
