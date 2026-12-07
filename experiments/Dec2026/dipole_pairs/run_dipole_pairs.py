#!/usr/bin/env python3
"""
Two Dipole Pairs under Analytic TIDES=MEEUS_R3 (Zero-Shot SOI Manifold, besk=0, TREND=FALSE)
============================================================================================
Pair 1 (Indian Ocean Dipole, 1880-2022):
  - Leg 1: IODW (linear-detrended using 1880-2000 training slope, LTE_LEAD=-3, TRI9)
  - Leg 2: IODE (linear-detrended using 1880-2000 training slope, LTE_LEAD=-3, IR=-0.35, TRI9)
Pair 2 (Southern Oscillation Dipole, 1866-2026.58):
  - Leg 1: Tahiti SLP anomaly (tahiti_anom.dat, 1866-2026.58, TRAIN 1880-2000, LTE_LEAD=0, TRI9)
  - Leg 2: Darwin SLP anomaly (darwin_anom.dat, 1866-2026.58, TRAIN 1880-2000, LTE_LEAD=0, TRI9)

Computes exact monthly R, 9-mo smoothed R, HP<3yr R, and Sakoe-Chiba +-3 month DTW R
on Training (1880-2000), Forward Holdout (2000-end), Blind post-2018.6, and Backward OOB (1866-1880).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/dipole_pairs"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"

IODW_RAW   = ROOT / "Dec2026/data/iodw.dat"
IODE_RAW   = ROOT / "Dec2026/iode/iode.dat"
TAHITI_RAW = ROOT / "Oct2026_generator/legs/darwin_tahiti/tahiti_anom.dat"
DARWIN_RAW = ROOT / "Oct2026_generator/legs/darwin_tahiti/darwin_anom.dat"


def load_dat(p):
    arr = np.loadtxt(p)
    return arr[:, 0], arr[:, 1]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def highpass(y, cutoff_yr=3.0, fs=12.0):
    b, a = butter(3, (1.0 / cutoff_yr) / (0.5 * fs), btype="high")
    return filtfilt(b, a, y)


def smooth9(y):
    return np.convolve(y, np.ones(9) / 9.0, mode="same")


def tri9(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    yp = np.pad(y, 4, mode="edge")
    return np.convolve(yp, w, mode="valid")


def dtw_band_corr(x, y, w=3):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 10 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    xz = (x - np.mean(x)) / np.std(x)
    yz = (y - np.mean(y)) / np.std(y)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        j0 = max(0, i - w)
        j1 = min(n - 1, i + w)
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF; bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best:
                best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best
            bt[i, j] = bdir
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0:
            break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1]), float(np.mean(np.abs(pi - pj)))


def prep_dat(src: Path, dst: Path, t_min: float, detrend_tr: bool):
    t, y = load_dat(src)
    m = (t >= t_min - 1e-6) & np.isfinite(y)
    t, y = t[m], y[m]
    slope = 0.0
    r_lin = corr(y, t)
    if detrend_tr:
        mtr = (t >= 1880.0) & (t < 2000.0)
        c = np.polyfit(t[mtr], y[mtr], 1)
        slope = float(c[0] * 100.0)
        y = y - np.polyval(c, t)
    with open(dst, "w") as fh:
        for ti, yi in zip(t, y):
            fh.write(f"{ti:.6f}\t{yi:.6f}\n")
    return float(t[0]), float(t[-1]), len(t), slope, r_lin


def run_leg(name: str, data_path: Path, idate: float, lte_lead: int = 0,
            ir_val: float = 0.0, out_filter: str = "TRI9"):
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
    p["IR"] = float(ir_val)
    (run_dir / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    lines = [
        f"-FSTART                        0.1",
        f"FLIP                           0.0015",
        f"SPREAD_MIN                     0.000001",
        f"SPREAD_MAX                     0.45",
        f"MAXH                           30",
        f'NH                             "1"',
        f"NM                             3",
        f"YEAR                           0.00803700",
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
        f"CLIMATE_INDEX                  {fname}",
        f"TIDES                          MEEUS_R3",
        f"DLOD_REF                       FALSE",
        f"TREND                          FALSE",
        f"ACCEL                          FALSE",
        f"F9                             0",
        f"WRIDGE                         0.00200",
        f"IIR_AR2                        TRUE",
        f"IMPULSE_BG                     0.815510093711267",
        f"IMPULSE_DC                     0.006999889325622",
        f"IMPULSE_SIN_POW                296.0176965134756",
        f"INPUT_FIR1                     -0.391193827288136",
        f"INPUT_FIR2                     -0.197052805498931",
        f"LTE_LEAD                       {lte_lead}",
        f"TRAIN_START                    1880.0000",
        f"TRAIN_END                      2000.0000",
        f"EXCLUDE                        FALSE",
    ]
    if out_filter:
        lines.append(f"OUT_FILTER                     {out_filter}")
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "4", "REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    obs_hp3 = highpass(obs, 3.0); mod_hp3 = highpass(mod, 3.0)
    obs_s9  = smooth9(obs);       mod_s9  = smooth9(mod)
    obs_t9  = tri9(obs);          mod_t9  = tri9(mod)

    m_tr  = (tm >= 1880.0) & (tm < 2000.0)
    m_ho  = (tm >= 2000.0)
    m_b18 = (tm >= 2018.6)
    m_pre = (tm < 1880.0)

    tr_dtw, _ = dtw_band_corr(obs[m_tr], mod[m_tr], w=3)
    ho_dtw, ho_lag = dtw_band_corr(obs[m_ho], mod[m_ho], w=3)
    ho_hp3_dtw, _ = dtw_band_corr(obs_hp3[m_ho], mod_hp3[m_ho], w=3)

    res = {
        "t0": float(tm[0]), "t1": float(tm[-1]), "N": int(len(tm)),
        "lead": lte_lead, "ir": ir_val, "out_filter": out_filter,
        "TR_raw": corr(obs[m_tr], mod[m_tr]),
        "TR_t9":  corr(obs_t9[m_tr], mod[m_tr]),
        "TR_s9":  corr(obs_s9[m_tr], mod_s9[m_tr]),
        "TR_hp3": corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "TR_dtw3": tr_dtw,
        "HO_raw": corr(obs[m_ho], mod[m_ho]),
        "HO_t9":  corr(obs_t9[m_ho], mod[m_ho]),
        "HO_s9":  corr(obs_s9[m_ho], mod_s9[m_ho]),
        "HO_hp3": corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_dtw3": ho_dtw, "HO_dtw3_lag": ho_lag,
        "HO_hp3_dtw3": ho_hp3_dtw,
        "BLIND_18_end": corr(obs[m_b18], mod[m_b18]) if m_b18.sum() >= 12 else float("nan"),
        "BLIND_18_t9":  corr(obs_t9[m_b18], mod[m_b18]) if m_b18.sum() >= 12 else float("nan"),
        "PRE_1866_1880": corr(obs[m_pre], mod[m_pre]) if m_pre.sum() >= 12 else float("nan"),
        "PRE_1866_t9":   corr(obs_t9[m_pre], mod[m_pre]) if m_pre.sum() >= 12 else float("nan"),
        "FULL_raw": corr(obs, mod),
        "FULL_t9":  corr(obs_t9, mod),
    }
    return res


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    dlod_link = BASE / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    iodw_dat = BASE / "iodw_detr.dat"
    iode_dat = BASE / "iode_detr.dat"
    tah_dat  = BASE / "tahiti_1866.dat"
    dar_dat  = BASE / "darwin_1866.dat"

    meta = {}
    meta["IODW"]   = prep_dat(IODW_RAW,   iodw_dat, 1880.0, detrend_tr=True)
    meta["IODE"]   = prep_dat(IODE_RAW,   iode_dat, 1880.0, detrend_tr=True)
    meta["TAHITI"] = prep_dat(TAHITI_RAW, tah_dat,  1866.0, detrend_tr=False)
    meta["DARWIN"] = prep_dat(DARWIN_RAW, dar_dat,  1866.0, detrend_tr=False)

    print("=== DATA SUMMARY ===")
    for k, v in meta.items():
        print(f"  {k:8s}: {v[0]:.2f}..{v[1]:.2f} (N={v[2]}), trend_removed={v[3]:+.3f}/cent, raw_lin_R={v[4]:+.3f}")

    runs = [
        ("IODW_TRI9",   iodw_dat, 1880.0, -3,  0.00, "TRI9"),
        ("IODW_IRm35",  iodw_dat, 1880.0, -3, -0.35, ""),
        ("IODE_IRm35",  iode_dat, 1880.0, -3, -0.35, ""),
        ("IODE_TRI9",   iode_dat, 1880.0, -3, -0.35, "TRI9"),
        ("TAHITI_RAW",  tah_dat,  1866.0,  0,  0.00, ""),
        ("TAHITI_TRI9", tah_dat,  1866.0,  0,  0.00, "TRI9"),
        ("DARWIN_RAW",  dar_dat,  1866.0,  0,  0.00, ""),
        ("DARWIN_TRI9", dar_dat,  1866.0,  0,  0.00, "TRI9"),
    ]

    hdr = f"{'Run':14s} | {'TR_raw':>7s} {'TR_t9':>7s} {'TR_DTW3':>7s} | {'HO_raw':>7s} {'HO_t9':>7s} {'HO_s9':>7s} {'HO_DTW3':>7s} | {'Pre80':>6s} {'18+':>6s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    results = {}
    for nm, dp, idt, ld, irv, oflt in runs:
        r = run_leg(nm, dp, idt, lte_lead=ld, ir_val=irv, out_filter=oflt)
        results[nm] = r
        pre_s = f"{r['PRE_1866_1880']:+6.3f}" if np.isfinite(r["PRE_1866_1880"]) else "   n/a"
        b18_s = f"{r['BLIND_18_end']:+6.3f}" if np.isfinite(r["BLIND_18_end"]) else "   n/a"
        print(f"{nm:14s} | {r['TR_raw']:+7.4f} {r['TR_t9']:+7.4f} {r['TR_dtw3']:+7.4f} | "
              f"{r['HO_raw']:+7.4f} {r['HO_t9']:+7.4f} {r['HO_s9']:+7.4f} {r['HO_dtw3']:+7.4f} | {pre_s} {b18_s}")

    out_path = BASE / "dipole_pairs_results.json"
    out_path.write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
