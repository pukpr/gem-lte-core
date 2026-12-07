#!/usr/bin/env python3
"""
Analytic TIDES=MEEUS_R3 Fit to experiments/Dec2026/enso.dat (besk=0, TREND=FALSE)
=================================================================================
Evaluates zero-shot SOI MEEUS_R3, scaled HI_ORDER_AMP sweep, and direct Ada
REFINE=TRUE on Dec2026/enso.dat (1880.25-2017.583 non-zero span; Train 1880-2000,
Holdout 2000-2017.583), reporting Raw 1-mo, Tri3, Tri5, TRI9, and DTW+-3mo.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = ROOT / "Dec2026/enso_meeus_r3"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SOI_P = ROOT / "Dec2026/soi/lt.exe.p"
ENSO_SRC = ROOT / "Dec2026/enso.dat"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def tri_filter(y, k):
    if k <= 1:
        return y.copy()
    h = k // 2
    w = np.concatenate([np.arange(1, h + 2), np.arange(h, 0, -1)]).astype(float)
    w /= w.sum()
    return np.convolve(np.pad(y, h, mode="edge"), w, mode="valid")[:len(y)]


def tri9_filter(y):
    w = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
    return np.convolve(np.pad(y, 4, mode="edge"), w, mode="valid")


def dtw_band_corr(x, y, w=3):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    xz = (x - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y - np.mean(y)) / (np.std(y) + 1e-12)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        for j in range(max(0, i - w), min(n - 1, i + w) + 1):
            if i == 0 and j == 0:
                continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF; bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best: best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best: best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best: best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best; bt[i, j] = bdir
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0: break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1]), float(np.mean(np.abs(pi - pj)))


def run_case(name: str, data_path: Path, hi_amp: float = 0.0, refine: bool = False,
             out_filter: str = "TRI9", nh: str = "1", harm=None, wridge: float = 0.001,
             lte_lead: int = 0, rounds: int = 6, iters: int = 12):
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
        f"YEAR                           0.00803700",
        f"DECAY                          48.0",
        f"DTW                            3",
        f"IDATE                          1880.25",
        f"INIT_DATE                      1880.25",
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
        f"TRAIN_START                    1880.2500",
        f"TRAIN_END                      2000.0000",
        f"EXCLUDE                        FALSE",
    ]
    if abs(hi_amp) > 1e-9:
        lines += [
            f"HI_ORDER_AMP                   {hi_amp:.8f}",
            f"HI_ORDER_K                     0.907859180834375",
            f"HI_ORDER_PHASE                 1.452923057251315",
            f"HI_ORDER_POW                   239.182793721800437",
        ]
    if out_filter:
        lines.append(f"OUT_FILTER                     {out_filter}")
    (run_dir / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["NUMBER_OF_PROCESSORS"] = "4"
    if refine:
        env.update({
            "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "35",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=150)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    m_tr   = (tm >= 1880.25) & (tm < 2000.0)
    m_tr00 = (tm >= 1900.0)  & (tm < 2000.0)
    m_tr50 = (tm >= 1950.0)  & (tm < 2000.0)
    m_ho   = (tm >= 2000.0)  & (tm <= 2017.6)

    obs_t3 = tri_filter(obs, 3)
    obs_t9 = tri9_filter(obs)
    mod_t3 = tri_filter(mod, 3) if not out_filter else mod
    mod_t9 = tri9_filter(mod)   if not out_filter else mod

    ho_dtw, ho_lag = dtw_band_corr(obs[m_ho], mod[m_ho], w=3)
    return {
        "hi_amp": hi_amp, "refine": refine, "out_filter": out_filter,
        "TR80_raw": corr(obs[m_tr], mod[m_tr]),
        "TR80_t3":  corr(obs_t3[m_tr], mod_t3[m_tr]),
        "TR80_t9":  corr(obs_t9[m_tr], mod_t9[m_tr]),
        "TR00_raw": corr(obs[m_tr00], mod[m_tr00]),
        "TR00_t3":  corr(obs_t3[m_tr00], mod_t3[m_tr00]),
        "TR00_t9":  corr(obs_t9[m_tr00], mod_t9[m_tr00]),
        "TR50_raw": corr(obs[m_tr50], mod[m_tr50]),
        "TR50_t9":  corr(obs_t9[m_tr50], mod_t9[m_tr50]),
        "HO_raw":   corr(obs[m_ho], mod[m_ho]),
        "HO_t3":    corr(obs_t3[m_ho], mod_t3[m_ho]),
        "HO_t9":    corr(obs_t9[m_ho], mod_t9[m_ho]),
        "HO_dtw3":  ho_dtw, "HO_dtw3_lag": ho_lag,
    }


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    dlod_link = BASE / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    # Strip trailing 0.00E+00 padding (keep non-zero 1880.25..2017.583)
    raw = np.loadtxt(ENSO_SRC)
    nz = np.where(np.abs(raw[:, 1]) > 1e-12)[0]
    clean_dat = BASE / "enso_clean.dat"
    with open(clean_dat, "w") as fh:
        for t, y in raw[:nz[-1] + 1]:
            fh.write(f"{t:.7f}\t{y:.6f}\n")
    print(f"Prepared {clean_dat.name}: {raw[0,0]:.3f}..{raw[nz[-1],0]:.3f} (N={nz[-1]+1})")

    cases = [
        ("E0_ZS_RAW",       dict(hi_amp=0.0,  refine=False, out_filter="")),
        ("E1_ZS_TRI9",      dict(hi_amp=0.0,  refine=False, out_filter="TRI9")),
        ("E2_ZS_HIm1d5",    dict(hi_amp=-1.5, refine=False, out_filter="TRI9")),
        ("E3_ZS_HIm0d8",    dict(hi_amp=-0.8, refine=False, out_filter="TRI9")),
        ("E4_ZS_HIp0d8",    dict(hi_amp=+0.8, refine=False, out_filter="TRI9")),
        ("E5_ZS_HIp1d5",    dict(hi_amp=+1.5, refine=False, out_filter="TRI9")),
        ("E6_ZS_HIp2d5",    dict(hi_amp=+2.5, refine=False, out_filter="TRI9")),
        ("E7_REF_RAW",      dict(hi_amp=0.0,  refine=True,  out_filter="",     wridge=0.0005)),
        ("E8_REF_TRI9",     dict(hi_amp=0.0,  refine=True,  out_filter="TRI9", wridge=0.0005)),
        ("E9_REF_HIp1d5",   dict(hi_amp=+1.5, refine=True,  out_filter="TRI9", wridge=0.0005)),
        ("E10_REF_H5_T9",   dict(hi_amp=+1.5, refine=True,  out_filter="TRI9", nh="1 1 1 1 1", harm=[4, 8, 12, 16, 23], wridge=0.001)),
    ]

    hdr = f"{'Case':16s} | {'TR80 raw/t3/t9':>19s} | {'TR00 raw/t3/t9':>19s} | {'TR50 raw/t9':>13s} | {'HO00 raw/t3/t9':>19s} | {'DTW3':>6s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    results = {}
    for nm, kw in cases:
        r = run_case(nm, clean_dat, **kw)
        results[nm] = r
        print(f"{nm:16s} | {r['TR80_raw']:+.3f}/{r['TR80_t3']:+.3f}/{r['TR80_t9']:+.3f} | "
              f"{r['TR00_raw']:+.3f}/{r['TR00_t3']:+.3f}/{r['TR00_t9']:+.3f} | "
              f"{r['TR50_raw']:+.3f}/{r['TR50_t9']:+.3f} | "
              f"{r['HO_raw']:+.3f}/{r['HO_t3']:+.3f}/{r['HO_t9']:+.3f} | {r['HO_dtw3']:+6.3f}")

    out_path = BASE / "enso_meeus_r3_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
