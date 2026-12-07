#!/usr/bin/env python3
"""
IODE & IODW Reappraisal: IR (Delayed Oscillator) + LTE_LEAD + 3-mo DTW Jitter
=============================================================================
1. Variance decomposition of IODW vs IODE vs NINO3.4 (secular trend vs <8yr / <3yr).
2. Zero-shot TIDES=MEEUS_R3 (besk=0, TREND=FALSE) sweep over LTE_LEAD and IR
   (plus IR_LAG & IR_SIDE) on linear-detrended IODE and IODW.
3. Ada REFINE with METRIC=DC (DTW=3) vs METRIC=CC at optimal (LTE_LEAD, IR).
4. Post-hoc Sakoe-Chiba +-3 month DTW-aligned correlation R_DTW3 (on both full
   detrended and HP<3yr) + NINO3.4 family benchmark.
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
IODW_RAW = ROOT / "Dec2026/data/iodw.dat"
NINO34_RAW = ROOT / "Dec2026/nino34/nino34.dat"
if not NINO34_RAW.exists():
    NINO34_RAW = ROOT / "Dec2026/indo_pacific_meeus_r3/MEEUS_R3_WARM_HO2000/nino34.dat"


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


def dtw_band_corr(x, y, w=3):
    """Sakoe-Chiba band DTW (|i - j| <= w months) on z-scored series.
    Returns (R_dtw, mean_abs_lag_months) along optimal warp path."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 10 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    xz = (x - np.mean(x)) / np.std(x)
    yz = (y - np.mean(y)) / np.std(y)

    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)  # 0=diag, 1=up(i-1,j), 2=left(i,j-1)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        j0 = max(0, i - w)
        j1 = min(n - 1, i + w)
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF
            bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best:
                best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best
            bt[i, j] = bdir

    # Backtrack
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0:
            break
        d = bt[i, j]
        if d == 0:
            i -= 1; j -= 1
        elif d == 1:
            i -= 1
        else:
            j -= 1
    pi = np.array(pi[::-1])
    pj = np.array(pj[::-1])
    r_dtw = float(np.corrcoef(xz[pi], yz[pj])[0, 1])
    mean_lag = float(np.mean(np.abs(pi - pj)))
    return r_dtw, mean_lag


def write_detrended_dat(src_path: Path, dst_path: Path, t_end_train: float = 2000.0):
    t, y = load_dat(src_path)
    m_tr = (t >= 1880.0) & (t < t_end_train)
    c = np.polyfit(t[m_tr], y[m_tr], 1)
    y_detr = y - np.polyval(c, t)
    with open(dst_path, "w") as fh:
        for ti, yi in zip(t, y_detr):
            fh.write(f"{ti:.6f}\t{yi:.6f}\n")
    return t, y, y_detr, c


def run_ada(name: str, data_path: Path, lte_lead: int = 0, ir_val: float = 0.0,
            ir_lag: int = 12, ir_side: int = 0, refine: bool = False,
            metric: str = "CC", dtw_win: int = 3, wridge: float = 0.002,
            out_filter: str = "", train_start: float = 1880.0, train_end: float = 2000.0,
            exclude: bool = False):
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
        f"DTW                            {dtw_win}",
        f"METRIC                         {metric}",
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
        f"IR_LAG                         {ir_lag}",
        f"IR_SIDE                        {ir_side}",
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
            "REFINE": "TRUE", "REFINE_ROUNDS": "4", "REFINE_ITERS": "10",
            "REFINE_LAM": "0.02", "REFINE_ANCHOR_SEED": "FALSE",
            "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "25",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)

    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=run_dir, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)

    arr = np.loadtxt(run_dir / "lte_results.csv", delimiter=",")
    tm, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
    obs_hp8 = highpass(obs, 8.0); mod_hp8 = highpass(mod, 8.0)
    obs_hp3 = highpass(obs, 3.0); mod_hp3 = highpass(mod, 3.0)
    obs_s9  = smooth9(obs);       mod_s9  = smooth9(mod)

    if exclude:
        m_ho = (tm >= train_start) & (tm <= train_end)
        m_tr = ~m_ho
    else:
        m_tr = (tm >= train_start) & (tm < train_end)
        m_ho = (tm >= train_end) & (tm <= 2022.0)

    ho_dtw, ho_lag = dtw_band_corr(obs[m_ho], mod[m_ho], w=3)
    ho_hp3_dtw, ho_hp3_lag = dtw_band_corr(obs_hp3[m_ho], mod_hp3[m_ho], w=3)
    tr_dtw, tr_lag = dtw_band_corr(obs[m_tr], mod[m_tr], w=3)
    tr_hp3_dtw, _ = dtw_band_corr(obs_hp3[m_tr], mod_hp3[m_tr], w=3)

    # Read fitted IR from lt.exe.p if refined
    p_out = json.loads((run_dir / "lt.exe.p").read_text())
    return {
        "lead": lte_lead, "ir_init": ir_val, "ir_fit": float(p_out.get("IR", ir_val)),
        "TR_detr": corr(obs[m_tr], mod[m_tr]),
        "TR_hp8":  corr(obs_hp8[m_tr], mod_hp8[m_tr]),
        "TR_hp3":  corr(obs_hp3[m_tr], mod_hp3[m_tr]),
        "TR_dtw3": tr_dtw, "TR_hp3_dtw3": tr_hp3_dtw,
        "HO_detr": corr(obs[m_ho], mod[m_ho]),
        "HO_hp8":  corr(obs_hp8[m_ho], mod_hp8[m_ho]),
        "HO_hp3":  corr(obs_hp3[m_ho], mod_hp3[m_ho]),
        "HO_s9":   corr(obs_s9[m_ho], mod_s9[m_ho]),
        "HO_dtw3": ho_dtw, "HO_dtw3_lag": ho_lag,
        "HO_hp3_dtw3": ho_hp3_dtw, "HO_hp3_lag": ho_hp3_lag,
    }


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    iode_detr = BASE / "iode_detr.dat"
    iodw_detr = BASE / "iodw_detr.dat"
    nino34_detr = BASE / "nino34_detr.dat"

    print("=== 1. VARIANCE DECOMPOSITION: IODW vs IODE vs NINO3.4 (1880-2022) ===")
    decomp = {}
    for label, src, dst in [("IODW", IODW_RAW, iodw_detr), ("IODE", IODE_RAW, iode_detr), ("NINO3.4", NINO34_RAW, nino34_detr)]:
        t, y, yd, c = write_detrended_dat(src, dst, 2000.0)
        tr_all = np.polyval(np.polyfit(t, y, 1), t)
        tr_q   = np.polyval(np.polyfit(t, y, 2), t)
        y_d1   = y - tr_all
        hp8 = highpass(y_d1, 8.0)
        hp3 = highpass(y_d1, 3.0)
        decomp[label] = {
            "slope_per_cent": float(np.polyfit(t, y, 1)[0] * 100),
            "R_lin_trend": corr(y, tr_all),
            "var_lin_frac": float(np.var(tr_all) / np.var(y)),
            "R_quad_trend": corr(y, tr_q),
            "std_raw": float(np.std(y)),
            "std_detr": float(np.std(y_d1)),
            "hp8_of_detr": float(np.var(hp8) / np.var(y_d1)),
            "hp3_of_detr": float(np.var(hp3) / np.var(y_d1)),
        }
        d = decomp[label]
        print(f"  {label:8s}: slope={d['slope_per_cent']:+.3f} C/cent | R(lin)={d['R_lin_trend']:+.4f} ({d['var_lin_frac']*100:4.1f}% var) | "
              f"R(quad)={d['R_quad_trend']:+.4f} | std(detr)={d['std_detr']:.3f} | HP<8y={d['hp8_of_detr']*100:.1f}% | HP<3y={d['hp3_of_detr']*100:.1f}%")

    # 2. IODW LTE_LEAD sweep (zero-shot MEEUS_R3, IR=0)
    print("\n=== 2. ZERO-SHOT LTE_LEAD SWEEP ON DETRENDED IODW (besk=0, IR=0) ===")
    hdr = f"{'Case':24s} | {'TR_detr':>7s} {'TR_hp3':>7s} {'TR_DTW3':>7s} | {'HO_detr':>7s} {'HO_hp3':>7s} {'HO_s9':>7s} {'HO_DTW3':>7s} {'HP3_DTW':>7s} {'lag':>4s}"
    print(hdr)
    print("-" * len(hdr))
    iodw_leads = {}
    best_w_lead, best_w_tr = 0, -9.0
    for ld in [-6, -5, -4, -3, -2, -1, 0, 1]:
        nm = f"IODW_L_{ld:+d}".replace("+", "p").replace("-", "m")
        r = run_ada(nm, iodw_detr, lte_lead=ld, ir_val=0.0)
        iodw_leads[str(ld)] = r
        print(f"{nm:24s} | {r['TR_detr']:+7.4f} {r['TR_hp3']:+7.4f} {r['TR_dtw3']:+7.4f} | "
              f"{r['HO_detr']:+7.4f} {r['HO_hp3']:+7.4f} {r['HO_s9']:+7.4f} {r['HO_dtw3']:+7.4f} {r['HO_hp3_dtw3']:+7.4f} {r['HO_dtw3_lag']:4.2f}")
        if r["TR_detr"] > best_w_tr:
            best_w_tr = r["TR_detr"]; best_w_lead = ld
    print(f">>> Best IODW training lead: LTE_LEAD = {best_w_lead} (TR_detr = {best_w_tr:+.4f})")

    # 3. IR sweep on IODE (at Lead -3 and -5) & IODW (at best_w_lead)
    print("\n=== 3. IR (DELAYED OSCILLATOR) SWEEP ON IODE & IODW + NINO3.4 BENCHMARK ===")
    print(hdr)
    print("-" * len(hdr))
    ir_results = {}
    cases = [
        # NINO3.4 reference
        ("REF_NINO34_L0_IR0",    nino34_detr, 0, 0.0, 12, 0, False, "CC", ""),
        ("REF_NINO34_L0_TRI9",   nino34_detr, 0, 0.0, 12, 0, False, "CC", "TRI9"),
        # IODE IR sweep at Lead -3
        ("IODE_Lm3_IR_m0.50",    iode_detr,  -3, -0.50, 12, 0, False, "CC", ""),
        ("IODE_Lm3_IR_m0.35",    iode_detr,  -3, -0.35, 12, 0, False, "CC", ""),
        ("IODE_Lm3_IR_m0.20",    iode_detr,  -3, -0.20, 12, 0, False, "CC", ""),
        ("IODE_Lm3_IR_0.00",     iode_detr,  -3,  0.00, 12, 0, False, "CC", ""),
        ("IODE_Lm3_IR_p0.20",    iode_detr,  -3, +0.20, 12, 0, False, "CC", ""),
        ("IODE_Lm3_IR_p0.35",    iode_detr,  -3, +0.35, 12, 0, False, "CC", ""),
        # IODE IR_LAG=6 and IR_SIDE=-1 at Lead -3
        ("IODE_Lm3_IRm35_L6",    iode_detr,  -3, -0.35,  6, 0, False, "CC", ""),
        ("IODE_Lm3_IRm35_Sm1",   iode_detr,  -3, -0.35, 12, -1, False, "CC", ""),
        # IODE Lead -5 with IR & TRI9
        ("IODE_Lm5_IR_m0.35",    iode_detr,  -5, -0.35, 12, 0, False, "CC", ""),
        ("IODE_Lm5_IR_0.00",     iode_detr,  -5,  0.00, 12, 0, False, "CC", ""),
        ("IODE_Lm5_IR_p0.35",    iode_detr,  -5, +0.35, 12, 0, False, "CC", ""),
        # IODE Refine with METRIC=DC (DTW=3) vs CC
        ("IODE_Lm3_REF_DC3",     iode_detr,  -3, -0.20, 12, 0, True,  "DC", ""),
        ("IODE_Lm3_REF_CC",      iode_detr,  -3, -0.20, 12, 0, True,  "CC", ""),
        # IODW IR sweep at best_w_lead
        ("IODW_Lopt_IR_m0.35",   iodw_detr,  best_w_lead, -0.35, 12, 0, False, "CC", ""),
        ("IODW_Lopt_IR_0.00",    iodw_detr,  best_w_lead,  0.00, 12, 0, False, "CC", ""),
        ("IODW_Lopt_IR_p0.35",   iodw_detr,  best_w_lead, +0.35, 12, 0, False, "CC", ""),
        ("IODW_Lopt_TRI9",       iodw_detr,  best_w_lead,  0.00, 12, 0, False, "CC", "TRI9"),
        ("IODW_Lopt_REF_DC3",    iodw_detr,  best_w_lead,  0.00, 12, 0, True,  "DC", ""),
        ("IODW_Lopt_REF_CC",     iodw_detr,  best_w_lead,  0.00, 12, 0, True,  "CC", ""),
    ]
    for nm, dp, ld, irv, irl, irs, ref, met, oflt in cases:
        r = run_ada(nm, dp, lte_lead=ld, ir_val=irv, ir_lag=irl, ir_side=irs,
                    refine=ref, metric=met, dtw_win=3, out_filter=oflt)
        ir_results[nm] = r
        print(f"{nm:24s} | {r['TR_detr']:+7.4f} {r['TR_hp3']:+7.4f} {r['TR_dtw3']:+7.4f} | "
              f"{r['HO_detr']:+7.4f} {r['HO_hp3']:+7.4f} {r['HO_s9']:+7.4f} {r['HO_dtw3']:+7.4f} {r['HO_hp3_dtw3']:+7.4f} {r['HO_dtw3_lag']:4.2f}")

    # 4. HO 1960-1970 check for IODW at best_w_lead
    print("\n=== 4. HO 1960-1970 CROSS-CHECK (IODW & IODE) ===")
    ho60 = {}
    for nm, dp, ld, irv in [
        ("IODW_HO1960_ZS", iodw_detr, best_w_lead, 0.0),
        ("IODE_HO1960_Lm3", iode_detr, -3, 0.0),
        ("IODE_HO1960_Lm5", iode_detr, -5, 0.0),
    ]:
        r = run_ada(nm, dp, lte_lead=ld, ir_val=irv, train_start=1960.0, train_end=1970.0, exclude=True)
        ho60[nm] = r
        print(f"{nm:24s} | {r['TR_detr']:+7.4f} {r['TR_hp3']:+7.4f} {r['TR_dtw3']:+7.4f} | "
              f"{r['HO_detr']:+7.4f} {r['HO_hp3']:+7.4f} {r['HO_s9']:+7.4f} {r['HO_dtw3']:+7.4f} {r['HO_hp3_dtw3']:+7.4f} {r['HO_dtw3_lag']:4.2f}")

    out = {
        "decomp": decomp,
        "best_iodw_lead": best_w_lead,
        "iodw_leads": iodw_leads,
        "ir_dtw_cases": ir_results,
        "ho1960": ho60,
    }
    out_path = BASE / "iod_ir_dtw_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
