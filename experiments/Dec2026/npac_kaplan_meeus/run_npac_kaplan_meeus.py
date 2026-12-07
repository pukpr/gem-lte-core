#!/usr/bin/env python3
"""
Sweep all 17 North Pacific Kaplan SST quads (20N, 40N, 60N; 130E-110W) using
TIDES=MEEUS_MAIN (NM=2, 54 DOF) and TIDES=MEEUS_R3 (NM=2, 53 DOF), comparing:
  - TREND=FALSE vs TREND=TRUE (Train 1882-2000, strictly OOS Holdout 2000-2023)
  - Detrended OOS holdout skill (HO_detr) & DTW+-3m
  - 2-Timescale manifold (fast + 12-mo slow) & 12-mo smoothed skill
"""
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/npac_kaplan_meeus"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QUAD_SRC = ROOT / "Feb2026/k_sst"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())

# Reuse exact Ada manifolds from pdo_meeus (1880.0 - 2022.083333) or extend if needed
PDO_MAIN_CSV = ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv"
PDO_R3_CSV   = ROOT / "Dec2026/pdo_meeus/ada_r3_nm2/lte_results.csv"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend(t, y):
    c = np.polyfit(t, y, 1)
    return y - np.polyval(c, t)


def ma_n(y, n):
    if n <= 1:
        return y.copy()
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")[:len(y)]


def leaky_int(x, tau_mo):
    a = np.exp(-1.0 / tau_mo)
    y = np.zeros_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = a * y[i - 1] + (1.0 - a) * x[i]
    return y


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
            if i == 0 and j == 0: continue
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
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1])


def circ_shift_z(x, y, n_null=120):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    r0 = corr(xv, yv)
    n = len(xv)
    max_yr = n // 12
    shifts = [12 * k for k in range(2, max(3, max_yr - 1))]
    if len(shifts) > n_null:
        idxs = np.linspace(0, len(shifts) - 1, n_null).astype(int)
        shifts = [shifts[i] for i in idxs]
    nulls = [corr(xv, np.roll(yv, s)) for s in shifts]
    mu = float(np.mean(nulls)); sd = float(np.std(nulls) + 1e-9)
    return r0, (r0 - mu) / sd


def fit_ols(t, obs, F, ks, m_tr, trend=False, extra_cols=None):
    cols = [np.ones(len(t)), F]
    if trend:
        cols.append((t - 1950.0) / 100.0)
    for k in ks:
        cols.append(np.sin(k * F))
        cols.append(np.cos(k * F))
    if extra_cols is not None:
        cols.extend(extra_cols)
    X = np.column_stack(cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
    return X @ w


def main():
    a_m = np.loadtxt(PDO_MAIN_CSV, delimiter=",")
    a_r = np.loadtxt(PDO_R3_CSV, delimiter=",")
    t_F = a_m[:, 0]
    F_main = a_m[:, 3]
    F_r3   = a_r[:, 3]

    k_main_2 = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"][:2]]
    k_r3_2   = [2.0 * np.pi * x for x in [1.81571836166875, 6.44275142042885]]

    # Precompute 2-TS extra cols (12-mo leaky integrator on F and windings)
    ex_main = [
        leaky_int(F_main, 12.0), leaky_int(F_main, 60.0),
        leaky_int(np.sin(k_main_2[0] * F_main), 12.0), leaky_int(np.cos(k_main_2[0] * F_main), 12.0),
        leaky_int(np.sin(k_main_2[1] * F_main), 12.0), leaky_int(np.cos(k_main_2[1] * F_main), 12.0),
    ]
    ex_r3 = [
        leaky_int(F_r3, 12.0), leaky_int(F_r3, 60.0),
        leaky_int(np.sin(k_r3_2[0] * F_r3), 12.0), leaky_int(np.cos(k_r3_2[0] * F_r3), 12.0),
        leaky_int(np.sin(k_r3_2[1] * F_r3), 12.0), leaky_int(np.cos(k_r3_2[1] * F_r3), 12.0),
    ]

    # Discover all 17 North Pacific Kaplan quads
    quads = []
    for p in sorted(QUAD_SRC.iterdir()):
        if not p.is_dir(): continue
        m = re.match(r"k([NS])(\d+)_([EW])(\d+)", p.name)
        if not m: continue
        lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
        lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
        lon360 = lon % 360
        if lat >= 20 and 120 <= lon360 <= 255:
            quads.append((lat, lon360, lon, p.name, p / f"{p.name}.dat"))

    print(f"=== 17 NORTH PACIFIC KAPLAN SST QUADS: TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3 (1950-2022) ===")
    print(f"{'Quad':<11s} {'Lat':>4s} {'Lon':>5s} {'Tr%':>4s} | "
          f"{'MAIN(F) TR/HO':>13s} {'HO_d':>6s} | {'R3(F) TR/HO':>13s} {'HO_d':>6s} | "
          f"{'MAIN(T) TR/HO':>13s} | {'MAIN 2TS+12m TR/HO':>18s}")
    print("-" * 112)

    rows = []
    for lat, lon360, lon, qname, qpath in sorted(quads):
        dat = np.loadtxt(qpath)
        tq, yq = dat[:, 0], dat[:, 1]
        # Align onto t_F grid over actual observation span (1950.0 - 2022.083)
        y_al = np.interp(t_F, tq, yq)
        m_tr = (t_F >= 1950.0) & (t_F < 2000.0)
        m_ho = (t_F >= 2000.0) & (t_F <= min(2022.084, tq[-1] + 0.01))

        tr_r2 = corr(t_F[m_tr | m_ho], y_al[m_tr | m_ho]) ** 2 * 100.0

        # TREND=FALSE
        pm_f = fit_ols(t_F, y_al, F_main, k_main_2, m_tr, trend=False)
        pr_f = fit_ols(t_F, y_al, F_r3,   k_r3_2,   m_tr, trend=False)

        # TREND=TRUE
        pm_t = fit_ols(t_F, y_al, F_main, k_main_2, m_tr, trend=True)
        pr_t = fit_ols(t_F, y_al, F_r3,   k_r3_2,   m_tr, trend=True)

        # 2-TS (TREND=TRUE) & 12-mo smoothed
        pm_2ts = fit_ols(t_F, y_al, F_main, k_main_2, m_tr, trend=True, extra_cols=ex_main)
        pr_2ts = fit_ols(t_F, y_al, F_r3,   k_r3_2,   m_tr, trend=True, extra_cols=ex_r3)

        y_ho_d = detrend(t_F[m_ho], y_al[m_ho])
        ho_d_m = corr(y_ho_d, detrend(t_F[m_ho], pm_f[m_ho]))
        ho_d_r = corr(y_ho_d, detrend(t_F[m_ho], pr_f[m_ho]))

        tr_mf, ho_mf = corr(y_al[m_tr], pm_f[m_tr]), corr(y_al[m_ho], pm_f[m_ho])
        tr_rf, ho_rf = corr(y_al[m_tr], pr_f[m_tr]), corr(y_al[m_ho], pr_f[m_ho])
        tr_mt, ho_mt = corr(y_al[m_tr], pm_t[m_tr]), corr(y_al[m_ho], pm_t[m_ho])
        tr_rt, ho_rt = corr(y_al[m_tr], pr_t[m_tr]), corr(y_al[m_ho], pr_t[m_ho])

        y12 = ma_n(y_al, 12)
        pm12 = ma_n(pm_2ts, 12)
        tr_m12, ho_m12 = corr(y12[m_tr], pm12[m_tr]), corr(y12[m_ho], pm12[m_ho])
        _, z_mf = circ_shift_z(y_al[m_ho], pm_f[m_ho])
        dtw_mf = dtw_band_corr(y_al[m_ho], pm_f[m_ho], w=3)

        print(f"{qname:<11s} {lat:+4d} {lon:+5d} {tr_r2:3.0f}% | "
              f"{tr_mf:+.3f}/{ho_mf:+.3f} {ho_d_m:+.3f} | {tr_rf:+.3f}/{ho_rf:+.3f} {ho_d_r:+.3f} | "
              f"{tr_mt:+.3f}/{ho_mt:+.3f} | {tr_m12:+.3f} / {ho_m12:+.3f}")

        rows.append({
            "quad": qname, "lat": lat, "lon": lon, "lon360": lon360, "trend_r2_pct": tr_r2,
            "main_F_TR": tr_mf, "main_F_HO": ho_mf, "main_F_HO_detr": ho_d_m, "main_F_HO_Z": z_mf, "main_F_HO_DTW3": dtw_mf,
            "r3_F_TR": tr_rf, "r3_F_HO": ho_rf, "r3_F_HO_detr": ho_d_r,
            "main_T_TR": tr_mt, "main_T_HO": ho_mt,
            "r3_T_TR": tr_rt, "r3_T_HO": ho_rt,
            "main_2TS_raw_TR": corr(y_al[m_tr], pm_2ts[m_tr]), "main_2TS_raw_HO": corr(y_al[m_ho], pm_2ts[m_ho]),
            "main_2TS_12m_TR": tr_m12, "main_2TS_12m_HO": ho_m12,
            "r3_2TS_12m_TR": corr(y12[m_tr], ma_n(pr_2ts, 12)[m_tr]), "r3_2TS_12m_HO": corr(y12[m_ho], ma_n(pr_2ts, 12)[m_ho]),
            "obs": y_al.tolist(), "pred_main_T": pm_t.tolist(), "pred_main_F": pm_f.tolist(),
            "pred_r3_T": pr_t.tolist(), "pred_r3_F": pr_f.tolist(), "pred_main_2TS": pm_2ts.tolist(),
        })

    print("-" * 112)
    print(f"MEAN (17 quads): "
          f"MAIN(F) TR {np.mean([r['main_F_TR'] for r in rows]):+.3f} / HO {np.mean([r['main_F_HO'] for r in rows]):+.3f} (HO_d {np.mean([r['main_F_HO_detr'] for r in rows]):+.3f}) | "
          f"R3(F) TR {np.mean([r['r3_F_TR'] for r in rows]):+.3f} / HO {np.mean([r['r3_F_HO'] for r in rows]):+.3f} (HO_d {np.mean([r['r3_F_HO_detr'] for r in rows]):+.3f}) | "
          f"MAIN(T) TR {np.mean([r['main_T_TR'] for r in rows]):+.3f} / HO {np.mean([r['main_T_HO'] for r in rows]):+.3f} | "
          f"MAIN 2TS+12m TR {np.mean([r['main_2TS_12m_TR'] for r in rows]):+.3f} / HO {np.mean([r['main_2TS_12m_HO'] for r in rows]):+.3f}")

    out_path = OUT_DIR / "npac_kaplan_meeus_results.json"
    out_path.write_text(json.dumps({"t": t_F.tolist(), "quads": rows}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
