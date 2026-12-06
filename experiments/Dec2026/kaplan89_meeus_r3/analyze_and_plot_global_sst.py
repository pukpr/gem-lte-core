#!/usr/bin/env python3
"""
Apportion all 89 Kaplan SST MEEUS_R3 Quads -> Global SST & Compare vs. Consensus
================================================================================
Computes exact ocean-area-weighted Global SST for:
  - SWEEP_A_Uniform_HO2000    (Train 1880-2000, Forward HO 2000-2023)
  - SWEEP_B_BasinAware_HO2000 (Pacific/Indian MEEUS_R3 + Atlantic AMO+Mt+CW, HO 2000-2023)
  - SWEEP_C_Uniform_EX1950    (Train 1950-2023, 70-yr Backward OOB 1880-1949)

Compares against Kaplan SST, HadSST 4.2, NOAA ERSST v5, and the 3-dataset Consensus
(and against the prior Oct2026_quad5_besk dLOD+Bessel 89-quad benchmark), then renders:
  1. kaplan89_meeus_r3_global_sst.png
  2. kaplan89_meeus_r3_quad_map.png
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc4

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/kaplan89_meeus_r3"
RAW = EXP / "Oct2026_quad5_refine/_global_sst/raw"
PRIOR_TXT = EXP / "Oct2026_quad5_besk/_global_sst/global_sst_monthly_1880.txt"

sys.path.insert(0, str(EXP / "Sep2026"))
import global_sst_from_quads as G


def load_kaplan_from(nc_path: Path, min_year: float = 1880.0):
    ds = nc4.Dataset(nc_path)
    lat = ds.variables["lat"][:].astype(float)
    lon = ds.variables["lon"][:].astype(float)
    tv = ds.variables["time"]
    cal = nc4.num2date(tv[:], tv.units)
    dates = np.array([c.year + (c.month - 1) / 12.0 for c in cal])
    keep = dates >= min_year
    sst = ds.variables["sst"][keep]
    return np.array([G.month_key(x) for x in dates[keep]]), sst, lat, lon


def rebase_1961_1990(d):
    out = dict(d)
    for m in range(12):
        base = [v for k, v in d.items() if k % 12 == m and 1961 * 12 <= k < 1991 * 12 and np.isfinite(v)]
        mu = float(np.mean(base))
        for k in d:
            if k % 12 == m:
                out[k] = d[k] - mu
    return out


def detr_lin(t, y):
    return y - np.polyval(np.polyfit(t, y, 1), t)


def oob_sig(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok] - np.mean(x[ok]), y[ok] - np.mean(y[ok])
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    r1x = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r1y = float(np.corrcoef(y[:-1], y[1:])[0, 1])
    n_eff = max(3.0, min(float(n), n * (1.0 - r1x * r1y) / max(1.0 + r1x * r1y, 1e-6)))
    t_stat = r * math.sqrt((n_eff - 2.0) / max(1.0 - r * r, 1e-12))
    p = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return r, n_eff, p


def ma12(x):
    return np.convolve(x, np.ones(12) / 12.0, mode="valid")


def eval_windows(t, mod, ref, windows):
    out = {}
    for label, t0, t1 in windows:
        m = (t >= t0) & (t <= t1) & np.isfinite(mod) & np.isfinite(ref)
        a, b = mod[m], ref[m]
        tt = t[m]
        r_raw = float(np.corrcoef(a, b)[0, 1])
        rms = float(np.sqrt(np.mean((a - b) ** 2)))
        r_12 = float(np.corrcoef(ma12(a), ma12(b))[0, 1]) if len(a) >= 24 else float("nan")
        r_det, neff, pval = oob_sig(detr_lin(tt, a), detr_lin(tt, b))
        out[label] = {
            "n": int(m.sum()), "CC_raw": round(r_raw, 4), "RMS": round(rms, 4),
            "CC_12mo": round(r_12, 4), "CC_detr": round(r_det, 4),
            "N_eff": round(neff, 1), "p": float(f"{pval:.2e}"),
        }
    return out


def main():
    nc_1950 = G.load_kaplan(EXP / "Feb2026/k_sst/sst.mean.anom.nc")
    kk_full, sst_full, lat_full, _ = load_kaplan_from(EXP / "Feb2026/k_sst/sst.mean.anom.nc", 1880.0)
    kap = rebase_1961_1990(dict(zip(kk_full, G.global_mean(sst_full, lat_full))))
    had = rebase_1961_1990({
        int(r[0]) * 12 + int(r[1]) - 1: float(r[2])
        for r in np.genfromtxt(RAW / "hadsst4_globe.csv", delimiter=",", skip_header=1)
    })
    noaa_raw = {}
    for line in open(RAW / "noaa_ocean.csv"):
        x = line.strip().split(",")
        if len(x) == 2 and x[0].isdigit():
            noaa_raw[int(x[0][:4]) * 12 + int(x[0][4:]) - 1] = float(x[1])
    noaa = rebase_1961_1990(noaa_raw)

    sweeps = ["SWEEP_A_Uniform_HO2000", "SWEEP_B_BasinAware_HO2000", "SWEEP_C_Uniform_EX1950"]
    series = {}
    metrics = {}

    for sw in sweeps:
        quads = G.load_quads(OUT / sw)
        weights, _ = G.ocean_area_weights(sorted(quads), nc_1950)
        keys = np.arange(
            min(G.month_key(q["dates"][0]) for q in quads.values()),
            max(G.month_key(q["dates"][-1]) for q in quads.values()) + 1,
        )
        mod_raw, _ = G.prorate(quads, weights, "model", keys)
        mod_d = rebase_1961_1990(dict(zip(keys, mod_raw)))

        common = [k for k in keys if k in kap and k in had and k in noaa and np.isfinite(mod_d[k])
                  and np.isfinite(kap[k]) and np.isfinite(had[k]) and np.isfinite(noaa[k])]
        t = np.array(common) / 12.0
        m_arr = np.array([mod_d[k] for k in common])
        cons = np.array([(kap[k] + had[k] + noaa[k]) / 3.0 for k in common])
        kap_a = np.array([kap[k] for k in common])

        series[sw] = (t, m_arr, cons, kap_a)
        if "HO2000" in sw:
            wins = [
                ("Train 1880-2000",     1880.0, 2000.0),
                ("HO 2000-2023",        2000.5, 2023.0),
                ("Post-XLSM 2018.6-23", 2018.6, 2023.0),
                ("Full 1880-2023",      1880.0, 2023.0),
            ]
        else:
            wins = [
                ("Fit 1950-2023",       1950.0, 2023.0),
                ("OOB 1880-1949",       1880.0, 1949.5),
                ("OOB 1915-1949",       1915.0, 1949.5),
                ("Full 1880-2023",      1880.0, 2023.0),
            ]
        metrics[sw] = {
            "vs_consensus": eval_windows(t, m_arr, cons, wins),
            "vs_kaplan":    eval_windows(t, m_arr, kap_a, wins),
        }

        print(f"\n=== {sw} — Apportioned 89-Quad Global SST vs. 3-Dataset Consensus ===")
        for wname, st in metrics[sw]["vs_consensus"].items():
            print(f"  {wname:20s} (n={st['n']:4d}): raw CC={st['CC_raw']:+.4f} (RMS {st['RMS']:.3f} C) | 12mo={st['CC_12mo']:+.4f} | detr={st['CC_detr']:+.4f} (p={st['p']:.2e}, Neff={st['N_eff']:.0f})")

    (OUT / "global_sst_meeus_r3_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved global_sst_meeus_r3_metrics.json")

    # === FIGURE 1: Global SST 3-Panel Comparison ===
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.5,
    })
    fig, axes = plt.subplots(3, 1, figsize=(14, 10.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1.0, 1.1], "hspace": 0.30})

    # Panel A: Forward Holdout (1880-2000 -> 2000-2023) Raw Global SST
    tA, mA, cA, _ = series["SWEEP_A_Uniform_HO2000"]
    tB, mB, cB, _ = series["SWEEP_B_BasinAware_HO2000"]
    ax = axes[0]
    ax.axvspan(2000.0, 2023.1, color="#fef3c7", alpha=0.55, zorder=0, label="Forward Holdout (2000–2023)")
    ax.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
    ax.plot(tA, cA, color="#2c3e50", lw=0.85, alpha=0.78, label="Observed Global SST Consensus (Kaplan+HadSST+NOAA)")
    ax.plot(tA, mA, color="#d95319", lw=1.15, alpha=0.92,
            label=f"Uniform MEEUS_R3 (89 quads, besk=0): Full r={metrics['SWEEP_A_Uniform_HO2000']['vs_consensus']['Full 1880-2023']['CC_raw']:+.3f}, HO r={metrics['SWEEP_A_Uniform_HO2000']['vs_consensus']['HO 2000-2023']['CC_raw']:+.3f}")
    ax.plot(tB, mB, color="#2b6cb0", lw=1.05, ls="--", alpha=0.88,
            label=f"Basin-Aware MEEUS_R3 (Atl AMO+Mt+CW): Full r={metrics['SWEEP_B_BasinAware_HO2000']['vs_consensus']['Full 1880-2023']['CC_raw']:+.3f}, HO r={metrics['SWEEP_B_BasinAware_HO2000']['vs_consensus']['HO 2000-2023']['CC_raw']:+.3f}")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel("Global SST Anom (°C)")
    ax.set_title("A. Apportioned 89-Quad Global SST (Train 1880–2000, Forward Holdout 2000–2023, No Bessel, No Accel)",
                 loc="left", fontweight="bold", fontsize=10.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4, ncol=2)

    # Panel B: Linearly Detrended Interannual–Multidecadal Variability (SWEEP_A & SWEEP_B)
    ax = axes[1]
    ax.axvspan(2000.0, 2023.1, color="#fef3c7", alpha=0.55, zorder=0)
    ax.axvline(2000.0, color="#b45309", lw=1.0, ls="--", zorder=1)
    ax.plot(tA, detr_lin(tA, cA), color="#2c3e50", lw=0.8, alpha=0.75, label="Detrended Consensus SST")
    ax.plot(tA, detr_lin(tA, mA), color="#d95319", lw=1.15, alpha=0.92,
            label=f"Uniform MEEUS_R3 detr: Full r={metrics['SWEEP_A_Uniform_HO2000']['vs_consensus']['Full 1880-2023']['CC_detr']:+.3f}, HO detr={metrics['SWEEP_A_Uniform_HO2000']['vs_consensus']['HO 2000-2023']['CC_detr']:+.3f}")
    ax.plot(tB, detr_lin(tB, mB), color="#2b6cb0", lw=1.0, ls="--", alpha=0.88,
            label=f"Basin-Aware MEEUS_R3 detr: Full r={metrics['SWEEP_B_BasinAware_HO2000']['vs_consensus']['Full 1880-2023']['CC_detr']:+.3f}, HO detr={metrics['SWEEP_B_BasinAware_HO2000']['vs_consensus']['HO 2000-2023']['CC_detr']:+.3f}")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel("Detrended SST (°C)")
    ax.set_title("B. Linearly Detrended Global SST — Interannual & Multidecadal Skill (Zero Trend Contribution)",
                 loc="left", fontweight="bold", fontsize=10.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)

    # Panel C: Backward 70-Year Extrapolation (Train 1950-2023 -> OOB 1880-1949) vs Prior dLOD Benchmark
    tC, mC, cC, _ = series["SWEEP_C_Uniform_EX1950"]
    ax = axes[2]
    ax.axvspan(1880.0, 1950.0, color="#fee2e2", alpha=0.55, zorder=0, label="70-yr Backward OOB (1880–1949)")
    ax.axvline(1950.0, color="#b91c1c", lw=1.0, ls="--", zorder=1)
    ax.plot(tC, cC, color="#2c3e50", lw=0.85, alpha=0.78, label="Observed Global SST Consensus")
    ax.plot(tC, mC, color="#d95319", lw=1.2, alpha=0.95,
            label=f"MEEUS_R3 (Train 1950–2023, ACCEL=FALSE): Fit r={metrics['SWEEP_C_Uniform_EX1950']['vs_consensus']['Fit 1950-2023']['CC_raw']:+.3f}, OOB 1880–1949 r={metrics['SWEEP_C_Uniform_EX1950']['vs_consensus']['OOB 1880-1949']['CC_raw']:+.3f} (detr={metrics['SWEEP_C_Uniform_EX1950']['vs_consensus']['OOB 1880-1949']['CC_detr']:+.3f})")
    if PRIOR_TXT.exists():
        pr = np.loadtxt(PRIOR_TXT, comments="#")
        ax.plot(pr[:, 0], pr[:, 2], color="#16a34a", lw=0.95, ls=":", alpha=0.85,
                label="Prior dLOD+Bessel 89-Quad (noparab): Fit +0.970, OOB 1880–1949 +0.421 (detr +0.244)")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel("Global SST Anom (°C)")
    ax.set_xlabel("Year")
    ax.set_xlim(1880, 2023.1)
    ax.set_title("C. 70-Year Backward OOB Extrapolation (Train 1950–2023 → OOB 1880–1949) vs. Prior dLOD+Bessel 89-Quad Benchmark",
                 loc="left", fontweight="bold", fontsize=10.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, ncol=1)

    fig.suptitle("Global SST from 89 Apportioned Kaplan SST Quads — Analytic Bessel-Free TIDES=MEEUS_R3",
                 fontsize=12.2, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(OUT / "kaplan89_meeus_r3_global_sst.png", dpi=160, facecolor="white")
    print("Saved kaplan89_meeus_r3_global_sst.png")

    # === FIGURE 2: 89-Quad Global Skill Map ===
    summ = json.loads((OUT / "kaplan89_meeus_r3_summary.json").read_text())
    swA = summ["SWEEP_A_Uniform_HO2000"]
    swB = summ["SWEEP_B_BasinAware_HO2000"]

    fig2, (axm1, axm2) = plt.subplots(2, 1, figsize=(13.5, 8.6), gridspec_kw={"hspace": 0.28})
    for axm, sw_d, title in [
        (axm1, swA, "A. Uniform TIDES=MEEUS_R3 — 89 Kaplan Quads Forward Holdout r (2000–2023)"),
        (axm2, swB, "B. Basin-Aware MEEUS_R3 (Atlantic AMO+Mt+CW) — 89 Kaplan Quads Forward Holdout r (2000–2023)"),
    ]:
        lons = [v["lon"] if v["lon"] >= 0 else v["lon"] + 360 for v in sw_d.values()]
        lats = [v["lat"] for v in sw_d.values()]
        hos  = [v["HO"] for v in sw_d.values()]
        sc = axm.scatter(lons, lats, c=hos, cmap="RdBu_r", vmin=-0.5, vmax=0.7,
                         s=260, marker="s", edgecolors="#333333", linewidths=0.5)
        for lo, la, val in zip(lons, lats, hos):
            axm.text(lo, la, f"{val:+.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if abs(val) > 0.35 else "#111111", fontweight="bold")
        cbar = plt.colorbar(sc, ax=axm, pad=0.015, fraction=0.025)
        cbar.set_label("Holdout r (2000–2023)")
        axm.set_xlim(0, 360)
        axm.set_ylim(-70, 90)
        axm.set_xticks(range(0, 361, 40))
        axm.set_xticklabels([f"{x}°E" if x <= 180 else f"{360-x}°W" for x in range(0, 361, 40)])
        axm.set_ylabel("Latitude (°)")
        axm.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
        pos_cnt = sum(1 for v in hos if v > 0)
        axm.set_title(f"{title}  [Mean HO = {np.mean(hos):+.3f}, {pos_cnt}/89 positive]",
                      loc="left", fontweight="bold", fontsize=10.5)
    axm2.set_xlabel("Longitude")
    fig2.suptitle("Global 89-Quad Kaplan SST Holdout Skill Map (Bessel-Free TIDES=MEEUS_R3)",
                  fontsize=12, fontweight="bold", y=0.99)
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    fig2.savefig(OUT / "kaplan89_meeus_r3_quad_map.png", dpi=160, facecolor="white")
    print("Saved kaplan89_meeus_r3_quad_map.png")


if __name__ == "__main__":
    main()
