#!/usr/bin/env python3
"""
Backdate all 89 Clean Even-Parity MEEUS_R3 Quads (Trained 1950-2000) to 1880-2023
and Replot kaplan89_meeus_r3_global_sst.png Across the Full 1880-2023 Span!
=================================================================================
- Evaluates each polished 1950-2000 SWEEP_EVEN_MEEUS_R3 quad over the full 1880-2023
  template (TEST_ONLY=TRUE, IDATE=1950.0 -> exact algebraic backward IIR to 1880.0!),
  producing BOTH 70-yr backward OOB (1880-1949) AND 23-yr forward HO (2000-2023)
  from a single 50-yr (1950-2000) training window!
- Plots full 1880-2023 span against the 3-dataset Global SST Consensus (Kaplan+HadSST4+NOAA)
  alongside SWEEP_A, SWEEP_B, SWEEP_C_EX1950, and the prior dLOD+Bessel benchmark.
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_M3 = EXP / "Dec2026/kaplan89_meeus_r3"
NEW_EVEN = EXP / "Dec2026/kaplan89_parity_sweep/SWEEP_EVEN_MEEUS_R3"
BACK_DIR = EXP / "Dec2026/kaplan89_parity_sweep/SWEEP_EVEN_MEEUS_R3_1880"
EXTRAP_SRC = EXP / "Oct2026_quad5_besk/_global_sst/extrap1880"
ENSO_OPT = EXP / "Feb2026/enso_opt"
DLOD3 = EXP / "Dec2026/dlod3.dat"
RAW = EXP / "Oct2026_quad5_refine/_global_sst/raw"
PRIOR_TXT = EXP / "Oct2026_quad5_besk/_global_sst/global_sst_monthly_1880.txt"

sys.path.insert(0, str(EXP / "Sep2026"))
import global_sst_from_quads as G
sys.path.insert(0, str(OUT_M3))
import analyze_and_plot_global_sst as A

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
SLATE    = "#475569"


def backdate_one(qname):
    src_wd = NEW_EVEN / qname
    wd = BACK_DIR / qname
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(EXTRAP_SRC / qname / f"{qname}.dat", wd / f"{qname}.dat")
    shutil.copy2(src_wd / "lt.exe.p", wd / "lt.exe.p")
    # Use IDATE 1880.0 so IIR integrates FORWARD from 1880->2023 (no backward 1/Mem^840 blowup!)
    # while keeping TRAIN_START=1950.0, TRAIN_END=2000.0!
    resp_txt = (src_wd / "lt.exe.resp").read_text()
    resp_txt = resp_txt.replace("IDATE                          1950.0", "IDATE                          1880.0")
    resp_txt = resp_txt.replace("INIT_DATE                      1950.0", "INIT_DATE                      1880.0")
    (wd / "lt.exe.resp").write_text(resp_txt)
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1950.0", "TRAIN_END": "2000.0",
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "FALSE", "TEST_ONLY": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)
    return qname


def apportion_dir(sdir, nc_1950):
    quads = G.load_quads(sdir)
    weights, _ = G.ocean_area_weights(sorted(quads), nc_1950)
    keys = np.arange(
        min(G.month_key(q["dates"][0]) for q in quads.values()),
        max(G.month_key(q["dates"][-1]) for q in quads.values()) + 1,
    )
    mod_raw, _ = G.prorate(quads, weights, "model", keys)
    mod_d = A.rebase_1961_1990(dict(zip(keys, mod_raw)))
    t = keys / 12.0
    mod_s = np.array([mod_d[int(k)] for k in keys])
    return keys, t, mod_s


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10.8, fontweight="bold", pad=8, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.2, color="#1e293b")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.2, color="#1e293b")
    ax.tick_params(labelsize=8.4, colors="#334155")


def main():
    BACK_DIR.mkdir(parents=True, exist_ok=True)
    dl = BACK_DIR / "dlod3.dat"
    if not dl.exists():
        dl.symlink_to(DLOD3)

    quads = sorted([p.name for p in NEW_EVEN.iterdir() if p.is_dir() and p.name.startswith("k")])
    print(f"Backdating {len(quads)} clean Even MEEUS_R3 quads (trained 1950-2000) to 1880-2023...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(backdate_one, quads))
    print("Backdating complete.", flush=True)

    # Load 3-dataset Consensus Global SST (1880-2023)
    nc_1950 = G.load_kaplan(EXP / "Feb2026/k_sst/sst.mean.anom.nc")
    kk_full, sst_full, lat_full, _ = A.load_kaplan_from(EXP / "Feb2026/k_sst/sst.mean.anom.nc", 1880.0)
    kap = A.rebase_1961_1990(dict(zip(kk_full, G.global_mean(sst_full, lat_full))))
    had = A.rebase_1961_1990({
        int(r[0]) * 12 + int(r[1]) - 1: float(r[2])
        for r in np.genfromtxt(RAW / "hadsst4_globe.csv", delimiter=",", skip_header=1)
    })
    noaa_raw = {}
    for line in open(RAW / "noaa_ocean.csv"):
        x = line.strip().split(",")
        if len(x) == 2 and x[0].isdigit():
            noaa_raw[int(x[0][:4]) * 12 + int(x[0][4:]) - 1] = float(x[1])
    noaa = A.rebase_1961_1990(noaa_raw)

    keys, t, mod_new = apportion_dir(BACK_DIR, nc_1950)
    _, _, mod_old_a = apportion_dir(OUT_M3 / "SWEEP_A_Uniform_HO2000", nc_1950)
    _, _, mod_old_c = apportion_dir(OUT_M3 / "SWEEP_C_Uniform_EX1950", nc_1950)

    cons = np.array([
        np.nanmean([kap.get(int(k), np.nan), had.get(int(k), np.nan), noaa.get(int(k), np.nan)])
        for k in keys
    ])
    m_base = (t >= 1961.0) & (t < 1991.0) & np.isfinite(cons)
    cons = cons - np.nanmean(cons[m_base])

    # Load prior dLOD+Bessel 89-quad benchmark
    pr = np.loadtxt(PRIOR_TXT, comments="#")
    pr_t, pr_m = pr[:, 0], pr[:, 2]
    pr_m = pr_m - np.nanmean(pr_m[(pr_t >= 1961.0) & (pr_t < 1991.0)])

    windows = [
        ("Full_1880_2023", 1880.0, 2023.0),
        ("OOB_1880_1949",  1880.0, 1949.99),
        ("Train_1950_2000", 1950.0, 1999.99),
        ("HO_2000_2023",   2000.0, 2023.0),
    ]
    ev_new = A.eval_windows(t, mod_new,   cons, windows)
    ev_old = A.eval_windows(t, mod_old_a, cons, windows)
    ev_c   = A.eval_windows(t, mod_old_c, cons, windows)
    print("NEW Clean Even MEEUS_R3 (Train 1950-2000 -> Back OOB 1880-1949 & Fwd HO 2000-2023):")
    for w_k, v in ev_new.items():
        print(f"  {w_k:<16s}: raw={v['CC_raw']:+.3f}, detr={v['CC_detr']:+.3f}, RMS={v['RMS']:.3f}")

    # Plot 3-panel 1880-2023 dashboard
    fig, axes = plt.subplots(3, 1, figsize=(14.6, 11.4), dpi=160, facecolor="white", sharex=True)
    fig.suptitle(
        "Global SST from 89 Apportioned Kaplan SST Quads (1880-2023, Full Monthly) — Clean Even-Parity TIDES=MEEUS_R3",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    # Panel A: Full 1880-2023 (Trained 1950-2000 -> 70-yr Back OOB 1880-1949 & 23-yr Fwd HO 2000-2023!)
    ax = axes[0]
    ax.axvspan(1880.0, 1950.0, color="#fee2e2", alpha=0.38, label="70-yr Backward OOB (1880-1949)")
    ax.axvspan(2000.0, 2023.5, color="#fef3c7", alpha=0.45, label="23-yr Forward HO (2000-2023)")
    ax.plot(t, cons, color=OBS_BLUE, lw=1.0, alpha=0.88, label="Observed Global SST Consensus (Kaplan+HadSST4+NOAA)")
    ax.plot(t, mod_new, color=MOD_RED, lw=1.2, alpha=0.92,
            label=(f"Clean Even MEEUS_R3 (Train 1950-2000, H=1..4): Full {ev_new['Full_1880_2023']['CC_raw']:+.3f} | "
                   f"Back OOB {ev_new['OOB_1880_1949']['CC_raw']:+.3f} | Fwd HO {ev_new['HO_2000_2023']['CC_raw']:+.3f}"))
    ax.plot(t, mod_old_a, color=SLATE, lw=0.85, ls="--", alpha=0.72,
            label=f"Prior Zero-Padded SWEEP_A (Train 1880-2000): Full {ev_old['Full_1880_2023']['CC_raw']:+.3f} | Fwd HO {ev_old['HO_2000_2023']['CC_raw']:+.3f}")
    ax.axvline(1950.0, color="#991b1b", ls="--", lw=1.0)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1880.0, 2023.5)
    style_ax(ax, "A. Dual-Ended Blind Extrapolation (Train 1950-2000 → Back 1880-1949 & Forward 2000-2023)",
             ylabel="Global SST Anom (°C)")
    ax.legend(fontsize=7.7, loc="upper left", frameon=True, facecolor="white", framealpha=0.93)

    # Panel B: Linearly Detrended 1880-2023 (Zero Trend Contribution)
    ax = axes[1]
    ax.axvspan(1880.0, 1950.0, color="#fee2e2", alpha=0.38)
    ax.axvspan(2000.0, 2023.5, color="#fef3c7", alpha=0.45)
    c_dt = A.detr_lin(t, cons)
    n_dt = A.detr_lin(t, mod_new)
    a_dt = A.detr_lin(t, mod_old_a)
    ax.plot(t, c_dt, color=OBS_BLUE, lw=0.95, alpha=0.85, label="Detrended Consensus SST (1880-2023)")
    ax.plot(t, n_dt, color=MOD_RED, lw=1.15, alpha=0.92,
            label=(f"Detrended Clean Even MEEUS_R3: Full {ev_new['Full_1880_2023']['CC_detr']:+.3f} | "
                   f"Back OOB {ev_new['OOB_1880_1949']['CC_detr']:+.3f} | Fwd HO {ev_new['HO_2000_2023']['CC_detr']:+.3f}"))
    ax.plot(t, a_dt, color=SLATE, lw=0.80, ls="--", alpha=0.70,
            label=f"Detrended Prior SWEEP_A: Full {ev_old['Full_1880_2023']['CC_detr']:+.3f} | Fwd HO {ev_old['HO_2000_2023']['CC_detr']:+.3f}")
    ax.axvline(1950.0, color="#991b1b", ls="--", lw=1.0)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    style_ax(ax, "B. Linearly Detrended Global SST (1880-2023) — Pure Interannual & Multidecadal Skill",
             ylabel="Detrended SST (°C)")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white", framealpha=0.93)

    # Panel C: 70-Year Backward OOB Comparison (1880-1949): Clean 1950-2000 vs SWEEP_C 1950-2023 vs Prior dLOD+Bessel
    ax = axes[2]
    ax.axvspan(1880.0, 1950.0, color="#fee2e2", alpha=0.38, label="70-yr Backward OOB (1880-1949)")
    ax.plot(t, cons, color=OBS_BLUE, lw=1.0, alpha=0.88, label="Observed Global SST Consensus")
    ax.plot(t, mod_old_c, color=MOD_RED, lw=1.15, alpha=0.90,
            label=f"MEEUS_R3 (Train 1950-2023, ACCEL=FALSE): OOB 1880-1949 {ev_c['OOB_1880_1949']['CC_raw']:+.3f} (detr {ev_c['OOB_1880_1949']['CC_detr']:+.3f})")
    ax.plot(t, mod_new, color=TEAL, lw=1.05, alpha=0.88,
            label=f"Clean Even MEEUS_R3 (Train 1950-2000 only): OOB 1880-1949 {ev_new['OOB_1880_1949']['CC_raw']:+.3f} (detr {ev_new['OOB_1880_1949']['CC_detr']:+.3f})")
    ax.plot(pr_t, pr_m, color="#16a34a", lw=0.9, ls=":", alpha=0.85,
            label="Prior dLOD+Bessel 89-Quad (noparab): OOB 1880-1949 +0.421 (detr +0.244)")
    ax.axvline(1950.0, color="#991b1b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    style_ax(ax, "C. 70-Year Backward OOB Extrapolation (1880-1949) vs. SWEEP_C & Prior dLOD+Bessel Benchmark",
             ylabel="Global SST Anom (°C)", xlabel="Year")
    ax.legend(fontsize=7.7, loc="upper left", frameon=True, facecolor="white", framealpha=0.93)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = OUT_M3 / "kaplan89_meeus_r3_global_sst.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
