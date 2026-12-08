#!/usr/bin/env python3
"""
Minimal 10-Harmonic Draconic WARNE_18 Fit on baltic_3pt_na.dat with F9=1
========================================================================
Tests whether activating the Bessel impulse + AR2 IIR channel (impA, impB,
besk ~ 0.20, IIR_AR2=TRUE, ltep ~ [0.05, -0.01, -0.20]) on the Draconic
WARNE_18 free-form LPAP manifold (DLOD_REF=TRUE, YEAR=365.2450 d) matches
baltic_gauges4's 10-harmonic efficiency (TR ~ +0.755 with F9=1).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/bal4_meeus_drac"
ENSO_OPT = EXP / "Feb2026/enso_opt"
BAL_DAT = (EXP / "Dec2026/data/baltic_3pt_na.dat").resolve()
DRAC_P = json.loads((OUT / "FF_S2_H6_2000/lt.exe.p").read_text())
BG4_P = json.loads((EXP / "Dec2026/baltic_gauges4/lt.exe.p").read_text())

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def run_drac10(args):
    tag, use_iir_besk, maxh, exclude, t_start, t_end, rounds, iters, lam = args
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_DAT, wd / "baltic_3pt_na.dat")

    if use_iir_besk:
        # Take baltic_gauges4's active Bessel + impulse + IIR manifold structure,
        # but REPLACE lpap strictly with our Draconic WARNE_18 free-form LPAP!
        p = json.loads(json.dumps(BG4_P))
        p["lpap"] = json.loads(json.dumps(DRAC_P["lpap"]))
        p["harm"] = [10.0, 39.0, 4.0, 21.0, 9.0, 42.0, 36.0, 24.0, 31.0, 41.0]
        p["ltep"] = [0.05, -0.01, -0.20]
        p["besk"] = 0.20
    else:
        # Pure algebraic Draconic WARNE_18 (IIR_AR2=FALSE, impA=impB=0, besk=0)
        p = json.loads(json.dumps(DRAC_P))
        k1 = float(p["ltep"][0])
        p["ltep"] = [k1, k1 * 1.6180339, k1 * 2.4142135]
        p["harm"] = [float(h) for h in [2, 4, 6, 9, 10, 14, 20, 24, 31, 41]]
        p["besk"] = 0.0
        p["IR"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * 10)
    yr_corr = OPT_YEAR - ADA_YEAR_BASE
    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {maxh}
NH                             "{nh_str}"
NM                             3
YEAR                           {yr_corr:.8f}
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           1
CLIMATE_INDEX                  baltic_3pt_na.dat
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        {"TRUE" if use_iir_besk else "FALSE"}
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             1
WRIDGE                         0.0
"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE" if exclude else "FALSE",
        "TRAIN_START": f"{t_start:.1f}",
        "TRAIN_END": f"{t_end:.1f}",
        "MATHIEU_ANN": "TRUE",
        "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "2",
        "TIMEOUT": "0",
        "REFINE": "TRUE",
        "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_LAM": f"{lam}",
        "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    if exclude:
        m_ho = (t >= t_start) & (t < t_end)
        m_tr = ~m_ho
    else:
        m_tr = (t >= t_start) & (t < t_end)
        m_ho = ~m_tr

    raw = np.loadtxt(BAL_DAT)[:, 1]
    p_fin = json.loads((wd / "lt.exe.p").read_text())
    return {
        "tag": tag,
        "use_iir_besk": use_iir_besk,
        "maxh": maxh,
        "exclude": exclude,
        "split": f"HO {int(t_start)}-{int(t_end)}" if exclude else f"TR {int(t_start)}-{int(t_end)}",
        "TR": round(corr(o[m_tr], m[m_tr]), 4),
        "HO": round(corr(o[m_ho], m[m_ho]), 4),
        "Full": round(corr(o, m), 4),
        "TR_raw": round(corr(raw[m_tr], m[m_tr]), 4),
        "HO_raw": round(corr(raw[m_ho], m[m_ho]), 4),
        "besk": round(float(p_fin.get("besk", 0.0)), 4),
        "impA": round(float(p_fin.get("impA", 0.0)), 3),
        "impB": round(float(p_fin.get("impB", 0.0)), 3),
        "ltep": [round(float(x), 4) for x in p_fin.get("ltep", [])],
        "harms": sorted([int(round(x)) for x in p_fin.get("harm", [])]),
        "t": t.tolist(),
        "obs": o.tolist(),
        "mod": m.tolist(),
    }


def plot_results(runs):
    # Reference baltic_gauges4 (dLOD Z52, 10 harmonics, F9=1, HO 1960-1970)
    bg4 = np.loadtxt(EXP / "Dec2026/baltic_gauges4/lte_results.1.csv", delimiter=",")
    t4, m4, o4 = bg4[:, 0], bg4[:, 1], bg4[:, 2]
    tr4 = (t4 < 1960.0) | (t4 >= 1970.0)
    ho4 = (t4 >= 1960.0) & (t4 < 1970.0)
    bg4_tr, bg4_ho = corr(o4[tr4], m4[tr4]), corr(o4[ho4], m4[ho4])

    # Pick the best 2000-HO run and the 60-70-HO run
    r2000 = max([r for r in runs if not r["exclude"]], key=lambda x: x["TR"])
    r6070 = [r for r in runs if r["exclude"]][0]

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 10,
    })

    fig, axes = plt.subplots(3, 1, figsize=(14, 11.5),
                             gridspec_kw={"height_ratios": [1.2, 1.05, 1.0], "hspace": 0.38})

    # Panel A: Full 1880-2026 span of best 10-harmonic Draconic F9=1 fit (Train 1880-2000)
    ax = axes[0]
    t = np.array(r2000["t"])
    o = np.array(r2000["obs"])
    m = np.array(r2000["mod"])
    ax.axvspan(2000.0, float(t[-1]) + 0.5, color="#fef3c7", alpha=0.55, label="Holdout (2000–2025)")
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
    ax.plot(t, o, color="#1d4ed8", lw=0.95, alpha=0.88, label="Observed baltic_3pt_na (F9=1, [0.25, 0.5, 0.25])")
    ax.plot(t, m, color="#dc2626", lw=0.95, alpha=0.90,
            label=f"Draconic WARNE_18 10-Harmonic ({r2000['tag']}, besk={r2000['besk']:.3f})")
    ax.set_xlim(1880, 2026.5)
    ax.set_ylabel("Baltic 3-pt MSL (mm)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=2)
    ax.set_title(
        f"A. Minimal 10-Harmonic Draconic Fit on baltic_3pt_na.dat (1880–2026, F9=1)  |  "
        f"TR(1880–2000) = {r2000['TR']:+.4f} (raw {r2000['TR_raw']:+.4f})   HO(2000–25) = {r2000['HO']:+.4f}   Full = {r2000['Full']:+.4f}",
        loc="left", fontweight="bold", fontsize=10.3, color="#0f172a"
    )

    # Panel B: Zoomed 1960-2000 training detail
    ax = axes[1]
    sel = (t >= 1960.0) & (t <= 2000.0)
    r_zoom = corr(o[sel], m[sel])
    ax.plot(t[sel], o[sel], color="#1d4ed8", lw=1.25, alpha=0.90, label="Observed (F9=1)")
    ax.plot(t[sel], m[sel], color="#dc2626", lw=1.20, alpha=0.90, label=f"Draconic 10-Harmonic Model (H={r2000['harms']})")
    ax.set_xlim(1960, 2000)
    ax.set_ylabel("Baltic 3-pt MSL (mm)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=2)
    ax.set_title(
        f"B. Training Detail (1960–2000, F9=1)  |  Sub-window R = {r_zoom:+.4f}  |  "
        f"ltep = {r2000['ltep']}  |  impA={r2000['impA']:.2f}, impB={r2000['impB']:.2f}",
        loc="left", fontweight="bold", fontsize=10.3, color="#0f172a"
    )

    # Panel C: Direct 10-harmonic comparison bar chart
    ax = axes[2]
    items = [
        (r["tag"].replace("DRAC10_", "Drac10\n").replace("_F91", "\n(HO 00-25)").replace("_6070", "\n(HO 60-70)"),
         r["TR"], r["HO"])
        for r in runs
    ]
    items.append(("baltic_gauges4\ndLOD Z52\n(HO 60-70)", bg4_tr, bg4_ho))

    labels = [x[0] for x in items]
    trs = [x[1] for x in items]
    hos = [x[2] for x in items]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, trs, width=w, color="#dc2626", alpha=0.88, label="Train R (F9=1)")
    b2 = ax.bar(x + w / 2, hos, width=w, color="#1d4ed8", alpha=0.82, label="Holdout R (F9=1)")
    ax.axhline(0.75, color="#15803d", ls="--", lw=1.3, label="R = 0.75 Reference")
    ax.axhline(0.0, color="#334155", lw=0.8)
    for rect, v in zip(b1, trs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:+.3f}",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#991b1b")
    for rect, v in zip(b2, hos):
        va = "bottom" if v >= 0 else "top"
        off = 0.015 if v >= 0 else -0.020
        ax.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.3f}",
                ha="center", va=va, fontsize=8.6, color="#1e3a8a")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(-0.22, 1.02)
    ax.set_ylabel("Correlation (R, F9=1)")
    ax.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=3)
    ax.set_title(
        "C. 10-Harmonic Comparison (NM=3, F9=1): Draconic WARNE_18 (Algebraic vs. Active Bessel+IIR) vs. Prior dLOD Z52",
        loc="left", fontweight="bold", fontsize=10.3, color="#0f172a"
    )

    out_png = OUT / "baltic3pt_drac10_f91_fit.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


def main():
    specs = [
        # (tag, use_iir_besk, maxh, exclude, t_start, t_end, rounds, iters, lam)
        ("DRAC10_ALG_F91",      False, 45, False, 1880.0, 2000.0, 5, 16, 0.02),
        ("DRAC10_BESK_IIR_F91", True,  45, False, 1880.0, 2000.0, 5, 16, 0.02),
        ("DRAC10_BESK_IIR_M60", True,  60, False, 1880.0, 2000.0, 5, 18, 0.01),
        ("DRAC10_BESK_IIR_6070",True,  45, True,  1960.0, 1970.0, 5, 16, 0.02),
    ]
    print("=== 10-HARMONIC DRACONIC WARNE_18 SWEEP ON baltic_3pt_na.dat (F9=1) ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_drac10, specs):
            runs.append(r)
            print(f"  {r['tag']:<22s} | iir={int(r['use_iir_besk'])} maxH={r['maxh']} {r['split']:<12s} | "
                  f"TR={r['TR']:+.4f} (raw {r['TR_raw']:+.4f})  HO={r['HO']:+.4f}  Full={r['Full']:+.4f} | "
                  f"besk={r['besk']:.3f} H={r['harms']}", flush=True)

    out_json = OUT / "baltic3pt_drac10_f91_results.json"
    out_json.write_text(json.dumps({"runs": runs}, indent=2))
    print(f"Saved {out_json}")
    plot_results(runs)


if __name__ == "__main__":
    main()
