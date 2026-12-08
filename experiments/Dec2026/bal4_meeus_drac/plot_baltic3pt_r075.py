#!/usr/bin/env python3
"""
Harvest all high-winding baltic_3pt_na.dat runs into baltic3pt_r075_results.json
and plot the full-span (1880-2026) full-monthly-resolution R > 0.75 fit.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/bal4_meeus_drac")


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def harvest():
    order = [
        ("B3_NM2_H24_M_F90",    2, 24, False, False),
        ("B3_NM3_H16_M_F90",    3, 16, False, False),
        ("B3_NM3_H20_M_F90",    3, 20, False, False),
        ("B3_NM3_H20_M_F9m1",   3, 20, False, False),
        ("B3_NM3_H28_M_F90",    3, 28, False, False),
        ("B3_NM3_H30_DEEP",     3, 30, False, False),
        ("B3_NM3_H30_SCREEN",   3, 30, True,  False),
        ("B3_NM3_H30_BESK_IIR", 3, 30, True,  True),
    ]
    runs = []
    for tag, nm, nh, scr, iir in order:
        csv = OUT / tag / "lte_results.csv"
        p_path = OUT / tag / "lt.exe.p"
        if not csv.exists() or not p_path.exists():
            continue
        a = np.loadtxt(csv, delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        m_tr, m_ho = t < 2000.0, t >= 2000.0
        pf = json.loads(p_path.read_text())
        harms = sorted([int(round(x)) for x in pf.get("harm", [])])
        runs.append({
            "tag": tag,
            "nm": nm,
            "n_harm": nh,
            "harm_screen": scr,
            "iir_ar2": iir,
            "besk": round(float(pf.get("besk", 0.0)), 4),
            "ltep": [round(float(x), 4) for x in pf.get("ltep", [])],
            "harms": harms,
            "max_harm": max(harms) if harms else 0,
            "TR": round(corr(o[m_tr], m[m_tr]), 4),
            "HO": round(corr(o[m_ho], m[m_ho]), 4),
            "Full": round(corr(o, m), 4),
            "t": t.tolist(),
            "obs": o.tolist(),
            "mod": m.tolist(),
        })
    (OUT / "baltic3pt_r075_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    return runs


def plot_fig(runs):
    best = [r for r in runs if r["tag"] == "B3_NM3_H30_BESK_IIR"][0]
    t = np.array(best["t"])
    o = np.array(best["obs"])
    m = np.array(best["mod"])

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 10,
    })

    fig, axes = plt.subplots(3, 1, figsize=(14, 11.5),
                             gridspec_kw={"height_ratios": [1.25, 1.05, 1.0], "hspace": 0.36})

    # Panel A: Full 1880-2026 full monthly resolution
    ax = axes[0]
    ax.axvspan(2000.0, float(t[-1]) + 0.5, color="#fef3c7", alpha=0.55, label="Holdout (2000–2025, ignored)")
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.1)
    ax.plot(t, o, color="#1d4ed8", lw=0.85, alpha=0.85, label="Observed baltic_3pt_na (monthly, no boxcar)")
    ax.plot(t, m, color="#dc2626", lw=0.85, alpha=0.88,
            label=f"Model B3_NM3_H30_BESK_IIR (NM=3, H=30, maxH=54, besk={best['besk']:.3f})")
    ax.set_xlim(1880, 2026.5)
    ax.set_ylabel("Baltic 3-pt MSL (mm)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=2)
    ax.set_title(
        f"A. Full-Span High-Winding Fit on baltic_3pt_na.dat (1880–2026, Full Monthly Resolution, F9=0)  |  "
        f"Train 1880–2000 R = {best['TR']:+.4f}   HO 2000–2025 R = {best['HO']:+.4f}   Full R = {best['Full']:+.4f}",
        loc="left", fontweight="bold", fontsize=10.5, color="#0f172a"
    )

    # Panel B: Zoomed 1960-2000 training detail
    ax = axes[1]
    sel = (t >= 1960.0) & (t <= 2000.0)
    r_zoom = corr(o[sel], m[sel])
    ax.plot(t[sel], o[sel], color="#1d4ed8", lw=1.2, alpha=0.9, label="Observed (monthly)")
    ax.plot(t[sel], m[sel], color="#dc2626", lw=1.15, alpha=0.9, label="High-Winding Model (monthly)")
    ax.set_xlim(1960, 2000)
    ax.set_ylabel("Baltic 3-pt MSL (mm)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92, ncol=2)
    ax.set_title(
        f"B. Training Detail (1960–2000, Full Monthly Resolution)  |  Sub-window R = {r_zoom:+.4f}  |  "
        f"ltep = {best['ltep']}  |  Screened H = 2..54 (30 harmonics)",
        loc="left", fontweight="bold", fontsize=10.5, color="#0f172a"
    )

    # Panel C: Winding-Capacity Ladder (Train R vs Holdout R)
    ax = axes[2]
    ladder = [
        ("Baseline\nNM=1 H=6",       0.5160,  0.2350),
        ("NM=2 H=24\nmaxH=41",       None,    None),
        ("NM=3 H=16\nmaxH=21",       None,    None),
        ("NM=3 H=20\nmaxH=29",       None,    None),
        ("NM=3 H=28\nmaxH=52",       None,    None),
        ("NM=3 H=30\nDEEP",          None,    None),
        ("NM=3 H=30\nSCREEN",        None,    None),
        ("NM=3 H=30\nBESK+IIR",      None,    None),
    ]
    tag_map = {
        "NM=2 H=24\nmaxH=41": "B3_NM2_H24_M_F90",
        "NM=3 H=16\nmaxH=21": "B3_NM3_H16_M_F90",
        "NM=3 H=20\nmaxH=29": "B3_NM3_H20_M_F90",
        "NM=3 H=28\nmaxH=52": "B3_NM3_H28_M_F90",
        "NM=3 H=30\nDEEP":    "B3_NM3_H30_DEEP",
        "NM=3 H=30\nSCREEN":  "B3_NM3_H30_SCREEN",
        "NM=3 H=30\nBESK+IIR":"B3_NM3_H30_BESK_IIR",
    }
    by_tag = {r["tag"]: r for r in runs}
    labels, trs, hos = [], [], []
    for lbl, tr_v, ho_v in ladder:
        if tr_v is None:
            r = by_tag[tag_map[lbl]]
            tr_v, ho_v = r["TR"], r["HO"]
        labels.append(lbl)
        trs.append(tr_v)
        hos.append(ho_v)

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, trs, width=w, color="#dc2626", alpha=0.88, label="Train R (1880–2000)")
    b2 = ax.bar(x + w / 2, hos, width=w, color="#1d4ed8", alpha=0.82, label="Holdout R (2000–2025, ignored)")
    ax.axhline(0.75, color="#15803d", ls="--", lw=1.3, label="Target Train R = 0.75")
    ax.axhline(0.0, color="#334155", lw=0.8)
    for rect, v in zip(b1, trs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:+.3f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991b1b")
    for rect, v in zip(b2, hos):
        va = "bottom" if v >= 0 else "top"
        off = 0.015 if v >= 0 else -0.018
        ax.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.3f}",
                ha="center", va=va, fontsize=8.1, color="#1e3a8a")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(-0.26, 1.04)
    ax.set_ylabel("Monthly Correlation (R)")
    ax.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92, ncol=3)
    ax.set_title(
        "C. High-Winding Capacity vs. Holdout Trade-Off on baltic_3pt_na.dat (Draconic WARNE_18 LPAP, YEAR = 365.2450 d)",
        loc="left", fontweight="bold", fontsize=10.5, color="#0f172a"
    )

    out_png = OUT / "baltic3pt_r075_fit.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    runs = harvest()
    plot_fig(runs)
