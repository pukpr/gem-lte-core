#!/usr/bin/env python3
"""
4-Panel Diagnostic Plot: Why IODW Fits Rapid Excursions Much Better Than IODE
(and How 6-Month Quadrature / Lag Alignment Unlocks IODE).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/ip3_n34_iode_iodw"
OUT_PNG = OUT / "ip3_iode_vs_iodw_diagnostic.png"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def hp(x, k=60):
    sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]
    return x - sm


def main():
    res = {r["tag"]: r for r in json.loads((OUT / "ip3_iode_vs_iodw_results.json").read_text())["runs"]}

    # Load raw data for lag-correlation curve
    n34 = np.loadtxt(EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2/nino34_1882.dat")
    iode = np.loadtxt(EXP / "Dec2026/data/iode.dat")
    iodw = np.loadtxt(EXP / "Dec2026/data/iodw.dat")
    def sel(a):
        m = (a[:, 0] >= 1882.0 - 1e-4) & (a[:, 0] <= 2022.0 + 1e-4)
        return a[m, 0], a[m, 1]
    t, yn = sel(n34); _, ye = sel(iode); _, yw = sel(iodw)
    N = min(len(yn), len(ye), len(yw))
    nh, eh, wh = hp(yn[:N]), hp(ye[:N]), hp(yw[:N])
    lags = np.arange(-6, 10)
    r_e, r_w = [], []
    for lg in lags:
        if lg >= 0:
            r_e.append(corr(nh[:N-lg], eh[lg:]))
            r_w.append(corr(nh[:N-lg], wh[lg:]))
        else:
            r_e.append(corr(nh[-lg:], eh[:N+lg]))
            r_w.append(corr(nh[-lg:], wh[:N+lg]))

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9, "font.size": 9.2,
    })

    fig = plt.figure(figsize=(15.2, 12.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.38, wspace=0.20)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])
    axD = fig.add_subplot(gs[2, :])

    # Panel A: Lagged cross-correlation with NINO3.4
    axA.axhline(0.0, color="#334155", lw=0.8)
    axA.axvline(0.0, color="#64748b", ls="--", lw=1.0, label="Zero lag (lt.exe default)")
    axA.plot(lags, r_w, "o-", color="#1d4ed8", lw=2.0, ms=5, label="IODW (in-phase: +0.63 at 0, +0.71 at +3m)")
    axA.plot(lags, r_e, "s-", color="#dc2626", lw=2.0, ms=5, label="IODE (90° quadrature: −0.27 at −6m → +0.15 at 0 → +0.53 at +6m)")
    axA.annotate("IODE crosses zero\nat lag 0 (+0.15)", xy=(0, 0.147), xytext=(-5.3, 0.42),
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
                 fontsize=8.3, fontweight="bold", color="#991b1b")
    axA.set_xlabel("Lag of IOD relative to NINO3.4 (months; + = IOD lags ENSO)")
    axA.set_ylabel("High-Pass (<5 yr) Correlation")
    axA.set_ylim(-0.38, 0.82)
    axA.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    axA.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    axA.set_title("A. Why IODW Beats IODE at Lag 0: In-Phase vs. 90° Quadrature", loc="left", fontweight="bold", fontsize=9.8, color="#0f172a")

    # Panel B: Seasonal HP skill comparison
    seasons = ["DJF", "MAM", "JJA", "SON"]
    x = np.arange(len(seasons))
    w = 0.20
    s_e0 = [res["IP3_LAG0_IR12"]["legs"]["IODE"]["seas_HP"][s] for s in seasons]
    s_e6 = [res["IP3_LAG0_IR6"]["legs"]["IODE"]["seas_HP"][s] for s in seasons]
    s_es = [res["IP3_SHIFT_E6_W2"]["legs"]["IODE"]["seas_HP"][s] for s in seasons]
    s_w6 = [res["IP3_LAG0_IR6"]["legs"]["IODW"]["seas_HP"][s] for s in seasons]
    axB.bar(x - 1.5*w, s_e0, width=w, color="#94a3b8", label="IODE (Lag 0, IR_LAG=12)")
    axB.bar(x - 0.5*w, s_e6, width=w, color="#d97706", label="IODE (Lag 0, IR_LAG=6)")
    axB.bar(x + 0.5*w, s_es, width=w, color="#dc2626", label="IODE (+6m Shift, IR_LAG=6)")
    axB.bar(x + 1.5*w, s_w6, width=w, color="#1d4ed8", label="IODW (Lag 0, IR_LAG=6)")
    axB.axhline(0.0, color="#334155", lw=0.8)
    for i in range(len(seasons)):
        for dx, v, col in [(-1.5*w, s_e0[i], "#475569"), (-0.5*w, s_e6[i], "#92400e"),
                           (0.5*w, s_es[i], "#991b1b"), (1.5*w, s_w6[i], "#1e3a8a")]:
            axB.text(i + dx, v + (0.015 if v >= 0 else -0.025), f"{v:+.2f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=7.3, fontweight="bold", color=col)
    axB.set_xticks(x); axB.set_xticklabels(seasons, fontweight="bold")
    axB.set_ylim(-0.14, 0.78)
    axB.set_ylabel("Seasonal High-Pass (<5 yr) R")
    axB.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)
    axB.legend(loc="upper right", fontsize=7.7, framealpha=0.94, ncol=2)
    axB.set_title("B. Seasonal Rapid-Excursion Skill: +6m Alignment Unlocks IODE in JJA/SON", loc="left", fontweight="bold", fontsize=9.8, color="#0f172a")

    # Panel C: IODE full-span rapid excursions (HP <5 yr)
    a_e0 = np.loadtxt(OUT / "IP3_LAG0_IR12/lte_results.2.csv", delimiter=",")
    a_es = np.loadtxt(OUT / "IP3_SHIFT_E6_W2/lte_results.2.csv", delimiter=",")
    te0, me0, oe0 = a_e0[:, 0], hp(a_e0[:, 1]), hp(a_e0[:, 2])
    tes, mes, oes = a_es[:, 0] + 6.0 / 12.0, hp(a_es[:, 1]), hp(a_es[:, 2])
    axC.axvspan(2000.0, 2023.0, color="#fef3c7", alpha=0.55, label="Holdout (2000–2022)")
    axC.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    axC.axhline(0.0, color="#94a3b8", lw=0.7)
    axC.plot(tes, oes, color="#1d4ed8", lw=0.95, alpha=0.88, label="Observed IODE High-Pass (<5 yr, monthly)")
    axC.plot(te0, me0, color="#64748b", lw=0.80, ls="--", alpha=0.55,
             label=f"Lag 0, IR_LAG=12 (HP TR +0.217 / HO +0.130 / Full +0.206)")
    axC.plot(tes, mes, color="#dc2626", lw=0.95, alpha=0.92,
             label=f"+6m Shift, IR_LAG=6 (HP TR +0.508 / HO +0.203 / Full +0.465)")
    axC.set_xlim(1882.0, 2022.5)
    axC.set_ylabel("IODE HP (<5 yr, °C)")
    axC.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    axC.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)
    axC.set_title("C. IODE Rapid Excursions (1882–2022): +6m Quadrature Alignment More Than Doubles IODE High-Pass Skill (+0.206 → +0.465)",
                  loc="left", fontweight="bold", fontsize=9.8, color="#0f172a")

    # Panel D: IODW full-span rapid excursions (HP <5 yr)
    a_w0 = np.loadtxt(OUT / "IP3_LAG0_IR12/lte_results.3.csv", delimiter=",")
    a_w6 = np.loadtxt(OUT / "IP3_LAG0_IR6/lte_results.3.csv", delimiter=",")
    tw0, mw0, ow0 = a_w0[:, 0], hp(a_w0[:, 1]), hp(a_w0[:, 2])
    tw6, mw6, ow6 = a_w6[:, 0], hp(a_w6[:, 1]), hp(a_w6[:, 2])
    axD.axvspan(2000.0, 2023.0, color="#fef3c7", alpha=0.55)
    axD.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    axD.axhline(0.0, color="#94a3b8", lw=0.7)
    axD.plot(tw6, ow6, color="#1d4ed8", lw=0.95, alpha=0.88, label="Observed IODW High-Pass (<5 yr, monthly)")
    axD.plot(tw0, mw0, color="#64748b", lw=0.80, ls="--", alpha=0.55,
             label="Lag 0, IR_LAG=12 (HP TR +0.562 / HO +0.074 / Full +0.495)")
    axD.plot(tw6, mw6, color="#dc2626", lw=0.95, alpha=0.92,
             label="Lag 0, IR_LAG=6 (HP TR +0.609 / HO +0.233 / Full +0.558)")
    axD.set_xlim(1882.0, 2022.5)
    axD.set_ylabel("IODW HP (<5 yr, °C)")
    axD.set_xlabel("Year (Full Span: 1882–2022, Full Monthly Resolution F9=-1)")
    axD.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    axD.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=3)
    axD.set_title("D. IODW Rapid Excursions (1882–2022): Switching IR_LAG 12 → 6 Triples Blind 2000–2022 High-Pass Holdout (+0.074 → +0.233)",
                  loc="left", fontweight="bold", fontsize=9.8, color="#0f172a")

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
