#!/usr/bin/env python3
"""
4-Panel Dashboard: Separate MEEUS (Even) vs. Draconic (Odd) Compatibility Audit
for PNA (pna.dat, 1950-2026.3) and SAM (sam.dat, 1957-2026.6)
===============================================================================
Full monthly resolution (no 12-mo boxcar), full span on time series.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/pna_sam_parity")
RES = json.loads((OUT / "pna_sam_compatibility.json").read_text())["runs"]

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
GOLD     = "#d97706"
SLATE    = "#475569"


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def detr(t, y, m_tr):
    c = np.polyfit(t[m_tr], y[m_tr], 1)
    return y - np.polyval(c, t)


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10.6, fontweight="bold", pad=8, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.2, color="#1e293b")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.2, color="#1e293b")
    ax.tick_params(labelsize=8.2, colors="#334155")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "PNA vs. SAM Parity Compatibility Audit (Full Monthly Resolution): Genuine Even+Odd Hybrid (PNA) vs. Trend-Only Null (SAM)",
        fontsize=12.8, fontweight="bold", y=0.985, color="#0f172a",
    )

    # --- PNA data & Clean Hybrid (2000-2026) ---
    p_e = RES["pna_MEEUS_R3_SOI_2000_2026"]
    p_m = RES["pna_MEEUS_MAIN_2000_2026"]
    p_o = RES["pna_DRAC_BAL_Z1_2000_2026"]
    tp, yp = np.array(p_e["t"]), np.array(p_e["obs"])
    mp_e, mp_m, mp_o = np.array(p_e["mod"]), np.array(p_m["mod"]), np.array(p_o["mod"])
    mtr_p, mho_p = tp < 2000.0, tp >= 2000.0
    Xp = np.column_stack([np.ones_like(tp), mp_e, mp_o])
    wp, *_ = np.linalg.lstsq(Xp[mtr_p], yp[mtr_p], rcond=None)
    mp_h = Xp @ wp
    p_tr_only = np.polyval(np.polyfit(tp[mtr_p], yp[mtr_p], 1), tp)

    # Panel A: PNA Raw vs Detrended 2000-2026 OOS
    ax = axes[0, 0]
    lbls_p = ["Linear\nTrend Only", "Even\nMEEUS_R3", "Even\nMEEUS_MAIN", "Odd\nDRAC_Z1", "Clean Hybrid\n(E+O)"]
    raw_p = [corr(yp[mho_p], p_tr_only[mho_p]), p_e["HO"], p_m["HO"], p_o["HO"], corr(yp[mho_p], mp_h[mho_p])]
    det_p = [0.0,
             corr(detr(tp, yp, mtr_p)[mho_p], detr(tp, mp_e, mtr_p)[mho_p]),
             corr(detr(tp, yp, mtr_p)[mho_p], detr(tp, mp_m, mtr_p)[mho_p]),
             corr(detr(tp, yp, mtr_p)[mho_p], detr(tp, mp_o, mtr_p)[mho_p]),
             corr(detr(tp, yp, mtr_p)[mho_p], detr(tp, mp_h, mtr_p)[mho_p])]
    x = np.arange(len(lbls_p)); w = 0.36
    b1 = ax.bar(x - w/2, raw_p, width=w, color=OBS_BLUE, alpha=0.86, label="Raw Monthly OOS (2000-2026)")
    b2 = ax.bar(x + w/2, det_p, width=w, color=MOD_RED,  alpha=0.90, label="Detrended Monthly OOS (zero trend)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + (0.005 if h >= 0 else -0.015),
                    f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.4, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbls_p, fontsize=8.0)
    ax.set_ylim(-0.05, 0.22)
    style_ax(ax, "A. PNA (1950-2026): Genuine Detrended Hybrid (Even +0.15, Odd +0.14 → Hyb +0.17)",
             ylabel="2000-2026 Monthly OOS r")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white")

    # Panel B: PNA Full Span 1950-2026.3
    ax = axes[0, 1]
    ax.axvspan(2000.0, 2026.6, color="#fef3c7", alpha=0.45, label="26.3-yr Forward Holdout (2000-2026.3)")
    ax.plot(tp, yp, color=OBS_BLUE, lw=0.8, alpha=0.85, label="Observed PNA (monthly)")
    ax.plot(tp, mp_h, color=MOD_RED, lw=0.95, alpha=0.92,
            label=f"Clean Hybrid (E={wp[1]:+.2f} MEEUS_R3 + O={wp[2]:+.2f} DRAC_Z1): TR {corr(yp[mtr_p], mp_h[mtr_p]):+.3f} / HO {raw_p[-1]:+.3f} (detr {det_p[-1]:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.set_xlim(1950.0, 2026.6)
    style_ax(ax, "B. PNA Full Span 1950-2026.3: Clean Even+Odd Hybrid (1975-95 Winter HO +0.205)",
             ylabel="PNA Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # --- SAM data (2000-2026) ---
    s_e = RES["sam_MEEUS_R3_SOI_2000_2026"]
    s_m = RES["sam_MEEUS_MAIN_2000_2026"]
    s_o = RES["sam_DRAC_BAL_Z1_2000_2026"]
    s_sh = RES["sam_DRAC_SH_REF_2000_2026"]
    ts, ys = np.array(s_e["t"]), np.array(s_e["obs"])
    ms_e, ms_m, ms_o, ms_sh = np.array(s_e["mod"]), np.array(s_m["mod"]), np.array(s_o["mod"]), np.array(s_sh["mod"])
    mtr_s, mho_s = ts < 2000.0, ts >= 2000.0
    s_tr_only = np.polyval(np.polyfit(ts[mtr_s], ys[mtr_s], 1), ts)

    # Panel C: SAM Raw vs Detrended 2000-2026 OOS
    ax = axes[1, 0]
    lbls_s = ["Linear\nTrend Only", "Even\nMEEUS_R3", "Even\nMEEUS_MAIN", "Odd\nDRAC_Z1", "Odd SH-Shift\n(delB+0.5)"]
    raw_s = [corr(ys[mho_s], s_tr_only[mho_s]), s_e["HO"], s_m["HO"], s_o["HO"], s_sh["HO"]]
    det_s = [0.0,
             corr(detr(ts, ys, mtr_s)[mho_s], detr(ts, ms_e, mtr_s)[mho_s]),
             corr(detr(ts, ys, mtr_s)[mho_s], detr(ts, ms_m, mtr_s)[mho_s]),
             corr(detr(ts, ys, mtr_s)[mho_s], detr(ts, ms_o, mtr_s)[mho_s]),
             corr(detr(ts, ys, mtr_s)[mho_s], detr(ts, ms_sh, mtr_s)[mho_s])]
    x = np.arange(len(lbls_s))
    b1 = ax.bar(x - w/2, raw_s, width=w, color=OBS_BLUE, alpha=0.86, label="Raw Monthly OOS (includes secular trend)")
    b2 = ax.bar(x + w/2, det_s, width=w, color=MOD_RED,  alpha=0.90, label="Detrended Monthly OOS (pure tidal skill)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + (0.005 if h >= 0 else -0.015),
                    f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.4, fontweight="bold")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbls_s, fontsize=8.0)
    ax.set_ylim(-0.08, 0.20)
    style_ax(ax, "C. SAM (1957-2026): Secular Ozone/GHG Trend (+0.14) vs. Detrended Tidal Null (~0.00)",
             ylabel="2000-2026 Monthly OOS r")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # Panel D: SAM Full Span 1957-2026.6
    ax = axes[1, 1]
    ax.axvspan(2000.0, 2026.8, color="#fef3c7", alpha=0.45, label="26.6-yr Forward Holdout (2000-2026.6)")
    ax.plot(ts, ys, color=OBS_BLUE, lw=0.8, alpha=0.82, label="Observed SAM (monthly)")
    ax.plot(ts, ms_e, color=MOD_RED, lw=0.9, alpha=0.88,
            label=f"Even MEEUS_R3 (TR {s_e['TR']:+.3f} / Raw HO {s_e['HO']:+.3f} / Detr HO {det_s[1]:+.3f})")
    ax.plot(ts, s_tr_only, color=SLATE, lw=1.4, ls="--", alpha=0.90,
            label=f"Linear Trend Only (1957-2000 slope): HO {raw_s[0]:+.3f}")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.set_xlim(1957.0, 2026.8)
    style_ax(ax, "D. SAM Full Span 1957-2026.6: Unobstructed Circumpolar Ring — Trend Dominates",
             ylabel="SAM Index (monthly)", xlabel="Year")
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT / "pna_sam_parity_dashboard.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
