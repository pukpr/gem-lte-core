#!/usr/bin/env python3
"""
4-Panel Dashboard: Baltic Tidal Plausibility & Parsimony + Latitude-Parity Inversion + NINO34 MLR Warm Seed
===========================================================================================================
Full monthly resolution (NO 12-month boxcar), full 1882-2025 span on time series.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/bal4_meeus_drac")
RES = json.loads((OUT_DIR / "parsimony_and_nino_seed_results.json").read_text())

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
GOLD     = "#d97706"
SLATE    = "#475569"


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
    ax.tick_params(labelsize=8.2, colors="#334155")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=160, facecolor="white")
    fig.suptitle(
        "Baltic Tidal Plausibility & Parsimony vs. Equatorial NINO34 MEEUS & MLR Warm Seed (Full Monthly Resolution)",
        fontsize=13.2, fontweight="bold", y=0.985, color="#0f172a",
    )

    # --- Panel A: Top-12 Baltic WARNE_18 Tidal Lines by Variance Share (log scale) ---
    ax = axes[0, 0]
    t12 = RES["baltic_table_18"][:12]
    y_pos = np.arange(len(t12))[::-1]
    colors = [MOD_RED if r["parity"].startswith("Odd")
              else (TEAL if r["parity"].startswith("Even") else GOLD) for r in t12]
    vals = [r["var_pct"] for r in t12]
    ax.barh(y_pos, vals, color=colors, alpha=0.88, height=0.72)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 180.0)
    lbls = [f"#{r['rank']} {abs(r['P']):.1f}d  {r['astro'].split('(')[0].strip()}" for r in t12]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=7.8)
    for yp, v in zip(y_pos, vals):
        ax.text(v * 1.12, yp, f"{v:.2f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#0f172a")
    style_ax(ax, "A. Baltic WARNE_18 Top-12 Lines: 100% Canonical Meeus/Doodson (87.4% Odd)",
             xlabel="Forcing Variance Share in s(t) (%, log scale)")
    ax.legend(handles=[
        Patch(color=MOD_RED, label="Odd parity: sin(β), sin(δ) — 87.4%"),
        Patch(color=TEAL, label="Even parity: (a/r)³, sin²(δ) — 12.1%"),
        Patch(color=GOLD, label="Long-period orbital (Ω, ϖ) — 0.5% (15× in Hold)"),
    ], fontsize=7.5, loc="lower right", frameon=True, facecolor="white")

    # --- Panel B: Top-K Parsimony Pruning Curve on BAL4 ---
    ax = axes[0, 1]
    pz = sorted(RES["parsimony_z1"], key=lambda x: x["k_top"])
    pr = sorted(RES["parsimony_ref6"], key=lambda x: x["k_top"])
    ks = [r["k_top"] for r in pz]
    ax.plot(ks, [r["mean4_HO"] for r in pz], "-o", color=OBS_BLUE, lw=2.1, ms=6,
            label="Zero-Shot H=1 (BAL4 4-Leg Full-Res HO)")
    ax.plot(ks, [r["mean4_HO"] for r in pr], "-s", color=MOD_RED, lw=2.1, ms=6,
            label="REFINE H=6 (BAL4 4-Leg Full-Res HO)")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.axvspan(10.5, 18.5, color="#fef3c7", alpha=0.38, zorder=0)
    ax.annotate("Entry of 18.61 yr Ω (#11)\n& 5.81 yr (#12) unlocks\n+0.281 OOS!",
                xy=(12, 0.281), xytext=(6.2, 0.255),
                arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.2),
                fontsize=7.8, fontweight="bold", color="#92400e")
    ax.annotate("Draconic alone\n(Top-1: +0.150)",
                xy=(1, 0.150), xytext=(2.2, 0.185),
                arrowprops=dict(arrowstyle="->", color=MOD_RED, lw=1.0),
                fontsize=7.5, fontweight="bold", color=MOD_RED)
    ax.set_xticks(ks)
    ax.set_ylim(-0.22, 0.34)
    style_ax(ax, "B. Baltic BAL4 Parsimony Pruning: Top-K Constituent Ablation (2000-2025)",
             ylabel="Full-Res 4-Leg OOS Correlation (r)", xlabel="Number of Free-Form LPAP Constituents Kept (Top-K)")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="white")

    # --- Panel C: Latitude-Parity Inversion (Baltic 58N vs NINO34 0N) ---
    ax = axes[1, 0]
    pc = RES["parity_comparison"]
    keep_idx = [0, 1, 2, 3, 4, 7, 9]  # Draconic, Tropical, Anom, Mf, Mf-nodal, Mt, 18.61yr Node
    sub = [pc[i] for i in keep_idx]
    x = np.arange(len(sub))
    w = 0.36
    b_bal = [s["baltic_pct"] for s in sub]
    b_nin = [s["nino_pct"] for s in sub]
    ax.bar(x - w/2, b_bal, width=w, color=MOD_RED, alpha=0.88, label="Baltic MSL 58°N (WARNE_18: 87% Odd)")
    ax.bar(x + w/2, b_nin, width=w, color=OBS_BLUE, alpha=0.88, label="Equatorial NINO34 0° (MEEUS_R3: 0% Odd, 89% Even)")
    for i, (vb, vn) in enumerate(zip(b_bal, b_nin)):
        if vb >= 0.5:
            ax.text(i - w/2, vb + 1.2, f"{vb:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=MOD_RED)
        if vn >= 0.5:
            ax.text(i + w/2, vn + 1.2, f"{vn:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OBS_BLUE)
    xlbl = ["27.21d\nDraconic\n(Odd)", "27.32d\nTropical\n(Odd)", "27.55d\nAnom\n(Even)",
            "13.66d\nMf\n(Even)", "13.63d\nMf-nodal\n(Even)", "9.13d\nMt\n(Even)", "18.61yr\nNode Ω\n(LP)"]
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=7.6)
    ax.set_ylim(0, 82)
    style_ax(ax, "C. Spherical-Harmonic Latitude-Parity Inversion: P₂¹(58°N) vs. P₂⁰(0°)",
             ylabel="Forcing Variance Share (%)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # --- Panel D: Full-Span 1882-2025 NINO34 Test of 8-Line Equatorial MLR Warm Seed ---
    ax = axes[1, 1]
    a_ws = np.loadtxt(OUT_DIR / "NINO_EQ8_SP16_WR20/lte_results.csv", delimiter=",")
    t_n, m_n, o_n = a_ws[:, 0], a_ws[:, 1], a_ws[:, 2]
    tr_m, ho_m = t_n < 2000.0, t_n >= 2000.0
    r_tr = float(np.corrcoef(o_n[tr_m], m_n[tr_m])[0, 1])
    r_ho = float(np.corrcoef(o_n[ho_m], m_n[ho_m])[0, 1])
    ax.axvspan(2000.0, 2026.0, color="#fef3c7", alpha=0.45, label="25-yr Forward Holdout (2000-2025)")
    ax.plot(t_n, o_n, color=OBS_BLUE, lw=0.85, alpha=0.88, label="Observed NINO34 (monthly)")
    ax.plot(t_n, m_n, color=MOD_RED, lw=0.85, alpha=0.88,
            label=f"lt.exe 8-Line Eq MLR Warm Seed (TR {r_tr:+.3f} / HO {r_ho:+.3f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlim(1882.0, 2026.0)
    # Compact comparison box
    box_txt = (
        "NINO34 2000-25 HO (Full Monthly):\n"
        "• Baltic Draconic (neg ctrl): -0.146\n"
        "• Cold MEEUS_R3 (NM=1 H=6):  +0.119\n"
        "• Eq-8 MLR Warm Seed (H=4):  +0.225\n"
        "• Converged MEEUS_MAIN (NM=2): +0.637"
    )
    ax.text(0.018, 0.96, box_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.94))
    style_ax(ax, "D. Full Span 1882-2025: NINO34 Tested with 8-Line Equatorial MLR Warm Seed",
             ylabel="NINO34 SST Anomaly (°C, monthly)", xlabel="Year")
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "baltic_parsimony_vs_nino34_seed.png"
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
