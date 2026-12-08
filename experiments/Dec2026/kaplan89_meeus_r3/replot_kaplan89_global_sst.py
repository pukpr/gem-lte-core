#!/usr/bin/env python3
"""
Replot kaplan89_meeus_r3_global_sst.png with the Improved Clean 1950-2023 Even-Parity MEEUS_R3 Sweep
====================================================================================================
Full monthly resolution (no 12-mo boxcar), blue = observed, red = model.
  Panel A: Full-Span 1950-2023 Area-Weighted 89-Quad Global Mean SST (TR +0.621 / HO +0.608)
           contrasted against the prior zero-padded 1880-2000 run & Odd Draconic control.
  Panel B: Linearly Detrended Global Mean SST (zero trend contribution — pure interannual/decadal skill).
  Panel C: Basin-by-Basin Full-Monthly OOS Comparison (6 Global SST Basins: Clean Even MEEUS_R3 vs
           Prior Uniform/Basin-Aware vs Odd Draconic).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
NEW_SUM = json.loads((ROOT / "kaplan89_parity_sweep/kaplan89_parity_summary.json").read_text())
OLD_SUM = json.loads((ROOT / "kaplan89_meeus_r3/kaplan89_meeus_r3_summary.json").read_text())
OUT_PNG = ROOT / "kaplan89_meeus_r3/kaplan89_meeus_r3_global_sst.png"

OBS_BLUE = "#1d4ed8"
MOD_RED  = "#dc2626"
TEAL     = "#0d9488"
GOLD     = "#d97706"
SLATE    = "#475569"


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def detrend_by_train(t, y, m_tr):
    c = np.polyfit(t[m_tr], y[m_tr], 1)
    return y - np.polyval(c, t)


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", pad=8, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#1e293b")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color="#1e293b")
    ax.tick_params(labelsize=8.5, colors="#334155")


def main():
    gs = NEW_SUM["global_sst"]
    t  = np.array(gs["t"])
    o  = np.array(gs["obs"])
    me = np.array(gs["even_mod"])
    mo = np.array(gs["odd_mod"])
    m_tr = t < 2000.0
    m_ho = t >= 2000.0

    # Linearly detrended (trend fit strictly on 1950-2000 training interval!)
    o_dt  = detrend_by_train(t, o,  m_tr)
    me_dt = detrend_by_train(t, me, m_tr)
    mo_dt = detrend_by_train(t, mo, m_tr)
    dt_tr_e, dt_ho_e = corr(o_dt[m_tr], me_dt[m_tr]), corr(o_dt[m_ho], me_dt[m_ho])
    dt_tr_o, dt_ho_o = corr(o_dt[m_tr], mo_dt[m_tr]), corr(o_dt[m_ho], mo_dt[m_ho])

    fig, axes = plt.subplots(3, 1, figsize=(14.5, 11.2), dpi=160, facecolor="white")
    fig.suptitle(
        "Global SST from 89 Kaplan SST Quads — Improved Clean Even-Parity TIDES=MEEUS_R3 (1950-2023, Monthly, besk=0, F9=0)",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a",
    )

    # --- Panel A: Full-Span 1950-2023 Area-Weighted Global Mean SST ---
    ax = axes[0]
    ax.axvspan(2000.0, 2023.5, color="#fef3c7", alpha=0.45, label="23-yr Forward Holdout (2000-2023)")
    ax.plot(t, o,  color=OBS_BLUE, lw=1.15, alpha=0.88, label="Observed 89-Quad Area-Weighted Global SST (monthly)")
    ax.plot(t, me, color=MOD_RED,  lw=1.35, alpha=0.95,
            label=f"Improved Clean Even MEEUS_R3 (H=1..4, 0 free tidal params): TR {gs['even_TR']:+.3f} / HO {gs['even_HO']:+.3f} (Full {corr(o, me):+.3f})")
    ax.plot(t, mo, color=SLATE,    lw=0.85, ls="--", alpha=0.72,
            label=f"Odd Draconic WARNE_18 Control (overfits 50-yr SST): TR {gs['odd_TR']:+.3f} / HO {gs['odd_HO']:+.3f}")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.set_xlim(1950.0, 2023.5)
    style_ax(ax, "A. Area-Weighted 89-Quad Global Mean SST (Train 1950-2000, Forward Holdout 2000-2023, Full Monthly Res)",
             ylabel="Global SST Anom (°C)")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white", framealpha=0.93)

    # --- Panel B: Linearly Detrended Global Mean SST (Zero Trend Contribution) ---
    ax = axes[1]
    ax.axvspan(2000.0, 2023.5, color="#fef3c7", alpha=0.45, label="23-yr Forward Holdout (2000-2023)")
    ax.plot(t, o_dt,  color=OBS_BLUE, lw=1.05, alpha=0.85, label="Detrended Observed Global SST (monthly)")
    ax.plot(t, me_dt, color=MOD_RED,  lw=1.25, alpha=0.92,
            label=f"Detrended Clean Even MEEUS_R3: TR {dt_tr_e:+.3f} / HO {dt_ho_e:+.3f} (Full {corr(o_dt, me_dt):+.3f})")
    ax.plot(t, mo_dt, color=SLATE,    lw=0.80, ls="--", alpha=0.70,
            label=f"Detrended Odd Draconic Control: TR {dt_tr_o:+.3f} / HO {dt_ho_o:+.3f}")
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(2000.0, color="#92400e", ls="--", lw=1.0)
    ax.set_xlim(1950.0, 2023.5)
    style_ax(ax, "B. Linearly Detrended Global SST (1950-2000 Trend Removed) — Pure Interannual & Multidecadal Skill",
             ylabel="Detrended SST (°C)", xlabel="Year")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white", framealpha=0.93)

    # --- Panel C: Basin-by-Basin Comparison (New Clean Even vs Prior Uniform/Basin-Aware vs Odd) ---
    ax = axes[2]
    even_m = NEW_SUM["even"]
    old_a  = OLD_SUM["SWEEP_A_Uniform_HO2000"]
    old_b  = OLD_SUM["SWEEP_B_BasinAware_HO2000"]
    basins = [b["basin"] for b in NEW_SUM["basins"]]
    x = np.arange(len(basins) + 1)
    w = 0.20

    v_new_e, v_old_a, v_old_b, v_new_o = [], [], [], []
    for bs in basins:
        qs = [q for q in even_m if even_m[q]["basin"] == bs]
        v_new_e.append(float(np.mean([even_m[q]["HO"] for q in qs])))
        v_old_a.append(float(np.mean([old_a[q]["HO"]  for q in qs])))
        v_old_b.append(float(np.mean([old_b[q]["HO"]  for q in qs])))
        v_new_o.append(float(np.mean([NEW_SUM["odd"][q]["HO"] for q in qs])))
    # Append 89-Quad All-Ocean Mean
    qs_all = sorted(even_m.keys())
    v_new_e.append(float(np.mean([even_m[q]["HO"] for q in qs_all])))
    v_old_a.append(float(np.mean([old_a[q]["HO"]  for q in qs_all])))
    v_old_b.append(float(np.mean([old_b[q]["HO"]  for q in qs_all])))
    v_new_o.append(float(np.mean([NEW_SUM["odd"][q]["HO"] for q in qs_all])))

    b1 = ax.bar(x - 1.5*w, v_new_e, width=w, color=MOD_RED,  alpha=0.92, label="New Clean Even MEEUS_R3 (1950-2000, H=1..4): Mean +0.178 (Med +0.198)")
    b2 = ax.bar(x - 0.5*w, v_old_a, width=w, color=OBS_BLUE, alpha=0.82, label="Prior SWEEP_A Uniform MEEUS_R3: Mean +0.171 (Med +0.181)")
    b3 = ax.bar(x + 0.5*w, v_old_b, width=w, color=TEAL,     alpha=0.82, label="Prior SWEEP_B Basin-Aware (AMO Atl): Mean +0.164 (Med +0.181)")
    b4 = ax.bar(x + 1.5*w, v_new_o, width=w, color=GOLD,     alpha=0.85, label="New Odd Draconic WARNE_18 (overfits SST): Mean +0.040")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.006, f"{h:+.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=MOD_RED)
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("North/Trop ", "N/T ").replace("Trop/South ", "T/S ") for b in basins] + ["ALL 89\nQUADS"], fontsize=8.4)
    ax.set_ylim(-0.12, 0.34)
    style_ax(ax, "C. Basin-by-Basin 2000-2023 Monthly OOS Skill: Clean Even MEEUS_R3 vs. Prior Sweeps & Odd Draconic",
             ylabel="Mean Quad OOS r")
    ax.legend(fontsize=7.9, loc="upper right", ncol=2, frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=160)
    print(f"Saved {OUT_PNG}")
    print(f"Detrended Clean Even MEEUS_R3: TR={dt_tr_e:+.3f}, HO={dt_ho_e:+.3f}, Full={corr(o_dt, me_dt):+.3f}")


if __name__ == "__main__":
    main()
