#!/usr/bin/env python3
"""Render 4-leg full-span stacked blue-data / red-model chart (1882-2023, ZERO boxcar)
and 2-panel Signal-vs-Noise & One-Sided IR diagnostic chart."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/pac4_meeus_main_ir")
D = json.loads((BASE / "pac4_meeus_main_ir_results.json").read_text())

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.2,
})


def plot_4leg_stacked():
    fig, axes = plt.subplots(4, 1, figsize=(15.5, 11.2), sharex=True, gridspec_kw={"hspace": 0.22})
    specs = [
        ("NINO4",   BASE / "P4_ZS_NM6/lte_results.1.csv", D["pac4"]["P4_ZS_NM6"]["NINO4"],
         "Leg 1: NINO4 (Western-Central Pacific, UNFILTERED raw monthly, IR = 0)"),
        ("NINO3.4", BASE / "P4_ZS_NM6/lte_results.2.csv", D["pac4"]["P4_ZS_NM6"]["NINO3.4"],
         "Leg 2: NINO3.4 (Central Pacific, UNFILTERED raw monthly, IR = 0)"),
        ("NINO3",   BASE / "IR_NINO3_m0d35_sm1_l12/lte_results.csv", D["ir_sweep"]["NINO3"]["IR=-0.35 (cold-)"],
         "Leg 3: NINO3 (Eastern Pacific, UNFILTERED raw monthly, One-Sided Cold IR = −0.35)"),
        ("NINO1+2", BASE / "IR_NINO12_m0d35_sm1_l12/lte_results.csv", D["ir_sweep"]["NINO1+2"]["IR=-0.35 (cold-)"],
         "Leg 4: NINO1+2 (Coastal Peru, UNFILTERED raw monthly, One-Sided Cold IR = −0.35)"),
    ]

    for ax, (nm, csv_p, r, title) in zip(axes, specs):
        arr = np.loadtxt(csv_p, delimiter=",")
        t, mod, obs = arr[:, 0], arr[:, 1], arr[:, 2]
        m_tr = (t >= 1882.0) & (t < 2000.0)
        sc = np.std(obs[m_tr]) / (np.std(mod[m_tr]) + 1e-12)
        mod_s = (mod - np.mean(mod[m_tr])) * sc + np.mean(obs[m_tr])

        ax.axvspan(2000.0, 2023.0, color="#fef3c7", alpha=0.50, label="Holdout (2000–2023)")
        ax.plot(t, obs, color="#1d4ed8", lw=0.95, alpha=0.88, label="Observed (UNFILTERED raw monthly)")
        ax.plot(t, mod_s, color="#dc2626", lw=0.95, alpha=0.88, label="Analytic TIDES=MEEUS_MAIN (besk=0)")
        ax.axhline(0, color="#666666", lw=0.55, ls=":")
        ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
        ax.set_ylabel(f"{nm} (°C)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.8)

        info = (
            f"TR (1882–2000): raw {r['TR_raw']:+.3f} | Tri3 {r['TR_t3']:+.3f} | HP<3y {r['TR_hp3']:+.3f} | HP<1y {r['TR_hp1']:+.2f}\n"
            f"HO (2000–2023): raw {r['HO_raw']:+.3f} | Tri3 {r['HO_t3']:+.3f} | HP<3y {r['HO_hp3']:+.3f} | DTW±3m {r['HO_dtw3']:+.3f}"
        )
        ax.text(0.992, 0.93, info, transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.93))
        if nm == "NINO4":
            ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    axes[-1].set_xlabel("Year")
    axes[-1].set_xlim(1882.0, 2023.0)
    fig.suptitle("4-Leg Raw Unfiltered Pacific Optimization (1882–2023) — Analytic TIDES=MEEUS_MAIN (Blue=Data, Red=Model)",
                 fontsize=11.8, fontweight="bold", y=0.990)
    fig.tight_layout(rect=[0, 0, 1, 0.970])
    out = BASE / "pac4_meeus_main_raw.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def plot_signal_vs_noise():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"wspace": 0.24})

    # Panel A: Signal-vs-Noise Band Breakdown across NINO4 -> NINO3.4 -> NINO3 -> NINO1+2
    ax = axes[0]
    legs = ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]
    pl = D["pac4"]["P4_ZS_NM6"]
    tr_raw = [pl[k]["TR_raw"] for k in legs]
    ho_raw = [pl[k]["HO_raw"] for k in legs]
    ho_hp3 = [pl[k]["HO_hp3"] for k in legs]
    ho_hp1 = [pl[k]["HO_hp1"] for k in legs]
    ho_dtw = [pl[k]["HO_dtw3"] for k in legs]

    x = np.arange(len(legs))
    w = 0.17
    ax.bar(x - 1.5*w, tr_raw, w, color="#1d4ed8", label="TR Raw 1-mo (1882–2000)")
    ax.bar(x - 0.5*w, ho_raw, w, color="#dc2626", label="HO Raw 1-mo (2000–2023)")
    ax.bar(x + 0.5*w, ho_hp3, w, color="#f59e0b", label="HO Fast 1–3 yr (HP<3yr)")
    ax.bar(x + 1.5*w, ho_hp1, w, color="#64748b", label="HO Sub-Annual (<1 yr noise floor)")
    ax.plot(x, ho_dtw, "--o", color="#16a34a", lw=1.6, ms=5.5, label="HO DTW±3m (timing jitter)")
    ax.axhline(0, color="#444444", lw=0.7)
    ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(legs, fontsize=9.2)
    ax.set_ylim(-0.18, 0.85)
    ax.set_ylabel("Correlation (R)")
    ax.set_title("A. Signal vs. Noise Boundary Across the Equatorial Pacific", loc="left", fontweight="bold", fontsize=9.8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6)

    # Panel B: IR Sweep on NINO3 & NINO1+2 (Symmetric vs One-Sided Cold Rebound)
    ax = axes[1]
    ir_vals = [-0.50, -0.35, -0.20, 0.00, 0.20, 0.35, 0.50]
    sym_keys = ["IR=-0.50 (sym)", "IR=-0.35 (sym)", "IR=-0.20 (sym)", "IR= 0.00 (base)",
                "IR=+0.20 (sym)", "IR=+0.35 (sym)", "IR=+0.50 (sym)"]
    n3_sym  = [D["ir_sweep"]["NINO3"][k]["HO_raw"]   for k in sym_keys]
    n12_sym = [D["ir_sweep"]["NINO1+2"][k]["HO_raw"] for k in sym_keys]
    n3_cold  = D["ir_sweep"]["NINO3"]["IR=-0.35 (cold-)"]["HO_raw"]
    n12_cold = D["ir_sweep"]["NINO1+2"]["IR=-0.35 (cold-)"]["HO_raw"]

    ax.plot(ir_vals, n3_sym,  "-o", color="#1d4ed8", lw=1.6, ms=5.0, label="NINO3 HO Raw (symmetric IR)")
    ax.plot(ir_vals, n12_sym, "-s", color="#dc2626", lw=1.6, ms=5.0, label="NINO1+2 HO Raw (symmetric IR)")
    ax.scatter([-0.35], [n3_cold],  marker="*", s=180, color="#1d4ed8", edgecolor="black", zorder=6,
               label=f"NINO3 Cold-Only IR=−0.35 ({n3_cold:+.3f}, DTW3 +0.725)")
    ax.scatter([-0.35], [n12_cold], marker="*", s=180, color="#dc2626", edgecolor="black", zorder=6,
               label=f"NINO1+2 Cold-Only IR=−0.35 ({n12_cold:+.3f}, DTW3 +0.609)")
    ax.axvline(0, color="#666666", lw=0.8, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_xlabel("Delayed-Oscillator Feedback IR (12-mo lag)")
    ax.set_ylabel("Holdout (2000–2023) Unfiltered Raw R")
    ax.set_ylim(0.18, 0.56)
    ax.set_title("B. Asymmetric Cold-Event IR Lifts Both NINO3 & NINO1+2 Holdout", loc="left", fontweight="bold", fontsize=9.8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6)

    fig.suptitle("4-Leg Pacific Signal-vs-Noise & Eastern-Pacific IR Audit (TIDES=MEEUS_MAIN, Zero Boxcar)",
                 fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = BASE / "pac4_signal_vs_noise_ir.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_4leg_stacked()
    plot_signal_vs_noise()
