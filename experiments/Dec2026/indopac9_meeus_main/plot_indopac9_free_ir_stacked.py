#!/usr/bin/env python3
"""
10-Panel Stacked Full-Span (1882-2026) 9-Leg Indo-Pacific Co-Fit with Free Per-Leg IR
+ Shared Manifold F(t) at Bottom (IP9_MAIN_REF_FREE_IR vs IP9_MAIN_REF_L05 IR=0).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/indopac9_meeus_main")
IR_DIR = OUT / "IP9_MAIN_REF_FREE_IR"
Z0_DIR = OUT / "IP9_MAIN_REF_L05"
OUT_PNG = OUT / "indopac9_free_ir_stacked.png"

LEGS = [
    (1, "A. Leg 1: NINO4",   "NINO4 (°C)"),
    (2, "B. Leg 2: NINO3.4", "NINO3.4 (°C)"),
    (3, "C. Leg 3: NINO3",   "NINO3 (°C)"),
    (4, "D. Leg 4: NINO1+2", "NINO1+2 (°C)"),
    (5, "E. Leg 5: PDO",     "PDO"),
    (6, "F. Leg 6: Darwin",  "Darwin SLP"),
    (7, "G. Leg 7: Tahiti",  "Tahiti SLP"),
    (8, "H. Leg 8: IODE",    "IODE (°C)"),
    (9, "I. Leg 9: IODW",    "IODW (°C)"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def main():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "font.size": 9.0,
    })

    fig, axes = plt.subplots(
        10, 1, figsize=(15.5, 22.5), sharex=True,
        gridspec_kw={"height_ratios": [1]*9 + [1.15], "hspace": 0.42}
    )

    r_trs, r_hos, r_hds, r_fus = [], [], [], []
    t_man, F_ir, F_z0 = None, None, None

    for ax, (idx, title_lbl, ylabel) in zip(axes[:9], LEGS):
        air = np.loadtxt(IR_DIR / f"lte_results.{idx}.csv", delimiter=",")
        az0 = np.loadtxt(Z0_DIR / f"lte_results.{idx}.csv", delimiter=",")
        t, mir, obs, fir = air[:, 0], air[:, 1], air[:, 2], air[:, 3]
        mz0, fz0 = az0[:, 1], az0[:, 3]
        if idx == 1:
            t_man, F_ir, F_z0 = t, fir, fz0

        p_leg = json.loads((IR_DIR / f"lt.exe.p.{idx}").read_text())
        ir_val = float(p_leg.get("IR", 0.0))

        tr, ho = t < 2000.0, t >= 2000.0
        rr_tr, rr_ho, rr_hd, rr_fu = corr(obs[tr], mir[tr]), corr(obs[ho], mir[ho]), detrend_corr(t[ho], obs[ho], mir[ho]), corr(obs, mir)
        z0_tr, z0_ho = corr(obs[tr], mz0[tr]), corr(obs[ho], mz0[ho])
        r_trs.append(rr_tr); r_hos.append(rr_ho); r_hds.append(rr_hd); r_fus.append(rr_fu)

        ax.axvspan(2000.0, 2026.5, color="#fef3c7", alpha=0.55,
                   label="Holdout (2000–end)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.65)

        ax.plot(t, obs, color="#1d4ed8", lw=0.85, alpha=0.88,
                label="Observed (F9=-1, monthly)" if idx == 1 else None)
        ax.plot(t, mz0, color="#64748b", lw=0.70, ls="--", alpha=0.45,
                label="9-Leg Refined IR=0 (IP9_MAIN_REF_L05)" if idx == 1 else None)
        ax.plot(t, mir, color="#dc2626", lw=0.88, alpha=0.92,
                label="9-Leg Refined + Free Per-Leg IR (IP9_MAIN_REF_FREE_IR)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2026.5)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}  [IR = {ir_val:+.3f}]   |   Free-IR: TR {rr_tr:+.3f} / HO {rr_ho:+.3f} (detr {rr_hd:+.3f}) / Full {rr_fu:+.3f}   "
            f"·   IR=0: TR {z0_tr:+.3f} / HO {z0_ho:+.3f}",
            loc="left", fontweight="bold", fontsize=9.2, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)

    # Panel J: Shared Pre-Bessel Manifold F(t)
    ax = axes[9]
    r_man = corr(F_ir, F_z0)
    dF = F_ir - F_z0
    ax.axvspan(2000.0, 2026.5, color="#fef3c7", alpha=0.55)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.65)
    ax.plot(t_man, F_z0, color="#1d4ed8", lw=1.0, alpha=0.82, label="9-Leg IR=0 Manifold F(t)")
    ax.plot(t_man, F_ir, color="#dc2626", lw=1.0, alpha=0.90, label="9-Leg Free-IR Manifold F(t) (39 constants)")
    ax.plot(t_man, 10.0 * dF, color="#059669", lw=0.85, alpha=0.85,
            label=f"10× Manifold Shift ΔF(t)  [RMS ΔF = {np.std(dF):.4f}]")
    ax.set_ylabel("Manifold F(t)", fontsize=8.8)
    ax.set_xlabel("Year (Full Span: 1882–2026, Full Monthly Resolution F9=-1)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.4, framealpha=0.94, ncol=3)
    ax.set_title(
        f"J. Shared Pre-Bessel LTE Manifold F(t) (1882–2023)  |  r(F_freeIR, F_IR0) = {r_man:+.4f}  ·  "
        f"Free IR locks onto slow/Indian-Ocean legs (PDO −0.38, IODE −0.59, IODW −0.31) while equatorial NINOx stays near 0",
        loc="left", fontweight="bold", fontsize=9.2, color="#0f172a"
    )

    fig.suptitle(
        f"9-Leg Indo-Pacific Co-Fit with Free Per-Leg IR + Shared Manifold (TIDES=MEEUS_MAIN, REFINE_MEEUS=TRUE, 9/9 Positive OOS)  —  "
        f"Mean9: TR {np.mean(r_trs):+.3f} / HO {np.mean(r_hos):+.3f} (detr {np.mean(r_hds):+.3f}) / Full {np.mean(r_fus):+.3f}",
        x=0.125, y=0.906, ha="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
