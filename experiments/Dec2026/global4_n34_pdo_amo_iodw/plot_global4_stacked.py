#!/usr/bin/env python3
"""
5-Panel Stacked Full-Span (1882-2023, F9=-1 Full Monthly) Global Basin Quartet:
NINO3.4 + PDO + AMO + IODW + Both Orthogonal Manifolds (MEEUS_MAIN F(t) & Emergent R_mt(t)).
Shows G4_MAIN_ORTHO_MT_2000 (4/4 Positive on 2000-2023 Forward HO, Mean4 HO = +0.270)
alongside G4_MAIN_MT0_2000 (Mean4 HO = +0.262).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/global4_n34_pdo_amo_iodw")
OUT_PNG = OUT / "global4_stacked_with_manifolds.png"

LEGS = [
    ("NINO3.4", "A. Leg 1: NINO3.4 (Equatorial Pacific)",       "NINO3.4 (°C)"),
    ("PDO",     "B. Leg 2: PDO (North Pacific)",                "PDO"),
    ("AMO",     "C. Leg 3: AMO (North Atlantic)",               "AMO"),
    ("IODW",    "D. Leg 4: IODW (Western Indian Ocean)",        "IODW (°C)"),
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


def sm60(x):
    k = 60
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def main():
    ser = json.loads((OUT / "global4_ortho_series.json").read_text())["G4_MAIN_ORTHO_MT_2000"]
    f_ada = np.loadtxt(OUT / "G4_MAIN_MT0_2000/lte_results.1.csv", delimiter=",")
    t_f, F_main = f_ada[:, 0], f_ada[:, 3]

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9, "font.size": 9.3,
    })

    fig, axes = plt.subplots(
        5, 1, figsize=(15.5, 15.2), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.05], "hspace": 0.36}
    )

    trs, hos, hds, mds = [], [], [], []
    t_rmt, R_mt = None, None
    for idx, (ax, (key, title_lbl, ylabel)) in enumerate(zip(axes[:4], LEGS), start=1):
        d = ser[key]
        t = np.array(d["t"])
        obs = np.array(d["obs"])
        mb = np.array(d["mod_base"])
        mo = np.array(d["mod_ortho"])
        if idx == 1:
            t_rmt, R_mt = t, np.array(d["R_mt"])

        tr, ho = t < 2000.0, t >= 2000.0
        ro_tr, ro_ho, ro_hd, ro_fu, ro_md = corr(obs[tr], mo[tr]), corr(obs[ho], mo[ho]), detrend_corr(t[ho], obs[ho], mo[ho]), corr(obs, mo), corr(sm60(obs), sm60(mo))
        rb_ho = corr(obs[ho], mb[ho])
        trs.append(ro_tr); hos.append(ro_ho); hds.append(ro_hd); mds.append(ro_md)

        ax.axvspan(2000.0, 2024.0, color="#fef3c7", alpha=0.55,
                   label="Forward Holdout (2000–2023)" if idx == 1 else None)
        ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
        ax.axhline(0.0, color="#94a3b8", lw=0.7)

        ax.plot(t, obs, color="#1d4ed8", lw=0.90, alpha=0.88,
                label="Observed (F9=-1, full monthly)" if idx == 1 else None)
        ax.plot(t, mb, color="#64748b", lw=0.75, ls="--", alpha=0.45,
                label="MEEUS_MAIN Alone (MT=0)" if idx == 1 else None)
        ax.plot(t, mo, color="#dc2626", lw=0.95, alpha=0.92,
                label="MEEUS_MAIN + Orthogonal Emergent R_mt(t) (B8=0.995)" if idx == 1 else None)

        ax.set_xlim(1882.0, 2023.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
        ax.set_title(
            f"{title_lbl}   |   Ortho M_t: TR {ro_tr:+.3f} / HO {ro_ho:+.3f} (detr {ro_hd:+.3f}) / Full {ro_fu:+.3f} / MD60 {ro_md:+.3f}   "
            f"·   MT=0 HO {rb_ho:+.3f}",
            loc="left", fontweight="bold", fontsize=9.4, color="#0f172a"
        )
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.4, framealpha=0.94, ncol=4)

    # Panel E: Both Orthogonal Manifolds F_main(t) and R_mt(t)
    ax = axes[4]
    ax.axvspan(2000.0, 2024.0, color="#fef3c7", alpha=0.55)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.plot(t_f, (F_main - F_main.mean()) / F_main.std(), color="#dc2626", lw=0.95, alpha=0.85,
            label="Shared MEEUS_MAIN Fast/ENSO Manifold F(t) (standardized)")
    ax.plot(t_rmt, R_mt, color="#059669", lw=1.55, alpha=0.95,
            label="Emergent 66.3-yr M_t Cross-Term Manifold R_mt(t) (Δ(a/r)³·Δ(3sin²δ−1), B8=0.995, 60-yr spinup)")
    ax.set_ylabel("Manifolds (z)")
    ax.set_xlabel("Year (Full Span: 1882–2023, Full Monthly Resolution F9=-1)")
    ax.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.4, framealpha=0.94, ncol=2)
    ax.set_title(
        "E. Two Orthogonal Manifolds — Keeping R_mt(t) Orthogonal Avoids Phase-Wrapping MEEUS_MAIN's k2=18.1 Winding (Lifting 4-Basin HO +0.262 → +0.270)",
        loc="left", fontweight="bold", fontsize=9.4, color="#0f172a"
    )

    fig.suptitle(
        f"4-Leg Global Basin Quartet: NINO3.4 + PDO + AMO + IODW (MEEUS_MAIN + Orthogonal Emergent R_mt)  —  "
        f"Mean4: TR {np.mean(trs):+.3f} / HO {np.mean(hos):+.3f} (detr {np.mean(hds):+.3f}) / MD60 {np.mean(mds):+.3f}",
        x=0.125, y=0.922, ha="left", fontweight="bold", fontsize=10.1, color="#0f172a"
    )

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
