#!/usr/bin/env python3
"""Stage-2 verification of the winning Mode B blindly-discovered model:
Track 2 Depth 5 — Pure Tropical-Year Meeus CEQ + 5 blindly-discovered lunar lines
(Evective 27.093d, Mqm 6.889d, Mf 13.661d, Drac 27.212d, Mf'+Mm 9.120d) = 13 total DOF!
Evaluates all 5 Indo-Pacific indices (1882-2000 Train, 2000-2024 Blind HO, 2018-2025 Future).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEC = HERE.parent
sys.path.insert(0, str(DEC / "na_forcing_py"))

from cohneg_sweet_spot import cohneg_fft
from canonical_equatorial_meeus import polish_windings_ols
from mode_b_beam_discovery import PureTropicalCEQModel


def main():
    res = json.loads((HERE / "mode_b_beam_results.json").read_text())
    d5 = res["track2_pure_ceq"]["astro"][5]
    terms = [(tr[0], tr[1], tr[2]) for tr in d5["terms"]]
    print(f"Track 2 Depth 5 (13 total DOF, ZERO spreadsheet priors): CV3={d5['cv3']:+.4f}, Mean Blind HO={d5['mean_ho']:+.4f}")
    print(f"Discovered 5 lunar lines: {d5['names']}")

    ceq = PureTropicalCEQModel(1878, 2025, phi_imp=0.167, sig_d=3.5, rho1=0.997)
    t = ceq.t_m
    U = ceq.eval_terms(terms)
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_h1 = (t >= 1882.0) & (t < 1941.0)
    m_h2 = (t >= 1941.0) & (t < 2000.0)

    idx_specs = [
        ("NINO3.4",     "nino34.dat",   0.5, 6),
        ("SOI (sheet)", "soi_xlsm.dat", 0.0, 6),
        ("NINO4",       "nino4.dat",    0.5, 6),
        ("IODW",        "iodw.dat",     3.5, 6),
        ("PDO",         "pdo.dat",      0.0, 4),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(13.5, 14.0), sharex=True)
    fig.suptitle("Mode B Blind Discovery Winner: Pure Tropical Meeus CEQ + 5 Lunar Lines (13 Total DOF, Zero Spreadsheet Priors) — Indo-Pacific (F9 = -1)",
                 fontsize=12.0, fontweight="bold")

    out_tbl = {}
    for row, (iname, fn, lag, npk) in enumerate(idx_specs):
        raw = np.loadtxt(DEC / "data" / fn)
        raw = raw[np.isfinite(raw[:, 1])]
        y = np.interp(t + lag / 12.0, raw[:, 0], raw[:, 1])
        t_end = float(min(2025.0, raw[-1, 0]))
        m_ho = (t >= 2000.0) & (t <= min(2024.0, t_end))
        m_fut = (t >= 2018.0) & (t <= t_end)

        _, _, _, kl = cohneg_fft(U, y, m_tr, m_h1, m_h2, n_peaks=npk)
        # Stage-1 auto-extracted windings (zero winding opt)
        cols = [np.ones_like(U), U]
        for kv in kl:
            a = 2.0 * np.pi * kv * U
            cols.extend([np.sin(a), np.cos(a)])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X[m_tr], y[m_tr], rcond=None)[0]
        pred1 = X @ b
        tr1 = float(np.corrcoef(pred1[m_tr], y[m_tr])[0, 1])
        ho1 = float(np.corrcoef(pred1[m_ho], y[m_ho])[0, 1])
        fut1 = float(np.corrcoef(pred1[m_fut], y[m_fut])[0, 1]) if m_fut.sum() >= 24 else float("nan")

        # Stage-2 local winding polish
        tr2, ho2, pred2, ks2 = polish_windings_ols(U, y, kl, m_tr, m_ho)
        fut2 = float(np.corrcoef(pred2[m_fut], y[m_fut])[0, 1]) if m_fut.sum() >= 24 else float("nan")

        out_tbl[iname] = dict(
            s1_TR=round(tr1, 4), s1_HO=round(ho1, 4), s1_FUT18=round(fut1, 4) if np.isfinite(fut1) else None,
            s2_TR=round(tr2, 4), s2_HO=round(ho2, 4), s2_FUT18=round(fut2, 4) if np.isfinite(fut2) else None,
        )
        print(f"  {iname:12s} | S1 auto-{npk}w: TR={tr1:+.3f} HO={ho1:+.3f} FUT18={fut1:+.3f} | "
              f"S2 polished: TR={tr2:+.3f} BLIND_HO={ho2:+.3f} FUT18={fut2:+.3f}")

        ax = axes[row]
        m_pl = (t >= 1882.0) & (t <= t_end)
        ax.axvspan(2000.0, min(2018.0, t_end), color="#fff2e2", zorder=0)
        if t_end > 2018.0:
            ax.axvspan(2018.0, t_end, color="#fde4cf", zorder=0)
        ax.plot(t[m_pl], y[m_pl], color="#8c8c8c", lw=0.75, alpha=0.85, label=f"{iname} data")
        ax.plot(t[m_pl], pred1[m_pl], color="#1f6fd6", lw=1.05,
                label=f"Mode B CEQ-5cos (13 DOF, auto-{npk}w): TR={tr1:+.3f}, BLIND HO={ho1:+.3f}" +
                      (f", 2018-25={fut1:+.3f}" if np.isfinite(fut1) else ""))
        ax.set_xlim(1882.0, 2025.0)
        ax.set_ylabel(iname)
        ax.legend(loc="upper left", fontsize=8.4, frameon=False)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Year (light shade: 2000-2017 blind HO; darker shade: 2018-2025 future)")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = HERE / "mode_b_ceq_depth5_indopacific.png"
    plt.savefig(out_png, dpi=150)
    (HERE / "mode_b_ceq_depth5_summary.json").write_text(json.dumps({
        "names": d5["names"], "terms": d5["terms"], "cv3": d5["cv3"], "results": out_tbl
    }, indent=2) + "\n")
    print("Saved", out_png)


if __name__ == "__main__":
    main()
