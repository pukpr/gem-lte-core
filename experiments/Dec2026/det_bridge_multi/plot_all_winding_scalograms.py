#!/usr/bin/env python3
"""Generate native Gabor winding scalograms (Data vs Model + Mean Spectrum vs AR1 floor)
for all 5 remaining climate-family rolling-TVT Gists:
  1. NAO 6-Leg Dipole          -> nao_nleg_rolling10_tvt/nao6_winding_scalogram.png
  2. Indo-Pacific PAC5 + IODE  -> pac5_iode_rolling10_tvt/pac5_iode_winding_scalogram.png
  3. Atlantic AMO + TNA        -> amo_tna_rolling10_tvt/amo_tna_winding_scalogram.png
  4. QBO 6-Altitude vs +ERA5   -> qbo_nleg_rolling10_tvt/qbo_winding_scalogram.png
  5. Extratropical AO/PNA/SAM  -> ao_pna_sam_rolling10_tvt/ao_pna_sam_winding_scalogram.png
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_all_ws")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEB = Path("/home/paul/gemini/gem-lte-core/experiments/Feb2026")
sys.path.insert(0, str(FEB))
from winding_scalogram import (
    winding_transform,
    noise_floor,
    compute_log_power,
    robust_scale,
    uncompensate_yearly_feedback,
)
from wavelet_scalogram import standardize

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi")


def load_leg(d: Path, leg: int, ho_range):
    csv_p = d / (f"lte_results.{leg}.csv" if (d / f"lte_results.{leg}.csv").exists() else "lte_results.csv")
    p_p   = d / (f"lt.exe.p.{leg}" if (d / f"lt.exe.p.{leg}").exists() else "lt.exe.p")
    w_p   = d / (f"lt.exe.windings.{leg}.json" if (d / f"lt.exe.windings.{leg}.json").exists() else "lt.exe.windings.json")
    a = np.loadtxt(csv_p, delimiter=",")
    ok = (a[:, 2] != 0.0) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2]) & np.isfinite(a[:, 3])
    t, model, data, forcing = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
    p = json.loads(p_p.read_text())
    ir = float(p.get("IR", p.get("ir", 0.0)))
    model_u = uncompensate_yearly_feedback(model, ir)
    w = json.loads(w_p.read_text())
    ks = sorted({abs(float(r[0])) for r in w["k_amp_phase"]})
    rho = float(np.corrcoef(data[:-1], data[1:])[0, 1])
    ho_s, ho_e = ho_range
    tr_m = (t < ho_s) | (t >= ho_e)
    ho_m = (t >= ho_s) & (t < ho_e)
    tr_r = float(np.corrcoef(data[tr_m], model[tr_m])[0, 1]) if tr_m.sum() > 5 else np.nan
    ho_r = float(np.corrcoef(data[ho_m], model[ho_m])[0, 1]) if ho_m.sum() > 5 else np.nan
    return t, standardize(data), standardize(model_u), forcing, ks, rho, tr_r, ho_r


def make_figure(suptitle, rows, m_max, sigma, t0_step, out_png: Path):
    nrows = len(rows)
    dm = max(0.02, round(m_max / 220.0, 3))
    m_grid = np.arange(0.0, m_max + 1e-9, dm)

    plt.rcParams.update({"font.size": 8.6, "figure.dpi": 170})
    fig_h = 4.2 * nrows + 0.8
    fig, axes = plt.subplots(
        nrows, 3, figsize=(16.0, fig_h),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.56], "hspace": 0.48, "wspace": 0.14},
    )
    if nrows == 1:
        axes = np.array([axes])
    fig.suptitle(suptitle, fontweight="bold", fontsize=11.4, y=0.985)

    for r_idx, (label_prefix, dpath, leg, data_lbl, ho_range) in enumerate(rows):
        t, data_s, model_s, forcing, ks, rho, tr_r, ho_r = load_leg(dpath, leg, ho_range)
        t0_grid = np.arange(t.min(), t.max() + 1e-9, t0_step)
        G_obs, edge_mask, _ = winding_transform(t, data_s, forcing, m_grid, t0_grid, sigma)
        G_mod, _, _ = winding_transform(t, model_s, forcing, m_grid, t0_grid, sigma)
        flr = noise_floor(t, forcing, m_grid, t0_grid, sigma, n_reps=20, seed=42, rho=rho)

        lp_obs = compute_log_power(G_obs)
        lp_mod = compute_log_power(G_mod)
        vmin, vmax = robust_scale(np.concatenate([lp_obs.ravel(), lp_mod.ravel()]))
        X, Y = np.meshgrid(t0_grid, m_grid)
        ho_s, ho_e = ho_range

        for c_idx, (lp, sub_lbl) in enumerate([(lp_obs, f"Data ({data_lbl})"), (lp_mod, "Model")]):
            ax = axes[r_idx, c_idx]
            pcm = ax.pcolormesh(X, Y, lp, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
            for j in np.where(edge_mask)[0]:
                ax.axvspan(t0_grid[j] - t0_step / 2, t0_grid[j] + t0_step / 2,
                           color="white", alpha=0.22, hatch="//", linewidth=0)
            for k in ks:
                if k <= m_max:
                    ax.axhline(k, color="#ff5252", ls="--", lw=0.72, alpha=0.75)
            ax.axvline(ho_s, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
            ax.axvline(ho_e, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
            ax.set_ylim(0.0, m_max)
            ax.set_xlim(t.min(), t.max())
            if c_idx == 0:
                ax.set_ylabel("Winding Rate $|M|$")
            else:
                ax.set_yticklabels([])
            if r_idx == nrows - 1:
                ax.set_xlabel("Year")
            ax.set_title(sub_lbl, fontsize=9.0, fontweight="bold")
            if c_idx == 1:
                cb = fig.colorbar(pcm, ax=ax, fraction=0.045, pad=0.02)
                cb.set_label("$\\log_2$ power", fontsize=7.6)
                cb.ax.tick_params(labelsize=7.2)

        ax_s = axes[r_idx, 2]
        mean_obs = np.log2(np.maximum(np.mean(2.0 ** lp_obs, axis=1), 1e-12))
        mean_mod = np.log2(np.maximum(np.mean(2.0 ** lp_mod, axis=1), 1e-12))
        log_flr  = np.log2(np.maximum(flr, 1e-12))
        ax_s.plot(mean_obs, m_grid, color="#1f77b4", lw=1.25, label="Data mean")
        ax_s.plot(mean_mod, m_grid, color="#ff7f0e", lw=1.25, label="Model mean")
        ax_s.plot(log_flr,  m_grid, color="#555555", lw=1.0, ls="--", label=f"AR1 floor ($\\rho$={rho:.2f})")
        for k in ks:
            if k <= m_max:
                ax_s.axhline(k, color="#ff5252", ls=":", lw=0.65, alpha=0.65)
        ax_s.set_ylim(0.0, m_max)
        ax_s.set_yticklabels([])
        ax_s.grid(ls=":", alpha=0.4)
        ax_s.set_title("Mean Spectrum vs AR1 Floor", fontsize=9.0, fontweight="bold")
        if r_idx == nrows - 1:
            ax_s.set_xlabel("$\\log_2$ winding power")
        ax_s.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

        bbox = axes[r_idx, 0].get_position()
        row_title = (
            f"{label_prefix} | TR = {tr_r:+.3f} | Excl({int(ho_s)}–{int(ho_e)}) = {ho_r:+.3f} | "
            f"max|k| = {max(ks):.2f}"
        )
        fig.text(0.50, bbox.y1 + 0.026, row_title, ha="center", va="bottom",
                 fontsize=9.3, fontweight="bold", color="#1b2631")

    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}", flush=True)


if __name__ == "__main__":
    t0 = time.time()

    # 1. NAO 6-Leg Dipole
    make_figure(
        "NAO 6-Leg Dipole (`NAO6`, 1960–1980 Fold) — Native Winding Scalograms (Modest vs TVT High-Winding Sheet)",
        [
            ("1. `NAO6` Modest (W5/NM2, Leg 1 `nao.dat`)", BASE / "nao_nleg_rolling10_tvt/NAO6_1960_modest", 1, "NAO", (1960.0, 1980.0)),
            ("2. `NAO6` TVT Sheet `ltep3=0.14` (W10/NM3, Leg 1 `nao.dat`)", BASE / "nao_nleg_rolling10_tvt/NAO6_1960_s_0.14", 1, "NAO", (1960.0, 1980.0)),
        ],
        m_max=4.5, sigma=15.0, t0_step=3.0,
        out_png=BASE / "nao_nleg_rolling10_tvt/nao6_winding_scalogram.png",
    )

    # 2. Indo-Pacific PAC5 + IODE
    make_figure(
        "Indo-Pacific 6-Leg Co-Fit (`PAC5 + IODE`, 1960–1980 Fold) — Native Winding Scalograms Across NINO4, PDO & IODE",
        [
            ("1. Leg 1 — `NINO4` (Central Equatorial Pacific)", BASE / "pac5_iode_rolling10_tvt/PAC5_IODE_1960_modest", 1, "NINO4", (1960.0, 1980.0)),
            ("2. Leg 5 — `PDO` (North Pacific Decadal)", BASE / "pac5_iode_rolling10_tvt/PAC5_IODE_1960_modest", 5, "PDO", (1960.0, 1980.0)),
            ("3. Leg 6 — `IODE` (Eastern Indian Ocean Dipole)", BASE / "pac5_iode_rolling10_tvt/PAC5_IODE_1960_modest", 6, "IODE", (1960.0, 1980.0)),
        ],
        m_max=9.0, sigma=15.0, t0_step=3.0,
        out_png=BASE / "pac5_iode_rolling10_tvt/pac5_iode_winding_scalogram.png",
    )

    # 3. Atlantic AMO + TNA
    make_figure(
        "Atlantic 2-Leg Co-Fit (`AMO + TNA`, 1960–1980 Fold, Polished) — Native Winding Scalograms",
        [
            ("1. Leg 1 — `AMO` (Atlantic Multidecadal Oscillation)", BASE / "amo_tna_rolling10_tvt/AMO_TNA2_1960_polish", 1, "AMO", (1960.0, 1980.0)),
            ("2. Leg 2 — `TNA` (Tropical North Atlantic SST)", BASE / "amo_tna_rolling10_tvt/AMO_TNA2_1960_polish", 2, "TNA", (1960.0, 1980.0)),
        ],
        m_max=5.0, sigma=15.0, t0_step=3.0,
        out_png=BASE / "amo_tna_rolling10_tvt/amo_tna_winding_scalogram.png",
    )

    # 4. QBO 6-Altitude vs +ERA5 (1995-2010 fold, KIT 30 hPa Leg 4)
    make_figure(
        "Stratospheric QBO (`QBO6` vs `QBO9 + ERA5`, 1995–2010 Fold, 30 hPa) — Native Winding Scalograms",
        [
            ("1. `QBO6` (6-Altitude KIT Monthly, Leg 4 = 30 hPa)", BASE / "qbo_nleg_rolling10_tvt/QBO6_1995_M4_imp", 4, "KIT 30 hPa", (1995.0, 2010.0)),
            ("2. `QBO9` (6-Altitude KIT + 3 ERA5 5-Day, Leg 4 = 30 hPa)", BASE / "qbo_nleg_rolling10_tvt/QBO9_1995_M4_imp", 4, "KIT 30 hPa", (1995.0, 2010.0)),
        ],
        m_max=3.5, sigma=8.0, t0_step=2.0,
        out_png=BASE / "qbo_nleg_rolling10_tvt/qbo_winding_scalogram.png",
    )

    # 5. Extratropical AO / PNA / SAM
    make_figure(
        "Extratropical Atmospheric Modes (`AO`, `PNA+PDO`, `SAM`, Polished) — Native Winding Scalograms",
        [
            ("1. `AO` (1-Leg Arctic Oscillation, 1970–1985 Fold)", BASE / "ao_pna_sam_rolling10_tvt/AO_1leg_1970_polish", 1, "AO", (1970.0, 1985.0)),
            ("2. `PNA` (2-Leg `PNA + PDO`, 1970–1985 Fold)", BASE / "ao_pna_sam_rolling10_tvt/PNA_2leg_1970_polish", 1, "PNA", (1970.0, 1985.0)),
            ("3. `SAM` (1-Leg Southern Annular Mode, 1990–2005 Fold)", BASE / "ao_pna_sam_rolling10_tvt/SAM_1leg_1990_polish", 1, "SAM", (1990.0, 2005.0)),
        ],
        m_max=5.0, sigma=10.0, t0_step=2.0,
        out_png=BASE / "ao_pna_sam_rolling10_tvt/ao_pna_sam_winding_scalogram.png",
    )

    print(f"\nAll 5 winding scalograms generated in {time.time() - t0:.1f}s.")
