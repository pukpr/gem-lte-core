#!/usr/bin/env python3
"""Generate 3-row Baltic winding scalogram bridge figure using the native
Gabor-style winding transform from `experiments/Feb2026/winding_scalogram.py`:

  Row 1: Previous High-Winding Champion (`baltic_gauges4`, Leg 1, ltep3=-0.2007, MAXH=42)
  Row 2: Phase-Coherent Winding-Ceiling Sweet Spot (`BAL4` ltep3=-0.20, MAXH=24, 1960-80 fold)
  Row 3: Phase-Stabilized High-Winding Polish (`BAL4` ltep3=-0.20, MAXH=45, no_annf, 1960-80 fold)

Each row shows [Data Winding Scalogram | Model Winding Scalogram | Time-Mean Spectrum vs AR(1) Floor]
on the common winding-rate axis |M| in [0, 9.0], with dashed horizontal lines at the fitted |k_j|
and vertical cyan brackets marking the excluded holdout interval.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_baltic_ws")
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

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
OUT = ROOT / "baltic_phase_interference"


def load_leg1(d: Path):
    a = np.loadtxt(d / "lte_results.1.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t = a[ok, 0]
    model = a[ok, 1]
    data = a[ok, 2]
    forcing = a[ok, 3]
    p = json.loads((d / "lt.exe.p.1").read_text())
    ir = float(p.get("IR", p.get("ir", 0.0)))
    model_u = uncompensate_yearly_feedback(model, ir)
    w = json.loads((d / "lt.exe.windings.1.json").read_text())
    ks = sorted({abs(float(row[0])) for row in w["k_amp_phase"]})
    # Estimate empirical lag-1 autocorr of data for AR1 floor
    rho = float(np.corrcoef(data[:-1], data[1:])[0, 1])
    return t, standardize(data), standardize(model_u), forcing, ks, rho


ROWS = [
    (
        "1. Previous High-Winding Champion (`baltic_gauges4`, ltep3 = -0.2007, MAXH = 42)\n"
        "Tr = +0.755 | 1960–70 HO = +0.229 | max|k| = 8.43",
        ROOT / "baltic_gauges4",
        (1960.0, 1970.0),
    ),
    (
        "2. Phase-Coherent Sweet Spot (`BAL4`, ltep3 = -0.20, MAXH = 24, 1960–80 Fold)\n"
        "14-Dec Mean: TR = +0.612 | TE10 = +0.259 (14/14 >0) | EX20 = +0.183 | max|k| = 4.73",
        OUT / "maxh_1960_H24",
        (1960.0, 1980.0),
    ),
    (
        "3. Phase-Stabilized Polish (`BAL4`, ltep3 = -0.20, MAXH = 45, no_annf, 1960–80 Fold)\n"
        "14-Dec Mean: TR = +0.657 | TE10 = +0.211 (12/14 >0) | FastEX = +0.095 | max|k| = 8.10",
        OUT / "pol_1960_no_annf",
        (1960.0, 1980.0),
    ),
]

M_GRID = np.arange(0.0, 9.01, 0.04)
SIGMA = 15.0
T0_STEP = 3.0

plt.rcParams.update({"font.size": 8.6, "figure.dpi": 170})
fig, axes = plt.subplots(
    3, 3, figsize=(16.0, 12.2),
    gridspec_kw={"width_ratios": [1.0, 1.0, 0.56], "hspace": 0.48, "wspace": 0.14},
)
fig.suptitle(
    "Baltic MSL (`baltic_3pt_na`, BAL4) — Winding Scalograms: Bridging High-Winding Power (|M| up to 8.5) to Phase-Coherent Generalization",
    fontweight="bold", fontsize=11.6, y=0.988,
)

for r_idx, (row_title, dpath, (ho_s, ho_e)) in enumerate(ROWS):
    t, data_s, model_s, forcing, ks, rho = load_leg1(dpath)
    t0_grid = np.arange(t.min(), t.max() + 1e-9, T0_STEP)
    G_obs, edge_mask, _ = winding_transform(t, data_s, forcing, M_GRID, t0_grid, SIGMA)
    G_mod, _, _ = winding_transform(t, model_s, forcing, M_GRID, t0_grid, SIGMA)
    flr = noise_floor(t, forcing, M_GRID, t0_grid, SIGMA, n_reps=24, seed=42, rho=rho)

    lp_obs = compute_log_power(G_obs)
    lp_mod = compute_log_power(G_mod)
    vmin, vmax = robust_scale(np.concatenate([lp_obs.ravel(), lp_mod.ravel()]))
    X, Y = np.meshgrid(t0_grid, M_GRID)

    for c_idx, (lp, sub_lbl) in enumerate([(lp_obs, "Data (`baltic_3pt`)"), (lp_mod, "Model")]):
        ax = axes[r_idx, c_idx]
        pcm = ax.pcolormesh(X, Y, lp, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        for j in np.where(edge_mask)[0]:
            ax.axvspan(t0_grid[j] - T0_STEP / 2, t0_grid[j] + T0_STEP / 2,
                       color="white", alpha=0.22, hatch="//", linewidth=0)
        for k in ks:
            if k <= M_GRID[-1]:
                ax.axhline(k, color="#ff5252", ls="--", lw=0.7, alpha=0.72)
        ax.axvline(ho_s, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
        ax.axvline(ho_e, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
        ax.set_ylim(0.0, 9.0)
        ax.set_xlim(t.min(), t.max())
        if c_idx == 0:
            ax.set_ylabel("Winding Rate $|M|$")
        else:
            ax.set_yticklabels([])
        if r_idx == 2:
            ax.set_xlabel("Year")
        ax.set_title(sub_lbl, fontsize=9.0, fontweight="bold")
        if c_idx == 1:
            cb = fig.colorbar(pcm, ax=ax, fraction=0.045, pad=0.02)
            cb.set_label("$\\log_2$ power", fontsize=7.6)
            cb.ax.tick_params(labelsize=7.2)

    # Column 3: Time-mean winding spectrum vs AR(1) floor
    ax_s = axes[r_idx, 2]
    mean_obs = np.log2(np.maximum(np.mean(2.0 ** lp_obs, axis=1), 1e-12))
    mean_mod = np.log2(np.maximum(np.mean(2.0 ** lp_mod, axis=1), 1e-12))
    log_flr = np.log2(np.maximum(flr, 1e-12))
    ax_s.plot(mean_obs, M_GRID, color="#1f77b4", lw=1.25, label="Data mean")
    ax_s.plot(mean_mod, M_GRID, color="#ff7f0e", lw=1.25, label="Model mean")
    ax_s.plot(log_flr,  M_GRID, color="#555555", lw=1.0, ls="--", label=f"AR1 floor ($\\rho$={rho:.2f})")
    for k in ks:
        if k <= M_GRID[-1]:
            ax_s.axhline(k, color="#ff5252", ls=":", lw=0.65, alpha=0.65)
    ax_s.set_ylim(0.0, 9.0)
    ax_s.set_yticklabels([])
    ax_s.grid(ls=":", alpha=0.4)
    ax_s.set_title("Mean Spectrum vs AR1 Floor", fontsize=9.0, fontweight="bold")
    if r_idx == 2:
        ax_s.set_xlabel("$\\log_2$ winding power")
    ax_s.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # Row super-label spanning above the row
    bbox = axes[r_idx, 0].get_position()
    fig.text(
        0.50, bbox.y1 + 0.024, row_title,
        ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#1b2631",
    )

out_png = OUT / "baltic_winding_scalograms.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
