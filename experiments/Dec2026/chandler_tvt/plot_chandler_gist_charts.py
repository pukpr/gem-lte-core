#!/usr/bin/env python3
"""Generate companion Gist figures for the 100% Cold-Seeded IERS Polar Motion (`PM2`)
& Deconvolved Excitation (`EXC2`) Rolling 10-Year Sealed TVT Audit:
  1. chandler_stacked_and_stitched.png — Stacked 2-leg co-fit (1995-2005 sealed test)
     + 60-year (1965-2025) stitched strictly out-of-sample forecasts (PM2 & EXC2)
  2. chandler_winding_scalogram.png — Native Gabor winding scalograms (PM2 DRAC_ONLY
     & EXC2 DRAC_SAT, Data vs Model + Time-Mean Spectrum vs AR(1) floor)
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cw_gist")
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

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/chandler_tvt")
WINDOWS = [
    (1965, 1975, 1975, 1980, 1965, 1980),
    (1975, 1985, 1985, 1990, 1975, 1990),
    (1985, 1995, 1995, 2000, 1985, 2000),
    (1995, 2005, 2005, 2010, 1995, 2010),
    (2005, 2015, 2015, 2020, 2005, 2020),
    (2015, 2025, 2010, 2015, 2010, 2025),
]


def strip_annual(t, y, tr_mask):
    X = np.column_stack([
        np.ones_like(t), t - t.mean(),
        np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
        np.cos(4 * np.pi * t), np.sin(4 * np.pi * t),
    ])
    b, *_ = np.linalg.lstsq(X[tr_mask], y[tr_mask], rcond=None)
    return y - X @ b


def stitch_series(prefix, cand, leg=1):
    ts_all, o_all, m_all, ona_all, mna_all = [], [], [], [], []
    for te_s, te_e, va_s, va_e, ex_s, ex_e in WINDOWS:
        d = OUT / f"{prefix}_{te_s}_{cand}"
        a = np.loadtxt(d / f"lte_results.{leg}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2])
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t >= ex_e)
        te = (t >= te_s) & (t < te_e)
        ona = strip_annual(t, o, tr)
        mna = strip_annual(t, m, tr)
        ts_all.append(t[te]); o_all.append(o[te]); m_all.append(m[te])
        ona_all.append(ona[te]); mna_all.append(mna[te])
    t = np.concatenate(ts_all)
    o = np.concatenate(o_all); m = np.concatenate(m_all)
    ona = np.concatenate(ona_all); mna = np.concatenate(mna_all)
    return t, o, m, float(np.corrcoef(o, m)[0, 1]), float(np.corrcoef(ona, mna)[0, 1])


# =====================================================================
# FIGURE 1: Stacked 2-Leg Co-Fit (1995-2005 Sealed) + 60-Yr Stitched OOS
# =====================================================================
plt.rcParams.update({"font.size": 8.8, "figure.dpi": 170})
fig, axes = plt.subplots(4, 1, figsize=(15.0, 11.2), gridspec_kw={"hspace": 0.42})
fig.suptitle(
    "IERS Polar Motion (`PM2`) & Deconvolved Excitation (`EXC2`) — 100% Cold-Seeded Draconic Co-Fit & 60-Year Stitched Strictly OOS (`cw1 = 0`)",
    fontweight="bold", fontsize=11.3, y=0.985,
)

# Top 2 panels: PM2_DRAC_ONLY_1995_M3_neut (Leg 1 m1 and Leg 2 m2)
d95 = OUT / "PM2_DRAC_ONLY_1995_M3_neut"
for idx, (leg, lbl) in enumerate([(1, "Leg 1: Polar Motion $m_1 = x$ (arcsec)"), (2, "Leg 2: Polar Motion $m_2 = -y$ (arcsec)")]):
    ax = axes[idx]
    a = np.loadtxt(d95 / f"lte_results.{leg}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2])
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < 1995.0) | (t >= 2010.0)
    te = (t >= 1995.0) & (t < 2005.0)
    r_tr = np.corrcoef(o[tr], m[tr])[0, 1]
    r_te = np.corrcoef(o[te], m[te])[0, 1]
    ona = strip_annual(t, o, tr); mna = strip_annual(t, m, tr)
    r_na = np.corrcoef(ona[te], mna[te])[0, 1]
    ax.axvspan(1995.0, 2005.0, color="#ffe0b2", alpha=0.55, label="Sealed Test (1995–2005)")
    ax.axvspan(2005.0, 2010.0, color="#e1bee7", alpha=0.40, label="Validation (2005–2010)")
    ax.plot(t, o, color="#2c3e50", lw=1.1, label="Observed IERS EOP 14 C04")
    ax.plot(t, m, color="#e74c3c", lw=1.1, alpha=0.9, label=f"Cold `DRAC_ONLY` (`cw1=0`): TR={r_tr:+.3f}, Test={r_te:+.3f} (NoAnn={r_na:+.3f})")
    ax.set_xlim(1962.0, 2026.7)
    ax.set_ylabel(lbl, fontsize=8.4)
    ax.set_title(f"{['A','B'][idx]}. Stacked 2-Leg `PM2` Cold Draconic Co-Fit (`1995–2010` Excluded) — {lbl}", fontweight="bold", fontsize=9.4)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.94)

# Panel C: 60-Yr Stitched Strictly OOS on PM2 (Leg 1 m1)
t_pm, o_pm, m_pm, r_pm_full, r_pm_na = stitch_series("PM2_DRAC_ONLY", "M3_neut", leg=1)
_, _, _, r_pm2_full, r_pm2_na = stitch_series("PM2_DRAC_ONLY", "M3_neut", leg=2)
ax = axes[2]
ax.plot(t_pm, o_pm, color="#2c3e50", lw=1.1, label="Observed $m_1(t)$ (IERS C04)")
ax.plot(t_pm, m_pm, color="#2980b9", lw=1.1, alpha=0.92,
        label=f"60-Yr Stitched Strictly OOS (`DRAC_ONLY M3_neut`, `cw1=0`): Full $r$={r_pm_full:+.3f}, NoAnn $r$={r_pm_na:+.3f}")
for y in range(1975, 2025, 10):
    ax.axvline(y, color="#7f8c8d", ls=":", lw=0.8, alpha=0.7)
ax.set_xlim(1965.0, 2025.0)
ax.set_ylabel("$m_1$ (arcsec)")
ax.set_title(f"C. 60-Year Stitched Strictly Out-of-Sample Polar Motion `PM2` (2-Leg Mean Full $r$={(r_pm_full+r_pm2_full)/2:+.3f}, NoAnn $r$={(r_pm_na+r_pm2_na)/2:+.3f})", fontweight="bold", fontsize=9.4)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

# Panel D: 60-Yr Stitched Strictly OOS on Deconvolved EXC2 (Leg 1 psi1)
t_ex, o_ex, m_ex, r_ex_full, r_ex_na = stitch_series("EXC2_DRAC_SAT", "M1_imp", leg=1)
_, _, _, r_ex2_full, r_ex2_na = stitch_series("EXC2_DRAC_SAT", "M1_imp", leg=2)
ax = axes[3]
ax.plot(t_ex, o_ex, color="#2c3e50", lw=0.95, alpha=0.85, label="Observed Deconvolved Excitation $\\psi_1(t)$")
ax.plot(t_ex, m_ex, color="#27ae60", lw=1.15, alpha=0.95,
        label=f"60-Yr Stitched Strictly OOS (`DRAC_SAT M1_imp`, `cw1=0`): Full $r$={r_ex_full:+.3f}, NoAnn $r$={r_ex_na:+.3f}")
for y in range(1975, 2025, 10):
    ax.axvline(y, color="#7f8c8d", ls=":", lw=0.8, alpha=0.7)
ax.set_xlim(1965.0, 2025.0)
ax.set_xlabel("Year")
ax.set_ylabel("$\\psi_1$ (arcsec)")
ax.set_title(f"D. 60-Year Stitched Strictly Out-of-Sample Deconvolved Excitation `EXC2` (2-Leg Mean Full $r$={(r_ex_full+r_ex2_full)/2:+.3f}, NoAnn $r$={(r_ex_na+r_ex2_na)/2:+.3f})", fontweight="bold", fontsize=9.4)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

out1 = OUT / "chandler_stacked_and_stitched.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out1}")
print(f"  PM2  60-yr Stitched OOS (2-leg mean): Full={(r_pm_full+r_pm2_full)/2:+.4f}, NoAnn={(r_pm_na+r_pm2_na)/2:+.4f}")
print(f"  EXC2 60-yr Stitched OOS (2-leg mean): Full={(r_ex_full+r_ex2_full)/2:+.4f}, NoAnn={(r_ex_na+r_ex2_na)/2:+.4f}")

# =====================================================================
# FIGURE 2: Native Gabor Winding Scalograms (PM2 DRAC_ONLY & EXC2 DRAC_SAT)
# =====================================================================
M_MAX = 3.5
M_GRID = np.arange(0.0, M_MAX + 1e-9, 0.02)
SIGMA = 8.0
T0_STEP = 2.0

WS_ROWS = [
    ("1. Polar Motion `PM2` (`DRAC_ONLY M3_neut`, Leg 1 $m_1$, `1995–2010` Excluded, `cw1=0`)",
     OUT / "PM2_DRAC_ONLY_1995_M3_neut", 1, "PM $m_1$", (1995.0, 2010.0)),
    ("2. Deconvolved Excitation `EXC2` (`DRAC_SAT M1_imp`, Leg 1 $\\psi_1$, `1995–2010` Excluded, `cw1=0`)",
     OUT / "EXC2_DRAC_SAT_1995_M1_imp", 1, "Exc $\\psi_1$", (1995.0, 2010.0)),
]

fig, axes = plt.subplots(
    2, 3, figsize=(16.0, 9.2),
    gridspec_kw={"width_ratios": [1.0, 1.0, 0.56], "hspace": 0.48, "wspace": 0.14},
)
fig.suptitle(
    "IERS Polar Motion (`PM2`) & Deconvolved Excitation (`EXC2`) — Native Gabor Winding Scalograms (`100% Cold Draconic`, `cw1 = 0`)",
    fontweight="bold", fontsize=11.4, y=0.985,
)

for r_idx, (rtitle, dpath, leg, dlbl, (ho_s, ho_e)) in enumerate(WS_ROWS):
    a = np.loadtxt(dpath / f"lte_results.{leg}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2]) & np.isfinite(a[:, 3])
    t, model, data, forcing = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
    p = json.loads((dpath / "lt.exe.p").read_text())
    ir = float(p.get("IR", p.get("ir", 0.0)))
    model_u = uncompensate_yearly_feedback(model, ir)
    w = json.loads((dpath / f"lt.exe.windings.{leg}.json").read_text())
    ks = sorted({abs(float(r[0])) for r in w["k_amp_phase"]})
    rho = float(np.corrcoef(data[:-1], data[1:])[0, 1])

    t0_grid = np.arange(t.min(), t.max() + 1e-9, T0_STEP)
    G_obs, edge_mask, _ = winding_transform(t, standardize(data), forcing, M_GRID, t0_grid, SIGMA)
    G_mod, _, _ = winding_transform(t, standardize(model_u), forcing, M_GRID, t0_grid, SIGMA)
    flr = noise_floor(t, forcing, M_GRID, t0_grid, SIGMA, n_reps=24, seed=42, rho=rho)

    lp_obs = compute_log_power(G_obs)
    lp_mod = compute_log_power(G_mod)
    vmin, vmax = robust_scale(np.concatenate([lp_obs.ravel(), lp_mod.ravel()]))
    X, Y = np.meshgrid(t0_grid, M_GRID)

    for c_idx, (lp, slbl) in enumerate([(lp_obs, f"Data ({dlbl})"), (lp_mod, "Model")]):
        ax = axes[r_idx, c_idx]
        pcm = ax.pcolormesh(X, Y, lp, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        for j in np.where(edge_mask)[0]:
            ax.axvspan(t0_grid[j] - T0_STEP / 2, t0_grid[j] + T0_STEP / 2,
                       color="white", alpha=0.22, hatch="//", linewidth=0)
        for k in ks:
            if k <= M_MAX:
                ax.axhline(k, color="#ff5252", ls="--", lw=0.75, alpha=0.8)
        ax.axvline(ho_s, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
        ax.axvline(ho_e, color="#00e5ff", ls=":", lw=1.25, alpha=0.95)
        ax.set_ylim(0.0, M_MAX)
        ax.set_xlim(t.min(), t.max())
        if c_idx == 0:
            ax.set_ylabel("Winding Rate $|M|$")
        else:
            ax.set_yticklabels([])
        if r_idx == 1:
            ax.set_xlabel("Year")
        ax.set_title(slbl, fontsize=9.0, fontweight="bold")
        if c_idx == 1:
            cb = fig.colorbar(pcm, ax=ax, fraction=0.045, pad=0.02)
            cb.set_label("$\\log_2$ power", fontsize=7.6)
            cb.ax.tick_params(labelsize=7.2)

    ax_s = axes[r_idx, 2]
    mean_obs = np.log2(np.maximum(np.mean(2.0 ** lp_obs, axis=1), 1e-12))
    mean_mod = np.log2(np.maximum(np.mean(2.0 ** lp_mod, axis=1), 1e-12))
    log_flr  = np.log2(np.maximum(flr, 1e-12))
    ax_s.plot(mean_obs, M_GRID, color="#1f77b4", lw=1.25, label="Data mean")
    ax_s.plot(mean_mod, M_GRID, color="#ff7f0e", lw=1.25, label="Model mean")
    ax_s.plot(log_flr,  M_GRID, color="#555555", lw=1.0, ls="--", label=f"AR1 floor ($\\rho$={rho:.2f})")
    for k in ks:
        if k <= M_MAX:
            ax_s.axhline(k, color="#ff5252", ls=":", lw=0.65, alpha=0.7)
    ax_s.set_ylim(0.0, M_MAX)
    ax_s.set_yticklabels([])
    ax_s.grid(ls=":", alpha=0.4)
    ax_s.set_title("Mean Spectrum vs AR1 Floor", fontsize=9.0, fontweight="bold")
    if r_idx == 1:
        ax_s.set_xlabel("$\\log_2$ winding power")
    ax_s.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    bbox = axes[r_idx, 0].get_position()
    fig.text(0.50, bbox.y1 + 0.026, rtitle, ha="center", va="bottom",
             fontsize=9.3, fontweight="bold", color="#1b2631")

out2 = OUT / "chandler_winding_scalogram.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out2}")
