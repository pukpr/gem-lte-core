#!/usr/bin/env python3
"""4-Panel AMO Fast-Cycling Anatomy & 3-Band Physical Model Dashboard."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/amo_mt_crossterm")
ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
sys.path.insert(0, str(DIR))
from run_amo_mt import build_r_mt, corr, ma12

A = json.loads((DIR / "amo_fast_cycling_audit.json").read_text())
t = np.array(A["t"])
amo = np.array(A["amo"])
amo_arch = np.array(A["amo_arch"])
amo_res = np.array(A["amo_res"])
m = t >= 1882.0
m_tr = (t >= 1882.0) & (t < 2000.0)
m_ho = t >= 2000.0
tp = t[m]

# Rebuild 3-band components cleanly
r1 = build_r_mt(t, 365.25)
r2 = np.zeros_like(r1); r2[120:] = r1[120:] - r1[:-120]; r2[:120] = r2[120]
r2 = (r2 - r2.mean()) / r2.std()
c_mt = [r1, r2, r1*r1 - r2*r2, 2*r1*r2]

c_lp = []
for per in [18.613, 8.850, 9.306]:
    w = 2.0 * np.pi / per
    c_lp += [np.sin(w * t), np.cos(w * t)]

a_m = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv", delimiter=",")
Fm = np.roll(a_m[:, 3], 12); Fm[:12] = a_m[0, 3]
k1, k2 = 16.30611143065554, 113.96744606111427
c_enso = [Fm, np.sin(k1*Fm), np.cos(k1*Fm), np.sin(k2*Fm), np.cos(k2*Fm)]

def fit_pred(cols, target=amo):
    X = np.column_stack([np.ones(len(t))] + cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], target[m_tr], rcond=None)
    return X @ w

p_mt   = fit_pred(c_mt)
p_mtlp = fit_pred(c_mt + c_lp)
p_mten = fit_pred(c_mt + c_enso)
p_3b   = fit_pred(c_mt + c_lp + c_enso)
p_res_enso = fit_pred(c_enso, target=amo_res)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": ":",
    "grid.linewidth": 0.8,
})

C_OBS = "#1d4ed8"
C_MOD = "#dc2626"
C_R3  = "#0f766e"

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.2), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.075, wspace=0.18, hspace=0.33)

fig.suptitle(
    "Matching the Faster Cycling (<25 yr) in AMO: 3-Band Physical Lunar + ENSO Bridge Model",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Band 1: Emergent M_t (66.3 yr)  +  Band 2: Lunar Perigee/Nodal (8.85, 9.31, 18.61 yr)  +  "
    "Band 3: +12-mo Lagged MEEUS_MAIN ENSO Bridge  |  Lifts 12-mo AMO to TR +0.741 / Full +0.754",
    fontsize=9.6, color="#475569", ha="left"
)

# Panel A: Residual Spectrum (<25 yr) with lunar orbital markers
ax = axes[0, 0]
fs = np.array(A["spec_f"])
pwr = np.array(A["spec_pwr"]) * 100.0
pers = 1.0 / fs
m_s = (pers >= 2.0) & (pers <= 25.0)
ax.plot(pers[m_s], pwr[m_s], color=C_OBS, lw=1.6, label="AMO_res spectrum (1882–2000)")
ax.fill_between(pers[m_s], 0, pwr[m_s], color=C_OBS, alpha=0.10)
for p_mark, lbl, col, yoff in [
    (8.850,  "8.85 yr\n(Perigee)",  "#dc2626", 11.4),
    (9.306,  "9.31 yr\n(½ Nodal)",  "#ea580c",  8.6),
    (18.613, "18.61 yr\n(Nodal)",   "#0f766e",  6.2),
]:
    ax.axvline(p_mark, color=col, ls="--", lw=1.2)
    ax.text(p_mark + (0.35 if p_mark != 8.850 else -0.35), yoff, lbl,
            ha=("left" if p_mark != 8.850 else "right"), va="top",
            fontsize=8.2, fontweight="bold", color=col)
ax.set_xlim(2.0, 25.0)
ax.set_ylim(0, 12.8)
ax.set_xlabel("Period (years)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("% of Residual Variance", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("A. Fast AMO Residual Spectrum: Dominated by 9.05 yr (11.1%) & 19.1 yr (4.4%)", fontsize=10.3, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B: Full-span 3-Band Physical Model vs Observed amo.dat (12-mo)
ax = axes[0, 1]
a12 = ma12(amo)
p3_12 = ma12(p_3b)
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, a12[m], color=C_OBS, lw=1.35, alpha=0.88, label="Observed amo.dat (12-mo)")
ax.plot(tp, p3_12[m], color=C_MOD, lw=1.65, alpha=0.92,
        label=f"3-Band Model (12-mo TR {corr(a12[m_tr],p3_12[m_tr]):+.3f}, HO {corr(a12[m_ho],p3_12[m_ho]):+.3f}, Full {corr(a12[m],p3_12[m]):+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylabel("AMO Index (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title(
    f"B. Full 3-Band Physical Model  |  Raw TR {corr(amo[m_tr],p_3b[m_tr]):+.3f}, HO {corr(amo[m_ho],p_3b[m_ho]):+.3f}, Full {corr(amo[m],p_3b[m]):+.3f}",
    fontsize=10.1, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C: Zoomed 2000-2022 OOS Fast Residual vs +12m Lagged MEEUS_MAIN ENSO Bridge
ax = axes[1, 0]
ar12 = ma12(amo_res)
pe12 = ma12(p_res_enso)
ax.axhline(0.0, color="#94a3b8", lw=0.8)
ax.plot(t[m_ho], ar12[m_ho], color=C_OBS, lw=1.8, label="Observed AMO_res (12-mo, <25 yr)")
ax.plot(t[m_ho], pe12[m_ho], color=C_MOD, lw=1.8,
        label=f"+12m Lagged MEEUS_MAIN ENSO Bridge (OOS 12-mo R = {corr(ar12[m_ho],pe12[m_ho]):+.3f}, raw {corr(amo_res[m_ho],p_res_enso[m_ho]):+.3f})")
ax.set_xlim(2000.0, 2022.2)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("AMO Fast Residual (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("C. OOS 2000–2022 Fast Cycling: +12-Mo Lagged ENSO Atmospheric Bridge", fontsize=10.3, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel D: 3-Band Progression Bars
ax = axes[1, 1]
lbls = ["1. Emergent M_t\n(66.3 yr)", "2. + Nodal/Perig\n(18.6, 9.3, 8.85y)", "3. + 12m ENSO\nBridge", "4. Full 3-Band\nModel"]
x = np.arange(len(lbls))
preds = [p_mt, p_mtlp, p_mten, p_3b]
v_tr   = [corr(amo[m_tr], p[m_tr]) for p in preds]
v_ho   = [corr(amo[m_ho], p[m_ho]) for p in preds]
v_12tr = [corr(a12[m_tr], ma12(p)[m_tr]) for p in preds]
v_12fl = [corr(a12[m],    ma12(p)[m])    for p in preds]

w = 0.20
b1 = ax.bar(x - 1.5*w, v_tr,   w, color="#64748b", alpha=0.88, label="Raw TR (1882–2000)")
b2 = ax.bar(x - 0.5*w, v_ho,   w, color="#f59e0b", alpha=0.90, label="Raw OOS HO (2000–2022)")
b3 = ax.bar(x + 0.5*w, v_12tr, w, color=C_MOD,     alpha=0.88, label="12-mo TR (1882–2000)")
b4 = ax.bar(x + 1.5*w, v_12fl, w, color=C_R3,      alpha=0.88, label="12-mo Full (1882–2022)")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:+.2f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e293b")

ax.axhline(0.70, color="#dc2626", ls="--", lw=1.0, alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(lbls, fontsize=8.4, fontweight="bold")
ax.set_ylim(0, 0.92)
ax.set_ylabel("Pearson Correlation R", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("D. Cumulative Skill Across the 3 Physical AMO Frequency Bands", fontsize=10.3, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "amo_fast_cycling_3band.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
