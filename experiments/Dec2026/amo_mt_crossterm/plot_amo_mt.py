#!/usr/bin/env python3
"""4-Panel AMO Dashboard: Emergent ~120-133 yr M_t Cross-Term (a/r)^3*(3sin^2(dec)-1) on amo.dat."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/amo_mt_crossterm")
sys.path.insert(0, str(DIR))
from run_amo_mt import build_r_mt, corr, ma12, bp_gt25

D = json.loads((DIR / "amo_mt_results.json").read_text())
t = np.array(D["t"])
amo = np.array(D["amo"])
m = t >= 1882.0
tp = t[m]
amop = amo[m]
m_tr = (t >= 1882.0) & (t < 2000.0)
m_ho = t >= 2000.0
m_btr = t >= 1950.0
m_bho = (t >= 1882.0) & (t < 1950.0)

# Build 5-DOF quadrature emergent M_t (Julian 365.25 d -> 132.6 yr / 66.3 yr)
r1 = build_r_mt(t, 365.25)
r2 = np.zeros_like(r1); r2[120:] = r1[120:] - r1[:-120]; r2[:120] = r2[120]
r2 = (r2 - r2.mean()) / r2.std()
X_q = np.column_stack([np.ones(len(t)), r1, r2, r1*r1 - r2*r2, 2*r1*r2])
w_fwd, _, _, _ = np.linalg.lstsq(X_q[m_tr], amo[m_tr], rcond=None)
p_fwd = X_q @ w_fwd
w_bc, _, _, _ = np.linalg.lstsq(X_q[m_btr], amo[m_btr], rcond=None)
p_bc = X_q @ w_bc

r_fwd_tr = corr(amo[m_tr], p_fwd[m_tr])
r_fwd_ho = corr(amo[m_ho], p_fwd[m_ho])
r_fwd_all = corr(amo[m], p_fwd[m])
r_fwd_12 = corr(ma12(amo)[m], ma12(p_fwd)[m])
r_fwd_md = corr(bp_gt25(amo[m]), bp_gt25(p_fwd[m]))
r_bc_raw = corr(amo[m_bho], p_bc[m_bho])
r_bc_12  = corr(ma12(amo)[m_bho], ma12(p_bc)[m_bho])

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
    "Atlantic Multidecadal Oscillation (amo.dat, 1882–2022): Emergent M_t Cross-Term (a/r)³·(3sin²δ−1)",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Pure Meeus Ch. 47 distance × declination cross-term strobed by annual comb P(t) at 365.25 d (132.6 yr -> 66.3 yr quadrature, 5 DOF, zero ad-hoc sinusoids)",
    fontsize=9.6, color="#475569", ha="left"
)

# Panel A: Forward Fit (Train 1882-2000, OOS 2000-2022)
ax = axes[0, 0]
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, ma12(amop), color=C_OBS, lw=1.35, alpha=0.90, label="Observed amo.dat (12-mo)")
ax.plot(tp, ma12(p_fwd[m]), color=C_MOD, lw=1.9, alpha=0.92,
        label=f"Pure 5-DOF X_mt (12-mo Full {r_fwd_12:+.3f}, Raw TR {r_fwd_tr:+.3f} / HO {r_fwd_ho:+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylabel("AMO Index (12-mo)", fontsize=9.4, fontweight="bold", color="#1e293b")
ax.set_title(
    f"A. Pure 5-DOF Emergent X_mt (Julian 132.6 / 66.3 yr)  |  Full R = {r_fwd_all:+.3f}, MD>25 = {r_fwd_md:+.3f}",
    fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B: 70-Yr Strictly Out-of-Sample Backcast (1882-1950 trained ONLY on 1950-2022)
ax = axes[0, 1]
ax.axvspan(1882.0, 1950.0, color="#e0f2fe", alpha=0.50, zorder=0, label="70-Yr OOS Backcast (1882–1950)")
ax.axvline(1950.0, color="#0284c7", ls="--", lw=1.1, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, ma12(amop), color=C_OBS, lw=1.35, alpha=0.90, label="Observed amo.dat (12-mo)")
ax.plot(tp, ma12(p_bc[m]), color=C_MOD, lw=1.9, alpha=0.92,
        label=f"X_mt Backcast (OOB 1882–1950: raw {r_bc_raw:+.3f}, 12-mo {r_bc_12:+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylabel("AMO Index (12-mo)", fontsize=9.4, fontweight="bold", color="#1e293b")
ax.set_title(
    "B. 70-Yr Out-of-Sample Backcast (1882–1950, Trained Strictly on 1950–2022)",
    fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a"
)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C: >25 yr Multidecadal AMO Arch Comparison
ax = axes[1, 0]
obs_md = bp_gt25(amop)
fwd_md = bp_gt25(p_fwd[m])
r3_base_md = bp_gt25(np.array(D["comb_res"]["MEEUS_R3_Base_F"]["pred"])[m])
ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
ax.axhline(0.0, color="#94a3b8", lw=0.7)
ax.plot(tp, obs_md / np.std(obs_md), color=C_OBS, lw=2.1, label="Observed AMO (>25 yr arch)")
ax.plot(tp, fwd_md / np.std(fwd_md), color=C_MOD, lw=2.1, label=f"Pure 5-DOF X_mt (>25 yr arch, R = {r_fwd_md:+.3f})")
ax.plot(tp, r3_base_md / np.std(r3_base_md), color="#64748b", lw=1.2, ls="--", alpha=0.80,
        label=f"Bare MEEUS_R3 (no X_mt, R = {D['comb_res']['MEEUS_R3_Base_F']['MD25']:+.3f})")
ax.set_xlim(1882, 2022.5)
ax.set_ylim(-2.5, 2.8)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("Standardized Amplitude (σ)", fontsize=9.4, fontweight="bold", color="#1e293b")
ax.set_title("C. Multidecadal (>25 yr) AMO Arch: Bare MEEUS_R3 vs. Emergent X_mt", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel D: Skill Summary Bars
ax = axes[1, 1]
metrics = ["TR raw\n(1882–2000)", "Full 140y\n(raw)", "Full 140y\n(12-mo)", "MD >25 yr\nArch"]
x = np.arange(len(metrics))
bm = D["comb_res"]["MEEUS_MAIN_Base_F"]
br = D["comb_res"]["MEEUS_R3_Base_F"]
rm_x = D["comb_res"]["MEEUS_R3_plus_Xmt_F"]

v_main = [bm["TR"], corr(amo[m], np.array(bm["pred"])[m]), corr(ma12(amo)[m], ma12(np.array(bm["pred"]))[m]), bm["MD25"]]
v_r3   = [br["TR"], corr(amo[m], np.array(br["pred"])[m]), corr(ma12(amo)[m], ma12(np.array(br["pred"]))[m]), br["MD25"]]
v_xmt  = [r_fwd_tr, r_fwd_all, r_fwd_12, r_fwd_md]
v_comb = [rm_x["TR"], corr(amo[m], np.array(rm_x["pred"])[m]), corr(ma12(amo)[m], ma12(np.array(rm_x["pred"]))[m]), rm_x["MD25"]]

w = 0.20
b1 = ax.bar(x - 1.5*w, v_main, w, color="#94a3b8", alpha=0.85, label="Bare MEEUS_MAIN")
b2 = ax.bar(x - 0.5*w, v_r3,   w, color="#64748b", alpha=0.85, label="Bare MEEUS_R3")
b3 = ax.bar(x + 0.5*w, v_xmt,  w, color=C_MOD,     alpha=0.90, label="Pure 5-DOF X_mt (jul133)")
b4 = ax.bar(x + 1.5*w, v_comb, w, color=C_R3,      alpha=0.90, label="MEEUS_R3 + X_mt (trop121)")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:+.2f}",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1e293b")

ax.axhline(0.0, color="#334155", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=8.8, fontweight="bold")
ax.set_ylim(-0.05, 1.10)
ax.set_ylabel("Pearson Correlation R", fontsize=9.4, fontweight="bold", color="#1e293b")
ax.set_title("D. AMO Skill Lift from Pure Emergent M_t Cross-Term", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "amo_mt_crossterm.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
