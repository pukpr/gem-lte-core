#!/usr/bin/env python3
"""4-Panel Head-to-Head Validation Comparison: TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/ninox_comprehensive_val")
D_MAIN = json.loads((DIR / "ninox_comprehensive_validation.json").read_text())
D_R3   = json.loads((DIR / "ninox_val_meeus_r3.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": ":",
    "grid.linewidth": 0.8,
})

C_MAIN = "#dc2626"   # red
C_R3   = "#0f766e"   # teal
C_OBS  = "#1d4ed8"   # blue

fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.08, wspace=0.20, hspace=0.32)

fig.suptitle(
    "4-Leg NINOx Comprehensive Validation: TIDES=MEEUS_MAIN (54 DOF) vs. TIDES=MEEUS_R3 (53 DOF)",
    fontsize=14.5, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Identical 4-leg raw unfiltered setup (F9 = -1, NM = 2, besk = 0, TREND = FALSE)  |  "
    "MEEUS_R3 has a much wider optimization basin (low k1,k2); MEEUS_MAIN leads decisively on OOS & TAO skill",
    fontsize=9.8, color="#475569", ha="left"
)

# ------------------------------------------------------------------
# PANEL A: Pillar 1 — Basin-of-Attraction Recovery Rate (Mode A & B)
# ------------------------------------------------------------------
ax = axes[0, 0]
p1m = D_MAIN["pillar1_perturbation"]
p1r = D_R3["pillar1_perturbation"]
mA_m, mA_r = p1m["winding_basin"], p1r["winding_basin"]
mB_m, mB_r = p1m["joint_basin"],   p1r["joint_basin"]

labels_A = [f"W±{int(round(100*x['level']))}%" for x in mA_m]
labels_B = [f"J±{int(round(100*x['level']))}%" for x in mB_m]
x_labels = labels_A + labels_B
x = np.arange(len(x_labels))

rec_main = [20.0 * d["recovered_of_5"] for d in mA_m] + [20.0 * d["recovered_of_5"] for d in mB_m]
rec_r3   = [20.0 * d["recovered_of_5"] for d in mA_r] + [20.0 * d["recovered_of_5"] for d in mB_r]

w = 0.36
b1 = ax.bar(x - w/2, rec_main, w, color=C_MAIN, alpha=0.88, label="MEEUS_MAIN (k1=16.3, k2=114 rad)")
b2 = ax.bar(x + w/2, rec_r3,   w, color=C_R3,   alpha=0.88, label="MEEUS_R3 (k1=1.82, k2=6.44 rad)")

ax.axvline(3.5, color="#94a3b8", ls="--", lw=1.1)
ax.text(1.5, 112, "Mode A: Winding (k1, k2)", ha="center", fontsize=8.6, fontweight="bold", color="#334155")
ax.text(5.5, 112, "Mode B: Joint (k1,k2,bg,as,m)", ha="center", fontsize=8.6, fontweight="bold", color="#334155")

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{int(round(h))}%",
            ha="center", va="bottom", fontsize=7.5, color="#1e293b", fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=8.5)
ax.set_ylim(0, 144)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Basin Recovery Rate (%)", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title(
    f"A. Pillar 1 — Warm-Start Recovery  (Warm TR/HO: MAIN +{p1m['warm_TR']:.3f}/+{p1m['warm_HO']:.3f}, R3 +{p1r['warm_TR']:.3f}/+{p1r['warm_HO']:.3f})",
    fontsize=10.1, fontweight="bold", loc="left", pad=8, color="#0f172a"
)
ax.grid(axis="y")
ax.legend(loc="upper center", ncol=2, fontsize=8.1, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# PANEL B: Pillar 2 — 14-Fold Rolling 10-Yr OOS Mean4 (1882-2022)
# ------------------------------------------------------------------
ax = axes[0, 1]
f_main = D_MAIN["pillar2_rolling_cv"]["folds"]
f_r3   = D_R3["pillar2_rolling_cv"]["folds"]
dec_lbls = [f"{f['decade'].split('-')[0]}\n-{f['decade'].split('-')[1][2:]}" for f in f_main]
m4_main = [f["mean4"] for f in f_main]
m4_r3   = [f["mean4"] for f in f_r3]
xd = np.arange(len(dec_lbls))

ax.plot(xd, m4_main, "-o", color=C_MAIN, lw=2.1, ms=5.5, label=f"MEEUS_MAIN (avg +{np.mean(m4_main):.3f}, 56/56 pos)")
ax.plot(xd, m4_r3,   "-s", color=C_R3,   lw=2.0, ms=5.0, label=f"MEEUS_R3   (avg +{np.mean(m4_r3):.3f}, 56/56 pos)")
ax.fill_between(xd, m4_r3, m4_main, where=np.array(m4_main) >= np.array(m4_r3), color=C_MAIN, alpha=0.10, interpolate=True)
ax.fill_between(xd, m4_r3, m4_main, where=np.array(m4_main) <  np.array(m4_r3), color=C_R3,   alpha=0.14, interpolate=True)
ax.axhline(0.0, color="#64748b", lw=0.8)

sm = D_MAIN["pillar2_rolling_cv"]["stitched"]
sr = D_R3["pillar2_rolling_cv"]["stitched"]
z_txt = "140-yr OOS Raw (Z):\n" + "\n".join(
    f"{k:<7s} MAIN {sm[k]['OOS_140y_raw']:+.2f} ({sm[k]['Z_circ']:+.1f}σ) | R3 {sr[k]['OOS_140y_raw']:+.2f} ({sr[k]['Z_circ']:+.1f}σ)"
    for k in ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]
)
ax.text(
    0.02, 0.03, z_txt, transform=ax.transAxes, ha="left", va="bottom",
    fontsize=7.2, family="monospace",
    bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#cbd5e1", alpha=0.96)
)

ax.set_xticks(xd)
ax.set_xticklabels(dec_lbls, fontsize=7.6)
ax.set_ylim(-0.18, 0.88)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax.set_ylabel("4-Leg Mean OOS Pearson R", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title("B. Pillar 2 — 14-Fold Rolling 10-Yr OOS Skill (1882–2022)", fontsize=10.8, fontweight="bold", loc="left", pad=8, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# PANEL C: Pillar 3 — MZI Folded Mirror Symmetry (1.0 cpy Z-score)
# ------------------------------------------------------------------
ax = axes[1, 0]
legs = ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]
xl = np.arange(len(legs))
z_obs  = [D_MAIN["pillar3_mzi_mirror"][k]["obs_Z"] for k in legs]
z_main = [D_MAIN["pillar3_mzi_mirror"][k]["mod_Z"] for k in legs]
z_r3   = [D_R3["pillar3_mzi_mirror"][k]["mod_Z"]   for k in legs]

w3 = 0.25
bo = ax.bar(xl - w3, z_obs,  w3, color=C_OBS,  alpha=0.88, label="Observed SST (Mo 11.7–12.3)")
bm = ax.bar(xl,      z_main, w3, color=C_MAIN, alpha=0.88, label="MEEUS_MAIN Model (Mo 1.7–1.8)")
br = ax.bar(xl + w3, z_r3,   w3, color=C_R3,   alpha=0.88, label="MEEUS_R3 Model (Mo 1.7)")

for bars in (bo, bm, br):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.45, f"+{h:.1f}σ",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")

ax.axhline(2.0, color="#94a3b8", ls="--", lw=0.9, label="2σ significance threshold")
ax.set_xticks(xl)
ax.set_xticklabels(legs, fontsize=9.2, fontweight="bold")
ax.set_ylim(0, 29.0)
ax.set_ylabel("Mirror-Symmetry Z-Score (σ)", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title("C. Pillar 3 — MZI Folded Annual Mirror Symmetry (1.0 cpy)", fontsize=10.8, fontweight="bold", loc="left", pad=8, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

# ------------------------------------------------------------------
# PANEL D: Pillar 4 — Independent TAO 20°C Isotherm (OOS 2000–2023)
# ------------------------------------------------------------------
ax = axes[1, 1]
regs = ["West", "Central", "East", "Tilt(E-W)"]
xr = np.arange(len(regs))

p4m = D_MAIN["pillar4_tao_buoy"]
p4r = D_R3["pillar4_tao_buoy"]
r_main_oos = [p4m[k]["oos_R"] for k in regs]
r_r3_oos   = [p4r[k]["oos_R"] for k in regs]
z_main_oos = [p4m[k]["oos_Z"] for k in regs]
z_r3_oos   = [p4r[k]["oos_Z"] for k in regs]

w2 = 0.34
b1 = ax.bar(xr - w2/2, r_main_oos, w2, color=C_MAIN, alpha=0.88, label="MEEUS_MAIN OOS 2000–2023")
b2 = ax.bar(xr + w2/2, r_r3_oos,   w2, color=C_R3,   alpha=0.88, label="MEEUS_R3 OOS 2000–2023")
ax.axhline(0.0, color="#334155", lw=0.9)

for bar, rv, zv in zip(b1, r_main_oos, z_main_oos):
    va = "bottom" if rv >= 0 else "top"
    dy = 0.022 if rv >= 0 else -0.022
    ax.text(bar.get_x() + bar.get_width()/2, rv + dy, f"{rv:+.2f}\n({zv:+.1f}σ)",
            ha="center", va=va, fontsize=7.8, fontweight="bold", color="#991b1b")

for bar, rv, zv in zip(b2, r_r3_oos, z_r3_oos):
    va = "bottom" if rv >= 0 else "top"
    dy = 0.022 if rv >= 0 else -0.022
    ax.text(bar.get_x() + bar.get_width()/2, rv + dy, f"{rv:+.2f}\n({zv:+.1f}σ)",
            ha="center", va=va, fontsize=7.8, fontweight="bold", color="#115e59")

ax.text(
    0.02, 0.96,
    f"Tilt(E−W) OOS DTW±3m: MAIN +{p4m['Tilt(E-W)']['oos_DTW3']:.3f} vs R3 +{p4r['Tilt(E-W)']['oos_DTW3']:.3f}\n"
    f"Full 1982–2023 Tilt R: MAIN +{p4m['Tilt(E-W)']['full_R']:.3f} "
    f"({p4m['Tilt(E-W)']['full_Z']:+.1f}σ) vs "
    f"R3 +{p4r['Tilt(E-W)']['full_R']:.3f} ({p4r['Tilt(E-W)']['full_Z']:+.1f}σ)",
    transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
    bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", alpha=0.95)
)

ax.set_xticks(xr)
ax.set_xticklabels(regs, fontsize=9.2, fontweight="bold")
ax.set_ylim(-0.68, 0.82)
ax.set_ylabel("Independent OOS Pearson R vs TAO D20", fontsize=9.5, fontweight="bold", color="#1e293b")
ax.set_title("D. Pillar 4 — Independent TAO 20°C Isotherm Depth (OOS 2000–2023)", fontsize=10.8, fontweight="bold", loc="left", pad=8, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

out_png = DIR / "ninox_val_main_vs_r3.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
