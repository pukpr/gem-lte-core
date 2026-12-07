#!/usr/bin/env python3
"""Plot 2-panel #DOF Complexity & Reconciliation Pareto: MEEUS_MAIN vs MEEUS_R3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/enso_meeus_r3")
CLEAN = json.loads((BASE / "dof_reconcile_clean.json").read_text())
RSPACE = json.loads((BASE / "dof_rspace_pareto.json").read_text())
OUT_PNG = BASE / "dof_pareto_main_vs_r3.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.85, "font.size": 9.4,
})

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"wspace": 0.24})

# Panel A: Winding Pruning Pareto (NM = 6 -> 1, DOF = 66 -> 51)
ax = axes[0]
keep_labels = ["All 6 (k1..k6)", "Drop k6 (400)", "NM=4 (k1,k2,k3,k4)", "NM=3 (k1,k2,k3)", "NM=2 (k1,k2)", "NM=1 (k1)"]
pts = [r for r in CLEAN["stage_a"] if r["label"] in keep_labels]
pts.sort(key=lambda r: r["dof"])
dofs = [r["dof"] for r in pts]
e_ho = [r["ENSO_HO"] for r in pts]
n_ho = [r["N34_HO"] for r in pts]
s_ho = [r["SOI_HO"] for r in pts]
e_tr = [r["ENSO_TR"] for r in pts]

ax.plot(dofs, s_ho, "-o",  color="#1d4ed8", lw=1.6, ms=5.5, label="SOI Holdout (2000–2017.6, raw)")
ax.plot(dofs, n_ho, "-s",  color="#16a34a", lw=1.6, ms=5.5, label="NINO3.4 Holdout (2000–2017.6, raw)")
ax.plot(dofs, e_ho, "-^",  color="#dc2626", lw=1.7, ms=6.0, label="enso.dat Holdout (2000–2017.6, raw)")
ax.plot(dofs, e_tr, "--^", color="#dc2626", lw=1.2, ms=4.5, alpha=0.65, label="enso.dat Train (1882–2000, raw)")
ax.axvline(54, color="#d97706", ls=":", lw=1.2, label="Reconciled Sweet Spot: NM=2 (54 DOF)")
ax.scatter([62], [0.605], marker="*", s=140, color="#64748b", zorder=5, label="MEEUS_R3 (62 DOF) on enso.dat HO (+0.605)")
for r in pts:
    ax.annotate(f"NM={r['nm']}", (r["dof"], r["ENSO_HO"]), xytext=(0, -14),
                textcoords="offset points", ha="center", fontsize=7.6, color="#7f1d1d", fontweight="bold")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("Total Free Degrees of Freedom (#DOF)")
ax.set_ylabel("Unfiltered Raw Monthly Correlation (R)")
ax.set_xlim(49.5, 67.5)
ax.set_ylim(0.52, 0.80)
ax.set_title("A. Winding Pruning Pareto: NM=2 (54 DOF) Matches Full NM=6 (66 DOF)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.5)

# Panel B: R-Space Potential Pruning — Phase Sensitivity Cliff (rms(R) vs Holdout R)
ax = axes[1]
nm2_pts = [r for r in RSPACE if r["nm"] == 2]
rms_v = [r["rms_R"] for r in nm2_pts]
eh_v  = [r["ENSO_HO"] for r in nm2_pts]
sh_v  = [r["SOI_HO"] for r in nm2_pts]
nh_v  = [r["N34_HO"] for r in nm2_pts]
tags  = ["Poly4+5Cos\n(54p)", "Cubic+5Cos\n(51p)", "Cubic+2Cos\n(45p)", "Cubic+1Cos\n(43p)", "Quad+2Cos\n(43p)", "Quad+1Cos\n(41p)", "Lin+1Cos\n(38p)"]

ax.plot(rms_v, sh_v, "-o", color="#1d4ed8", lw=1.6, ms=5.5, label="SOI Holdout (NM=2)")
ax.plot(rms_v, nh_v, "-s", color="#16a34a", lw=1.6, ms=5.5, label="NINO3.4 Holdout (NM=2)")
ax.plot(rms_v, eh_v, "-^", color="#dc2626", lw=1.7, ms=6.0, label="enso.dat Holdout (NM=2)")
ax.axhline(0, color="#444444", lw=0.7)
# Mark phase wrap cliff: k2 * rms_R = pi/2 -> rms_R ~ 0.014, pi -> 0.028
ax.axvline(0.014, color="#d97706", ls="--", lw=1.0, alpha=0.85, label="k₂·rms(R) = π/2 (rms = 0.014)")
for x0, y0, tg in zip(rms_v[:4], sh_v[:4], tags[:4]):
    ax.annotate(tg, (x0, y0), xytext=(5, 4), textcoords="offset points", fontsize=7.2, color="#1e293b")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("Integrated Manifold Error rms(R_hat − R_main)")
ax.set_ylabel("Holdout (2000–2017.6) Raw Correlation (R)")
ax.set_xlim(-0.005, 0.19)
ax.set_ylim(-0.40, 0.85)
ax.set_title("B. Why O(M,N) Potential Terms Are Irreducible (k₂ = 114 rad Phase Cliff)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.8)

fig.suptitle("#DOF Complexity Audit & Reconciliation: TIDES=MEEUS_MAIN (66 → 54 DOF) vs. TIDES=MEEUS_R3 (62 → 53 DOF)",
             fontsize=11.4, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.945])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
plt.close(fig)
print(f"Saved {OUT_PNG}")
