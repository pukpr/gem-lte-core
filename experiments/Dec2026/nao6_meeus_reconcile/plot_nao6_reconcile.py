#!/usr/bin/env python3
"""3-Panel Reconciliation Chart: Archived NAO6 (Z52) vs. Adopted MEEUS_MAIN/R3 (besk=0, IR=-0.90)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/nao6_meeus_reconcile")
RES = {r["name"]: r for r in json.loads((DIR / "nao6_meeus_reconcile.json").read_text())}

def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]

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
C_Z52 = "#475569"
C_TEAL = "#0f766e"

fig = plt.figure(figsize=(16.6, 10.0), facecolor="white")
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], left=0.055, right=0.98, top=0.89, bottom=0.08, hspace=0.35, wspace=0.19)

fig.suptitle(
    "Reconciling Archived NAO6 (Z52 + besk=0.20) with Bessel-Free TIDES=MEEUS_MAIN (IR = −0.90)",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Adopting NAO6 6-leg + MATHIEU_ANN + W5 + WRIDGE=0.01 + IR=−0.90 into MEEUS_MAIN (besk=0, zero dLOD) "
    "recovers 90% of Z52's 12-mo NAO holdout (+0.522 vs +0.581) and 85% of 6-leg OOS (+0.201 vs +0.237)",
    fontsize=9.0, color="#475569", ha="left"
)

# Panel A (Top, full-width): Bar chart across all 6 cases
axA = fig.add_subplot(gs[0, :])
order = [
    ("C1_Z52_Archived_Besk020",    "C1: Z52 Archived\n(besk=0.20, dLOD)"),
    ("C4_MEEUS_MAIN_Besk0_IRm090", "C4: MEEUS_MAIN\n(besk=0, IR=−0.90)"),
    ("C2_MEEUS_MAIN_Besk0",        "C2: MEEUS_MAIN\n(besk=0, IR=−0.07)"),
    ("C3_MEEUS_MAIN_Besk020",      "C3: MEEUS_MAIN\n(besk=0.20, IR=−0.07)"),
    ("C6_MEEUS_R3_Besk020",        "C6: MEEUS_R3\n(besk=0.20, IR=−0.07)"),
    ("C5_MEEUS_R3_Besk0",          "C5: MEEUS_R3\n(besk=0, IR=−0.07)"),
]
x = np.arange(len(order))
w = 0.21
v_tr   = [RES[k]["nao_TR"]     for k, _ in order]
v_ho   = [RES[k]["nao_HO"]     for k, _ in order]
v_ho12 = [RES[k]["nao_HO_12m"] for k, _ in order]
v_m6ho = [RES[k]["mean6_HO"]   for k, _ in order]

b1 = axA.bar(x - 1.5*w, v_tr,   w, color="#94a3b8", alpha=0.88, label="nao.dat TR (1880–2000)")
b2 = axA.bar(x - 0.5*w, v_ho,   w, color=C_MOD,     alpha=0.88, label="nao.dat OOS HO raw (2000–2020)")
b3 = axA.bar(x + 0.5*w, v_ho12, w, color="#ea580c", alpha=0.90, label="nao.dat OOS HO 12-mo (2000–2020)")
b4 = axA.bar(x + 1.5*w, v_m6ho, w, color=C_TEAL,    alpha=0.88, label="6-Leg Mean OOS HO (2000–2020)")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.018 if h >= 0 else -0.018
        axA.text(bar.get_x() + bar.get_width()/2, h + dy, f"{h:+.2f}",
                 ha="center", va=va, fontsize=7.5, fontweight="bold", color="#1e293b")

axA.axhline(0.0, color="#334155", lw=0.9)
axA.set_xticks(x)
axA.set_xticklabels([lbl for _, lbl in order], fontsize=8.6, fontweight="bold")
axA.set_ylim(-0.28, 0.88)
axA.set_ylabel("Pearson Correlation R", fontsize=9.4, fontweight="bold", color="#1e293b")
axA.set_title("A. 6-Leg NAO6 Benchmark: Adopting Archived Elements + IR = −0.90 into MEEUS_MAIN & MEEUS_R3", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
axA.grid(axis="y")
axA.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B (Bottom-Left): Zoomed OOS 2000-2020 (12-mo nao.dat)
axB = fig.add_subplot(gs[1, 0])
c1 = RES["C1_Z52_Archived_Besk020"]["leg1"]
c4 = RES["C4_MEEUS_MAIN_Besk0_IRm090"]["leg1"]
t = np.array(c1["t"])
m_ho = (t >= 2000.0) & (t <= 2020.0)
axB.axhline(0.0, color="#94a3b8", lw=0.8)
axB.plot(t[m_ho], ma12(np.array(c1["obs"]))[m_ho], color=C_OBS, lw=1.9, label="Observed nao.dat (12-mo)")
axB.plot(t[m_ho], ma12(np.array(c4["mod"]))[m_ho], color=C_MOD, lw=1.9,
         label=f"C4: MEEUS_MAIN (besk=0, IR=−0.90) — HO 12m {RES['C4_MEEUS_MAIN_Besk0_IRm090']['nao_HO_12m']:+.3f}")
axB.plot(t[m_ho], ma12(np.array(c1["mod"]))[m_ho], color=C_Z52, lw=1.4, ls="--",
         label=f"C1: Z52 Archived (besk=0.20) — HO 12m {RES['C1_Z52_Archived_Besk020']['nao_HO_12m']:+.3f}")
axB.set_xlim(2000.0, 2020.0)
axB.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_ylabel("NAO Index (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_title("B. Strictly OOS 2000–2020 Holdout: C4 (MEEUS_MAIN) vs. C1 (Z52)", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
axB.grid(True)
axB.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C (Bottom-Right): Per-Leg 2000-2020 OOS Holdout across all 6 NAO6 legs
axC = fig.add_subplot(gs[1, 1])
legs = ["nao.dat", "nao_gib.dat", "azores_reykjavik.dat", "azores.dat", "gibraltar.dat", "reykjavik.dat"]
short_legs = ["NAO", "NAO_Gib", "Azo−Reyk", "Azores", "Gibraltar", "Reykjavik"]
xl = np.arange(len(legs))
w3 = 0.26
y_c1 = [RES["C1_Z52_Archived_Besk020"]["legs"][l]["HO_2000_2020"]    for l in legs]
y_c4 = [RES["C4_MEEUS_MAIN_Besk0_IRm090"]["legs"][l]["HO_2000_2020"] for l in legs]
y_c2 = [RES["C2_MEEUS_MAIN_Besk0"]["legs"][l]["HO_2000_2020"]        for l in legs]

axC.bar(xl - w3, y_c1, w3, color=C_Z52, alpha=0.85, label="C1: Z52 Archived (mean +0.237)")
axC.bar(xl,      y_c4, w3, color=C_MOD, alpha=0.90, label="C4: MEEUS_MAIN IR=−0.90 (mean +0.201)")
axC.bar(xl + w3, y_c2, w3, color="#cbd5e1", alpha=0.95, edgecolor="#64748b", label="C2: MEEUS_MAIN IR=−0.07 (mean +0.048)")
axC.axhline(0.0, color="#334155", lw=0.9)
axC.set_xticks(xl)
axC.set_xticklabels(short_legs, fontsize=8.5, fontweight="bold")
axC.set_ylim(-0.26, 0.74)
axC.set_ylabel("OOS 2000–2020 Pearson R", fontsize=9.3, fontweight="bold", color="#1e293b")
axC.set_title("C. Per-Leg OOS Holdout Across All 6 North Atlantic Pressure Legs", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
axC.grid(axis="y")
axC.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "nao6_meeus_reconcile.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
