#!/usr/bin/env python3
"""3-Panel BAL4 Reconciliation Dashboard: Archived Z52 vs. Bessel-Free MEEUS_R3 & MEEUS_MAIN."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/bal4_meeus_reconcile")
RES = {r["name"]: r for r in json.loads((DIR / "bal4_meeus_reconcile.json").read_text())}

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

C_OBS  = "#1d4ed8"
C_MOD  = "#dc2626"
C_Z52  = "#475569"
C_TEAL = "#0f766e"

fig = plt.figure(figsize=(16.6, 10.0), facecolor="white")
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], left=0.055, right=0.98, top=0.89, bottom=0.08, hspace=0.35, wspace=0.19)

fig.suptitle(
    "4-Leg Baltic MSL (BAL4): Bessel-Free TIDES=MEEUS_R3 (IR = −0.90) Beats Archived Z52 by 2.8× OOS",
    fontsize=14.3, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Pure MSL BAL4 (baltic_3pt_na, stockholm, helsinki, warnemunde; Train 1880–2000 → OOS 2000–2020)  |  "
    "MEEUS_R3 (besk=0, IR=−0.90) reaches +0.186 on baltic_3pt (+0.134 4-leg mean) vs. Z52 +0.068 (+0.048)",
    fontsize=9.1, color="#475569", ha="left"
)

# Panel A: Bar chart across all 6 cases
axA = fig.add_subplot(gs[0, :])
order = [
    ("B6_MEEUS_R3_Besk0_IRm090",   "B6: MEEUS_R3\n(besk=0, IR=−0.90)"),
    ("B5_MEEUS_R3_Besk0_IRbase",   "B5: MEEUS_R3\n(besk=0, IR=base)"),
    ("B1_Z52_Archived_Besk020",    "B1: Z52 Archived\n(besk=0.20, dLOD)"),
    ("B4_MEEUS_MAIN_Besk0_IRm090", "B4: MEEUS_MAIN\n(besk=0, IR=−0.90)"),
    ("B3_MEEUS_MAIN_Besk0_IRm050", "B3: MEEUS_MAIN\n(besk=0, IR=−0.50)"),
    ("B2_MEEUS_MAIN_Besk0_IRbase", "B2: MEEUS_MAIN\n(besk=0, IR=base)"),
]
x = np.arange(len(order))
w = 0.25
v_tr   = [RES[k]["bal_TR"]   for k, _ in order]
v_ho   = [RES[k]["bal_HO"]   for k, _ in order]
v_m4ho = [RES[k]["mean4_HO"] for k, _ in order]

b1 = axA.bar(x - w, v_tr,   w, color="#94a3b8", alpha=0.88, label="baltic_3pt TR (1880–2000)")
b2 = axA.bar(x,     v_ho,   w, color=C_MOD,     alpha=0.90, label="baltic_3pt OOS HO raw (2000–2020)")
b3 = axA.bar(x + w, v_m4ho, w, color=C_TEAL,    alpha=0.90, label="4-Leg Mean OOS HO (2000–2020)")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        axA.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:+.3f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")

axA.axhline(0.0, color="#334155", lw=0.9)
axA.set_xticks(x)
axA.set_xticklabels([lbl for _, lbl in order], fontsize=8.6, fontweight="bold")
axA.set_ylim(0.0, 0.74)
axA.set_ylabel("Pearson Correlation R", fontsize=9.4, fontweight="bold", color="#1e293b")
axA.set_title("A. 4-Leg BAL4 Benchmark: MEEUS_R3 (besk=0, IR=−0.90) vs. MEEUS_MAIN & Archived Z52", fontsize=10.6, fontweight="bold", loc="left", pad=7, color="#0f172a")
axA.grid(axis="y")
axA.legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel B (Bottom-Left): Zoomed OOS 2000-2020 baltic_3pt_na (raw monthly, 3-mo smooth)
axB = fig.add_subplot(gs[1, 0])
b1_s = RES["B1_Z52_Archived_Besk020"]["leg1"]
b6_s = RES["B6_MEEUS_R3_Besk0_IRm090"]["leg1"]
t = np.array(b6_s["t"])
m_ho = (t >= 2000.0) & (t <= 2020.0)
def tri3(y): return np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")[:len(y)]
axB.axhline(0.0, color="#94a3b8", lw=0.8)
axB.plot(t[m_ho], tri3(np.array(b6_s["obs"]))[m_ho], color=C_OBS, lw=1.6, label="Observed baltic_3pt_na (Tri3)")
axB.plot(t[m_ho], tri3(np.array(b6_s["mod"]))[m_ho], color=C_MOD, lw=1.7,
         label=f"B6: MEEUS_R3 (besk=0, IR=−0.90) — raw HO {RES['B6_MEEUS_R3_Besk0_IRm090']['bal_HO']:+.3f}")
axB.plot(t[m_ho], tri3(np.array(b1_s["mod"]))[m_ho], color=C_Z52, lw=1.2, ls="--", alpha=0.80,
         label=f"B1: Z52 Archived (besk=0.20) — raw HO {RES['B1_Z52_Archived_Besk020']['bal_HO']:+.3f}")
axB.set_xlim(2000.0, 2020.0)
axB.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_ylabel("Baltic MSL Anomaly", fontsize=9.3, fontweight="bold", color="#1e293b")
axB.set_title("B. Strictly OOS 2000–2020 Holdout: B6 (MEEUS_R3) vs. B1 (Z52)", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
axB.grid(True)
axB.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C (Bottom-Right): Per-Leg 2000-2020 OOS Holdout across all 4 Baltic gauges
axC = fig.add_subplot(gs[1, 1])
legs = ["baltic_3pt_na.dat", "stockholm.dat", "helsinki.dat", "warnemunde.dat"]
short_legs = ["Baltic 3pt NA", "Stockholm", "Helsinki", "Warnemünde"]
xl = np.arange(len(legs))
w3 = 0.26
y_b6 = [RES["B6_MEEUS_R3_Besk0_IRm090"]["legs"][l]["HO_2000_2020"]   for l in legs]
y_b1 = [RES["B1_Z52_Archived_Besk020"]["legs"][l]["HO_2000_2020"]    for l in legs]
y_b4 = [RES["B4_MEEUS_MAIN_Besk0_IRm090"]["legs"][l]["HO_2000_2020"] for l in legs]

axC.bar(xl - w3, y_b6, w3, color=C_MOD, alpha=0.90, label="B6: MEEUS_R3 IR=−0.90 (mean +0.134)")
axC.bar(xl,      y_b1, w3, color=C_Z52, alpha=0.85, label="B1: Z52 Archived (mean +0.048)")
axC.bar(xl + w3, y_b4, w3, color=C_TEAL, alpha=0.85, label="B4: MEEUS_MAIN IR=−0.90 (mean +0.058)")
axC.axhline(0.0, color="#334155", lw=0.9)
axC.set_xticks(xl)
axC.set_xticklabels(short_legs, fontsize=8.8, fontweight="bold")
axC.set_ylim(-0.08, 0.26)
axC.set_ylabel("OOS 2000–2020 Pearson R", fontsize=9.3, fontweight="bold", color="#1e293b")
axC.set_title("C. Per-Gauge OOS Holdout Across All 4 Baltic MSL Legs", fontsize=10.4, fontweight="bold", loc="left", pad=7, color="#0f172a")
axC.grid(axis="y")
axC.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "bal4_meeus_reconcile.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
