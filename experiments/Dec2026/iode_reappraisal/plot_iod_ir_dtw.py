#!/usr/bin/env python3
"""Plot 4-panel IODE & IODW IR + ±3-mo DTW + NINOx Family Comparison."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/iode_reappraisal")
D = json.loads((BASE / "iod_ir_dtw_results.json").read_text())
V_IODE = json.loads((BASE / "iode_lead_verify.json").read_text())
OUT_PNG = BASE / "iod_family_ir_dtw.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.3,
})

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.22})

# Panel A: LTE_LEAD curves for Detrended IODW vs IODE (Zero-Shot MEEUS_R3, besk=0)
ax = axes[0, 0]
leads = [-6, -5, -4, -3, -2, -1, 0, 1]
w_tr = [D["iodw_leads"][str(l)]["TR_detr"] for l in leads]
w_ho = [D["iodw_leads"][str(l)]["HO_detr"] for l in leads]
e_tr = [V_IODE["lead_scan"][str(l)]["TR_detr"] for l in leads]
e_ho = [V_IODE["lead_scan"][str(l)]["HO_detr"] for l in leads]

ax.plot(leads, w_tr, "-o",  color="#2b6cb0", lw=1.6, ms=4.5, label="IODW TR Detr (1880–2000)")
ax.plot(leads, w_ho, "--^", color="#2b6cb0", lw=1.6, ms=5.0, alpha=0.85, label="IODW HO Detr (2000–2022)")
ax.plot(leads, e_tr, "-s",  color="#d95319", lw=1.5, ms=4.5, label="IODE TR Detr (1880–2000)")
ax.plot(leads, e_ho, "--d", color="#d95319", lw=1.5, ms=4.8, alpha=0.85, label="IODE HO Detr (2000–2022)")
ax.axvspan(-3.3, -1.7, color="#fef3c7", alpha=0.5, label="2–3 mo Capacitor Lag Peak")
ax.axvline(0, color="#888888", lw=0.8, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("LTE_LEAD (months; negative = IOD lags SOI manifold)")
ax.set_ylabel("Detrended Correlation (R)")
ax.set_ylim(0.08, 0.54)
ax.set_title("A. Zero-Shot MEEUS_R3 Lag Alignment: IODW & IODE", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

# Panel B: Delayed-Oscillator IR Sweep on Detrended IODE (Lead -3) & IODW (Lead -3)
ax = axes[0, 1]
irs_e = [-0.50, -0.35, -0.20, 0.00, 0.20, 0.35]
keys_e = ["IODE_Lm3_IR_m0.50", "IODE_Lm3_IR_m0.35", "IODE_Lm3_IR_m0.20",
          "IODE_Lm3_IR_0.00", "IODE_Lm3_IR_p0.20", "IODE_Lm3_IR_p0.35"]
e_ho_ir  = [D["ir_dtw_cases"][k]["HO_detr"] for k in keys_e]
e_hp3_ir = [D["ir_dtw_cases"][k]["HO_hp3"]  for k in keys_e]
e_dtw_ir = [D["ir_dtw_cases"][k]["HO_dtw3"] for k in keys_e]

irs_w = [-0.35, 0.00, 0.35]
keys_w = ["IODW_Lopt_IR_m0.35", "IODW_Lopt_IR_0.00", "IODW_Lopt_IR_p0.35"]
w_ho_ir  = [D["ir_dtw_cases"][k]["HO_detr"] for k in keys_w]
w_dtw_ir = [D["ir_dtw_cases"][k]["HO_dtw3"] for k in keys_w]

ax.plot(irs_e, e_ho_ir,  "-o",  color="#d95319", lw=1.6, ms=5.0, label="IODE HO Detr (Lead −3)")
ax.plot(irs_e, e_hp3_ir, ":s",  color="#d95319", lw=1.4, ms=4.5, label="IODE HO HP<3yr")
ax.plot(irs_e, e_dtw_ir, "--^", color="#b91c1c", lw=1.5, ms=5.0, label="IODE HO DTW±3mo")
ax.plot(irs_w, w_ho_ir,  "-o",  color="#2b6cb0", lw=1.6, ms=5.0, label="IODW HO Detr (Lead −3)")
ax.plot(irs_w, w_dtw_ir, "--^", color="#1e40af", lw=1.5, ms=5.0, label="IODW HO DTW±3mo")
ax.axvline(0, color="#666666", lw=0.8, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("Delayed-Oscillator Feedback IR (12-mo lag)")
ax.set_ylabel("Holdout 2000–2022 Correlation (R)")
ax.set_ylim(0.08, 0.78)
ax.set_title("B. Negative IR (Biennial Bounce-Back) Lifts Both IODE & IODW", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

# Panel C: NINOx Family Holdout 2000-2022 Comparison (Detr, 9-mo, DTW3, HP3 DTW3)
ax = axes[1, 0]
metrics = ["HO Detr", "HO 9-mo", "HO DTW±3m", "HO HP3 DTW±3m"]
c_n34  = D["ir_dtw_cases"]["REF_NINO34_L0_TRI9"]
c_iodw = D["ir_dtw_cases"]["IODW_Lopt_TRI9"]
c_iodw_ir = D["ir_dtw_cases"]["IODW_Lopt_IR_m0.35"]
c_iode = D["ir_dtw_cases"]["IODE_Lm3_IR_m0.35"]

vals_n34  = [c_n34["HO_detr"],  c_n34["HO_s9"],  c_n34["HO_dtw3"],  c_n34["HO_hp3_dtw3"]]
vals_iodw = [c_iodw["HO_detr"], c_iodw["HO_s9"], c_iodw["HO_dtw3"], c_iodw["HO_hp3_dtw3"]]
vals_iode = [c_iode["HO_detr"], c_iode["HO_s9"], c_iode["HO_dtw3"], c_iode["HO_hp3_dtw3"]]

x = np.arange(len(metrics))
w = 0.25
b1 = ax.bar(x - w, vals_n34,  w, color="#2c3e50", label="NINO3.4 (Lead 0, TRI9)")
b2 = ax.bar(x,     vals_iodw, w, color="#2b6cb0", label="IODW Detr (Lead −3, TRI9)")
b3 = ax.bar(x + w, vals_iode, w, color="#d95319", label="IODE Detr (Lead −3, IR=−0.35)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4)
ax.grid(True, axis="y", linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=8.8)
ax.set_ylim(0, 0.88)
ax.set_ylabel("Holdout 2000–2022 Correlation (R)")
ax.set_title("C. Zero-Shot MEEUS_R3 Places IODW & IODE Inside NINOx Family", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

# Panel D: Detrended IODW Holdout 2000-2022 Time Series (Obs vs Zero-Shot MEEUS_R3 TRI9 Lead -3)
ax = axes[1, 1]
aw = np.loadtxt(BASE / "IODW_Lopt_TRI9/lte_results.csv", delimiter=",")
t = aw[:, 0]; mod = aw[:, 1]; obs = aw[:, 2]
mt = (t >= 1880.0) & (t < 2000.0)
mh = (t >= 2000.0) & (t <= 2022.0)
sc = np.std(obs[mt]) / (np.std(mod[mt]) + 1e-12)
ax.plot(t[mh], obs[mh], color="#2c3e50", lw=1.45, label="Observed IODW (linear-detrended)")
ax.plot(t[mh], mod[mh]*sc, color="#2b6cb0", lw=1.35,
        label=f"Zero-Shot MEEUS_R3 Lead −3 (HO={c_iodw['HO_detr']:+.3f}, 9m={c_iodw['HO_s9']:+.3f}, DTW3={c_iodw['HO_dtw3']:+.3f})")
ax.axhline(0, color="#666666", lw=0.6, ls=":")
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlim(2000, 2022)
ax.set_xlabel("Year")
ax.set_ylabel("Detrended IODW (°C)")
ax.set_title("D. Detrended IODW Holdout 2000–2022 (61% Secular Trend Removed)", loc="left", fontweight="bold", fontsize=9.8)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

fig.suptitle("IODE & IODW Reappraisal: Secular Trend Removal, Negative IR Bounce-Back & ±3-mo DTW Alignment",
             fontsize=11.6, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.962])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
