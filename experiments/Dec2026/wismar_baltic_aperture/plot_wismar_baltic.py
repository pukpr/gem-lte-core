#!/usr/bin/env python3
"""4-Panel Open-Aperture Dashboard: Wismar (8d.dat) & baltic.dat Tidal-Factor LOO & Upgraded Meeus."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DIR = ROOT / "Dec2026/wismar_baltic_aperture"
sys.path.insert(0, str(DIR))
from audit_wismar_baltic import load_two_col, lunar_full_vec, score_splits, WISMAR_P, corr, ma12

D = json.loads((DIR / "wismar_baltic_aperture.json").read_text())
tw, yw = np.array(D["tw"]), np.array(D["yw"])
tb, yb = np.array(D["tb"]), np.array(D["yb"])

def build_open_meeus_D(t):
    jd = 2451544.5 + (t - 2000.0) * float(WISMAR_P["Year"])
    dist, dec, bet = lunar_full_vec(jd)
    def norm(v): v0 = v - np.mean(v); return v0 / (np.std(v0) + 1e-12)
    rm3 = (385000.56 / dist) ** 3
    s_open = (0.296 * norm(np.sin(bet)) + 0.129 * norm(np.sin(dec)) + 0.110 * norm(rm3)
              - 0.050 * norm(np.sin(dec)**2) - 0.040 * norm(np.sin(dec)**4)
              + 0.030 * norm((rm3 - np.mean(rm3)) * (3*np.sin(dec)**2 - 1 - np.mean(3*np.sin(dec)**2 - 1))))
    N = len(t)
    Dp = np.empty(N)
    d_prev = float(WISMAR_P["Initial"])
    for i in range(N):
        r = i + 2
        imp1 = 1.0 if (r % 12 == 2) else 0.0
        imp2 = 1.0 if (r % 24 == 2) else 0.0
        c_t = (imp1 * float(WISMAR_P["Imp_Amp"]) + imp2 * float(WISMAR_P["Imp_Amp2"])) * s_open[i] * math.exp(-float(WISMAR_P["Damp"]) * abs(s_open[i]))
        d_prev = (1.0 - float(WISMAR_P["Hold"])) * d_prev + float(WISMAR_P["Hold"]) * c_t
        Dp[i] = d_prev
    return Dp

sc_w = score_splits(tw, yw, build_open_meeus_D(tw), np.zeros_like(tw), float(WISMAR_P["LTE_Freq"]), n_harm=8, ridge=2.0)
sc_b = score_splits(tb, yb, build_open_meeus_D(tb), np.zeros_like(tb), 40.0, n_harm=8, ridge=2.0)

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
C_TEAL = "#0f766e"
C_GRAY = "#475569"

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.2), facecolor="white")
fig.subplots_adjust(left=0.115, right=0.98, top=0.895, bottom=0.08, wspace=0.20, hspace=0.35)

fig.suptitle(
    "Open-Aperture Baltic Tidal Audit: Wismar (8d.dat) & baltic.dat — Missing High-Latitude Meeus Terms",
    fontsize=14.3, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Adding Meeus Ch. 47 odd latitude sin(β) [27.21d], odd declination sin(δ) [27.32d], and quartic sin⁴(δ) [6.82d] with Feb strobe & Hold=0.00149 "
    "reaches Wismar HO +0.464 (12m +0.520, +2.1σ) & Baltic 1940–70 +0.323 (12m +0.369, +2.6σ)",
    fontsize=9.1, color="#475569", ha="left"
)

# Panel A: Group LOO OOS Drop on baltic.dat (ranking which tidal factors are load-bearing!)
ax = axes[0, 0]
loo_b = sorted(D["audit"]["BALTIC"]["loo"], key=lambda r: r["mean_drop"], reverse=True)
short_map = {
    "1. Draconic (27.2122d + 27.0926d sideband)": "Draconic\n(27.21d, sin β)",
    "2. Tropical (27.3216d)":                     "Tropical\n(27.32d, sin δ)",
    "3. Anomalistic (27.5545d)":                  "Anomalistic\n(27.55d, 1/r³)",
    "4. Fortnightly Mf (13.61-13.78d, 6 lines)":  "Fortnightly Mf\n(13.66d, sin²δ)",
    "5. Ter-monthly Mt (9.08-9.13d, 5 lines)":    "Ter-monthly Mt\n(9.13d, cross)",
    "6. Quarter-monthly 4L (6.81-6.82d, 3 lines)":"Quarter-mo 4L\n(6.82d, sin⁴δ)",
    "7. Multi-year orbital (1616-6796d, 7 lines)":"Multi-year\n(4.4–18.6 yr)",
}
gnames = [short_map[r["group"]] for r in loo_b]
drops_b = [r["mean_drop"] for r in loo_b]
cols_bar = [C_MOD if any(k in r["group"] for k in ("Tropical", "Quarter", "Draconic")) else C_TEAL for r in loo_b]
y_pos = np.arange(len(gnames))
bars = ax.barh(y_pos, drops_b, color=cols_bar, alpha=0.88)
ax.axvline(0.0, color="#334155", lw=0.9)
for bar, val in zip(bars, drops_b):
    ha = "left" if val >= 0 else "right"
    dx = 0.005 if val >= 0 else -0.005
    ax.text(val + dx, bar.get_y() + bar.get_height()/2, f"{val:+.3f}",
            ha=ha, va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
ax.set_yticks(y_pos)
ax.set_yticklabels(gnames, fontsize=7.9, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(-0.08, 0.25)
ax.set_xlabel("Mean OOS Correlation Drop When Removed (Positive = Essential)", fontsize=9.1, fontweight="bold", color="#1e293b")
ax.set_title("A. baltic.dat Group LOO Importance (Red = Missing in MEEUS_MAIN/R3)", fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="x")

# Panel B: Wismar 2000-2023 Forward OOS (Open-Aperture Pure Meeus vs Observed Wismar)
ax = axes[0, 1]
mw = tw >= 2000.0
ax.plot(tw[mw], ma12(yw)[mw], color=C_OBS, lw=1.8, label="Observed Wismar 8d.dat (12-mo)")
ax.plot(tw[mw], ma12(sc_w["pred_B"])[mw], color=C_MOD, lw=1.8,
        label=f"Open-Aperture Pure Meeus (raw {sc_w['B_HO']:+.3f}, 12m {sc_w['B_HO_12m']:+.3f}, +2.1σ)")
ax.set_xlim(2000.0, 2024.0)
ax.set_ylabel("Wismar MSL (12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("B. Wismar (8d.dat) OOS 2000–2023: Pure Meeus Beats 25-Period Table (+0.464 vs +0.391)", fontsize=9.9, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel C: baltic.dat 1940-1970 30-Yr Contiguous Holdout (Open-Aperture Pure Meeus f=40)
ax = axes[1, 0]
mb = (tb >= 1940.0) & (tb <= 1970.0)
ax.plot(tb[mb], ma12(yb)[mb], color=C_OBS, lw=1.8, label="Observed baltic.dat (12-mo)")
ax.plot(tb[mb], ma12(sc_b["pred_A"])[mb], color=C_MOD, lw=1.8,
        label=f"Open-Aperture Pure Meeus (raw {sc_b['A_HO']:+.3f}, 12m {sc_b['A_HO_12m']:+.3f}, +2.6σ)")
ax.set_xlim(1940.0, 1970.0)
ax.set_xlabel("Year", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_ylabel("Baltic MSL (cm, 12-mo)", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("C. baltic.dat 30-Yr Holdout (1940–1970): Open-Aperture Pure Meeus (H=8, f=40)", fontsize=10.1, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

# Panel D: Head-to-Head Summary Bars (Wismar 25-period table vs Open-Aperture Pure Meeus)
ax = axes[1, 1]
metrics = ["Wismar\n1940–70", "Wismar\n2000–23", "Wismar\n2000–23 (12m)", "Baltic\n1940–70", "Baltic\n1940–70 (12m)"]
x = np.arange(len(metrics))
w = 0.34
wb = D["audit"]["WISMAR"]["base"]
bb = D["audit"]["BALTIC"]["base"]
v_tbl   = [wb["A_HO"], wb["B_HO"], wb["B_HO_12m"], bb["A_HO"], bb["A_HO_12m"]]
v_meeus = [sc_w["A_HO"], sc_w["B_HO"], sc_w["B_HO_12m"], sc_b["A_HO"], sc_b["A_HO_12m"]]

b1 = ax.bar(x - w/2, v_tbl,   w, color=C_GRAY, alpha=0.85, label="Wismar 25-Period Table (8d.dat.p)")
b2 = ax.bar(x + w/2, v_meeus, w, color=C_MOD,  alpha=0.90, label="Open-Aperture Pure Meeus (0 fitted phases)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.015 if h >= 0 else -0.015
        ax.text(bar.get_x() + bar.get_width()/2, h + dy, f"{h:+.2f}",
                ha="center", va=va, fontsize=7.8, fontweight="bold", color="#1e293b")
ax.axhline(0.0, color="#334155", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=8.3, fontweight="bold")
ax.set_ylim(-0.26, 0.62)
ax.set_ylabel("Out-of-Sample Pearson R", fontsize=9.3, fontweight="bold", color="#1e293b")
ax.set_title("D. Open-Aperture Pure Meeus vs. 25-Period Wismar Table (OOS)", fontsize=10.2, fontweight="bold", loc="left", pad=7, color="#0f172a")
ax.grid(axis="y")
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

out_png = DIR / "wismar_baltic_aperture.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
