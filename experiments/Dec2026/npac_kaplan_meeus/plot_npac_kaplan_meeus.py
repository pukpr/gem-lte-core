#!/usr/bin/env python3
"""4-Panel North Pacific Kaplan SST Quad Dashboard: MEEUS_MAIN vs MEEUS_R3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/npac_kaplan_meeus")
D = json.loads((DIR / "npac_kaplan_meeus_results.json").read_text())
t = np.array(D["t"])
m = t >= 1950.0
tp = t[m]
quads = {r["quad"]: r for r in D["quads"]}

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

lats = [60, 40, 20]
lons = [130, 150, 170, 190, 210, 230, 250]
lon_lbls = ["130°E", "150°E", "170°E", "170°W", "150°W", "130°W", "110°W"]

def build_grid(key_tr, key_ho):
    G_tr = np.full((len(lats), len(lons)), np.nan)
    G_ho = np.full((len(lats), len(lons)), np.nan)
    for r in D["quads"]:
        i = lats.index(r["lat"])
        j = lons.index(r["lon360"])
        G_tr[i, j] = r[key_tr]
        G_ho[i, j] = r[key_ho]
    return G_tr, G_ho

fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.0), facecolor="white")
fig.subplots_adjust(left=0.055, right=0.975, top=0.895, bottom=0.075, wspace=0.18, hspace=0.33)

fig.suptitle(
    "North Pacific Kaplan SST Quads (17 Quads, 20°N–60°N): TIDES=MEEUS_MAIN vs. TIDES=MEEUS_R3",
    fontsize=14.4, fontweight="bold", x=0.055, ha="left", y=0.965, color="#0f172a"
)
fig.text(
    0.055, 0.930,
    "Zero-shot canonical ENSO manifold & NM=2 windings (TREND = FALSE, Train 1950–2000, OOS 2000–2022)  |  "
    "Skill concentrates along the Eastern Pacific coastal waveguide (W130–W110) and Central Pacific interior",
    fontsize=9.6, color="#475569", ha="left"
)

# Panels A & B: Spatial Heatmaps (colored by OOS HO, annotated with TR / HO)
for ax, title, k_tr, k_ho in [
    (axes[0, 0], "A. TIDES=MEEUS_MAIN (54 DOF) — OOS Holdout R (cells show TR / HO)", "main_F_TR", "main_F_HO"),
    (axes[0, 1], "B. TIDES=MEEUS_R3 (53 DOF) — OOS Holdout R (cells show TR / HO)",   "r3_F_TR",   "r3_F_HO"),
]:
    G_tr, G_ho = build_grid(k_tr, k_ho)
    im = ax.imshow(G_ho, cmap="RdBu_r", vmin=-0.45, vmax=0.55, aspect="auto")
    for i in range(len(lats)):
        for j in range(len(lons)):
            if np.isfinite(G_ho[i, j]):
                txt_col = "white" if abs(G_ho[i, j]) > 0.30 else "#0f172a"
                ax.text(j, i, f"TR {G_tr[i,j]:+.2f}\nHO {G_ho[i,j]:+.2f}",
                        ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=10, color="#94a3b8")
    ax.set_xticks(range(len(lons)))
    ax.set_xticklabels(lon_lbls, fontsize=8.6, fontweight="bold")
    ax.set_yticks(range(len(lats)))
    ax.set_yticklabels([f"{la}°N" for la in lats], fontsize=8.8, fontweight="bold")
    ax.set_title(title, fontsize=10.3, fontweight="bold", loc="left", pad=8, color="#0f172a")
    cb = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
    cb.set_label("OOS HO R", fontsize=8.5)

# Panels C & D: Top Eastern Pacific Quads (12-mo smoothed 2-TS MEEUS_MAIN vs Observed)
for ax, qname, label in [
    (axes[1, 0], "kN020_W110", "C. Top Subtropical East Quad: kN020_W110 (20°N, 110°W — Baja / East Pacific)"),
    (axes[1, 1], "kN040_W130", "D. Top Mid-Latitude East Quad: kN040_W130 (40°N, 130°W — Oregon/WA Coast)"),
]:
    r = quads[qname]
    y_obs = ma12(np.array(r["obs"]))[m]
    y_mod = ma12(np.array(r["pred_main_2TS"]))[m]
    ax.axvspan(2000.0, 2022.5, color="#fef3c7", alpha=0.55, zorder=0, label="OOS Holdout (2000–2022)")
    ax.axvline(2000.0, color="#d97706", ls="--", lw=1.0, zorder=1)
    ax.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
    ax.plot(tp, y_obs, color=C_OBS, lw=1.35, alpha=0.90, label=f"Observed {qname} (12-mo)")
    ax.plot(tp, y_mod, color=C_MOD, lw=1.50, alpha=0.92,
            label=f"MEEUS_MAIN 2-TS (12-mo TR {r['main_2TS_12m_TR']:+.3f} / HO {r['main_2TS_12m_HO']:+.3f})")
    ax.set_xlim(1950, 2022.5)
    ax.set_xlabel("Year", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax.set_ylabel("SST Anomaly (°C)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_title(
        f"{label}\nRaw monthly HO (TREND=F): MAIN {r['main_F_HO']:+.3f} (detr {r['main_F_HO_detr']:+.3f})  |  "
        f"R3 {r['r3_F_HO']:+.3f} (detr {r['r3_F_HO_detr']:+.3f})",
        fontsize=9.4, fontweight="bold", loc="left", pad=7, color="#0f172a"
    )
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cbd5e1")

out_png = DIR / "npac_kaplan_meeus.png"
fig.savefig(out_png, dpi=180)
print(f"Saved {out_png}")
