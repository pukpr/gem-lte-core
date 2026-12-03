#!/usr/bin/env python3
"""Generate 4-panel diagnostic figure for the Baltic high-winding generalization
and phase-interference study on `baltic_3pt_na.dat` (BAL4, 14 decades 1880-2020).
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_baltic_phase")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/baltic_phase_interference")
PREV = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/det_bridge_multi/baltic_nleg_rolling10_tvt")

data = json.loads((CUR / "baltic_phase_study.json").read_text())
prev_bal4 = json.loads((PREV / "baltic_nleg_rolling10_tvt.json").read_text())["BAL4"]

plt.rcParams.update({"font.size": 9.0, "figure.dpi": 170})
fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.4), gridspec_kw={"hspace": 0.34, "wspace": 0.24})
fig.suptitle(
    "Baltic MSL (`baltic_3pt_na`, BAL4 4-Leg) — High-Winding Generalization & Phase-Interference Audit (14 Decades, 1880–2020)",
    fontweight="bold", fontsize=11.5, y=0.985,
)

# --- Panel A: Negative ltep3 Sheet Scan vs max|k| ---
ax = axes[0, 0]
l3s = [-0.02, -0.06, -0.10, -0.14, -0.18, -0.20, -0.22]
mks, trs, te10s, ex20s, fexs = [], [], [], [], []
for l3 in l3s:
    sub = [r for r in data["exp_a_neg"] if r["ltep3"] == l3]
    mks.append(np.mean([r["max_k"] for r in sub]))
    trs.append(np.mean([r["tr"] for r in sub]))
    te10s.append(np.mean([r["te10"] for r in sub]))
    ex20s.append(np.mean([r["ex20"] for r in sub]))
    fexs.append(np.mean([r["fast_ex20"] for r in sub]))

ax.plot(mks, te10s, "o-", color="#2980b9", lw=2.0, label="Sealed 10-Yr Test (TE10)")
ax.plot(mks, ex20s, "s-", color="#27ae60", lw=2.0, label="Symmetric 20-Yr Excluded (EX20)")
ax.plot(mks, fexs,  "^--", color="#e67e22", lw=1.6, label="Fast Band (>0.91/yr) EX20")
ax.axhline(0.2205, color="#2980b9", ls=":", lw=1.1, alpha=0.7, label="MODEST TE10 (+0.221)")
ax.axhline(0.1708, color="#27ae60", ls=":", lw=1.1, alpha=0.7, label="MODEST EX20 (+0.171)")
for mk, l3, yv in zip(mks, l3s, te10s):
    ax.annotate(f"{l3:.2f}", (mk, yv), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=7.6, color="#1a5276")
ax.set_xlabel("Mean Max Effective Wavenumber $\\max |k|$ (labeled by $\\mathrm{ltep}_3$)")
ax.set_ylabel("Mean Out-of-Sample Correlation $r$")
ax.set_title("A. Fixed $\\mathrm{ltep}_3$ Sheet Profile (Zero Selection, Stage 1)", fontweight="bold")
ax.set_ylim(0.0, 0.30)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

# --- Panel B: MAXH Winding Ceiling Sweep at ltep3 = -0.20 ---
ax = axes[0, 1]
mhs = [10, 16, 24, 32, 45]
bmks, bte, bex, bfx = [], [], [], []
for mh in mhs:
    sub = [r for r in data["exp_b_maxh"] if r["maxh"] == mh]
    bmks.append(np.mean([r["max_k"] for r in sub]))
    bte.append(np.mean([r["te10"] for r in sub]))
    bex.append(np.mean([r["ex20"] for r in sub]))
    bfx.append(np.mean([r["fast_ex20"] for r in sub]))

ax.plot(bmks, bte, "o-", color="#2980b9", lw=2.1, label="TE10 (H24: +0.259, 14/14 >0)")
ax.plot(bmks, bex, "s-", color="#27ae60", lw=2.1, label="EX20 (H24: +0.183, 13/14 >0)")
ax.plot(bmks, bfx, "^--", color="#e67e22", lw=1.7, label="Fast (>0.91/yr) EX20 (H24: +0.069)")
ax.axvline(bmks[2], color="#c0392b", ls="--", lw=1.1, alpha=0.8)
ax.scatter([bmks[2]], [bte[2]], color="#c0392b", s=110, marker="*", zorder=9)
for mk, mh, yv in zip(bmks, mhs, bte):
    ax.annotate(f"H{mh}", (mk, yv), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=7.8, fontweight="bold" if mh == 24 else "normal")
ax.axhline(0.2205, color="#2980b9", ls=":", lw=1.0, alpha=0.65)
ax.axhline(0.1708, color="#27ae60", ls=":", lw=1.0, alpha=0.65)
ax.set_xlabel("Mean Max Effective Wavenumber $\\max |k|$ at $\\mathrm{ltep}_3 = -0.20$")
ax.set_ylabel("Mean Out-of-Sample Correlation $r$")
ax.set_title("B. Winding-Ceiling Sweep (`MAXH`) — Phase-Coherent Sweet Spot at H24", fontweight="bold")
ax.set_ylim(0.0, 0.30)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

# --- Panel C: Stage-2 Polish Ablation + Phase-Cancel Ensembles ---
ax = axes[1, 0]
bars = [
    ("Old ValSel\nPolish", 0.0288, 0.1124, -0.0191),
    ("MODEST\n(W5/NM2)", 0.2205, 0.1708, 0.0416),
    ("Fix -0.20\nbase_pol", 0.2025, 0.1530, 0.0666),
    ("Fix -0.20\nno_annf", 0.2109, 0.1625, 0.0948),
    ("Fix -0.20\ndamp_lam", 0.2016, 0.1413, 0.1083),
    ("Fix -0.20\nH24 S1", 0.2587, 0.1833, 0.0692),
    ("3-Model\nEns", 0.2593, 0.2049, 0.0858),
    ("Full Multi-\nSheet Ens", 0.2857, 0.2163, 0.0739),
]
xs = np.arange(len(bars)); w = 0.26
ax.bar(xs - w, [b[1] for b in bars], w, color="#2980b9", label="TE10 (10-Yr Sealed)")
ax.bar(xs,     [b[2] for b in bars], w, color="#27ae60", label="EX20 (20-Yr Symmetric)")
ax.bar(xs + w, [b[3] for b in bars], w, color="#e67e22", label="Fast (>0.91/yr) EX20")
ax.axhline(0.0, color="#222222", lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bars], fontsize=7.6)
ax.set_ylabel("Mean Correlation $r$ (14 Decades)")
ax.set_title("C. Polish Ablations & Phase-Interference Cancellation Ensembles", fontweight="bold")
ax.set_ylim(-0.04, 0.33)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)

# --- Panel D: Per-Decade TE10 Comparison Across All 14 Decades ---
ax = axes[1, 1]
decs = [r["decade"] for r in prev_bal4]
xd = np.arange(len(decs)); wd = 0.21
old_pol = [r["pol_test"] for r in prev_bal4]
mod_te  = [r["modest_test"] for r in prev_bal4]
h24_te  = [r["te10"] for r in sorted([x for x in data["exp_b_maxh"] if x["maxh"] == 24], key=lambda z: z["te_s"])]
ens_te  = [r["te10"] for r in data["ensembles"]["MODEST + 7 neg + H24 + no_annf"]]

ax.bar(xd - 1.5*wd, old_pol, wd, color="#95a5a6", alpha=0.8, label=f"Old ValSel Polish (+0.029, 7/14)")
ax.bar(xd - 0.5*wd, mod_te,  wd, color="#3498db", alpha=0.85, label=f"MODEST (+0.221, 12/14)")
ax.bar(xd + 0.5*wd, h24_te,  wd, color="#e67e22", alpha=0.9, label=f"Fixed -0.20 H24 (+0.259, 14/14)")
ax.bar(xd + 1.5*wd, ens_te,  wd, color="#27ae60", alpha=0.95, label=f"Multi-Sheet Ens (+0.286, 14/14)")
ax.axhline(0.0, color="#222222", lw=0.8)
ax.set_xticks(xd); ax.set_xticklabels(decs, rotation=32, ha="right", fontsize=7.5)
ax.set_ylabel("Sealed 10-Yr Test $r$ (`baltic_3pt_na`)")
ax.set_title("D. Per-Decade Sealed 10-Yr Test Skill Across 1880–2020", fontweight="bold")
ax.set_ylim(-0.42, 0.72)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.95)

out_png = CUR / "baltic_phase_interference_study.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
