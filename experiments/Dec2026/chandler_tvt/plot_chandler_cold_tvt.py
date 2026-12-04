#!/usr/bin/env python3
"""Generate 4-panel summary figure for the 100% cold-seeded IERS EOP 14 C04
Polar Motion (`PM2`) & Deconvolved Liouville Excitation (`EXC2`) Rolling 10-Yr Sealed TVT Audit.
"""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cw_tvt")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/chandler_tvt")
data = json.loads((OUT / "chandler_cold_tvt.json").read_text())["summary"]

# Load monthly series for Panels A & B
m1 = np.loadtxt(OUT / "pm_m1.dat"); m2 = np.loadtxt(OUT / "pm_m2.dat")
p1 = np.loadtxt(OUT / "exc_p1.dat"); p2 = np.loadtxt(OUT / "exc_p2.dat")
t = m1[:, 0]; dt = 1.0 / 12.0
m = m1[:, 1] + 1j * m2[:, 1]
psi = p1[:, 1] + 1j * p2[:, 1]

plt.rcParams.update({"font.size": 8.8, "figure.dpi": 170})
fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
fig.suptitle(
    "IERS EOP 14 C04 Polar Motion (`PM2`) & Deconvolved Excitation (`EXC2`, 1962–2026) — 100% Cold-Seeded Draconic Rolling TVT Audit (`cw1 = 0`)",
    fontweight="bold", fontsize=11.2, y=0.985,
)

# Panel A: Prograde power spectrum of m(t) vs deconvolved psi(t)
ax = axes[0, 0]
freqs = np.fft.fftfreq(len(m), d=dt)
Pm = np.abs(np.fft.fft(m * np.hanning(len(m)))) ** 2
Pp = np.abs(np.fft.fft(psi * np.hanning(len(psi)))) ** 2
msk = (freqs >= 0.50) & (freqs <= 1.35)
ax.semilogy(freqs[msk], Pm[msk] / Pm[msk].max(), color="#2980b9", lw=1.8, label="Polar Motion $m(t)$")
ax.semilogy(freqs[msk], Pp[msk] / Pp[msk].max(), color="#e67e22", lw=1.8, label="Deconvolved Excitation $\\psi_{\\mathrm{obs}}(t)$")
ax.axvline(0.8440, color="#c0392b", ls="--", lw=1.1, label="Draconic alias $0.8440\\,/\\mathrm{yr}$ (432.8 d)")
ax.axvline(1.0000, color="#27ae60", ls=":",  lw=1.1, label="Annual comb $1.000\\,/\\mathrm{yr}$")
ax.set_xlabel("Prograde Frequency (cycles/yr)")
ax.set_ylabel("Normalized Power (log scale)")
ax.set_title("A. Prograde Spectrum: CW Triplet Survives Deconvolution", fontweight="bold")
ax.set_ylim(1e-4, 2.0)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="lower left", fontsize=7.5, framealpha=0.95)

# Panel B: Split-half (1962-1994 vs 1994-2026) complex phase drift |dPhi|
ax = axes[0, 1]
mid = len(t) // 2
lines = [(1.0000, "Annual\n1.000/yr"), (0.8440, "Draconic/CW\n0.8440/yr"), (0.1560, "Beat\n0.156/yr"), (0.7364, "Sidereal\n0.736/yr")]
dm_ph, dp_ph = [], []
for f0, _ in lines:
    e1 = np.exp(-1j * 2 * np.pi * f0 * t[:mid]); e2 = np.exp(-1j * 2 * np.pi * f0 * t[mid:])
    dm_ph.append(abs(np.degrees(np.angle(np.mean(m[mid:]*e2) * np.conj(np.mean(m[:mid]*e1))))))
    dp_ph.append(abs(np.degrees(np.angle(np.mean(psi[mid:]*e2) * np.conj(np.mean(psi[:mid]*e1))))))
xb = np.arange(len(lines)); wb = 0.34
ax.bar(xb - wb/2, dm_ph, wb, color="#2980b9", label="Polar Motion $m(t)$")
ax.bar(xb + wb/2, dp_ph, wb, color="#e67e22", label="Deconvolved Excitation $\\psi_{\\mathrm{obs}}(t)$")
for i in range(len(lines)):
    ax.text(xb[i] - wb/2, dm_ph[i] + 3, f"{dm_ph[i]:.1f}°", ha="center", fontsize=7.6, color="#1a5276", fontweight="bold")
    ax.text(xb[i] + wb/2, dp_ph[i] + 3, f"{dp_ph[i]:.1f}°", ha="center", fontsize=7.6, color="#a04000", fontweight="bold")
ax.axhline(90.0, color="#7f8c8d", ls="--", lw=0.9, label="Random phase expectation (90°)")
ax.set_xticks(xb); ax.set_xticklabels([l[1] for l in lines], fontweight="bold")
ax.set_ylabel("Split-Half Phase Drift $|\\Delta\\phi|$ (deg)")
ax.set_title("B. Split-Half Phase Lock (1962–1994 vs. 1994–2026)", fontweight="bold")
ax.set_ylim(0, 165)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)

# Panel C: PM2 Annual-Removed Sealed 10-Yr Test
ax = axes[1, 0]
decs = [r["window"] for r in data["PM2"]["DRAC_ONLY"]]
xd = np.arange(len(decs)); wd = 0.26
pm_hcw = data["PM2"]["baselines"]["cw_te_noann"]
pm_do  = [r["cands"]["M3_neut"]["te_noann"] for r in data["PM2"]["DRAC_ONLY"]]
pm_ds  = [r["cands"]["M3_neut"]["te_noann"] for r in data["PM2"]["DRAC_SAT"]]
ax.bar(xd - wd, pm_hcw, wd, color="#95a5a6", label=f"HARM_CW Baseline ({np.mean(pm_hcw):+.3f}, 6/6)")
ax.bar(xd,      pm_do,  wd, color="#2980b9", label=f"DRAC_ONLY M3_neut ({np.mean(pm_do):+.3f}, 6/6)")
ax.bar(xd + wd, pm_ds,  wd, color="#27ae60", label=f"DRAC_SAT M3_neut ({np.mean(pm_ds):+.3f}, 6/6)")
ax.axhline(0.0, color="#222222", lw=0.8)
ax.set_xticks(xd); ax.set_xticklabels(decs, fontsize=8.0)
ax.set_ylabel("Annual-Removed Sealed Test $r_{\\mathrm{NoAnn}}$")
ax.set_title("C. Polar Motion `PM2` — Cold Draconic (`cw1=0`) vs. Fixed `0.844/yr`", fontweight="bold")
ax.set_ylim(-0.10, 1.08)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

# Panel D: Deconvolved EXC2 Annual-Removed Sealed 10-Yr Test
ax = axes[1, 1]
ex_hcw = data["EXC2"]["baselines"]["cw_te_noann"]
ex_do  = [r["cands"]["M3_neut"]["te_noann"] for r in data["EXC2"]["DRAC_ONLY"]]
ex_ds  = [r["cands"]["M1_imp"]["te_noann"]  for r in data["EXC2"]["DRAC_SAT"]]
ax.bar(xd - wd, ex_hcw, wd, color="#95a5a6", label=f"HARM_CW Baseline ({np.mean(ex_hcw):+.3f}, 6/6)")
ax.bar(xd,      ex_do,  wd, color="#e67e22", label=f"DRAC_ONLY M3_neut ({np.mean(ex_do):+.3f}, 3/6)")
ax.bar(xd + wd, ex_ds,  wd, color="#27ae60", label=f"DRAC_SAT M1_imp ({np.mean(ex_ds):+.3f}, 5/6)")
ax.axhline(0.0, color="#222222", lw=0.8)
ax.set_xticks(xd); ax.set_xticklabels(decs, fontsize=8.0)
ax.set_ylabel("Annual-Removed Sealed Test $r_{\\mathrm{NoAnn}}$")
ax.set_title("D. Deconvolved Excitation `EXC2` — Satellites (`DRAC_SAT`) Recover 5/6", fontweight="bold")
ax.set_ylim(-0.25, 0.36)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

out_png = OUT / "chandler_cold_tvt_summary.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
