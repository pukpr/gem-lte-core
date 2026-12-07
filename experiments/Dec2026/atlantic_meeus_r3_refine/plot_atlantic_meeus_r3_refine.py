#!/usr/bin/env python3
"""Plot 4-leg Atlantic MEEUS_R3 weak beta-plane Bessel fits + Stockholm MSL power spectrum."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.loads(open(os.path.join(BASE, "atlantic_meeus_r3_refine_results.json")).read())
OUT_PNG = os.path.join(BASE, "atlantic_meeus_r3_refine_summary.png")

TRI9_W = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=float) / 12.0
def tri9(x):
    return np.convolve(np.pad(x, 4, mode="edge"), TRI9_W, mode="valid")

dir_hi  = os.path.join(BASE, "ATL4_Scaled_Besk002_TRI9_HO2000")
dir_reg = os.path.join(BASE, "ATL4_Besk004_TRI9_HO2000")
dir_sto = os.path.join(BASE, "ATL4_Scaled_Besk002_TRI9_Full")

legs = [("AMO", "AMO"), ("TNA", "TNA"), ("NAO", "NAO"), ("STOCKHOLM", "Stockholm MSL")]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "font.size": 9.3,
})

fig = plt.figure(figsize=(14, 12.0))
gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1.15], hspace=0.36)

for idx, (key, label) in enumerate(legs):
    ax = fig.add_subplot(gs[idx])
    a_hi  = np.loadtxt(os.path.join(dir_hi,  f"lte_results.{idx+1}.csv"), delimiter=",")
    a_reg = np.loadtxt(os.path.join(dir_reg, f"lte_results.{idx+1}.csv"), delimiter=",")
    t = a_hi[:, 0]
    obs9 = tri9(a_hi[:, 2])
    m_hi9 = tri9(a_hi[:, 1])
    m_reg9 = tri9(a_reg[:, 1])

    st_hi  = RES["ATL4_Scaled_Besk002_TRI9_HO2000"]["per_leg"][key]
    st_reg = RES["ATL4_Besk004_TRI9_HO2000"]["per_leg"][key]

    ax.axvspan(2000.0, 2022.6, color="#fef3c7", alpha=0.55, zorder=0, label="Holdout (2000–2022.5)")
    ax.axvline(2000.0, color="#b45309", lw=0.9, ls="--", zorder=1)
    ax.plot(t, obs9, color="#2c3e50", lw=0.95, alpha=0.80, label="Observed (9-mo)")
    ax.plot(t, m_hi9, color="#d95319", lw=1.15, alpha=0.92,
            label=f"Scaled MEEUS_R3 (besk=0.02): TR={st_hi['TR_9mo']:+.2f}, HO={st_hi['HO_9mo']:+.2f}")
    ax.plot(t, m_reg9, color="#2b6cb0", lw=1.0, ls="--", alpha=0.88,
            label=f"Regularized MEEUS_R3 (besk=0.04): TR={st_reg['TR_9mo']:+.2f}, HO={st_reg['HO_9mo']:+.2f}")
    ax.axhline(0, color="#888888", lw=0.5, ls=":")
    ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
    ax.set_ylabel(key)
    ax.set_xlim(1880, 2022.6)
    ax.set_title(f"{chr(65+idx)}. {label} (9-mo) — Weak Beta-Plane Bessel (besk = 0.02–0.04) Atlantic MEEUS_R3",
                 loc="left", fontweight="bold", fontsize=10.2)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, ncol=4 if idx == 0 else 3)

# Panel E: Stockholm MSL Power Spectrum Alignment
ax = fig.add_subplot(gs[4])
sto = np.loadtxt(os.path.join(dir_sto, "lte_results.4.csv"), delimiter=",")
t_s, mod_s, obs_s = sto[:, 0], sto[:, 1], sto[:, 2]
obs_z = (obs_s - np.mean(obs_s)) / np.std(obs_s)
mod_z = (mod_s - np.mean(mod_s)) / np.std(mod_s)
freqs = np.fft.rfftfreq(len(t_s), d=1.0 / 12.0)
p_obs = np.abs(np.fft.rfft(obs_z)) ** 2
p_mod = np.abs(np.fft.rfft(mod_z)) ** 2
p_obs /= np.mean(p_obs[1:])
p_mod /= np.mean(p_mod[1:])

band = (freqs >= 0.02) & (freqs <= 1.15)
ax.semilogy(freqs[band], p_obs[band], color="#2c3e50", lw=0.9, alpha=0.82, label="Observed Stockholm MSL PSD (normalized)")
ax.semilogy(freqs[band], p_mod[band], color="#d95319", lw=1.05, alpha=0.90, label="Atlantic MEEUS_R3 Model PSD (besk=0.02)")

markers = [
    (0.0538, "18.6y\nNodal"),
    (0.1130, "8.85y\nPerig"),
    (0.1568, "6.37y\nCW-Ann"),
    (0.2600, "3.85y\nMf/Mm"),
    (0.5000, "2.0y\nQBO/Bien"),
    (0.8432, "1.186y\nCW Pole"),
    (1.0000, "1.0y\nAnnual"),
]
for f0, lbl in markers:
    ax.axvline(f0, color="#2b6cb0", lw=0.8, ls=":", alpha=0.75)
    ax.text(f0, 95, lbl, ha="center", va="top", fontsize=7.5, color="#1e40af", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75))

ax.set_xlim(0.02, 1.15)
ax.set_ylim(0.05, 180)
ax.grid(True, linestyle=":", color="#cccccc", alpha=0.8)
ax.set_xlabel("Frequency (cycles / year)")
ax.set_ylabel("Normalized PSD (SNR)")
cc_psd = RES["stockholm_spectrum_audit"]["band_log_psd_cc"]
ax.set_title(f"E. Stockholm MSL Power Spectrum Alignment (0.02–1.15 cpy; Band log-PSD r = {cc_psd:+.3f}) — Tidal & Pole-Tide Line Match",
             loc="left", fontweight="bold", fontsize=10.2)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, ncol=2)

fig.suptitle("Atlantic 4-Leg MEEUS_R3 Refinement with Weak Beta-Plane Bessel (besk = 0.02–0.04) & Stockholm Spectral Alignment",
             fontsize=12.0, fontweight="bold", y=0.993)
fig.tight_layout(rect=[0, 0, 1, 0.978])
fig.savefig(OUT_PNG, dpi=160, facecolor="white")
print(f"Saved {OUT_PNG}")
