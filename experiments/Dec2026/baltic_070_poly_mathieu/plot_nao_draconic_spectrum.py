#!/usr/bin/env python3
"""Generate an honest, precisely annotated power spectrum of NAO vs. theoretical draconic QBO lines."""
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nao_spec")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/baltic_070_poly_mathieu")
a = np.loadtxt(DIR / "lte_results.1.csv", delimiter=",")
ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2023.5)
t = a[ok, 0]
# Flip to standard positive-NAO convention (Azores - Iceland); PSD is sign-invariant
obs = -(a[ok, 2] - np.mean(a[ok, 2]))
mod = -(a[ok, 1] - np.mean(a[ok, 1]))
obs -= np.polyval(np.polyfit(t, obs, 1), t)
mod -= np.polyval(np.polyfit(t, mod, 1), t)
res = obs - mod

n = len(obs)
fs = 12.0
win = np.hanning(n)
nfft = 16384
freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
norm_fac = 2.0 / (fs * np.sum(win**2))

P_obs = norm_fac * (np.abs(np.fft.rfft(obs * win, n=nfft)) ** 2)
P_mod = norm_fac * (np.abs(np.fft.rfft(mod * win, n=nfft)) ** 2)
P_res = norm_fac * (np.abs(np.fft.rfft(res * win, n=nfft)) ** 2)

r1 = float(np.corrcoef(obs[:-1], obs[1:])[0, 1])
var_obs = float(np.var(obs))
ar1_raw = (1.0 - r1**2) / (1.0 + r1**2 - 2.0 * r1 * np.cos(2.0 * np.pi * freqs / fs))
P_ar1 = ar1_raw * (var_obs / np.sum(ar1_raw * (freqs[1] - freqs[0])))
P_99 = 4.6052 * P_ar1


def pk_at(f0, hw=0.008):
    mk = (freqs >= f0 - hw) & (freqs <= f0 + hw)
    idx = np.where(mk)[0][np.argmax(P_obs[mk])]
    return float(freqs[idx]), float(P_obs[idx]), float(P_mod[idx]), float(P_obs[idx] / P_ar1[idx])


plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "figure.dpi": 160,
})

fig = plt.figure(figsize=(14.8, 8.8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.35, wspace=0.22)

# Panel A: Full Spectrum (0.04 to 1.70 /yr, log scale)
ax1 = fig.add_subplot(gs[0, :])
mk = (freqs >= 0.04) & (freqs <= 1.70)
ax1.semilogy(freqs[mk], P_obs[mk], color="#0b3c5d", lw=1.45, label="Observed NAO (nao.dat, 1880–2023, Hann PSD)")
ax1.semilogy(freqs[mk], P_mod[mk], color="#d62728", lw=1.20, ls="--", alpha=0.88, label="ATL4 LTE Model NAO (shared Atlantic manifold)")
ax1.semilogy(freqs[mk], P_ar1[mk], color="#555555", lw=1.05, ls=":", label=f"AR(1) Red-Noise Baseline ($r_1={r1:.3f}$)")
ax1.semilogy(freqs[mk], P_99[mk],  color="#888888", lw=0.95, ls="-.", label="99% AR(1) Single-Line Threshold")

# Theoretical draconic reference lines (vertical dashed)
for f_th, col in [(0.4220, "#c0392b"), (0.5780, "#d35400"), (1.4220, "#8e6b00")]:
    ax1.axvline(f_th, color=col, lw=1.1, ls="--", alpha=0.65)
ax1.axvline(0.8435, color="#666666", lw=0.9, ls=":", alpha=0.6)
ax1.axvline(1.0000, color="#27ae60", lw=0.9, ls=":", alpha=0.6)

# Annotate exact observed peaks cleanly
ann_peaks = [
    (0.3772, 0.14, 3.6e0,  "0.377 /yr (2.65 yr)\n29.8× AR1 (largest QBO-band peak)", "#1f4e79"),
    (0.4182, 0.44, 4.2e0,  "0.418 /yr (~$f_Q$ 0.422)\n5.0× AR1 | ATL4 peak on-line", "#c0392b"),
    (0.4482, 0.56, 1.35e0, "0.448 & 0.486 /yr\n18× AR1 (flanking QBO peaks)", "#1f4e79"),
    (0.5867, 0.68, 3.6e-1, "0.587 /yr (9.1× AR1)\n+0.009 /yr off $1-f_Q$ (0.578)", "#d35400"),
    (0.9500, 0.72, 1.2e-4, "Smoothing notch (~0.95 /yr)\nfrom 12-mo filter in nao.dat", "#555555"),
    (1.2378, 1.04, 1.4e-1, "1.238 /yr (6.3×)\n& 1.269 / 1.303 /yr", "#7d3c98"),
    (1.3938, 1.43, 1.6e-1, "1.394 /yr (12.4× AR1)\n−0.028 /yr off $1+f_Q$ (1.422;\nvalley at 1.422!)", "#8e6b00"),
]

for f0, tx, ty, txt, col in ann_peaks:
    if f0 == 0.9500:
        ax1.annotate(txt, xy=(0.945, 5e-5), xytext=(tx, ty), fontsize=7.8, color=col,
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92, lw=0.8),
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
    else:
        fp, po, pm, rat = pk_at(f0, hw=0.008)
        ax1.scatter([fp], [po], color=col, s=26, zorder=6)
        ax1.annotate(txt, xy=(fp, po), xytext=(tx, ty), fontsize=7.8, color=col, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.93, lw=0.85),
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.95, connectionstyle="arc3,rad=0.08"))

ax1.set_xlim(0.04, 1.70)
ax1.set_ylim(2e-5, 1.4e1)
ax1.set_xlabel("Frequency $f$ [cycles / yr]")
ax1.set_ylabel("Power Spectral Density [var / (cyc/yr)]")
ax1.set_title("A. Annotated Power Spectrum of NAO (1880–2023): Actual Peaks vs. Theoretical Draconic Triplet ($f_Q=0.422$, $1\\pm f_Q$)",
              fontweight="bold", pad=10)
ax1.grid(True, which="both", ls=":", alpha=0.35)
ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

# Panel B: Linear-scale zoom 0.33 - 0.64 /yr
ax2 = fig.add_subplot(gs[1, 0])
mk1 = (freqs >= 0.33) & (freqs <= 0.64)
ax2.plot(freqs[mk1], P_obs[mk1], color="#0b3c5d", lw=2.0, label="Observed NAO")
ax2.plot(freqs[mk1], P_mod[mk1], color="#d62728", lw=1.65, ls="--", label="ATL4 LTE Model")
ax2.fill_between(freqs[mk1], 0, P_res[mk1], color="#7f8c8d", alpha=0.25, label="Residual (Obs − Mod)")
ax2.plot(freqs[mk1], P_99[mk1], color="#444444", lw=1.0, ls="-.", label="99% AR(1)")

ax2.axvline(0.4220, color="#c0392b", lw=1.2, ls="--", alpha=0.8)
ax2.axvline(0.5780, color="#d35400", lw=1.2, ls="--", alpha=0.8)
ax2.text(0.424, 1.62, "Ref $f_Q=0.422$\n(Obs peak 0.418,\nATL4 aligns!)", color="#c0392b", fontsize=7.9, fontweight="bold")
ax2.text(0.558, 0.92, "Ref $1-f_Q=0.578$\n(Obs peak 0.587)", color="#d35400", fontsize=7.9, fontweight="bold", ha="center")
for fp_lbl, tx, ty in [(0.3772, 0.365, 1.82), (0.4482, 0.448, 0.84), (0.4856, 0.486, 0.74)]:
    ax2.text(tx, ty, f"{fp_lbl:.3f}", fontsize=7.8, color="#0b3c5d", fontweight="bold", ha="center")

ax2.set_xlim(0.33, 0.64)
ax2.set_ylim(0, 2.02)
ax2.set_xlabel("Frequency $f$ [cycles / yr]")
ax2.set_ylabel("Linear PSD [var / (cyc/yr)]")
ax2.set_title("B. Zoom: QBO Band (0.33–0.64 /yr) — Exact Peak Alignment Check", fontweight="bold")
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

# Panel C: Linear-scale zoom 1.18 - 1.52 /yr
ax3 = fig.add_subplot(gs[1, 1])
mk2 = (freqs >= 1.18) & (freqs <= 1.52)
ax3.plot(freqs[mk2], P_obs[mk2], color="#0b3c5d", lw=2.0, label="Observed NAO")
ax3.plot(freqs[mk2], P_mod[mk2], color="#d62728", lw=1.65, ls="--", label="ATL4 LTE Model")
ax3.fill_between(freqs[mk2], 0, P_res[mk2], color="#7f8c8d", alpha=0.25, label="Residual (Obs − Mod)")
ax3.plot(freqs[mk2], P_99[mk2], color="#444444", lw=1.0, ls="-.", label="99% AR(1)")

ax3.axvline(1.2380, color="#7d3c98", lw=1.1, ls=":", alpha=0.8)
ax3.axvline(1.4220, color="#8e6b00", lw=1.2, ls="--", alpha=0.8)
ax3.text(1.425, 0.068, "Ref $1+f_Q=1.422$\n(Obs is in a VALLEY;\nnearest peak 1.394)", color="#8e6b00", fontsize=7.8, fontweight="bold")
for fp_lbl, ty in [(1.2378, 0.041), (1.2693, 0.072), (1.3030, 0.082), (1.3938, 0.061)]:
    ax3.text(fp_lbl, ty, f"{fp_lbl:.3f}", fontsize=7.6, color="#0b3c5d", fontweight="bold", ha="center")

ax3.set_xlim(1.18, 1.52)
ax3.set_ylim(0, 0.105)
ax3.set_xlabel("Frequency $f$ [cycles / yr]")
ax3.set_ylabel("Linear PSD [var / (cyc/yr)]")
ax3.set_title("C. Zoom: Upper Band (1.18–1.52 /yr) — $1+f_Q$ vs. Observed Peaks", fontweight="bold")
ax3.grid(True, ls=":", alpha=0.45)
ax3.legend(loc="upper left", fontsize=7.4, framealpha=0.92, ncol=2)

out_png = DIR / "nao_draconic_spectrum.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
