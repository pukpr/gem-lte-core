#!/usr/bin/env python3
"""Half-widths of the Mf and Mm lines, every series on the SAME 1962-2019 daily window (so the window alone
gives every line the same width), Hann window, 64x zero padding.  Width = full width at half maximum of the
amplitude spectrum, in units of 1/T (Hann: 2.0/T for an isolated, constant-amplitude line).  Includes the
MEEUS_MAIN decomposition A-D (decompose_meeus_main.py).   python3 linewidth.py rd3.csv  -> linewidth.json"""
import json, sys
from pathlib import Path
import numpy as np
import decompose_meeus_main as dm                              # builds variants A-D on the rd3 grid

HERE = Path(__file__).resolve().parent
YR = 365.242189
rows = [l for l in open(HERE / "meeus_daily.csv") if "," in l]
M = np.array([[float(x) for x in l.split(",")] for l in rows])
t = M[:, 0]
grav = (385000.0 / M[:, 3]) ** 3 * (3 * np.sin(M[:, 4]) ** 2 - 1)
tp, poly, dlod = np.loadtxt(HERE.parent / "nino34/dlod_compare.csv", delimiter=",").T
on_tp = lambda tt, x: np.interp(tp, tt, x)
S = {"observed dLOD": dlod, "POLY tidal sum": poly, "MEEUS_MAIN": on_tp(t, M[:, 5]), "MEEUS_R3": on_tp(t, M[:, 6]),
     "pure gravity": on_tp(t, grav)}
S.update({k.split("  ")[0] + " " + k.split("  ")[1][:40]: on_tp(dm.t, v) for k, v in dm.V.items()})
T_days = (tp[-1] - tp[0]) * 365.25
s_, p_ = 1 / 27.321582252, 1 / (8.847 * YR)


def fwhm(y, f0):
    y = (y - y.mean()) * np.hanning(len(y))
    n = 1 << int(np.ceil(np.log2(len(y) * 64)))
    A = np.abs(np.fft.rfft(y, n))
    f = np.fft.rfftfreq(n, 1.0)                                 # cycles per daily sample
    j = np.argmin(np.abs(f - f0)); w = int(3 * n / len(y))      # search +-3 Fourier bins for the peak
    j = j - w + np.argmax(A[j - w: j + w]); h = A[j] / 2
    lo = j
    while A[lo] > h: lo -= 1
    hi = j
    while A[hi] > h: hi += 1
    return (f[hi] - f[lo]) * T_days, f[j]


out = {"window": [float(tp[0]), float(tp[-1])], "n_samples": len(tp), "unit": "1/T (T = window length)"}
print(f"window {tp[0]:.3f}-{tp[-1]:.3f}, {len(tp)} daily samples; Hann isolated-line FWHM = 2.00/T")
for nm, y in S.items():
    r = {}
    for ln, f0 in (("Mf", 2 * s_), ("Mm", s_ - p_)):
        wdt, fp = fwhm(y, f0 * 365.25 / 365.25)
        r[ln] = round(wdt, 2)
    out[nm] = r
    print(f"{nm:55s} Mf {r['Mf']:5.2f}/T   Mm {r['Mm']:5.2f}/T")
json.dump(out, open(HERE / "linewidth.json", "w"), indent=1)

# ---- what looks like a "wide" line: count separate resolved peaks (local maxima > 1% of Mf) within
#      +-0.006 cpd (+-2.2 cpy) of Mf and of Mm, on the same window
def cluster(y, f0, span=0.006):
    y = (y - y.mean()) * np.hanning(len(y))
    n = 1 << int(np.ceil(np.log2(len(y) * 8)))
    A = np.abs(np.fft.rfft(y, n)); f = np.fft.rfftfreq(n, 1.0)
    A = A / A[np.argmin(np.abs(f - 2 * s_)) - 20: np.argmin(np.abs(f - 2 * s_)) + 20].max()
    m = np.abs(f - f0) < span
    a, ff = A[m], f[m]
    pk = (a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] > 0.01)
    return int(pk.sum())

print("\nseparate peaks > 1% of Mf within +-0.006 cpd:")
out["cluster_peaks_within_0.006cpd"] = {}
for nm, y in S.items():
    c = {"Mf": cluster(y, 2 * s_), "Mm": cluster(y, s_ - p_)}
    out["cluster_peaks_within_0.006cpd"][nm] = c
    print(f"{nm:55s} Mf {c['Mf']:4d}   Mm {c['Mm']:4d}")
json.dump(out, open(HERE / "linewidth.json", "w"), indent=1)

# ---- figure: linear-amplitude zoom around Mf, same window; each resolved line has the same 2/T width
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TXT, TXT2, GRID, BLUE, LINE = "#191919", "#666666", "#e6e6e6", "#257de0", "#b0b0b0"
fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
for ax, nm in zip(axs, ["POLY tidal sum", "A linear distance/declination stencil only", "MEEUS_MAIN", "MEEUS_R3"]):
    y = S[nm]; y = (y - y.mean()) * np.hanning(len(y))
    n = 1 << int(np.ceil(np.log2(len(y) * 16)))
    A = np.abs(np.fft.rfft(y, n)); f = np.fft.rfftfreq(n, 1.0)
    m = np.abs(f - 2 * s_) < 0.006
    A = A / A[m].max()
    ax.plot((f[m] - 2 * s_) * 365.25, A[m], color=BLUE, lw=0.9)
    ax.axvline(0, color=LINE, lw=0.7, ls=":")
    ax.set_title(("MEEUS_MAIN, " + nm[2:] if nm.startswith("A ") else nm) + f"  —  {out['cluster_peaks_within_0.006cpd'][nm]['Mf']} resolved lines > 1 %",
                 loc="left", fontsize=10, color=TXT)
    ax.set_ylabel("amplitude (rel.)", fontsize=8, color=TXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TXT2, labelsize=8); ax.grid(axis="y", color=GRID, lw=0.6)
axs[-1].set_xlabel("frequency offset from Mf (cycles/year)", fontsize=9, color=TXT2)
fig.suptitle(f"Around Mf, linear scale, same {tp[0]:.0f}–{tp[-1]:.0f} window: every line is 2/T wide "
             f"(2/T = {2 / (T_days / 365.25):.3f} cpy); MEEUS only has more of them", x=0.01, ha="left", fontsize=12, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(HERE / "meeus_linewidth.png", dpi=140)
