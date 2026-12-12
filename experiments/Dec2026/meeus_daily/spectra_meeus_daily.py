#!/usr/bin/env python3
"""Power spectra of the daily tidal forcing BEFORE the annual impulse (series from plot_meeus_daily.py):
dLOD-calibrated POLY tidal sum (+ observed dLOD for reference), MEEUS_MAIN, MEEUS_R3 (month-spaced stencils, as the
monthly fits use them) and the pure-gravity zonal term.  All on the common daily span 1962-2019 (dlod_compare.csv).
Hann window, zero-padded FFT, amplitude normalized to each series' largest peak in the tidal band.
Figures: meeus_daily_spectra.png (tidal band + Mm and Mf clusters), meeus_daily_spectra_lowfreq.png (< 2.2 cpy,
1962-2019 for every series, same window as the tidal band).  Line amplitudes: meeus_daily_spectra.json.
    python3 spectra_meeus_daily.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
TXT, TXT2, GRID, LINE = "#191919", "#666666", "#e6e6e6", "#b0b0b0"
BLUE, GRAY = "#257de0", "#9a9a9a"

# ---- series (same construction as plot_meeus_daily.py)
rows = [l for l in open(HERE / "meeus_daily.csv") if l.strip() and l.strip()[0] in "0123456789 -" and "," in l]
M = np.array([[float(x) for x in l.split(",")] for l in rows])
t, main1d, r31d, dist, dec, main, r3 = M.T
for x in (main, r3):
    gap = x == 0
    x[gap] = np.interp(t[gap], t[~gap], x[~gap])
grav = (385000.0 / dist) ** 3 * (3 * np.sin(dec) ** 2 - 1)
P = np.loadtxt(HERE.parent / "nino34/dlod_compare.csv", delimiter=",")
tp, poly, dlod = P.T

# ---- tidal frequencies (cycles/day) from the lunar/solar periods
YR = 365.242189
DRAC, TROP, ANOM, SYN = 27.212220815, 27.321582252, 27.554549886, 29.530588853
NODE = 18.612958 * YR          # nodal regression period, days
PERI = 8.847 * YR              # apsidal (perigee) period, days
fN = 1 / NODE
s_, h_, p_ = 1 / TROP, 1 / YR, 1 / PERI   # Doodson mean-longitude rates (cycles/day)
LINES = {                      # name: (freq cpd, group); Doodson arguments in s, h, p, N
    "MSm\n(evection)": (s_ - 2 * h_ + p_, "band"),       # 31.81 d
    "Mm": (s_ - p_, "Mm"),                                 # 27.55 d (anomalistic)
    "Mm−N": (s_ - p_ - fN, "Mm"), "Mm+N": (s_ - p_ + fN, "Mm"),
    "trop.\nmonth": (s_, "Mm"), "drac.\nmonth": (1 / DRAC, "Mm"),
    "Msf": (2 * s_ - 2 * h_, "band"),                      # 14.77 d (synodic fortnight)
    "Mf": (2 * s_, "Mf"),                                   # 13.66 d
    "Mf−N": (2 * s_ - fN, "Mf"), "Mf+N": (2 * s_ + fN, "Mf"),
    "Mf+2N\n(drac. fortn.)": (2 / DRAC, "Mf"),            # 13.61 d
    "2Mm": (2 * (s_ - p_), "Mf"),                         # 13.78 d (Mm squared)
    "Mstm": (3 * s_ - 2 * h_ + p_, "band"),                # 9.56 d
    "Mtm": (3 * s_ - p_, "band"),                          # 9.13 d
    "Mqm": (4 * s_ - 2 * p_, "band"),                      # 6.86 d
}
for k in ("Mm", "Mf", "Msf", "MSm\n(evection)", "Mstm", "Mtm", "Mqm"):
    print(f"{k.split(chr(10))[0]:8s} {1 / LINES[k][0]:9.4f} d")


def spectrum(tt, y, pad=8):
    assert abs(tt[0] - tp[0]) < 1e-6 and abs(tt[-1] - tp[-1]) < 1e-6 and len(tt) == len(tp), "unequal spectral window"
    dt = np.median(np.diff(tt)) * YR                 # days
    y = (y - y.mean()) * np.hanning(len(y))
    n = 1 << int(np.ceil(np.log2(len(y) * pad)))
    A = np.abs(np.fft.rfft(y, n))
    f = np.fft.rfftfreq(n, dt)                      # cycles/day
    return f, A


def common(x):
    w = (t >= tp[0] - 1e-3) & (t <= tp[-1] + 1e-3)
    return np.interp(tp, t[w], x[w])


SER = [("dLOD-calibrated POLY tidal sum (nino34 model)", poly),
       ("MEEUS_MAIN forcing (month-spaced stencil)", common(main)),
       ("MEEUS_R3 forcing (month-spaced stencil)", common(r3)),
       ("Pure lunar zonal gravity  (a/r)³(3 sin²δ − 1)", common(grav))]
fd, Ad = spectrum(tp, dlod)
band = (fd > 0.025) & (fd < 0.16)
Ad = Ad / Ad[band].max()

specs, table = [], {}
for name, y in SER:
    f, A = spectrum(tp, y)
    A = A / A[band].max()
    specs.append((name, f, A))
    row = {}
    for k, (fl, _) in LINES.items():
        j = np.argmin(np.abs(f - fl))
        row[k.replace("\n", " ")] = float(A[max(j - 2, 0): j + 3].max())
    table[name] = row
table["observed dLOD"] = {k.replace("\n", " "): float(Ad[max(np.argmin(np.abs(fd - fl)) - 2, 0): np.argmin(np.abs(fd - fl)) + 3].max())
                          for k, (fl, _) in LINES.items()}
table["_periods_days"] = {k.replace("\n", " "): 1 / fl for k, (fl, _) in LINES.items()}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def mark(ax, names, top, fs=7, freqs=None):
    freqs = freqs or {k: LINES[k][0] for k in names}
    for i, k in enumerate(sorted(names, key=lambda k: freqs[k])):
        fl = freqs[k]
        ax.axvline(fl, color=LINE, lw=0.7, ls=":", zorder=0)
        if top:   # alternate two label heights so neighbouring lines never collide
            ax.text(fl, 1.02 + 0.13 * (i % 2), k.replace("\n", " ") if "\n" in k and len(k) < 12 else k,
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=fs, color=TXT)


BANDL = ["MSm\n(evection)", "Mm", "Msf", "Mf", "Mstm", "Mtm", "Mqm"]
MML = ["Mm−N", "Mm", "Mm+N", "trop.\nmonth", "drac.\nmonth"]
MFL = ["2Mm", "Mf−N", "Mf", "Mf+N", "Mf+2N\n(drac. fortn.)"]
fig, axs = plt.subplots(4, 3, figsize=(16, 12), gridspec_kw={"width_ratios": [2.4, 1, 1]})
for i, (name, f, A) in enumerate(specs):
    a, b, c = axs[i]
    for ax, lo, hi, lab in ((a, 0.025, 0.16, BANDL), (b, 0.0355, 0.0375, MML), (c, 0.0725, 0.0742, MFL)):
        m = (f >= lo) & (f <= hi)
        if i == 0:
            md = (fd >= lo) & (fd <= hi)
            ax.semilogy(fd[md], Ad[md], color=GRAY, lw=0.7, label="observed dLOD")
        ax.semilogy(f[m], A[m], color=BLUE, lw=0.9 if ax is a else 1.2, label="forcing")
        ax.set_xlim(lo, hi)
        ax.set_ylim(1e-3, 2)
        mark(ax, lab, top=(i == 0))
        style(ax)
        if ax is not a:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    a.set_title(name, loc="left", fontsize=10, color=TXT, pad=4 if i else 60)
    a.set_ylabel("amplitude (rel.)", fontsize=8, color=TXT2)
    if i == 0:
        a.legend(fontsize=8, frameon=False, loc="lower left")
axs[0, 1].set_title("monthly cluster", loc="left", fontsize=10, color=TXT, pad=60)
axs[0, 2].set_title("fortnightly cluster (N = 18.6-yr node)", loc="left", fontsize=10, color=TXT, pad=60)
for ax in axs[3]:
    ax.set_xlabel("frequency (cycles/day)", fontsize=9, color=TXT2)
fig.suptitle("Amplitude spectra of the daily tidal forcing before the annual impulse (1962–2019, Hann window)",
             x=0.01, ha="left", fontsize=12, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(HERE / "meeus_daily_spectra.png", dpi=140)

# ---- low-frequency spectra (cycles/year): nodal, apsidal and annual content of the daily forcing itself
LOW = {"18.6 yr\nnodal": YR / NODE, "9.3 yr": 2 * YR / NODE, "8.85 yr\napsidal": YR / PERI, "annual": 1.0,
       "semiannual": 2.0, "6.0 yr": YR / PERI + YR / NODE, "4.4 yr": 2 * YR / PERI}
fig, axs = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
lowtab = {}
for ax, (name, y) in zip(axs, [("dLOD-calibrated POLY tidal sum", (tp, poly)),
                               ("MEEUS_MAIN forcing", (tp, common(main))),
                               ("MEEUS_R3 forcing", (tp, common(r3))),
                               ("Pure lunar zonal gravity", (tp, common(grav)))]):   # same 1962-2019 window for all
    tt, yy = y
    f, A = spectrum(tt, yy, pad=16)
    fy = f * YR
    A = A / A[(fy > 0.03) & (fy < 2.2)].max()
    m = (fy > 0.02) & (fy < 2.2)
    ax.semilogy(fy[m], A[m], color=BLUE, lw=1.0)
    for k, fl in LOW.items():
        ax.axvline(fl, color=LINE, lw=0.7, ls=":", zorder=0)
        if ax is axs[0]:
            lv = sorted(LOW, key=LOW.get).index(k) % 3
            ax.text(fl, 1.02 + 0.13 * lv, k.replace("\n", " "), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=TXT)
    ax.set_title(name, loc="left", fontsize=10, color=TXT, pad=4 if ax is not axs[0] else 70)
    ax.set_ylabel("amplitude (rel.)", fontsize=8, color=TXT2)
    style(ax)
    lowtab[name] = {k.replace("\n", " "): float(A[np.argmin(np.abs(fy - fl)) - 3: np.argmin(np.abs(fy - fl)) + 4].max())
                    for k, fl in LOW.items()}
axs[-1].set_xlabel("frequency (cycles/year)", fontsize=9, color=TXT2)
fig.suptitle("Low-frequency content of the daily forcing itself (before the impulse), 1962–2019 for every series: "
             "amplitude relative to the largest peak below 2.2 cpy", x=0.01, ha="left", fontsize=12, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(HERE / "meeus_daily_spectra_lowfreq.png", dpi=140)

json.dump({"tidal_band_rel_amplitude": table, "low_freq_rel_amplitude": lowtab}, open(HERE / "meeus_daily_spectra.json", "w"), indent=1)
for nm, row in table.items():
    if nm.startswith("_"):
        continue
    print(nm[:40].ljust(40), " ".join(f"{k.split(' ')[0]}={v:.3f}" for k, v in row.items()))
for nm, row in lowtab.items():
    print(nm[:40].ljust(40), " ".join(f"{k.split(' ')[0]}={v:.3f}" for k, v in row.items()))
