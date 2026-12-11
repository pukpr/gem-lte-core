#!/usr/bin/env python3
"""Daily tidal forcing BEFORE the annual impulse: MEEUS_MAIN and MEEUS_R3 (the series the BM_N34 fits use, from
meeus_daily.csv), the pure-gravity zonal term (a/r)^3 (3 sin^2 dec - 1), and the dLOD-calibrated POLY Z52 tidal sum
of the Dec2026/nino34 model (dlod_compare.csv: col 2 tidal sum, col 3 observed dLOD; daily, 1962-2019).
Figures: meeus_daily_series.png (1962-2019 stacked, + 2-yr zoom), meeus_daily_raster.png (year x day-of-year,
1880-2026; the MEEUS impulse window marked).    python3 plot_meeus_daily.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = "#257de0"
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647", "#8c1d1e"])

rows = [l for l in open(HERE / "meeus_daily.csv") if l.strip() and l.strip()[0] in "0123456789 -" and "," in l]
M = np.array([[float(x) for x in l.split(",")] for l in rows])
t, main1d, r31d, dist, dec, main, r3 = M.T          # main/r3: month-spaced stencil (as the monthly fits); *1d: 1-day stencil
for x in (main, r3):                                   # days the 31 interleaved monthly grids missed (rounding): interpolate
    gap = x == 0
    x[gap] = np.interp(t[gap], t[~gap], x[~gap])
grav = (385000.0 / dist) ** 3 * (3 * np.sin(dec) ** 2 - 1)
P = np.loadtxt(HERE.parent / "nino34/dlod_compare.csv", delimiter=",")
tp, poly, dlod = P.T

z = lambda x: (x - x.mean()) / x.std()
p_main = json.loads((HERE.parent / "enso_meeus_r3/BM_N34_MEEUS_MAIN/lt.exe.p").read_text())
imp_frac = (p_main["delB"] + 0.5) % 1.0                    # |sin(pi (t - delB))|^pow peaks at t - delB = 1/2
pw = 296.017696513476
imp_hw = np.sqrt(2 * np.log(2) / (pw * np.pi ** 2))          # half width at half max, years

# ---- correlations on the common daily span
w = (t >= tp[0]) & (t <= tp[-1])
interp = lambda x: np.interp(tp, t[w], x[w])
stats = {nm: {"vs POLY tidal sum": float(np.corrcoef(interp(x), poly)[0, 1]),
              "vs observed dLOD": float(np.corrcoef(interp(x), dlod)[0, 1])}
         for nm, x in (("MEEUS_MAIN", main), ("MEEUS_R3", r3), ("MEEUS_MAIN 1-day stencil", main1d),
                           ("MEEUS_R3 1-day stencil", r31d), ("gravity (a/r)^3(3sin^2d-1)", grav))}
stats["POLY tidal sum"] = {"vs observed dLOD": float(np.corrcoef(poly, dlod)[0, 1])}
json.dump(stats, open(HERE / "meeus_daily_stats.json", "w"), indent=1)
for k, v in stats.items():
    print(k, {a: round(b, 3) for a, b in v.items()})

series = [("dLOD-calibrated POLY tidal sum (nino34 model)", tp, z(poly)),
          ("MEEUS_MAIN forcing (BM_N34_MEEUS_MAIN; stencil kept 1 month apart)", t, z(main)),
          ("MEEUS_R3 forcing (BM_N34_MEEUS_R3; stencil kept 1 month apart)", t, z(r3)),
          ("Pure lunar zonal gravity  (a/r)³(3 sin²δ − 1)", t, z(grav))]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


# ---- Figure 1: 1962-2019 daily, stacked, plus a 2-year zoom
fig, axs = plt.subplots(4, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [3.2, 1]}, sharey="row")
for i, (title, tt, y) in enumerate(series):
    m = (tt >= 1962) & (tt <= 2019.03)
    a, b = axs[i]
    a.plot(tt[m], y[m], color=BLUE, lw=0.25)
    a.set_xlim(1962, 2019.03)
    a.set_title(title, loc="left", fontsize=10, color=TXT)
    zm = (tt >= 2006) & (tt <= 2008)
    b.plot(tt[zm], y[zm], color=BLUE, lw=0.8)
    b.set_xlim(2006, 2008)
    if i > 0:
        for yr in (2006, 2007):
            c = yr + imp_frac
            a.axvspan(c - imp_hw, c + imp_hw, color="#f47230", alpha=0.0)
            b.axvspan(c - imp_hw, c + imp_hw, color="#f47230", alpha=0.25, lw=0)
    for ax in (a, b):
        style(ax)
    a.set_ylabel("z-score", fontsize=8, color=TXT2)
axs[0, 1].set_title("zoom 2006–2008", loc="left", fontsize=10, color=TXT)
axs[1, 1].text(2006 + imp_frac, axs[1, 1].get_ylim()[1], " MEEUS annual\n impulse window", fontsize=7, color=TXT2, va="top")
axs[3, 0].set_xlabel("year (daily samples)", fontsize=9, color=TXT2)
axs[3, 1].set_xlabel("year", fontsize=9, color=TXT2)
fig.suptitle("Daily tidal forcing before the annual impulse, 1962–2019 (each series standardized)", x=0.01, ha="left", fontsize=12, color=TXT)
fig.text(0.01, 0.005, "r with observed dLOD (daily, 1962–2019): " + ", ".join(
    f"{k.split(' (')[0]} {v['vs observed dLOD']:+.2f}" for k, v in stats.items() if "1-day" not in k), fontsize=8, color=TXT2)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig(HERE / "meeus_daily_series.png", dpi=140)

# ---- Figure 2: raster, rows = years, columns = day of year
def raster(tt, y, y0, y1):
    yrs = np.arange(int(np.ceil(tt[0])), int(np.floor(tt[-1])))
    yrs = yrs[(yrs >= y0) & (yrs < y1)]
    grid = np.full((len(yrs), 365), np.nan)
    for j, yr in enumerate(yrs):
        m = (tt >= yr) & (tt < yr + 1)
        v = y[m][:365]
        grid[j, :len(v)] = v
    return yrs, grid

fig, axs = plt.subplots(1, 4, figsize=(16, 10), sharey=False)
for ax, (title, tt, y) in zip(axs, series):
    y0, y1 = (1962, 2019) if tt is tp else (1880, 2026)
    yrs, g = raster(tt, y, y0, y1)
    im = ax.imshow(g, aspect="auto", cmap=DIV, vmin=-2.5, vmax=2.5, origin="lower",
                   extent=(0, 365, yrs[0], yrs[-1] + 1), interpolation="nearest")
    ax.set_title(title.replace("; stencil kept 1 month apart", "").replace(" (", "\n("), loc="left", fontsize=9, color=TXT)
    ax.set_xlabel("day of year", fontsize=8, color=TXT2)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.set_xticks([0, 91, 182, 273, 365])
    if tt is not tp:
        c = imp_frac * 365.25
        ax.axvline(c, color=TXT, lw=0.8, ls="--")
        ax.text(c + 4, yrs[-1] - 2, "impulse", fontsize=7, color=TXT, rotation=90, va="top")
    for s in ax.spines.values():
        s.set_visible(False)
axs[0].set_ylabel("year", fontsize=9, color=TXT2)
cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
cb.set_label("standardized forcing (z)", fontsize=8, color=TXT2)
cb.ax.tick_params(labelsize=7, colors=TXT2)
fig.suptitle("Daily forcing, one row per year: the 18.6-yr nodal symmetry, and the day the MEEUS annual impulse samples",
             x=0.01, ha="left", fontsize=12, color=TXT)
fig.savefig(HERE / "meeus_daily_raster.png", dpi=140, bbox_inches="tight")
