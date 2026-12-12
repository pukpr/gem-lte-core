#!/usr/bin/env python3
"""Where do the line clusters in the daily MEEUS_MAIN spectrum come from?  Rebuild MEEUS_MAIN (default constants,
GEM.Zonal.Meeus_Main_Series) from the raw ephemeris at t and t -/+ 1/12 yr (meeus_rd3 output) and switch its parts
on one at a time:
  A  linear stencil only            E6*M + E7*N, with M, N the distance / declination stencils
  B  A + explicit cosine terms      the long-period (18.6, 8.85, 6.0, 9.3, 16.9 yr) and 13.2 / 13.3 cpy cosines
  C  full polynomial, no cosines    adds M^2..M^4, M*N, N^2 products
  D  full MEEUS_MAIN                (checked against meeus_daily.csv)
Figure: meeus_main_decomposition.png.      ./meeus_rd3 1880 2026 > rd3.csv ; python3 decompose_meeus_main.py rd3.csv"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TXT, TXT2, GRID, LINE, BLUE = "#191919", "#666666", "#e6e6e6", "#b0b0b0", "#257de0"
C = [None, 0.37864651240678365, 0.501489340574798, -0.11978222498952128, -0.044264402543514214, -0.0608981045571754,
     0.06183436020674421, 0.15358705794667118, -0.0008480606685126733, -0.005046470714538532, -0.0024281167193758156,
     187.37864121403678, -276.1887341217514, 157.8539609746571, 14.467741721572507, -3.236677901708716,
     -10.97641881630289, 0.07623636289315217, -8.9281982633649, 0.049517817290362656, -2.0633998079790468,
     -3.0105549855742337, -0.15013807697506415, -0.3521854363780256, 0.33512855364313693, -1.1707810675079058,
     0.384899344943814, 0.7459096018327581, 0.8467098008308904, -0.70984262771213, -0.40716098788372534,
     -0.9885849627163803, -0.02701563042121026, -0.5092431371510535, -0.02711191768202329, -0.5432607924699479,
     -0.011675757460572816, -0.2518445214267682, 0.1351031348963793, -0.5211249494230434]   # 1-based, as in Ada
E9, E10 = 0.962464665789425, 0.2551627586257417
E6, E7, B10, B11, B12, B13, B14, C12, C13, C14, B15, B16, B17, B18, B19, B20, B21, B22, B23, B24, B25 = C[1:22]
P2 = 2 * np.pi

R = np.loadtxt(next((a for a in sys.argv[1:] if a.endswith(".csv")), HERE / "rd3.csv"), delimiter=",")
t, Km, K0, Kp, Dm, D0, Dp = R.T
L = lambda d: (np.abs(np.sin(d)) - E10) * B21 + np.cos(d + B23) * B22 + np.cos(2 * d + B25) * B24
M_lin = (Km - E9) * B15 + (K0 - E9) * B16 + (Kp - E9) * B17
N_lin = B18 * L(Dm) + B19 * L(D0) + B20 * L(Dp)
cos = lambda a, f, p: C[a] * np.cos(P2 * f * t + C[p])
M_cos = cos(22, 0.1129894235732524, 23) + cos(24, 13.201767495579805, 25) + cos(26, 13.309297181624252, 27)
N_cos = cos(28, 0.05376484302222263, 29)
O_cos = (cos(30, 0.05376484302222263, 31) + cos(32, 0.16675426659547504, 33) + cos(34, 0.05922458055102976, 35)
         + cos(36, 0.10752968604444527, 37) + cos(38, 0.1129894235732524, 39))


def main(M, N, poly=True, ocos=0.0):
    M2, M3, M4 = M * M, M ** 3, M ** 4
    out = E6 * M + E7 * N + ocos
    if poly:
        out = out + (C12 * N * N + C14 * M4 + C13 * M4 * N + B14 * M3 + B13 * M3 * N + B12 * M2 + B11 * M2 * N
                     + B10 * M * N)
    return out


V = {"A  linear distance/declination stencil only (E6·M + E7·N)": main(M_lin, N_lin, poly=False),
     "B  A + the formula's explicit cosine terms": main(M_lin + M_cos, N_lin + N_cos, poly=False, ocos=O_cos),
     "C  full polynomial (M²…M⁴, M·N, N²), no cosine terms": main(M_lin, N_lin),
     "D  full MEEUS_MAIN": main(M_lin + M_cos, N_lin + N_cos, ocos=O_cos)}

YR = 365.242189
w = (t >= 1962.0) & (t <= 2019.0)


def spectrum(y):
    y = (y[w] - y[w].mean()) * np.hanning(w.sum())
    n = 1 << int(np.ceil(np.log2(len(y) * 8)))
    A = np.abs(np.fft.rfft(y, n))
    f = np.fft.rfftfreq(n, YR / 365.25)
    return f, A


s_, h_, p_ = 1 / 27.321582252, 1 / YR, 1 / (8.847 * YR)
lines = {"MSm": s_ - 2 * h_ + p_, "Mm": s_ - p_, "Msf": 2 * s_ - 2 * h_, "Mf": 2 * s_, "Mstm": 3 * s_ - 2 * h_ + p_,
         "Mtm": 3 * s_ - p_, "Mqm": 4 * s_ - 2 * p_}

def main():
    # check D against the driver's exact daily series
    rows = [l for l in open(HERE / "meeus_daily.csv") if "," in l]
    ref = np.array([[float(x) for x in l.split(",")] for l in rows])
    ref = np.interp(t, ref[:, 0], ref[:, 5])
    print("D vs meeus_daily.csv: max |diff| = %.2e, std ref = %.3f" % (np.abs(V["D  full MEEUS_MAIN"] - ref).max(), ref.std()))

    fig, axs = plt.subplots(len(V), 1, figsize=(13, 11), sharex=True)
    for ax, (name, y) in zip(axs, V.items()):
        f, A = spectrum(y)
        band = (f > 0.025) & (f < 0.16)
        A = A / A[band].max()
        ax.semilogy(f[band], A[band], color=BLUE, lw=0.8)
        ax.set_ylim(1e-4, 2)
        for k, fl in lines.items():
            ax.axvline(fl, color=LINE, lw=0.7, ls=":", zorder=0)
            if ax is axs[0]:
                ax.text(fl, 1.02, k, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=TXT)
        ax.set_title(name, loc="left", fontsize=10, color=TXT, pad=4 if ax is not axs[0] else 18)
        ax.set_ylabel("amplitude (rel.)", fontsize=8, color=TXT2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        print(f"{name[:2]} lines above 1e-2: {(A[band] > 1e-2).sum():6d} bins")
    axs[-1].set_xlabel("frequency (cycles/day)", fontsize=9, color=TXT2)
    fig.suptitle("MEEUS_MAIN daily forcing taken apart: which part makes the line clusters (1962–2019)",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "meeus_main_decomposition.png", dpi=140)


if __name__ == "__main__":
    main()
