#!/usr/bin/env python3
"""
Global Climate-Index Spectral Mirror-Symmetry & Annual-Comb Audit
=================================================================
Tests whether NAO, Baltic MSL, TNA, Good AMO (un-smeared North Atlantic Kaplan
Tripole: SPG, GULF, TROP), smeared AMO, and Indo-Pacific/extra-tropical
references (NINO4/3.4/3/1+2, PDO, IODE, AO, QBO) exhibit statistically
significant 1.0 cpy (annual) and 2.0 cpy (semi-annual) Mach-Zehnder spectral
mirror symmetry and cyclostationary phase locking.

All series are linearly detrended and monthly-climatology-removed before FFT
so raw seasonal cycles cannot fake mirror symmetry. Significance is evaluated
against 500 stationary random-phase FFT surrogates (exact power spectrum
preserved, phases randomized) + seasonal variance strobe ratio (sigma_max/min).
"""

import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_clim_mirror")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA = ROOT / "Dec2026/data"
NATL = ROOT / "Dec2026/natl_tripole_kaplan_tvt"
OUT_DIR = ROOT / "Dec2026/enso_mzi_decoder"
OUT_JSON = OUT_DIR / "climate_indices_mirror_symmetry.json"
OUT_PNG = OUT_DIR / "climate_indices_mirror_symmetry.png"

INDICES = [
    # Target North Atlantic / European indices
    ("NAO",       "N.Atlantic", DATA / "nao.dat"),
    ("BALTIC",    "N.Atlantic", DATA / "baltic_3pt_na.dat"),
    ("TNA",       "N.Atlantic", DATA / "tna.dat"),
    ("NATL_SPG",  "Good AMO",   NATL / "natl_spg.dat"),
    ("NATL_GULF", "Good AMO",   NATL / "natl_gulf.dat"),
    ("NATL_TROP", "Good AMO",   NATL / "natl_trop.dat"),
    ("AMO_raw",   "Smeared",    DATA / "amo.dat"),
    # Indo-Pacific references
    ("NINO34",    "Indo-Pac",   DATA / "nino34.dat"),
    ("NINO4",     "Indo-Pac",   DATA / "nino4.dat"),
    ("NINO3",     "Indo-Pac",   DATA / "nino3.dat"),
    ("NINO12",    "Indo-Pac",   DATA / "nino12.dat"),
    ("PDO",       "Indo-Pac",   DATA / "pdo.dat"),
    ("IODE",      "Indo-Pac",   DATA / "iode.dat"),
    # Extra-tropical / Stratospheric references
    ("AO",        "Other",      DATA / "ao.dat"),
    ("QBO_30",    "Other",      DATA / "kit_qbo_u30.dat"),
]

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_clean_monthly(path: Path):
    arr = np.loadtxt(path)
    ok = (arr[:, 0] >= 1850.0) & (arr[:, 0] <= 2025.5) & np.isfinite(arr[:, 1])
    t, y = arr[ok, 0], arr[ok, 1]
    # Ensure regular monthly grid via interpolation if any tiny gaps
    t0, t1 = float(t[0]), float(t[-1])
    n = int(round((t1 - t0) * 12.0)) + 1
    tg = t0 + np.arange(n) / 12.0
    yg = np.interp(tg, t, y)
    # Remove linear trend + monthly climatology (strict anomaly!)
    yg = yg - np.polyval(np.polyfit(tg, yg, 1), tg)
    months = np.floor(((tg - np.floor(tg)) * 12.0) + 1e-6).astype(int) % 12
    for m in range(12):
        mm = (months == m)
        if np.any(mm):
            yg[mm] -= np.mean(yg[mm])
    yg = (yg - np.mean(yg)) / (np.std(yg) + 1e-12)
    return tg, yg, months


def compute_metrics(t, y, months, n_surr=500, seed=42):
    N = len(y)
    win = np.hanning(N)
    freqs = np.fft.rfftfreq(N, d=1.0 / 12.0)
    df = freqs[1] - freqs[0]
    shift1 = int(round(1.0 / df))
    shift2 = int(round(2.0 / df))
    idxs = np.where((freqs >= 0.08) & (freqs <= 0.45))[0]

    def spec_stats(sig):
        X = np.fft.rfft(sig * win)
        X0 = X[idxs]
        Xp1 = X[idxs + shift1]
        Xm1 = np.conj(X[shift1 - idxs])
        n0 = np.linalg.norm(X0) + 1e-12
        coh_p1 = float(np.abs(np.vdot(X0, Xp1)) / (n0 * (np.linalg.norm(Xp1) + 1e-12)))
        coh_m1 = float(np.abs(np.vdot(X0, Xm1)) / (n0 * (np.linalg.norm(Xm1) + 1e-12)))
        # Phase of annual-carrier bi-coherence (in degrees)
        c_comb = np.vdot(X0, Xp1) + np.vdot(X0, Xm1)
        phi_deg = float(np.degrees(np.angle(c_comb)))

        # 2.0 cpy semi-annual bi-coherence
        Xp2 = X[idxs + shift2]
        Xm2 = np.conj(X[shift2 - idxs])
        coh_p2 = float(np.abs(np.vdot(X0, Xp2)) / (n0 * (np.linalg.norm(Xp2) + 1e-12)))
        coh_m2 = float(np.abs(np.vdot(X0, Xm2)) / (n0 * (np.linalg.norm(Xm2) + 1e-12)))

        # Whitened log-amplitude mirror correlation around 1.0 cpy
        amp = np.log(np.abs(X) + 1e-6)
        lo_a = amp[shift1 - idxs]
        hi_a = amp[idxs + shift1]
        # Remove linear slope across df so red noise doesn't bias mirror CC
        x_df = freqs[idxs]
        lo_dt = lo_a - np.polyval(np.polyfit(x_df, lo_a, 1), x_df)
        hi_dt = hi_a - np.polyval(np.polyfit(x_df, hi_a, 1), x_df)
        r_amp_mir = float(np.corrcoef(lo_dt, hi_dt)[0, 1])

        # Signed Cosine (Re) and Sine (Im) mirror correlation around 1.0 cpy
        re_lo, re_hi = np.real(X[shift1 - idxs]), np.real(X[idxs + shift1])
        im_lo, im_hi = np.imag(X[shift1 - idxs]), np.imag(X[idxs + shift1])
        r_re = float(np.corrcoef(re_lo, re_hi)[0, 1])
        r_im = float(np.corrcoef(im_lo, im_hi)[0, 1])
        return coh_p1, coh_m1, coh_p2, coh_m2, r_amp_mir, r_re, r_im, phi_deg

    obs = spec_stats(y)
    coh1_obs = 0.5 * (obs[0] + obs[1])
    coh2_obs = 0.5 * (obs[2] + obs[3])

    # Seasonal variance strobe ratio across 12 calendar months
    mon_std = np.array([float(np.std(y[months == m])) for m in range(12)])
    strobe_ratio = float(np.max(mon_std) / (np.min(mon_std) + 1e-12))
    peak_mon = MONTH_NAMES[int(np.argmax(mon_std))]
    trough_mon = MONTH_NAMES[int(np.argmin(mon_std))]

    # 500 stationary random-phase FFT surrogates (exact power spectrum, random phases!)
    rng = np.random.default_rng(seed)
    Y_raw = np.fft.rfft(y)
    mag = np.abs(Y_raw)
    null_c1, null_c2, null_st = [], [], []
    for _ in range(n_surr):
        ph = rng.uniform(0.0, 2.0 * np.pi, len(Y_raw))
        ph[0] = 0.0
        if N % 2 == 0:
            ph[-1] = 0.0
        ys = np.fft.irfft(mag * np.exp(1j * ph), n=N)
        ys = (ys - np.mean(ys)) / (np.std(ys) + 1e-12)
        s = spec_stats(ys)
        null_c1.append(0.5 * (s[0] + s[1]))
        null_c2.append(0.5 * (s[2] + s[3]))
        ms = [float(np.std(ys[months == m])) for m in range(12)]
        null_st.append(max(ms) / (min(ms) + 1e-12))

    null_c1 = np.array(null_c1)
    null_c2 = np.array(null_c2)
    null_st = np.array(null_st)

    z_c1 = float((coh1_obs - np.mean(null_c1)) / (np.std(null_c1) + 1e-12))
    p_c1 = float((np.sum(null_c1 >= coh1_obs) + 1) / (n_surr + 1))
    z_c2 = float((coh2_obs - np.mean(null_c2)) / (np.std(null_c2) + 1e-12))
    p_c2 = float((np.sum(null_c2 >= coh2_obs) + 1) / (n_surr + 1))
    z_st = float((strobe_ratio - np.mean(null_st)) / (np.std(null_st) + 1e-12))

    return {
        "N_mo": N,
        "years": [round(float(t[0]), 1), round(float(t[-1]), 1)],
        "coh_1cpy_plus": round(obs[0], 4),
        "coh_1cpy_minus": round(obs[1], 4),
        "coh_1cpy_mean": round(coh1_obs, 4),
        "z_1cpy": round(z_c1, 2),
        "p_1cpy": round(p_c1, 4),
        "coh_2cpy_mean": round(coh2_obs, 4),
        "z_2cpy": round(z_c2, 2),
        "p_2cpy": round(p_c2, 4),
        "r_amp_mir_1cpy": round(obs[4], 4),
        "r_Re_mir": round(obs[5], 4),
        "r_Im_mir": round(obs[6], 4),
        "strobe_ratio": round(strobe_ratio, 3),
        "z_strobe": round(z_st, 2),
        "peak_month": peak_mon,
        "trough_month": trough_mon,
        "mon_std": [round(x, 3) for x in mon_std],
    }


def main():
    results = {}
    print("=== Global Climate-Index 1.0 cpy & 2.0 cpy Spectral Mirror-Symmetry Audit (500 FFT Surrogates) ===")
    print(f"{'Index':10s} {'Group':10s} {'Years':11s} | {'coh1':6s} {'Z_1cpy':7s} {'p_1cpy':6s} | {'coh2':6s} {'Z_2cpy':7s} | {'r_Re':6s} {'r_Im':6s} | {'Strobe':6s} {'Z_str':6s} {'Peak->Tr'}")
    print("-" * 116)
    for idx_i, (name, grp, path) in enumerate(INDICES):
        t, y, months = load_clean_monthly(path)
        m = compute_metrics(t, y, months, n_surr=500, seed=100 + idx_i)
        m["group"] = grp
        results[name] = m
        yr_s = f"{int(m['years'][0])}-{int(m['years'][1])}"
        print(f"{name:10s} {grp:10s} {yr_s:11s} | {m['coh_1cpy_mean']:.3f}  {m['z_1cpy']:+6.2f}σ {m['p_1cpy']:.4f} | "
              f"{m['coh_2cpy_mean']:.3f}  {m['z_2cpy']:+6.2f}σ | {m['r_Re_mir']:+.3f} {m['r_Im_mir']:+.3f} | "
              f"{m['strobe_ratio']:5.2f}x {m['z_strobe']:+5.2f}σ {m['peak_month']}->{m['trough_month']}")

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")

    # Summary Figure: 3 Panels
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")

    grp_col = {"N.Atlantic": "#58a6ff", "Good AMO": "#3fb950", "Smeared": "#8b949e",
               "Indo-Pac": "#f0883e", "Other": "#bc8cff"}
    ordered = sorted(results.items(), key=lambda kv: kv[1]["z_1cpy"], reverse=True)
    names = [k for k, _ in ordered]
    z1s = [v["z_1cpy"] for _, v in ordered]
    z2s = [v["z_2cpy"] for _, v in ordered]
    sts = [v["strobe_ratio"] for _, v in ordered]
    cols = [grp_col[v["group"]] for _, v in ordered]
    y_pos = np.arange(len(names))

    # Panel A: 1.0 cpy Annual-Carrier Mirror Bi-Coherence Z-score
    axes[0].barh(y_pos, z1s, color=cols, edgecolor="#30363d")
    axes[0].invert_yaxis()
    axes[0].axvline(2.0, color="#d29922", ls="--", lw=1.2, label="2σ (p≈0.02)")
    axes[0].axvline(3.0, color="#39d353", ls=":", lw=1.2, label="3σ (p≈0.001)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9, fontweight="bold")
    axes[0].set_xlabel("1.0 cpy Mirror Bi-Coherence Z-Score (vs. 500 FFT Nulls)")
    axes[0].set_title("(A) Annual-Carrier (1.0 cpy) Mirror Locking", fontsize=10.5, fontweight="bold")
    for yp, z in zip(y_pos, z1s):
        axes[0].text(max(z, 0) + 0.15, yp, f"{z:+.2f}σ", va="center", fontsize=8, fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right", framealpha=0.4)
    axes[0].grid(axis="x", alpha=0.2)

    # Panel B: 2.0 cpy Semi-Annual (asym) Bi-Coherence Z-score
    axes[1].barh(y_pos, z2s, color=cols, edgecolor="#30363d")
    axes[1].invert_yaxis()
    axes[1].axvline(2.0, color="#d29922", ls="--", lw=1.2)
    axes[1].axvline(3.0, color="#39d353", ls=":", lw=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("2.0 cpy Semi-Annual Bi-Coherence Z-Score")
    axes[1].set_title("(B) Semi-Annual (2.0 cpy / asym) Locking", fontsize=10.5, fontweight="bold")
    for yp, z in zip(y_pos, z2s):
        axes[1].text(max(z, 0) + 0.12, yp, f"{z:+.2f}σ", va="center", fontsize=8, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.2)

    # Panel C: Monthly Variance Strobe Ratio + Peak Month
    axes[2].barh(y_pos, sts, color=cols, edgecolor="#30363d")
    axes[2].invert_yaxis()
    axes[2].axvline(1.0, color="#8b949e", ls="-", lw=0.9)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].set_xlabel("Seasonal Variance Strobe Ratio (σ_max / σ_min)")
    axes[2].set_title("(C) Seasonal Variance Strobe & Peak Month", fontsize=10.5, fontweight="bold")
    for yp, (k, v) in zip(y_pos, ordered):
        axes[2].text(v["strobe_ratio"] + 0.04, yp, f"{v['strobe_ratio']:.2f}× ({v['peak_month']})", va="center", fontsize=8, fontweight="bold")
    axes[2].grid(axis="x", alpha=0.2)

    # Group legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=g) for g, c in grp_col.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=5, fontsize=9, framealpha=0.85, facecolor="#0d1117", edgecolor="#30363d")
    fig.suptitle("Global Climate Indices: Annual (1.0 cpy) & Semi-Annual (2.0 cpy) Mach–Zehnder Spectral Mirror Symmetry",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    print(f"\nSaved: {OUT_JSON}\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
