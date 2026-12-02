#!/usr/bin/env python3
"""Audit baltic_gauges4 Leg 1 (Baltic 3pt):
  1. Count matched vs. missed major time-series excursions (1880-2025) and annotate major misses.
  2. Count matched vs. missing spectral peaks (0.05-2.50 /yr), annotating CW/pole-tide harmonics & unnamed lines."""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_baudit")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/baltic_gauges4")
a = np.loadtxt(DIR / "lte_results.1.csv", delimiter=",")
ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
t = a[ok, 0]
m_raw = a[ok, 1]
o_raw = a[ok, 2]

mu, sd = float(np.mean(o_raw)), float(np.std(o_raw))
zo = (o_raw - mu) / sd
zm = (m_raw - mu) / sd
zres = zo - zm
n = len(t)

# ==============================================================================
# PART 1: PEAK & TROUGH EXCURSION MATCHING
# ==============================================================================
def find_extrema(z, thresh=1.25, min_sep=5):
    """Find local maxima (z >= thresh) and local minima (z <= -thresh) with greedy prominence separation."""
    cands = []
    for i in range(1, len(z) - 1):
        if z[i] >= thresh and z[i] >= z[i - 1] and z[i] >= z[i + 1]:
            cands.append((abs(z[i]), i, +1))
        elif z[i] <= -thresh and z[i] <= z[i - 1] and z[i] <= z[i + 1]:
            cands.append((abs(z[i]), i, -1))
    # Sort largest amplitude first and enforce min_sep months between selected extrema of same sign
    cands.sort(reverse=True)
    kept = []
    for amp, idx, sgn in cands:
        if all(abs(idx - k[0]) >= min_sep or sgn != k[1] for k in kept):
            kept.append((idx, sgn, float(z[idx])))
    kept.sort(key=lambda x: x[0])
    return kept


def evaluate_excursions(thresh=1.25, tol_mo=2):
    exts = find_extrema(zo, thresh=thresh, min_sep=5)
    records = []
    for idx, sgn, val_o in exts:
        lo, hi = max(0, idx - tol_mo), min(n, idx + tol_mo + 1)
        win_m = zm[lo:hi] * sgn
        best_rel = int(np.argmax(win_m))
        val_m = float(zm[lo + best_rel])
        ratio = (val_m * sgn) / abs(val_o)
        if ratio >= 0.50:
            cls = "strong"
        elif ratio >= 0.25:
            cls = "rough"
        else:
            cls = "miss"
        in_ho = bool(1960.0 <= t[idx] <= 1970.0)
        records.append({
            "idx": idx, "t": round(float(t[idx]), 2), "sgn": sgn,
            "zo": round(val_o, 3), "zm": round(val_m, 3),
            "ratio": round(ratio, 3), "cls": cls, "in_ho": in_ho,
            "err": round(abs(val_o - val_m), 3),
        })
    return records


print("=== PART 1: TIME-SERIES EXCURSION MATCHING (baltic_gauges4 Leg 1, 1880-2025) ===")
tier_summary = {}
for th in [1.25, 1.50, 2.00]:
    recs = evaluate_excursions(thresh=th, tol_mo=2)
    n_tot = len(recs)
    n_str = sum(1 for r in recs if r["cls"] == "strong")
    n_rgh = sum(1 for r in recs if r["cls"] == "rough")
    n_mis = sum(1 for r in recs if r["cls"] == "miss")
    n_mat = n_str + n_rgh
    ho_recs = [r for r in recs if r["in_ho"]]
    ho_mat = sum(1 for r in ho_recs if r["cls"] != "miss")
    tier_summary[str(th)] = {
        "total": n_tot, "strong": n_str, "rough": n_rgh, "matched": n_mat, "missed": n_mis,
        "match_pct": round(100.0 * n_mat / max(1, n_tot), 1),
        "ho_total": len(ho_recs), "ho_matched": ho_mat,
    }
    print(f"  |z| >= {th:.2f} sigma: Total={n_tot:3d} | Matched={n_mat:3d} ({100*n_mat/n_tot:5.1f}%: {n_str} strong + {n_rgh} rough) | Missed={n_mis:2d} ({100*n_mis/n_tot:4.1f}%) | HO(60-70): {ho_mat}/{len(ho_recs)}")

recs_15 = evaluate_excursions(thresh=1.50, tol_mo=2)
major_misses = sorted([r for r in recs_15 if r["cls"] == "miss"], key=lambda r: abs(r["zo"]), reverse=True)
print(f"\nTop Major Misses (|z_o| >= 1.50 sigma, ratio < 0.25, N={len(major_misses)}):")
for r in major_misses[:18]:
    ho_tag = " [HO]" if r["in_ho"] else ""
    print(f"  t={r['t']:7.2f} | z_obs={r['zo']:+6.2f} | z_mod={r['zm']:+6.2f} | ratio={r['ratio']:+.2f}{ho_tag}")

# ==============================================================================
# FIGURE 1: ANNOTATED TIME-SERIES EXCURSION AUDIT
# ==============================================================================
plt.rcParams.update({"font.size": 9.3, "figure.dpi": 170})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.0, 8.8), sharex=True,
                               gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.16})

ax1.axvspan(1960.0, 1970.0, color="#dddddd", alpha=0.65, label="Holdout 1960–1970")
ax1.plot(t, zo, color="#1f77b4", lw=0.90, alpha=0.88, label="Baltic 3pt Observed (standardized)")
ax1.plot(t, zm, color="#e6550d", lw=1.00, alpha=0.90, label="Model (baltic_gauges4, TR=+0.755, HO=+0.229)")
ax1.axhline(+1.5, color="#888888", lw=0.7, ls=":")
ax1.axhline(-1.5, color="#888888", lw=0.7, ls=":")

# Plot matched vs missed markers for |z| >= 1.50 sigma
mat_15 = [r for r in recs_15 if r["cls"] != "miss"]
ax1.scatter([r["t"] for r in mat_15], [r["zo"] for r in mat_15], color="#27ae60", s=18, alpha=0.70, zorder=4,
            label=f"Matched excursions |z|≥1.5σ ({len(mat_15)}/{len(recs_15)} = {100*len(mat_15)/len(recs_15):.1f}%)")
ax1.scatter([r["t"] for r in major_misses], [r["zo"] for r in major_misses], color="#c0392b", marker="v", s=42, zorder=6,
            label=f"Major misses |z|≥1.5σ ({len(major_misses)}/{len(recs_15)} = {100*len(major_misses)/len(recs_15):.1f}%)")

# Annotate the top 14 largest misses cleanly with staggered offsets
top_ann = sorted(major_misses[:14], key=lambda r: r["t"])
for k, r in enumerate(top_ann):
    yr_lbl = f"{int(r['t'])}"
    dy = 0.52 if r["zo"] > 0 else -0.62
    if k > 0 and abs(r["t"] - top_ann[k - 1]["t"]) < 7.0 and (r["zo"] * top_ann[k - 1]["zo"] > 0):
        dy *= 1.45
    ax1.annotate(
        yr_lbl, xy=(r["t"], r["zo"]), xytext=(r["t"], r["zo"] + dy),
        ha="center", va="center", fontsize=7.6, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#c0392b", lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8),
    )

s125, s150, s200 = tier_summary["1.25"], tier_summary["1.5"], tier_summary["2.0"]
box_txt = (
    f"Excursion Match Audit (±2 mo, ≥25% amp):\n"
    f"  |z| ≥ 1.25σ : {s125['matched']}/{s125['total']} matched ({s125['match_pct']}%) | {s125['missed']} missed\n"
    f"  |z| ≥ 1.50σ : {s150['matched']}/{s150['total']} matched ({s150['match_pct']}%) | {s150['missed']} missed\n"
    f"  |z| ≥ 2.00σ : {s200['matched']}/{s200['total']} matched ({s200['match_pct']}%) | {s200['missed']} missed"
)
ax1.text(0.992, 0.97, box_txt, transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
         family="monospace", bbox=dict(boxstyle="round,pad=0.35", fc="#fffdf5", ec="#888888", alpha=0.95))

ax1.set_ylabel("Standardized Baltic MSL (σ)")
ax1.set_ylim(-4.9, 5.1)
ax1.set_title("A. Baltic 3pt Excursion Audit (1880–2025): Matched Excursions (Green) vs. Major Misses (Red Triangles, Annotated by Year)",
              fontweight="bold", pad=8)
ax1.grid(True, ls=":", alpha=0.35)
ax1.legend(loc="upper left", fontsize=8.1, ncol=2, framealpha=0.93)

# Bottom panel: Residual z_obs - z_mod
ax2.axvspan(1960.0, 1970.0, color="#dddddd", alpha=0.65)
ax2.plot(t, zres, color="#555555", lw=0.85, label="Residual ($z_{\\mathrm{obs}} - z_{\\mathrm{mod}}$)")
ax2.scatter([r["t"] for r in major_misses], [r["zo"] - r["zm"] for r in major_misses], color="#c0392b", s=26, zorder=5,
            label="Major miss residuals (note clustering in 1960–70 HO & extreme storms)")
ax2.axhline(0.0, color="#222222", lw=0.7)
ax2.set_xlabel("Year")
ax2.set_ylabel("Residual (σ)")
ax2.set_xlim(1880.0, 2025.0)
ax2.set_title("B. Model Residual Time Series Highlighting Major Misses", fontweight="bold")
ax2.grid(True, ls=":", alpha=0.35)
ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.93)

p_ts = DIR / "baltic_excursion_audit.png"
fig.savefig(p_ts, dpi=175, bbox_inches="tight")
plt.close(fig)
print("Saved:", p_ts)

# ==============================================================================
# PART 2: POWER SPECTRUM AUDIT (MODEL vs. DATA, 0.05 - 2.50 /yr)
# ==============================================================================
fs = 12.0
win = np.hanning(n)
nfft = 16384
freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
nf = 2.0 / (fs * np.sum(win**2))

Po = nf * (np.abs(np.fft.rfft((zo - np.mean(zo)) * win, n=nfft)) ** 2)
Pm = nf * (np.abs(np.fft.rfft((zm - np.mean(zm)) * win, n=nfft)) ** 2)
Pr = nf * (np.abs(np.fft.rfft((zres - np.mean(zres)) * win, n=nfft)) ** 2)

r1 = float(np.corrcoef(zo[:-1], zo[1:])[0, 1])
ar1_raw = (1.0 - r1**2) / (1.0 + r1**2 - 2.0 * r1 * np.cos(2.0 * np.pi * freqs / fs))
P_ar1 = ar1_raw * (float(np.var(zo)) / np.sum(ar1_raw * (freqs[1] - freqs[0])))
P_95 = 2.9957 * P_ar1
P_99 = 4.6052 * P_ar1

# Known physical reference lines for automatic naming
KNOWN_LINES = [
    (0.1565, "1 - CW (0.157)"),
    (0.3125, "2×(1-CW) / 3.2y"),
    (0.4220, "Draconic QBO f_Q (0.422)"),
    (0.5780, "1 - f_Q (0.578)"),
    (0.8435, "Pole Tide CW (0.844)"),
    (1.0000, "Annual (1.000)"),
    (1.1565, "2 - CW (1.157)"),
    (1.2380, "Unnamed 1.238 (shared NAO)"),
    (1.4220, "1 + f_Q (1.422)"),
    (1.5150, "Unnamed 1.515 (3/2 yr?)"),
    (1.6870, "2×CW (1.687)"),
    (1.8435, "1 + CW (1.844)"),
    (2.0000, "Semi-Annual (2.000)"),
    (2.1565, "3 - CW (2.157)"),
]

def name_freq(f):
    for f0, lbl in KNOWN_LINES:
        if abs(f - f0) <= 0.014:
            return lbl
    return f"Unnamed {f:.3f} /yr"

# Find all significant observed spectral peaks in [0.05, 2.50] /yr (> 99% AR1, min sep 0.025 /yr)
mk_s = (freqs >= 0.05) & (freqs <= 2.50)
idxs = np.where(mk_s)[0]
pk_cands = []
for k in range(1, len(idxs) - 1):
    ii = idxs[k]
    if Po[ii] > Po[ii - 1] and Po[ii] > Po[ii + 1] and Po[ii] >= P_99[ii]:
        pk_cands.append((float(Po[ii] / P_ar1[ii]), ii))
pk_cands.sort(reverse=True)
spec_peaks = []
for rat, ii in pk_cands:
    fp = float(freqs[ii])
    if all(abs(fp - s["f"]) >= 0.025 for s in spec_peaks):
        # Band power captured within +/- 0.012 /yr
        bm = (freqs >= fp - 0.012) & (freqs <= fp + 0.012)
        po_b = float(np.sum(Po[bm]))
        pr_b = float(np.sum(Pr[bm]))
        pm_b = float(np.sum(Pm[bm]))
        cap_pct = 100.0 * (1.0 - pr_b / max(1e-12, po_b))
        cls = "matched" if cap_pct >= 40.0 else "missing"
        spec_peaks.append({
            "f": round(fp, 4), "T_yr": round(1.0 / fp, 2),
            "P_obs": round(float(Po[ii]), 5), "P_mod": round(float(Pm[ii]), 5),
            "P_res": round(float(Pr[ii]), 5), "AR1_x": round(rat, 1),
            "cap_pct": round(cap_pct, 1), "cls": cls, "label": name_freq(fp),
        })
spec_peaks.sort(key=lambda s: s["f"])

n_sp = len(spec_peaks)
n_sp_mat = sum(1 for s in spec_peaks if s["cls"] == "matched")
n_sp_mis = sum(1 for s in spec_peaks if s["cls"] == "missing")
print(f"\n=== PART 2: SPECTRAL PEAK AUDIT (0.05-2.50 /yr, >99% AR1): {n_sp_mat}/{n_sp} MATCHED, {n_sp_mis}/{n_sp} MISSING ===")
print(f"{'Freq(/yr)':>9} {'T(yr)':>6} {'P/AR1':>7} {'Cap%':>7} {'Class':>8} | Label")
for s in spec_peaks:
    print(f"{s['f']:9.4f} {s['T_yr']:6.2f} {s['AR1_x']:6.1f}x {s['cap_pct']:6.1f}% {s['cls']:>8} | {s['label']}")

# ==============================================================================
# FIGURE 2: ANNOTATED POWER SPECTRUM AUDIT (MODEL vs. DATA + MISSING PEAKS)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.0, 9.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.20})

mk = (freqs >= 0.04) & (freqs <= 2.45)
ax1.semilogy(freqs[mk], Po[mk], color="#0b3c5d", lw=1.35, label="Observed Baltic 3pt PSD (1880–2025)")
ax1.semilogy(freqs[mk], Pm[mk], color="#e6550d", lw=1.15, alpha=0.88, ls="--", label="Model PSD (baltic_gauges4)")
ax1.semilogy(freqs[mk], P_ar1[mk], color="#666666", lw=0.95, ls=":", label=f"AR(1) Baseline ($r_1={r1:.3f}$)")
ax1.semilogy(freqs[mk], P_99[mk],  color="#888888", lw=0.90, ls="-.", label="99% AR(1) Single-Line Threshold")

mat_sp = [s for s in spec_peaks if s["cls"] == "matched"]
mis_sp = [s for s in spec_peaks if s["cls"] == "missing"]
ax1.scatter([s["f"] for s in mat_sp], [s["P_obs"] for s in mat_sp], color="#27ae60", s=26, zorder=5,
            label=f"Matched >99% peaks ({n_sp_mat}/{n_sp}, ≥40% var captured)")
ax1.scatter([s["f"] for s in mis_sp], [s["P_obs"] for s in mis_sp], color="#c0392b", marker="D", s=34, zorder=6,
            label=f"Missing / under-modeled >99% peaks ({n_sp_mis}/{n_sp}, <40% captured)")

# Reference vertical guides for key CW/pole-tide lines
for f_ref, col in [(0.8435, "#27ae60"), (1.238, "#7d3c98"), (1.515, "#8e44ad"), (1.687, "#c0392b"), (1.8435, "#c0392b")]:
    ax1.axvline(f_ref, color=col, lw=0.8, ls=":", alpha=0.55)

# Annotate top missing peaks cleanly (sorted by AR1_x, pick top 12 non-crowded)
top_mis = sorted(mis_sp, key=lambda s: s["AR1_x"], reverse=True)[:12]
top_mis.sort(key=lambda s: s["f"])
y_levels = [6.5, 2.5, 0.95, 3.8, 1.5, 0.55]
for k, s in enumerate(top_mis):
    # Stagger annotation heights cleanly above the curve
    mult = [3.5, 11.0, 28.0][k % 3]
    ty = min(8.5, max(s["P_obs"] * mult, 0.12))
    dx = -0.04 if (k > 0 and s["f"] - top_mis[k - 1]["f"] < 0.10) else 0.0
    if s["f"] > 2.25:
        dx = -0.10
    lbl_short = s["label"].replace("Unnamed ", "Unn. ").replace(" (shared NAO)", "\n(NAO)").replace(" (3/2 yr?)", "")
    ax1.annotate(
        f"{lbl_short}\n{s['AR1_x']:.0f}×AR1 ({s['cap_pct']:.0f}%)",
        xy=(s["f"], s["P_obs"]), xytext=(s["f"] + dx, ty),
        ha="center", va="bottom", fontsize=7.3, color="#922b21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#c0392b", lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8),
    )

# Also annotate matched CW fundamental (0.844) in green so reader sees CW fundamental IS captured while 2xCW & 1+CW are missing!
cw_sp = [s for s in spec_peaks if abs(s["f"] - 0.8435) < 0.015]
if cw_sp:
    s = cw_sp[0]
    ax1.annotate(
        f"CW 0.844 /yr\nMATCHED ({s['cap_pct']:.0f}%)",
        xy=(s["f"], s["P_obs"]), xytext=(0.74, 0.008),
        ha="center", va="top", fontsize=7.6, color="#1e8449", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec="#27ae60", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#27ae60", lw=0.9),
    )

ax1.set_xlim(0.04, 2.45)
ax1.set_ylim(2e-4, 2.5e1)
ax1.set_ylabel("Power Spectral Density")
ax1.set_title(f"A. Baltic 3pt Power Spectrum Audit (0.05–2.45 /yr): {n_sp_mat}/{n_sp} Significant Peaks Matched, {n_sp_mis}/{n_sp} Missing",
              fontweight="bold", pad=8)
ax1.grid(True, which="both", ls=":", alpha=0.32)
ax1.legend(loc="lower left", fontsize=8.0, ncol=2, framealpha=0.94)

# Bottom Panel: Residual PSD / AR(1) ratio showing EXACTLY what remains unmodeled!
res_ratio = Pr / np.maximum(1e-12, P_ar1)
ax2.plot(freqs[mk], res_ratio[mk], color="#444444", lw=1.15, label="Residual PSD / AR(1) Baseline")
ax2.axhline(4.6052, color="#c0392b", lw=1.0, ls="--", label="99% AR(1) Threshold (4.6×)")
ax2.scatter([s["f"] for s in mis_sp], [s["P_res"] / float(P_ar1[np.argmin(np.abs(freqs - s["f"]))]) for s in mis_sp],
            color="#c0392b", marker="D", s=28, zorder=5, label="Unmodeled residual peaks")
for s in top_mis:
    rr = s["P_res"] / float(P_ar1[np.argmin(np.abs(freqs - s["f"]))])
    if rr >= 4.0:
        ax2.text(s["f"], rr + 0.8, f"{s['f']:.3f}", ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")
# Also label partially-modeled lines that still leave >5x AR1 residual (Annual 0.992, 1+f_Q 1.430, 1.783) + CW harmonic refs
for f_ex, lbl_ex, col_ex in [
    (0.9924, "0.992\n(Annual res)", "#d35400"),
    (1.4304, "1.430\n(1+f_Q res)", "#d35400"),
    (1.7827, "1.783", "#555555"),
    (1.6870, "2×CW", "#7f8c8d"),
    (1.8435, "1+CW", "#7f8c8d"),
]:
    ii = int(np.argmin(np.abs(freqs - f_ex)))
    rr = float(res_ratio[ii])
    if lbl_ex in ("2×CW", "1+CW"):
        ax2.axvline(f_ex, color=col_ex, lw=0.8, ls=":", alpha=0.7)
        ax2.text(f_ex, max(res_ratio[mk]) * 0.92, lbl_ex, ha="center", va="top", fontsize=7.2, color=col_ex)
    else:
        ax2.text(f_ex, rr + 0.7, lbl_ex, ha="center", va="bottom", fontsize=7.2, color=col_ex, fontweight="bold")
ax2.set_xlabel("Frequency $f$ [cycles / yr]")
ax2.set_ylabel("Residual $P_{\\mathrm{res}} / P_{\\mathrm{AR1}}$")
ax2.set_ylim(0, max(res_ratio[mk]) * 1.22)
ax2.set_title("B. Residual Spectrum Normalized by AR(1) Red Noise — Pinpointing Unmodeled Pole-Tide Harmonics & Unnamed Lines", fontweight="bold")
ax2.grid(True, ls=":", alpha=0.4)
ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.94)

p_sp = DIR / "baltic_spectrum_audit.png"
fig.savefig(p_sp, dpi=175, bbox_inches="tight")
plt.close(fig)
print("Saved:", p_sp)

(DIR / "baltic_audit_summary.json").write_text(json.dumps({
    "excursion_tiers": tier_summary,
    "major_misses_150": major_misses,
    "spectral_counts": {"total": n_sp, "matched": n_sp_mat, "missing": n_sp_mis},
    "spectral_peaks": spec_peaks,
}, indent=2) + "\n")
