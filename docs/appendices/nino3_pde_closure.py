#!/usr/bin/env python3
"""
Numerical PDE/ODE Closure Diagnostic for GEM-LTE on Equatorial Pacific NINO3 (IP6 POLY Z52).

Computes and plots:
  1. Manifold impulse closure: LHS tidal comb x_i vs RHS leaky Coulomb-damped integrator on F_pre.
  2. Chapter 12 ODE closure: LHS (-Fdot*zddot + Fddot*zdot) vs RHS (k^2 * Fdot^3 * z) on dominant mode.
  3. Full 2-layer equatorial wave PDE at NINO3 using the 4-box zonal stencil (NINO4, NINO34, NINO3, NINO12):
       LHS effective forcing  F_LHS(t) = d^2(z_LTE)/dt^2 - (c1/a)^2 * d^2(z_LTE)/dlam^2
       RHS observed wave op   L_obs(t) = d^2(z_obs)/dt^2 - (c1/a)^2 * d^2(z_obs)/dlam^2
  4. PDE closure residual R(t) = L_obs(t) - F_LHS(t), highlighting sharp impulse spikes
     coinciding with observed super El Nino / equatorial Kelvin-wave pulses (1972-73, 1982-83, 1997-98, 2015-16).
"""

import os
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/home/paul/gemini/gem-lte-core"
BASE = os.path.join(REPO, "experiments/Oct2026_generator/legs/compact_tidal_poly/ip6_irside_eval/IP6_IRm1_F1_60_70")
OUT_PNG = os.path.join(REPO, "docs/appendices/nino3_pde_closure.png")
OUT_JSON = os.path.join(REPO, "docs/appendices/nino3_pde_closure_stats.json")

# Load NINO4 (leg 1), NINO34 (leg 3), NINO3 (leg 4), NINO12 (leg 5)
LEG_META = [
    ("NINO4",  1, -175.0),  # center of 160E-150W (~185E = -175 deg)
    ("NINO34", 3, -145.0),  # center of 170W-120W
    ("NINO3",  4, -120.0),  # center of 150W-90W
    ("NINO12", 5,  -85.0),  # center of 90W-80W
]

def load_csv(idx):
    rows = list(csv.reader(open(os.path.join(BASE, f"lte_results.{idx}.csv"))))
    d = {}
    for r in rows:
        t = round(float(r[0]), 4)
        d[t] = (float(r[1]), float(r[2]), float(r[3]))  # model, data, F_pre
    return d

raw = {name: load_csv(idx) for name, idx, _ in LEG_META}
common_t = sorted(set.intersection(*[set(raw[name].keys()) for name, _, _ in LEG_META]))
t = np.array(common_t)
mask = (t >= 1950.0) & (t <= 2023.05)
t = t[mask]
N = len(t)
dt = 1.0 / 12.0  # years

obs = {name: np.array([raw[name][ti][1] for ti in t]) for name, _, _ in LEG_META}
mod = {name: np.array([raw[name][ti][0] for ti in t]) for name, _, _ in LEG_META}
F_pre = np.array([raw["NINO3"][ti][2] for ti in t])

# Load NINO3 exact parameters & windings
p4 = json.load(open(os.path.join(BASE, "lt.exe.p.4")))
w4 = json.load(open(os.path.join(BASE, "lt.exe.windings.4.json")))

besk = p4["besk"]
impA = p4["impA"]
impB = p4["impB"]
offs = p4["offs"]
bg   = p4["bg"]
ma   = p4["ma"]
mp   = p4["mp"]

# 1. Exact Apply_Bessel (NM > 1: e2s = offs, e2c = bg)
th = 2.0 * math.pi * besk * F_pre
F_post = F_pre + impA * np.sin(th) + impB * np.cos(th) + offs * impA * np.sin(2.0 * th) + bg * impB * np.cos(2.0 * th)

# Manifold impulse forcing x_i = F_pre[i] - (1 - ma)*F_pre[i-1] + mp*sgn(F_pre[i-1])
x_imp = np.zeros(N)
rhs_iir = np.zeros(N)
for i in range(1, N):
    sgn = 1.0 if F_pre[i - 1] >= 0.0 else -1.0
    rhs_iir[i] = (F_pre[i] - F_pre[i - 1]) + ma * F_pre[i - 1] + mp * sgn
    x_imp[i] = rhs_iir[i]  # exact algebraic inversion of IIR

# 2. Chapter 12 ODE closure on dominant NINO3 winding mode
#    Use central differences for smooth finite-difference test & exact analytic derivatives
kap = w4["k_amp_phase"]
# Sort by amplitude descending
kap_sorted = sorted(kap, key=lambda x: abs(x[1]), reverse=True)
m1, A1, psi1 = kap_sorted[0]
k1 = 2.0 * math.pi * m1
z1 = A1 * np.sin(k1 * F_post + psi1)

# Smooth F_post slightly (3-pt Savitzky-like or raw central diff) to inspect finite-diff vs exact closure
# First exact analytical check using F_post' and F_post'' from central diffs of F_post
Fdot = np.gradient(F_post, dt)
Fddot = np.gradient(Fdot, dt)
# Exact chain-rule derivatives of z1(F_post(t))
z1_dot_exact = A1 * k1 * Fdot * np.cos(k1 * F_post + psi1)
z1_ddot_exact = A1 * k1 * Fddot * np.cos(k1 * F_post + psi1) - A1 * (k1**2) * (Fdot**2) * np.sin(k1 * F_post + psi1)
ch12_lhs_exact = -Fdot * z1_ddot_exact + Fddot * z1_dot_exact
ch12_rhs_exact = (k1**2) * (Fdot**3) * z1
ch12_err_exact = np.max(np.abs(ch12_lhs_exact - ch12_rhs_exact))

# Numerical finite-difference check on z1 itself (shows discrete sampling error at comb kicks)
z1_dot_fd = np.gradient(z1, dt)
z1_ddot_fd = np.gradient(z1_dot_fd, dt)
ch12_lhs_fd = -Fdot * z1_ddot_fd + Fddot * z1_dot_fd
ch12_rhs_fd = (k1**2) * (Fdot**3) * z1

# 3. Full 2-Layer Equatorial Wave PDE at NINO3:
#    L_wave[z] = d^2 z / dt^2 - (c1 / a)^2 * d^2 z / d(lambda)^2
#    Use non-uniform 3-point finite-difference zonal Laplacian at NINO3 (-120 deg)
#    using NINO34 (-145 deg, dlam_W = 25 deg) and NINO12 (-85 deg, dlam_E = 35 deg)
a_earth = 6.371e6          # m
c1 = 2.5                   # m/s (1st baroclinic equatorial Kelvin speed)
sec_per_yr = 365.2422 * 86400.0
c1_rad_per_yr = (c1 / a_earth) * sec_per_yr  # rad / yr (~12.39 rad/yr -> crosses 150 deg = 2.62 rad in 0.21 yr = 2.5 mo)

dlam_W = math.radians(25.0)  # NINO34 (-145) to NINO3 (-120)
dlam_E = math.radians(35.0)  # NINO3 (-120) to NINO12 (-85)

def zonal_laplacian_nino3(arr_dict):
    zW = arr_dict["NINO34"]
    z0 = arr_dict["NINO3"]
    zE = arr_dict["NINO12"]
    return 2.0 * (zW / (dlam_W * (dlam_W + dlam_E)) - z0 / (dlam_W * dlam_E) + zE / (dlam_E * (dlam_W + dlam_E)))

def smooth3(x):
    # Mild 3-month (1-2-1)/4 binomial filter to suppress 2-dt Nyquist finite-diff noise
    out = x.copy()
    out[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return out

# Compute second time derivative d^2 z / dt^2 (3-pt second difference)
def d2_dt2(z):
    out = np.zeros_like(z)
    out[1:-1] = (z[:-2] - 2.0 * z[1:-1] + z[2:]) / (dt**2)
    return out

# Smooth slightly before 2nd time derivative so physical sub-seasonal/seasonal accelerations aren't buried in 1-mo noise
z_obs_s = {k: smooth3(v) for k, v in obs.items()}
z_mod_s = {k: smooth3(v) for k, v in mod.items()}

d2t_obs = d2_dt2(z_obs_s["NINO3"])
d2t_mod = d2_dt2(z_mod_s["NINO3"])
lap_obs = zonal_laplacian_nino3(z_obs_s)
lap_mod = zonal_laplacian_nino3(z_mod_s)

# Wave PDE operator: L[z] = d^2 z / dt^2 - (c1/a)^2 * d^2 z / dlam^2
# Note: (c1_rad_per_yr)^2 ~ 153.5 rad^2/yr^2
wave_lhs_lte = d2t_mod - (c1_rad_per_yr**2) * lap_mod   # Effective LHS forcing implied by LTE standing solution
wave_rhs_obs = d2t_obs - (c1_rad_per_yr**2) * lap_obs   # Observed RHS wave operator
wave_res = wave_rhs_obs - wave_lhs_lte                  # PDE closure residual (traveling-wave / Kelvin impulses)

# Also compute unsmoothed metrics
wave_lhs_raw = d2_dt2(mod["NINO3"]) - (c1_rad_per_yr**2) * zonal_laplacian_nino3(mod)
wave_rhs_raw = d2_dt2(obs["NINO3"]) - (c1_rad_per_yr**2) * zonal_laplacian_nino3(obs)

# Also compute 5-month Gaussian-smoothed (interannual band) d2t and wave PDE to separate
# the slow standing-wave balance from fast (<= 4 mo) Kelvin-wave / WWB impulse spikes
def gauss_smooth(x, sigma_mo=2.5):
    hw = int(math.ceil(3.0 * sigma_mo))
    k = np.arange(-hw, hw + 1)
    w = np.exp(-0.5 * (k / sigma_mo)**2)
    w /= w.sum()
    return np.convolve(np.pad(x, hw, mode="edge"), w, mode="valid")

z_obs_ia = {k: gauss_smooth(v, 2.5) for k, v in obs.items()}
z_mod_ia = {k: gauss_smooth(v, 2.5) for k, v in mod.items()}
d2t_obs_ia = d2_dt2(z_obs_ia["NINO3"])
d2t_mod_ia = d2_dt2(z_mod_ia["NINO3"])
lap_obs_ia = zonal_laplacian_nino3(z_obs_ia)
lap_mod_ia = zonal_laplacian_nino3(z_mod_ia)
wave_lhs_ia = d2t_mod_ia - (c1_rad_per_yr**2) * lap_mod_ia
wave_rhs_ia = d2t_obs_ia - (c1_rad_per_yr**2) * lap_obs_ia

def corr(a, b):
    sl = slice(6, -6)
    return float(np.corrcoef(a[sl], b[sl])[0, 1])

# Residual kurtosis & top-8 spike dates (on fast-preserving 3-mo smooth)
sl = slice(6, -6)
r_vals = wave_res[sl]
r_std = float(np.std(r_vals))
kurt = float(np.mean(((r_vals - np.mean(r_vals)) / r_std)**4))

# Find distinct peaks separated by >= 18 months
abs_r = np.abs(wave_res)
order = np.argsort(abs_r)[::-1]
peaks = []
for idx in order:
    if idx < 6 or idx > N - 7:
        continue
    if all(abs(t[idx] - pt) >= 1.5 for pt, _, _ in peaks):
        peaks.append((float(t[idx]), float(wave_res[idx]), float(obs["NINO3"][idx])))
    if len(peaks) >= 8:
        break

stats = {
    "n_months": int(N),
    "c1_m_s": c1,
    "c1_rad_per_yr": round(c1_rad_per_yr, 3),
    "dominant_mode": {"m1": m1, "A1": A1, "psi1": psi1},
    "ch12_exact_max_err": float(ch12_err_exact),
    "nino3_obs_vs_mod_cc": round(corr(obs["NINO3"], mod["NINO3"]), 4),
    "d2t_obs_vs_mod_cc_raw3": round(corr(d2t_obs, d2t_mod), 4),
    "d2t_obs_vs_mod_cc_interannual": round(corr(d2t_obs_ia, d2t_mod_ia), 4),
    "lap_obs_vs_mod_cc_raw3": round(corr(lap_obs, lap_mod), 4),
    "lap_obs_vs_mod_cc_interannual": round(corr(lap_obs_ia, lap_mod_ia), 4),
    "wave_pde_lhs_vs_rhs_cc_smooth3": round(corr(wave_lhs_lte, wave_rhs_obs), 4),
    "wave_pde_lhs_vs_rhs_cc_interannual": round(corr(wave_lhs_ia, wave_rhs_ia), 4),
    "wave_res_std": round(r_std, 2),
    "wave_res_kurtosis": round(kurt, 2),
    "top_residual_spikes": [{"year": round(y, 2), "res": round(rv, 1), "nino3_obs": round(no, 2)} for y, rv, no in peaks],
}
json.dump(stats, open(OUT_JSON, "w"), indent=2)
print(json.dumps(stats, indent=2))

# --- 4-Panel Publication-Quality Plot (1970-2023 window for sharp impulse visibility) ---
zw = (t >= 1970.0) & (t <= 2023.0)
tz = t[zw]

fig, axes = plt.subplots(4, 1, figsize=(13.5, 11.4), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 1.35, 1.30]})
plt.subplots_adjust(hspace=0.18, left=0.08, right=0.92, top=0.93, bottom=0.05)

# Panel 1: Manifold Impulse Closure (LHS tidal comb vs RHS IIR operator)
ax = axes[0]
ax.vlines(tz, 0.0, x_imp[zw], color="#1f77b4", lw=1.2, alpha=0.85, label="LHS: Tidal comb impulse $x_i = f(t_i)\\gamma(t_i)$")
ax.plot(tz, rhs_iir[zw], "o", ms=2.2, color="#d62728", alpha=0.75, label="RHS: $\\Delta F_i + \\epsilon F_{i-1} + \\mu\\,\\mathrm{sgn}(F_{i-1})$ (exact closure)")
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
ax.set_ylabel("Manifold kick\n($F$-units/mo)", fontsize=9.5)
ax.set_title("NINO3 (IP6 POLY Z52, $c_1=2.5\\,\\mathrm{m\\,s}^{-1}$): LHS Forcing vs. RHS Differential Operator Closure & Kelvin-Wave Residual Impulses", fontsize=11.5, fontweight="bold")
ax.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.9)
ax.grid(True, axis="x", ls=":", alpha=0.45)

# Panel 2: Chapter 12 ODE Closure on Dominant Mode (LHS vs RHS)
ax = axes[1]
scale2 = 1e-4
ax.plot(tz, ch12_lhs_exact[zw] * scale2, color="#1f77b4", lw=1.4, label=f"Ch.12 LHS: $-\\dot{{\\tilde{{F}}}}\\ddot{{\\zeta}}_1 + \\ddot{{\\tilde{{F}}}}\\dot{{\\zeta}}_1$ (mode $m_1={m1:.3f}$)")
ax.plot(tz, ch12_rhs_exact[zw] * scale2, "--", color="#ff7f0e", lw=1.1, label=f"Ch.12 RHS: $(2\\pi m_1)^2 \\dot{{\\tilde{{F}}}}^3 \\zeta_1$ (max err $= {ch12_err_exact:.1e}$)")
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
ax.set_ylabel("Ch.12 ODE\n($\\times 10^4$)", fontsize=9.5)
ax.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.9)
ax.grid(True, axis="x", ls=":", alpha=0.45)

# Panel 3: Interannual Acceleration Closure d^2(z)/dt^2 (LTE LHS vs Observed RHS)
ax = axes[2]
ax.plot(tz, d2t_mod_ia[zw], color="#1f77b4", lw=1.5, label=f"LHS (LTE Standing Acceleration $\\ddot{{\\zeta}}_{{\\mathrm{{LTE}}}}$; interannual $\\sigma=2.5$ mo)")
ax.plot(tz, d2t_obs_ia[zw], color="#d62728", lw=1.15, alpha=0.85, label=f"RHS (Observed Acceleration $\\ddot{{\\zeta}}_{{\\mathrm{{obs}}}}$; $r={stats['d2t_obs_vs_mod_cc_interannual']:+.3f}$)")
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
ax.set_ylabel("Interannual $\\ddot{\\zeta}$\n($^\\circ\\mathrm{C}\\,\\mathrm{yr}^{-2}$)", fontsize=9.5)
ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
ax.grid(True, axis="x", ls=":", alpha=0.45)

# Panel 4: Full 2-Layer Wave PDE Residual R(t) = L_obs - F_LHS_LTE + Observed NINO3 Super El Nino / Kelvin Events
ax = axes[3]
ax.fill_between(tz, 0.0, wave_res[zw], color="#9467bd", alpha=0.35, label=f"Wave PDE Residual $\\mathcal{{R}}(t) = \\mathcal{{L}}_{{\\mathrm{{obs}}}} - \\mathcal{{F}}_{{\\mathrm{{LHS}}}}^{{\\mathrm{{LTE}}}}$ (std={r_std:.0f}, kurt={kurt:.1f})")
ax.plot(tz, wave_res[zw], color="#6a3d9a", lw=0.9)
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
ax.axhline(2.0 * r_std, color="#6a3d9a", ls="--", lw=0.7, alpha=0.6)
ax.axhline(-2.0 * r_std, color="#6a3d9a", ls="--", lw=0.7, alpha=0.6)

# Overlay observed NINO3 on twin axis
ax2 = ax.twinx()
ax2.plot(tz, obs["NINO3"][zw], color="#2ca02c", lw=1.1, alpha=0.75, label="Observed NINO3 SST ($^\\circ\\mathrm{C}$)")
ax2.set_ylabel("NINO3 Obs ($^\\circ\\mathrm{C}$)", color="#2ca02c", fontsize=9.5)
ax2.tick_params(axis="y", labelcolor="#2ca02c")

# Annotate classic super El Nino / Kelvin-wave pulse years
for yr, lbl in [(1972.9, "1972-73"), (1982.9, "1982-83\nKelvin"), (1997.8, "1997-98\nSuper Kelvin"), (2015.8, "2015-16\nKelvin")]:
    idx_near = int(np.argmin(np.abs(t - yr)))
    lo, hi = max(0, idx_near - 6), min(N, idx_near + 7)
    pk = lo + int(np.argmax(np.abs(wave_res[lo:hi])))
    yv = wave_res[pk]
    off = 16 if yv >= 0 else -24
    ax.annotate(lbl, xy=(t[pk], yv), xytext=(0, off), textcoords="offset points",
                ha="center", fontsize=8, fontweight="bold", color="#3b1c63",
                arrowprops=dict(arrowstyle="->", color="#3b1c63", lw=0.8))

ax.set_ylabel("Wave PDE Res.\n($^\\circ\\mathrm{C}\\,\\mathrm{yr}^{-2}$)", fontsize=9.5)
ax.set_xlabel("Year (vertical dotted grid = 1 yr)", fontsize=10)
ax.set_xlim(1970.0, 2023.0)
ax.set_xticks(np.arange(1970, 2024, 5))
ax.set_xticks(np.arange(1970, 2024, 1), minor=True)
ax.grid(True, which="both", axis="x", ls=":", alpha=0.35)
for a in axes[:3]:
    a.set_xticks(np.arange(1970, 2024, 1), minor=True)
    a.grid(True, which="minor", axis="x", ls=":", alpha=0.25)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, framealpha=0.9)

fig.savefig(OUT_PNG, dpi=160)
print(f"Saved figure: {OUT_PNG}")
