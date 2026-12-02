#!/usr/bin/env python3
"""2-Leg Guided Co-Fit (Leg 1 = baltic_3pt_na.dat guiding Leg 2 = stockholm_raw_na.dat)
with modest windings (W5, NM=2, MAXH=30, mild dispersion, cw1/cw2, REFINE_ANNF=TRUE),
followed by progressive multi-harmonic carrier modulation K_car = 0..5:
  M_out(t) = b0 + b1*mc(t) + sum_{k=1..K} mc(t) * [a_k sin(2pi*k*t) + c_k cos(2pi*k*t)]
Evaluated strictly out-of-sample on 1960-1970 HO AND 4-origin strictly causal CV (1972, 1984, 1996, 2008),
plus line-by-line spectral audit of all 18 D, T, P, AD subbands up to 5.37 /yr."""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cmod")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL_SRC = ROOT / "Dec2026/baltic_gauges4"
STO_DIR = ROOT / "Dec2026/stockholm_raw"
WORK = STO_DIR / "guided_2leg"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BALTIC_NA = ROOT / "Dec2026/data/baltic_3pt_na.dat"

WORK.mkdir(parents=True, exist_ok=True)
if not (WORK / "dlod3.dat").exists():
    (WORK / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_root = json.loads((BAL_SRC / "lt.exe.p").read_text())
p_bal  = json.loads((BAL_SRC / "lt.exe.p.1").read_text())
p_sto  = json.loads((BAL_SRC / "lt.exe.p.3").read_text())


def seed_leg(p_src, nm=2, nh_cnt=5):
    p = json.loads(json.dumps(p_root))
    for k, v in p_src.items():
        p[k] = v
    p["ltep"] = list(p_src["ltep"])[:nm]
    p["harm"] = [4.0, 9.0, 15.0, 21.0, 27.0][:nh_cnt]
    if abs(p.get("cw1", 0.0)) < 1e-6:
        p["cw1"] = 1.0e-3
    return p


def run_2leg(tag, exclude=True, t_s=1960.0, t_e=1970.0, rounds=3):
    d = WORK / tag
    if (d / "lte_results.2.csv").exists() and (d / "lte_results.1.csv").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_SRC / "dlod_ref.dat", d / "dlod_ref.dat")
    shutil.copy2(BALTIC_NA.resolve(), d / "baltic_3pt_na.dat")
    shutil.copy2(STO_DIR / "stockholm_raw_na.dat", d / "stockholm_raw_na.dat")

    (d / "lt.exe.p").write_text(json.dumps(seed_leg(p_bal), indent=2) + "\n")
    (d / "lt.exe.p.1").write_text(json.dumps(seed_leg(p_bal), indent=2) + "\n")
    (d / "lt.exe.p.2").write_text(json.dumps(seed_leg(p_sto), indent=2) + "\n")
    (d / "lt.exe.resp").write_text("""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           30
NH                             "1 1 1 1 1"
NM                             2
YEAR                           0.00405305
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           2
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
""")
    (d / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")
    (d / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  stockholm_raw_na.dat\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE" if exclude else "FALSE",
        "TRAIN_START": f"{t_s:.1f}", "TRAIN_END": f"{t_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "FALSE",  # keep base clean so we test K_car = 0..5 cleanly!
        "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "8", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": "8",
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    with open(d / "refine.log", "w") as lf:
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                       stdout=lf, stderr=subprocess.STDOUT, text=True, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    with open(d / "eval.log", "w") as lf:
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=lf, stderr=subprocess.STDOUT, text=True, check=True)
    return d


def apply_carrier_mod(t, o, m, tr_mask, k_car, ridge=1e-2, f_base=1.0):
    """Multiplicative carrier modulation M_out = b0 + b1*mc + sum_{k=1..K} mc*[a_k sin(2pi*k*f*t) + c_k cos(2pi*k*f*t)]
    fitted STRICTLY on tr_mask (with mild ridge regularization)."""
    if k_car == 0:
        return m.copy()
    mu_m = float(np.mean(m[tr_mask]))
    mc = m - mu_m
    cols = [np.ones(len(t)), mc]
    for k in range(1, k_car + 1):
        ph = 2.0 * np.pi * float(k) * f_base * t
        cols.append(mc * np.sin(ph))
        cols.append(mc * np.cos(ph))
    X = np.column_stack(cols)
    # Standardize modulation columns on train for well-conditioned ridge
    lam = np.zeros((X.shape[1], X.shape[1]))
    for j in range(2, X.shape[1]):
        lam[j, j] = ridge * float(np.sum(X[tr_mask, j] ** 2))
    beta = np.linalg.solve(X[tr_mask].T @ X[tr_mask] + lam, X[tr_mask].T @ o[tr_mask])
    return X @ beta


# 1. Run 2-Leg Guided Co-Fit (1960-1970 HO)
print("=== PART 1: 2-LEG GUIDED CO-FIT (baltic_3pt_na + stockholm_raw_na, 1960-1970 HO) ===", flush=True)
d_ho = run_2leg("ho_60_70", exclude=True, t_s=1960.0, t_e=1970.0, rounds=3)
a1 = np.loadtxt(d_ho / "lte_results.1.csv", delimiter=",")
a2 = np.loadtxt(d_ho / "lte_results.2.csv", delimiter=",")
dl = np.loadtxt(d_ho / "dlod_compare.csv", delimiter=",", skiprows=1)
dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
dlod_ho = float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])

ok1 = (a1[:, 2] != 0.0) & (a1[:, 0] >= 1880.0) & (a1[:, 0] <= 2025.0)
ok2 = (a2[:, 2] != 0.0) & (a2[:, 0] >= 1889.0) & (a2[:, 0] <= 2025.0)
t2, m2, o2 = a2[ok2, 0], a2[ok2, 1], a2[ok2, 2]
tr2 = (t2 < 1960.0) | (t2 > 1970.0)
ho2 = (t2 >= 1960.0) & (t2 <= 1970.0)

t1, m1, o1 = a1[ok1, 0], a1[ok1, 1], a1[ok1, 2]
tr1 = (t1 < 1960.0) | (t1 > 1970.0)
ho1 = (t1 >= 1960.0) & (t1 <= 1970.0)
print(f"  Guide Leg 1 (baltic_3pt_na): TR={np.corrcoef(o1[tr1],m1[tr1])[0,1]:+.4f} HO={np.corrcoef(o1[ho1],m1[ho1])[0,1]:+.4f} | dLOD={dlod_ho:+.4f}", flush=True)

ho_k_rows = []
models_k = {}
for k_car in [0, 1, 2, 3, 4, 5]:
    mk_out = apply_carrier_mod(t2, o2, m2, tr2, k_car, ridge=0.01)
    models_k[k_car] = mk_out
    r_tr = float(np.corrcoef(o2[tr2], mk_out[tr2])[0, 1])
    r_ho = float(np.corrcoef(o2[ho2], mk_out[ho2])[0, 1])
    ho_k_rows.append({"K": k_car, "tr": round(r_tr, 4), "ho": round(r_ho, 4)})
    print(f"  Stockholm RawNA (K_car={k_car}, {2*k_car:2d} mod params): TR={r_tr:+.4f} HO(60-70)={r_ho:+.4f}", flush=True)

# 2. Strictly Causal 4-Origin CV (1972, 1984, 1996, 2008) for Guided 2-Leg + K_car = 0..5
print("\n=== PART 2: STRICTLY CAUSAL 4-ORIGIN CV (Guided 2-Leg Stockholm RawNA, K_car=0..5) ===", flush=True)
ORIGINS = [1972, 1984, 1996, 2008]
c_dirs = {}
for t0 in ORIGINS:
    c_dirs[t0] = run_2leg(f"causal_T{t0}", exclude=False, t_s=1880.0, t_e=float(t0), rounds=2)

causal_k = []
for k_car in [0, 1, 2, 3, 4, 5]:
    trs, o10s, ofas = [], [], []
    w10, wfa = 0, 0
    for t0 in ORIGINS:
        a = np.loadtxt(c_dirs[t0] / "lte_results.2.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1889.0) & (a[:, 0] <= 2024.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = t <= float(t0)
        h10 = (t > float(t0)) & (t <= float(t0) + 10.0)
        hfa = t > float(t0)
        m_new = apply_carrier_mod(t, o, m, tr, k_car, ridge=0.01)
        b10 = float(np.corrcoef(o[h10], m[h10])[0, 1])
        bfa = float(np.corrcoef(o[hfa], m[hfa])[0, 1])
        r10 = float(np.corrcoef(o[h10], m_new[h10])[0, 1])
        rfa = float(np.corrcoef(o[hfa], m_new[hfa])[0, 1])
        trs.append(float(np.corrcoef(o[tr], m_new[tr])[0, 1]))
        o10s.append(r10); ofas.append(rfa)
        if r10 > b10: w10 += 1
        if rfa > bfa: wfa += 1
    row = {"K": k_car, "tr": round(float(np.mean(trs)), 4),
           "oos_10y": round(float(np.mean(o10s)), 4), "wins_10y": f"{w10}/4",
           "oos_all": round(float(np.mean(ofas)), 4), "wins_all": f"{wfa}/4"}
    causal_k.append(row)
    print(f"  K_car={k_car} | Mean TR={row['tr']:+.4f} | 10y OOS={row['oos_10y']:+.4f} ({row['wins_10y']}) | Full OOS={row['oos_all']:+.4f} ({row['wins_all']})", flush=True)

# 3. Line-by-Line Subband Capture %: K_car=0 vs K_car=2 vs K_car=5!
SUBBANDS = [
    (0.130, "T 0.13"), (0.158, "d 0.16"), (0.226, "P 0.23"), (0.320, "AD 0.32"),
    (0.368, "T 0.37"), (0.422, "D 0.42"), (0.578, "D 0.58"), (0.844, "D/CW 0.84"),
    (1.226, "P 1.23"), (1.422, "D 1.42"), (1.995, "Ssa 2.00"),
    (2.422, "D 2.42"), (2.960, "2.96"),   (3.422, "D 3.42"),
    (4.226, "P 4.23"), (5.368, "T 5.37"),
]

n = len(o2); fs = 12.0; win = np.hanning(n); nfft = 16384
fg = np.fft.rfftfreq(nfft, 1.0 / fs)
nf = 2.0 / (fs * np.sum(win**2))
def psd(x): return nf * np.abs(np.fft.rfft((x - np.mean(x)) * win, n=nfft)) ** 2

Po = psd(o2)
P0, P2, P5 = psd(models_k[0]), psd(models_k[2]), psd(models_k[5])
Pr0, Pr2, Pr5 = psd(o2 - models_k[0]), psd(o2 - models_k[2]), psd(o2 - models_k[5])

print("\n=== PART 3: SUBBAND CAPTURE % ON GUIDED RAW STOCKHOLM (K_car=0 vs K_car=2 vs K_car=5) ===", flush=True)
print(f"{'Subband':<12} | {'K=0 (Base)':>10} | {'K=2 (Ann+Ssa)':>13} | {'K=5 (1..5/yr)':>13}")
sub_table = []
for f0, lbl in SUBBANDS:
    mk = (fg >= f0 - 0.020) & (fg <= f0 + 0.020)
    po_b = max(1e-12, float(np.sum(Po[mk])))
    c0 = round(100.0 * (1.0 - float(np.sum(Pr0[mk])) / po_b), 1)
    c2 = round(100.0 * (1.0 - float(np.sum(Pr2[mk])) / po_b), 1)
    c5 = round(100.0 * (1.0 - float(np.sum(Pr5[mk])) / po_b), 1)
    sub_table.append({"f": f0, "label": lbl, "K0": c0, "K2": c2, "K5": c5})
    print(f"{lbl:<12} | {c0:9.1f}% | {c2:12.1f}% | {c5:12.1f}%", flush=True)

# 4. Plot Before/After Log-Frequency Spectrum + Causal OOS by K_car
def sm5(x): return np.convolve(x, np.ones(5) / 5.0, mode="same")
plt.rcParams.update({"font.size": 9.2, "figure.dpi": 170})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.5, 9.4),
                               gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.30})

mkp = (fg >= 0.08) & (fg <= 5.85)
ax1.loglog(fg[mkp], sm5(Po)[mkp], color="#1f2d3d", lw=1.50, label="Observed Raw Stockholm #78 (non-annual, unfiltered)")
ax1.loglog(fg[mkp], sm5(P0)[mkp], color="#95a5a6", lw=1.10, ls="--", label="Base Guided Model ($K_{\\mathrm{car}}=0$: cliff above 1/yr!)")
ax1.loglog(fg[mkp], sm5(P5)[mkp], color="#e6550d", lw=1.30, alpha=0.92, label="Carrier-Modulated Model ($K_{\\mathrm{car}}=5$: 1..5/yr carriers)")

for k_i, row in enumerate(sub_table):
    f0, lbl, c0, c5 = row["f"], row["label"], row["K0"], row["K5"]
    if f0 < 1.1:
        continue
    mk_b = (fg >= f0 - 0.025) & (fg <= f0 + 0.025)
    pk_v = float(np.max(sm5(Po)[mk_b]))
    col = "#c0392b" if c5 > c0 + 3.0 else "#555555"
    mult = [2.6, 5.8, 12.0][k_i % 3]
    ax1.axvline(f0, color=col, lw=0.7, ls=":", alpha=0.5)
    ax1.scatter([f0], [pk_v], color=col, s=24, zorder=6)
    ax1.annotate(f"{lbl}\n{c0:+.0f}%→{c5:+.0f}%", xy=(f0, pk_v), xytext=(f0, min(pk_v * mult, 2.6e5)),
                 ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.7, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=col, lw=0.75))

ax1.set_xlim(0.08, 5.85)
ax1.set_ylim(2e1, 5.0e5)
ax1.set_xlabel("Frequency $f$ [cycles / yr] (log scale)")
ax1.set_ylabel("Power Spectral Density [mm² / (cyc/yr)]")
ax1.set_title("A. Promoting Super-Annual Satellite Subbands (1.23–5.37 /yr) via Multi-Harmonic Carrier Modulation ($K_{\\mathrm{car}}=5$)",
              fontweight="bold", pad=8)
ax1.grid(True, which="both", ls=":", alpha=0.35)
ax1.legend(loc="lower left", fontsize=8.4, framealpha=0.94)

# Panel B: HO (1960-70) & Strictly Causal 4-Origin CV vs K_car
ks = [r["K"] for r in causal_k]
x = np.arange(len(ks))
w = 0.25
b1 = ax2.bar(x - w, [r["ho"] for r in ho_k_rows], w, color="#8e44ad", label="1960–1970 Holdout")
b2 = ax2.bar(x,     [r["oos_10y"] for r in causal_k], w, color="#2980b9", label="Strictly Causal 10-yr OOS (4 origins)")
b3 = ax2.bar(x + w, [r["oos_all"] for r in causal_k], w, color="#27ae60", label="Strictly Causal Full Future OOS (4 origins)")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + (0.008 if h >= 0 else -0.024),
                 f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.4, fontweight="bold")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([f"$K={k}$\n({2*k} params)" for k in ks])
ax2.set_ylabel("Out-of-Sample Correlation $r$")
ax2.set_ylim(min([r["oos_all"] for r in causal_k] + [r["ho"] for r in ho_k_rows] + [-0.02]) - 0.05,
             max([r["oos_10y"] for r in causal_k] + [r["ho"] for r in ho_k_rows] + [0.20]) + 0.10)
ax2.set_title("B. Out-of-Sample Skill vs. Carrier Modulation Order $K_{\\mathrm{car}}$ (Guided by baltic_3pt_na.dat)", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=3, fontsize=8.3, framealpha=0.95)

out_png = STO_DIR / "stockholm_carrier_mod_audit.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)

# 4b. Check Guide-Envelope (baltic_3pt_na m1) carrier modulation + Super-Annual (f > 1.1 /yr) OOS skill!
def apply_guide_carrier_mod(t, o, m_base, m_guide, tr_mask, k_car, ridge=1e-2, f_base=1.0):
    if k_car == 0:
        return m_base.copy()
    mb = m_base - float(np.mean(m_base[tr_mask]))
    mg = m_guide - float(np.mean(m_guide[tr_mask]))
    cols = [np.ones(len(t)), mb]
    for k in range(1, k_car + 1):
        ph = 2.0 * np.pi * float(k) * f_base * t
        cols.append(mg * np.sin(ph))
        cols.append(mg * np.cos(ph))
    X = np.column_stack(cols)
    lam = np.zeros((X.shape[1], X.shape[1]))
    for j in range(2, X.shape[1]):
        lam[j, j] = ridge * float(np.sum(X[tr_mask, j] ** 2))
    beta = np.linalg.solve(X[tr_mask].T @ X[tr_mask] + lam, X[tr_mask].T @ o[tr_mask])
    return X @ beta

def highpass_1p1(x, fs=12.0, fc=1.1):
    X = np.fft.rfft(x - np.mean(x))
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    X[f < fc] = 0.0
    return np.fft.irfft(X, n=len(x))

p1_ref = json.loads((d_ho / "lt.exe.p.1").read_text())
p2_ref = json.loads((d_ho / "lt.exe.p.2").read_text())
print(f"\n=== PART 4: REFINED annF & GUIDE-ENVELOPE (m1) vs STOCKHOLM (m2) MODULATION + SUPER-ANNUAL (>1.1/yr) SKILL ===")
print(f"  Refined annF: Leg 1 (baltic_3pt_na) = {p1_ref.get('annF', 1.0):.6f}, Leg 2 (stockholm_raw_na) = {p2_ref.get('annF', 1.0):.6f}")

m1_on_t2 = np.interp(t2, t1, m1)
o2_hp = highpass_1p1(o2)
guide_ho = []
for k_car in [0, 1, 2, 3, 4, 5]:
    mg_out = apply_guide_carrier_mod(t2, o2, m2, m1_on_t2, tr2, k_car, ridge=0.01)
    r_ho_g = float(np.corrcoef(o2[ho2], mg_out[ho2])[0, 1])
    hp_m2 = float(np.corrcoef(o2_hp[ho2], highpass_1p1(models_k[k_car])[ho2])[0, 1])
    hp_m1 = float(np.corrcoef(o2_hp[ho2], highpass_1p1(mg_out)[ho2])[0, 1])
    # Causal 4-origin for guide-envelope modulation
    g10s, gfas, hp10s = [], [], []
    for t0 in ORIGINS:
        ca1 = np.loadtxt(c_dirs[t0] / "lte_results.1.csv", delimiter=",")
        ca2 = np.loadtxt(c_dirs[t0] / "lte_results.2.csv", delimiter=",")
        okc1 = (ca1[:, 2] != 0.0) & (ca1[:, 0] >= 1880.0) & (ca1[:, 0] <= 2025.0)
        okc2 = (ca2[:, 2] != 0.0) & (ca2[:, 0] >= 1889.0) & (ca2[:, 0] <= 2024.0)
        tc, mc, oc = ca2[okc2, 0], ca2[okc2, 1], ca2[okc2, 2]
        mgc = np.interp(tc, ca1[okc1, 0], ca1[okc1, 1])
        trc = tc <= float(t0)
        h10c = (tc > float(t0)) & (tc <= float(t0) + 10.0)
        hfac = tc > float(t0)
        mc_g = apply_guide_carrier_mod(tc, oc, mc, mgc, trc, k_car, ridge=0.01)
        g10s.append(float(np.corrcoef(oc[h10c], mc_g[h10c])[0, 1]))
        gfas.append(float(np.corrcoef(oc[hfac], mc_g[hfac])[0, 1]))
        hp10s.append(float(np.corrcoef(highpass_1p1(oc)[h10c], highpass_1p1(mc_g)[h10c])[0, 1]))
    guide_ho.append({"K": k_car, "ho_m1": round(r_ho_g, 4), "oos10_m1": round(float(np.mean(g10s)), 4),
                     "oosall_m1": round(float(np.mean(gfas)), 4), "hp_ho_m2": round(hp_m2, 4),
                     "hp_ho_m1": round(hp_m1, 4), "hp_oos10_m1": round(float(np.mean(hp10s)), 4)})
    print(f"  K={k_car} | m1-env HO={r_ho_g:+.4f} 10yOOS={np.mean(g10s):+.4f} FullOOS={np.mean(gfas):+.4f} | >1.1/yr HO(m2)={hp_m2:+.4f} HO(m1)={hp_m1:+.4f} 10yOOS(m1)={np.mean(hp10s):+.4f}")

(STO_DIR / "carrier_mod_results.json").write_text(json.dumps({
    "ho_k": ho_k_rows, "causal_k": causal_k, "subbands": sub_table, "dlod_ho": round(dlod_ho, 4),
    "guide_env": guide_ho, "annF_leg1": p1_ref.get("annF", 1.0), "annF_leg2": p2_ref.get("annF", 1.0),
}, indent=2) + "\n")
print("Saved:", STO_DIR / "carrier_mod_results.json")
