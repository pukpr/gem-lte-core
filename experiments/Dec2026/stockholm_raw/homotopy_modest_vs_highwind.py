#!/usr/bin/env python3
"""Homotopy & Combination Study: Modest-Winding (W5, NM=2, MAXH=30) vs High-Winding dLOD (W10, NM=3, MAXH=45)
on 2-leg Baltic-guided Stockholm (Leg 1 = baltic_3pt_na.dat, Leg 2 = stockholm_raw_na.dat):
  1. Apples-to-apples High-Winding (W10, NM=3, MAXH=45) on 1960-1970 HO + 4 strictly causal origins (1972..2008),
     paired with cached Modest (W5, NM=2, MAXH=30) runs in guided_2leg/.
  2. True continuous parameter-space homotopy lambda in [0, 1] (interpolating ltep[2], windings, and leg params
     directly inside lt.exe TEST_ONLY=TRUE).
  3. Output-space convex blend M(alpha) = (1-alpha)*M_low + alpha*M_high + residual decomposition Delta_M = M_high - M_low
     on BOTH 1960-1970 HO and strictly causal 4-origin CV, plus spectral band decomposition of M_low, M_high, and Delta_M.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_homo")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL_SRC = ROOT / "Dec2026/baltic_gauges4"
STO_DIR = ROOT / "Dec2026/stockholm_raw"
LOW_WORK = STO_DIR / "guided_2leg"
HI_WORK  = STO_DIR / "guided_2leg_highwind"
HOMO_WORK = STO_DIR / "homotopy_path"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
BALTIC_NA = ROOT / "Dec2026/data/baltic_3pt_na.dat"

HI_WORK.mkdir(parents=True, exist_ok=True)
if not (HI_WORK / "dlod3.dat").exists():
    (HI_WORK / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")
HOMO_WORK.mkdir(parents=True, exist_ok=True)
if not (HOMO_WORK / "dlod3.dat").exists():
    (HOMO_WORK / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_root = json.loads((BAL_SRC / "lt.exe.p").read_text())
p_bal  = json.loads((BAL_SRC / "lt.exe.p.1").read_text())
p_sto  = json.loads((BAL_SRC / "lt.exe.p.3").read_text())

RESP_HI = """-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           45
NH                             "1 1 1 1 1 1 1 1 1 1"
NM                             3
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
"""


def seed_hi(p_src):
    p = json.loads(json.dumps(p_root))
    for k, v in p_src.items():
        p[k] = v
    return p


def run_hi_2leg(tag, exclude=True, t_s=1960.0, t_e=1970.0, rounds=3):
    d = HI_WORK / tag
    if (d / "lte_results.1.csv").exists() and (d / "lte_results.2.csv").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "lt.exe").exists():
        (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_SRC / "dlod_ref.dat", d / "dlod_ref.dat")
    shutil.copy2(BALTIC_NA.resolve(), d / "baltic_3pt_na.dat")
    shutil.copy2(STO_DIR / "stockholm_raw_na.dat", d / "stockholm_raw_na.dat")

    (d / "lt.exe.p").write_text(json.dumps(seed_hi(p_bal), indent=2) + "\n")
    (d / "lt.exe.p.1").write_text(json.dumps(seed_hi(p_bal), indent=2) + "\n")
    (d / "lt.exe.p.2").write_text(json.dumps(seed_hi(p_sto), indent=2) + "\n")
    (d / "lt.exe.resp").write_text(RESP_HI)
    (d / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")
    (d / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  stockholm_raw_na.dat\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE" if exclude else "FALSE",
        "TRAIN_START": f"{t_s:.1f}", "TRAIN_END": f"{t_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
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


def load_leg(d, leg, tmin=1880.0, tmax=2025.0):
    a = np.loadtxt(d / f"lte_results.{leg}.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= tmin) & (a[:, 0] <= tmax)
    return a[ok, 0], a[ok, 1], a[ok, 2]


def load_dlod(d):
    dl = np.loadtxt(d / "dlod_compare.csv", delimiter=",", skiprows=1)
    dok = np.isfinite(dl[:, 1]) & np.isfinite(dl[:, 2]) & (dl[:, 0] >= 1962.0)
    return float(np.corrcoef(dl[dok, 1], dl[dok, 2])[0, 1])


# ==============================================================================
# PART 1: High-Winding (W10, NM=3, MAXH=45) 2-leg runs (1960-70 HO + 4 causal origins)
# ==============================================================================
print("=== PART 1: HIGH-WINDING (W10, NM=3, MAXH=45) vs MODEST (W5, NM=2, MAXH=30) ===", flush=True)
d_hi_ho = run_hi_2leg("ho_60_70", exclude=True, t_s=1960.0, t_e=1970.0, rounds=3)
d_lo_ho = LOW_WORK / "ho_60_70"

ORIGINS = [1972, 1984, 1996, 2008]
hi_cdirs = {}
lo_cdirs = {}
for t0 in ORIGINS:
    hi_cdirs[t0] = run_hi_2leg(f"causal_T{t0}", exclude=False, t_s=1880.0, t_e=float(t0), rounds=2)
    lo_cdirs[t0] = LOW_WORK / f"causal_T{t0}"

t1, m1_lo, o1 = load_leg(d_lo_ho, 1, 1880.0, 2025.0)
_,  m1_hi, _  = load_leg(d_hi_ho, 1, 1880.0, 2025.0)
t2, m2_lo, o2 = load_leg(d_lo_ho, 2, 1889.0, 2025.0)
_,  m2_hi, _  = load_leg(d_hi_ho, 2, 1889.0, 2025.0)

tr1 = (t1 < 1960.0) | (t1 > 1970.0); ho1 = (t1 >= 1960.0) & (t1 <= 1970.0)
tr2 = (t2 < 1960.0) | (t2 > 1970.0); ho2 = (t2 >= 1960.0) & (t2 <= 1970.0)

dlod_lo = load_dlod(d_lo_ho)
dlod_hi = load_dlod(d_hi_ho)

print(f"  Leg 1 (baltic_3pt_na):   MODEST TR={np.corrcoef(o1[tr1],m1_lo[tr1])[0,1]:+.4f} HO={np.corrcoef(o1[ho1],m1_lo[ho1])[0,1]:+.4f} | HIGH-W TR={np.corrcoef(o1[tr1],m1_hi[tr1])[0,1]:+.4f} HO={np.corrcoef(o1[ho1],m1_hi[ho1])[0,1]:+.4f}")
print(f"  Leg 2 (stockholm_raw):   MODEST TR={np.corrcoef(o2[tr2],m2_lo[tr2])[0,1]:+.4f} HO={np.corrcoef(o2[ho2],m2_lo[ho2])[0,1]:+.4f} | HIGH-W TR={np.corrcoef(o2[tr2],m2_hi[tr2])[0,1]:+.4f} HO={np.corrcoef(o2[ho2],m2_hi[ho2])[0,1]:+.4f}")
print(f"  dLOD CC:                 MODEST={dlod_lo:+.4f} | HIGH-W={dlod_hi:+.4f}")
print(f"  Model-to-Model Corr r(M_lo, M_hi): Baltic={np.corrcoef(m1_lo,m1_hi)[0,1]:+.4f} (HO={np.corrcoef(m1_lo[ho1],m1_hi[ho1])[0,1]:+.4f}) | Stockholm={np.corrcoef(m2_lo,m2_hi)[0,1]:+.4f} (HO={np.corrcoef(m2_lo[ho2],m2_hi[ho2])[0,1]:+.4f})")

# ==============================================================================
# PART 2: TRUE CONTINUOUS PARAMETER-SPACE HOMOTOPY lambda in [0, 1] inside lt.exe!
# ==============================================================================
print("\n=== PART 2: TRUE PARAMETER-SPACE HOMOTOPY (lambda: 0=Modest -> 1=High-Winding inside lt.exe) ===", flush=True)
p_lo_root = json.loads((d_lo_ho / "lt.exe.p").read_text())
p_hi_root = json.loads((d_hi_ho / "lt.exe.p").read_text())
p_lo_1 = json.loads((d_lo_ho / "lt.exe.p.1").read_text())
p_lo_2 = json.loads((d_lo_ho / "lt.exe.p.2").read_text())
p_hi_1 = json.loads((d_hi_ho / "lt.exe.p.1").read_text())
p_hi_2 = json.loads((d_hi_ho / "lt.exe.p.2").read_text())

SCALAR_KEYS = ["impA", "impB", "besk", "offs", "bg", "delA", "delB", "asym",
               "ann1", "ann2", "sem1", "sem2", "cw1", "cw2", "annF", "IR"]

def interp_p(p_lo, p_hi, lam):
    """Interpolate scalar params + ltep[0..2] + root lpap/lt arrays (if present)
    using p_hi's 10-winding harmonic basis."""
    p = json.loads(json.dumps(p_hi))
    for k in SCALAR_KEYS:
        v0 = float(p_lo.get(k, 1.0 if k == "annF" else 0.0))
        v1 = float(p_hi.get(k, 1.0 if k == "annF" else 0.0))
        p[k] = (1.0 - lam) * v0 + lam * v1
    sgn3 = -1.0 if float(p_hi["ltep"][2]) < 0.0 else 1.0
    lt0 = list(p_lo["ltep"]) + [sgn3 * 0.01]
    lt1 = list(p_hi["ltep"])
    p["ltep"] = [(1.0 - lam) * lt0[i] + lam * lt1[i] for i in range(3)]
    def interp_val(a, b):
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return [interp_val(x, y) for x, y in zip(a, b)]
        return (1.0 - lam) * float(a) + lam * float(b)
    for arr_k in ("lpap", "lt"):
        if arr_k in p_hi and arr_k in p_lo and len(p_hi[arr_k]) == len(p_lo[arr_k]):
            p[arr_k] = interp_val(p_lo[arr_k], p_hi[arr_k])
    return p

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
homo_rows = []
hd = HOMO_WORK / "eval_run"
hd.mkdir(parents=True, exist_ok=True)
if not (hd / "lt.exe").exists():
    (hd / "lt.exe").symlink_to(ENSO_OPT)
shutil.copy2(BAL_SRC / "dlod_ref.dat", hd / "dlod_ref.dat")
shutil.copy2(BALTIC_NA.resolve(), hd / "baltic_3pt_na.dat")
shutil.copy2(STO_DIR / "stockholm_raw_na.dat", hd / "stockholm_raw_na.dat")
(hd / "lt.exe.resp").write_text(RESP_HI)
(hd / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  baltic_3pt_na.dat\n")
(hd / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  stockholm_raw_na.dat\n")

# Copy high-winding winding files and also scale upper-5 windings? Wait: TEST_ONLY solves linear windings OLS on train!
env_h = os.environ.copy()
env_h.update({
    "EXCLUDE": "TRUE", "TRAIN_START": "1960.0", "TRAIN_END": "1970.0",
    "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
    "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
    "MATHIEU_ANN": "TRUE", "REFINE": "FALSE", "TEST_ONLY": "TRUE",
    "NUMBER_OF_PROCESSORS": "8", "TIMEOUT": "0",
})

out_json = STO_DIR / "homotopy_modest_vs_highwind.json"
if "--replot" in os.sys.argv and out_json.exists():
    _c = json.loads(out_json.read_text())
    homo_rows = _c["homo_path"]
else:
    for lam in LAMBDAS:
        pr_l = interp_p(p_lo_root, p_hi_root, lam)
        p1_l = interp_p(p_lo_1, p_hi_1, lam)
        p2_l = interp_p(p_lo_2, p_hi_2, lam)
        (hd / "lt.exe.p").write_text(json.dumps(pr_l, indent=2) + "\n")
        (hd / "lt.exe.p.1").write_text(json.dumps(p1_l, indent=2) + "\n")
        (hd / "lt.exe.p.2").write_text(json.dumps(p2_l, indent=2) + "\n")
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=hd, env=env_h,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        _, m1_l, _ = load_leg(hd, 1, 1880.0, 2025.0)
        _, m2_l, _ = load_leg(hd, 2, 1889.0, 2025.0)
        dl_l = load_dlod(hd)
        row = {
            "lam": lam,
            "bal_tr": round(float(np.corrcoef(o1[tr1], m1_l[tr1])[0, 1]), 4),
            "bal_ho": round(float(np.corrcoef(o1[ho1], m1_l[ho1])[0, 1]), 4),
            "sto_tr": round(float(np.corrcoef(o2[tr2], m2_l[tr2])[0, 1]), 4),
            "sto_ho": round(float(np.corrcoef(o2[ho2], m2_l[ho2])[0, 1]), 4),
            "dlod":   round(dl_l, 4),
            "ltep2_bal": round(p1_l["ltep"][2], 4),
        }
        homo_rows.append(row)
        print(f"  lam={lam:.1f} (ltep2={row['ltep2_bal']:+.4f}) | Baltic TR={row['bal_tr']:+.4f} HO={row['bal_ho']:+.4f} | Sto TR={row['sto_tr']:+.4f} HO={row['sto_ho']:+.4f} | dLOD={row['dlod']:+.4f}", flush=True)

# ==============================================================================
# PART 3: OUTPUT-SPACE CONVEX BLEND M(alpha) = (1-alpha)*M_lo + alpha*M_hi
#         on BOTH 1960-70 HO AND STRICTLY CAUSAL 4-ORIGIN CV!
# ==============================================================================
print("\n=== PART 3: CONVEX BLEND M(alpha) = (1-alpha)*M_low + alpha*M_high (HO + 4-Origin Causal CV) ===", flush=True)
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
blend_rows = []
for alp in ALPHAS:
    # 1960-70 HO
    b1 = (1.0 - alp) * m1_lo + alp * m1_hi
    b2 = (1.0 - alp) * m2_lo + alp * m2_hi
    b1_tr = float(np.corrcoef(o1[tr1], b1[tr1])[0, 1])
    b1_ho = float(np.corrcoef(o1[ho1], b1[ho1])[0, 1])
    b2_tr = float(np.corrcoef(o2[tr2], b2[tr2])[0, 1])
    b2_ho = float(np.corrcoef(o2[ho2], b2[ho2])[0, 1])

    # Strictly causal 4-origin CV (both legs!)
    c1_10, c1_fa, c2_10, c2_fa = [], [], [], []
    for t0 in ORIGINS:
        tc1, ml1, oc1 = load_leg(lo_cdirs[t0], 1, 1880.0, 2024.0)
        _,   mh1, _   = load_leg(hi_cdirs[t0], 1, 1880.0, 2024.0)
        bc1 = (1.0 - alp) * ml1 + alp * mh1
        h10 = (tc1 > t0) & (tc1 <= t0 + 10.0); hfa = tc1 > t0
        c1_10.append(float(np.corrcoef(oc1[h10], bc1[h10])[0, 1]))
        c1_fa.append(float(np.corrcoef(oc1[hfa], bc1[hfa])[0, 1]))

        tc2, ml2, oc2 = load_leg(lo_cdirs[t0], 2, 1889.0, 2024.0)
        _,   mh2, _   = load_leg(hi_cdirs[t0], 2, 1889.0, 2024.0)
        bc2 = (1.0 - alp) * ml2 + alp * mh2
        h10 = (tc2 > t0) & (tc2 <= t0 + 10.0); hfa = tc2 > t0
        c2_10.append(float(np.corrcoef(oc2[h10], bc2[h10])[0, 1]))
        c2_fa.append(float(np.corrcoef(oc2[hfa], bc2[hfa])[0, 1]))

    row = {
        "alpha": alp,
        "bal_tr": round(b1_tr, 4), "bal_ho": round(b1_ho, 4),
        "bal_c10": round(float(np.mean(c1_10)), 4), "bal_cfa": round(float(np.mean(c1_fa)), 4),
        "sto_tr": round(b2_tr, 4), "sto_ho": round(b2_ho, 4),
        "sto_c10": round(float(np.mean(c2_10)), 4), "sto_cfa": round(float(np.mean(c2_fa)), 4),
    }
    blend_rows.append(row)
    print(f"  alpha={alp:.1f} | Baltic: HO={row['bal_ho']:+.4f} 10yOOS={row['bal_c10']:+.4f} FullOOS={row['bal_cfa']:+.4f} | Sto: HO={row['sto_ho']:+.4f} 10yOOS={row['sto_c10']:+.4f} FullOOS={row['sto_cfa']:+.4f}", flush=True)

# ==============================================================================
# PART 4: MECHANISM INSIGHT — WHAT LIVES IN Delta_M = M_high - M_low?
# ==============================================================================
print("\n=== PART 4: WHAT LIVES IN Delta_M = M_high - M_low? (Spectral Band Variance & Correlation) ===", flush=True)
n1 = len(o1); fs = 12.0; win1 = np.hanning(n1); nfft = 16384
fg = np.fft.rfftfreq(nfft, 1.0 / fs)
def psd1(x): return (2.0 / (fs * np.sum(win1**2))) * np.abs(np.fft.rfft((x - np.mean(x)) * win1, n=nfft)) ** 2

dm1 = m1_hi - m1_lo
Po1, Plo1, Phi1, Pdm1 = psd1(o1), psd1(m1_lo), psd1(m1_hi), psd1(dm1)
Pr_lo1, Pr_hi1 = psd1(o1 - m1_lo), psd1(o1 - m1_hi)

BANDS = [
    (0.02, 0.20, "Interannual (5–50y)"),
    (0.20, 0.50, "Sub-annual D/T/P/AD (2–5y)"),
    (0.50, 0.90, "Mid-band + CW (1.1–2y)"),
    (0.90, 1.15, "Annual + AnnF (~1/yr)"),
    (1.15, 2.20, "Super-annual + Ssa (1.2–2.2/yr)"),
    (2.20, 5.80, "High-freq (>2.2/yr)"),
]
band_rows = []
for f_lo, f_hi, lbl in BANDS:
    mk = (fg >= f_lo) & (fg < f_hi)
    po = float(np.sum(Po1[mk]))
    cap_lo = 100.0 * (1.0 - float(np.sum(Pr_lo1[mk])) / max(1e-12, po))
    cap_hi = 100.0 * (1.0 - float(np.sum(Pr_hi1[mk])) / max(1e-12, po))
    dm_share = 100.0 * float(np.sum(Pdm1[mk])) / max(1e-12, float(np.sum(Pdm1)))
    band_rows.append({"band": lbl, "cap_lo": round(cap_lo, 1), "cap_hi": round(cap_hi, 1), "dm_share": round(dm_share, 1)})
    print(f"  {lbl:<32} | Modest Cap={cap_lo:5.1f}% | High-W Cap={cap_hi:5.1f}% | Delta_M Power Share={dm_share:5.1f}%")

# Also check if Delta_M alone correlates with residual (obs - M_low) in TR vs HO vs Causal OOS!
res_lo_tr = o1[tr1] - m1_lo[tr1]; res_lo_ho = o1[ho1] - m1_lo[ho1]
r_dm_tr = float(np.corrcoef(res_lo_tr, dm1[tr1])[0, 1])
r_dm_ho = float(np.corrcoef(res_lo_ho, dm1[ho1])[0, 1])
dm_c10, dm_cfa = [], []
for t0 in ORIGINS:
    tc1, ml1, oc1 = load_leg(lo_cdirs[t0], 1, 1880.0, 2024.0)
    _,   mh1, _   = load_leg(hi_cdirs[t0], 1, 1880.0, 2024.0)
    h10 = (tc1 > t0) & (tc1 <= t0 + 10.0); hfa = tc1 > t0
    dmc = mh1 - ml1
    dm_c10.append(float(np.corrcoef(oc1[h10] - ml1[h10], dmc[h10])[0, 1]))
    dm_cfa.append(float(np.corrcoef(oc1[hfa] - ml1[hfa], dmc[hfa])[0, 1]))
print(f"  Residual Skill r(Obs - M_low, Delta_M) on Baltic: TR={r_dm_tr:+.4f} | 1960-70 HO={r_dm_ho:+.4f} | Causal 10yOOS={np.mean(dm_c10):+.4f} | Causal FullOOS={np.mean(dm_cfa):+.4f}")

# ==============================================================================
# PART 5: 3-PANEL PUBLICATION FIGURE
# ==============================================================================
plt.rcParams.update({"font.size": 9.0, "figure.dpi": 170})
fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), gridspec_kw={"wspace": 0.42})

# Panel A: True Parameter-Space Homotopy (lambda: 0=Modest -> 1=High-Winding)
ax = axes[0]
lams = [r["lam"] for r in homo_rows]
ax.plot(lams, [r["dlod"] for r in homo_rows], "d-", color="#2c3e50", lw=1.7, ms=4.5, label="dLOD CC (smooth!)")
ax.plot(lams, [r["bal_tr"] for r in homo_rows], "o-", color="#1f77b4", lw=1.8, label="Baltic TR")
ax.plot(lams, [r["bal_ho"] for r in homo_rows], "s--", color="#1f77b4", lw=1.6, label="Baltic 1960–70 HO")
ax.plot(lams, [r["sto_tr"] for r in homo_rows], "o-", color="#e6550d", lw=1.8, label="Stockholm RawNA TR")
ax.plot(lams, [r["sto_ho"] for r in homo_rows], "s--", color="#e6550d", lw=1.6, label="Stockholm 1960–70 HO")
ax.axhline(0.0, color="#333333", lw=0.7)
ax.set_xlabel("Parameter Homotopy $\\lambda$ (0 = Modest $W5/NM2$, 1 = High-W $W10/NM3$)")
ax.set_ylabel("Correlation $r$")
ax.set_title("A. Continuous Parameter-Space Homotopy", fontweight="bold")
ax.set_ylim(-0.34, 1.03)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.72), fontsize=7.3, framealpha=0.94)

# Panel B: Output-Space Convex Blend M(alpha) = (1-alpha) M_low + alpha M_high (100% Leak-Free 1960-70 HO + TR)
ax = axes[1]
alps = [r["alpha"] for r in blend_rows]
ax.plot(alps, [r["bal_tr"] for r in blend_rows], "o-", color="#1f77b4", lw=1.6, alpha=0.55, label="Baltic TR")
ax.plot(alps, [r["bal_ho"] for r in blend_rows], "s-", color="#1f77b4", lw=2.1, label="Baltic 1960–70 HO (peaks $\\alpha=0.6$)")
ax.plot(alps, [r["sto_tr"] for r in blend_rows], "o-", color="#e6550d", lw=1.6, alpha=0.55, label="Stockholm RawNA TR")
ax.plot(alps, [r["sto_ho"] for r in blend_rows], "s-", color="#e6550d", lw=2.1, label="Stockholm 1960–70 HO (peaks $\\alpha=0.0$)")
ax.axhline(0.0, color="#333333", lw=0.7)
ax.set_xlabel("Blend Weight $\\alpha$ in $(1-\\alpha)M_{\\mathrm{modest}} + \\alpha M_{\\mathrm{highW}}$")
ax.set_ylabel("Correlation $r$")
ax.set_title("B. Output-Space Convex Blend (Leak-Free 1960–70 HO)", fontweight="bold")
ax.set_ylim(-0.14, 0.78)
ax.grid(ls=":", alpha=0.45)
ax.legend(loc="center right", fontsize=7.4, framealpha=0.94)

# Panel C: Spectral Band Capture (Modest vs High-Winding) + Delta_M Power Share
ax = axes[2]
y = np.arange(len(band_rows))
h = 0.27
short_lbls = [
    "Interannual\n(5–50 yr)",
    "Sub-annual\nD/T/P/AD",
    "Mid-band\n+ CW",
    "Annual\n+ AnnF",
    "Super-annual\n+ Ssa",
    "High-freq\n(>2.2 /yr)",
]
ax.barh(y + h, [r["cap_lo"] for r in band_rows], h, color="#3498db", label="Modest (W5, NM=2) Capture %")
ax.barh(y,     [r["cap_hi"] for r in band_rows], h, color="#c0392b", label="High-W (W10, NM=3) Capture %")
ax.barh(y - h, [r["dm_share"] for r in band_rows], h, color="#f39c12", alpha=0.85, label="$\\Delta M$ Power Share %")
ax.set_yticks(y)
ax.set_yticklabels(short_lbls, fontsize=8.0)
ax.invert_yaxis()
ax.set_xlabel("Percentage (%)")
ax.set_title("C. Where High-Winding Adds Power ($\\Delta M$)", fontweight="bold")
ax.grid(axis="x", ls=":", alpha=0.45)
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

out_png = STO_DIR / "homotopy_modest_vs_highwind.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)

out_json = STO_DIR / "homotopy_modest_vs_highwind.json"
out_json.write_text(json.dumps({
    "homo_path": homo_rows, "blend_curve": blend_rows, "band_decomp": band_rows,
    "dlod_lo": round(dlod_lo, 4), "dlod_hi": round(dlod_hi, 4),
    "delta_m_skill": {
        "tr": round(r_dm_tr, 4), "ho": round(r_dm_ho, 4),
        "c10": round(float(np.mean(dm_c10)), 4), "cfa": round(float(np.mean(dm_cfa)), 4),
    },
}, indent=2) + "\n")
print("Saved:", out_json)
