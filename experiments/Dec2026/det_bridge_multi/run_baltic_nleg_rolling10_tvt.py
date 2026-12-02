#!/usr/bin/env python3
"""Rolling 10-Year Sealed-Test TVT Audit for Baltic MSL N-Leg Fits (1880-2020, 14 Decades):
Compares Leg 1 (baltic_3pt_na.dat) Training CC (~0.70 target) and Sealed 10-Yr Test CC across:
  - BAL1 (N=1):      baltic_3pt_na.dat alone
  - BAL4 (N=4 MSL):  baltic_3pt_na.dat + stockholm.dat + helsinki.dat + warnemunde.dat
  - BAL5 (N=5 +NAO): BAL4 + nao.dat (included ONLY in final recommendation if it beats BAL4 on hold-out!)

Each decade excludes a 20-yr contiguous [10y Sealed Test + 10y Validation] block (100% deterministic, zero MCMC).
Pipeline per decade:
  1. Modest (W5, NM=2, MAXH=30) baseline
  2. 6-sheet deterministic 1D ltep3 scan in {0.02, 0.06, 0.10, 0.14, 0.18, 0.22} (W10, NM=3, MAXH=45)
     -> select winning sheet strictly by Leg 1 Validation CC (zero peeking at Sealed Test!)
  3. Deterministic Stage 2 LM polish (REFINE_ROUNDS=2, REFINE_ITERS=6) on the Val-selected sheet
     to reach ~0.70 Training CC while preserving multi-leg regularization.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_bal_nleg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
BAL4_DIR = ROOT / "Dec2026/baltic_gauges4"
DATA_DIR = ROOT / "Dec2026/data"
OUT_DIR = ROOT / "Dec2026/det_bridge_multi/baltic_nleg_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = BAL4_DIR / "dlod_ref.dat"
SEED_ROOT = BAL4_DIR / "lt.exe.p"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_seed_base = json.loads(SEED_ROOT.read_text())
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

CONFIGS = {
    "BAL1": [
        ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
    ],
    "BAL4": [
        ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
        ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
        ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
        ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
    ],
    "BAL4_NAO": [
        ("baltic_3pt_na.dat", (DATA_DIR / "baltic_3pt_na.dat").resolve()),
        ("stockholm.dat",     BAL4_DIR / "stockholm.dat"),
        ("helsinki.dat",      BAL4_DIR / "helsinki.dat"),
        ("warnemunde.dat",    BAL4_DIR / "warnemunde.dat"),
        ("nao.dat",           (DATA_DIR / "nao.dat").resolve()),
    ],
}

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def make_resp(nlegs, modest=True, single_fn=None):
    maxh = 30 if modest else 45
    nh = '"1 1 1 1 1"' if modest else '"1 1 1 1 1 1 1 1 1 1"'
    nm = 2 if modest else 3
    leg_block = (
        f"LEGS                           1\nLEG_WINDINGS                   FALSE\nCLIMATE_INDEX                  {single_fn}\n"
        if nlegs == 1 else
        f"LEGS                           {nlegs}\nLEG_WINDINGS                   TRUE\nLEG_P                          PARAMS\n"
    )
    return f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {maxh}
NH                             {nh}
NM                             {nm}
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
{leg_block}TIDES                          POLY
POLY_TIER                      Z52
"""


def setup_nleg(d, leg_specs, p_root, p_legs, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    nlegs = len(leg_specs)
    (d / "lt.exe.resp").write_text(make_resp(nlegs, modest=modest, single_fn=leg_specs[0][0] if nlegs == 1 else None))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
        if nlegs > 1:
            (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
            (d / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")


def run_one(d, excl_s, excl_e, rounds, iters):
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE", "TRAIN_START": f"{excl_s:.1f}", "TRAIN_END": f"{excl_e:.1f}",
        "TREND": "TRUE", "ACCEL": "TRUE", "F9": "0",
        "WRIDGE": "0.01", "POLY_N5_RIDGE": "0.5",
        "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters),
        "REFINE_LAM": "0.05", "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "TRUE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def score_leg1(d, nlegs, te_s, te_e, va_s, va_e, ex_s, ex_e):
    csv_p = d / ("lte_results.csv" if nlegs == 1 else "lte_results.1.csv")
    a = np.loadtxt(csv_p, delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
    t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
    tr = (t < ex_s) | (t > ex_e)
    va = (t >= va_s) & (t < va_e)
    te = (t >= te_s) & (t < te_e)
    return (
        round(float(np.corrcoef(o[tr], m[tr])[0, 1]), 4),
        round(float(np.corrcoef(o[va], m[va])[0, 1]), 4),
        round(float(np.corrcoef(o[te], m[te])[0, 1]), 4),
    )


def upgrade_p(p_root_m, p_leg_m, l3):
    p = json.loads(json.dumps(p_root_m))
    for k, v in p_leg_m.items():
        if k not in ("ltep", "harm"):
            p[k] = v
    p["ltep"] = [float(p_leg_m["ltep"][0]), float(p_leg_m["ltep"][1]), float(l3)]
    p["harm"] = list(HI_HARM)
    return p


def process_decade(cfg_name, leg_specs, dec):
    te_s, te_e, va_s, va_e, ex_s, ex_e = dec
    nlegs = len(leg_specs)
    # 1. Modest (W5, NM=2, MAXH=30)
    dm = OUT_DIR / f"{cfg_name}_{te_s}_modest"
    p_m = json.loads(json.dumps(p_seed_base))
    p_m["ltep"] = [float(p_seed_base["ltep"][0]), float(p_seed_base["ltep"][1])]
    p_m["harm"] = list(MOD_HARM)
    setup_nleg(dm, leg_specs, p_m, [p_m] * nlegs, modest=True)
    run_one(dm, ex_s, ex_e, rounds=2, iters=6)
    m_tr, m_va, m_te = score_leg1(dm, nlegs, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 6-sheet deterministic TVT scan (W10, NM=3, MAXH=45)
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [p_r_fit] if nlegs == 1 else [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{cfg_name}_{te_s}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_nleg(ds, leg_specs, pr_h, pl_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        s_tr, s_va, s_te = score_leg1(ds, nlegs, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({"ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te, "dir": ds})

    best_val = max(sheets, key=lambda x: x["val"])

    # 3. Deterministic Stage 2 LM Polish (r=2, iters=6) on Val-selected sheet to push TR toward ~0.70!
    dp = OUT_DIR / f"{cfg_name}_{te_s}_polish"
    src = best_val["dir"]
    p_src_r = json.loads((src / "lt.exe.p").read_text())
    p_src_l = [p_src_r] if nlegs == 1 else [json.loads((src / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    setup_nleg(dp, leg_specs, p_src_r, p_src_l, modest=False)
    run_one(dp, ex_s, ex_e, rounds=2, iters=6)
    p_tr, p_va, p_te = score_leg1(dp, nlegs, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # Also record VAL-early-stopped choice between r=0 (Stage 1) and r=2 (Polished)
    if p_va >= best_val["val"]:
        es_tr, es_va, es_te, es_src = p_tr, p_va, p_te, "polish"
    else:
        es_tr, es_va, es_te, es_src = best_val["tr"], best_val["val"], best_val["test"], "stage1"

    return {
        "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e, "va_s": va_s, "va_e": va_e,
        "modest_tr": m_tr, "modest_val": m_va, "modest_test": m_te,
        "tvt_ltep3": best_val["ltep3"],
        "s1_tr": best_val["tr"], "s1_val": best_val["val"], "s1_test": best_val["test"],
        "pol_tr": p_tr, "pol_val": p_va, "pol_test": p_te,
        "es_tr": es_tr, "es_val": es_va, "es_test": es_te, "es_src": es_src,
    }


all_res = {}
for cfg_name, leg_specs in CONFIGS.items():
    t0 = time.time()
    print(f"\n=== RUNNING {cfg_name} ({len(leg_specs)}-LEG BALTIC ROLLING 10-YR TVT, 14 DECADES, 8 WORKERS) ===", flush=True)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process_decade, cfg_name, leg_specs, d) for d in DECADES]
        for f in futs:
            rows.append(f.result())
    rows.sort(key=lambda r: r["te_s"])
    dt = time.time() - t0
    m_tr  = np.mean([r["modest_tr"]   for r in rows]); m_te  = np.mean([r["modest_test"] for r in rows])
    s1_tr = np.mean([r["s1_tr"]       for r in rows]); s1_te = np.mean([r["s1_test"]     for r in rows])
    po_tr = np.mean([r["pol_tr"]      for r in rows]); po_te = np.mean([r["pol_test"]    for r in rows])
    es_tr = np.mean([r["es_tr"]       for r in rows]); es_te = np.mean([r["es_test"]     for r in rows])
    print(f"  {cfg_name} finished in {dt:.1f}s:", flush=True)
    print(f"    Modest (W5/NM2):   Mean TR={m_tr:+.4f} | Mean Sealed Test={m_te:+.4f} ({sum(r['modest_test']>0 for r in rows)}/14 >0)", flush=True)
    print(f"    TVT Stage 1:       Mean TR={s1_tr:+.4f} | Mean Sealed Test={s1_te:+.4f} ({sum(r['s1_test']>0 for r in rows)}/14 >0)", flush=True)
    print(f"    TVT Polished(r=2): Mean TR={po_tr:+.4f} | Mean Sealed Test={po_te:+.4f} ({sum(r['pol_test']>0 for r in rows)}/14 >0)", flush=True)
    print(f"    TVT Early-Stopped: Mean TR={es_tr:+.4f} | Mean Sealed Test={es_te:+.4f} ({sum(r['es_test']>0 for r in rows)}/14 >0)", flush=True)
    all_res[cfg_name] = rows

print("\n=== SIDE-BY-SIDE SEALED 10-YEAR TEST CC ON `baltic_3pt_na.dat` (LEG 1): BAL1 vs BAL4 (MSL) vs BAL4+NAO ===")
print(f"{'Decade':<10} | {'B1 PolTR':>8} {'B1 PolTE':>8} | {'B4 PolTR':>8} {'B4 PolTE':>8} {'B4 ES_TE':>8} | {'B5 PolTR':>8} {'B5 PolTE':>8} {'B5 ES_TE':>8}")
print("-" * 96)
for r1, r4, r5 in zip(all_res["BAL1"], all_res["BAL4"], all_res["BAL4_NAO"]):
    print(f"{r1['decade']:<10} | {r1['pol_tr']:+8.4f} {r1['pol_test']:+8.4f} | {r4['pol_tr']:+8.4f} {r4['pol_test']:+8.4f} {r4['es_test']:+8.4f} | {r5['pol_tr']:+8.4f} {r5['pol_test']:+8.4f} {r5['es_test']:+8.4f}")
print("-" * 96)
for key, lbl in [("pol_tr", "MEAN TR"), ("pol_test", "MEAN POL TE"), ("es_test", "MEAN ES TE"), ("modest_test", "MEAN MOD TE")]:
    v1 = np.mean([r[key] for r in all_res["BAL1"]])
    v4 = np.mean([r[key] for r in all_res["BAL4"]])
    v5 = np.mean([r[key] for r in all_res["BAL4_NAO"]])
    print(f"{lbl:<12}: BAL1={v1:+.4f} | BAL4(MSL)={v4:+.4f} | BAL4+NAO={v5:+.4f}")

# Bar chart comparison across all 14 decades
plt.rcParams.update({"font.size": 9.1, "figure.dpi": 170})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.8, 7.8), gridspec_kw={"hspace": 0.34})
xs = np.arange(len(DECADES)); w = 0.26
decs = [r["decade"] for r in all_res["BAL1"]]

m1 = np.mean([r["pol_test"] for r in all_res["BAL1"]]); p1 = sum(r["pol_test"]>0 for r in all_res["BAL1"])
m4 = np.mean([r["pol_test"] for r in all_res["BAL4"]]); p4 = sum(r["pol_test"]>0 for r in all_res["BAL4"])
m5 = np.mean([r["pol_test"] for r in all_res["BAL4_NAO"]]); p5 = sum(r["pol_test"]>0 for r in all_res["BAL4_NAO"])
tr1 = np.mean([r["pol_tr"] for r in all_res["BAL1"]])
tr4 = np.mean([r["pol_tr"] for r in all_res["BAL4"]])
tr5 = np.mean([r["pol_tr"] for r in all_res["BAL4_NAO"]])

ax1.bar(xs - w, [r["pol_test"] for r in all_res["BAL1"]], w, color="#95a5a6", label=f"BAL1 (TR={tr1:.3f}, Test={m1:+.3f}, {p1}/14)")
ax1.bar(xs,     [r["pol_test"] for r in all_res["BAL4"]], w, color="#2980b9", label=f"BAL4 MSL (TR={tr4:.3f}, Test={m4:+.3f}, {p4}/14)")
ax1.bar(xs + w, [r["pol_test"] for r in all_res["BAL4_NAO"]], w, color="#8e44ad", label=f"BAL4+NAO (TR={tr5:.3f}, Test={m5:+.3f}, {p5}/14)")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs); ax1.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax1.set_ylabel("Sealed 10-Yr Test $r$")
ax1.set_ylim(-0.45, 0.72)
ax1.set_title("A. TVT Polished (W10/NM3, ~0.70 TR Target) Sealed 10-Year Test on `baltic_3pt_na.dat`", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper center", ncol=3, fontsize=7.9, framealpha=0.95)

e1 = np.mean([r["es_test"] for r in all_res["BAL1"]]); pe1 = sum(r["es_test"]>0 for r in all_res["BAL1"])
e4 = np.mean([r["es_test"] for r in all_res["BAL4"]]); pe4 = sum(r["es_test"]>0 for r in all_res["BAL4"])
e5 = np.mean([r["es_test"] for r in all_res["BAL4_NAO"]]); pe5 = sum(r["es_test"]>0 for r in all_res["BAL4_NAO"])
ax2.bar(xs - w, [r["es_test"] for r in all_res["BAL1"]], w, color="#f39c12", label=f"BAL1 Early-Stop (Test={e1:+.3f}, {pe1}/14)")
ax2.bar(xs,     [r["es_test"] for r in all_res["BAL4"]], w, color="#e6550d", label=f"BAL4 MSL Early-Stop (Test={e4:+.3f}, {pe4}/14)")
ax2.bar(xs + w, [r["es_test"] for r in all_res["BAL4_NAO"]], w, color="#27ae60", label=f"BAL4+NAO Early-Stop (Test={e5:+.3f}, {pe5}/14)")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(xs); ax2.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax2.set_ylabel("Sealed 10-Yr Test $r$")
ax2.set_ylim(-0.45, 0.72)
ax2.set_title("B. TVT Validation-Early-Stopped Sealed 10-Year Test on `baltic_3pt_na.dat`", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=3, fontsize=7.9, framealpha=0.95)

out_png = OUT_DIR / "baltic_nleg_rolling10_tvt.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)

out_json = OUT_DIR / "baltic_nleg_rolling10_tvt.json"
out_json.write_text(json.dumps(all_res, indent=2) + "\n")
print("Saved:", out_json)
