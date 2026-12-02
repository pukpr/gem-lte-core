#!/usr/bin/env python3
"""Rolling 10-Year Sealed-Test TVT Audit for Multi-Variant NAO N-Leg Fits (1880-2020, 14 Decades):
Compares Leg 1 (nao.dat) Sealed 10-Yr Test CC across:
  - N=1 (cached): nao.dat alone
  - N=3 (NAO-3):  nao.dat + nao_gib.dat + azores_reykjavik.dat
  - N=6 (NAO-6):  nao.dat + nao_gib.dat + azores_reykjavik.dat + azores.dat + gibraltar.dat + reykjavik.dat

Each decade excludes a 20-yr contiguous [Test 10y + Val 10y] block (100% deterministic, zero MCMC).
TVT selects ltep3 in {0.02, 0.06, 0.10, 0.14, 0.18, 0.22} strictly by Leg 1 Val CC (zero peeking at Sealed Test!).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nao_nleg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
NAO_FAM = ROOT / "Oct2026_generator/legs/nao_family/data"
DATA_NAO_DEC = (ROOT / "Dec2026/data/nao.dat").resolve()
CACHE_1LEG = ROOT / "Dec2026/det_bridge_multi/nao_rolling10_tvt/nao_rolling10_tvt.json"
OUT_DIR = ROOT / "Dec2026/det_bridge_multi/nao_nleg_rolling10_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
DLOD_REF = ROOT / "Dec2026/baltic_070_poly_mathieu/dlod_ref.dat"
SEED_ROOT = ROOT / "Dec2026/baltic_070_poly_mathieu/lt.exe.p"

if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)
(OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

p_seed_base = json.loads(SEED_ROOT.read_text())
MOD_HARM = [4.0, 9.0, 15.0, 21.0, 27.0]
HI_HARM  = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
GRID_POS = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]  # 6 sheets spanning [0.02..0.22]

CONFIGS = {
    "NAO3": [
        ("nao.dat", DATA_NAO_DEC),
        ("nao_gib.dat", NAO_FAM / "nao_gib.dat"),
        ("azores_reykjavik.dat", NAO_FAM / "azores_reykjavik.dat"),
    ],
    "NAO6": [
        ("nao.dat", DATA_NAO_DEC),
        ("nao_gib.dat", NAO_FAM / "nao_gib.dat"),
        ("azores_reykjavik.dat", NAO_FAM / "azores_reykjavik.dat"),
        ("azores.dat", NAO_FAM / "azores.dat"),
        ("gibraltar.dat", NAO_FAM / "gibraltar.dat"),
        ("reykjavik.dat", NAO_FAM / "reykjavik.dat"),
    ],
}

DECADES = []
for y in range(1880, 2020, 10):
    if y < 2010:
        DECADES.append((y, y + 10, y + 10, y + 20, y, y + 20))
    else:
        DECADES.append((2010, 2020, 2000, 2010, 2000, 2020))


def make_resp(nlegs, modest=True):
    maxh = 30 if modest else 45
    nh = '"1 1 1 1 1"' if modest else '"1 1 1 1 1 1 1 1 1 1"'
    nm = 2 if modest else 3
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
LEGS                           {nlegs}
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          POLY
POLY_TIER                      Z52
"""


def setup_nleg(d, leg_specs, p_root, p_legs, modest=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(DLOD_REF, d / "dlod_ref.dat")
    (d / "lt.exe.resp").write_text(make_resp(len(leg_specs), modest=modest))
    (d / "lt.exe.p").write_text(json.dumps(p_root, indent=2) + "\n")
    for i, ((fn, src), pl) in enumerate(zip(leg_specs, p_legs), 1):
        shutil.copy2(src, d / fn)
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


def score_leg1(d, te_s, te_e, va_s, va_e, ex_s, ex_e):
    a = np.loadtxt(d / "lte_results.1.csv", delimiter=",")
    ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2024.0)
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
    m_tr, m_va, m_te = score_leg1(dm, te_s, te_e, va_s, va_e, ex_s, ex_e)

    # 2. 6-sheet TVT scan (W10, NM=3, MAXH=45)
    p_r_fit = json.loads((dm / "lt.exe.p").read_text())
    p_l_fits = [json.loads((dm / f"lt.exe.p.{i}").read_text()) for i in range(1, nlegs + 1)]
    sheets = []
    for l3 in GRID_POS:
        ds = OUT_DIR / f"{cfg_name}_{te_s}_s_{l3:.2f}"
        pr_h = upgrade_p(p_r_fit, p_l_fits[0], l3)
        pl_h = [upgrade_p(p_r_fit, pl, l3) for pl in p_l_fits]
        setup_nleg(ds, leg_specs, pr_h, pl_h, modest=False)
        run_one(ds, ex_s, ex_e, rounds=1, iters=2)
        s_tr, s_va, s_te = score_leg1(ds, te_s, te_e, va_s, va_e, ex_s, ex_e)
        sheets.append({"ltep3": l3, "tr": s_tr, "val": s_va, "test": s_te})

    best_val = max(sheets, key=lambda x: x["val"])
    return {
        "decade": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e,
        "modest_test": m_te, "modest_val": m_va,
        "tvt_ltep3": best_val["ltep3"], "tvt_val": best_val["val"], "tvt_test": best_val["test"],
        "ens_test": round(float(np.mean([x["test"] for x in sheets])), 4),
    }


c1 = json.loads(CACHE_1LEG.read_text())["decades"]
all_res = {"NAO1": c1}

for cfg_name, leg_specs in CONFIGS.items():
    t0 = time.time()
    print(f"\n=== RUNNING {cfg_name} ({len(leg_specs)}-LEG ROLLING 10-YR TVT, 14 DECADES, 8 WORKERS) ===", flush=True)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process_decade, cfg_name, leg_specs, d) for d in DECADES]
        for f in futs:
            rows.append(f.result())
    rows.sort(key=lambda r: r["te_s"])
    dt = time.time() - t0
    m_mean = float(np.mean([r["modest_test"] for r in rows]))
    t_mean = float(np.mean([r["tvt_test"]    for r in rows]))
    e_mean = float(np.mean([r["ens_test"]    for r in rows]))
    m_pos  = sum(1 for r in rows if r["modest_test"] > 0.0)
    t_pos  = sum(1 for r in rows if r["tvt_test"] > 0.0)
    print(f"  {cfg_name} finished in {dt:.1f}s | Modest={m_mean:+.4f} ({m_pos}/14) | TVT={t_mean:+.4f} ({t_pos}/14) | Ens={e_mean:+.4f}", flush=True)
    all_res[cfg_name] = rows

# Print Side-by-Side Comparison Table (NAO-1 vs NAO-3 vs NAO-6)
print("\n=== SIDE-BY-SIDE SEALED 10-YEAR TEST CC ON `nao.dat` (LEG 1): N=1 vs N=3 vs N=6 ===")
print(f"{'Decade':<10} | {'N=1 Mod':>8} {'N=1 TVT':>8} | {'N=3 Mod':>8} {'N=3 TVT':>8} | {'N=6 Mod':>8} {'N=6 TVT':>8}")
print("-" * 74)
for r1, r3, r6 in zip(all_res["NAO1"], all_res["NAO3"], all_res["NAO6"]):
    print(f"{r1['decade']:<10} | {r1['modest_test']:+8.4f} {r1['tvt_test']:+8.4f} | {r3['modest_test']:+8.4f} {r3['tvt_test']:+8.4f} | {r6['modest_test']:+8.4f} {r6['tvt_test']:+8.4f}")
print("-" * 74)
for lbl, k in [("MEAN (14 dec)", None)]:
    m1 = np.mean([r["modest_test"] for r in all_res["NAO1"]]); t1 = np.mean([r["tvt_test"] for r in all_res["NAO1"]])
    m3 = np.mean([r["modest_test"] for r in all_res["NAO3"]]); t3 = np.mean([r["tvt_test"] for r in all_res["NAO3"]])
    m6 = np.mean([r["modest_test"] for r in all_res["NAO6"]]); t6 = np.mean([r["tvt_test"] for r in all_res["NAO6"]])
    print(f"{'MEAN':<10} | {m1:+8.4f} {t1:+8.4f} | {m3:+8.4f} {t3:+8.4f} | {m6:+8.4f} {t6:+8.4f}")
    p1m = sum(r["modest_test"]>0 for r in all_res["NAO1"]); p1t = sum(r["tvt_test"]>0 for r in all_res["NAO1"])
    p3m = sum(r["modest_test"]>0 for r in all_res["NAO3"]); p3t = sum(r["tvt_test"]>0 for r in all_res["NAO3"])
    p6m = sum(r["modest_test"]>0 for r in all_res["NAO6"]); p6t = sum(r["tvt_test"]>0 for r in all_res["NAO6"])
    print(f"{'POS (/14)':<10} | {p1m:5d}/14 {p1t:5d}/14 | {p3m:5d}/14 {p3t:5d}/14 | {p6m:5d}/14 {p6t:5d}/14")

# Publication Figure comparing N=1 vs N=3 vs N=6
plt.rcParams.update({"font.size": 9.2, "figure.dpi": 170})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.8, 7.8), gridspec_kw={"height_ratios": [1.1, 1.1], "hspace": 0.34})
xs = np.arange(len(DECADES))
w = 0.26
decs = [r["decade"] for r in all_res["NAO1"]]

ax1.bar(xs - w, [r["modest_test"] for r in all_res["NAO1"]], w, color="#95a5a6", label=f"N=1 Modest (Mean={m1:+.3f}, {p1m}/14)")
ax1.bar(xs,     [r["modest_test"] for r in all_res["NAO3"]], w, color="#3498db", label=f"N=3 NAO-Variants Modest (Mean={m3:+.3f}, {p3m}/14)")
ax1.bar(xs + w, [r["modest_test"] for r in all_res["NAO6"]], w, color="#1f4e78", label=f"N=6 NAO-Dipole Modest (Mean={m6:+.3f}, {p6m}/14)")
ax1.axhline(0.0, color="#222222", lw=0.8)
ax1.set_xticks(xs); ax1.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax1.set_ylabel("Sealed 10-Yr Test $r$ (`nao.dat`)")
ax1.set_ylim(-0.48, 0.72)
ax1.set_title("A. Modest (W5, NM=2) Rolling 10-Year Sealed Test: N=1 vs N=3 vs N=6 NAO Variants", fontweight="bold")
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

ax2.bar(xs - w, [r["tvt_test"] for r in all_res["NAO1"]], w, color="#f39c12", label=f"N=1 TVT (Mean={t1:+.3f}, {p1t}/14)")
ax2.bar(xs,     [r["tvt_test"] for r in all_res["NAO3"]], w, color="#e6550d", label=f"N=3 NAO-Variants TVT (Mean={t3:+.3f}, {p3t}/14)")
ax2.bar(xs + w, [r["tvt_test"] for r in all_res["NAO6"]], w, color="#8e44ad", label=f"N=6 NAO-Dipole TVT (Mean={t6:+.3f}, {p6t}/14)")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(xs); ax2.set_xticklabels(decs, rotation=28, ha="right", fontsize=8.3)
ax2.set_ylabel("Sealed 10-Yr Test $r$ (`nao.dat`)")
ax2.set_ylim(-0.48, 0.72)
ax2.set_title("B. TVT-Selected (W10, NM=3) Rolling 10-Year Sealed Test: N=1 vs N=3 vs N=6 NAO Variants", fontweight="bold")
ax2.grid(axis="y", ls=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

out_png = OUT_DIR / "nao_nleg_rolling10_tvt.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
plt.close(fig)
print("\nSaved:", out_png)

out_json = OUT_DIR / "nao_nleg_rolling10_tvt.json"
out_json.write_text(json.dumps(all_res, indent=2) + "\n")
print("Saved:", out_json)
