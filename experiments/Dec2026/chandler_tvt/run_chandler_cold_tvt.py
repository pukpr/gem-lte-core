#!/usr/bin/env python3
"""100% Cold-Seeded, Zero-Crutch (cw1=0) Rolling 10-Year Sealed-Test TVT Audit on
IERS EOP 14 C04 Polar Motion (`PM2`: m1, m2) & Deconvolved Liouville Excitation (`EXC2`: psi1, psi2),
1962-2026 (6 non-overlapping 10-year sealed decades: 1965-2025).

Tests the exact ecliptic annual-comb + strict 27.21222 d draconic (m=0) forcing hypothesis:
  - DRAC_ONLY: ONLY 27.212221 d (3.0) & 13.606110 d (0.2) active, all other lpap = 0.0, cw1 = 0.0
  - DRAC_SAT:  DRAC_ONLY + neutral 0.10 lunar satellites (sidereal 27.32 d, anomalistic 27.55 d,
               synodic 29.53 d, nodal 6793.5 d, perigee 3232.6 d), all phases = 0.0, cw1 = 0.0
  - HARM_ANN:  Baseline Annual (1/yr + 2/yr) only, fitted outside the 15-yr excluded block
  - HARM_CW:   Baseline Annual + fixed-phase 0.8440/yr sinusoid, fitted outside the 15-yr excluded block

Scores BOTH full correlation `r` AND annual-removed (pure CW + satellite band) `r_noann`!
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/chandler_tvt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"
SRC_QBO9 = ROOT / "Oct2026_generator/legs/qbo9_kit_era_ex2015_2021"
BASE_P = json.loads((SRC_QBO9 / "result.p").read_text())

OUT_DIR.mkdir(parents=True, exist_ok=True)
if not (OUT_DIR / "dlod3.dat").exists():
    (OUT_DIR / "dlod3.dat").symlink_to(ROOT / "Dec2026/dlod3.dat")

TARGETS = {
    "PM2":  [("M1", "pm_m1.dat"),  ("M2", "pm_m2.dat")],
    "EXC2": [("P1", "exc_p1.dat"), ("P2", "exc_p2.dat")],
}

CANDIDATES = [
    ("M1_imp",  -0.80, [2],            -0.82, -0.42, +1.00),
    ("M3_neut", -0.11, [16, 23],       -0.50, -0.40, +0.50),
    ("M3_imp",  -0.11, [16, 23],       -0.82, -0.42, +1.00),
    ("M4_imp",  -0.11, [2, 9, 16, 23], -0.82, -0.42, +1.00),
]

WINDOWS = [
    (1965, 1975, 1975, 1980, 1965, 1980),
    (1975, 1985, 1985, 1990, 1975, 1990),
    (1985, 1995, 1995, 2000, 1985, 2000),
    (1995, 2005, 2005, 2010, 1995, 2010),
    (2005, 2015, 2015, 2020, 2005, 2020),
    (2015, 2025, 2010, 2015, 2010, 2025),
]

SAT_PERIODS = [27.321661554, 27.554549886, 29.530588853, 13.660830777, 14.765327342, 6793.4765, 3232.6054]


def make_cold_p(mode, ltep_v, hlist, delA, delB, asym):
    p = json.loads(json.dumps(BASE_P))
    for k in ["offs", "impC", "ann1", "ann2", "sem1", "sem2", "cw1", "cw2",
              "year", "ma", "mp", "shfT", "init", "ztilt", "ssaA", "ssaP", "mb"]:
        if k in p:
            p[k] = 0.0
    p["bg"] = 0.1
    p["impA"] = 0.25
    p["impB"] = 0.25
    p["delA"] = delA
    p["delB"] = delB
    p["asym"] = asym
    p["IR"] = 0.75
    p["rho"] = 1.0
    p["ztau"] = 1.0
    p["zdist"] = 1.0
    for row in p["lpap"]:
        per = abs(row[0])
        if abs(per - 27.212220815) < 1e-3:
            row[1] = 3.0; row[2] = 0.0
        elif abs(per - 13.6061104075) < 1e-3:
            row[1] = 0.2; row[2] = 0.0
        elif mode == "DRAC_SAT" and any(abs(per - sp) < 0.05 for sp in SAT_PERIODS):
            row[1] = 0.1; row[2] = 0.0
        else:
            row[1] = 0.0; row[2] = 0.0
    p["ltep"] = [ltep_v]
    p["harm"] = [float(h) for h in hlist]
    return p


def strip_annual(t, y, tr_mask):
    """Fit 1/yr + 2/yr + linear trend ONLY on tr_mask and subtract from full series."""
    X = np.column_stack([
        np.ones_like(t), t - t.mean(),
        np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
        np.cos(4 * np.pi * t), np.sin(4 * np.pi * t),
    ])
    beta, *_ = np.linalg.lstsq(X[tr_mask], y[tr_mask], rcond=None)
    return y - X @ beta, X @ beta


def corr(a, b):
    if len(a) < 6 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def eval_dir(d, win):
    te_s, te_e, va_s, va_e, ex_s, ex_e = win
    tr_l, va_l, te_l, tr_na, va_na, te_na = [], [], [], [], [], []
    for leg in (1, 2):
        a = np.loadtxt(d / f"lte_results.{leg}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 2])
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < ex_s) | (t >= ex_e)
        va = (t >= va_s) & (t < va_e)
        te = (t >= te_s) & (t < te_e)
        tr_l.append(corr(o[tr], m[tr])); va_l.append(corr(o[va], m[va])); te_l.append(corr(o[te], m[te]))
        o_na, _ = strip_annual(t, o, tr)
        m_na, _ = strip_annual(t, m, tr)
        tr_na.append(corr(o_na[tr], m_na[tr])); va_na.append(corr(o_na[va], m_na[va])); te_na.append(corr(o_na[te], m_na[te]))
    return {
        "tr": round(float(np.mean(tr_l)), 4), "va": round(float(np.mean(va_l)), 4), "te": round(float(np.mean(te_l)), 4),
        "tr_noann": round(float(np.mean(tr_na)), 4), "va_noann": round(float(np.mean(va_na)), 4), "te_noann": round(float(np.mean(te_na)), 4),
    }


def run_job(args):
    tname, mode, win, cand = args
    te_s, te_e, va_s, va_e, ex_s, ex_e = win
    cname, ltep_v, hlist, da, db, asy = cand
    d = OUT_DIR / f"{tname}_{mode}_{te_s}_{cname}"
    csv1 = d / "lte_results.1.csv"
    if not (csv1.exists() and csv1.stat().st_size > 15000):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / "lt.exe").symlink_to(ENSO_OPT)
        leg_specs = TARGETS[tname]
        for idx, (_, fn) in enumerate(leg_specs, 1):
            shutil.copy2(OUT_DIR / fn, d / fn)
            (d / f"lt.exe.resp.{idx}").write_text(f"CLIMATE_INDEX                  {fn}\nSAMPLING                       12.0\n")
        nh_str = " ".join(["1"] * len(hlist))
        (d / "lt.exe.resp").write_text(
            f"FSTART                         0.01\n"
            f"FLIP                           0.01\n"
            f"FILTER                         0.0\n"
            f"SPREAD_MIN                     0.000001\n"
            f"SPREAD_MAX                     0.25\n"
            f"MAXH                           24\n"
            f'NH                             "{nh_str}"\n'
            f"NM                             1\n"
            f"YEAR                           0.00405305\n"
            f"-LOCKF                         TRUE\n"
            f"UNCOMPENSATED                  TRUE\n"
            f"LEGS                           2\n"
            f"SELECT_TOP                     3\n"
            f"IMPULSE_EXACT                  TRUE\n"
            f"INIT_DATE                      1962.0\n"
            f"IDATE                          1962.0\n"
            f"STRICT_IDATE                   TRUE\n"
        )
        (d / "lt.exe.p").write_text(json.dumps(make_cold_p(mode, ltep_v, hlist, da, db, asy), indent=2) + "\n")
        env = os.environ.copy()
        env.update({
            "DLOD_REF": "TRUE", "EXCLUDE": "true",
            "TRAIN_START": str(ex_s), "TRAIN_END": str(ex_e),
            "F9": "1", "LOCKA": "FALSE", "LOCKT": "FALSE",
            "METRIC": "CC", "TREND": "true", "ACCEL": "FALSE",
            "TIDE_LEGACY": "FALSE", "NUMBER_OF_PROCESSORS": "1",
            "TIMEOUT": "0", "TEST_ONLY": "FALSE",
            "REFINE": "TRUE", "REFINE_ANCHOR_SEED": "TRUE",
            "REFINE_HOMOTOPY": "TRUE", "REFINE_LAM": "0.50",
            "REFINE_ITERS": "80", "REFINE_STAGE1": "0",
        })
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        env_e = env.copy(); env_e["REFINE"] = "FALSE"; env_e["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return tname, mode, te_s, cname, eval_dir(d, win)


def harmonic_baselines(tname, win):
    te_s, te_e, va_s, va_e, ex_s, ex_e = win
    ann_te, cw_te, cw_te_na = [], [], []
    for _, fn in TARGETS[tname]:
        a = np.loadtxt(OUT_DIR / fn)
        t, y = a[:, 0], a[:, 1]
        tr = (t < ex_s) | (t >= ex_e)
        te = (t >= te_s) & (t < te_e)
        y_na, y_ann = strip_annual(t, y, tr)
        ann_te.append(corr(y[te], y_ann[te]))
        # Fit Annual + fixed 0.8440/yr sinusoid strictly on training
        Xcw = np.column_stack([
            np.ones_like(t), t - t.mean(),
            np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
            np.cos(4 * np.pi * t), np.sin(4 * np.pi * t),
            np.cos(2 * np.pi * 0.8440 * t), np.sin(2 * np.pi * 0.8440 * t),
        ])
        b, *_ = np.linalg.lstsq(Xcw[tr], y[tr], rcond=None)
        yhat = Xcw @ b
        cw_te.append(corr(y[te], yhat[te]))
        yhat_na, _ = strip_annual(t, yhat, tr)
        cw_te_na.append(corr(y_na[te], yhat_na[te]))
    return round(float(np.mean(ann_te)), 4), round(float(np.mean(cw_te)), 4), round(float(np.mean(cw_te_na)), 4)


if __name__ == "__main__":
    t0 = time.time()
    jobs = [
        (tn, mode, win, cand)
        for tn in ("PM2", "EXC2")
        for mode in ("DRAC_ONLY", "DRAC_SAT")
        for win in WINDOWS
        for cand in CANDIDATES
    ]
    print(f"=== 100% COLD-SEED CHANDLER WOBBLE ROLLING TVT: {len(jobs)} runs (14 workers, cw1=0) ===", flush=True)
    res_map = {tn: {m: {w[0]: {} for w in WINDOWS} for m in ("DRAC_ONLY", "DRAC_SAT")} for tn in ("PM2", "EXC2")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for tn, mode, yr, cn, sc in ex.map(run_job, jobs):
            res_map[tn][mode][yr][cn] = sc
    print(f"Finished {len(jobs)} runs in {time.time() - t0:.1f}s\n", flush=True)

    summary = {}
    for tn in ("PM2", "EXC2"):
        summary[tn] = {}
        # Baselines
        b_ann, b_cw, b_cw_na = [], [], []
        for win in WINDOWS:
            a_t, c_t, c_na = harmonic_baselines(tn, win)
            b_ann.append(a_t); b_cw.append(c_t); b_cw_na.append(c_na)
        summary[tn]["baselines"] = {"ann_te": b_ann, "cw_te": b_cw, "cw_te_noann": b_cw_na}
        print(f"================ TARGET: {tn} (6 Decades, 1965-2025) ================")
        print(f"  [Baseline] HARM_ANN (1/yr+2/yr only)    : Full TE={np.mean(b_ann):+.4f} | NoAnn TE= 0.0000")
        print(f"  [Baseline] HARM_CW  (Ann+0.8440/yr sin) : Full TE={np.mean(b_cw):+.4f} ({sum(v>0 for v in b_cw)}/6) | NoAnn TE={np.mean(b_cw_na):+.4f} ({sum(v>0 for v in b_cw_na)}/6)")

        for mode in ("DRAC_ONLY", "DRAC_SAT"):
            rows = []
            for win in WINDOWS:
                yr = win[0]
                cands = res_map[tn][mode][yr]
                best_c = max(cands.keys(), key=lambda k: cands[k]["va_noann"])
                rows.append({"window": f"{win[0]}-{win[1]}", "te_s": yr, "cands": cands, "tvt_cand": best_c, "tvt": cands[best_c]})
            summary[tn][mode] = rows
            print(f"\n  --- {mode} (100% Cold Seed, cw1=0 — NO 0.844/yr sinusoid!) ---")
            for cn in [c[0] for c in CANDIDATES] + ["TVT_VAL"]:
                if cn == "TVT_VAL":
                    sub = [r["tvt"] for r in rows]
                else:
                    sub = [r["cands"][cn] for r in rows]
                print(f"    {cn:<10} | TR={np.mean([x['tr'] for x in sub]):+.4f} | Full TE={np.mean([x['te'] for x in sub]):+.4f} ({sum(x['te']>0 for x in sub)}/6) | "
                      f"NoAnn TR={np.mean([x['tr_noann'] for x in sub]):+.4f} | NoAnn TE={np.mean([x['te_noann'] for x in sub]):+.4f} ({sum(x['te_noann']>0 for x in sub)}/6)")
            print("    Per-decade NoAnn TE (TVT_VAL vs HARM_CW):")
            for r, cna in zip(rows, b_cw_na):
                print(f"      {r['window']}: {mode}({r['tvt_cand']:<7})={r['tvt']['te_noann']:+.4f} (Full={r['tvt']['te']:+.4f}) | HARM_CW={cna:+.4f}")
        print()

    out_json = OUT_DIR / "chandler_cold_tvt.json"
    out_json.write_text(json.dumps({"wall_time_s": round(time.time() - t0, 1), "summary": summary}, indent=2) + "\n")
    print(f"Saved: {out_json}", flush=True)
