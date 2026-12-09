#!/usr/bin/env python3
"""
9-Leg Indo-Pacific Co-Fit with Native REFINE_MEEUS=TRUE + Homotopy
==================================================================
Legs (9):
  1. NINO4   (nino4_1882.dat)
  2. NINO3.4 (nino34_1882.dat)
  3. NINO3   (nino3_1882.dat)
  4. NINO1+2 (nino12_1882.dat)
  5. PDO     (pdo.dat)
  6. Darwin  (darwin.dat)
  7. Tahiti  (tahiti.dat)
  8. IODE    (iode.dat)
  9. IODW    (iodw.dat)

Train: 1882-2000 | Forward Holdout: 2000-end (2022/2023/2026) | F9 = -1 (monthly)
Compares Frozen vs REFINE_MEEUS=TRUE + REFINE_HOMOTOPY=TRUE for both
TIDES=MEEUS_MAIN (39 constants) and TIDES=MEEUS_R3 (38 constants).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/indopac9_meeus_main"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"
R3_SRC = EXP / "Dec2026/ninox_comprehensive_val/P4_MEEUS_R3_NM2"

LEG_FILES = [
    ("NINO4",   MAIN_SRC / "nino4_1882.dat",  "nino4_1882.dat"),
    ("NINO3.4", MAIN_SRC / "nino34_1882.dat", "nino34_1882.dat"),
    ("NINO3",   MAIN_SRC / "nino3_1882.dat",  "nino3_1882.dat"),
    ("NINO1+2", MAIN_SRC / "nino12_1882.dat", "nino12_1882.dat"),
    ("PDO",     EXP / "Dec2026/data/pdo.dat", "pdo.dat"),
    ("Darwin",  EXP / "Oct2026_generator/legs/darwin_tahiti/cold_cv_work/cold_td_1900_1910/darwin.dat", "darwin.dat"),
    ("Tahiti",  EXP / "Oct2026_generator/legs/darwin_tahiti/cold_cv_work/cold_td_1900_1910/tahiti.dat", "tahiti.dat"),
    ("IODE",    EXP / "Dec2026/data/iode.dat", "iode.dat"),
    ("IODW",    EXP / "Dec2026/data/iodw.dat", "iodw.dat"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def run_case(tag, family, refine_meeus, lam_m, rounds, iters):
    src = MAIN_SRC if family == "MAIN" else R3_SRC
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    # Copy base lt.exe.p and seed all 9 per-leg lt.exe.p.1..9 from base
    base_p = json.loads((src / "lt.exe.p").read_text())
    (wd / "lt.exe.p").write_text(json.dumps(base_p, indent=2) + "\n")
    leg_p_tmpl = json.loads((src / "lt.exe.p.1").read_text())
    for i, (lname, src_dat, dst_dat) in enumerate(LEG_FILES, start=1):
        shutil.copy2(src_dat.resolve(), wd / dst_dat)
        (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {dst_dat}\n")
        (wd / f"lt.exe.p.{i}").write_text(json.dumps(leg_p_tmpl, indent=2) + "\n")

    # Build 9-leg resp from src/lt.exe.resp with LEGS 9 and TREND TRUE
    resp_lines = []
    for line in (src / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "LEGS":
            resp_lines.append("LEGS                           9")
        elif key == "TREND":
            resp_lines.append("TREND                          TRUE")
        else:
            resp_lines.append(line)
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "9",
        "TIMEOUT": "0",
        "REFINE": "TRUE" if refine_meeus else "FALSE",
        "TEST_ONLY": "FALSE" if refine_meeus else "TRUE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "TRUE" if refine_meeus else "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
        "REFINE_MEEUS_STEP": "0.15",
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=360)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    if refine_meeus:
        env["REFINE"] = "FALSE"
        env["TEST_ONLY"] = "TRUE"
        env["REFINE_MEEUS"] = "FALSE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)

    legs_out = {}
    trs, hos, hds, fulls = [], [], [], []
    for i, (lname, _, _) in enumerate(LEG_FILES, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        tr = t < 2000.0
        ho = t >= 2000.0
        r_tr = corr(o[tr], m[tr])
        r_ho = corr(o[ho], m[ho])
        r_hd = detrend_corr(t[ho], o[ho], m[ho])
        r_fu = corr(o, m)
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); fulls.append(r_fu)
        legs_out[lname] = {
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
        }

    p_fin = json.loads((wd / "lt.exe.p").read_text())
    return {
        "tag": tag, "family": family, "refine_meeus": refine_meeus, "lam_m": lam_m,
        "n_meeus_c": len(p_fin.get("meeus_c", [])),
        "mean9_TR": round(float(np.mean(trs)), 4),
        "mean9_HO": round(float(np.mean(hos)), 4),
        "mean9_HO_detr": round(float(np.mean(hds)), 4),
        "mean9_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")

    specs = [
        ("IP9_MAIN_FROZEN",   "MAIN", False, 0.0,   1, 1),
        ("IP9_MAIN_REF_L05",  "MAIN", True,  0.05,  2, 6),
        ("IP9_MAIN_REF_L005", "MAIN", True,  0.005, 2, 6),
        ("IP9_R3_FROZEN",     "R3",   False, 0.0,   1, 1),
        ("IP9_R3_REF_L05",    "R3",   True,  0.05,  2, 6),
    ]
    print("=== 9-LEG INDO-PACIFIC CO-FIT (NINO4/3.4/3/1+2 + PDO + Darwin + Tahiti + IODE + IODW) ===", flush=True)
    runs = []
    for sp in specs:
        r = run_case(*sp)
        runs.append(r)
        print(f"\n  {r['tag']:<18s} | meeus_c={r['n_meeus_c']:2d} | Mean9 TR={r['mean9_TR']:+.4f}  HO={r['mean9_HO']:+.4f} (detr {r['mean9_HO_detr']:+.4f})  Full={r['mean9_Full']:+.4f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k:<8s}: TR={v['TR']:+.4f}  HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f})  Full={v['Full']:+.4f}", flush=True)

    out_json = OUT / "indopac9_results.json"
    out_json.write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
