#!/usr/bin/env python3
"""
9-Leg Indo-Pacific Co-Fit with Free Per-Leg IR (IR_SIDE=0, IR_LAG=12)
=====================================================================
Runs both:
  1. IP9_MAIN_FROZEN_FREE_IR: frozen MEEUS_MAIN + free per-leg (k1, k2, IR)
  2. IP9_MAIN_REF_FREE_IR:    REFINE_MEEUS=TRUE + HOMOTOPY (lam=0.05) + free per-leg (k1, k2, IR)
and compares directly against IP9_MAIN_REF_L05 (IR=0.0).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/indopac9_meeus_main"
SRC_REF = OUT / "IP9_MAIN_REF_L05"
SRC_FROZ = OUT / "IP9_MAIN_FROZEN"

LEGS = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "PDO", "Darwin", "Tahiti", "IODE", "IODW"]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def run_free_ir(tag, refine_meeus, lam_m):
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(SRC_FROZ, wd, symlinks=True)

    # Ensure IR_LAG 12 is set in lt.exe.resp
    resp = (wd / "lt.exe.resp").read_text()
    if "IR_LAG" not in resp:
        resp = resp.replace("IR_SIDE                        0",
                            "IR_SIDE                        0\nIR_LAG                         12")
        (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "9",
        "TIMEOUT": "0",
        "REFINE": "TRUE",
        "TEST_ONLY": "FALSE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "TRUE" if refine_meeus else "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
        "REFINE_MEEUS_STEP": "0.15",
        "REFINE_LEG_STEP": "0.18",
        "REFINE_ROUNDS": "3",
        "REFINE_ITERS": "6",
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=360)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    # Reload via TEST_ONLY=TRUE to verify exact persistence
    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    env["REFINE_MEEUS"] = "FALSE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)

    legs_out = {}
    trs, hos, hds, fulls = [], [], [], []
    for i, lname in enumerate(LEGS, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        tr, ho = t < 2000.0, t >= 2000.0
        p_leg = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr, r_ho, r_hd, r_fu = corr(o[tr], m[tr]), corr(o[ho], m[ho]), detrend_corr(t[ho], o[ho], m[ho]), corr(o, m)
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); fulls.append(r_fu)
        legs_out[lname] = {
            "IR": round(float(p_leg.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
        }

    return {
        "tag": tag, "refine_meeus": refine_meeus, "lam_m": lam_m,
        "mean9_TR": round(float(np.mean(trs)), 4),
        "mean9_HO": round(float(np.mean(hos)), 4),
        "mean9_HO_detr": round(float(np.mean(hds)), 4),
        "mean9_Full": round(float(np.mean(fulls)), 4),
        "ninox_mean4_TR": round(float(np.mean(trs[:4])), 4),
        "ninox_mean4_HO": round(float(np.mean(hos[:4])), 4),
        "legs": legs_out,
    }


def main():
    print("=== 9-LEG INDO-PACIFIC CO-FIT WITH FREE PER-LEG IR ===", flush=True)
    runs = []
    for tag, rm, lam in [
        ("IP9_MAIN_FROZEN_FREE_IR", False, 0.0),
        ("IP9_MAIN_REF_FREE_IR",    True,  0.05),
    ]:
        r = run_free_ir(tag, rm, lam)
        runs.append(r)
        print(f"\n  {tag:<24s} | Mean9 TR={r['mean9_TR']:+.4f} HO={r['mean9_HO']:+.4f} (detr {r['mean9_HO_detr']:+.4f}) Full={r['mean9_Full']:+.4f} | NINOx4 TR={r['ninox_mean4_TR']:+.4f} HO={r['ninox_mean4_HO']:+.4f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k:<8s}: IR={v['IR']:+.4f}  TR={v['TR']:+.4f}  HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f})  Full={v['Full']:+.4f}", flush=True)

    (OUT / "indopac9_free_ir_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'indopac9_free_ir_results.json'}")


if __name__ == "__main__":
    main()
