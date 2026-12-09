#!/usr/bin/env python3
"""
Test Whether Pacific PDO Accommodates the Dedicated Atlantic Slow Manifold
==========================================================================
Seeds from the two dedicated 3-leg Atlantic champions:
  - ATL3_R3_B992_1940   (AMO HO +0.347 / MD60 +0.856, Mean3 HO +0.191)
  - ATL3_MAIN_B995_1940 (AMO HO +0.264 / MD60 +0.800, Mean3 HO +0.199)
Adds PDO as Leg 4 and tests both:
  - ZS  : REFINE_MEEUS=FALSE (keeps Atlantic-calibrated meeus_c fixed; adapts PDO's k1, k2, IR)
  - REF : REFINE_MEEUS=TRUE  (gentle lam=0.25 joint 4-leg polish from the Atlantic manifold)
Holdout: 1940-1970 Excluded, F9=-1 (full monthly resolution).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/atl3_amo_tna_tsa"
PDO_DAT = (EXP / "Dec2026/data/pdo.dat").resolve()
LEGS = ["AMO", "TNA", "TSA", "PDO"]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def sm60(x):
    k = 60
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def run_case(spec):
    tag, src_name, refine_meeus, lam_m = spec
    src = OUT / src_name
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(src, wd, symlinks=True)

    # Add PDO as Leg 4
    shutil.copy2(PDO_DAT, wd / "pdo.dat")
    (wd / "lt.exe.resp.4").write_text("CLIMATE_INDEX                  pdo.dat\n")
    p4 = json.loads((wd / "lt.exe.p.2").read_text())  # copy TNA's ma/mp/harm/besk=0
    k2 = float(p4["ltep"][1])
    p4["ltep"] = [0.40, k2]
    p4["IR"] = -0.30
    (wd / "lt.exe.p.4").write_text(json.dumps(p4, indent=2) + "\n")

    resp = (wd / "lt.exe.resp").read_text().replace(
        "LEGS                           3", "LEGS                           4"
    )
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE",
        "TRAIN_START": "1940.0",
        "TRAIN_END": "1970.0",
        "NUMBER_OF_PROCESSORS": "4",
        "TIMEOUT": "0",
        "REFINE": "TRUE",
        "TEST_ONLY": "FALSE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
        "REFINE_MEEUS_STEP": "0.10",
        "REFINE_LEG_STEP": "0.15",
        "REFINE_ROUNDS": "3",
        "REFINE_ITERS": "6",
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=240)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    env["REFINE_MEEUS"] = "FALSE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    trs, hos, hds, mds, fulls = [], [], [], [], []
    for i, lname in enumerate(LEGS, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        ho = (t >= 1940.0) & (t < 1970.0)
        tr = ~ho
        pl = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr, r_ho, r_hd, r_fu, r_md = corr(o[tr], m[tr]), corr(o[ho], m[ho]), detrend_corr(t[ho], o[ho], m[ho]), corr(o, m), corr(sm60(o), sm60(m))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md); fulls.append(r_fu)
        legs_out[lname] = {
            "ltep": [round(float(x), 4) for x in pl["ltep"]],
            "IR": round(float(pl.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
            "MD60": round(r_md, 4),
        }

    return {
        "tag": tag, "src": src_name, "refine_meeus": refine_meeus,
        "mean4_TR": round(float(np.mean(trs)), 4),
        "mean4_HO": round(float(np.mean(hos)), 4),
        "mean4_HO_detr": round(float(np.mean(hds)), 4),
        "mean4_MD60": round(float(np.mean(mds)), 4),
        "mean4_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }


def main():
    specs = [
        ("AP4_FROM_ATL3_R3_ZS",    "ATL3_R3_B992_1940",   False, 0.0),
        ("AP4_FROM_ATL3_R3_REF",   "ATL3_R3_B992_1940",   True,  0.25),
        ("AP4_FROM_ATL3_MAIN_ZS",  "ATL3_MAIN_B995_1940", False, 0.0),
        ("AP4_FROM_ATL3_MAIN_REF", "ATL3_MAIN_B995_1940", True,  0.25),
    ]
    print("=== 4-LEG PDO + AMO + TNA + TSA SEEDED FROM ATLANTIC SLOW MANIFOLD (HO 1940-1970) ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            runs.append(r)
            print(f"\n  {r['tag']:<24s} | Mean4 TR={r['mean4_TR']:+.4f} HO={r['mean4_HO']:+.4f} (detr {r['mean4_HO_detr']:+.4f}) Full={r['mean4_Full']:+.4f} MD60={r['mean4_MD60']:+.4f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<4s}: ltep={v['ltep']} IR={v['IR']:+.3f} | TR={v['TR']:+.4f} HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f}) Full={v['Full']:+.4f} MD60={v['MD60']:+.4f}", flush=True)

    (OUT / "atlpac4_from_atl3_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'atlpac4_from_atl3_results.json'}")


if __name__ == "__main__":
    main()
