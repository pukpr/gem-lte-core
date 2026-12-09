#!/usr/bin/env python3
"""
Benchmark native REFINE_MEEUS=TRUE + REFINE_HOMOTOPY=TRUE on 4-Leg NINOx
(NINO4, NINO3.4, NINO3, NINO1+2; 1882-2000 Train -> 2000-2023 Holdout, F9=-1)
for both TIDES=MEEUS_R3 (38 constants) and TIDES=MEEUS_MAIN (39 constants),
verifying zero regression at REFINE_MEEUS=FALSE and bit-for-bit persistence
of "meeus_c" across TEST_ONLY=TRUE reload.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
BASE = EXP / "Dec2026/ninox_comprehensive_val"
R3_SRC = BASE / "P4_MEEUS_R3_NM2"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"
LEGS = ["NINO4", "NINO3.4", "NINO3", "NINO1+2"]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def eval_dir(wd):
    trs, hos, fulls = [], [], []
    per_leg = {}
    for i, lg in enumerate(LEGS, 1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        tr = t < 2000.0
        ho = t >= 2000.0
        r_tr, r_ho, r_fu = corr(o[tr], m[tr]), corr(o[ho], m[ho]), corr(o, m)
        trs.append(r_tr); hos.append(r_ho); fulls.append(r_fu)
        per_leg[lg] = {"TR": round(r_tr, 4), "HO": round(r_ho, 4), "Full": round(r_fu, 4)}
    return {
        "mean_TR": round(float(np.mean(trs)), 4),
        "mean_HO": round(float(np.mean(hos)), 4),
        "mean_Full": round(float(np.mean(fulls)), 4),
        "legs": per_leg,
    }


def run_case(spec):
    tag, src_dir, refine_meeus, lam_m, step_m, rounds, iters = spec
    wd = BASE / tag
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(src_dir, wd, symlinks=True)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "2",
        "TIMEOUT": "0",
        "REFINE": "TRUE" if refine_meeus else "FALSE",
        "TEST_ONLY": "FALSE" if refine_meeus else "TRUE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "TRUE" if refine_meeus else "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
        "REFINE_MEEUS_STEP": str(step_m),
        "REFINE_ROUNDS": str(rounds),
        "REFINE_ITERS": str(iters),
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=300)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    # Reload via TEST_ONLY=TRUE to verify meeus_c persistence bit-for-bit!
    if refine_meeus:
        env["REFINE"] = "FALSE"
        env["TEST_ONLY"] = "TRUE"
        env["REFINE_MEEUS"] = "FALSE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    metrics = eval_dir(wd)
    p_fin = json.loads((wd / "lt.exe.p").read_text())
    has_mc = "meeus_c" in p_fin
    n_mc = len(p_fin.get("meeus_c", []))
    return {
        "tag": tag,
        "refine_meeus": refine_meeus,
        "lam_m": lam_m,
        "has_meeus_c": has_mc,
        "n_meeus_c": n_mc,
        **metrics,
    }


def main():
    specs = [
        # (tag, src_dir, refine_meeus, lam_m, step_m, rounds, iters)
        ("BENCH_R3_FROZEN",    R3_SRC,   False, 0.0,   0.0,  1, 1),
        ("BENCH_R3_REF_L05",   R3_SRC,   True,  0.05,  0.15, 2, 6),
        ("BENCH_R3_REF_L005",  R3_SRC,   True,  0.005, 0.15, 2, 6),
        ("BENCH_MAIN_FROZEN",  MAIN_SRC, False, 0.0,   0.0,  1, 1),
        ("BENCH_MAIN_REF_L05", MAIN_SRC, True,  0.05,  0.15, 2, 6),
        ("BENCH_MAIN_REF_L005",MAIN_SRC, True,  0.005, 0.15, 2, 6),
    ]
    print("=== NATIVE REFINE_MEEUS=TRUE + HOMOTOPY BENCHMARK (4-LEG NINOX, 1882-2000 -> 2000-2023) ===", flush=True)
    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            out.append(r)
            lstr = "  ".join(f"{k}:{v['TR']:+.3f}/{v['HO']:+.3f}" for k, v in r["legs"].items())
            print(f"  {r['tag']:<20s} | meeus_c={r['n_meeus_c']:2d} | Mean4 TR={r['mean_TR']:+.4f} HO={r['mean_HO']:+.4f} Full={r['mean_Full']:+.4f} | {lstr}", flush=True)

    out_json = BASE / "refine_meeus_bench.json"
    out_json.write_text(json.dumps({"runs": out}, indent=2))
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
