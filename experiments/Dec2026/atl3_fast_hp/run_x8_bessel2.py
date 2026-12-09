#!/usr/bin/env python3
"""
Bessel test on the 8-leg cross-basin fit, take 2 (supersedes run_x8_bessel.py).

Why the first attempt (x8_bessel_results.json) collapsed to ~0 holdout:
  `bg` is overloaded. With besk = impA = impB = 0 it is an additive DC term in the
  impulse-gated forcing (Bg_Add, baseline bg = 0.851). As soon as any Bessel term is
  non-zero that DC term is dropped AND bg becomes the Bessel scale K_eff = besk*(1-bg).
  Even impA = 0.001 dropped the starting fit from 0.575 to 0.149.

Fix: hold the impulse DC via the IMPULSE_BG env override (= baseline bg) and set
bg = 0 in the params, so K_eff = besk and imp -> 0 reproduces the baseline exactly
(TEST_ONLY scan: imp 0 / 0.001 / 0.002 / 0.005 / 0.01 -> 0.575 / 0.577 / 0.576 / 0.558 / 0.506).

All cases warm-start from the converged X8_HP_IR6 (besk=0) parameters and data.
  *_CTRL : Bessel off, same refine continuation (separates the Bessel effect from extra refine)
  LEG    : LEG_P PARAMS -> per-leg Bessel (besk, impA, impB free per leg), per-leg IR
  SHR    : LEG_P NONE   -> one shared Bessel, shared IR/ltep across legs
besk is always freed by the refine when Bessel is on; it is seeded at k1 (K_eff = k1).

--tie : *_TIE cases with BESK_TIE=TRUE (enso_opt flag added 2026-12-09). The Bessel wavenumber
is ltep(NM) itself, so the finite-difference derivative w.r.t. ltep also moves the Bessel term.
besk is no longer free, and bg is ignored for NM=1. Results go to x8_bessel_tie_results.json.
"""
import concurrent.futures, json, os, shutil, subprocess
from pathlib import Path
import numpy as np
import run_ninox_quadrature as R

OUT = Path(__file__).resolve().parent
BASE = OUT / "runs_x8" / "X8_HP_IR6"
RUNS = OUT / "runs_x8b2"
RUNS.mkdir(exist_ok=True)
(RUNS / "dlod3.dat").exists() or (RUNS / "dlod3.dat").symlink_to(R.EXP / "Dec2026/dlod3.dat")

BASE_RES = json.loads((OUT / "x8_results.json").read_text())
BASE_RUN = next(r for r in BASE_RES if r["tag"] == "X8_HP_IR6")
LEGS = list(BASE_RUN["legs"].keys())
SHIFTS = BASE_RUN["shifts"]
IMPULSE_BG = json.loads((BASE / "lt.exe.p").read_text())["bg"]
IMP_SEED = 0.002


def amp(o, m):
    """std ratio model/obs and OLS slope of obs on model (1 = right amplitude)."""
    so, sm = np.std(o), np.std(m)
    return float(sm / so), float(np.cov(o, m)[0, 1] / np.var(m))


def run(spec, eval_only=False):
    tag, leg_p, bessel = spec[:3]
    tie = len(spec) > 3 and spec[3]
    wd = RUNS / tag
    if eval_only:
        return evaluate(spec)
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(BASE, wd, symlinks=True,
                    ignore=shutil.ignore_patterns("*.pre_refine", "lte_results.*", "run.log"))
    for f in [wd / "lt.exe.p"] + [wd / f"lt.exe.p.{i}" for i in range(1, len(LEGS) + 1)]:
        p = json.loads(f.read_text())
        p["bg"] = 0.0
        p["besk"] = p["ltep"][-1] if bessel else 0.0
        p["impA"] = p["impB"] = IMP_SEED if bessel else 0.0
        f.write_text(json.dumps(p, indent=2) + "\n")
    resp = (wd / "lt.exe.resp").read_text().splitlines()
    resp = [f"LEG_P                          {leg_p}" if l.split()[:1] == ["LEG_P"] else l for l in resp]
    (wd / "lt.exe.resp").write_text("\n".join(resp) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1882.0", "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "4", "TIMEOUT": "0", "IMPULSE_BG": repr(IMPULSE_BG),
        "REFINE": "TRUE", "TEST_ONLY": "FALSE", "REFINE_MEEUS": "TRUE", "REFINE_HOMOTOPY": "TRUE",
        "REFINE_MEEUS_LAM": "0.05", "REFINE_MEEUS_STEP": "0.15", "REFINE_LEG_STEP": "0.15",
        "REFINE_ROUNDS": "3", "REFINE_ITERS": "6", "REFINE_HARM_SCREEN": "FALSE", "REFINE_PER_LEG": "TRUE",
        "BESK_TIE": "TRUE" if tie else "FALSE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=1800)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)
    env.update(REFINE="FALSE", TEST_ONLY="TRUE", REFINE_MEEUS="FALSE")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=1800)
    return evaluate(spec)


def evaluate(spec):
    tag, leg_p, bessel = spec[:3]
    tie = len(spec) > 3 and spec[3]
    wd = RUNS / tag
    main_p = json.loads((wd / "lt.exe.p").read_text())
    legs = {}
    for i, (name, sh) in enumerate(zip(LEGS, SHIFTS), start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0] + sh / 12.0, a[:, 1], a[:, 2]
        tr, ho = t < 2000.0, t >= 2000.0
        oh, mh = R.hp(o), R.hp(m)
        # LEG_P NONE: per-leg files carry only IR/ltep/harm; Bessel lives in the shared lt.exe.p
        p = {**main_p, **json.loads((wd / f"lt.exe.p.{i}").read_text())}
        sr, sl = amp(oh[ho], mh[ho])
        legs[name] = {
            "besk": round(p["besk"], 4), "bg": round(p["bg"], 5),
            "K_eff": round((p["ltep"][-1] if tie else p["besk"] * (1.0 - p["bg"])) if p["besk"] else 0.0, 4), "impA": round(p["impA"], 4), "impB": round(p["impB"], 4),
            "k1": round(p["ltep"][-1], 4), "IR": round(p.get("IR", 0.0), 4),
            "TR": round(R.corr(o[tr], m[tr]), 4), "HO": round(R.corr(o[ho], m[ho]), 4),
            "HP_TR": round(R.corr(oh[tr], mh[tr]), 4), "HP_HO": round(R.corr(oh[ho], mh[ho]), 4),
            "HP_HO_std_ratio": round(sr, 3), "HP_HO_slope": round(sl, 3),
        }
    return {"tag": tag, "leg_p": leg_p, "bessel": bessel, "besk_tie": tie, "imp_seed": IMP_SEED,
            "impulse_bg": IMPULSE_BG, "legs": legs}


def report(r):
    print(f"\n{r['tag']}  LEG_P={r['leg_p']} bessel={r['bessel']}", flush=True)
    for k, v in r["legs"].items():
        print(f"    {k:<8s} Keff={v['K_eff']:+.3f} imp=({v['impA']:+.4f},{v['impB']:+.4f}) IR={v['IR']:+.3f} "
              f"TR={v['TR']:+.3f} HO={v['HO']:+.3f} | HP HO={v['HP_HO']:+.3f} "
              f"std={v['HP_HO_std_ratio']:.2f} slope={v['HP_HO_slope']:.2f}", flush=True)
    L = list(r["legs"].values())
    m = lambda key: np.mean([v[key] for v in L])
    print(f"    MEAN8 TR={m('TR'):+.3f} HO={m('HO'):+.3f} HP_HO={m('HP_HO'):+.3f} "
          f"std={m('HP_HO_std_ratio'):.2f} slope={m('HP_HO_slope'):.2f}", flush=True)


def main(eval_only=False, tie=False):
    specs = [
        ("X8B3_LEG_TIE", "PARAMS", True, True),
        ("X8B3_SHR_TIE", "NONE", True, True),
    ] if tie else [
        ("X8B2_LEG_CTRL", "PARAMS", False),
        ("X8B2_LEG", "PARAMS", True),
        ("X8B2_SHR_CTRL", "NONE", False),
        ("X8B2_SHR", "NONE", True),
    ]
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for r in ex.map(lambda s: run(s, eval_only), specs):
            report(r)
            runs.append(r)
    (OUT / ("x8_bessel_tie_results.json" if tie else "x8_bessel2_results.json")).write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    import sys
    main(eval_only="--eval-only" in sys.argv, tie="--tie" in sys.argv)
